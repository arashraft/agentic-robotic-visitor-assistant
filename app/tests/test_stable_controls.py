"""Controller regressions with hostile decisions and unseen dialogue sequences.

These are offline execution checks, not measurements of model language accuracy.
The separate replay runner uses all 34 real decisions without correcting them.
"""

import copy
import json
import unittest
from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.state import new_session, reset_topic
from fast_agent import controls
from test_consultation_context import ROOT, technical


class WrongInterpreter:
    name = 'INTENTIONALLY_WRONG_OFFLINE_FIXTURE'

    def __init__(self, act='END', topic='invented topic', recipient='fallah'):
        self.calls = 0
        self.act = act
        self.topic = topic
        self.person = recipient
        self.messages = []

    async def generate(self, messages, schema, seconds, tokens=0, stage='answer'):
        self.calls += 1
        self.messages.append((stage, messages))
        if stage in ('select_reference', 'pending_reply'):
            return dict(
                act=self.act,
                content='NONE',
                reference='NONE',
                detail=False,
                handoff_topic=self.topic,
                recipient=self.person,
            )
        if stage == 'select_contact':
            return dict(
                action=next(x for x in schema['properties']['action']['enum'] if x != 'NONE')
            )
        return dict(
            action='NONE',
            parts=[
                dict(
                    answer='Inverse kinematics finds joint angles for a desired pose.',
                    evidence='GENERAL',
                )
            ],
        )


class StableDialogue(unittest.IsolatedAsyncioTestCase):
    def session(self):
        s = new_session('Visitor', ['arash', 'fallah'])
        s['context'] = technical()
        return s

    async def test_named_supervisor_without_question_never_becomes_a_topic(self):
        for user in (
            'Please ask Arash.',
            'Could you consult Dr. Fallah?',
            'Would you check with someone?',
        ):
            with self.subTest(user=user):
                m = WrongInterpreter('SEND', 'Arash')
                events = []
                result = await Engine(m, Knowledge(ROOT), lambda e, **d: events.append(e)).turn(
                    new_session('A', ['arash', 'fallah']), user
                )
                self.assertIsNone(result['receipt'])
                self.assertEqual(result['session']['requests'], [])
                self.assertNotIn('retrieval', events)
                self.assertEqual(m.calls, 1)
                self.assertIn('What question', result['answer'])
                self.assertFalse(result['session']['ended'])

    async def test_polite_send_preserves_actual_question_despite_wrong_model(self):
        for user in (
            'Will you please ask Arash about this?',
            'Could you forward the previous question to Arash?',
            'I would like you to consult Arash about that.',
            'Please try asking Arash again.',
        ):
            with self.subTest(user=user):
                before = self.session()
                snapshot = copy.deepcopy(before)
                result = await Engine(WrongInterpreter(), Knowledge(ROOT)).turn(before, user)
                self.assertEqual(before, snapshot)
                self.assertEqual(result['receipt']['person'], 'arash')
                r = result['session']['requests'][-1]
                self.assertEqual(
                    r['question_context']['question'], before['context']['request_text']
                )
                self.assertEqual(r['documents'], ['papers-caa-gmm'])
                self.assertNotIn('invented topic', r['question'])
                self.assertFalse(result['session']['ended'])

    async def test_recommendation_then_changed_recipient_and_duplicate_approval(self):
        e = Engine(WrongInterpreter('SEND', 'that'), Knowledge(ROOT))
        offered = await e.turn(self.session(), 'Might Arash know the answer?')
        old = offered['session']['pending']
        self.assertIsNotNone(old)
        self.assertIsNone(offered['receipt'])
        changed = await e.turn(offered['session'], 'Could you ask Fallah instead?')
        self.assertEqual(changed['receipt']['person'], 'fallah')
        self.assertNotEqual(changed['receipt']['id'], old['id'])
        self.assertEqual(changed['session']['requests'][0]['status'], 'EXPIRED')
        self.assertEqual(
            changed['session']['requests'][-1]['question_context']['question'],
            old['question_context']['question'],
        )
        again = await e.turn(changed['session'], 'Yes, please.')
        self.assertIsNone(again['receipt'])
        self.assertEqual(again['existing_request_id'], changed['receipt']['id'])
        self.assertEqual(len(again['session']['requests']), 2)

    async def test_cancel_is_not_departure_even_when_model_returns_end(self):
        for user in (
            'Forget that question.',
            'Please do not ask him.',
            'No thanks, leave that question.',
        ):
            e = Engine(WrongInterpreter('SEND', 'that'), Knowledge(ROOT))
            a = await e.turn(self.session(), 'Could Arash help with that?')
            e.model = WrongInterpreter('END')
            b = await e.turn(a['session'], user)
            self.assertIsNone(b['receipt'])
            self.assertIsNone(b['session']['pending'])
            self.assertEqual(b['session']['requests'][0]['status'], 'DECLINED')
            self.assertFalse(b['session']['ended'])
            self.assertEqual(b['session']['context'], a['session']['context'])
            # Only a renewed explicit instruction can send the retained topic.
            c = await e.turn(b['session'], 'Please ask Arash.')
            self.assertEqual(c['receipt']['person'], 'arash')
            self.assertIsNone(c['session']['pending'])
            self.assertEqual(len(c['session']['requests']), 2)
            self.assertEqual(c['session']['requests'][0]['status'], 'DECLINED')
            self.assertEqual(c['session']['requests'][1]['status'], 'SUBMITTED')

    async def test_new_question_in_same_message_is_not_forwarded(self):
        e = Engine(WrongInterpreter(), Knowledge(ROOT))
        a = await e.turn(self.session(), 'Could Arash answer that question?')
        b = await e.turn(
            a['session'], 'Please ask Fallah instead, and describe inverse kinematics.'
        )
        r = b['session']['requests'][-1]
        self.assertEqual(r['person'], 'fallah')
        self.assertNotIn('inverse kinematics', r['question_context']['question'].lower())
        self.assertIn('joint angles', b['answer'])
        message = next(msg for stage, msg in e.model.messages if stage == 'answer')[-1]['content']
        self.assertEqual(message, 'describe inverse kinematics')

    async def test_reset_and_unavailable_recipient_are_respected(self):
        e = Engine(WrongInterpreter(), Knowledge(ROOT))
        s = self.session()
        s['available'] = ['arash']
        out = await e.turn(s, 'Please ask Fallah about that.')
        self.assertIsNone(out['receipt'])
        self.assertEqual(out['handoff'], 'UNAVAILABLE:fallah')
        out = await e.turn(reset_topic(s), 'Please ask Arash about that.')
        self.assertIsNone(out['receipt'])
        self.assertEqual(out['session']['requests'], [])

    async def test_self_contained_recommendation_does_not_inherit_old_subject(self):
        e = Engine(WrongInterpreter('SEND', 'layers', 'arash'), Knowledge(ROOT))
        out = await e.turn(self.session(), 'Who can explain C-V2X Markov channel modeling?')
        self.assertIsNone(out['receipt'])
        r = out['session']['pending']
        self.assertEqual(r['person'], 'fallah')
        self.assertEqual(r['question_id'], 'CURRENT')
        self.assertIn('C-V2X', r['question'])
        self.assertNotIn('layers', r['question'])
        self.assertNotIn('Gaussian', r['question'])

    async def test_ambiguous_conditional_reported_and_quoted_words_cannot_send(self):
        for user in (
            'If I agree later, ask Arash about that.',
            'Ask Arash or Fallah about that.',
            'Ask Arash about that only if I approve.',
            'Do not ask Arash until I say yes.',
            'What does "ask Arash about that" mean?',
            'I said I might ask Arash.',
            'He said, ask Arash about that.',
            'Can I ask Arash about that?',
            'Ask someone something else.',
        ):
            with self.subTest(user=user):
                e = Engine(WrongInterpreter('SEND', None, 'arash'), Knowledge(ROOT))
                result = await e.turn(self.session(), user)
                self.assertIsNone(result['receipt'])
                self.assertFalse(result['session']['ended'])

    async def test_fabricated_approval_cannot_send_a_pending_request(self):
        e = Engine(WrongInterpreter(), Knowledge(ROOT))
        a = await e.turn(self.session(), 'Could Arash help with that?')
        e.model = WrongInterpreter('ACCEPT', None, 'arash')
        b = await e.turn(a['session'], 'I am still deciding.')
        self.assertIsNone(b['receipt'])
        self.assertEqual(b['session']['pending']['id'], a['session']['pending']['id'])

    def test_subjects_and_names_are_not_embedded_in_control_grammar(self):
        people = {
            'lin': {'name': 'Dr. Lin Wei', 'aliases': ['Lin', 'Lin Wei']},
            'patel': {'name': 'Prof. Patel', 'aliases': ['Patel']},
        }
        a = controls.analyze(
            'Could you ask Dr. Lin Wei about the thermal sensor calibration?', people
        )
        self.assertEqual(a['recipient'], 'lin')
        self.assertEqual(a['topic'], 'the thermal sensor calibration')
        b = controls.analyze('Would Patel know the answer?', people)
        self.assertEqual(b['act'], 'RECOMMEND')
        self.assertEqual(b['recipient'], 'patel')

    def test_a_topic_correction_is_not_a_cancellation(self):
        self.assertIsNone(
            controls.analyze('No, I mean CAA-GMM architecture.', Knowledge(ROOT).people)
        )

    def test_recorded_inputs_all_have_valid_normalized_fields(self):
        cases = json.loads((ROOT / 'tests/fixtures/explicit_controls.json').read_text())['cases']
        knowledge = Knowledge(ROOT)
        from fast_agent.context import choices

        s = self.session()
        refs = choices(s, knowledge)
        expected = [
            'SEND',
            'ACCEPT',
            'SEND',
            'SEND',
            'RECOMMEND',
            'ACCEPT',
            'SEND',
            'SEND',
            'SEND',
            'SEND',
            'SEND',
            'DECLINE',
            'SEND',
            'SEND',
            'SEND',
            'SEND',
            'RESPOND',
            'RESPOND',
            'SEND',
            'RECOMMEND',
            'SEND',
            'SEND',
            'RECOMMEND',
            'SEND',
            'RECOMMEND',
            'SEND',
            'SEND',
            'DECLINE',
            'RESPOND',
            'SEND',
            'SEND',
            'SEND',
            'SEND',
            'DECLINE',
        ]
        for case, act in zip(cases, expected):
            with self.subTest(case=case['case']):
                raw = case['responses'].get(
                    'select_reference', case['responses'].get('pending_reply')
                )
                actual = controls.normalize(raw, case['user'], s, knowledge, refs)
                self.assertEqual(actual['act'], act)
                if actual.get('handoff_topic'):
                    self.assertIn(actual['handoff_topic'].casefold(), case['user'].casefold())
        self.assertEqual(len(cases), 34)
