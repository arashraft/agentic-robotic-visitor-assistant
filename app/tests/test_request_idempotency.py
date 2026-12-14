"""Replay observed interpretation defects; contact choices are explicitly scripted."""

import copy
import json
import unittest
from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.state import new_session
from fast_agent import consultation
from test_consultation_context import ROOT, SemanticStub, technical

TRACE = {
    c['case']: c
    for c in json.loads((ROOT / 'tests/fixtures/bound_question.json').read_text())['cases']
}


class QuestionConfirmation(unittest.IsolatedAsyncioTestCase):
    def session(self, doc='papers-caa-gmm'):
        s = new_session('Maya', ['arash', 'fallah'])
        s['context'] = technical(doc=doc)
        return s

    async def test_explicit_send_survives_missing_reference_and_approval_does_not_repeat_it(self):
        for name in ('CAA architecture: more details', 'Named person with a saved question'):
            with self.subTest(case=name):
                case = TRACE[name]

                class Replay(SemanticStub):
                    async def generate(self, messages, schema, seconds, tokens=0, stage='answer'):
                        if stage == 'select_reference':
                            self.calls += 1
                            self.events.append(stage)
                            return copy.deepcopy(case['interpreter'])
                        return await super().generate(messages, schema, seconds, tokens, stage)

                s = self.session()
                s['context'] = copy.deepcopy(case['context'])
                model = Replay()
                e = Engine(model, Knowledge(ROOT))
                out = await e.turn(s, case['user'])
                self.assertIsNotNone(out['receipt'])
                self.assertFalse(out['session']['ended'])
                offered = out['session']['requests'][0]
                self.assertEqual(
                    offered['question_context']['question'], case['context']['request_text']
                )
                e.model = SemanticStub(act='ACCEPT')
                approved = await e.turn(
                    out['session'], 'Yes, that is the question. Please ask him.'
                )
                self.assertIsNone(approved['receipt'])
                self.assertEqual(approved['existing_request_id'], offered['id'])
                self.assertEqual(
                    approved['session']['requests'][0]['question'], offered['question']
                )
                self.assertEqual(
                    approved['session']['requests'][0]['question_context'],
                    offered['question_context'],
                )
                self.assertEqual(len(approved['session']['requests']), 1)

    async def test_contact_schema_cannot_override_a_resolved_operation(self):
        # deliberately removes 's second permission decision. Both
        # directions are tested; live intent accuracy is tested by the canary.
        for act, content, verb in [('SEND', 'NONE', 'ASK:'), ('RECOMMEND', 'CONTACT', 'OFFER:')]:
            model = SemanticStub(act=act, content=content, doc='papers-fscod')
            s = self.session('papers-fscod')
            words = (
                'Please ask a supervisor.' if act == 'SEND' else 'Who could answer that question?'
            )
            result = await Engine(model, Knowledge(ROOT)).turn(s, words)
            self.assertTrue(all(a == 'NONE' or a.startswith(verb) for a in model.actions))
            self.assertEqual(result['handoff'], verb + 'arash')

    async def test_provisional_question_cannot_be_sent_by_bad_contact_output(self):
        class Bad(SemanticStub):
            async def generate(self, *args, **kwargs):
                value = await super().generate(*args, **kwargs)
                if 'action' in value:
                    value['action'] = value['action'].replace('OFFER:', 'ASK:')
                return value

        m = Bad()
        m.reference = 'NONE'
        out = await Engine(m, Knowledge(ROOT)).turn(
            self.session(), 'Ask someone about a different question.'
        )
        self.assertIsNone(out['receipt'])
        self.assertEqual(out['session']['requests'], [])
        self.assertTrue(out['ready_for_next_turn'])
        self.assertFalse(out['session']['ended'])

    async def test_provisional_question_can_be_declined_without_ending_visit(self):
        m = SemanticStub()
        m.reference = 'NONE'
        e = Engine(m, Knowledge(ROOT))
        offered = await e.turn(self.session(), 'Could Arash help answer that question?')
        e.model = SemanticStub(act='DECLINE')
        declined = await e.turn(offered['session'], 'No, that is not the question.')
        self.assertIsNone(declined['receipt'])
        self.assertIsNone(declined['session']['pending'])
        self.assertFalse(declined['session']['ended'])
        self.assertEqual(declined['session']['requests'][0]['status'], 'DECLINED')

    async def test_recommendation_about_pending_question_reuses_original_offer(self):
        m = SemanticStub(act='RESPOND', content='CONTACT')
        e = Engine(m, Knowledge(ROOT))
        a = await e.turn(self.session(), 'Can someone help with that?')
        pending = copy.deepcopy(a['session']['pending'])
        m.question_id = 'PENDING'
        m.reference = 'NONE'
        b = await e.turn(a['session'], 'Who can help with that question?')
        self.assertIsNone(b['receipt'])
        self.assertEqual(len(b['session']['requests']), 1)
        self.assertEqual(b['session']['pending']['id'], pending['id'])
        self.assertEqual(b['session']['pending']['question'], pending['question'])


class IdempotentTasks(unittest.IsolatedAsyncioTestCase):
    async def prepared(self):
        s = new_session('Maya', ['arash', 'fallah'])
        s['context'] = technical()
        e = Engine(SemanticStub(), Knowledge(ROOT))
        first = await e.turn(s, 'Please ask Arash about that.')
        self.assertIsNotNone(first['receipt'])
        return e, first

    async def test_different_approval_words_do_not_duplicate_submitted_task(self):
        e, first = await self.prepared()
        rid = first['receipt']['id']
        for text in ('Okay, do it then.', 'Yes please.', 'Please take that to him.'):
            again = await e.turn(first['session'], text)
            self.assertIsNone(again['receipt'])
            self.assertEqual(len(again['session']['requests']), 1)
            self.assertEqual(again['session']['requests'][0]['id'], rid)
            self.assertIn('already submitted', again['answer'])
            self.assertTrue(again['ready_for_next_turn'])
            self.assertEqual(again['session']['history'][-1]['submitted_request_id'], rid)

    async def test_same_task_after_social_turn_does_not_need_matching_last_user_words(self):
        e, first = await self.prepared()
        s = first['session']
        s['history'].append(dict(user='Thanks', assistant='You are welcome', passages=[]))
        out = await e.turn(s, 'Okay, please do that.')
        self.assertIsNone(out['receipt'])
        self.assertEqual(len(out['session']['requests']), 1)

    async def test_new_question_for_same_person_is_not_deduplicated(self):
        e, first = await self.prepared()
        m = SemanticStub(question_id='CURRENT', person='arash', doc='papers-caa-gmm')
        m.topic_quote = 'activation functions'
        e.model = m
        out = await e.turn(first['session'], 'Ask Arash which activation functions CAA-GMM uses.')
        self.assertIsNotNone(out['receipt'])
        self.assertEqual(len(out['session']['requests']), 2)
        self.assertNotEqual(out['receipt']['id'], first['receipt']['id'])

    async def test_failed_delivery_can_be_retried_as_a_new_task(self):
        e, first = await self.prepared()
        first['session']['requests'][0]['status'] = 'UNANSWERED'
        out = await e.turn(first['session'], 'Please try asking Arash again.')
        self.assertIsNotNone(out['receipt'])
        self.assertEqual(len(out['session']['requests']), 2)

    def test_task_key_excludes_wording_but_preserves_recipient_subject_and_question(self):
        base = dict(
            person='arash',
            documents=['papers-caa-gmm'],
            question_context=dict(
                question='How many layers?',
                subjects=['CAA-GMM'],
                related_questions=['Explain CAA-GMM.'],
            ),
        )
        variant = copy.deepcopy(base)
        variant.update(visitor_words='Okay then', question='rendered differently')
        variant['question_context']['needs_question_confirmation'] = True
        self.assertEqual(consultation.task_key(base), consultation.task_key(variant))
        for key, value in [('person', 'fallah'), ('documents', ['papers-fscod'])]:
            changed = copy.deepcopy(base)
            changed[key] = value
            self.assertNotEqual(consultation.task_key(base), consultation.task_key(changed))
