"""Stationary transcript regressions: questions must reach evidence and answers.

The audio excerpt includes heard words and displayed replies, not raw model
decisions. These tests inject possible wrong interpreter labels; they do not
pretend to replay uncaptured live model outputs. Corpus retrieval is real.
"""

import copy
import json
import unittest
from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.state import new_session
from fast_agent import context, controls
from test_consultation_context import ROOT, technical, SemanticStub


HEARD = [
    'Who is leading the mechanical part of it?',
    'Who is leading the mechanical aspect of that quadruped?',
    'always leading the quadrupous mechanical part.',
    'Does anyone work on vehicular autonomy?',
    'Did you guys work on cooperative autonomy in the past?',
]


class WrongDecisionWithAnswer:
    """Fault injection for routing; answer comes from a supplied source excerpt."""

    name = 'OFFLINE_ROUTING_FAULT_INJECTION'

    def __init__(self, act='RECOMMEND', content='CONTACT', answer_action='NONE'):
        self.calls = 0
        self.events = []
        self.act = act
        self.content = content
        self.answer_action = answer_action
        self.answer_schema = None
        self.packet = None

    async def generate(self, messages, schema, seconds, tokens=0, stage='answer'):
        self.calls += 1
        self.events.append(stage)
        if stage in ('select_reference', 'pending_reply'):
            return dict(
                act=self.act,
                content=self.content,
                reference='NONE',
                detail=True,
                handoff_topic=None,
                recipient='arash',
            )
        if stage == 'select_contact':
            # A misroute would otherwise make an apparently valid offer.
            return dict(
                action=next(
                    (x for x in schema['properties']['action']['enum'] if x != 'NONE'), 'NONE'
                )
            )
        self.answer_schema = schema
        self.packet = json.loads(messages[0]['content'].split('\nCURRENT INPUT:\n')[1])
        sources = self.packet['sources']
        user = messages[-1]['content'].lower()
        if 'mechanic' in user or 'locomotion' in user:
            source = next(
                (
                    r
                    for r in sources
                    if 'Liam' in r['text']
                    and (
                        'leads mechanics' in r['text']
                        or 'mechanics and locomotion lead' in r['text']
                    )
                ),
                None,
            )
            if not source:
                raise AssertionError('The retrieved evidence omitted the documented mechanics lead')
            text = 'The project brief lists Liam as the mechanics and locomotion lead for the Lunabotics quadruped.'
        else:
            source = next((r for r in sources if 'cooperative' in r['text'].lower()), None)
            if not source:
                raise AssertionError('Cooperative-research evidence was not retrieved')
            text = 'Yes. The lab records describe cooperative perception, vehicle trajectory prediction and vehicular communication research.'
        return dict(action=self.answer_action, parts=[dict(answer=text, evidence=[source['id']])])


class InformationRouting(unittest.IsolatedAsyncioTestCase):
    def session(self):
        s = new_session('Maya', ['arash', 'fallah'])
        s['context'] = technical('Tell me about the Lunabotics quadruped.', 'projects-lunabotics')
        s['context']['related_requests'] = []
        return s

    async def test_exact_heard_questions_retrieve_and_answer_despite_bad_contact_labels(self):
        for user in HEARD:
            for act, content in (
                ('SEND', 'NONE'),
                ('RECOMMEND', 'CONTACT'),
                ('RESPOND', 'CONTACT'),
            ):
                with self.subTest(user=user, act=act, content=content):
                    model = WrongDecisionWithAnswer(act, content)
                    out = await Engine(model, Knowledge(ROOT)).turn(self.session(), user)
                    self.assertEqual(model.events, ['select_reference', 'answer'])
                    self.assertEqual(out['act'], 'RESPOND')
                    self.assertEqual(out['content'], 'CONTENT')
                    self.assertIsNone(out['warning'])
                    self.assertEqual(out['handoff'], 'NONE')
                    self.assertIsNone(out['receipt'])
                    self.assertIsNone(out['session']['pending'])
                    self.assertTrue(out['parts'])
                    self.assertTrue(out['sources'])
                    self.assertEqual(out['session']['requests'], [])
                    self.assertNotIn('Would you like me to ask', out['answer'])
                    self.assertNotIn('What question or topic', out['answer'])
                    self.assertEqual(model.answer_schema['properties']['action']['enum'], ['NONE'])
                    self.assertEqual(model.answer_schema['properties']['parts']['minItems'], 1)
                    self.assertEqual(model.packet['supervisor_choices'], {})

    async def test_person_question_cannot_be_misread_as_approval_decline_or_hold(self):
        for act in ('ACCEPT', 'DECLINE', 'HOLD', 'END', 'DISCUSS'):
            with self.subTest(act=act):
                m = WrongDecisionWithAnswer(act, 'NONE')
                out = await Engine(m, Knowledge(ROOT)).turn(self.session(), HEARD[0])
                self.assertIsNone(out['warning'])
                self.assertIn('Liam', out['answer'])
                self.assertEqual(m.events, ['select_reference', 'answer'])
                self.assertFalse(out['session']['ended'])
                self.assertIsNone(out['receipt'])

    async def test_decline_preserves_topic_for_mechanical_followup(self):
        s = self.session()
        before = copy.deepcopy(s['context'])
        engine = Engine(
            SemanticStub(act='RECOMMEND', content='CONTACT', doc='projects-lunabotics'),
            Knowledge(ROOT),
        )
        offered = await engine.turn(s, 'Can someone help answer that question?')
        self.assertIsNotNone(offered['session']['pending'])
        declined = await engine.turn(offered['session'], 'No.')
        self.assertIsNone(declined['session']['pending'])
        self.assertEqual(declined['session']['requests'][-1]['status'], 'DECLINED')
        self.assertEqual(declined['session']['context']['request_text'], before['request_text'])
        engine.model = WrongDecisionWithAnswer()
        answered = await engine.turn(declined['session'], HEARD[0])
        self.assertIn('Liam', answered['answer'])
        self.assertEqual(answered['reference_id'], 'PREVIOUS_REQUEST')
        self.assertIsNone(answered['session']['pending'])
        self.assertEqual(len(answered['session']['requests']), 1)
        self.assertEqual(answered['session']['requests'][-1]['status'], 'DECLINED')

    async def test_cooperative_research_question_after_no_does_not_reoffer(self):
        s = self.session()
        e = Engine(
            SemanticStub(act='RECOMMEND', content='CONTACT', doc='projects-lunabotics'),
            Knowledge(ROOT),
        )
        a = await e.turn(s, 'Can someone help answer that question?')
        b = await e.turn(a['session'], 'No thanks.')
        e.model = WrongDecisionWithAnswer()
        for user in HEARD[3:]:
            out = await e.turn(b['session'], user)
            self.assertTrue(out['parts'])
            self.assertIsNone(out['warning'])
            self.assertEqual(out['reference_id'], 'NONE')
            self.assertIsNone(out['session']['pending'])
            self.assertEqual(len(out['session']['requests']), 1)

    async def test_answer_writer_cannot_add_an_unrequested_offer(self):
        m = WrongDecisionWithAnswer(answer_action='OFFER:H1')
        out = await Engine(m, Knowledge(ROOT)).turn(self.session(), HEARD[0])
        self.assertIn('Liam', out['answer'])
        self.assertIsNone(out['receipt'])
        self.assertIsNone(out['session']['pending'])
        self.assertEqual(out['session']['requests'], [])
        self.assertIn('INVALID_ACTION_DISCARDED', out['diagnostics'])

    async def test_standalone_role_question_works_without_saved_topic(self):
        m = WrongDecisionWithAnswer()
        out = await Engine(m, Knowledge(ROOT)).turn(new_session('Maya', ['arash']), HEARD[1])
        self.assertIsNone(out['warning'])
        self.assertIn('Liam', out['answer'])
        self.assertEqual(m.events, ['select_reference', 'answer'])
        self.assertEqual(out['reference_id'], 'NONE')
        self.assertIsNone(out['session']['pending'])

    async def test_acknowledgement_after_decline_does_not_resurrect_offer(self):
        e = Engine(
            SemanticStub(act='RECOMMEND', content='CONTACT', doc='projects-lunabotics'),
            Knowledge(ROOT),
        )
        a = await e.turn(self.session(), 'Could Arash explain that further?')
        b = await e.turn(a['session'], 'No.')
        for user in ('Okay.', 'Yes.', 'Sure.'):
            with self.subTest(user=user):
                out = await e.turn(b['session'], user)
                self.assertEqual(out['answer'], 'Okay.')
                self.assertIsNone(out['receipt'])
                self.assertIsNone(out['session']['pending'])
                self.assertEqual(len(out['session']['requests']), 1)
                self.assertEqual(out['session']['requests'][0]['status'], 'DECLINED')

    async def test_information_question_expires_pending_offer_without_prompting_again(self):
        e = Engine(
            SemanticStub(act='RECOMMEND', content='CONTACT', doc='projects-lunabotics'),
            Knowledge(ROOT),
        )
        a = await e.turn(self.session(), 'Could Arash explain that further?')
        e.model = WrongDecisionWithAnswer()
        out = await e.turn(a['session'], HEARD[3])
        self.assertEqual(e.model.events, ['pending_reply', 'answer'])
        self.assertIsNone(out['warning'])
        self.assertTrue(out['parts'])
        self.assertIsNone(out['session']['pending'])
        self.assertIsNone(out['receipt'])
        self.assertEqual(out['session']['requests'][0]['status'], 'EXPIRED')
        self.assertNotIn('Would you like', out['answer'])

    async def test_explicit_human_help_and_send_still_work_after_an_answer(self):
        e = Engine(WrongDecisionWithAnswer(), Knowledge(ROOT))
        answered = await e.turn(self.session(), HEARD[0])
        e.model = SemanticStub(act='RECOMMEND', content='CONTACT', doc='projects-lunabotics')
        offered = await e.turn(answered['session'], 'Could Arash explain that further?')
        self.assertIsNotNone(offered['session']['pending'])
        self.assertIsNone(offered['receipt'])
        sent = await e.turn(offered['session'], 'Yes, please ask him.')
        self.assertEqual(sent['receipt']['id'], offered['session']['pending']['id'])
        self.assertEqual(sent['receipt']['person'], 'arash')

    def test_unseen_people_and_work_questions_are_not_consultations(self):
        kb = Knowledge(ROOT)
        s = self.session()
        refs = context.choices(s, kb)
        for user in (
            'Who is responsible for mechanical integration?',
            'Who wrote the trajectory prediction paper?',
            'Does somebody study cooperative perception?',
            'Is there anyone working on robot navigation?',
            'Are there people studying radio communications?',
            'Which team built that robot?',
            'Did the group publish work on automated driving?',
        ):
            with self.subTest(user=user):
                raw = dict(
                    act='RECOMMEND',
                    content='CONTACT',
                    reference='NONE',
                    detail=True,
                    handoff_topic=None,
                    recipient='arash',
                )
                out = controls.normalize(raw, user, s, kb, refs)
                self.assertEqual((out['act'], out['content']), ('RESPOND', 'CONTENT'))

    def test_anyone_requires_a_human_help_predicate_for_recommendation(self):
        kb = Knowledge(ROOT)
        self.assertIsNone(controls.analyze('Does anyone work on vehicular autonomy?', kb.people))
        self.assertIsNone(controls.analyze('Is there anyone working on autonomy?', kb.people))
        for user in (
            'Is there anyone who might know the answer?',
            'Can someone answer that question?',
            'Does anyone know about that?',
        ):
            self.assertEqual(controls.analyze(user, kb.people)['act'], 'RECOMMEND')
