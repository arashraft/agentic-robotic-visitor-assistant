"""Observed false-positive and empty-question regressions, no live LLM."""

import copy
import unittest
from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.state import new_session
from fast_agent import consultation
from test_consultation_context import ROOT, SemanticStub, technical


class HandoffFalsePositives(unittest.IsolatedAsyncioTestCase):
    def session(self):
        s = new_session('Maya', ['arash', 'fallah'])
        s['context'] = technical()
        return s

    async def test_new_topic_ignores_incorrect_previous_question_reference(self):
        m = SemanticStub(question_id='CURRENT', person='fallah', doc='papers-markov-links')
        m.reference = 'PREVIOUS_REQUEST'
        result = await Engine(m, Knowledge(ROOT)).turn(
            self.session(), 'Ask Dr. Fallah about C-V2X Markov channel modeling.'
        )
        self.assertIsNotNone(result['receipt'])
        r = result['session']['requests'][-1]
        self.assertEqual(r['question'], 'Ask Dr. Fallah about C-V2X Markov channel modeling.')
        self.assertEqual(r['question_context']['related_questions'], [])
        self.assertEqual(r['question_context']['documents'], [])
        self.assertNotIn('CAA', str(r['question_context']))
        self.assertNotIn('full_request', m.packet)
        self.assertEqual(r['person'], 'fallah')

    async def test_no_question_is_not_created_from_a_robot_capability_record(self):
        class Missing(SemanticStub):
            async def generate(self, messages, schema, seconds, tokens=320, stage='answer'):
                if stage == 'select_contact':
                    self.calls += 1
                    # A robot capability record is not a supplied topic.
                    action = next(a for a in schema['properties']['action']['enum'] if a != 'NONE')
                    return dict(topic_quote='', action=action)
                return await super().generate(messages, schema, seconds, tokens, stage)

        out = await Engine(Missing(), Knowledge(ROOT)).turn(
            new_session('Maya', ['arash']), 'Can you ask a supervisor?'
        )
        self.assertIsNone(out['receipt'])
        self.assertIsNone(out['session']['pending'])
        self.assertEqual(out['session']['requests'], [])
        self.assertIn('What question or topic', out['answer'])
        self.assertTrue(out['ready_for_next_turn'])

    async def test_bare_action_response_cannot_create_an_unbound_question(self):
        class RecordedModel(SemanticStub):
            async def generate(self, messages, schema, seconds, tokens=320, stage='answer'):
                if stage == 'select_contact':
                    self.calls += 1
                    return dict(
                        action=next(
                            a for a in schema['properties']['action']['enum'] if a != 'NONE'
                        )
                    )
                return await super().generate(messages, schema, seconds, tokens, stage)

        out = await Engine(RecordedModel(), Knowledge(ROOT)).turn(
            new_session('Maya', ['arash']), 'Can you ask a supervisor?'
        )
        self.assertEqual(out['session']['requests'], [])
        self.assertIn('What question or topic', out['answer'])
        self.assertFalse(out['session']['ended'])
        self.assertIsNone(out['error'])

    async def test_explicit_question_survives_missing_model_topic_and_retry_is_deduplicated(self):
        m = SemanticStub(question_id='CURRENT', person='fallah', doc='papers-markov-links')
        m.topic_quote = ''
        engine = Engine(m, Knowledge(ROOT))
        user = 'Ask Fallah about C-V2X Markov channel modeling.'
        first = await engine.turn(self.session(), user)
        self.assertIsNotNone(first['receipt'])
        self.assertEqual(first['session']['requests'][0]['question'], user)
        m.topic_quote = 'C-V2X Markov channel modeling'
        second = await engine.turn(first['session'], user)
        self.assertIsNone(second['receipt'])
        self.assertTrue(second['ready_for_next_turn'])
        self.assertEqual(len(second['session']['requests']), 1)
        self.assertEqual(second['existing_request_id'], first['receipt']['id'])

    async def test_approval_classified_as_send_reuses_identical_offered_request(self):
        m = SemanticStub(act='RESPOND', content='CONTACT')
        engine = Engine(m, Knowledge(ROOT))
        first = await engine.turn(self.session(), 'Can someone answer that question?')
        offered = copy.deepcopy(first['session']['pending'])
        m.act = 'SEND'
        m.content = 'NONE'
        m.question_id = 'PENDING'
        second = await engine.turn(first['session'], 'Okay, do it then.')
        self.assertIsNotNone(second['receipt'])
        self.assertEqual(second['receipt']['id'], offered['id'])
        self.assertEqual(len(second['session']['requests']), 1)
        self.assertEqual(second['session']['requests'][0]['question'], offered['question'])
        self.assertEqual(
            second['session']['requests'][0]['question_context'], offered['question_context']
        )
        self.assertIsNone(second['session']['pending'])

    def test_redundant_question_id_cannot_rebind_an_atomic_choice(self):
        bound = {'question': 'saved task'}
        state = dict(
            user='Ask about C-V2X',
            consultation_questions={'SAVED': bound},
            bound_consultation=bound,
            handoffs={'H1': {'question_id': 'SAVED'}},
        )
        self.assertEqual(
            consultation.checked_selection(
                dict(question_id='CURRENT', topic_quote='C-V2X', action='ASK:H1'), state
            ),
            ('ASK:H1', None),
        )

    def test_unseen_current_topics_are_not_gated_by_kb_aliases(self):
        bound = {'question': 'Ask Arash whether the actuator tolerates abrasive dust.'}
        state = dict(
            user=bound['question'],
            bound_consultation=bound,
            consultation_questions={'CURRENT': bound},
            handoffs={'H1': {'question_id': 'CURRENT'}},
        )
        action, issue = consultation.checked_selection(
            dict(topic_quote='abrasive dust', action='ASK:H1'), state
        )
        self.assertEqual(action, 'ASK:H1')
        self.assertIsNone(issue)
