"""Recorded interpreter decisions, real corpus retrieval, simulated new writes.

These checks reproduce controller failures; they do not claim new live model
answers. The fixture preserves the decisions and contexts from the audio run.
"""

import copy
import json
from pathlib import Path
import unittest
from fast_agent import context, controls
from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.state import new_session

ROOT = Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / 'tests/fixtures/dialogue_controls.json').read_text())['cases']


class CapturedDecision:
    name = 'CAPTURED_DECISION_WITH_SIMULATED_NEW_ANSWER'

    def __init__(self, number, contact=None):
        self.number = number
        self.contact = contact
        self.calls = 0
        self.events = []
        self.packet = {}

    async def generate(self, messages, schema, seconds, tokens=0, stage='answer'):
        self.calls += 1
        self.events.append(stage)
        if stage in ('select_reference', 'pending_reply'):
            return copy.deepcopy(CASES[self.number - 1]['decision'])
        if stage == 'select_contact':
            if self.contact is None:
                return dict(action='NONE')
            p = json.loads(messages[0]['content'].split('\nCURRENT RECORDS:\n')[1])
            key = next(
                k for k, v in p['supervisor_choices'].items() if v['document'] == self.contact
            )
            return dict(
                action=next(
                    a for a in schema['properties']['action']['enum'] if a.endswith(':' + key)
                )
            )
        self.packet = json.loads(messages[0]['content'].split('\nCURRENT INPUT:\n')[1])
        return dict(
            action='NONE',
            parts=[
                dict(
                    answer='That detail is not specified in the available records.',
                    evidence='UNKNOWN',
                )
            ],
        )


def before(number, available=('arash', 'fallah')):
    s = new_session('Maya', available)
    if number > 1:
        s['context'] = copy.deepcopy(CASES[number - 2]['context'])
    return s


class DialogueControls(unittest.IsolatedAsyncioTestCase):
    def test_recorded_operation_and_reference_corrections(self):
        kb = Knowledge(ROOT)
        expected = {
            2: ('RESPOND', 'TOPIC_2'),
            3: ('SEND', 'NONE'),
            10: ('RESPOND', 'TOPIC_1'),
            13: ('SEND', 'PREVIOUS_REQUEST'),
            22: ('RESPOND', 'PREVIOUS_REQUEST'),
            25: ('RECOMMEND', 'PREVIOUS_REQUEST'),
            27: ('RESPOND', 'PREVIOUS_REQUEST'),
            28: ('RESPOND', 'PREVIOUS_REQUEST'),
            35: ('RECOMMEND', 'PREVIOUS_REQUEST'),
        }
        for n, want in expected.items():
            with self.subTest(turn=n):
                case = CASES[n - 1]
                s = before(n)
                out = controls.normalize(
                    case['decision'], case['user'], s, kb, context.choices(s, kb)
                )
                self.assertEqual((out['act'], out['reference']), want)

    async def test_current_excavation_question_is_sent_in_one_turn(self):
        s = before(3)
        m = CapturedDecision(3, 'projects-lunabotics')
        out = await Engine(m, Knowledge(ROOT)).turn(s, CASES[2]['user'])
        self.assertIsNone(out['warning'])
        self.assertIsNotNone(out['receipt'])
        self.assertIsNone(out['session']['pending'])
        request = out['session']['requests'][-1]
        self.assertIn('details of the excavation tools', request['question_context']['question'])
        self.assertNotIn('What type of projects', request['question'])
        self.assertEqual(request['documents'], ['projects-lunabotics'])
        self.assertEqual(m.events, ['select_reference', 'select_contact'])

    async def test_fscod_count_retains_subject_then_sends_exact_question(self):
        m = CapturedDecision(10)
        e = Engine(m, Knowledge(ROOT))
        a = await e.turn(before(10), CASES[9]['user'])
        self.assertIsNone(a['warning'])
        self.assertEqual(a['session']['context']['request_documents'], ['papers-fscod'])
        e.model = CapturedDecision(11)
        b = await e.turn(a['session'], CASES[10]['user'])
        self.assertIsNone(b['warning'])
        self.assertIsNotNone(b['receipt'])
        request = b['session']['requests'][-1]
        self.assertEqual(request['question_context']['question'], CASES[9]['user'])
        self.assertEqual(request['documents'], ['papers-fscod'])
        self.assertNotIn('Lunabotics', request['question'])

    async def test_availability_uses_session_and_does_not_replace_question(self):
        e = Engine(CapturedDecision(10), Knowledge(ROOT))
        a = await e.turn(before(10, ('arash',)), CASES[9]['user'])
        old = copy.deepcopy(a['session']['context'])
        e.model = CapturedDecision(12)
        b = await e.turn(a['session'], CASES[11]['user'])
        self.assertIsNone(b['error'])
        self.assertIsNone(b['warning'])
        self.assertIn('Dr. Arash Raftari', b['answer'])
        self.assertNotIn('Fallah', b['answer'])
        self.assertEqual(b['model_calls'], 0)
        self.assertEqual(b['retrieval_mode'], 'NOT_REQUESTED')
        self.assertEqual(b['session']['context'], old)
        e.model = CapturedDecision(13)
        c = await e.turn(b['session'], CASES[12]['user'])
        self.assertIsNotNone(c['receipt'])
        self.assertEqual(c['receipt']['person'], 'arash')
        self.assertEqual(
            c['session']['requests'][-1]['question_context']['question'], CASES[9]['user']
        )

    async def test_availability_keeps_pending_offer_and_empty_roster_is_honest(self):
        from test_engine import offered

        s = offered()
        s['available'] = []
        m = CapturedDecision(12)
        out = await Engine(m, Knowledge(ROOT)).turn(s, 'Which supervisors are available now?')
        self.assertIsNone(out['warning'])
        self.assertIn('No supervisor is marked available', out['answer'])
        self.assertEqual(out['session']['pending'], s['pending'])
        self.assertEqual(out['session']['context'], s['context'])
        self.assertEqual(m.calls, 0)
        self.assertIsNone(out['receipt'])

    async def test_did_followup_retrieves_adaptive_control_context(self):
        m = CapturedDecision(22)
        out = await Engine(m, Knowledge(ROOT)).turn(before(22), CASES[21]['user'])
        self.assertIsNone(out['warning'])
        self.assertIn('What is adaptive control?', out['resolved_question'])
        self.assertEqual(out['reference_id'], 'PREVIOUS_REQUEST')
        self.assertIn('adaptive control', m.packet['resolved_visitor_request'])

    async def test_recorded_talk_to_questions_recommend_for_current_subject(self):
        for n, doc, phrase in (
            (25, 'papers-control-centric', 'Cruise Control'),
            (35, 'papers-markov-links', 'CV2X'),
        ):
            with self.subTest(turn=n):
                m = CapturedDecision(n, doc)
                out = await Engine(m, Knowledge(ROOT)).turn(before(n), CASES[n - 1]['user'])
                self.assertIsNone(out['warning'])
                self.assertIsNone(out['receipt'])
                request = out['session']['pending']
                self.assertIsNotNone(request)
                self.assertEqual(request['person'], 'fallah')
                self.assertEqual(request['documents'], [doc])
                self.assertIn(phrase, request['question'])
                self.assertNotIn('Lunabotics', request['question'])
                self.assertEqual(m.events, ['select_reference', 'select_contact'])

    async def test_unavailable_expert_is_not_replaced_with_unrelated_available_person(self):
        m = CapturedDecision(25, 'papers-control-centric')
        out = await Engine(m, Knowledge(ROOT)).turn(before(25, ('arash',)), CASES[24]['user'])
        self.assertEqual(out['handoff'], 'UNAVAILABLE:fallah')
        self.assertIsNone(out['receipt'])
        self.assertIsNone(out['session']['pending'])
        self.assertNotIn('Lunabotics', out['answer'])

    async def test_prediction_followup_writer_receives_current_project(self):
        m = CapturedDecision(27)
        out = await Engine(m, Knowledge(ROOT)).turn(before(27), CASES[26]['user'])
        self.assertIsNone(out['warning'])
        self.assertIn('Cooperative Adoptive Cruise Control', m.packet['resolved_visitor_request'])
        self.assertNotIn('Lunabotics', m.packet['resolved_visitor_request'])

    def test_unseen_request_wording_and_conditional_boundary(self):
        k = Knowledge(ROOT)
        s = before(10)
        refs = context.choices(s, k)
        raw = CASES[12]['decision']
        for user in (
            'Well, could you ask that from someone?',
            'So, please ask Arash that question.',
            'I would like to know the actuator mass. Could you ask the supervisor?',
            'I want to know if the actuator tolerates dust. Could you ask the supervisor?',
        ):
            with self.subTest(user=user):
                out = controls.normalize(raw, user, s, k, refs)
                self.assertEqual(out['act'], 'SEND')
        for user in (
            'If I decide later, can you ask the supervisor?',
            'I want to know the details only if I return. Can you ask the supervisor?',
            'He said, can you ask the supervisor?',
        ):
            with self.subTest(user=user):
                self.assertNotEqual(controls.normalize(raw, user, s, k, refs)['act'], 'SEND')

    def test_new_named_question_still_drops_old_reference(self):
        k = Knowledge(ROOT)
        s = before(10)
        refs = context.choices(s, k)
        raw = dict(CASES[9]['decision'], reference='TOPIC_1')
        out = controls.normalize(raw, 'What is CAA-GMM?', s, k, refs)
        self.assertEqual((out['act'], out['reference']), ('RESPOND', 'NONE'))


if __name__ == '__main__':
    unittest.main()
