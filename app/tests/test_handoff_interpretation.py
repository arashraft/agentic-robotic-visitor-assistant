"""Captured interpretation replay + executor contracts, not live LLM accuracy."""

import copy
import json
import unittest
from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.state import new_session
from test_consultation_context import ROOT, SemanticStub, technical

CASES = {
    c['case']: c
    for c in json.loads((ROOT / 'tests/fixtures/handoff_interpretation.json').read_text())['cases']
}


class Replay(SemanticStub):
    def __init__(self, case):
        super().__init__()
        self.case = case

    async def generate(self, messages, schema, seconds, tokens=0, stage='answer'):
        if stage in ('pending_reply', 'select_reference'):
            self.calls += 1
            self.events.append(stage)
            return copy.deepcopy(self.case['interpreter'])
        if stage == 'select_contact':
            self.calls += 1
            self.events.append(stage)
            packet = json.loads(messages[0]['content'].split('\nCURRENT RECORDS:\n')[1])
            # Replay the selected expert/document. fixes the operation in the
            # schema, so the old model's OFFER/ASK vote is deliberately NOT used.
            for h, c in packet['supervisor_choices'].items():
                if (c['person'], c['document']) == (
                    self.case['contact']['person'],
                    self.case['contact']['document'],
                ):
                    choices = [
                        a for a in schema['properties']['action']['enum'] if a.endswith(':' + h)
                    ]
                    assert len(choices) == 1
                    return {'action': choices[0]}
            return {'action': 'NONE'}
        return await super().generate(messages, schema, seconds, tokens, stage)


class InterpretationContracts(unittest.IsolatedAsyncioTestCase):
    def session(self):
        s = new_session('Maya', ['arash', 'fallah'])
        s['context'] = technical()
        return s

    async def offered(self):
        e = Engine(SemanticStub(act='RECOMMEND', content='CONTACT'), Knowledge(ROOT))
        result = await e.turn(self.session(), 'Who could answer that question?')
        self.assertIsNotNone(result['session']['pending'])
        return e, result['session']

    async def test_recorded_direct_requests_keep_correct_expert_without_second_consent_vote(self):
        for label in [
            'CAA layers: explicit ask',
            'CAA architecture: more details',
            'Explicit new topic and person',
            'Fresh explicit question',
            'Saved C-V2X question selects its expert',
            'New project excludes old subject',
        ]:
            with self.subTest(case=label):
                case = CASES[label]
                s = self.session()
                s['context'] = case['context']
                out = await Engine(Replay(case), Knowledge(ROOT)).turn(s, case['user'])
                self.assertIsNotNone(out['receipt'])
                self.assertIsNone(out['session']['pending'])
                r = out['session']['requests'][-1]
                self.assertEqual(r['person'], case['contact']['person'])
                self.assertIn(case['contact']['document'], r['documents'])
                self.assertEqual(
                    out['model_calls'],
                    (
                        1
                        if label
                        in (
                            'Saved C-V2X question selects its expert',
                            'New project excludes old subject',
                        )
                        else 2
                    ),
                )

    async def test_recorded_approvals_submit_original_packet_once_without_rag_or_contact_call(self):
        labels = [
            'Already queued: different approval wording',
            'Accept the FS-COD offer',
            'CAA architecture: confirmation or queued acknowledgment',
        ]
        for label in labels:
            with self.subTest(case=label):
                case = CASES[label]
                s = self.session()
                s['context'] = case['context']
                pending = copy.deepcopy(case['pending'])
                self.assertIsNotNone(pending)
                s['pending'] = copy.deepcopy(pending)
                s['requests'] = [copy.deepcopy(pending)]
                model = Replay(case)
                kb = Knowledge(ROOT)

                async def forbidden(*a, **k):
                    raise AssertionError('Approval must not retrieve')

                kb.search = forbidden
                out = await Engine(model, kb).turn(s, case['user'])
                self.assertEqual(model.events, ['pending_reply'])
                self.assertEqual(out['receipt']['id'], pending['id'])
                actual = out['session']['requests'][0]
                self.assertEqual(actual['question'], pending['question'])
                self.assertEqual(actual['question_context'], pending['question_context'])
                self.assertIsNone(out['session']['pending'])
                self.assertEqual(len(out['session']['requests']), 1)

    async def test_explicit_approval_cannot_be_redirected_by_hallucinated_model_topic(self):
        e, s = await self.offered()
        m = SemanticStub(act='SEND', question_id='CURRENT')
        m.topic_quote = 'nonexistent different experiment'
        e.model = m
        r = await e.turn(s, 'Yes, please.')
        self.assertEqual(r['receipt']['id'], s['pending']['id'])
        self.assertIsNone(r['session']['pending'])
        self.assertEqual(r['session']['requests'][0]['question'], s['pending']['question'])
        self.assertEqual(r['model_calls'], 1)
        self.assertTrue(r['ready_for_next_turn'])

    async def test_new_topic_while_offer_pending_creates_separate_question(self):
        e, s = await self.offered()
        old = copy.deepcopy(s['pending'])
        m = SemanticStub(question_id='CURRENT', person='fallah', doc='papers-markov-links')
        m.topic_quote = 'C-V2X'
        e.model = m
        r = await e.turn(s, 'Ask Fallah about C-V2X channel parameters instead.')
        self.assertIsNotNone(r['receipt'])
        self.assertNotEqual(r['receipt']['id'], old['id'])
        self.assertEqual(r['receipt']['person'], 'fallah')
        self.assertNotIn('CAA', r['session']['requests'][-1]['question'])
        self.assertEqual(r['session']['requests'][0]['question'], old['question'])

    async def test_changed_recipient_does_not_approve_original_person(self):
        e, s = await self.offered()
        old = copy.deepcopy(s['pending'])

        class Recipient(SemanticStub):
            async def generate(self, *args, **kwargs):
                r = await super().generate(*args, **kwargs)
                if 'act' in r:
                    r['recipient'] = 'fallah'
                return r

        e.model = Recipient(person='fallah')
        r = await e.turn(s, 'Please ask Fallah instead.')
        self.assertIsNotNone(r['receipt'])
        self.assertEqual(r['receipt']['person'], 'fallah')
        self.assertNotEqual(r['receipt']['id'], old['id'])
        self.assertEqual(r['session']['requests'][0]['status'], 'EXPIRED')
        self.assertEqual(
            r['session']['requests'][-1]['question_context']['question'],
            old['question_context']['question'],
        )

    async def test_explicit_unavailable_recipient_cannot_be_replaced(self):
        class Recipient(SemanticStub):
            async def generate(self, *args, **kwargs):
                r = await super().generate(*args, **kwargs)
                if 'act' in r:
                    r['recipient'] = 'fallah'
                return r

        s = self.session()
        s['available'] = ['arash']
        r = await Engine(Recipient(person='fallah'), Knowledge(ROOT)).turn(
            s, 'Please ask Fallah about that.'
        )
        self.assertIsNone(r['receipt'])
        self.assertEqual(r['handoff'], 'UNAVAILABLE:fallah')

    async def test_approval_remains_subject_to_availability(self):
        e, s = await self.offered()
        s['available'] = []
        e.model = SemanticStub(act='SEND')
        r = await e.turn(s, 'Please do.')
        self.assertIsNone(r['receipt'])
        self.assertEqual(r['session']['requests'][0]['status'], 'UNAVAILABLE')

    async def test_decline_and_next_question_continue(self):
        e, s = await self.offered()
        e.model = SemanticStub(act='DECLINE')
        r = await e.turn(s, 'No, leave it.')
        self.assertIsNone(r['receipt'])
        self.assertIsNone(r['session']['pending'])
        e.model = SemanticStub(act='RESPOND', content='CONTENT')
        e.model.reference = 'NONE'
        next_turn = await e.turn(r['session'], 'Explain inverse kinematics.')
        self.assertTrue(next_turn['parts'])
        self.assertFalse(next_turn['session']['ended'])
        self.assertEqual(next_turn['reference_id'], 'NONE')

    async def test_corrupt_pending_record_does_not_create_a_receipt(self):
        e, s = await self.offered()
        s['requests'] = []
        e.model = SemanticStub(act='SEND')
        r = await e.turn(s, 'Go ahead.')
        self.assertIsNone(r['receipt'])
        self.assertIsNone(r['session']['pending'])
        self.assertTrue(r['ready_for_next_turn'])
