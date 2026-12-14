"""Observed interpretation replay + scripted contact selection; no live model.

These tests prove which question/retrieval/options the next model call receives.
They do not relabel the uploaded failures or claim to measure LLM accuracy.
"""

import copy
import json
import unittest
from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.state import new_session
from test_consultation_context import ROOT, SemanticStub, technical

TRACE = json.loads((ROOT / 'tests/fixtures/atomic_contact.json').read_text())['cases']


class CountingKnowledge(Knowledge):
    def __init__(self):
        super().__init__(ROOT)
        self.queries = []

    async def search(self, query, focus_documents=None, **kwargs):
        self.queries.append((query, focus_documents, kwargs))
        return await super().search(query, focus_documents, **kwargs)


class BoundQuestion(unittest.IsolatedAsyncioTestCase):
    def session(self):
        s = new_session('Maya', ['arash', 'fallah'])
        s['context'] = technical()
        return s

    async def test_observed_correct_references_bind_before_one_subject_search(self):
        for case in TRACE[:4]:
            with self.subTest(case=case['case']):
                self.assertFalse(case['passed_r4'])
                self.assertEqual(case['selection']['issue'], 'CURRENT_TOPIC_REQUIRED')
                self.assertEqual(case['interpreter']['reference'], 'PREVIOUS_REQUEST')

                class Replay(SemanticStub):
                    async def generate(self, messages, schema, seconds, tokens=0, stage='answer'):
                        if stage == 'select_reference':
                            self.calls += 1
                            self.events.append(stage)
                            # Exact observed interpreter output. It already
                            # identified the correct task; there is no new topic.
                            return copy.deepcopy(case['interpreter'])
                        return await super().generate(messages, schema, seconds, tokens, stage)

                doc = case['saved']['documents'][0]
                model = Replay(
                    act=case['interpreter']['act'], content=case['interpreter']['content'], doc=doc
                )
                s = self.session()
                s['context'] = copy.deepcopy(case['context'])
                kb = CountingKnowledge()
                out = await Engine(model, kb).turn(s, case['user'])
                self.assertIsNone(out['error'])
                self.assertEqual(len(kb.queries), 1)
                self.assertEqual(kb.queries[0][2]['original_query'], case['saved']['question'])
                self.assertEqual(kb.queries[0][1], [doc])
                self.assertTrue(kb.queries[0][2]['strict_focus'])
                self.assertEqual(
                    {c['question_id'] for c in model.packet['supervisor_choices'].values()},
                    {'SAVED'},
                )
                self.assertEqual(
                    {c['document'] for c in model.packet['supervisor_choices'].values()}, {doc}
                )
                self.assertEqual(
                    model.packet['question_to_forward']['question'], case['saved']['question']
                )
                req = out['session'].get('pending') or out['session']['requests'][-1]
                self.assertEqual(req['question_context']['question'], case['saved']['question'])
                self.assertEqual(req['documents'], [doc])
                self.assertEqual(model.calls, 2)

    async def test_missing_topic_does_not_search_generic_supervisor_words(self):
        kb = CountingKnowledge()
        m = SemanticStub(question_id=None)
        out = await Engine(m, kb).turn(
            new_session('Maya', ['arash']), 'Could you check with someone for me?'
        )
        self.assertEqual(kb.queries, [])
        self.assertEqual(m.calls, 1)
        self.assertIsNone(out['receipt'])
        self.assertIsNone(out['session']['pending'])
        self.assertIn('What question or topic', out['answer'])
        self.assertTrue(out['ready_for_next_turn'])

    async def test_explicit_current_topic_beats_observed_stale_reference(self):
        m = SemanticStub(question_id='CURRENT', person='fallah', doc='papers-markov-links')
        m.reference = 'PREVIOUS_REQUEST'
        m.topic_quote = 'C-V2X Markov channel modeling'
        kb = CountingKnowledge()
        out = await Engine(m, kb).turn(
            self.session(), 'Ask Dr. Fallah about C-V2X Markov channel modeling.'
        )
        self.assertIsNotNone(out['receipt'])
        self.assertEqual(out['receipt']['person'], 'fallah')
        self.assertEqual(len(kb.queries), 1)
        self.assertNotIn('CAA', kb.queries[0][0])
        self.assertEqual(
            {c['question_id'] for c in m.packet['supervisor_choices'].values()}, {'CURRENT'}
        )
        self.assertNotIn('CAA', json.dumps(out['session']['requests'][-1]['question_context']))

    async def test_unspecified_different_question_requires_clarification_without_search(self):
        m = SemanticStub()
        m.reference = 'NONE'
        kb = CountingKnowledge()
        out = await Engine(m, kb).turn(self.session(), 'Can you ask someone something else?')
        self.assertIsNone(out['receipt'])
        self.assertEqual(m.calls, 1)
        self.assertIsNone(out['session']['pending'])
        self.assertEqual(kb.queries, [])
        self.assertIn('What would you like', out['answer'])

    async def test_explicit_reference_ignores_invented_model_topic(self):
        m = SemanticStub()
        m.reference = 'PREVIOUS_REQUEST'
        m.topic_quote = 'invented material'
        original = m.generate

        async def hallucinated(*args, **kwargs):
            value = await original(*args, **kwargs)
            if 'act' in value:
                value['handoff_topic'] = 'invented material'
            return value

        m.generate = hallucinated
        kb = CountingKnowledge()
        out = await Engine(m, kb).turn(self.session(), 'Ask Arash about this please.')
        self.assertIsNotNone(out['receipt'])
        self.assertEqual(m.calls, 1)
        record = out['session']['requests'][0]
        self.assertEqual(
            record['question_context']['question'], self.session()['context']['request_text']
        )
        self.assertNotIn('invented material', record['question'])

    async def test_new_bound_question_survives_contact_timeout_without_old_topic_returning(self):
        m = SemanticStub(question_id='CURRENT', person='fallah', doc='papers-markov-links')
        m.contact_error = TimeoutError('simulated transport interruption')
        e = Engine(m, CountingKnowledge())
        s = self.session()
        a = await e.turn(s, 'Ask Fallah about C-V2X Markov channel modeling.')
        self.assertIsNone(a['receipt'])
        self.assertTrue(a['ready_for_next_turn'])
        self.assertEqual(
            a['session']['context']['request_text'],
            'Ask Fallah about C-V2X Markov channel modeling.',
        )
        self.assertNotIn('CAA', json.dumps(a['session']['context']))
        e.model = SemanticStub(person='fallah', doc='papers-markov-links')
        b = await e.turn(a['session'], 'Please try asking that again.')
        self.assertIsNotNone(b['receipt'])
        self.assertEqual(b['receipt']['person'], 'fallah')
        self.assertNotIn('CAA', b['session']['requests'][-1]['question'])

    async def test_unavailable_saved_subject_contact_is_not_replaced_with_generic_arash(self):
        s = new_session('Maya', ['arash'])
        s['context'] = technical(
            'What C-V2X erasure-link parameters were used?', 'papers-markov-links'
        )
        s['context']['related_requests'] = []
        m = SemanticStub(person='fallah', doc='papers-markov-links')
        out = await Engine(m, CountingKnowledge()).turn(s, 'Can you ask a supervisor about that?')
        self.assertEqual(m.events, ['select_reference'])  # Document contact is already known.
        self.assertEqual(out['handoff'], 'UNAVAILABLE:fallah')
        self.assertIsNone(out['receipt'])

    async def test_greeting_after_failed_contact_stays_open_and_does_not_retry_task(self):
        m = SemanticStub()
        m.contact_error = TimeoutError('simulated')
        e = Engine(m, CountingKnowledge())
        a = await e.turn(self.session(), 'Please ask that question.')
        m.contact_error = None
        m.act = 'RESPOND'
        m.content = 'NONE'
        m.reference = 'NONE'
        m.events = []
        b = await e.turn(a['session'], 'Hello again.')
        self.assertTrue(b['ready_for_next_turn'])
        self.assertFalse(b['session']['ended'])
        self.assertNotIn('select_contact', m.events)
        self.assertIsNone(b['receipt'])
