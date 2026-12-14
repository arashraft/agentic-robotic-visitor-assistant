"""Execution/provenance regressions; these are not a substitute for the live model."""

import unittest
from fast_agent import consultation
from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.state import new_session
from test_consultation_context import ROOT, SemanticStub, technical


class AtomicContact(unittest.IsolatedAsyncioTestCase):
    async def test_saved_question_does_not_need_a_second_id_or_current_topic_quote(self):
        class OneChoice(SemanticStub):
            async def generate(self, *args, **kwargs):
                out = await super().generate(*args, **kwargs)
                if 'action' in out:
                    out = {'action': out['action']}
                return out

        s = new_session('Maya', ['arash', 'fallah'])
        s['context'] = technical()
        m = OneChoice()
        r = await Engine(m, Knowledge(ROOT)).turn(s, 'Can you ask that question from a supervisor?')
        self.assertIsNotNone(r['receipt'])
        self.assertEqual(r['model_calls'], 2)
        request = r['session']['requests'][-1]
        self.assertEqual(request['question_id'], 'SAVED')
        self.assertIn('number of layers', request['question'])
        self.assertIn('CAA GMM', request['question'])
        self.assertEqual(request['documents'], ['papers-caa-gmm'])

    async def test_handoff_menu_cannot_switch_the_person_of_an_existing_offer(self):
        s = new_session('Maya', ['arash', 'fallah'])
        s['context'] = technical()
        m = SemanticStub(act='RESPOND', content='CONTACT')
        e = Engine(m, Knowledge(ROOT))
        offered = await e.turn(s, 'Can someone answer that question?')
        m.act = 'SEND'
        m.content = 'NONE'
        m.question_id = 'PENDING'
        sent = await e.turn(offered['session'], 'Okay, do it then.')
        self.assertEqual(m.events.count('select_contact'), 1)  # The original offer only.
        self.assertEqual(sent['model_calls'], 1)
        self.assertEqual(sent['receipt']['person'], 'arash')
        self.assertEqual(sent['receipt']['id'], offered['session']['pending']['id'])

    async def test_compact_model_input_preserves_saved_words_and_source_contact_ownership(self):
        s = new_session('Maya', ['arash', 'fallah'])
        s['context'] = technical()
        m = SemanticStub()
        await Engine(m, Knowledge(ROOT)).turn(s, 'Please ask someone about that.')
        saved = m.packet['question_to_forward']
        self.assertEqual(saved['question'], s['context']['request_text'])
        self.assertEqual(saved['earlier_visitor_questions'], s['context']['related_requests'])
        self.assertNotIn('previous_assistant_answer', saved)
        for h in m.packet['supervisor_choices'].values():
            self.assertIn(h['person'], m.packet['contact_documents'][h['document']]['contacts'])
            self.assertNotIn('question', h)

    def test_unknown_selection_cannot_execute(self):
        s = dict(user='Ask a supervisor', handoffs={}, consultation_questions={'SAVED': {}})
        self.assertEqual(
            consultation.checked_selection({'action': 'ASK:H999', 'topic_quote': ''}, s),
            ('NONE', 'INVALID_QUESTION_SELECTION'),
        )

    def test_contact_selection_cannot_rebind_question_after_retrieval(self):
        bound = {'question': 'the bound task'}
        s = dict(
            user='Ask a supervisor',
            handoffs={'H1': {'question_id': 'CURRENT'}, 'H2': {'question_id': 'SAVED'}},
            consultation_questions={'CURRENT': {'question': 'unbound'}, 'SAVED': bound},
            bound_consultation=bound,
        )
        action, reason = consultation.checked_selection({'action': 'ASK:H1'}, s)
        self.assertEqual(action, 'NONE')
        self.assertEqual(reason, 'INVALID_QUESTION_SELECTION')

    async def test_unanchored_question_with_no_model_contact_is_preserved(self):
        s = new_session('Maya', ['arash'])
        s['context'] = technical()
        s['context'].update(documents=[], request_documents=[], anchor_documents=[])
        e = Engine(SemanticStub(question_id=None), Knowledge(ROOT))
        r = await e.turn(s, 'Can someone answer that question?')
        self.assertIsNone(r['receipt'])
        self.assertFalse(r['session']['ended'])
        self.assertEqual(r['session']['context'], s['context'])
        e.model = SemanticStub()
        next_turn = await e.turn(r['session'], 'Please ask Arash about that.')
        self.assertIsNotNone(next_turn['receipt'])
