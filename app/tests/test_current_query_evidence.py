from test_engine import decision

"""Fault injection: an incorrect context choice must not hide current evidence."""
import copy
import json
from pathlib import Path
import unittest

from fast_agent import context, live_checks
from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.state import new_session
from test_engine import ROOT, FakeModel, answer

PROBE = json.loads((Path(__file__).parent / 'fixtures/evidence_selection.json').read_text())[
    'cases'
]
PRIOR = json.loads((Path(__file__).parent / 'fixtures/conversation_closing.json').read_text())
OVERVIEW = next(e for e in PRIOR['events'] if e['event'] == 'turn_result')['session']['context']


class CurrentEvidenceCannotBeExcluded(unittest.IsolatedAsyncioTestCase):
    async def test_same_recorded_wrong_topic_choice_still_searches_current_words(self):
        k = Knowledge(ROOT)
        current = PROBE[0]['check']['user']
        calls = []
        rank = k.backend._rank

        def traced(query):
            calls.append(query)
            return rank(query)

        k.backend._rank = traced
        session = new_session('Fixture', ['arash', 'fallah'])
        session['context'] = copy.deepcopy(OVERVIEW)

        async def cb(stage, messages, schema):
            if stage == 'select_reference':
                # Keep the exact WRONG selection from the live failure. This
                # regression cannot pass by assuming a better interpretation.
                return decision(purpose='ANSWER', reference=PROBE[0]['state']['reference_id'])
            packet = json.loads(messages[0]['content'].split('\nCURRENT INPUT:\n')[1])
            actual = {r['document'] for r in packet['sources']}
            self.assertIn('papers-convoynext', actual)
            self.assertGreater(len(actual - {'lab-lab-overview', 'papers-convoynext'}), 0)
            self.assertTrue(
                any('CURRENT_QUERY' in r['retrieval_routes'] for r in packet['sources'])
            )
            source = next(r for r in packet['sources'] if r['document'] == 'papers-convoynext')
            return answer(
                'The lab studies vehicular autonomy, including the ConvoyNext testbed.',
                ids=[source['id']],
            )

        out = await Engine(FakeModel(cb), k).turn(session, current)
        self.assertIsNone(out['error'])
        self.assertEqual(out['reference_id'], 'TOPIC_1')
        self.assertEqual(calls[0], current)
        self.assertEqual(len(calls), 2)
        self.assertEqual(out['exclusive_document_filter'], [])
        self.assertEqual(out['model_calls'], 2)
        checks = live_checks.evaluate(live_checks.CASES[1], out, session)
        self.assertTrue(all(checks.values()), checks)

    async def test_wrong_caa_reference_cannot_hide_new_wireless_evidence(self):
        k = Knowledge(ROOT)
        current = 'Do you research channel models?'
        out = await k.search(
            current + '\nReferenced subject: CAA-GMM',
            ['papers-caa-gmm'],
            original_query=current,
            strict_focus=True,
        )
        docs = {r['document'] for r in out['sources']}
        self.assertIn('papers-markov-links', docs)
        self.assertIn('papers-caa-gmm', docs)
        self.assertEqual(out['focus_documents'], [])
        self.assertEqual(out['exclusive_document_filter'], [])

    async def test_true_anaphora_keeps_all_caa_sections_before_generic_hits(self):
        k = Knowledge(ROOT)
        current = 'What is the network architecture it used?'
        out = await k.search(
            current + '\nReferenced subject: CAA-GMM',
            ['papers-caa-gmm'],
            original_query=current,
            strict_focus=True,
        )
        rows = out['sources']
        caa = [r for r in rows if r['document'] == 'papers-caa-gmm']
        self.assertEqual(len(caa), 3)
        self.assertTrue(any('self-attention' in r['text'] for r in caa))
        first_other = next(
            (
                i
                for i, r in enumerate(rows)
                if r['document'] not in ('papers-caa-gmm', 'lab-lab-overview')
            ),
            len(rows),
        )
        self.assertTrue(all(rows.index(r) < first_other for r in caa))
        self.assertTrue(out['current_evidence_retained'])

    async def test_document_explicitly_named_by_visitor_still_excludes_old_subject(self):
        k = Knowledge(ROOT)
        out = await k.search(
            'FS-COD architecture\nReferenced subject: CAA-GMM',
            ['papers-caa-gmm'],
            original_query='FS-COD architecture',
            strict_focus=True,
        )
        self.assertEqual(out['exclusive_document_filter'], ['papers-fscod'])
        self.assertEqual(
            {r['document'] for r in out['sources']}, {'papers-fscod', 'lab-lab-overview'}
        )

    async def test_current_reservations_survive_competing_history_sections(self):
        k = Knowledge(ROOT)
        q = 'Do you research channel models?'
        out = await k.search(
            q + '\nReferenced subject: Lunabotics, ConvoyNext, CAA-GMM',
            ['projects-lunabotics', 'papers-convoynext', 'papers-caa-gmm'],
            original_query=q,
            strict_focus=True,
        )
        required = out['required_current_passages']
        delivered = {r['passage_id'] for r in out['sources']}
        self.assertEqual(len(required), 3)
        self.assertTrue(set(required) <= delivered)
        self.assertTrue(out['current_evidence_retained'])
        self.assertLessEqual(len(out['sources']), 13)
        self.assertLessEqual(sum(len(r['text']) for r in out['sources']), 6400)

    async def test_source_ids_remain_unique_and_contact_choices_bind_after_reordering(self):
        k = Knowledge(ROOT)
        q = 'Who can explain this model?'
        out = await k.search(
            q + '\nReferenced subject: CAA-GMM',
            ['papers-caa-gmm'],
            original_query=q,
            strict_focus=True,
        )
        rows = {r['id']: r for r in out['sources']}
        self.assertEqual(list(rows), ['S' + str(i + 1) for i in range(len(rows))])
        for option in k.handoff_choices(out['sources']).values():
            for sid in option['source_ids']:
                self.assertEqual(rows[sid]['document'], option['document'])
                self.assertIn(option['person'], rows[sid]['contacts'])

    async def test_no_history_needs_only_one_retrieval_query(self):
        k = Knowledge(ROOT)
        rank = k.backend._rank
        calls = []

        def traced(q):
            calls.append(q)
            return rank(q)

        k.backend._rank = traced
        out = await k.search('What research does this lab do?')
        self.assertEqual(calls, ['What research does this lab do?'])
        self.assertEqual(out['scope_mode'], 'CURRENT_PLUS_BACKGROUND')
        self.assertTrue(out['current_evidence_retained'])


class AcceptanceCannotBePassedWithLabelsAlone(unittest.TestCase):
    def baseline(self):
        case = PROBE[0]['check']
        state = copy.deepcopy(PROBE[0]['state'])
        state.update(
            answer=case['answer'],
            parts=[dict(kind='LAB', text=case['answer'], sources=['S1'])],
            session=dict(
                ended=False,
                pending=None,
                requests=[],
                context=dict(user=case['user'], request_text=case['user']),
            ),
        )
        return state

    def test_recorded_exclusive_search_still_fails(self):
        out = self.baseline()
        checks = live_checks.evaluate(live_checks.CASES[1], out, new_session('Fixture', []))
        self.assertFalse(checks['self_contained_search_not_narrowed_by_history'])
        self.assertFalse(checks['independent_evidence_reaches_answer'])

    def test_renaming_scope_without_current_evidence_does_not_pass(self):
        out = self.baseline()
        out['retrieval_scope'] = 'HISTORY_HINT_WITH_CURRENT_SEARCH'
        out['current_query_searched_independently'] = True
        out['exclusive_document_filter'] = []
        checks = live_checks.evaluate(live_checks.CASES[1], out, new_session('Fixture', []))
        self.assertTrue(checks['self_contained_search_not_narrowed_by_history'])
        self.assertFalse(checks['independent_evidence_reaches_answer'])

    def test_fscod_answer_to_caa_question_still_fails(self):
        out = self.baseline()
        out.update(
            answer='FS-COD uses a feature network.',
            sources={'S1': 'papers-fscod:bad'},
            focus_documents=['papers-caa-gmm'],
        )
        checks = live_checks.evaluate(
            dict(caa_scope=True, doc='papers-caa-gmm'), out, new_session('Fixture', [])
        )
        self.assertFalse(checks['no_other_project_answer'])
        self.assertFalse(checks['expected_source'])
        self.assertFalse(checks['no_other_project_citations'])


if __name__ == '__main__':
    unittest.main()
