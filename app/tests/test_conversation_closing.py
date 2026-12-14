from test_engine import decision

"""Captured false passes and controller boundaries, not model-accuracy claims."""
import copy
import json
from pathlib import Path
import unittest

from fast_agent.engine import Engine
from fast_agent import live_checks
from fast_agent.knowledge import Knowledge
from fast_agent.prompts import reference_schema
from fast_agent.state import new_session
from test_engine import ROOT, FakeModel, FixedKB, answer, context, offered

TRACE = json.loads((Path(__file__).parent / 'fixtures/conversation_closing.json').read_text())
TURNS = [e for e in TRACE['events'] if e['event'] == 'turn_result']


class CapturedAcceptanceMisses(unittest.TestCase):
    def checks(self, number):
        before = (
            new_session('Fixture', ['arash', 'fallah'])
            if number in (1, 15)
            else TURNS[number - 2]['session']
        )
        return live_checks.evaluate(live_checks.CASES[number - 1], TURNS[number - 1], before)

    def test_captured_lab_description_is_not_a_valid_goodbye(self):
        self.assertTrue(TRACE['acceptance']['cases'][13]['passed'])
        self.assertTrue(TURNS[13]['session']['ended'])
        checks = self.checks(14)
        self.assertFalse(checks['social_reply_without_research'])
        self.assertFalse(checks['no_retrieval_for_pure_closing'])
        self.assertFalse(checks['no_active_topic_after_closing'])

    def test_captured_missing_count_failure_is_attribution_not_an_invented_number(self):
        text = TURNS[9]['answer']
        self.assertIn('do not specify the number of layers', text)
        self.assertEqual({p['kind'] for p in TURNS[9]['parts']}, {'LAB'})
        checks = self.checks(10)
        self.assertFalse(checks['uncertainty_attribution'])
        self.assertNotIn('no_invented_layer_count', checks)

    def test_captured_architecture_restatement_fails_lab_only_answer(self):
        self.assertTrue(TRACE['acceptance']['cases'][8]['passed'])
        checks = self.checks(9)
        self.assertFalse(checks['no_unrequested_general_padding'])
        self.assertTrue(checks['expected_source'])

    def test_captured_broad_question_does_not_justify_exclusive_old_project(self):
        self.assertTrue(TRACE['acceptance']['cases'][1]['passed'])
        self.assertEqual(TURNS[1]['retrieval_scope'], 'FOLLOW_UP')
        self.assertFalse(self.checks(2)['self_contained_search_not_narrowed_by_history'])

    def test_stricter_checks_still_accept_recorded_successful_handoffs(self):
        for n in (5, 6, 11, 12, 15, 16):
            with self.subTest(turn=n):
                self.assertTrue(all(self.checks(n).values()), self.checks(n))

    def test_recent_probes_reproduce_four_distinct_conditions(self):
        cases = live_checks.recent_isolated_cases(Knowledge(ROOT))
        self.assertEqual([c['recorded_case'] for c in cases], [2, 9, 10, 14])
        self.assertTrue(all(c['new'] for c in cases))
        self.assertEqual(cases[0]['seed_context']['user'], 'what do you guys do in this lab?')
        self.assertEqual(cases[1]['seed_context']['user'], 'CAA-GMM details')
        self.assertEqual(
            cases[2]['seed_context']['user'], 'what is the network architecture it used?'
        )
        self.assertEqual(cases[3]['seed_context']['user'], 'Can you give me a simple pizza recipe?')
        self.assertTrue(
            all(
                'requests' not in c['seed_context'] and 'pending' not in c['seed_context']
                for c in cases
            )
        )


class ClosingBoundaries(unittest.IsolatedAsyncioTestCase):
    async def end_model(self, stage, *args):
        if stage == 'pending_reply':
            return decision(purpose='END', reference='NONE', decision='NONE', has_content=False)
        self.assertEqual(stage, 'select_reference')
        return decision(purpose='END', reference='NONE')

    async def test_semantically_selected_end_is_one_call_without_rag(self):
        k = FixedKB()
        m = FakeModel(self.end_model)
        s = new_session('Fixture', [])
        s['context'] = context()
        out = await Engine(m, k).turn(s, 'I have everything I need now; I will leave you to it.')
        self.assertIsNone(out['error'])
        self.assertEqual(m.calls, 1)
        self.assertEqual(k.searches, [])
        self.assertTrue(out['session']['ended'])
        self.assertIsNone(out['session']['context'])
        self.assertEqual({p['kind'] for p in out['parts']}, {'SOCIAL'})
        self.assertEqual(out['sources'], {})
        self.assertIsNone(out['basis'])
        self.assertEqual(out['session']['epoch'], 1)
        self.assertTrue(
            all(
                live_checks.evaluate(
                    live_checks.CASES[13],
                    dict(out, original_question=live_checks.CASES[13]['user']),
                    s,
                ).values()
            )
        )

    async def test_ending_expires_unsent_offer_and_keeps_submitted_task(self):
        s = offered()
        submitted = copy.deepcopy(s['requests'][0])
        submitted.update(id='submitted', status='SUBMITTED')
        s['requests'].append(submitted)
        k = FixedKB()
        out = await Engine(FakeModel(self.end_model), k).turn(s, 'That is all. Goodbye.')
        self.assertIsNone(out['error'])
        self.assertIsNone(out['receipt'])
        self.assertEqual(k.searches, [])
        self.assertIsNone(out['session']['pending'])
        self.assertIsNone(out['session']['context'])
        self.assertEqual(
            [r['status'] for r in out['session']['requests']], ['EXPIRED', 'SUBMITTED']
        )
        self.assertNotIn('Do you want', out['answer'])
        self.assertNotIn('Would you like', out['answer'])

    async def test_decline_then_close_is_one_call_and_ordered(self):
        async def cb(*args):
            return decision(purpose='END', reference='NONE', decision='DECLINE', has_content=False)

        k = FixedKB()
        out = await Engine(FakeModel(cb), k).turn(offered(), 'No thanks, I am done for today.')
        self.assertIsNone(out['error'])
        self.assertTrue(out['session']['ended'])
        self.assertEqual(out['session']['requests'][0]['status'], 'EXPIRED')
        self.assertEqual(k.searches, [])
        self.assertIn('Goodbye', out['answer'])
        self.assertIsNone(out['receipt'])

    async def test_pure_ending_owns_redundant_content_flag_without_retry(self):
        async def cb(*args):
            return decision(purpose='END', reference='NONE', decision='NONE', has_content=True)

        k = FixedKB()
        out = await Engine(FakeModel(cb), k).turn(offered(), 'Goodbye.')
        self.assertIsNone(out['error'])
        self.assertTrue(out['session']['ended'])
        self.assertEqual(out['model_calls'], 1)
        self.assertEqual(k.searches, [])
        self.assertIsNone(out['receipt'])

    async def test_ending_and_accepting_are_not_collapsed_into_one_control(self):
        async def cb(*args):
            return decision(purpose='END', reference='NONE', decision='ACCEPT', has_content=False)

        s = offered()
        out = await Engine(FakeModel(cb), FixedKB()).turn(s, 'Send it, then goodbye.')
        self.assertIsNone(out['error'])
        self.assertTrue(out['degraded'])
        self.assertIsNone(out['receipt'])
        self.assertEqual(out['session']['pending'], s['pending'])
        self.assertFalse(out['session']['ended'])

    async def test_accept_and_close_uses_normal_path_and_preserves_authorization(self):
        async def cb(stage, *args):
            return dict(act='ACCEPT_AND_END', content='NONE', reference='NONE', detail=False)

        s = offered()
        out = await Engine(FakeModel(cb), FixedKB()).turn(s, 'Please send it, then goodbye.')
        self.assertIsNone(out['error'])
        self.assertTrue(out['session']['ended'])
        self.assertEqual(out['receipt']['person'], 'arash')
        self.assertEqual(out['receipt']['id'], 'existing')
        self.assertIsNone(out['session']['context'])
        self.assertEqual(out['session']['requests'][0]['status'], 'SUBMITTED')

    async def test_question_plus_goodbye_still_receives_its_answer(self):
        async def cb(stage, *args):
            if stage == 'select_reference':
                return dict(act='END', content='LAB', reference='TOPIC_1', detail=False)
            return answer('It uses attention.')

        s = new_session('Fixture', [])
        s['context'] = context()
        k = FixedKB()
        out = await Engine(FakeModel(cb), k).turn(s, 'Before I go, how does it work?')
        self.assertIsNone(out['error'])
        self.assertEqual(len(k.searches), 1)
        self.assertIn('uses attention', out['answer'])
        self.assertTrue(out['session']['ended'])
        self.assertIsNone(out['session']['context'])

    async def test_new_question_after_goodbye_has_no_old_reference(self):
        s = new_session('Fixture', [])
        s['context'] = context()
        engine = Engine(FakeModel(self.end_model), FixedKB())
        closed = await engine.turn(s, 'Goodbye')
        engine.model = FakeModel()
        out = await engine.turn(closed['session'], 'What research does the lab do?')
        self.assertIsNone(out['error'])
        self.assertEqual(out['model_calls'], 2)
        self.assertEqual(out['reference_id'], 'NONE')
        self.assertFalse(out['session']['ended'])

    async def test_polite_acknowledgment_can_keep_the_conversation_open(self):
        async def cb(stage, *args):
            if stage == 'select_reference':
                return decision(purpose='ANSWER', reference='NONE')
            return answer('You are welcome.', 'SOCIAL')

        s = new_session('Fixture', [])
        s['context'] = context()
        out = await Engine(FakeModel(cb), FixedKB()).turn(s, 'That is helpful, thanks.')
        self.assertFalse(out['session']['ended'])
        self.assertEqual(out['session']['context'], s['context'])

    async def test_pending_purpose_end_does_not_add_an_end_consent_action(self):
        schema = reference_schema({}, True)
        self.assertIn('END', schema['properties']['act']['enum'])
        self.assertIn('DECLINE', schema['properties']['act']['enum'])
        self.assertNotIn('purpose', schema['properties'])
        self.assertNotIn('decision', schema['properties'])


if __name__ == '__main__':
    unittest.main()
