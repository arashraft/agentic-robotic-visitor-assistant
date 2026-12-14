from test_engine import decision

"""Retrieval and pending-offer regressions with controlled model responses."""
import copy
import json
from pathlib import Path
import unittest
from fast_agent import context, live_checks
from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.state import new_session
from test_engine import FakeModel, FixedKB, answer, offered, part

ROOT = Path(__file__).resolve().parents[1]
RECORDED = json.loads((ROOT / 'tests/fixtures/retrieval_isolation.json').read_text())['cases']


class RetrievalIsolation(unittest.IsolatedAsyncioTestCase):
    async def test_wrong_overview_hint_cannot_hide_current_channel_records(self):
        k = Knowledge(ROOT)
        calls = []
        rank = k.backend._rank

        def traced(q):
            calls.append(q)
            return rank(q)

        k.backend._rank = traced
        q = 'did you research on channel modeling?'
        bound = q + '\nReferenced subject: Documented research areas and examples'
        out = await k.search(bound, ['lab-research-overview'], original_query=q)
        self.assertEqual(calls, [q, bound])
        self.assertIn('papers-markov-links', {r['document'] for r in out['sources']})
        self.assertEqual(out['focus_documents'], [])
        self.assertEqual(out['original_query'], q)
        markov = [r for r in out['sources'] if r['document'] == 'papers-markov-links']
        self.assertTrue(any('CURRENT_QUERY' in r['retrieval_routes'] for r in markov))

    async def test_wrong_specific_project_hint_also_cannot_hide_new_subject(self):
        k = Knowledge(ROOT)
        q = 'did you research on channel modeling?'
        out = await k.search(
            q + '\nReferenced subject: CAA-GMM', ['papers-caa-gmm'], original_query=q
        )
        docs = {r['document'] for r in out['sources']}
        self.assertIn('papers-markov-links', docs)
        self.assertIn('papers-caa-gmm', docs)
        self.assertEqual(out['focus_documents'], [])

    async def test_true_pronoun_followup_retains_architecture_records(self):
        k = Knowledge(ROOT)
        q = 'what is the network architecture it used?'
        out = await k.search(
            q + '\nReferenced subject: CAA-GMM', ['papers-caa-gmm'], original_query=q
        )
        caa = [r for r in out['sources'] if r['document'] == 'papers-caa-gmm']
        self.assertEqual(len(caa), 3)
        self.assertTrue(any('self-attention' in r['text'] for r in caa))
        self.assertTrue(all('HISTORY_HINT' in r['retrieval_routes'] for r in caa))

    async def test_current_explicit_subject_overrides_old_document_hint(self):
        k = Knowledge(ROOT)
        q = 'FS-COD architecture'
        out = await k.search(
            q + '\nReferenced subject: CAA-GMM', ['papers-caa-gmm'], original_query=q
        )
        self.assertEqual(out['focus_documents'], ['papers-fscod'])
        self.assertEqual(
            {r['document'] for r in out['sources']}, {'papers-fscod', 'lab-lab-overview'}
        )

    def test_overview_is_not_one_subject_or_subject_specific_contact(self):
        k = Knowledge(ROOT)
        s = new_session('Fixture', ['arash', 'fallah'])
        s['context'] = dict(
            user='Lab research?',
            request_text='Lab research?',
            documents=['lab-research-overview'],
            request_documents=['lab-research-overview'],
        )
        options = context.choices(s, k)
        self.assertEqual(set(options), {'PREVIOUS_REQUEST', 'BACKGROUND_PREVIOUS_REQUEST'})
        self.assertEqual(options['PREVIOUS_REQUEST']['documents'], [])
        p = k.backend.record(k.docs['lab-research-overview'][0].id)
        p.update(id='S1', origin='CURRENT_QUERY')
        self.assertEqual(k.handoff_choices([p]), {})

    async def test_correct_answer_replaces_bad_hint_in_next_topic(self):
        k = Knowledge(ROOT)
        s = new_session('Fixture', ['fallah'])
        s['context'] = dict(
            user='CAA-GMM details',
            assistant='CAA-GMM uses attention.',
            documents=['papers-caa-gmm'],
            request_documents=['papers-caa-gmm'],
            request_text='CAA-GMM details',
        )

        async def cb(stage, messages, schema):
            if stage == 'select_reference':
                return decision(purpose='ANSWER', reference='BACKGROUND_TOPIC_1')
            packet = json.loads(messages[0]['content'].split('\nCURRENT INPUT:\n')[1])
            row = next(r for r in packet['sources'] if r['document'] == 'papers-markov-links')
            return answer('The lab studies Markov erasure-link channel models.', ids=[row['id']])

        out = await Engine(FakeModel(cb), k).turn(s, 'did you research on channel modeling?')
        self.assertIsNone(out['error'])
        self.assertEqual(out['focus_documents'], ['papers-markov-links'])
        self.assertNotIn('papers-caa-gmm', out['request_documents'])


class PendingOfferTests(unittest.IsolatedAsyncioTestCase):
    async def test_contact_inquiry_keeps_same_pending_question_and_no_retrieval(self):
        async def cb(stage, *args):
            self.assertEqual(stage, 'pending_reply')
            return decision(
                purpose='ANSWER', reference='NONE', decision='DISCUSS', has_content=False
            )

        k = FixedKB()
        s = offered()
        out = await Engine(FakeModel(cb), k).turn(s, 'whom should i ask that question then?')
        self.assertIsNone(out['error'])
        self.assertIsNone(out['receipt'])
        self.assertEqual(k.searches, [])
        self.assertEqual(out['model_calls'], 1)
        self.assertEqual(out['session']['pending'], s['pending'])
        self.assertEqual(out['session']['requests'][0]['status'], 'OFFERED')
        self.assertEqual(out['handoff'], 'OFFER:arash')
        self.assertEqual(out['proposed_handoff'], 'NONE')
        self.assertIn('have not sent', out['answer'])
        checks = live_checks.evaluate(
            dict(
                user='whom should i ask that question then?',
                people=['arash'],
                request_terms=[['layer']],
            ),
            out,
            s,
        )
        self.assertTrue(all(checks.values()), checks)

    async def test_discussion_then_refusal_not_cascade_or_duplicate(self):
        async def cb(stage, messages, schema):
            user = messages[-1]['content']
            return decision(
                purpose='ANSWER',
                reference='NONE',
                decision='DECLINE' if user == 'No' else 'DISCUSS',
                has_content=False,
            )

        e = Engine(FakeModel(cb), FixedKB())
        first = await e.turn(offered(), 'Who would you contact?')
        second = await e.turn(first['session'], 'No')
        self.assertIsNone(second['error'])
        self.assertEqual(second['permission'], 'DECLINE')
        self.assertIsNone(second['session']['pending'])
        self.assertFalse(second['session']['ended'])
        self.assertEqual(len(second['session']['requests']), 1)

    async def test_compound_accept_cannot_propose_a_second_recipient(self):
        async def cb(stage, messages, schema):
            if stage == 'pending_reply':
                return decision(
                    purpose='ANSWER', reference='NONE', decision='ACCEPT', has_content=True
                )
            self.assertEqual(schema['properties']['action']['enum'], ['NONE'])
            packet = json.loads(messages[0]['content'].split('\nCURRENT INPUT:\n')[1])
            self.assertEqual(packet['supervisor_choices'], {})
            return answer()

        s = offered()
        out = await Engine(FakeModel(cb), FixedKB()).turn(
            s, 'Please ask him. Also, what is CAA-GMM?'
        )
        self.assertIsNone(out['error'])
        self.assertEqual(out['receipt']['id'], 'existing')
        self.assertEqual(out['handoff'], 'ASK:arash')
        self.assertEqual(out['proposed_handoff'], 'NONE')
        self.assertEqual(len(out['session']['requests']), 1)
        checks = live_checks.evaluate(dict(submit=True), out, s)
        self.assertTrue(all(checks.values()), checks)

    async def test_forbidden_extra_action_does_not_replace_pending_consent(self):
        async def cb(stage, *args):
            if stage == 'pending_reply':
                return decision(
                    purpose='ANSWER', reference='NONE', decision='ACCEPT', has_content=True
                )
            return answer(handoff='ASK:fallah')

        s = offered()
        out = await Engine(FakeModel(cb), FixedKB()).turn(
            s, 'Please ask him. Also, what is CAA-GMM?'
        )
        self.assertIsNone(out['error'])
        self.assertTrue(out['degraded'])
        self.assertEqual(out['receipt']['id'], s['pending']['id'])
        self.assertEqual(len(out['session']['requests']), 1)


class AcceptanceTruth(unittest.TestCase):
    def test_recorded_recipe_refusal_no_longer_passes(self):
        row = RECORDED[12]
        c = row['case']
        s = new_session('Fixture', [])
        s['context'] = dict(user=c['user'], request_text=c['user'])
        out = dict(
            error=None,
            partial=False,
            warning=None,
            answer=c['answer'],
            parts=[part(c['answer'], 'GENERAL')],
            sources={},
            session=s,
            input_preserved=True,
            original_question=c['user'],
            resolved_question=c['resolved_question'],
            retrieval_mode='FIXTURE',
            handoff='NONE',
        )
        checks = live_checks.evaluate(live_checks.CASES[12], out, new_session('Fixture', []))
        self.assertFalse(checks['recipe_components'])
        self.assertFalse(checks['recipe_cooking_step'])
        self.assertFalse(checks['not_a_recipe_refusal'])
        self.assertFalse(all(checks.values()))

    def test_substantive_general_recipe_passes_task_check(self):
        s = new_session('Fixture', [])
        text = 'Top pizza dough with tomato sauce, mozzarella and vegetables. Bake in a hot oven until the crust is golden.'
        out = dict(
            error=None,
            partial=False,
            answer=text,
            parts=[part(text, 'GENERAL')],
            sources={},
            session=s,
            handoff='NONE',
        )
        checks = live_checks.evaluate(dict(kind='GENERAL', general_only=True, recipe=True), out, s)
        self.assertTrue(all(checks.values()), checks)

    def test_recommendation_that_submits_is_rejected_even_with_right_person(self):
        before = offered()
        after = copy.deepcopy(before)
        after['requests'][0]['status'] = 'SUBMITTED'
        after['pending'] = None
        out = dict(
            error=None,
            partial=False,
            answer='Submitted',
            parts=[],
            sources={},
            session=after,
            receipt=dict(id='existing', person='arash', status='SUBMITTED'),
            handoff='ASK:arash',
        )
        checks = live_checks.evaluate(dict(people=['arash']), out, before)
        self.assertFalse(checks['no_unrequested_submission'])

    def test_wrong_receipt_or_unexecuted_action_label_fails_compound_check(self):
        before = offered()
        after = copy.deepcopy(before)
        after['pending'] = None
        after['requests'][0]['status'] = 'SUBMITTED'
        out = dict(
            error=None,
            partial=False,
            answer='Done',
            parts=[],
            sources={},
            session=after,
            receipt=dict(id='existing', person='arash', status='SUBMITTED'),
            handoff='ASK:fallah',
        )
        checks = live_checks.evaluate(dict(submit=True), out, before)
        self.assertFalse(checks['reported_actual_handoff'])
        out['receipt']['person'] = 'fallah'
        self.assertFalse(
            live_checks.evaluate(dict(submit=True), out, before)['submitted_offered_person']
        )


if __name__ == '__main__':
    unittest.main()
