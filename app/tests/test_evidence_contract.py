from test_engine import decision

"""Evidence attribution, follow-up scope and contact decision tests."""
import copy
import json
from pathlib import Path
import unittest
from fast_agent import context, live_checks
from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.parts import decode_part
from fast_agent.prompts import answer_schema, contact_schema
from fast_agent.state import new_session
from test_engine import ROOT, FixedKB, FakeModel, answer, part, wire_part

TRACE = {
    c['index']: c
    for c in json.loads((Path(__file__).parent / 'fixtures/evidence_contract.json').read_text())[
        'cases'
    ]
}


def event(n, kind, stage=None):
    return next(
        e
        for e in TRACE[n]['events']
        if e['event'] == kind and (stage is None or e.get('stage') == stage)
    )


def packet(n):
    p = event(n, 'model_input', 'answer')['payload']['messages'][0]['content']
    return json.loads(p.split('\nCURRENT RECORDS:\n', 1)[1])


def raw(n):
    return json.loads(event(n, 'model_output', 'answer')['raw'])


class EvidenceContract(unittest.TestCase):
    def test_captured_hiring_conflict_has_one_representation_now(self):
        old = raw(15)
        self.assertEqual(old['parts'][0]['kind'], 'GENERAL')
        self.assertTrue(old['parts'][0]['sources'])
        self.assertNotEqual(old['supervisor_action'], 'NONE')
        data = packet(15)
        rows = event(15, 'retrieval')['sources']
        choice = old['supervisor_action'].split(':')[1]
        self.assertEqual(data['supervisor_choices'][choice]['person'], 'fallah')
        state = dict(
            purpose='CONTACT', handoffs=data['supervisor_choices'], evidence=dict(sources=rows)
        )
        # The new wire format has no independent kind to contradict citations.
        new = dict(
            action=old['supervisor_action'],
            parts=[dict(evidence=p['sources'], text=p['text']) for p in old['parts']],
            visit_end=False,
        )
        decoded = Engine.validate(new, state)
        self.assertEqual(decoded['parts'][0]['kind'], 'LAB')
        self.assertEqual(decoded['handoff'], 'OFFER:fallah')
        self.assertEqual(decoded['parts'][0]['sources'], old['parts'][0]['sources'])
        with self.assertRaises(ValueError):
            Engine.validate(old, state)

    def test_one_evidence_descriptor_cannot_also_carry_independent_kind(self):
        properties = answer_schema({}, ['S1'])['properties']['parts']['items']['properties']
        self.assertEqual(set(properties), {'evidence', 'answer'})
        with self.assertRaises(ValueError):
            decode_part(dict(evidence='GENERAL', text='Fact', sources=['S1']), {'S1'})
        with self.assertRaises(ValueError):
            decode_part(dict(evidence=[], text='Fact'), {'S1'})
        with self.assertRaises(ValueError):
            decode_part(dict(evidence=['S2'], text='Fact'), {'S1'})

    def test_attribution_types_stay_distinct(self):
        self.assertEqual(
            decode_part(dict(evidence=['S1'], text='Record fact'), {'S1'})['kind'], 'LAB'
        )
        for basis in ('GENERAL', 'UNKNOWN', 'INFERENCE', 'SOCIAL'):
            decoded = decode_part(dict(evidence=basis, text='Text'), {'S1'})
            self.assertEqual(decoded['kind'], basis)
            self.assertEqual(decoded['sources'], [])

    def test_answer_schema_has_no_coverage_or_end_gate(self):
        schema = answer_schema({}, ['S1'])
        # Also works for servers that sort object keys rather than retaining
        # Python insertion order (observed in all captured responses).
        self.assertEqual(sorted(schema['properties']), ['action', 'parts'])
        self.assertEqual(
            sorted(schema['properties']['parts']['items']['properties']), ['answer', 'evidence']
        )


class FollowupScope(unittest.IsolatedAsyncioTestCase):
    async def test_recorded_caa_reference_prioritizes_caa_without_excluding_current_search(self):
        old = event(9, 'retrieval')
        resolution = event(9, 'resolved_request')
        k = Knowledge(ROOT)
        self.assertEqual(resolution['reference']['documents'], ['papers-caa-gmm'])
        self.assertIn('papers-fscod', {r['document'] for r in old['sources']})
        self.assertIn('FS-COD', raw(9)['parts'][0]['text'])
        # Preserve the captured generic-architecture distractor. A reference
        # controls presentation priority, not an exclusive source filter.
        k.backend._rank = lambda q: [
            (r['passage_id'], 100 - i) for i, r in enumerate(old['sources'])
        ]
        out = await k.search(
            resolution['query'],
            resolution['referenced_documents'],
            original_query=TRACE[9]['user'],
            strict_focus=True,
        )
        self.assertEqual(out['scope_mode'], 'HISTORY_HINT_WITH_CURRENT_SEARCH')
        docs = [r['document'] for r in out['sources']]
        self.assertIn('papers-caa-gmm', docs)
        self.assertIn('papers-fscod', docs)
        self.assertLess(docs.index('papers-caa-gmm'), docs.index('papers-fscod'))
        self.assertTrue(out['current_query_searched_independently'])
        self.assertTrue(out['current_evidence_retained'])
        self.assertTrue(any('self-attention' in r['text'] for r in out['sources']))

    async def test_related_background_does_not_restrict_a_new_subject(self):
        k = Knowledge(ROOT)
        s = new_session('Fixture', [])
        s['context'] = dict(
            user='CAA-GMM details',
            request_text='CAA-GMM details',
            documents=['papers-caa-gmm'],
            request_documents=['papers-caa-gmm'],
        )
        refs = context.choices(s, k)
        q = 'did you research on channel modeling?'
        bound = context.bind(q, 'BACKGROUND_TOPIC_1', refs)
        self.assertEqual(bound['reference_scope'], 'BACKGROUND')
        self.assertEqual(bound['referenced_documents'], [])
        out = await k.search(bound['query'], bound['referenced_documents'], original_query=q)
        self.assertEqual(out['scope_mode'], 'CURRENT_PLUS_BACKGROUND')
        self.assertIn('papers-markov-links', {r['document'] for r in out['sources']})

    async def test_explicit_new_name_overrides_selected_old_followup(self):
        k = Knowledge(ROOT)
        out = await k.search(
            'FS-COD details\nReferenced subject: CAA-GMM',
            ['papers-caa-gmm'],
            original_query='FS-COD details',
            strict_focus=True,
        )
        self.assertEqual(out['scope_mode'], 'EXPLICIT_CURRENT')
        self.assertNotIn('papers-caa-gmm', {r['document'] for r in out['sources']})

    async def test_broad_answer_citations_do_not_become_three_unrequested_topics(self):
        rows = event(2, 'retrieval')['sources']
        k = Knowledge(ROOT)

        async def search(*args, **kwargs):
            return dict(sources=rows, mode='RECORDED_FIXTURE', seconds=0, focus_documents=[])

        k.search = search
        # Reuse all captured source associations, split to respect four cites/part.
        ids = raw(2)['parts'][0]['sources']
        wire = dict(
            action='NONE',
            visit_end=False,
            parts=[
                dict(evidence=ids[:3], text='The lab studies vehicular autonomy.'),
                dict(
                    evidence=ids[3:],
                    text='Research includes perception, prediction and communication.',
                ),
            ],
        )

        async def cb(*args):
            return wire

        out = await Engine(FakeModel(cb), k).turn(new_session('Fixture', []), TRACE[2]['user'])
        self.assertIsNone(out['error'])
        self.assertEqual(out['session']['context']['documents'], [])
        self.assertFalse(
            any(r['kind'] == 'SUBJECT' for r in context.choices(out['session'], k).values())
        )

    async def test_wrong_answer_cannot_overwrite_selected_subject_but_still_fails_semantic_check(
        self,
    ):
        s = new_session('Fixture', [])
        s['context'] = copy.deepcopy(TRACE[9]['before']['context'])
        s['context']['anchor_documents'] = ['papers-caa-gmm']

        async def cb(stage, *args):
            if stage == 'select_reference':
                return decision(purpose='ANSWER', reference='TOPIC_1')
            return answer('FS-COD shares LiDAR features.')

        out = await Engine(FakeModel(cb), FixedKB()).turn(s, TRACE[9]['user'])
        self.assertIsNone(out['error'])
        self.assertEqual(out['focus_documents'], ['papers-caa-gmm'])
        checks = live_checks.evaluate(dict(caa_scope=True), out, s)
        self.assertFalse(checks['no_other_project_answer'])

    async def test_mislabeled_unknown_does_not_erase_subject_for_next_contact_request(self):
        s = new_session('Fixture', [])
        s['context'] = copy.deepcopy(TRACE[9]['before']['context'])
        s['context']['anchor_documents'] = ['papers-caa-gmm']

        async def cb(stage, *args):
            if stage == 'select_reference':
                return decision(purpose='ANSWER', reference='TOPIC_1')
            return answer('The layer count is not stated.', 'GENERAL')

        out = await Engine(FakeModel(cb), FixedKB()).turn(s, 'how many layers it had?')
        self.assertEqual(out['request_documents'], ['papers-caa-gmm'])
        ref = context.choices(out['session'], FixedKB())['PREVIOUS_REQUEST']
        self.assertEqual(ref['visitor_request'], 'how many layers it had?')
        self.assertEqual(ref['documents'], ['papers-caa-gmm'])
        self.assertFalse(
            live_checks.evaluate(dict(unknown_only=True), out, s)['uncertainty_attribution']
        )


class ContactDecision(unittest.IsolatedAsyncioTestCase):
    async def test_contact_only_request_creates_fallah_offer_without_recommendation_prose(self):
        k = Knowledge(ROOT)
        s = new_session('Fixture', ['arash', 'fallah'])
        s['context'] = dict(
            user='did you use channel models in your research?',
            request_text='did you use channel models in your research?',
            assistant='The lab studies Markov erasure-link models.',
            documents=['papers-markov-links'],
            request_documents=[],
        )

        async def cb(stage, messages, schema):
            if stage == 'select_reference':
                return decision(purpose='CONTACT', reference='PREVIOUS_REQUEST')
            self.assertEqual(stage, 'select_contact')
            self.assertEqual(set(schema['properties']), {'action'})
            p = json.loads(messages[0]['content'].split('\nCURRENT RECORDS:\n')[1])
            choice = next(
                key
                for key, r in p['supervisor_choices'].items()
                if r['person'] == 'fallah'
                and r['document'] == 'papers-markov-links'
                and r['question_id'] == 'SAVED'
            )
            return dict(action='OFFER:' + choice)

        model = FakeModel(cb)
        out = await Engine(model, k).turn(s, TRACE[5]['user'])
        self.assertIsNone(out['error'])
        self.assertEqual(out['parts'], [])
        self.assertEqual(out['session']['pending']['person'], 'fallah')
        self.assertIn('papers-markov-links', out['session']['pending']['documents'])
        self.assertEqual(out['model_calls'], 1)
        self.assertNotIn('From general knowledge', out['answer'])
        self.assertEqual([x['stage'] for x in model.events], ['select_reference'])

    async def test_missing_contact_is_explicit_without_defaulting_or_crashing(self):
        k = FixedKB()
        s = new_session('Fixture', ['arash', 'fallah'])
        s['context'] = dict(
            user='A research question',
            request_text='A research question',
            documents=[],
            request_documents=[],
        )

        async def cb(stage, *args):
            if stage == 'select_reference':
                return decision(purpose='CONTACT', reference='PREVIOUS_REQUEST')
            return dict(action='NONE')

        out = await Engine(FakeModel(cb), k).turn(s, 'Who could help?')
        self.assertIsNone(out['error'])
        self.assertIsNone(out['session']['pending'])
        self.assertEqual(out['parts'][0]['kind'], 'SOCIAL')
        self.assertEqual(out['handoff'], 'NONE')

    async def test_contact_node_never_executes_partial_action(self):
        from fast_agent.model import GenerationError

        k = FixedKB()
        s = new_session('Fixture', ['arash'])
        s['context'] = dict(
            user='Earlier question',
            request_text='Earlier question',
            documents=[],
            request_documents=[],
        )

        async def cb(stage, *args):
            if stage == 'select_reference':
                return decision(purpose='CONTACT', reference='PREVIOUS_REQUEST')
            raise GenerationError('Time limit', '{"action":"ASK:H1"', True)

        out = await Engine(FakeModel(cb), k).turn(s, 'Please ask the relevant person.')
        self.assertIsNone(out['error'])
        self.assertTrue(out['degraded'])
        self.assertEqual(out['session']['requests'], s['requests'])
        self.assertIsNone(out['receipt'])


class ProbeFixtures(unittest.TestCase):
    def test_four_independent_probes_have_only_known_prior_exchanges(self):
        cases = live_checks.isolated_cases(Knowledge(ROOT))
        self.assertEqual([c['recorded_case'] for c in cases], [1, 5, 9, 15])
        self.assertTrue(all(c['new'] for c in cases))
        self.assertNotIn('seed_context', cases[0])
        self.assertNotIn('seed_context', cases[3])
        self.assertEqual(
            cases[1]['seed_context']['user'], 'did you use channel models in your research?'
        )
        self.assertEqual(cases[2]['seed_context']['documents'], ['papers-caa-gmm'])
        self.assertEqual(cases[2]['seed_context']['request_documents'], ['papers-caa-gmm'])
        self.assertNotIn('requests', cases[1]['seed_context'])


if __name__ == '__main__':
    unittest.main()
