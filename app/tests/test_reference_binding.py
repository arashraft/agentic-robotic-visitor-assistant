from test_engine import decision

"""Reference-binding regression checks; not live model accuracy measurements."""
import copy
import json
import unittest
from pathlib import Path
from fast_agent import context
from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.prompts import reference_schema, answer_schema
from fast_agent.live_checks import evaluate
from fast_agent.state import new_session
from test_engine import FixedKB, FakeModel, context as previous_context, answer, wire_part, ROOT

FIXTURE = json.loads((Path(__file__).parent / 'fixtures' / 'reference_binding.json').read_text())


class RecordedFailures(unittest.IsolatedAsyncioTestCase):
    async def test_captured_bad_reference_cannot_block_current_search(self):
        for raw in FIXTURE['bad_references']:
            with self.subTest(raw=raw):

                async def bad(stage, *args):
                    return raw

                s = new_session('Visitor', [])
                s['context'] = previous_context()
                k = FixedKB()
                out = await Engine(FakeModel(bad), k).turn(
                    s, 'did you research on channel modeling?'
                )
                self.assertIsNone(out['error'])
                self.assertTrue(out['degraded'])
                self.assertEqual(k.searches, ['did you research on channel modeling?'])
                self.assertEqual(out['reference_id'], 'NONE')
                self.assertFalse(out['session']['ended'])

    async def test_answer_hidden_in_reference_id_is_also_rejected(self):
        async def bad(stage, *args):
            return decision(purpose='ANSWER', reference=FIXTURE['bad_references'][1])

        s = new_session('Visitor', [])
        s['context'] = previous_context()
        k = FixedKB()
        out = await Engine(FakeModel(bad), k).turn(s, 'did you research on channel modeling?')
        self.assertIsNone(out['error'])
        self.assertTrue(out['degraded'])
        self.assertEqual(out['reference_id'], 'NONE')
        self.assertEqual(k.searches, ['did you research on channel modeling?'])

    async def test_reference_none_searches_original_text_and_stores_it_verbatim(self):
        async def choose(stage, *args):
            return (
                decision(purpose='ANSWER', reference='NONE')
                if stage == 'select_reference'
                else answer()
            )

        s = new_session('Visitor', [])
        s['context'] = previous_context()
        k = FixedKB()
        user = 'did you research on channel modeling?'
        out = await Engine(FakeModel(choose), k).turn(s, user)
        self.assertIsNone(out['error'])
        self.assertEqual(k.searches, [user])
        self.assertEqual(out['session']['context']['request_text'], user)
        self.assertEqual(out['original_question'], user)

    async def test_selector_receives_data_packet_not_fake_conversation_continuation(self):
        s = new_session('Visitor', [])
        s['context'] = previous_context()
        m = FakeModel()
        await Engine(m, FixedKB()).turn(s, 'What does it use?')
        messages = m.events[0]['messages']
        self.assertEqual([r['role'] for r in messages], ['system', 'user'])
        payload = json.loads(messages[0]['content'].split('\nCONVERSATION STATE:\n')[1])
        self.assertEqual(messages[-1]['content'], 'What does it use?')
        self.assertEqual(payload['previous_displayed_answer'], 'CAA-GMM uses attention.')

    def test_source_bound_choice_resolves_actual_fallah_and_markov_passages(self):
        k = Knowledge(ROOT)
        choices = k.handoff_choices(FIXTURE['sources'])
        selected = next(
            key
            for key, row in choices.items()
            if row['person'] == 'fallah' and row['document'] == 'papers-markov-links'
        )
        self.assertEqual(set(choices[selected]['source_ids']), {'S2', 'S7'})
        wire = dict(
            parts=[wire_part(p) for p in FIXTURE['rejected_handoff']['parts']],
            action='OFFER:' + selected,
            visit_end=False,
        )
        state = dict(purpose='CONTACT', handoffs=choices, evidence=dict(sources=FIXTURE['sources']))
        out = Engine.validate(wire, state)
        self.assertEqual(out['handoff'], 'OFFER:fallah')
        self.assertEqual(set(out['contact_sources']), {'S2', 'S7'})
        with self.assertRaises(ValueError):
            Engine.validate(FIXTURE['rejected_handoff'], state)

    def test_no_person_name_field_can_be_confused_with_source_id(self):
        k = Knowledge(ROOT)
        choices = k.handoff_choices(FIXTURE['sources'])
        schema = answer_schema(choices, [r['id'] for r in FIXTURE['sources']])
        self.assertNotIn('contact_sources', schema['properties'])
        self.assertNotIn('OFFER:fallah', schema['properties']['action']['enum'])
        ids = schema['properties']['parts']['items']['properties']['evidence']['anyOf'][1]['items'][
            'enum'
        ]
        self.assertIn('S2', ids)
        self.assertNotIn('fallah', ids)

    def test_contact_choices_never_include_organization_only_record(self):
        k = Knowledge(ROOT)
        choices = k.handoff_choices(FIXTURE['sources'])
        self.assertTrue(choices)
        self.assertTrue(all('S1' not in v['source_ids'] for v in choices.values()))
        self.assertTrue(all(v['person'] == 'fallah' for v in choices.values()))

    def test_old_canary_passes_are_rejected_by_new_checks(self):
        for row in FIXTURE['recorded_live_results'][:4]:
            s = new_session('Visitor', [])
            out = dict(
                error=None,
                partial=False,
                parts=[dict(kind='LAB')],
                sources=row['sources'],
                session=s,
                handoff=row['handoff'],
                warning=row['warning'],
                resolved_question=row['resolved_question'],
                retrieval_mode='CUDA_DENSE_LEXICAL_CROSS_ENCODER',
            )
            checks = evaluate(dict(user=row['user']), out, s)
            self.assertFalse(all(checks.values()))
        first = FIXTURE['recorded_live_results'][0]
        out.update(
            warning=first['warning'],
            original_question=first['user'],
            input_preserved=True,
            resolved_question=first['user'],
        )
        self.assertFalse(evaluate(dict(user=first['user']), out, s)['no_masked_warning'])


class ReferenceBindingTests(unittest.TestCase):
    def test_request_reference_retains_layer_question_without_citations(self):
        s = new_session('Visitor', [])
        s['context'] = dict(
            user='how many layers it had?',
            request_text='how many layers it had?',
            assistant='The count is not documented.',
            documents=['papers-caa-gmm'],
            passages=[],
        )
        refs = context.choices(s, FixedKB())
        bound = context.bind('whom should i ask that question then?', 'PREVIOUS_REQUEST', refs)
        self.assertEqual(bound['request_text'], 'whom should i ask that question then?')
        self.assertEqual(bound['related_requests'], ['how many layers it had?'])
        self.assertIn('CAA-GMM', bound['query'])
        self.assertIn('layers', bound['query'])
        self.assertEqual(bound['referenced_documents'], ['papers-caa-gmm'])
        self.assertNotIn('count is not documented', bound['query'])

    def test_old_generated_query_is_not_imported_as_visitor_text(self):
        s = new_session('Visitor', [])
        s['context'] = previous_context()
        s['context']['query'] = 'No, the research does not include channel modeling.'
        refs = context.choices(s, FixedKB())
        self.assertNotIn('does not include', json.dumps(refs))

    def test_none_selection_does_not_append_old_facts_or_topics(self):
        s = new_session('Visitor', [])
        s['context'] = previous_context()
        bound = context.bind('Give me a recipe.', 'NONE', context.choices(s, FixedKB()))
        self.assertEqual(bound['query'], 'Give me a recipe.')
        self.assertEqual(bound['referenced_documents'], [])

    def test_unknown_reference_cannot_inject_text_or_another_document(self):
        with self.assertRaises(ValueError):
            context.bind('Question', 'papers-lunabotics', {})

    def test_only_selection_fields_are_available_even_with_pending_offer(self):
        schema = reference_schema({'TOPIC_1': {}}, True)
        self.assertEqual(
            set(schema['properties']),
            {'handoff_topic', 'recipient', 'act', 'content', 'reference', 'detail'},
        )
        self.assertEqual(schema['properties']['reference']['enum'], ['NONE', 'TOPIC_1'])
        self.assertFalse(schema['additionalProperties'])


if __name__ == '__main__':
    unittest.main()
