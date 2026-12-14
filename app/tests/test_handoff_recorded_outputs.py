"""Exact recorded outputs; no invented corrective model outputs."""

import copy
import json
import unittest
from fast_agent import consultation
from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from test_consultation_context import ROOT

TRACE = {
    r['case']: r
    for r in json.loads((ROOT / 'tests/fixtures/recipient_selection.json').read_text())['cases']
}


class Recorded:
    name = 'RECORDED_OUTPUTS_NOT_LIVE'

    def __init__(self, case):
        self.case = case
        self.calls = 0
        self.stages = []

    async def generate(self, messages, schema, seconds, tokens=0, stage='answer'):
        self.calls += 1
        self.stages.append(stage)
        key = stage
        if key not in self.case['responses'] and key in ('select_reference', 'pending_reply'):
            # Repairing the preceding failed offer changes the routing stage
            # name. Reuse the EXACT recorded approval object, without relabeling.
            key = 'pending_reply' if key == 'select_reference' else 'select_reference'
        if key not in self.case['responses']:
            raise AssertionError('No recorded output for ' + stage)
        return copy.deepcopy(self.case['responses'][key])


class RecordedOutputs(unittest.IsolatedAsyncioTestCase):
    async def test_all_five_none_sentinel_failures_work_with_unchanged_recorded_intent(self):
        labels = [
            'Saved C-V2X question selects its expert',
            'Unseeded conversation: handoff',
            'Approve recommended expert',
            'Polite robot instruction',
            'Change the recipient',
        ]
        for label in labels:
            with self.subTest(case=label):
                case = TRACE[label]
                model = Recorded(case)
                events = []
                out = await Engine(
                    model, Knowledge(ROOT), lambda event, **data: events.append((event, data))
                ).turn(case['before'], case['user'])
                self.assertIsNotNone(out['receipt'], out['answer'])
                self.assertEqual(model.calls, 1)
                expected = (
                    'fallah'
                    if label
                    in (
                        'Saved C-V2X question selects its expert',
                        'Approve recommended expert',
                        'Change the recipient',
                    )
                    else 'arash'
                )
                self.assertEqual(out['receipt']['person'], expected)
                record = next(
                    r for r in out['session']['requests'] if r['id'] == out['receipt']['id']
                )
                self.assertEqual(
                    record['question_context']['question'],
                    case['before']['context']['request_text'],
                )
                self.assertTrue(out['ready_for_next_turn'])
                self.assertFalse(out['session']['ended'])
                if label == 'Approve recommended expert':
                    old = case['before']['pending']
                    self.assertEqual(record['id'], old['id'])
                    self.assertEqual(record['question'], old['question'])
                    self.assertEqual(record['question_context'], old['question_context'])
                    self.assertFalse(any(e == 'retrieval' for e, d in events))
                if label == 'Change the recipient':
                    old = case['before']['pending']
                    self.assertNotEqual(record['id'], old['id'])
                    self.assertEqual(out['session']['requests'][0]['status'], 'EXPIRED')
                    self.assertEqual(out['session']['requests'][0]['question'], old['question'])

    async def test_fscod_contact_none_uses_the_bound_documents_contacts(self):
        case = TRACE['FS-COD: recommend human']
        events = []
        out = await Engine(
            Recorded(case), Knowledge(ROOT), lambda event, **data: events.append((event, data))
        ).turn(case['before'], case['user'])
        self.assertIsNone(out['receipt'])
        offer = out['session']['pending']
        self.assertIsNotNone(offer)
        self.assertEqual(offer['documents'], ['papers-fscod'])
        self.assertIn('number of layers', offer['question'])
        self.assertIn(offer['person'], ['arash', 'fallah'])
        selection = next(d for e, d in events if e == 'consultation_selection')
        self.assertEqual(selection['source'], 'DOCUMENT_CONTACT_AFTER_MODEL_NONE')
        approve = TRACE['Accept the FS-COD offer']
        accepted = await Engine(Recorded(approve), Knowledge(ROOT)).turn(
            out['session'], approve['user']
        )
        self.assertEqual(accepted['receipt']['id'], offer['id'])
        self.assertEqual(accepted['model_calls'], 1)
        self.assertEqual(accepted['session']['requests'][0]['question'], offer['question'])

    async def test_acknowledgment_of_submitted_task_reports_the_actual_task(self):
        case = TRACE['Named person: confirm exact question']
        m = Recorded(case)
        out = await Engine(m, Knowledge(ROOT)).turn(case['before'], case['user'])
        existing = next(r for r in case['before']['requests'] if r['status'] == 'SUBMITTED')
        self.assertEqual(out['existing_request_id'], existing['id'])
        self.assertIsNone(out['receipt'])
        self.assertEqual(out['session']['requests'], case['before']['requests'])
        self.assertEqual(m.stages, ['select_reference'])
        self.assertIn('already submitted', out['answer'])
        self.assertNotIn('What question', out['answer'])

    async def test_explicit_instructions_override_recorded_wrong_recommendations(self):
        # The original model outputs stay intact; explicit control clauses now
        # own authorization and binding instead of trusting these wrong labels.
        for name in ('CAA layers: explicit ask', 'CAA architecture: more details'):
            case = TRACE[name]
            out = await Engine(Recorded(case), Knowledge(ROOT)).turn(case['before'], case['user'])
            self.assertEqual(out['act'], 'SEND')
            self.assertIsNotNone(out['receipt'])
            self.assertIsNone(out['session']['pending'])
            self.assertEqual(
                out['session']['requests'][-1]['question_context']['question'],
                case['before']['context']['request_text'],
            )


class HandoffContracts(unittest.TestCase):
    def test_absent_topic_representations_are_equivalent(self):
        for raw in (None, '', 'NONE', 'none', ' NULL '):
            self.assertEqual(consultation.normalized_topic(raw, 'Please ask him.'), ('', True))
        self.assertEqual(
            consultation.normalized_topic('battery life', 'Ask about battery life.'),
            ('battery life', True),
        )
        self.assertEqual(
            consultation.normalized_topic('invented topic', 'Please ask him.'),
            ('invented topic', False),
        )
        self.assertEqual(
            consultation.normalized_topic({'topic': 'x'}, 'Please ask him.'), ('', False)
        )

    def state(self):
        return dict(
            bound_consultation=dict(documents=['paper-a']),
            session=dict(available=['b']),
            handoffs={
                'H1': dict(person='a', document='paper-a', source_ids=['S1']),
                'H2': dict(person='b', document='paper-a', source_ids=['S1']),
            },
            evidence=dict(
                sources=[
                    dict(id='S1', document='paper-a', contacts=['a', 'b'], origin='HISTORY_HINT')
                ]
            ),
        )

    def test_contact_uses_only_a_known_bound_document(self):
        s = self.state()
        self.assertEqual(consultation.documented_contact(s), 'H2')
        s['bound_consultation']['documents'] = []
        self.assertIsNone(consultation.documented_contact(s))
        s['bound_consultation']['documents'] = ['paper-a', 'paper-b']
        self.assertIsNone(consultation.documented_contact(s))
        s['bound_consultation']['documents'] = ['paper-b']
        self.assertIsNone(consultation.documented_contact(s))

    def test_contact_does_not_borrow_people_from_unrelated_or_organization_evidence(self):
        for change in (dict(document='paper-b'), dict(origin='ORGANIZATION'), dict(contacts=[])):
            s = self.state()
            s['evidence']['sources'][0].update(change)
            self.assertIsNone(consultation.documented_contact(s))

    def test_availability_never_replaces_an_explicit_recipient(self):
        s = self.state()
        s['handoffs'].pop('H2')
        self.assertEqual(consultation.documented_contact(s), 'H1')
