"""Controller regressions, with scripted semantic decisions (not live accuracy).

Captured outputs are retained as failures; corrected decisions below are
explicit fixtures. The real Jetson model must still pass the live canary.
"""

import copy
import json
from pathlib import Path
import unittest
from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.state import new_session
from fast_agent import live_checks
from test_engine import FixedKB, offered, ROOT

TRACE = json.loads((Path(__file__).parent / 'fixtures/turn_boundaries.json').read_text())


def turn(act='RESPOND', content='LAB', reference='NONE', detail=False):
    return dict(act=act, content=content, reference=reference, detail=detail)


def body(text='CAA-GMM uses attention.', evidence=None, coverage='SUPPORTED', action='NONE'):
    return dict(
        coverage=coverage,
        action=action,
        parts=(
            []
            if text is None
            else [dict(answer=text, evidence=['S1'] if evidence is None else evidence)]
        ),
        visit_end=False,
    )


class Script:
    name = 'explicit_decision_fixtures'
    recovery = None

    def __init__(self, *steps):
        self.steps = list(steps)
        self.calls = 0
        self.events = []

    async def generate(self, messages, schema, seconds, tokens=0, stage='answer'):
        self.calls += 1
        self.events.append(dict(stage=stage, messages=messages, schema=schema, tokens=tokens))
        value = self.steps.pop(0)
        if callable(value):
            value = value(messages, schema)
        return copy.deepcopy(value)


def packet(messages):
    text = messages[0]['content']
    for marker in ('\nCURRENT INPUT:\n', '\nCURRENT RECORDS:\n'):
        if marker in text:
            return json.loads(text.split(marker, 1)[1])
    raise AssertionError('Missing input packet')


def contact_for(
    person, doc, verb='OFFER', question_id='CURRENT', topic_quote='current hiring opportunities'
):
    def choose(messages, schema):
        choices = packet(messages)['supervisor_choices']
        h = next(
            k
            for k, v in choices.items()
            if v['person'] == person and v['document'] == doc and v['question_id'] == question_id
        )
        value = verb + ':' + h
        assert value in schema['properties']['action']['enum']
        return dict(action=value)

    return choose


class ObservedTrace(unittest.TestCase):
    def test_uploaded_run_is_six_failures_not_a_runtime_hang(self):
        summary = TRACE['acceptance']['summary']
        self.assertEqual(summary['completed'], 16)
        self.assertEqual(summary['failed_cases'], [6, 10, 12, 13, 15, 16])
        self.assertTrue(all(r['error'] is None for r in TRACE['acceptance']['cases']))

    def test_captured_decline_and_wrong_handoff_are_preserved(self):
        results = [r for r in TRACE['events'] if r['event'] == 'turn_result']
        self.assertTrue(results[5]['session']['ended'])
        self.assertEqual(results[5]['permission'], 'DECLINE')
        self.assertIsNone(results[14]['session']['pending'])
        self.assertEqual(results[15]['receipt']['person'], 'arash')
        self.assertEqual(results[9]['basis'], 'LAB_SUPPORTED')
        self.assertEqual(results[12]['basis'], 'LAB_SUPPORTED')


class TurnBoundaries(unittest.IsolatedAsyncioTestCase):
    async def test_first_turn_hiring_routes_to_a_real_offer(self):
        k = Knowledge(ROOT)
        m = Script(
            dict(turn(content='CONTACT'), handoff_topic='current hiring opportunities'),
            contact_for('fallah', 'operations-lab-administration'),
        )
        out = await Engine(m, k).turn(
            new_session('A', ['arash', 'fallah']), 'Who can confirm current hiring opportunities?'
        )
        self.assertIsNone(out['error'])
        self.assertEqual(out['session']['pending']['person'], 'fallah')
        self.assertEqual([e['stage'] for e in m.events], ['select_reference', 'select_contact'])
        self.assertEqual(out['parts'], [])
        self.assertEqual(out['model_calls'], 2)

    async def test_decline_cannot_also_end(self):
        for user in (
            'no',
            'Not right now, thanks.',
            'I would rather leave that question with you.',
        ):
            k = FixedKB()
            m = Script(turn('DECLINE', 'NONE'))
            out = await Engine(m, k).turn(offered(), user)
            self.assertIsNone(out['error'])
            self.assertFalse(out['session']['ended'])
            self.assertEqual(k.searches, [])
            self.assertEqual(out['parts'], [])
            self.assertEqual(out['session']['requests'][0]['status'], 'DECLINED')
            self.assertNotIn('Goodbye', out['answer'])
            self.assertEqual(m.calls, 1)

    async def test_old_conflicting_wire_decision_is_rejected_without_a_send(self):
        m = Script(dict(purpose='END', decision='DECLINE', has_content=False, reference='NONE'))
        s = offered()
        out = await Engine(m, FixedKB()).turn(s, 'no')
        self.assertIsNone(out['error'])
        self.assertTrue(out['degraded'])
        self.assertEqual(out['session']['pending'], s['pending'])
        self.assertIsNone(out['receipt'])

    async def test_new_named_subject_does_not_replace_pending_person_or_question(self):
        k = Knowledge(ROOT)
        m = Script(
            dict(turn(content='CONTACT'), handoff_topic='current hiring opportunities'),
            contact_for('fallah', 'operations-lab-administration'),
        )
        e = Engine(m, k)
        a = await e.turn(
            new_session('A', ['arash', 'fallah']), 'Who can confirm current hiring opportunities?'
        )
        original = copy.deepcopy(a['session']['pending'])

        def write(messages, schema):
            self.assertEqual(schema['properties']['action']['enum'], ['NONE'])
            p = packet(messages)
            self.assertEqual(p['supervisor_choices'], {})
            source = next(r['id'] for r in p['sources'] if r['document'] == 'papers-caa-gmm')
            return body(
                'CAA-GMM predicts vehicle trajectories using scene and interaction attention.',
                [source],
            )

        e.model = Script(turn('ACCEPT', 'LAB'), write)
        out = await e.turn(a['session'], 'Please ask him. Also, what is CAA-GMM?')
        self.assertIsNone(out['error'])
        self.assertEqual(out['receipt']['person'], 'fallah')
        self.assertEqual(out['receipt']['id'], original['id'])
        self.assertEqual(out['session']['requests'][0]['question'], original['question'])
        self.assertEqual(len(out['session']['requests']), 1)
        self.assertEqual(out['focus_documents'], ['papers-caa-gmm'])
        self.assertEqual(out['model_calls'], 2)

    async def test_accept_without_pending_does_not_become_send_to_new_subject(self):
        m = Script(turn('ACCEPT', 'LAB'), body())
        out = await Engine(m, FixedKB()).turn(
            new_session('A', ['arash', 'fallah']), 'Please ask him. Also, what is CAA-GMM?'
        )
        self.assertIsNone(out['error'])
        self.assertIsNone(out['receipt'])
        self.assertEqual(out['session']['requests'], [])
        self.assertIn('What question', out['answer'])
        self.assertEqual(m.events[-1]['schema']['properties']['action']['enum'], ['NONE'])

    async def test_answer_cannot_promote_offer_to_send(self):
        m = Script(turn(), body(action='ASK:H1'))
        s = new_session('A', ['arash'])
        out = await Engine(m, FixedKB()).turn(s, 'What is CAA-GMM?')
        self.assertIsNone(out['error'])
        self.assertTrue(out['degraded'])
        self.assertIsNone(out['receipt'])
        self.assertEqual(out['session']['requests'], [])
        self.assertIn('CAA-GMM', out['answer'])

    async def test_explicit_new_send_still_works(self):
        m = Script(
            dict(turn('SEND', 'CONTACT'), handoff_topic='layer count CAA-GMM'),
            dict(action='ASK:H1'),
        )
        out = await Engine(m, FixedKB()).turn(
            new_session('A', ['arash']), 'Ask Arash what layer count CAA-GMM uses.'
        )
        self.assertIsNone(out['error'])
        self.assertEqual(out['receipt']['person'], 'arash')

    async def test_general_answer_ignores_irrelevant_records_without_false_citations(self):
        def write(messages, schema):
            p = packet(messages)
            self.assertTrue(p['sources'])
            choices = schema['properties']['parts']['items']['properties']['evidence']['anyOf']
            self.assertTrue(any(x['type'] == 'array' for x in choices))
            return body(
                'Top pizza dough with tomato sauce, cheese and vegetables. Bake at 230 C for 12-15 minutes, until the crust is golden.',
                'GENERAL',
                'GENERAL',
            )

        k = FixedKB()
        m = Script(turn(content='GENERAL', detail=True), write)
        s = offered()
        s['pending'] = None
        s['requests'] = []
        out = await Engine(m, k).turn(s, 'Can you give me a simple pizza recipe?')
        self.assertIsNone(out['error'])
        self.assertEqual(k.searches, ['Can you give me a simple pizza recipe?'])
        self.assertEqual(out['sources'], {})
        self.assertEqual(out['basis'], 'NON_SUPPORTED')
        self.assertEqual(out['session']['context']['documents'], [])
        self.assertTrue(all(live_checks.evaluate(live_checks.CASES[12], out, s).values()))

    async def test_general_followup_gets_only_the_selected_previous_exchange(self):
        s = new_session('A', [])
        s['context'] = dict(
            user='Give me a bread recipe',
            request_text='Give me a bread recipe',
            assistant='Bake at 200 C for 30 minutes.',
            documents=[],
            request_documents=[],
        )

        def write(messages, schema):
            self.assertEqual(
                packet(messages)['referenced_exchange']['assistant'],
                'Bake at 200 C for 30 minutes.',
            )
            return body('About 30 minutes, until the crust is golden.', 'GENERAL', 'GENERAL')

        out = await Engine(
            Script(turn(content='GENERAL', reference='PREVIOUS_REQUEST'), write), FixedKB()
        ).turn(s, 'How long did you say?')
        self.assertIsNone(out['error'])

    async def test_conflicting_legacy_coverage_keeps_text_but_cannot_confirm_it(self):
        bad = body(
            'No model in the lab or in the whole paper specifies any layers.', ['S1'], 'MISSING'
        )
        s = offered()
        s['pending'] = None
        s['requests'] = []
        s['context']['anchor_documents'] = ['papers-caa-gmm']
        out = await Engine(Script(turn(reference='TOPIC_1'), bad), FixedKB()).turn(
            s, 'How many layers does it have?'
        )
        self.assertIsNone(out['error'])
        self.assertEqual(out['basis'], 'NON_SUPPORTED')
        self.assertEqual(out['sources'], {})
        self.assertEqual(out['parts'][0]['kind'], 'UNVERIFIED')
        self.assertTrue(out['degraded'])
        self.assertIn('could not verify', out['answer'])
        self.assertIn('CONFLICTING_LEGACY_COVERAGE', out['diagnostics'])
        self.assertEqual(out['session']['context']['request_documents'], ['papers-caa-gmm'])

    async def test_missing_answer_states_unknown_without_unsolicited_contact(self):
        out = await Engine(
            Script(turn(), body(None, coverage='MISSING', action='OFFER:H1')), FixedKB()
        ).turn(new_session('A', ['arash']), 'CAA-GMM layer count?')
        self.assertIsNone(out['error'])
        self.assertEqual(out['basis'], 'NON_SUPPORTED')
        self.assertIsNone(out['session']['pending'])
        self.assertEqual(out['session']['requests'], [])
        self.assertIn('do not have that detail', out['answer'])
        self.assertIn('INVALID_ACTION_DISCARDED', out['diagnostics'])

    async def test_wrong_historical_guess_is_not_saved_as_explicit_anchor(self):
        s = new_session('A', [])
        s['context'] = dict(
            user='What research do you do?',
            request_text='What research do you do?',
            assistant='One example is CAA-GMM.',
            documents=['papers-caa-gmm'],
            request_documents=[],
            anchor_documents=[],
        )
        out = await Engine(Script(turn(reference='TOPIC_1'), body()), FixedKB()).turn(
            s, 'Do you study vehicular autonomy?'
        )
        self.assertIsNone(out['error'])
        self.assertEqual(out['session']['context']['anchor_documents'], [])
        self.assertEqual(out['session']['context']['request_documents'], [])
        self.assertEqual(
            out['session']['context']['reference_hypothesis']['documents'], ['papers-caa-gmm']
        )

    async def test_pure_end_first_turn_is_one_call(self):
        k = FixedKB()
        m = Script(turn('END', 'NONE'))
        out = await Engine(m, k).turn(new_session('A', []), 'That is all. Goodbye.')
        self.assertIsNone(out['error'])
        self.assertTrue(out['session']['ended'])
        self.assertEqual(k.searches, [])
        self.assertEqual(m.calls, 1)

    async def test_answer_writer_cannot_close_visit_on_its_own(self):
        value = body()
        value['visit_end'] = True
        s = new_session('A', [])
        out = await Engine(Script(turn(), value), FixedKB()).turn(s, 'CAA-GMM details')
        self.assertIsNone(out['error'])
        self.assertFalse(out['session']['ended'])
        self.assertIn('CAA-GMM', out['answer'])
        self.assertIn('ANSWER_END_FLAG_IGNORED', out['diagnostics'])

    async def test_brief_budget_is_smaller_but_no_extra_model_call(self):
        m = Script(turn(), body())
        out = await Engine(m, FixedKB()).turn(new_session('A', []), 'What is CAA-GMM?')
        self.assertEqual(out['model_calls'], 2)
        self.assertEqual(m.events[-1]['tokens'], 280)
        self.assertEqual(packet(m.events[-1]['messages'])['response_style'], 'BRIEF')
        self.assertEqual(
            list(m.events[-1]['schema']['properties']['parts']['items']['properties']),
            ['answer', 'evidence'],
        )


class AdditionalBoundaries(unittest.IsolatedAsyncioTestCase):
    async def test_orphan_offer_reply_is_not_a_fatal_turn(self):
        for act in ('DECLINE', 'DISCUSS', 'HOLD'):
            out = await Engine(Script(turn(act, 'NONE')), FixedKB()).turn(
                new_session('A', []), 'An offer reply'
            )
            self.assertIsNone(out['error'])
            self.assertFalse(out['session']['ended'])
            self.assertIsNone(out['receipt'])

    async def test_missing_answer_then_handoff_retains_exact_unanswered_question(self):
        k = Knowledge(ROOT)
        m = Script(turn(), body(None, coverage='MISSING'))
        e = Engine(m, k)
        a = await e.turn(new_session('A', ['arash', 'fallah']), 'How many layers does CAA-GMM use?')
        self.assertIsNone(a['error'])
        e.model = Script(
            turn(content='CONTACT', reference='PREVIOUS_REQUEST'),
            contact_for('arash', 'papers-caa-gmm', question_id='SAVED', topic_quote=''),
        )
        b = await e.turn(a['session'], 'Who should I ask about that question?')
        self.assertIsNone(b['error'])
        off = b['session']['pending']
        self.assertEqual(off['person'], 'arash')
        self.assertIn('How many layers does CAA-GMM use?', off['question'])
        e.model = Script(turn('ACCEPT', 'NONE'))
        c = await e.turn(b['session'], 'Please do.')
        self.assertIsNone(c['error'])
        self.assertEqual(c['receipt']['id'], off['id'])
        self.assertEqual(c['session']['requests'][0]['question'], off['question'])

    async def test_acceptance_and_general_question_preserve_old_handoff(self):
        s = offered()
        m = Script(
            turn('ACCEPT', 'GENERAL', detail=True),
            body('Top dough with sauce and cheese; bake until golden.', 'GENERAL', 'GENERAL'),
        )
        k = FixedKB()
        out = await Engine(m, k).turn(s, 'Yes, please. Also give me a recipe.')
        self.assertIsNone(out['error'])
        self.assertEqual(out['receipt']['id'], 'existing')
        self.assertEqual(k.searches, ['give me a recipe'])
        self.assertEqual(out['basis'], 'NON_SUPPORTED')
        self.assertEqual(len(out['session']['requests']), 1)

    async def test_partial_header_cannot_invent_answer_or_replace_valid_consent(self):
        from fast_agent.model import GenerationError

        class Interrupted(Script):
            async def generate(self, messages, schema, seconds, tokens=0, stage='answer'):
                if stage == 'answer':
                    self.calls += 1
                    raise GenerationError(
                        'fixture timeout', '{"action":"ASK:H1","coverage":"MISSING","parts":[', True
                    )
                return await super().generate(messages, schema, seconds, tokens, stage)

        s = offered()
        m = Interrupted(turn('ACCEPT', 'LAB'))
        out = await Engine(m, FixedKB()).turn(s, 'Yes, also how many layers?')
        self.assertIsNone(out['error'])
        self.assertEqual(out['outcome'], 'UNAVAILABLE')
        self.assertIsNone(out['basis'])
        self.assertEqual(out['sources'], {})
        self.assertEqual(out['receipt']['id'], 'existing')
        self.assertIsNone(out['session']['pending'])
        self.assertEqual(len(out['session']['requests']), 1)


class PartialHeader(unittest.TestCase):
    def test_quoted_or_nested_coverage_cannot_become_header(self):
        from fast_agent.parts import completed_header_value

        self.assertEqual(
            completed_header_value('{"coverage":"MISSING","parts":[', 'coverage'), 'MISSING'
        )
        self.assertIsNone(
            completed_header_value('{"x":{"coverage":"MISSING"},"parts":[', 'coverage')
        )
        self.assertIsNone(completed_header_value('{"x":"coverage:MISSING","parts":[', 'coverage'))
        self.assertIsNone(completed_header_value('{"coverage":"MISS', 'coverage'))


if __name__ == '__main__':
    unittest.main()
