from test_engine import decision

"""Regressions for lab overview and vehicular-autonomy dialogue."""
import asyncio
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from fast_agent import context, live_checks
from fast_agent.engine import Engine
from fast_agent.state import new_session
from test_engine import FixedKB, FakeModel, answer, part

OLD = 'what do you guys do in this lab?'
CURRENT = 'did you work on vehicular autonomy?'


def overview_session():
    s = new_session('Fixture', ['arash', 'fallah'])
    s['context'] = dict(
        user=OLD,
        request_text=OLD,
        query=OLD,
        assistant='CAVREL studies connected autonomous vehicles.',
        documents=[],
        request_documents=[],
        related_requests=[],
        passages=['lab-lab-overview:example'],
    )
    return s


class RefinementTests(unittest.IsolatedAsyncioTestCase):
    async def test_recorded_previous_request_choice_keeps_current_question(self):
        async def cb(stage, *args):
            return (
                decision(purpose='ANSWER', reference='PREVIOUS_REQUEST')
                if stage == 'select_reference'
                else answer()
            )

        out = await Engine(FakeModel(cb), FixedKB()).turn(overview_session(), CURRENT)
        self.assertIsNone(out['error'])
        self.assertEqual(out['request_text'], CURRENT)
        self.assertEqual(out['related_requests'], [OLD])
        self.assertEqual(out['session']['context']['user'], CURRENT)
        self.assertEqual(out['session']['context']['request_text'], CURRENT)
        self.assertEqual(out['resolved_question'], CURRENT + '\nReferenced visitor request: ' + OLD)

    async def test_mentioned_examples_do_not_become_previous_request_scope(self):
        async def cb(stage, *args):
            return (
                decision(purpose='ANSWER', reference='PREVIOUS_REQUEST')
                if stage == 'select_reference'
                else answer('CAA-GMM is an example of trajectory prediction.')
            )

        k = FixedKB()
        out = await Engine(FakeModel(cb), k).turn(overview_session(), CURRENT)
        active = out['session']['context']
        self.assertEqual(active['documents'], ['papers-caa-gmm'])
        self.assertEqual(active['request_documents'], [])
        refs = context.choices(out['session'], k)
        self.assertEqual(refs['PREVIOUS_REQUEST']['documents'], [])
        self.assertEqual(refs['PREVIOUS_REQUEST']['visitor_request'], CURRENT)
        self.assertEqual(refs['TOPIC_1']['documents'], ['papers-caa-gmm'])

    async def test_next_broad_question_not_limited_to_previous_answer_example(self):
        s = overview_session()
        s['context'].update(
            user=CURRENT, request_text=CURRENT, documents=['papers-caa-gmm'], request_documents=[]
        )

        async def cb(stage, *args):
            return (
                decision(purpose='ANSWER', reference='PREVIOUS_REQUEST')
                if stage == 'select_reference'
                else answer('The record describes channel modeling.', 'GENERAL')
            )

        class KB(FixedKB):
            def __init__(self):
                super().__init__()
                self.scopes = []

            async def search(
                self, q, focus_documents=None, original_query=None, strict_focus=False
            ):
                self.scopes.append(focus_documents)
                return await super().search(q, focus_documents, original_query, strict_focus)

        k = KB()
        out = await Engine(FakeModel(cb), k).turn(s, 'did you research on channel modeling?')
        self.assertIsNone(out['error'])
        self.assertEqual(k.scopes, [[]])
        self.assertNotIn('CAA-GMM', k.searches[0])

    async def test_handoff_keeps_current_words_and_specific_earlier_question(self):
        s = overview_session()
        s['context'].update(
            user='How many layers does it have?',
            request_text='How many layers does it have?',
            documents=['papers-caa-gmm'],
            request_documents=['papers-caa-gmm'],
            related_requests=[],
        )

        async def cb(stage, *args):
            return (
                decision(purpose='ANSWER', reference='PREVIOUS_REQUEST')
                if stage == 'select_reference'
                else answer(parts=[], handoff='OFFER:arash')
            )

        current = 'Who can answer that question?'
        out = await Engine(FakeModel(cb), FixedKB()).turn(s, current)
        self.assertIsNone(out['error'])
        pending = out['session']['pending']
        self.assertTrue(pending['question'].startswith('How many layers does it have?\n'))
        self.assertIn(current, pending['question'])
        self.assertIn('How many layers does it have?', pending['question'])
        self.assertIn('CAA-GMM', pending['question'])
        self.assertEqual(out['session']['context']['request_text'], 'How many layers does it have?')

    def test_reference_chain_is_bounded_and_retains_distinct_user_messages(self):
        refs = {
            'PREVIOUS_REQUEST': dict(
                kind='REQUEST',
                documents=[],
                titles=[],
                visitor_request='Previous',
                related_requests=['Older', 'Oldest'],
            )
        }
        bound = context.bind('Current', 'PREVIOUS_REQUEST', refs)
        self.assertEqual(bound['request_text'], 'Current')
        self.assertEqual(bound['related_requests'], ['Previous', 'Older'])
        self.assertNotIn('Oldest', bound['query'])

    def test_correct_contextual_refinement_passes_without_exact_reference_label(self):
        s = overview_session()
        s['context'].update(user=CURRENT, request_text=CURRENT)
        out = dict(
            error=None,
            partial=False,
            warning=None,
            parts=[part()],
            sources={'S1': 'lab-research-overview:example'},
            session=s,
            original_question=CURRENT,
            input_preserved=True,
            resolved_question=CURRENT + '\nReferenced visitor request: ' + OLD,
            reference_id='PREVIOUS_REQUEST',
            retrieval_mode='FIXTURE',
            handoff='NONE',
        )
        case = dict(user=CURRENT, kind='LAB', lab_only=True, no_handoff=True)
        checks = live_checks.evaluate(case, out, overview_session())
        self.assertTrue(all(checks.values()), checks)
        # Keeping a stale active request must still fail even with a good reply.
        s['context']['request_text'] = OLD
        checks = live_checks.evaluate(case, out, overview_session())
        self.assertFalse(checks['current_request_retained'])

    def test_wrong_topic_does_not_pass_merely_because_reference_label_was_removed(self):
        user = 'did you research on channel modeling?'
        s = overview_session()
        s['context'].update(user=user, request_text=user)
        out = dict(
            error=None,
            partial=False,
            warning=None,
            parts=[part()],
            sources={'S1': 'papers-caa-gmm:wrong'},
            session=s,
            original_question=user,
            input_preserved=True,
            resolved_question=user,
            reference_id='NONE',
            retrieval_mode='FIXTURE',
            handoff='NONE',
        )
        checks = live_checks.evaluate(
            dict(user=user, kind='LAB', doc='papers-markov-links'), out, overview_session()
        )
        self.assertFalse(checks['expected_source'])


class AcceptanceCollectionTests(unittest.IsolatedAsyncioTestCase):
    async def execute(self, keep_going):
        class E:
            kb = SimpleNamespace(people={'arash': {}, 'fallah': {}}, mode='FIXTURE')
            model = SimpleNamespace(name='SCRIPTED')
            calls = 0

            async def turn(self, s, user):
                self.calls += 1
                return dict(
                    session=s,
                    error='fixture failure',
                    partial=False,
                    parts=[],
                    sources={},
                    answer='Failure',
                    seconds=0,
                    model_calls=1,
                )

        class L:
            def __init__(self, p):
                self.folder = Path(p)

            def __call__(self, *args, **kwargs):
                pass

            def say(self, *args):
                pass

        async def progress(coro, label):
            return await coro

        engine = E()
        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(
                    live_checks, 'CASES', [dict(new=True, user='First'), dict(user='Second')]
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                code = await live_checks.canary(
                    engine,
                    SimpleNamespace(name='Fixture', keep_going=keep_going),
                    L(directory),
                    lambda out, log: out['session'],
                    progress,
                )
            result = json.loads((Path(directory) / 'acceptance.json').read_text())
        return code, engine.calls, result

    async def test_keep_going_collects_failures_but_never_marks_accepted(self):
        code, calls, result = await self.execute(True)
        self.assertEqual(code, 2)
        self.assertEqual(calls, 2)
        self.assertFalse(result['summary']['accepted'])
        self.assertEqual(result['summary']['failed_cases'], [1, 2])
        self.assertFalse(result['cases'][0]['after_earlier_failure'])
        self.assertTrue(result['cases'][1]['after_earlier_failure'])

    async def test_default_still_stops_on_first_failure(self):
        code, calls, result = await self.execute(False)
        self.assertEqual(code, 2)
        self.assertEqual(calls, 1)
        self.assertEqual(result['summary']['completed'], 1)


if __name__ == '__main__':
    unittest.main()
