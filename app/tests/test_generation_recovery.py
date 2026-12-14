"""Fault injection and replay of BAD captured decisions, not live model accuracy.

The same recorded GENERAL classification must no longer hide the source records.
After any recoverable fault, a healthy next turn must work without /new or /recover.
"""

import asyncio
import copy
import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import httpx

from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.model import Model, GenerationError
from fast_agent.parts import usable_parts, render
from fast_agent.state import new_session
from fast_agent.logging import RunLog
from fast_agent.live_checks import evaluate
from test_engine import FixedKB, ROOT, offered
from test_transport import Stream

TRACE = json.loads((Path(__file__).parent / 'fixtures/generation_recovery.json').read_text())
CONTROL = dict(act='RESPOND', content='CONTENT', reference='NONE', detail=False)
GOOD = dict(parts=[dict(answer='CAA-GMM predicts trajectories.', evidence=['S1'])], action='NONE')


class QueueModel:
    name = 'FAULT_INJECTION_ONLY'
    recovery = None

    def __init__(self, *steps):
        self.steps = list(steps)
        self.calls = 0
        self.events = []

    async def generate(self, messages, schema, seconds, tokens=0, stage='answer'):
        self.calls += 1
        self.events.append(dict(stage=stage, messages=messages, schema=schema))
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        if callable(step):
            return step(messages, schema)
        return copy.deepcopy(step)


def packet(messages):
    return json.loads(messages[0]['content'].split('\nCURRENT INPUT:\n', 1)[1])


class CapturedScopeRegression(unittest.IsolatedAsyncioTestCase):
    async def test_every_captured_general_decision_can_still_retrieve(self):
        current = None
        count = 0
        cases = iter(TRACE['acceptance']['cases'])
        current = next(cases)
        for e in TRACE['events']:
            if e['event'] == 'live_case':
                current = next(cases, None)
                continue
            if e['event'] != 'model_output' or e.get('stage') not in (
                'select_reference',
                'pending_reply',
            ):
                continue
            raw = json.loads(e['raw'])
            if raw.get('content') != 'GENERAL':
                continue
            q = current['user']
            k = Knowledge(ROOT)
            seen = []

            def writer(messages, schema):
                p = packet(messages)
                seen.extend(p['sources'])
                return dict(
                    parts=[dict(answer='Evidence visibility test only.', evidence='SOCIAL')],
                    action='NONE',
                )

            m = QueueModel(raw, writer)
            out = await Engine(m, k).turn(new_session('Test', []), q)
            self.assertTrue(seen, q)
            self.assertNotEqual(out['retrieval_mode'], 'NOT_REQUESTED')
            searched = out['retrieval_original_query']
            self.assertTrue(searched and searched.casefold() in q.casefold())
            if 'CAA-GMM' in q:
                self.assertIn('papers-caa-gmm', {r['document'] for r in seen})
            count += 1
        self.assertEqual(count, 10)

    async def test_wrong_general_label_cannot_erase_explicit_subject(self):
        m = QueueModel(dict(CONTROL, content='GENERAL'), GOOD)
        out = await Engine(m, FixedKB()).turn(new_session('A', []), 'CAA-GMM details')
        self.assertEqual(out['anchor_documents'], ['papers-caa-gmm'])
        self.assertEqual(out['basis'], 'LAB_SUPPORTED')
        self.assertTrue(packet(m.events[-1]['messages'])['sources'])

    async def test_no_evidence_general_answer_is_allowed_with_records_present(self):
        answer = dict(
            parts=[
                dict(
                    answer='Use dough, tomato sauce and cheese; bake in a hot oven.',
                    evidence='GENERAL',
                )
            ],
            action='NONE',
        )
        m = QueueModel(CONTROL, answer)
        k = FixedKB()
        out = await Engine(m, k).turn(new_session('A', []), 'A simple pizza recipe?')
        self.assertTrue(k.searches)
        self.assertEqual(out['basis'], 'NON_SUPPORTED')
        self.assertEqual(out['sources'], {})
        self.assertEqual(out['focus_documents'], [])
        self.assertIn('From general knowledge', out['answer'])


class FaultRecovery(unittest.IsolatedAsyncioTestCase):
    async def assert_next_works(self, engine, out):
        engine.model.steps.extend([CONTROL, GOOD])
        next_out = await engine.turn(out['session'], 'CAA-GMM details')
        self.assertEqual(next_out['outcome'], 'COMPLETE')
        self.assertFalse(next_out['degraded'])
        self.assertEqual(next_out['model_calls'], 2)
        self.assertEqual(next_out['session']['id'], out['session']['id'])
        return next_out

    async def test_invalid_selector_does_not_block_current_answer(self):
        for bad in (None, 'not JSON', {}, dict(CONTROL, act='bogus'), dict(CONTROL, content={})):
            with self.subTest(bad=bad):
                m = QueueModel(bad, GOOD)
                e = Engine(m, FixedKB())
                out = await e.turn(new_session('A', []), 'CAA-GMM details')
                self.assertIn('CAA-GMM', out['answer'])
                self.assertTrue(out['degraded'])
                self.assertFalse(out['session']['ended'])
                self.assertIsNone(out['receipt'])
                await self.assert_next_works(e, out)

    async def test_every_bad_answer_finishes_then_next_turn_works(self):
        failures = [
            {},
            None,
            [],
            dict(action='OFFER:BAD', parts=[]),
            TimeoutError('offline'),
            RuntimeError('server unavailable'),
            GenerationError('length', '{"parts":[', True),
        ]
        for failure in failures:
            with self.subTest(failure=str(failure)):
                e = Engine(QueueModel(CONTROL, failure), FixedKB())
                out = await e.turn(new_session('A', ['arash']), 'CAA-GMM details')
                self.assertEqual(out['outcome'], 'UNAVAILABLE')
                self.assertTrue(out['ready_for_next_turn'])
                self.assertEqual(out['session']['requests'], [])
                self.assertFalse(out['session']['ended'])
                self.assertFalse(evaluate(dict(), out, new_session('A', []))['turn_completed'])
                await self.assert_next_works(e, out)

    async def test_invalid_citation_keeps_answer_and_later_valid_part(self):
        body = dict(
            parts=[
                dict(answer='An answer with a bad citation.', evidence=['BOGUS']),
                dict(answer='CAA-GMM predicts trajectories.', evidence=['S1']),
            ],
            action='OFFER:BAD',
        )
        e = Engine(QueueModel(CONTROL, body), FixedKB())
        out = await e.turn(new_session('A', ['arash']), 'Explain CAA-GMM')
        self.assertEqual([p['kind'] for p in out['parts']], ['UNVERIFIED', 'LAB'])
        self.assertEqual(out['basis'], 'MIXED')
        self.assertEqual(out['handoff'], 'NONE')
        self.assertIn('bad citation', out['answer'])
        self.assertTrue(out['degraded'])
        await self.assert_next_works(e, out)

    async def test_missing_metadata_extra_fields_do_not_delete_text(self):
        body = dict(
            parts=[dict(answer='Useful text.', unrelated=True)], extra='ignored', action='NONE'
        )
        e = Engine(QueueModel(CONTROL, body), FixedKB())
        out = await e.turn(new_session('A', []), 'Explain')
        self.assertIn('Useful text.', out['answer'])
        self.assertEqual(out['basis'], 'NON_SUPPORTED')
        self.assertEqual(out['parts'][0]['kind'], 'UNVERIFIED')
        await self.assert_next_works(e, out)

    async def test_partial_answer_preserves_prepared_contact_and_cannot_create_second_action(self):
        partial = '{"action":"ASK:H1","parts":[' + json.dumps(GOOD['parts'][0]) + ',{"answer":"cut'
        e = Engine(
            QueueModel(dict(CONTROL, act='SEND'), GenerationError('timeout', partial, True)),
            FixedKB(),
        )
        out = await e.turn(new_session('A', ['arash']), 'Ask Arash about CAA-GMM and explain it')
        self.assertEqual(out['outcome'], 'PARTIAL')
        self.assertIn('CAA-GMM predicts', out['answer'])
        self.assertNotIn('cut', out['answer'])
        self.assertEqual(out['receipt']['person'], 'arash')
        self.assertEqual(len(out['session']['requests']), 1)
        self.assertEqual(
            out['session']['requests'][0]['question_context']['question'], 'Ask Arash about CAA-GMM'
        )
        await self.assert_next_works(e, out)

    async def test_retrieval_failure_allows_general_answer_and_next_turn(self):
        class Broken(FixedKB):
            async def search(self, *a, **kw):
                raise RuntimeError('GPU worker disconnected')

        e = Engine(
            QueueModel(
                CONTROL,
                dict(
                    parts=[
                        dict(
                            answer='Inverse kinematics solves for joint positions.',
                            evidence='GENERAL',
                        )
                    ],
                    action='NONE',
                ),
            ),
            Broken(),
        )
        out = await e.turn(new_session('A', []), 'What is inverse kinematics?')
        self.assertEqual(out['retrieval_mode'], 'UNAVAILABLE')
        self.assertIn('joint positions', out['answer'])
        self.assertEqual(out['basis'], 'NON_SUPPORTED')
        self.assertTrue(out['degraded'])
        e.kb = FixedKB()
        await self.assert_next_works(e, out)

    async def test_retrieval_failure_does_not_consume_or_reroute_pending_request(self):
        class Broken(FixedKB):
            async def search(self, *a, **kw):
                raise RuntimeError('GPU failure')

        s = offered()
        m = QueueModel(dict(CONTROL, act='ACCEPT'), TimeoutError('LLM failure'))
        out = await Engine(m, Broken()).turn(s, 'Please ask him; also explain CAA-GMM')
        self.assertEqual(out['receipt']['id'], s['pending']['id'])
        self.assertEqual(len(out['session']['requests']), 1)
        self.assertEqual(out['session']['requests'][0]['question'], s['pending']['question'])
        self.assertIn('submitted', out['answer'])
        self.assertEqual(out['outcome'], 'UNAVAILABLE')

    async def test_bad_interpretation_retains_pending_without_submitting(self):
        s = offered()
        e = Engine(QueueModel(GenerationError('cut', '{"act":"ACCEPT"', True), GOOD), FixedKB())
        out = await e.turn(s, 'Please ask him and explain CAA-GMM')
        self.assertEqual(out['session']['pending']['id'], 'existing')
        self.assertIsNone(out['receipt'])
        self.assertFalse(out['session']['ended'])
        await self.assert_next_works(e, out)

    async def test_outer_deadline_preserves_completed_consent_and_unlocks(self):
        class Hang(QueueModel):
            async def generate(self, *args, **kwargs):
                stage = args[-1]
                if stage == 'answer':
                    self.calls += 1
                    await asyncio.Event().wait()
                return await super().generate(*args, **kwargs)

        m = Hang(dict(CONTROL, act='ACCEPT'))
        e = Engine(m, FixedKB(), deadline=0.65)
        s = offered()
        start = time.monotonic()
        out = await e.turn(s, 'Yes; also what is CAA-GMM?')
        self.assertLess(time.monotonic() - start, 1.2)
        self.assertEqual(out['receipt']['id'], 'existing')
        self.assertFalse(e.lock.locked())
        self.assertTrue(out['ready_for_next_turn'])
        e.model = QueueModel()
        e.deadline = 12
        await self.assert_next_works(e, out)

    async def test_cancel_after_consent_before_delivery_does_not_commit(self):
        entered = asyncio.Event()

        class Hang(QueueModel):
            async def generate(self, *args, **kwargs):
                if args[-1] == 'answer':
                    entered.set()
                    await asyncio.Event().wait()
                return await super().generate(*args, **kwargs)

        e = Engine(Hang(dict(CONTROL, act='ACCEPT')), FixedKB())
        s = offered()
        task = asyncio.create_task(e.turn(s, 'Yes and explain CAA-GMM'))
        await entered.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(s['requests'][0]['status'], 'OFFERED')
        self.assertFalse(e.lock.locked())
        e.model = QueueModel(CONTROL, GOOD)
        out = await e.turn(s, 'CAA-GMM details')
        self.assertEqual(out['outcome'], 'COMPLETE')

    async def test_long_sequence_of_mistakes_does_not_accumulate_dialogue_context(self):
        s = new_session('Test', [])
        m = QueueModel()
        e = Engine(m, FixedKB())
        for i in range(60):
            m.steps.extend([CONTROL, {} if i % 3 == 0 else GOOD])
            out = await e.turn(s, 'CAA-GMM details')
            s = out['session']
            self.assertTrue(out['ready_for_next_turn'])
            self.assertFalse(e.lock.locked())
            self.assertLessEqual(len(s['history']), 4)
            self.assertEqual(len(s['requests']), 0)
            self.assertEqual(out['model_calls'], 2)
        self.assertEqual(out['outcome'], 'COMPLETE')

    async def test_busy_search_uses_independent_lexical_fallback(self):
        k = Knowledge(ROOT)
        k._search_lock.acquire()
        try:
            value = await asyncio.wait_for(k.search('CAA-GMM architecture'), 1)
        finally:
            k._search_lock.release()
        self.assertEqual(value['mode'], 'LEXICAL_FALLBACK_BUSY')
        self.assertTrue(value['sources'])
        self.assertEqual(k.mode, 'LEXICAL_TEST_ONLY')


class TransportRecovery(unittest.IsolatedAsyncioTestCase):
    def make(self, responses, release_fails=False):
        seen = []
        streams = []

        def handler(request):
            seen.append(request.url.path)
            if request.url.path == '/api/chat':
                stream = Stream(responses.pop(0))
                streams.append(stream)
                return httpx.Response(200, stream=stream)
            if request.url.path == '/api/generate' and release_fails:
                return httpx.Response(503, json={'error': 'offline'})
            if request.url.path == '/api/ps':
                return httpx.Response(200, json={'models': []})
            return httpx.Response(200, json={'done': True})

        m = Model(
            client=httpx.AsyncClient(
                base_url='http://local', transport=httpx.MockTransport(handler)
            )
        )
        return m, seen, streams

    def done(self, value):
        return [{'message': {'content': value}, 'done': True, 'done_reason': 'stop'}]

    async def test_actual_bad_json_finish_keeps_raw_for_answer_recovery(self):
        m, seen, streams = self.make([self.done('An ordinary text answer.')])
        with self.assertRaises(GenerationError) as c:
            await m.generate([], {}, 1)
        self.assertTrue(c.exception.complete_text)
        self.assertEqual(c.exception.partial, 'An ordinary text answer.')
        self.assertTrue(streams[0].closed)
        self.assertIsNone(m.recovery)
        await m.close()

    async def test_real_transport_plaintext_answer_survives_schema_error(self):
        m, seen, streams = self.make(
            [self.done(json.dumps(CONTROL)), self.done('A useful general explanation.')]
        )
        out = await Engine(m, FixedKB()).turn(new_session('A', []), 'Explain')
        self.assertIn('useful general explanation', out['answer'])
        self.assertEqual(out['parts'][0]['kind'], 'UNVERIFIED')
        self.assertEqual(out['sources'], {})
        self.assertTrue(out['degraded'])
        await m.close()

    async def test_eof_closes_stream_keeps_runner_and_allows_next_call(self):
        m, seen, streams = self.make(
            [[{'message': {'content': '{'}}], self.done('{"ok":true}')], release_fails=True
        )
        with self.assertRaises(GenerationError):
            await m.generate([], {}, 1)
        await m.recovery
        self.assertNotIn('/api/generate', seen)
        out = await m.generate([], {}, 1)
        self.assertEqual(out, {'ok': True})
        self.assertEqual(seen.count('/api/chat'), 2)
        self.assertTrue(all(s.closed for s in streams))
        await m.close()


class DeliveryRecovery(unittest.TestCase):
    def test_broken_session_save_does_not_lose_in_memory_delivery(self):
        import cli

        class Log:
            def say(self, *a):
                pass

        s = new_session('A', [])
        out = dict(answer='Hello', session=s, parts=[])
        with (
            patch.object(cli.state, 'save', side_effect=OSError('disk full')),
            contextlib.redirect_stdout(io.StringIO()) as output,
        ):
            delivered = cli.deliver(out, Log())
        self.assertIs(delivered, s)
        self.assertIn('SESSION_SAVE_WARNING', output.getvalue())

    def test_log_write_failure_is_visible_but_nonfatal(self):
        with tempfile.TemporaryDirectory() as d:
            log = RunLog(Path(d), 'fault')
            log.file.close()
            log.text.close()
            with contextlib.redirect_stderr(io.StringIO()) as errors:
                log('test')
                log.say('VISITOR', 'Hello')
            self.assertIsNotNone(log.write_error)
            self.assertEqual(errors.getvalue().count('LOG_WARNING'), 1)

    def test_duplicate_prefix_is_formatting_not_a_second_disclaimer(self):
        prefix = 'From general knowledge, not the lab records: '
        answer, basis, _ = render([dict(kind='GENERAL', text=prefix + 'Useful text.', sources=[])])
        self.assertEqual(answer, prefix + 'Useful text.')
        self.assertEqual(basis, 'NON_SUPPORTED')


class MoreContinuity(unittest.IsolatedAsyncioTestCase):
    async def test_missing_pending_record_recovers_without_fabricating_submission(self):
        s = offered()
        s['requests'] = []
        out = await Engine(QueueModel(dict(CONTROL, act='ACCEPT', content='NONE')), FixedKB()).turn(
            s, 'Yes'
        )
        self.assertIsNone(out['receipt'])
        self.assertIsNone(out['session']['pending'])
        self.assertEqual(out['session']['requests'], [])
        self.assertTrue(out['ready_for_next_turn'])
        self.assertIn('MISSING_PENDING_RECORD', out['diagnostics'])
        self.assertTrue(out['degraded'])

    async def test_failed_new_topic_does_not_leave_an_old_subject_active(self):
        s = offered()
        s['pending'] = None
        s['requests'] = []
        out = await Engine(QueueModel(CONTROL, TimeoutError('offline')), FixedKB()).turn(
            s, 'Can you give me a recipe?'
        )
        self.assertEqual(out['session']['context']['documents'], [])
        self.assertEqual(out['session']['context']['user'], 'Can you give me a recipe?')
        self.assertEqual(out['session']['context']['assistant'], '')

    async def test_terminal_survives_unexpected_turn_exception_and_accepts_next_input(self):
        import cli
        from types import SimpleNamespace

        first = asyncio.Event()
        delivered = asyncio.Event()
        calls = []

        class Console:
            def __init__(self):
                self.n = 0

            async def get(self):
                self.n += 1
                if self.n == 1:
                    return 'Bad input', time.monotonic()
                if self.n == 2:
                    await first.wait()
                    await asyncio.sleep(0.02)
                    return 'CAA-GMM details', time.monotonic()
                await delivered.wait()
                await asyncio.sleep(0.02)
                return '/quit', time.monotonic()

            def close(self):
                pass

        class Log:
            def __call__(self, *a, **kw):
                pass

            def say(self, who, text):
                if who == 'ASSISTANT':
                    delivered.set()

        class E:
            kb = FixedKB()

            async def turn(self, s, user):
                calls.append(user)
                if len(calls) == 1:
                    first.set()
                    raise ValueError('invalid input')
                return dict(answer='A healthy next answer.', session=s, parts=[])

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'var').mkdir()
            with (
                patch.object(cli, 'ROOT', root),
                patch.object(cli, 'Console', Console),
                contextlib.redirect_stdout(io.StringIO()) as output,
            ):
                await asyncio.wait_for(
                    cli.chat(
                        E(), SimpleNamespace(name='Test', available='both', deadline=12), Log()
                    ),
                    1,
                )
        self.assertEqual(calls, ['Bad input', 'CAA-GMM details'])
        self.assertIn('TURN_WARNING', output.getvalue())
        self.assertIn('A healthy next answer', output.getvalue())
