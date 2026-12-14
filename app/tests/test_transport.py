import asyncio
import json
import unittest
import httpx
from fast_agent.model import Model, GenerationError, BASE, FINE
from fast_agent.engine import Engine
from fast_agent.state import new_session
from test_engine import wire_part, FixedKB, part


class Stream(httpx.AsyncByteStream):
    def __init__(self, lines=(), delay=0, hang=False):
        self.lines = lines
        self.delay = delay
        self.hang = hang
        self.closed = False

    async def __aiter__(self):
        for line in self.lines:
            if self.delay:
                await asyncio.sleep(self.delay)
            yield (json.dumps(line) + '\n').encode()
        if self.hang:
            await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True


class TransportTests(unittest.IsolatedAsyncioTestCase):
    def model(self, stream, with_decision=False):
        seen = []
        resident = True

        def handler(request):
            nonlocal resident
            seen.append(
                (request.url.path, json.loads(request.content) if request.content else None)
            )
            if request.url.path == '/api/chat':
                if with_decision and sum(p == '/api/chat' for p, _ in seen) == 1:
                    decision = dict(act='RESPOND', content='LAB', reference='NONE', detail=False)
                    return httpx.Response(
                        200,
                        stream=Stream(
                            [
                                {
                                    'message': {'content': json.dumps(decision)},
                                    'done': True,
                                    'done_reason': 'stop',
                                }
                            ]
                        ),
                    )
                return httpx.Response(200, stream=stream)
            if request.url.path == '/api/generate':
                resident = json.loads(request.content).get('keep_alive') != 0
                return httpx.Response(200, json={'done': True})
            if request.url.path == '/api/ps':
                return httpx.Response(200, json={'models': [{'name': BASE}] if resident else []})
            return httpx.Response(200, json={})

        client = httpx.AsyncClient(
            base_url='http://127.0.0.1:11434', transport=httpx.MockTransport(handler)
        )
        model = Model(client=client)
        model.DRAIN_SECONDS = 0.05
        return model, seen

    async def test_complete_json_one_attempt(self):
        stream = Stream(
            [
                {'message': {'content': '{"answer":'}},
                {'message': {'content': '"Hello"}'}, 'done': True, 'done_reason': 'stop'},
            ]
        )
        model, seen = self.model(stream)
        out = await model.generate([{'role': 'user', 'content': 'Hi'}], {}, 1)
        self.assertEqual(out, {'answer': 'Hello'})
        self.assertTrue(stream.closed)
        self.assertEqual(len(seen), 1)
        self.assertIsNone(model.recovery)
        await model.close()

    async def test_incomplete_stream_keeps_residency_without_replay(self):
        stream = Stream([{'message': {'content': '{'}}])
        model, seen = self.model(stream)
        with self.assertRaises(GenerationError):
            await model.generate([], {}, 1)
        await model.recovery
        self.assertEqual([path for path, _ in seen].count('/api/chat'), 1)
        self.assertNotIn('/api/generate', [path for path, _ in seen])
        self.assertTrue(stream.closed)
        await model.close()

    async def test_dripping_tokens_cannot_extend_absolute_deadline(self):
        stream = Stream([{'message': {'content': 'x'}}] * 100, delay=0.01)
        model, seen = self.model(stream)
        start = asyncio.get_running_loop().time()
        with self.assertRaises(GenerationError) as cm:
            await model.generate([], {}, 0.12)
        self.assertTrue(cm.exception.recoverable)
        self.assertTrue(cm.exception.partial)
        self.assertLess(asyncio.get_running_loop().time() - start, 0.3)
        await model.recovery
        self.assertTrue(stream.closed)
        self.assertEqual([p for p, _ in seen].count('/api/chat'), 1)
        await model.close()

    async def test_wedged_canceled_stream_has_bounded_reset_and_rewarm(self):
        stream = Stream(hang=True)
        model, seen = self.model(stream)
        task = asyncio.create_task(model.generate([], {}, 5))
        await asyncio.sleep(0.02)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await model.recovery
        self.assertTrue(stream.closed)
        await model.close()

    async def test_token_limit_never_executes_partial_json_or_retries(self):
        stream = Stream(
            [
                {
                    'message': {'content': '{"decision":"AUTHORIZE"'},
                    'done': True,
                    'done_reason': 'length',
                }
            ]
        )
        model, seen = self.model(stream)
        with self.assertRaises(GenerationError):
            await model.generate([], {}, 1)
        self.assertIsNone(model.recovery)
        self.assertEqual(len(seen), 1)
        await model.close()

    async def test_real_stream_timeout_delivers_only_complete_part_before_turn_deadline(self):
        raw = (
            '{"action":"ASK:H1","visit_end":true,"parts":['
            + json.dumps(wire_part(part('Complete text.')))
            + ',{"kind":"LAB"'
        )
        stream = Stream([{'message': {'content': raw}}], hang=True)
        model, seen = self.model(stream, with_decision=True)
        out = await Engine(model, FixedKB(), deadline=0.8).turn(
            new_session('A', ['arash']), 'Explain this'
        )
        self.assertIsNone(out['error'])
        self.assertTrue(out['partial'])
        self.assertIn('Complete text.', out['answer'])
        self.assertFalse(out['session']['ended'])
        self.assertEqual(out['session']['requests'], [])
        await model.recovery
        self.assertTrue(stream.closed)
        self.assertEqual([p for p, _ in seen].count('/api/chat'), 2)
        await model.close()

    async def test_unexpected_native_tool_proposal_is_not_partial_success(self):
        raw = '{"parts":[' + json.dumps(wire_part(part('Complete text.'))) + ']'
        stream = Stream(
            [
                {'message': {'content': raw}},
                {'message': {'tool_calls': [{'function': {'name': 'anything'}}]}},
            ]
        )
        model, seen = self.model(stream, with_decision=True)
        out = await Engine(model, FixedKB()).turn(new_session('A', ['arash']), 'Explain')
        self.assertIsNone(out['error'])
        self.assertFalse(out['partial'])
        self.assertEqual(out['outcome'], 'UNAVAILABLE')
        self.assertEqual(out['session']['requests'], [])
        self.assertTrue(out['ready_for_next_turn'])
        await model.recovery
        await model.close()

    async def test_other_unrelated_model_is_not_unloaded(self):
        seen = []

        def handler(request):
            seen.append(request.url.path)
            if request.url.path == '/api/tags':
                return httpx.Response(200, json={'models': [{'name': BASE}]})
            if request.url.path == '/api/ps':
                return httpx.Response(
                    200, json={'models': [{'name': FINE}, {'name': 'unrelated:model'}]}
                )
            return httpx.Response(200, json={})

        model = Model(
            client=httpx.AsyncClient(
                base_url='http://local', transport=httpx.MockTransport(handler)
            )
        )
        with self.assertRaises(GenerationError):
            await model.check(switch=True)
        self.assertNotIn('/api/generate', seen)
        await model.close()


if __name__ == '__main__':
    unittest.main()
