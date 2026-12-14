"""Regression for the 2026-11-20 run: no cold-start feedback loop after a deadline."""

import asyncio
import copy
import json
import unittest
import httpx
from fast_agent.model import Model, GenerationError, BASE
from fast_agent import context
from fast_agent.engine import Engine
from fast_agent.state import new_session
from test_engine import FixedKB


class TimedStream(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for delay, content, done in self.chunks:
            if delay is None:
                await asyncio.Event().wait()
            await asyncio.sleep(delay)
            yield (
                json.dumps(dict(message=dict(content=content), done=done, done_reason='stop'))
                + '\n'
            ).encode()

    async def aclose(self):
        self.closed = True


class Runner:
    """A cold load exceeds the short call budget, as it did in the uploaded run."""

    def __init__(self, first):
        self.loaded = True
        self.first = first
        self.chats = 0
        self.controls = []
        self.streams = []

    async def handle(self, request):
        if request.url.path == '/api/generate':
            keep = json.loads(request.content)['keep_alive']
            self.controls.append(keep)
            if keep == 0:
                self.loaded = False
            else:
                await asyncio.sleep(0.2)
                self.loaded = True
            return httpx.Response(200, json={'done': True})
        if request.url.path == '/api/ps':
            return httpx.Response(200, json={'models': [{'name': BASE}] if self.loaded else []})
        self.chats += 1
        if not self.loaded:
            await asyncio.sleep(0.2)
            self.loaded = True
        stream = TimedStream(self.first if self.chats == 1 else [(0.01, '{"ok":true}', True)])
        self.streams.append(stream)
        return httpx.Response(200, stream=stream)

    def model(self):
        model = Model(
            client=httpx.AsyncClient(
                base_url='http://local', transport=httpx.MockTransport(self.handle)
            )
        )
        model.DRAIN_SECONDS = 0.3
        return model


class ResidentRecovery(unittest.IsolatedAsyncioTestCase):
    async def test_timed_out_answer_finishes_without_unloading_and_next_turn_works(self):
        runner = Runner([(0.01, '{"ok":', False), (0.18, 'true}', True)])
        model = runner.model()
        with self.assertRaises(GenerationError):
            await model.generate([], {}, 0.12)
        await model.recovery
        self.assertEqual(runner.controls, [])
        for _ in range(6):
            self.assertEqual(await model.generate([], {}, 0.12), {'ok': True})
        self.assertTrue(all(s.closed for s in runner.streams))
        self.assertTrue(runner.loaded)
        await model.close()

    async def test_hard_reset_rewarms_before_next_short_call(self):
        runner = Runner([(0.01, '{', False), (None, '', False)])
        model = runner.model()
        model.DRAIN_SECONDS = 0.04
        with self.assertRaises(GenerationError):
            await model.generate([], {}, 0.12)
        await model.recovery
        self.assertEqual(runner.controls, [0, -1])
        self.assertEqual(await model.generate([], {}, 0.12), {'ok': True})
        self.assertTrue(runner.streams[0].closed)
        await model.close()

    async def test_cancel_has_no_late_action_or_question_replay(self):
        runner = Runner([(0.01, '{"action":', False), (0.12, '"ASK:H1"}', True)])
        model = runner.model()
        task = asyncio.create_task(model.generate([], {}, 1))
        await asyncio.sleep(0.04)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await model.recovery
        self.assertEqual(runner.chats, 1)
        self.assertEqual(runner.controls, [])
        self.assertEqual(await model.generate([], {}, 0.12), {'ok': True})
        await model.close()

    async def test_pending_cleanup_does_not_launch_overlapping_generation(self):
        runner = Runner([(0.01, '{', False), (0.25, '}', True)])
        model = runner.model()
        with self.assertRaises(GenerationError):
            await model.generate([], {}, 0.12)
        with self.assertRaisesRegex(GenerationError, 'finishing cleanup'):
            await model.generate([], {}, 0.12)
        self.assertEqual(runner.chats, 1)
        await model.recovery
        self.assertEqual(await model.generate([], {}, 0.12), {'ok': True})
        await model.close()

    async def test_manual_recover_reloads_without_replaying_user_input(self):
        runner = Runner([])
        model = runner.model()
        await model.recover()
        self.assertEqual(runner.controls, [0, -1])
        self.assertEqual(runner.chats, 0)
        await model.close()

    async def test_transport_timeout_during_drain_also_rewarms(self):
        class TimeoutStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'{"message":{"content":"{"},"done":false}\n'
                await asyncio.sleep(0.18)
                raise httpx.ReadTimeout('fixture backend stopped producing bytes')

            async def aclose(self):
                pass

        runner = Runner([])

        async def handler(request):
            result = await runner.handle(request)
            if request.url.path == '/api/chat' and runner.chats == 1:
                return httpx.Response(200, stream=TimeoutStream())
            return result

        model = Model(
            client=httpx.AsyncClient(
                base_url='http://local', transport=httpx.MockTransport(handler)
            )
        )
        model.DRAIN_SECONDS = 0.3
        with self.assertRaises(GenerationError):
            await model.generate([], {}, 0.12)
        await model.recovery
        self.assertEqual(runner.controls, [0, -1])
        self.assertEqual(await model.generate([], {}, 0.12), {'ok': True})
        await model.close()

    async def test_close_reaps_interrupted_reader(self):
        runner = Runner([(0.01, '{', False), (0.18, '}', True)])
        model = runner.model()
        with self.assertRaises(GenerationError):
            await model.generate([], {}, 0.12)
        await model.close()
        self.assertTrue(runner.streams[0].closed)
        self.assertTrue(model.recovery.done())


class FollowupInput(unittest.TestCase):
    def test_topic_selection_preserves_method_from_previous_visitor_request(self):
        class KB:
            def topic_names(self, docs):
                return [
                    {'document': d, 'title': 'Custom excavation quadruped', 'kind': 'project'}
                    for d in docs
                ]

        session = {
            'context': {
                'user': 'What is inverse kinematics?',
                'request_text': 'What is inverse kinematics?',
                'documents': ['lunabotics'],
                'request_documents': [],
            }
        }
        options = context.choices(session, KB())
        bound = context.bind('Did you use it for your quadruped?', 'TOPIC_1', options)
        self.assertIn('What is inverse kinematics?', bound['query'])
        self.assertEqual(bound['related_requests'], ['What is inverse kinematics?'])
        self.assertTrue(bound['query'].startswith('Did you use it for your quadruped?'))

    def test_unrelated_question_does_not_inherit_prior_method(self):
        opts = {
            'TOPIC_1': {
                'titles': ['Quadruped'],
                'documents': ['lunabotics'],
                'visitor_request': 'What is inverse kinematics?',
                'usage': 'FOLLOW_UP',
            }
        }
        result = context.bind('What is trajectory prediction?', 'NONE', opts)
        self.assertEqual(result['query'], 'What is trajectory prediction?')
        self.assertEqual(result['related_requests'], [])


if __name__ == '__main__':
    unittest.main()
