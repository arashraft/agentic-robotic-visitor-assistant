import asyncio
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from audio_agent.app import AudioApp
from audio_agent.client import AudioClient, AudioError
from audio_agent.controller import Controller
from audio_agent.dialogue import AudioEngine, AudioModel
from test_audio_handoff import PEOPLE, queued, delivered, ready_staff
from test_engine import FixedKB, offered
from test_generation_recovery import QueueModel, CONTROL, GOOD


class Log:
    def __init__(self):
        self.rows = []

    def __call__(self, *a, **kw):
        self.rows.append((a, kw))

    def say(self, *a):
        self.rows.append(a)


class FakeAudio:
    warm = True

    def __init__(self, steps=()):
        self.steps = list(steps)
        self.calls = []

    async def request(self, op, *args, **kw):
        self.calls.append((op, kw))
        value = self.steps.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


class Runtime(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.c = Controller('Maya', ['arash', 'fallah'], PEOPLE)
        self.m = QueueModel(CONTROL, GOOD)
        self.audio = FakeAudio()
        self.log = Log()
        self.app = AudioApp(
            self.c,
            AudioEngine(AudioModel(self.m), FixedKB()),
            self.audio,
            None,
            self.folder,
            self.log,
            SimpleNamespace(speech_wait=30, mic_threshold=None, end_silence=1, name='Maya'),
        )
        self.stdout = io.StringIO()
        self.redirect = contextlib.redirect_stdout(self.stdout)
        self.redirect.__enter__()

    async def asyncTearDown(self):
        await self.app.stop_job()
        self.redirect.__exit__(None, None, None)
        self.temp.cleanup()

    async def finish(self, kind, result, meta=None):
        async def value():
            if isinstance(result, Exception):
                raise result
            return result

        self.app.launch(kind, value(), meta)
        await asyncio.sleep(0)
        await self.app.completed()

    async def test_no_speech_does_not_end_visit_or_call_llm(self):
        for _ in range(4):
            await self.finish(
                'listen', dict(audio_event='NO_SPEECH', confident=False, text=''), 'VISITOR'
            )
        self.assertEqual(self.m.calls, 0)
        self.assertFalse(self.c.session['ended'])
        self.assertEqual(self.c.phase, 'VISITOR')

    async def test_mic_eof_keeps_current_staff_confirmation(self):
        self.app.c = ready_staff()
        c = self.app.c
        c.staff_reply('Remember this answer.')
        delivered(c)
        old = copy.deepcopy(c.data)
        await self.finish(
            'listen', dict(audio_event='DEVICE_ERROR', text='', confident=False), 'STAFF_CONFIRM'
        )
        self.assertTrue(self.app.need_health)
        self.assertEqual(c.data, old)
        self.assertEqual(self.m.calls, 0)

    async def test_playback_loss_replays_only_saved_suffix_no_new_llm(self):
        queued(self.c)
        boxid = self.c.outbox['id']
        await self.finish(
            'say',
            dict(playback_ok=False, remaining_text='Saved suffix.', error='disconnect'),
            dict(id=boxid, text=self.c.outbox['text'], kind='VISITOR_TURN'),
        )
        self.assertEqual(self.c.outbox['remaining'], 'Saved suffix.')
        await self.finish('health', dict(ready=True))
        self.app.next_at = 0
        self.audio.steps = [dict(playback_ok=True)]
        self.app.schedule()
        await asyncio.sleep(0)
        await self.app.completed()
        self.assertEqual(self.audio.calls[-1], ('say', {'text': 'Saved suffix.'}))
        self.assertEqual(self.m.calls, 0)
        self.assertEqual(len(self.c.session['requests']), 1)
        self.assertEqual(self.c.phase, 'WAIT_SUPERVISOR')

    async def test_failed_asr_never_becomes_consent_or_staff_reply(self):
        self.app.c = ready_staff()
        await self.finish(
            'listen', dict(audio_event='UNCLEAR_SPEECH', text='yes', confident=False), 'STAFF_REPLY'
        )
        self.assertEqual(self.app.c.data['draft_reply'], '')
        self.assertNotIn('reply', self.app.c.request())
        self.assertEqual(self.m.calls, 0)

    async def test_staff_reply_bypasses_rag(self):
        self.app.c = ready_staff()
        await self.finish(
            'listen',
            dict(audio_event='SPEECH', text='A real answer from the supervisor.', confident=True),
            'STAFF_REPLY',
        )
        self.assertEqual(self.m.calls, 0)
        self.assertEqual(self.app.c.data['draft_reply'], 'A real answer from the supervisor.')

    async def test_confirmation_timeout_does_not_approve(self):
        self.app.c = ready_staff()
        c = self.app.c
        c.staff_reply('Important answer.')
        delivered(c)
        await self.finish('confirm', TimeoutError('deadline'), 'yes')
        self.assertEqual(c.phase, 'STAFF_CONFIRM')
        self.assertNotIn('reply', c.request())
        await self.app.command('/confirm')
        self.assertEqual(c.request()['delivery_status'], 'REPLY_CONFIRMED')

    async def test_next_visitor_turn_works_after_dialogue_exception(self):
        await self.finish('turn', RuntimeError('test model failure'))
        self.assertIn('another question', self.c.outbox['text'])
        delivered(self.c)
        await self.finish(
            'listen', dict(audio_event='SPEECH', text='CAA-GMM details', confident=True), 'VISITOR'
        )
        await self.app.job
        await self.app.completed()
        self.assertIn('CAA-GMM', self.c.outbox['text'])

    async def test_pause_stops_listening_and_retry_resumes(self):
        self.app.launch('listen', asyncio.sleep(60), 'VISITOR')
        await self.app.command('/pause')
        self.assertIsNone(self.app.job)
        self.assertTrue(self.c.data['paused'])
        await self.app.command('/retry')
        self.assertFalse(self.c.data['paused'])
        self.assertTrue(self.app.need_health)

    async def test_depart_while_generating_no_request_committed(self):
        self.app.launch('turn', asyncio.sleep(60))
        await self.app.command('/depart')
        self.assertIsNone(self.app.job)
        self.assertEqual(self.c.phase, 'WAIT_NEW')
        self.assertFalse(self.c.session['requests'])

    async def test_new_archives_previous_visitor_request(self):
        queued(self.c)
        delivered(self.c)
        sid = self.c.session['id']
        await self.app.command('/new Alex')
        self.assertNotEqual(self.app.c.session['id'], sid)
        self.assertEqual(self.app.c.session['name'], 'Alex')
        old = json.loads((self.folder / (sid + '.json')).read_text())
        self.assertEqual(old['session']['requests'][0]['id'], 'request1')

    async def test_readback_confirm_rejected_while_speech_unfinished(self):
        self.app.c = ready_staff()
        c = self.app.c
        c.staff_reply('An answer.')
        await self.app.command('/confirm')
        self.assertNotIn('reply', c.request())
        self.assertEqual(c.outbox['kind'], 'STAFF_READBACK')

    async def test_warm_failure_allows_retry_without_deleting_session(self):
        self.audio.warm = False
        sid = self.c.session['id']
        await self.finish('warm', AudioError('EMEET missing'))
        self.assertTrue(self.c.data['paused'])
        self.assertEqual(self.c.session['id'], sid)
        await self.app.command('/retry')
        self.assertFalse(self.c.data['paused'])

    async def test_scripted_engine_request_enters_real_audio_handoff(self):
        m = QueueModel(
            dict(
                CONTROL,
                act='SEND',
                content='NONE',
                handoff_topic='CAA-GMM works for drones',
                recipient='arash',
            )
        )
        engine = AudioEngine(AudioModel(m), FixedKB())
        out = await engine.turn(self.c.session, 'Ask Arash whether CAA-GMM works for drones.')
        self.assertEqual(out['receipt']['status'], 'QUEUED_FOR_SUPERVISOR')
        self.assertNotIn('/reply', out['answer'])
        self.assertEqual(m.calls, 1)
        self.c.accept_turn(out)
        delivered(self.c)
        self.c.staff_arrived('arash')
        self.assertIn('CAA-GMM works for drones', self.c.outbox['text'])

    async def test_accept_old_offer_and_answer_new_question_keeps_old_question(self):
        self.c.data['session'] = offered()
        m = QueueModel(dict(CONTROL, act='ACCEPT'), GOOD)
        out = await AudioEngine(AudioModel(m), FixedKB()).turn(
            self.c.session, 'Please ask him. Also explain CAA-GMM.'
        )
        self.c.accept_turn(out)
        delivered(self.c)
        self.c.staff_arrived('arash')
        self.assertIn('How many layers does CAA-GMM have?', self.c.outbox['text'])
        self.assertEqual(out['receipt']['id'], 'existing')


WORKER = '''
import json,sys,time
from pathlib import Path
cancel=Path(sys.argv[1])
for line in sys.stdin:
 r=json.loads(line); op=r['op']
 if op=='die': sys.exit(2)
 if op=='hang': time.sleep(20)
 if op=='wait':
  while not cancel.exists(): time.sleep(.01)
 if op=='error': print(json.dumps(dict(id=r['id'],ok=False,error='Selected device missing')),flush=True)
 else: print(json.dumps(dict(id=r['id'],ok=True,data=dict(op=op,playback_ok=True))),flush=True)
'''


class Client(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory()
        p = Path(self.temp.name)
        self.client = AudioClient(
            p, p, p, command=[sys.executable, '-u', '-c', WORKER, str(p / 'cancel_audio')]
        )

    async def asyncTearDown(self):
        await self.client.close()
        self.temp.cleanup()

    async def test_device_error_keeps_warm_process(self):
        await self.client.request('warm', 2)
        pid = self.client.proc.pid
        with self.assertRaises(AudioError):
            await self.client.request('error', 2)
        self.assertTrue(self.client.warm)
        self.assertEqual(self.client.proc.pid, pid)
        self.assertEqual((await self.client.request('say', 2))['op'], 'say')

    async def test_cancellation_stops_recorder_then_allows_next_request(self):
        await self.client.request('warm', 2)
        pid = self.client.proc.pid
        t = asyncio.create_task(self.client.request('wait', 30))
        await asyncio.sleep(0.08)
        t.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await t
        self.assertEqual(self.client.proc.pid, pid)
        self.assertEqual((await self.client.request('listen', 2))['op'], 'listen')

    async def test_dead_worker_can_restart_and_warm_again(self):
        await self.client.request('warm', 2)
        with self.assertRaises(EOFError):
            await self.client.request('die', 2)
        self.assertFalse(self.client.warm)
        await self.client.request('warm', 2)
        self.assertTrue(self.client.warm)

    async def test_unresponsive_child_is_killed_on_deadline(self):
        await self.client.request('warm', 2)
        proc = self.client.proc
        start = time.monotonic()
        with self.assertRaises(asyncio.TimeoutError):
            await self.client.request('hang', 0.05)
        self.assertLess(time.monotonic() - start, 4)
        self.assertIsNotNone(proc.returncode)
        self.assertIsNone(self.client.proc)
        await self.client.request('warm', 2)
        self.assertTrue(self.client.warm)

    async def test_operations_never_overlap(self):
        rows = await asyncio.gather(*(self.client.request(str(i), 2) for i in range(4)))
        self.assertEqual([r['op'] for r in rows], ['0', '1', '2', '3'])


class FullLoop(unittest.IsolatedAsyncioTestCase):
    async def test_ask_real_staff_confirm_return_then_next_question_with_disconnect(self):
        class Console:
            def __init__(self):
                self.queue = asyncio.Queue()

            async def get(self):
                return await self.queue.get()

            def close(self):
                pass

            def command(self, text):
                self.queue.put_nowait((text, time.monotonic()))

        class Audio:
            warm = True

            def __init__(self):
                self.listen = iter(
                    [
                        'Ask Arash about CAA-GMM for drones.',
                        'We have not tested it for drones.',
                        'Yes, exactly.',
                        'What is CAA-GMM?',
                    ]
                )
                self.failed = False
                self.calls = []

            async def request(self, op, *args, **kw):
                self.calls.append((op, kw))
                if op == 'say':
                    if kw['text'].startswith('Dr. Arash Raftari said:') and not self.failed:
                        self.failed = True
                        return dict(
                            playback_ok=False,
                            error='Injected EMEET disconnect',
                            remaining_text=kw['text'],
                        )
                    return dict(playback_ok=True)
                if op == 'health':
                    return dict(ready=True)
                if op == 'listen':
                    text = next(self.listen, None)
                    if text is None:
                        await asyncio.sleep(60)
                    return dict(audio_event='SPEECH', confident=True, text=text)

        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            model = QueueModel(
                dict(
                    CONTROL,
                    act='SEND',
                    content='NONE',
                    handoff_topic='CAA-GMM for drones',
                    recipient='arash',
                ),
                dict(kind='CONFIRM'),
                CONTROL,
                GOOD,
            )
            c = Controller('Maya', ['arash'], PEOPLE)
            c.greeting()
            console = Console()
            audio = Audio()
            app = AudioApp(
                c,
                AudioEngine(AudioModel(model), FixedKB()),
                audio,
                console,
                Path(td),
                Log(),
                SimpleNamespace(name='Maya', speech_wait=30, mic_threshold=None, end_silence=1),
            )

            async def wait_for(condition):
                deadline = time.monotonic() + 6
                while not condition():
                    if time.monotonic() > deadline:
                        self.fail('Audio loop did not progress: ' + str(c.status()))
                    await asyncio.sleep(0.005)

            task = asyncio.create_task(app.run())
            try:
                await wait_for(lambda: c.phase == 'WAIT_SUPERVISOR' and not c.outbox)
                console.command('/staff arash')
                await wait_for(lambda: c.phase == 'WAIT_VISITOR' and not c.outbox)
                self.assertEqual(c.request()['reply'], 'We have not tested it for drones.')
                console.command('/visitor')
                await wait_for(
                    lambda: len(c.session['history']) >= 3 and c.phase == 'VISITOR' and not c.outbox
                )
                self.assertEqual(c.session['requests'][0]['status'], 'DELIVERED')
                # One documented-contact turn, two calls for the next answer,
                # and one staff confirmation; no redundant contact selector.
                self.assertEqual(model.calls, 4)
                self.assertTrue(audio.failed)
                self.assertEqual(sum(op == 'health' for op, _ in audio.calls), 1)
                self.assertEqual(
                    sum(e['event'] == 'SUPERVISOR_NEEDED' for e in c.data['events']), 1
                )
                self.assertEqual(
                    sum(e['event'] == 'REPLY_PLAYED_TO_VISITOR' for e in c.data['events']), 1
                )
                console.command('/quit')
                await asyncio.wait_for(task, 2)
            finally:
                if not task.done():
                    task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
