import copy
from concurrent.futures import Future
import json
from pathlib import Path
import tempfile
import unittest
import robot_fixture
from robot_agent.flow import FastFlow
from tools.audio_worker import CancelFlags
from test_robot_bridge import BridgeTests, proof, roster
from test_robot_presence import Port as PresencePort


class MissionPort(PresencePort):
    def __init__(self, bridge):
        super().__init__()
        self.bridge = bridge
        self.person = 'person_0001'
        self.revision = 1
        self.navigation = []
        self.result = None
        self.gesture = None

    def proof(self):
        return proof(self.person, self.revision) if self.valid else None

    def find(self, person):
        self.revision += 1
        self.navigation.append(person)
        self.result = None
        return self.revision

    def outcome(self, ticket):
        return self.result

    def request(self, g):
        self.revision += 1
        return self.revision

    def choose_gesture(self, result, epoch):
        return self.gesture

    def submit(self, op, **kw):
        if op in ('listen', 'route', 'robot_say', 'playback_ack'):
            kw.setdefault('proof', self.proof())
        return super().submit(op, **kw)

    def arrived(self, person):
        self.person = person
        self.result = dict(state='PERSON_REACHED', person=person, revision=self.revision)


class MissionExchange(BridgeTests):
    # This suite shares Bridge's setup/helpers but intentionally does not rerun
    # all BridgeTests: unittest loads only the methods below through load_tests.
    async def pump(self):
        for _ in range(30):
            if self.f.future is None:
                return
            op, kw, fut = self.p.jobs[-1]
            if op == 'listen':
                return
            if not fut.done():
                fut.set_result(await self.b.operation(dict(op=op, **kw)))
            self.now += 0.1
            self.p.stamp = round(self.now * 1e9)
            self.f.tick(self.now)
        self.fail('Unexpected control-loop recursion')

    async def utterance(self, text):
        self.now += 0.2
        self.p.stamp = round(self.now * 1e9)
        self.f.tick(self.now)
        op, kw, fut = self.p.jobs[-1]
        self.assertEqual(op, 'listen')
        fut.set_result(dict(confident=True, audio_event='SPEECH', text=text))
        self.now += 0.1
        self.f.tick(self.now)
        await self.pump()

    def start_flow(self):
        self.now = 0.0
        self.p = MissionPort(self.b)
        self.f = FastFlow(self.p)
        self.f.session = self.b.c.session['id']
        self.f.visitor = 'person_0001'
        self.f.stage = 'VISITOR'

    async def test_real_flow_find_staff_readback_return_deliver_goodbye(self):
        self.start_flow()
        self.engine.kind = 'ask'
        await self.utterance('Please ask Arash about CAA-GMM.')
        self.assertEqual(self.f.stage, 'FIND_STAFF')
        self.assertEqual(self.p.navigation, ['person_0009'])
        self.assertEqual(self.b.c.phase, 'WAIT_SUPERVISOR')
        self.p.arrived('person_0009')
        self.now += 0.1
        self.f.tick(self.now)
        await self.pump()
        self.assertEqual(self.f.stage, 'STAFF')
        self.assertEqual(self.b.c.phase, 'STAFF_REPLY')
        await self.utterance('It needs more validation.')
        self.assertEqual(self.b.c.phase, 'STAFF_CONFIRM')
        self.assertEqual(len(self.p.navigation), 1)
        await self.utterance('Yes, take that answer back.')
        self.assertEqual(self.f.stage, 'RETURN')
        self.assertEqual(self.p.navigation, ['person_0009', 'person_0001'])
        self.p.arrived('person_0001')
        self.now += 0.1
        self.f.tick(self.now)
        await self.pump()
        self.assertEqual(self.b.c.session['requests'][0]['status'], 'DELIVERED')
        self.assertEqual(self.f.stage, 'VISITOR')
        self.engine.kind = 'end'
        await self.utterance('Goodbye.')
        self.assertEqual(self.f.stage, 'IDLE')
        self.assertEqual(self.p.searches, 1)
        self.assertTrue(self.b.c.session['ended'])

    async def test_flow_unplug_keeps_outbox_and_recovers_without_second_model_call(self):
        self.start_flow()
        self.engine.kind = 'ask'
        self.audio.result = dict(playback_ok=False, error='USB', remaining_text='Saved suffix.')
        await self.utterance('Please ask Arash.')
        self.assertEqual(self.f.stage, 'AUDIO_WAIT')
        self.assertEqual(self.p.navigation, [])
        self.audio.result = dict(ready=True, playback_ok=True)
        self.now += 3
        self.p.stamp = int(self.now * 1e9)
        self.f.tick(self.now)
        await self.pump()
        self.assertEqual(self.f.stage, 'FIND_STAFF')
        self.assertEqual(self.engine.calls, 1)

    async def test_flow_departure_drains_then_closes_real_bridge(self):
        self.start_flow()
        self.f.submit('listen')
        old = self.f.future
        self.p.status = 'ABSENT'
        self.p.valid = False
        for i in range(28):
            self.now = i * 0.2
            self.p.stamp = int(self.now * 1e9)
            self.f.tick(self.now)
        self.assertEqual(self.f.stage, 'DEPARTURE_DRAIN')
        self.assertEqual(self.p.searches, 1)
        old.set_result(dict(confident=True, text='Yes please ask him', audio_event='SPEECH'))
        self.now += 0.2
        self.f.tick(self.now)
        await self.pump()
        self.assertEqual(self.f.stage, 'IDLE')
        self.assertTrue(self.b.c.session['ended'])
        self.assertEqual(self.engine.calls, 0)
        self.assertEqual(self.p.navigation, [])

    async def test_ack_is_required_before_navigation(self):
        self.start_flow()
        self.f.after = 'FIND_STAFF'
        self.f.staff = 'person_0009'
        self.f.completed('robot_say', dict(playback_ok=True, outbox_id='x'), 0)
        self.assertEqual(self.p.jobs[-1][0], 'playback_ack')
        self.assertEqual(self.p.navigation, [])

    async def test_canceled_last_chunk_cannot_trigger_navigation(self):
        self.start_flow()
        self.f.after = 'FIND_STAFF'
        self.f.staff = 'person_0009'
        self.f.last_speech = 'done'
        self.f.target_audio_interrupted = True
        self.f.completed(
            'robot_say', dict(playback_ok=False, canceled=True, spoken='done', chunks=[]), 0
        )
        self.assertEqual(self.f.stage, 'AUDIO_WAIT')
        self.assertFalse(self.f.audio_retry['output_complete'])
        self.assertEqual(self.p.navigation, [])

    async def test_audio_retry_does_not_latch_after_two_attempts(self):
        self.start_flow()
        self.f.stage = 'AUDIO_WAIT'
        self.f.audio_retry = dict(stage='VISITOR', op='listen', attempts=2, next_check=0)
        self.f.audio_tick(3)
        self.assertEqual(self.p.jobs[-1][0], 'audio_health')


class CancelTests(unittest.TestCase):
    def test_both_flags_cancel_without_deleting_native_flag(self):
        with tempfile.TemporaryDirectory() as td:
            private = Path(td) / 'private'
            native = Path(td) / 'native'
            flags = CancelFlags(private, native)
            self.assertFalse(flags.exists())
            native.touch()
            self.assertTrue(flags.exists())
            private.touch()
            private.unlink()
            self.assertTrue(flags.exists())
            self.assertTrue(native.exists())
            native.unlink()
            self.assertFalse(flags.exists())


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(CancelTests))
    for name in MissionExchange.__dict__:
        if name.startswith('test_'):
            suite.addTest(MissionExchange(name))
    return suite
