import robot_fixture
import unittest
from concurrent.futures import Future
from types import SimpleNamespace as Box
from robot_agent.presence import ClassicFlow, LossWindow, observation, frame_sample


class Port:
    def __init__(self):
        self.status = 'PRESENT'
        self.ready = True
        self.valid = True
        self.same = True
        self.stamp = 0
        self.searches = 0
        self.cancels = []
        self.events = []
        self.jobs = []

    def target_status(self):
        return dict(valid=self.valid, same_encounter=self.same)

    def target_valid(self):
        return self.valid

    def classic_observation(self, _):
        return self.status, self.stamp

    def classic_search_ready(self):
        return self.ready

    def submit(self, op, **kw):
        f = Future()
        self.jobs.append((op, kw, f))
        return f

    def hold(self):
        pass

    def finish_request(self):
        pass

    def cancel_audio(self, v):
        self.cancels.append(v)

    def emit(self, event, **kw):
        self.events.append((event, kw))

    def wait_for_gesture(self):
        self.searches += 1

    def outcome(self, _):
        return None

    def gesture_packet(self, *_):
        return None


def ack(sid='old'):
    return {'answer': {'robot_state': {'session_id': sid, 'phase': 'ENDED'}}}


class Presence(unittest.TestCase):
    def setUp(self):
        self.port = Port()
        self.flow = ClassicFlow(self.port)
        self.flow.session = 'old'
        self.flow.visitor = 'person_1'
        self.flow.stage = 'VISITOR'

    def tick(self, t):
        self.port.stamp = round(t * 1e9)
        self.flow.tick(t)

    def loss(self, kind='ABSENT', until=5.2):
        self.port.status = kind
        self.port.valid = False
        for i in range(round(until * 5) + 1):
            self.tick(i / 5)

    def test_left_during_route_search_resumes_without_waiting_for_llm_close_is_bound(self):
        self.flow.submit('route', question='old secret')
        old = self.flow.future
        self.loss()
        self.assertEqual(self.port.searches, 1)
        self.assertEqual(self.flow.stage, 'DEPARTURE_DRAIN')
        self.assertIsNone(self.flow.session)
        self.assertTrue(self.port.cancels[-1])
        self.assertEqual(len(self.port.jobs), 1)
        old.set_result(
            {
                'answer': {
                    'spoken': 'old secret',
                    'consultation_task': {'consented': True},
                    'robot_state': {'session_id': 'old', 'phase': 'WAIT_SUPERVISOR'},
                }
            }
        )
        self.tick(6)
        op, kw, close = self.port.jobs[-1]
        self.assertEqual((op, kw['command'], kw['session_id']), ('robot_command', 'end', 'old'))
        self.assertFalse(any(x[0] == 'robot_say' for x in self.port.jobs))
        self.assertIsNone(self.flow.task)
        close.set_result(ack())
        self.tick(6.2)
        self.assertEqual(self.flow.stage, 'IDLE')
        self.assertFalse(self.port.cancels[-1])
        self.assertEqual(self.port.searches, 1)

    def test_departure_inside_audio_wait_and_late_health_never_replays(self):
        self.flow.stage = 'AUDIO_WAIT'
        self.flow.audio_retry = {
            'stage': 'VISITOR',
            'op': 'robot_say',
            'text': 'old answer',
            'attempts': 2,
        }
        self.flow.submit('audio_health')
        old = self.flow.future
        self.loss('AWAY')
        self.assertEqual(self.port.searches, 1)
        old.set_result({'ready': True})
        self.tick(5.6)
        self.assertEqual(self.port.jobs[-1][1]['reason'], 'VISITOR_WALKED_AWAY')
        self.assertNotIn('robot_say', [op for op, _, _ in self.port.jobs])
        self.assertIsNone(self.flow.audio_retry)

    def test_short_occlusion_recovers_same_session_and_discards_cross_gap_capture(self):
        self.flow.submit('listen')
        old = self.flow.future
        self.loss(until=0.8)
        old.set_result({'confident': True, 'text': 'yes ask him'})
        self.tick(1.0)
        self.port.valid = True
        self.port.status = 'PRESENT'
        self.tick(1.2)
        self.tick(1.6)
        self.assertEqual(self.flow.stage, 'VISITOR')
        self.assertEqual(self.flow.session, 'old')
        self.assertNotIn('route', [op for op, _, _ in self.port.jobs])
        self.assertEqual(self.port.searches, 0)

    def test_stationary_while_silent_or_camera_stale_or_guard_down(self):
        self.flow.submit('listen')
        for i in range(35):
            self.tick(i * 0.2)
        self.assertEqual(self.flow.stage, 'VISITOR')
        self.assertEqual(self.port.searches, 0)
        self.loss('UNKNOWN', 10)
        self.assertEqual(self.flow.stage, 'VISITOR_GRACE')
        self.assertEqual(self.port.searches, 0)
        self.port.ready = False
        self.loss('ABSENT')
        self.assertEqual(self.port.searches, 0)
        self.port.ready = True
        self.tick(7)
        self.assertEqual(self.port.searches, 1)

    def test_close_handle_begin_during_loss_and_wrong_id_never_accepted(self):
        self.flow.session = None
        self.flow.submit('robot_command', command='begin')
        begin = self.flow.future
        self.loss(until=0.6)
        begin.set_result({'answer': {'robot_state': {'session_id': 'fresh', 'phase': 'VISITOR'}}})
        for i in range(4, 29):
            self.tick(i * 0.2)
        self.assertEqual(self.port.jobs[-1][1]['session_id'], 'fresh')
        self.port.jobs[-1][2].set_result(ack('wrong'))
        self.tick(6)
        self.assertEqual(self.flow.stage, 'PAUSED')

    def test_return_timeout_ends_and_staff_absence_is_not_visitor_departure(self):
        self.flow.stage = 'RETURN'
        self.flow.deadline = 10
        self.tick(10.1)
        self.assertEqual(self.port.searches, 1)
        self.assertEqual(self.port.jobs[-1][1]['reason'], 'ORIGINAL_VISITOR_NOT_REACHED')
        self.setUp()
        self.flow.task = 'consult_1'
        self.flow.audio_retry = {'stage': 'STAFF', 'op': 'listen', 'attempts': 2}
        self.flow.stage = 'AUDIO_WAIT'
        self.loss()
        self.assertEqual(self.port.searches, 0)
        self.assertEqual(self.flow.stage, 'STAFF_ABORT')
        self.assertEqual(self.port.jobs[-1][1]['command'], 'unavailable')
        self.assertEqual(self.port.jobs[-1][1]['task_id'], 'consult_1')

    def test_healthy_visible_track_survives_an_untracked_bystander(self):
        frame = frame_sample(
            10**9,
            [],
            [
                Box(
                    label='person', sublabel='', tracking_available=True, tracking_state=1, tid='7'
                ),
                Box(
                    label='person',
                    sublabel='',
                    tracking_available=False,
                    tracking_state=0,
                    tid='99',
                ),
            ],
            lambda o: o.tid,
            None,
        )
        self.assertEqual(observation(frame, 1.1, '7', True, 2)[0], 'PRESENT')
        self.assertEqual(observation(frame, 1.1, '8', True, 2)[0], 'UNKNOWN')

    def test_no_new_gesture_job_until_old_session_is_positively_ended(self):
        self.flow.submit('robot_say', text='old speech')
        old = self.flow.future
        self.loss()
        old.set_result({'playback_ok': False, 'canceled': True})
        self.tick(5.6)
        closing = self.flow.future
        for n in range(10):
            self.tick(6 + 0.2 * n)
        self.assertIs(self.flow.future, closing)
        self.assertNotIn('gesture', [op for op, _, _ in self.port.jobs])
        closing.set_result(ack())
        self.tick(8.1)
        self.port.gesture_packet = lambda *args: dict(epoch=self.flow.epoch)
        self.tick(8.3)
        self.assertEqual(self.port.jobs[-1][0], 'gesture')
        self.assertEqual(self.flow.stage, 'IDLE')
        self.assertIsNone(self.flow.session)

    def test_distinct_navigation_fault_or_operator_hold_is_not_departure(self):
        self.flow.stage = 'RETURN'
        self.flow.deadline = 60
        self.port.outcome = lambda _: dict(state='REQUEST_FAILED', reason='NAVIGATION_FAILURE')
        self.tick(10.0)
        self.assertEqual(self.flow.stage, 'PAUSED')
        self.assertEqual(self.port.searches, 0)
        self.flow.fault('OPERATOR_HOLD')
        self.tick(11.0)
        self.assertEqual(self.flow.stage, 'PAUSED')
        self.assertEqual(self.port.searches, 0)

    def test_debounce_repeated_stale_or_out_of_order_frames_not_departure(self):
        wnd = LossWindow()
        for i in range(50):
            self.assertFalse(wnd.update('ABSENT', 100, i / 5))
        for i in range(18):
            self.assertFalse(wnd.update('ABSENT', round(1e9 + i * 2e8), 12 + i * 0.2))
        self.assertFalse(wnd.update('UNKNOWN', None, 17))
        self.assertFalse(wnd.update('ABSENT', 0, 22))
        self.assertFalse(wnd.update('ABSENT', 33_000_000_000, 33))

    def test_raw_frame_recognizes_other_id_predicted_track_and_range(self):
        o = lambda t, st=1: Box(
            label='person', sublabel='', tracking_available=True, tracking_state=st, tid=t
        )
        f = lambda objs, pts=(): frame_sample(10**9, pts, objs, lambda o: o.tid, (0, 0))
        self.assertEqual(observation(f([o('7')]), 1.1, '7', True, 2)[0], 'PRESENT')
        self.assertEqual(observation(f([o('8'), o('7', 2)]), 1.1, '7', True, 2)[0], 'ABSENT')
        self.assertEqual(
            observation(f([o('7')], [{'id': '7', 'xy': (4, 0)}]), 1.1, '7', True, 2)[0], 'AWAY'
        )
        self.assertEqual(observation(f([o('7')]), 1.1, '7', False, 2)[0], 'IDENTITY_LOST')
        self.assertEqual(observation(f([]), 1.7, '7', True, 2)[0], 'UNKNOWN')
        self.assertEqual(observation(f([o(None)]), 1.1, '7', True, 2)[0], 'UNKNOWN')
