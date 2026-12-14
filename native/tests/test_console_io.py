import ast
import json
import math
import threading
import time
import types
import unittest
from pathlib import Path
from collections import deque
from nav_common import AsyncTextWriter
from runtime_link import ChallengeReceiver


class WriterTests(unittest.TestCase):
    def test_blocked_sink_is_bounded_and_never_blocks_producer(self):
        blocked = threading.Event()
        entered = threading.Event()

        def sink(line):
            entered.set()
            blocked.wait(3)

        w = AsyncTextWriter(sink, capacity=4)
        try:
            w.submit('blocked')
            self.assertTrue(entered.wait(0.5))
            start = time.monotonic()
            for i in range(1000):
                w.submit(str(i))
            self.assertLess(time.monotonic() - start, 0.2)
            self.assertLessEqual(w.stats()['queued'], 4)
            self.assertGreater(w.stats()['dropped'], 0)
        finally:
            blocked.set()
            w.close()

    def test_sink_failure_is_reported(self):
        done = threading.Event()

        def sink(line):
            done.set()
            raise BrokenPipeError('SSH gone')

        w = AsyncTextWriter(sink)
        w.submit('x')
        self.assertTrue(done.wait(0.5))
        w.thread.join(0.5)
        self.assertIn('BrokenPipeError', w.stats()['error'])
        w.close()


# Execute the actual Console heartbeat method with controlled clocks/transport.
path = Path(__file__).resolve().parents[1] / 'src/go1_navigation/scripts/operator_goal.py'
node = next(n for n in ast.parse(path.read_text()).body if isinstance(n, ast.ClassDef))


class Header:
    def __init__(self):
        self.stamp = types.SimpleNamespace(sec=0, nanosec=0)


clock = types.SimpleNamespace(value=0.0)
ns = dict(
    Node=object,
    math=math,
    json=json,
    time=types.SimpleNamespace(monotonic=lambda: clock.value),
    Header=Header,
)
exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), ns)


class Sock:
    def __init__(self):
        self.packets = []
        self.replies = []

    def sendto(self, data, peer):
        self.replies.append(data)

    def recvfrom(self, n):
        if not self.packets:
            raise BlockingIOError()
        return self.packets.pop(0), ('127.0.0.1', 41001)


class HeartbeatTests(unittest.TestCase):
    def fixture(self):
        clock.value = 0.0
        n = ns['Console'].__new__(ns['Console'])
        n.alive = True
        n.last_packet = -1e9
        n.ever_heartbeat = False
        n.last_callback = None
        n.max_callback_gap = 0.0
        n.max_udp_gap = 0.0
        n.last_udp_gap = 0.0
        n.sequence_skips = 0
        n.sequence = -1
        n.a = types.SimpleNamespace(token='test')
        n.sock = Sock()
        n.link_receiver = ChallengeReceiver('test')
        n.link_gap_reported = False
        n.udp_received = 0
        n.ros_published = 0
        n.sent_heartbeats = deque(maxlen=64)
        n.guard_state = (0, {})
        n.events = []
        n.messages = []
        n.journal = types.SimpleNamespace(
            stats=lambda: {'stdout': {'error': None}, 'journal': {'error': None}},
            write=lambda event, **kw: n.events.append((event, kw)),
        )
        n.pub = types.SimpleNamespace(publish=n.messages.append)
        n.get_clock = lambda: types.SimpleNamespace(
            now=lambda: types.SimpleNamespace(
                to_msg=lambda: types.SimpleNamespace(sec=0, nanosec=int(clock.value * 1e9))
            )
        )
        return n

    def packet(self, n, t, seq, token='test'):
        clock.value = t
        if not n.sock.replies:
            n.sock.packets.append((token + ':0:').encode())
            n.heartbeat()
        nonce = n.sock.replies[-1].decode().split(':')[2] if n.sock.replies else ''
        n.sock.packets.append((token + ':' + str(seq) + ':' + nonce).encode())
        n.heartbeat()

    def test_fresh_packets_advance_and_duplicates_do_not_refresh(self):
        n = self.fixture()
        self.packet(n, 0, 1)
        self.packet(n, 0.05, 2)
        self.packet(n, 0.10, 2)
        self.assertEqual(n.ros_published, 2)
        self.assertEqual(n.last_packet, 0.05)

    def test_wrong_token_does_not_create_lease(self):
        n = self.fixture()
        self.packet(n, 0, 1, 'wrong')
        self.assertFalse(n.ever_heartbeat)
        self.assertEqual(n.ros_published, 0)

    def test_expiry_cannot_be_revived_by_queued_packet(self):
        n = self.fixture()
        self.packet(n, 0, 1)
        self.packet(n, 0.5, 2)
        self.assertTrue(n.alive)
        self.assertEqual(n.ros_published, 1)
        self.packet(n, 0.55, 3)
        self.assertEqual(n.ros_published, 2)

    def test_callback_gap_and_udp_gap_have_distinct_evidence(self):
        n = self.fixture()
        self.packet(n, 0, 1)
        for i in range(1, 15):
            clock.value = i * 0.05
            n.heartbeat()
        self.assertEqual(n.events[0][1]['timeout_kind'], 'UDP_RECEIVE_GAP')
        n = self.fixture()
        self.packet(n, 0, 1)
        clock.value = 0.7
        n.heartbeat()
        self.assertEqual(n.events[0][1]['timeout_kind'], 'CONSOLE_CALLBACK_GAP')

    def test_blocked_output_cannot_stall_heartbeat_method(self):
        n = self.fixture()
        release = threading.Event()
        entered = threading.Event()

        def sink(s):
            entered.set()
            release.wait(3)

        w = AsyncTextWriter(sink, 4)
        try:
            w.submit('blocked')
            self.assertTrue(entered.wait(0.5))
            n.journal.stats = lambda: {'stdout': w.stats(), 'journal': {'error': None}}
            began = time.monotonic()
            for i in range(1, 100):
                w.submit(str(i))
                self.packet(n, i * 0.05, i)
            self.assertLess(time.monotonic() - began, 0.2)
            self.assertTrue(n.alive)
            self.assertEqual(n.ros_published, 99)
        finally:
            release.set()
            w.close()
