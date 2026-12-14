"""Startup-only retry policy and ownership of a camera launch process group.

No ROS, SDK or motor API here. A retry is never allowed after origin commit.
Canceling a ROS future does not cancel the SDK call: a timed-out reset requires
the old camera process to exit before samples can authorize navigation.
"""

import math
import os
import signal
import subprocess


def stationary_driver(status, age):
    return (
        0 <= age < 0.3
        and status.get('posture_ready') is True
        and status.get('body_stationary') is True
        and not status.get('fault')
        and all(
            isinstance(status.get(k), (int, float))
            and math.isfinite(status[k])
            and abs(status[k]) < 0.01
            for k in ('vx_sent', 'vy_sent', 'wz_sent')
        )
    )


class StartupRecovery:
    WAIT_SECONDS = 20.0
    RESET_TIMEOUT = 8.0
    RESTART_TIMEOUT = 25.0
    MAX_RESTARTS = 2

    def __init__(self):
        self.stage = 'WAIT_CAMERA'
        self.generation = 0
        self.expected_generation = None
        self.restarts = 0
        self.reset_used = False
        self.bad_since = None
        self.pending_since = None
        self.cause = None
        self.error = None
        self.ready = False

    @property
    def blocking(self):
        return not self.ready and self.stage != 'OBSERVING'

    def observe_camera(self, generation, running, now):
        if self.ready or self.error or not running:
            return False
        allowed = (self.stage == 'WAIT_CAMERA' and self.generation == 0) or (
            self.stage == 'WAIT_RESTART' and generation == self.expected_generation
        )
        if allowed and generation > self.generation:
            self.generation = generation
            self.stage = 'OBSERVING'
            self.reset_used = False
            self.bad_since = self.pending_since = None
            return True  # caller discards all pre-generation startup samples
        if generation != self.generation and self.stage == 'OBSERVING':
            self.fail('UNEXPECTED_CAMERA_GENERATION')
        return False

    def step(self, now, stationary, cause):
        if self.ready or self.error:
            return None
        if self.stage == 'RESET_PENDING' and now - self.pending_since >= self.RESET_TIMEOUT:
            self.stage = 'NEED_RESTART'
            self.cause = 'RESET_SERVICE_TIMEOUT'
        if (
            self.stage in ('RESTART_PENDING', 'WAIT_RESTART')
            and now - self.pending_since >= self.RESTART_TIMEOUT
        ):
            self.fail('CAMERA_RESTART_TIMEOUT')
        if self.stage == 'OBSERVING':
            self.cause = cause
            if cause is None:
                self.bad_since = None
                return None
            if self.bad_since is None:
                self.bad_since = now
            if now - self.bad_since < self.WAIT_SECONDS or not stationary:
                return None
            if not self.reset_used:
                self.reset_used = True
                self.stage = 'RESET_PENDING'
                self.pending_since = now
                return 'RESET_TRACKING'
            self.stage = 'NEED_RESTART'
        if self.stage == 'NEED_RESTART' and stationary:
            if self.restarts >= self.MAX_RESTARTS:
                self.fail('STARTUP_RECOVERY_EXHAUSTED')
                return None
            self.restarts += 1
            self.stage = 'RESTART_PENDING'
            self.pending_since = now
            return 'RESTART_CAMERA'
        return None

    def reset_done(self, success, now):
        # A late reset response cannot release the camera-restart interlock.
        if self.stage != 'RESET_PENDING':
            return False
        self.stage = 'OBSERVING' if success else 'NEED_RESTART'
        self.bad_since = None
        self.pending_since = None
        if not success:
            self.cause = 'RESET_SERVICE_FAILED_OR_UNAVAILABLE'
        return success

    def restart_done(self, success, generation):
        if self.stage != 'RESTART_PENDING':
            return
        if not success or not isinstance(generation, int) or generation != self.generation + 1:
            self.fail('CAMERA_RESTART_REFUSED')
            return
        self.expected_generation = generation
        self.stage = 'WAIT_RESTART'

    def commit(self):
        if self.blocking:
            raise RuntimeError('Origin commit while startup recovery is pending')
        self.ready = True
        self.stage = 'ORIGIN_COMMITTED'

    def fail(self, reason):
        self.error = reason
        self.stage = 'FAILED'

    def status(self, now):
        return dict(
            stage=self.stage,
            blocking=self.blocking,
            generation=self.generation,
            restarts=self.restarts,
            max_restarts=self.MAX_RESTARTS,
            tracking_reset_used=self.reset_used,
            cause=self.cause,
            error=self.error,
            wait_s=None if self.bad_since is None else round(now - self.bad_since, 2),
        )


class CameraProcess:
    """Only signal a process group created by this instance; never search PIDs.

    The launch leader is deliberately not reaped until its entire group exits.
    Its reserved PID keeps a reused group ID from being targeted during cleanup.
    """

    def __init__(self, command):
        self.command = list(command)
        self.process = None
        self.stopping_since = None
        self.signal_stage = 0

    def start(self):
        if self.process is not None:
            raise RuntimeError('Previous camera process group has not exited')
        self.process = subprocess.Popen(
            self.command, stdin=subprocess.DEVNULL, start_new_session=True
        )
        self.stopping_since = None
        self.signal_stage = 0

    def leader_exited(self):
        if self.process is None:
            return False
        result = os.waitid(os.P_PID, self.process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        return result is not None

    def _members_alive(self):
        if self.process is None:
            return False
        # killpg(0) counts zombies, including our intentionally unreaped leader.
        # /proc stat has spaces/parentheses in comm; split after its last ')'.
        for name in os.listdir('/proc'):
            if not name.isdigit():
                continue
            try:
                with open('/proc/' + name + '/stat') as f:
                    fields = f.read().rsplit(')', 1)[1].split()
                if int(fields[2]) == self.process.pid and fields[0] not in ('Z', 'X'):
                    return True
            except (FileNotFoundError, ProcessLookupError):
                continue
        return False

    def send(self, sig):
        if self.process is not None:
            try:
                os.killpg(self.process.pid, sig)
            except ProcessLookupError:
                pass

    def stop(self, now):
        if self.process is not None and self.stopping_since is None:
            self.stopping_since = now
            self.signal_stage = 1
            self.send(signal.SIGINT)

    def stopped(self, now):
        if self.process is None:
            return True
        if self.stopping_since is None:
            return False
        if not self._members_alive() and self.leader_exited():
            self.process.wait(timeout=0.0)
            self.process = None
            return True
        elapsed = now - self.stopping_since
        if elapsed >= 10.0 and self.signal_stage < 3:
            self.send(signal.SIGKILL)
            self.signal_stage = 3
        elif elapsed >= 7.0 and self.signal_stage < 2:
            self.send(signal.SIGTERM)
            self.signal_stage = 2
        return False
