"""Track observed displacement after a motion command and detect ineffective motion."""

import math


class RecoveryBudget:
    """Bounded retries for a stopped, healthy robot; never issues velocity.

    A new arm starts a new budget. Only 30 cm of actual translation replenishes
    it: alternating scan turns and short canceled actions cannot do so.
    """

    def __init__(self):
        self.episode = 0
        self.attempts = 0
        self.last_recovered = 0
        self.anchor = None
        self.settled_since = None

    def failed(self, pose):
        self.episode += 1
        self.settled_since = None
        if self.anchor is None:
            self.anchor = tuple(pose[:2])

    def progress(self, pose):
        if self.anchor is not None and math.dist(pose[:2], self.anchor) >= 0.30:
            self.attempts = 0
            self.anchor = tuple(pose[:2])

    def settle(self, now, ready):
        if not ready:
            self.settled_since = None
        elif self.settled_since is None:
            self.settled_since = now

    def refusal(self, episode, now):
        if episode != self.episode:
            return 'RECOVERY_EPISODE_CHANGED'
        if self.attempts >= 2:
            return 'RECOVERY_ATTEMPTS_EXHAUSTED'
        if self.settled_since is None or now - self.settled_since < 0.50:
            return 'RECOVERY_WAIT_STOPPED'
        return ''

    def release(self):
        self.attempts += 1
        self.last_recovered = self.episode
        self.settled_since = None

    def status(self):
        return dict(
            protocol='CENTER_RECOVERY_V1',
            episode=self.episode,
            attempts=self.attempts,
            remaining=max(0, 2 - self.attempts),
            last_recovered=self.last_recovered,
        )


class MotionResponse:
    """Check response to permitted output, never generate a movement command.

    A commissioning stop: after 3 active command seconds and >=15 cm commanded
    travel (or >=0.30 rad commanded turn), require >=4 cm net pose translation
    (or >=0.08 rad heading change). These are test limits, not a firmware mode
    deadline. Nav2's existing longer path-progress check still applies.
    """

    def __init__(self):
        self.base = None
        self.last = None
        self.last_v = 0.0
        self.last_w = 0.0
        self.active_s = 0.0
        self.travel_m = 0.0
        self.turn_rad = 0.0
        self.zero_since = None
        self.distance_m = 0.0
        self.heading_rad = 0.0
        self.first_command = None
        self.first_response_s = None
        self.fault = None

    def clear_window(self):
        self.base = None
        self.last_v = 0.0
        self.last_w = 0.0
        self.active_s = 0.0
        self.travel_m = 0.0
        self.turn_rad = 0.0
        self.distance_m = 0.0
        self.heading_rad = 0.0

    def update(self, now, pose, vx, vy, w):
        v = math.hypot(vx, vy)
        if self.fault:
            return self.fault
        if pose is None or not all(math.isfinite(x) for x in (now, *pose, v, w)):
            self.fault = 'INVALID_RESPONSE_INPUT'
            return self.fault
        dt = 0.0 if self.last is None else max(0.0, min(0.10, now - self.last))
        self.last = now
        moving = abs(v) > 1e-6 or abs(w) > 1e-6
        if self.base is not None:
            if abs(self.last_v) > 1e-6 or abs(self.last_w) > 1e-6:
                self.active_s += dt
            self.travel_m += abs(self.last_v) * dt
            self.turn_rad += abs(self.last_w) * dt
            self.distance_m = math.hypot(pose[0] - self.base[0], pose[1] - self.base[1])
            self.heading_rad = abs(
                math.atan2(math.sin(pose[2] - self.base[2]), math.cos(pose[2] - self.base[2]))
            )
            translated = self.travel_m >= 0.04 and self.distance_m >= 0.04
            turned = self.turn_rad >= 0.08 and self.heading_rad >= 0.08
            if translated or turned:
                if self.first_response_s is None:
                    self.first_response_s = now - self.first_command
                self.base = tuple(pose)
                self.active_s = 0.0
                self.travel_m = 0.0
                self.turn_rad = 0.0
                self.distance_m = 0.0
                self.heading_rad = 0.0
            if moving and self.active_s >= 3.0 and (self.travel_m >= 0.15 or self.turn_rad >= 0.30):
                self.fault = 'NO_MOTION_RESPONSE'
                return self.fault
        if moving:
            if self.base is None:
                self.base = tuple(pose)
            if self.first_command is None:
                self.first_command = now
            self.zero_since = None
        else:
            if self.zero_since is None:
                self.zero_since = now
            # Obstacles, goal completion and sensor pauses may legitimately
            # command zero. Brief zero samples cannot evade the response check.
            if now - self.zero_since >= 0.5:
                self.clear_window()
        self.last_v = v
        self.last_w = w
        return None

    def status(self):
        return dict(
            active_command_s=self.active_s,
            commanded_travel_m=self.travel_m,
            commanded_turn_rad=self.turn_rad,
            net_translation_m=self.distance_m,
            net_heading_rad=self.heading_rad,
            first_response_s=self.first_response_s,
            fault=self.fault,
        )
