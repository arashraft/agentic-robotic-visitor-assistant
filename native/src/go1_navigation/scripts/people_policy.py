"""Mission intent, front-first search and speed limits, without ROS imports."""

import json
import math
from pathlib import Path
from follower_core import wrap

DEFAULTS = dict(
    search_speed=0.20,
    search_yaw_speed=0.30,
    approach_speed=0.60,
    approach_yaw_speed=0.90,
    search_half_angle_deg=60.0,
    search_dwell_s=1.5,
    reposition_interval_s=45.0,
    reposition_step_m=0.50,
    model_idle_s=0.0,
    center_half_size_m=0.65,
    edge_return_margin_m=0.30,
)


def load_policy(root):
    policy = dict(DEFAULTS)
    path = Path(root) / 'config/people_behavior.json'
    if path.is_file():
        value = json.loads(path.read_text())
        if not isinstance(value, dict) or set(value) - set(policy):
            raise ValueError('Unknown people behavior setting')
        policy.update(value)
    bounds = dict(
        search_speed=(0.05, 0.20),
        search_yaw_speed=(0.15, 0.45),
        approach_speed=(0.20, 0.60),
        approach_yaw_speed=(0.30, 0.90),
        search_half_angle_deg=(30.0, 85.0),
        search_dwell_s=(0.5, 5.0),
        reposition_interval_s=(15.0, 180.0),
        reposition_step_m=(0.25, 0.75),
        model_idle_s=(15.0, 300.0),
        center_half_size_m=(0.30, 0.80),
        edge_return_margin_m=(0.15, 0.50),
    )
    for k, (lo, hi) in bounds.items():
        v = policy[k]
        # Zero disables automatic cooling. Positive values retain the
        # optional bounded idle timer for a future memory-sharing policy.
        if k == 'model_idle_s' and type(v) in (int, float) and v == 0:
            continue
        if (
            isinstance(v, bool)
            or not isinstance(v, (float, int))
            or not math.isfinite(v)
            or not lo <= v <= hi
        ):
            raise ValueError('Invalid people behavior setting ' + k)
    if (
        policy['search_speed'] > policy['approach_speed']
        or policy['search_yaw_speed'] > policy['approach_yaw_speed']
    ):
        raise ValueError('Search must not be faster than approach')
    return policy


class MissionIntent:
    """Small orchestrator API. Dialogue and supervisor selection remain clients."""

    def __init__(self):
        self.task = 'DISCOVER'
        self.person = None
        self.revision = 0
        self.outcome = None

    def set(self, task, person=None):
        if task not in ('DISCOVER', 'FIND', 'HOLD'):
            raise ValueError('Use DISCOVER, FIND or HOLD')
        if (task == 'FIND') != bool(person):
            raise ValueError('FIND requires exactly one saved person ID')
        self.task = task
        self.person = person
        self.revision += 1
        self.outcome = None

    def reached(self, person, pose):
        self.outcome = dict(
            state='PERSON_REACHED', person=person, pose=list(pose), revision=self.revision
        )
        self.task = 'HOLD'

    def status(self):
        return dict(
            task=self.task, person=self.person, revision=self.revision, outcome=self.outcome
        )


class SearchPattern:
    def __init__(self, policy):
        self.policy = policy
        self.index = 0
        self.dwell_until = 0.0
        self.last_reposition = 0.0
        self.moves = 0
        self.wide = False
        self.blocked_turns = {}
        self.block_count = 0
        self.reposition_due = None

    def restart(self, now, wide=False):
        self.index = 0
        self.dwell_until = now + self.policy['search_dwell_s']
        self.wide = wide
        if not self.last_reposition:
            self.last_reposition = now

    def angles(self):
        a = math.radians(self.policy['search_half_angle_deg'])
        # DISCOVER faces the original room-forward direction. Explicit FIND
        # can also look behind; scan in chunks, through the same collision guard.
        return (0.0, a, 0.0, -a) if not self.wide else (0.0, a, 2 * a, math.pi, -2 * a, -a)

    def turn(self, pose, now):
        if now < self.dwell_until:
            return None
        for _ in self.angles():
            error = wrap(self.angles()[self.index % len(self.angles())] - pose[2])
            sign = 1 if error > 0 else -1
            blocked = self.blocked_turns.get(sign)
            if not blocked or now >= blocked[0] or math.dist(pose[:2], blocked[1]) > 0.25:
                break
            self.index += 1
        else:
            return None
        if abs(error) < 0.10:
            self.finished(now, progress=False)
            return None
        return max(-math.pi / 3, min(math.pi / 3, error))

    def finished(self, now, progress=True):
        self.index += 1
        self.dwell_until = now + self.policy['search_dwell_s']
        if progress:
            self.block_count = 0

    def blocked(self, now, pose=None, angle=None):
        self.index += 1
        self.dwell_until = now + 1.5
        self.block_count += 1
        if pose is not None and angle is not None and abs(angle) > 0.01:
            self.blocked_turns[1 if angle > 0 else -1] = (now + 8.0, tuple(pose[:2]))
        # Repeated blocked headings justify one small planned viewpoint change.
        # This never emits raw velocity or ignores occupancy/footprint checks.
        if self.block_count >= 2:
            self.reposition_due = now + 1.5

    def reposition(self, pose, bounds, now, clearance, hint=None):
        due = self.reposition_due is not None and now >= self.reposition_due
        if not due and now - self.last_reposition < self.policy['reposition_interval_s']:
            return None
        self.last_reposition = now
        self.reposition_due = None
        self.block_count = 0
        distance = self.policy['reposition_step_m']
        # Short nearby viewpoint, not a tour of the corners. Nav2 must still
        # prove it reachable; map occupancy is never overridden here.
        angles = (
            [0.0, math.pi / 4, -math.pi / 4]
            if not self.wide
            else [0.0, math.pi / 2, -math.pi / 2, math.pi]
        )
        if due:
            center = ((bounds[0] + bounds[1]) * 0.5, (bounds[2] + bounds[3]) * 0.5)
            angles = [
                math.atan2(center[1] - pose[1], center[0] - pose[0]),
                pose[2] + math.pi / 2,
                pose[2] - math.pi / 2,
                pose[2] + math.pi,
            ] + angles
        if hint is not None and math.dist(pose[:2], hint) > 0.8:
            angles.insert(0, math.atan2(hint[1] - pose[1], hint[0] - pose[0]))
        for i in range(len(angles)):
            angle = angles[(i if due else self.moves + i) % len(angles)]
            p = (pose[0] + distance * math.cos(angle), pose[1] + distance * math.sin(angle))
            if (
                bounds[0] + clearance <= p[0] <= bounds[1] - clearance
                and bounds[2] + clearance <= p[1] <= bounds[3] - clearance
            ):
                self.moves += 1
                return p
        return None


class SearchTurnWatch:
    """Detect lack of real yaw progress, even when a tiny command is permitted."""

    def __init__(self, now, yaw, angle, speed):
        self.started = now
        self.progress_at = now
        self.blocked_since = None
        self.angle = angle
        self.target = wrap(yaw + angle)
        self.best_error = abs(angle)
        self.allowance = min(20, max(8, int(math.ceil(2 * abs(angle) / max(0.15, speed) + 4))))

    def pause(self, seconds):
        self.started += seconds
        self.progress_at += seconds
        if self.blocked_since is not None:
            self.blocked_since += seconds

    def observe(self, now, yaw, guard_reason):
        error = abs(wrap(self.target - yaw))
        if error < self.best_error - 0.025:
            self.best_error = error
            self.progress_at = now
        if guard_reason in ('PATH_BLOCKED', 'BRAKING_ENVELOPE_BLOCKED'):
            if self.blocked_since is None:
                self.blocked_since = now
            if now - self.blocked_since >= 0.6:
                return 'COLLISION_BLOCKED'
        else:
            self.blocked_since = None
        if error > 0.10 and now - self.progress_at >= 2.0:
            return 'NO_YAW_PROGRESS'
        if now - self.started >= self.allowance:
            return 'TURN_TIME_LIMIT'
        return None


def scale_command(command, linear, angular):
    """Uniform reduction preserves the collision-checked path curvature."""
    vx, vy, wz = command
    scale = min(1.0, linear / max(math.hypot(vx, vy), 1e-12), angular / max(abs(wz), 1e-12))
    return tuple(v * scale for v in command)


class MotionProfile:
    """Arm-bound reductions only. Stale messages cannot restore a faster cap."""

    def __init__(self):
        self.lease = None
        self.sequence = -1
        self.mode = 'POINT'
        self.linear = 0.60
        self.angular = 0.90

    def reset(self, lease):
        self.__init__()
        self.lease = lease

    def receive(self, value, ros):
        try:
            if (
                value['protocol'] != 'PEOPLE_SPEED_V1'
                or value['lease_id'] != self.lease
                or self.lease is None
            ):
                return False
            seq = value['sequence']
            stamp = value['stamp_ns']
            if (
                type(seq) is not int
                or seq < 0
                or type(stamp) is not int
                or not -0.02 <= ros - stamp * 1e-9 <= 0.3
            ):
                return False
            mode = value['mode']
            v = float(value['linear'])
            w = float(value['angular'])
            if (
                mode not in ('SEARCH', 'APPROACH', 'HOLD')
                or not math.isfinite(v + w)
                or not 0 <= v <= 0.60
                or not 0 <= w <= 0.90
            ):
                return False
            if seq < self.sequence:
                return False
            if seq == self.sequence:
                return (mode, v, w) == (self.mode, self.linear, self.angular)
            self.sequence = seq
            self.mode = mode
            self.linear = v
            self.angular = w
            return True
        except (ValueError, TypeError, KeyError):
            return False

    def apply(self, command):
        return scale_command(command, self.linear, self.angular)

    def status(self):
        return dict(
            lease_id=self.lease,
            sequence=self.sequence,
            mode=self.mode,
            linear=self.linear,
            angular=self.angular,
        )
