"""Small coordinate utilities. ZED, not this module, estimates camera motion."""

import math
import numpy as np
from nav_geometry import yaw_matrix

WORLD = 'go1_odom'
MAP = 'go1_map'
RAW = 'zed_odom_raw'
START = 'go1_start'
BODY = 'base_link'
FOOT = 'go1_base_footprint'


def planar(body, height):
    result = np.eye(4)
    result[:3, :3] = yaw_matrix(math.atan2(body[1, 0], body[0, 0]))
    result[:3, 3] = body[:3, 3]
    result[2, 3] -= height
    return result


def navigation_footprint(body, origin_height, terrain_profile):
    """Project 6-DoF body motion onto the navigation surface.

    The flat indoor profile uses the SDK's startup floor z=0, not a plane
    moving with trunk heave. Full body/camera TF still retains heave and tilt.
    The experimental normals profile keeps its previous height convention;
    it is not an estimate of changing ground elevation or foothold safety.
    """
    height = float(body[2, 3]) if terrain_profile == 'flat' else origin_height
    return planar(body, height)


def planar_twist(previous, current, dt):
    """Twist of the yaw-only footprint, excluding roll/pitch cross-coupling."""
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError('Positive finite odometry interval required')
    yaw = math.atan2(current[1, 0], current[0, 0])
    old_yaw = math.atan2(previous[1, 0], previous[0, 0])
    world_velocity = (current[:3, 3] - previous[:3, 3]) / dt
    local_velocity = yaw_matrix(yaw).T @ world_velocity
    delta = math.atan2(math.sin(yaw - old_yaw), math.cos(yaw - old_yaw))
    return float(local_velocity[0]), float(local_velocity[1]), delta / dt


def boundary_grid(start, bounds, resolution=0.05, clear_radius=0.8, clear_room=False):
    """Axis-aligned odom grid containing a rotated start-frame test boundary.

    Interior starts UNKNOWN except for explicitly confirmed clear space. A
    clear-room prior covers the entire interior; it is an operator assumption,
    not a camera observation. Native measured obstacles override this prior.
    The outside stays occupied in either mode.
    """
    xmin, xmax, ymin, ymax = bounds
    corners = (
        np.array([[xmin, ymin, 0, 1], [xmin, ymax, 0, 1], [xmax, ymin, 0, 1], [xmax, ymax, 0, 1]])
        @ start.T
    )
    origin = np.floor((corners[:, :2].min(0) - 1.0) / resolution) * resolution
    size = np.ceil((corners[:, :2].max(0) + 1.0 - origin) / resolution).astype(int)
    yy, xx = np.mgrid[0 : size[1], 0 : size[0]]
    points = np.stack(
        (
            origin[0] + (xx + 0.5) * resolution,
            origin[1] + (yy + 0.5) * resolution,
            np.zeros_like(xx),
            np.ones_like(xx),
        ),
        axis=-1,
    )
    local = points @ np.linalg.inv(start).T
    inside = (
        (local[..., 0] > xmin)
        & (local[..., 0] < xmax)
        & (local[..., 1] > ymin)
        & (local[..., 1] < ymax)
    )
    clear = (
        np.ones_like(inside)
        if clear_room
        else np.hypot(local[..., 0], local[..., 1]) < clear_radius
    )
    data = np.where(inside, np.where(clear, 0, -1), 100).astype(np.int8)
    return origin, data


def advance_ok(old_stamp, old_body, stamp, body):
    if old_stamp is None:
        return True
    dt = stamp - old_stamp
    if dt <= 0:
        return False
    if dt < 0.5:
        distance = np.linalg.norm(body[:3, 3] - old_body[:3, 3])
        angle = math.acos(
            float(np.clip((np.trace(old_body[:3, :3].T @ body[:3, :3]) - 1) / 2, -1, 1))
        )
        if distance > 0.03 + 1.5 * dt or angle > 0.05 + 2.5 * dt:
            raise ValueError('ZED_ODOM_DISCONTINUITY')
    return True


def metrics(previous_stamp, previous, stamp, body):
    dt = float(stamp - previous_stamp)
    delta = body[:3, 3] - previous[:3, 3]
    rotation = previous[:3, :3].T @ body[:3, :3]
    angle = math.acos(float(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
    yaw = lambda m: math.atan2(m[1, 0], m[0, 0])
    dyaw = yaw(body) - yaw(previous)
    return dict(
        dt_s=dt,
        translation_m=float(np.linalg.norm(delta)),
        xy_m=float(np.linalg.norm(delta[:2])),
        z_m=float(delta[2]),
        rotation_rad=angle,
        yaw_rad=math.atan2(math.sin(dyaw), math.cos(dyaw)),
        old_pose=previous.tolist(),
        new_pose=body.tolist(),
        old_stamp_s=float(previous_stamp),
        stamp_s=float(stamp),
    )


class OdomValidator:
    """Hold on an outlier; recover only near the frozen last accepted pose.

    A localization hold revokes motion without killing the mission. Recovery
    requires stopped-robot feedback plus three plausible captures spanning
    >=50ms. The anchor allowance NEVER grows with elapsed time. A persistent
    offset cannot recover automatically, regardless of how smooth it becomes.
    Malformed poses remain faults; silence/offsets remain stopped holds.
    """

    def __init__(self):
        self.stamp = None
        self.body = None
        self.last_seen = None
        self.hold = False
        self.fatal = None
        self.since = None
        self.first_bad_stamp = None
        self.anchor_limits = None
        self.candidate = None
        self.good = 0
        self.good_since = None
        self.last_detail = {}
        self.rejections = 0
        self.recoveries = 0
        self.reason = 'READY'
        self.hold_age = 0.0
        self.recovery_stationary = False

    def poll(self, now):
        self.hold_age = max(0.0, now - self.since) if self.hold else 0.0
        if self.hold:
            self.reason = (
                'ODOM_HOLD_NEEDS_RELOCALIZATION' if self.hold_age >= 2.0 else 'ODOM_VALIDATION_HOLD'
            )
        return self.fatal

    def evaluate(self, stamp, body, now, recovery_stationary=False):
        if self.poll(now):
            return 'FAULT'
        if not math.isfinite(stamp) or body.shape != (4, 4) or not np.isfinite(body).all():
            self.fatal = 'INVALID_ZED_ODOM'
            return 'FAULT'
        if self.last_seen is not None and stamp <= self.last_seen:
            return 'SKIP'
        self.last_seen = stamp
        if self.body is None:
            self.stamp = stamp
            self.body = body.copy()
            return 'ACCEPT'
        d = metrics(self.stamp, self.body, stamp, body)
        normal_limits = (0.03 + 1.5 * d['dt_s'], 0.05 + 2.5 * d['dt_s'])
        capture_gap = d['dt_s'] >= 0.5
        if (
            not self.hold
            and not capture_gap
            and d['translation_m'] <= normal_limits[0]
            and d['rotation_rad'] <= normal_limits[1]
        ):
            self.stamp = stamp
            self.body = body.copy()
            return 'ACCEPT'
        if not self.hold:
            self.hold = True
            self.since = now
            self.first_bad_stamp = stamp
            # Freeze, cap at a 50ms capture step: elapsed quarantine time
            # cannot make a persistent displaced trajectory become acceptable.
            step = min(max(d['dt_s'], 0.0), 0.05)
            self.anchor_limits = (0.03 + 1.5 * step, 0.05 + 2.5 * step)
            self.rejections += 1
            self.good = 0
            self.candidate = None
            self.good_since = None
            self.reason = 'ODOM_VALIDATION_HOLD'
            self.hold_age = 0.0
            self.recovery_stationary = False
            self.last_detail = dict(
                d,
                translation_limit_m=normal_limits[0],
                rotation_limit_rad=normal_limits[1],
                rejection_reason='CAPTURE_GAP' if capture_gap else 'POSE_OUTLIER',
                recovery_anchor_limits=list(self.anchor_limits),
            )
            return 'HOLD'
        self.recovery_stationary = bool(recovery_stationary)
        in_anchor = (
            d['translation_m'] <= self.anchor_limits[0]
            and d['rotation_rad'] <= self.anchor_limits[1]
        )
        self.last_detail['latest_recovery_check'] = dict(
            stamp_s=float(stamp),
            hold_s=self.hold_age,
            stationary=self.recovery_stationary,
            in_anchor=bool(in_anchor),
            translation_m=d['translation_m'],
            rotation_rad=d['rotation_rad'],
        )
        plausible = in_anchor and self.recovery_stationary
        if plausible and self.candidate is not None:
            step = metrics(self.candidate[0], self.candidate[1], stamp, body)
            plausible = (
                0 < step['dt_s'] <= 0.10
                and step['translation_m'] <= 0.03 + 1.5 * step['dt_s']
                and step['rotation_rad'] <= 0.05 + 2.5 * step['dt_s']
            )
        if not plausible:
            self.good = 0
            self.good_since = None
            self.candidate = None
            return 'HOLD'
        if self.good == 0:
            self.good_since = stamp
        self.good += 1
        self.candidate = (stamp, body.copy())
        if self.good < 3 or stamp - self.good_since < 0.05:
            return 'HOLD'
        self.hold = False
        self.reason = 'READY'
        self.hold_age = 0.0
        self.recoveries += 1
        self.stamp = stamp
        self.body = body.copy()
        self.last_detail = dict(
            self.last_detail,
            recovered_stamp_s=float(stamp),
            quarantine_s=now - self.since,
            recovery_samples=self.good,
            recovery_delta=d,
        )
        return 'RECOVERED'


class PlanarRecovery:
    """Bounded, stationary continuity correction for small persistent SDK shifts.

    This is a local-odometry approximation, not relocalization ground truth.
    Never changes the floor, roll/pitch, goal origin or room boundary. A fixed
    per-run budget prevents repeated shifts accumulating without limit.
    """

    def __init__(self):
        self.samples = []
        self.stopped_since = None
        self.last_stamp = None
        self.total_xy = 0.0
        self.total_yaw = 0.0
        self.count = 0
        self.last = None
        self.reason = 'IDLE'

    def reset_window(self):
        self.samples = []
        self.stopped_since = None

    def consider(self, validator, stamp, body, now, stationary):
        if not validator.hold or validator.fatal:
            self.reset_window()
            self.reason = 'IDLE'
            return None
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return None
        self.last_stamp = stamp
        if not stationary:
            self.reset_window()
            self.reason = 'WAITING_STATIONARY_FEEDBACK'
            return None
        if self.stopped_since is None:
            self.stopped_since = now
        anchor = validator.body
        delta = metrics(validator.stamp, anchor, stamp, body)
        angle = -delta['yaw_rad']
        c, s = math.cos(angle), math.sin(angle)
        correction = np.eye(4)
        correction[:2, :2] = [[c, -s], [s, c]]
        correction[:2, 3] = anchor[:2, 3] - (correction @ body)[:2, 3]
        aligned = correction @ body
        residual = metrics(validator.stamp, anchor, stamp, aligned)
        if (
            delta['xy_m'] > 0.15
            or abs(angle) > 0.12
            or abs(delta['z_m']) > 0.03
            or residual['rotation_rad'] > 0.06
        ):
            self.reset_window()
            self.reason = 'OFFSET_EXCEEDS_RECOVERY_LIMIT'
            return None
        if self.total_xy + delta['xy_m'] > 0.25 or self.total_yaw + abs(angle) > 0.18:
            self.reset_window()
            self.reason = 'RECOVERY_BUDGET_EXHAUSTED'
            return None
        if self.samples:
            prev_stamp, prev_body = self.samples[-1]
            first_stamp, first_body = self.samples[0]
            stability = metrics(first_stamp, first_body, stamp, body)
            if (
                stamp - prev_stamp > 0.12
                or stability['translation_m'] > 0.015
                or stability['rotation_rad'] > 0.025
            ):
                self.samples = []
                self.stopped_since = now
        self.samples.append((stamp, body.copy()))
        self.samples = self.samples[-30:]
        self.reason = 'CONFIRMING_STABLE_OFFSET'
        if (
            len(self.samples) < 6
            or stamp - self.samples[0][0] < 0.25
            or now - self.stopped_since < 0.50
        ):
            return None
        self.count += 1
        self.total_xy += delta['xy_m']
        self.total_yaw += abs(angle)
        self.last = dict(
            translation_m=delta['xy_m'],
            yaw_rad=delta['yaw_rad'],
            total_translation_m=self.total_xy,
            total_yaw_rad=self.total_yaw,
            count=self.count,
            samples=len(self.samples),
            stamp_s=stamp,
        )
        self.reset_window()
        self.reason = 'SMALL_PLANAR_SHIFT_RECOVERED'
        return correction

    def status(self):
        return dict(
            reason=self.reason,
            count=self.count,
            total_translation_m=self.total_xy,
            total_yaw_rad=self.total_yaw,
            last=self.last,
            per_shift_xy_limit_m=0.15,
            per_shift_yaw_limit_rad=0.12,
            run_xy_budget_m=0.25,
            run_yaw_budget_rad=0.18,
        )
