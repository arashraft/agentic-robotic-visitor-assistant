"""Map-aware SEARCH decisions; no ROS, identity models or velocity commands.

Occupancy is conservative (only zero is free). The map is a planning aid, not a
replacement for the live collision guard. Directions widen, safety margins do
not. Fixed-yaw translation can leave a tight corner without requiring a spin.
"""

import math
import numpy as np
from scipy.ndimage import distance_transform_edt, label
from follower_core import wrap


def center_box(bounds, half_size):
    x = (bounds[0] + bounds[1]) * 0.5
    y = (bounds[2] + bounds[3]) * 0.5
    return (x - half_size, x + half_size, y - half_size, y + half_size)


def in_box(point, box, margin=0.0):
    return (
        box[0] + margin <= point[0] <= box[1] - margin
        and box[2] + margin <= point[1] <= box[3] - margin
    )


def box_distance(point, box):
    return math.hypot(
        max(box[0] - point[0], 0.0, point[0] - box[1]),
        max(box[2] - point[1], 0.0, point[1] - box[3]),
    )


class CenterReturn:
    """Latched center return, reset only by actual arrival AND forward heading."""

    def __init__(self, policy, soft, rectangle):
        self.policy = policy
        self.box = center_box(soft, policy['center_half_size_m'])
        self.soft = tuple(soft)
        self.radius = math.hypot(*rectangle)
        if not all(
            in_box(p, soft, self.radius + 0.05)
            for p in ((self.box[0], self.box[2]), (self.box[1], self.box[3]))
        ):
            raise ValueError('Search center box does not fit inside padded soft bounds')
        self.due = False
        self.reason = None
        self.elapsed = 0.0
        self.last = None

    def tick(self, now, pose, blocked=False):
        if self.last is not None:
            self.elapsed += min(0.2, max(0.0, now - self.last))
        self.last = now
        edge = min(
            pose[0] - self.soft[0],
            self.soft[1] - pose[0],
            pose[1] - self.soft[2],
            self.soft[3] - pose[1],
        )
        if not self.due:
            if edge < self.radius + self.policy['edge_return_margin_m']:
                self.due = True
                self.reason = 'NEAR_SOFT_EDGE'
            elif blocked:
                self.due = True
                self.reason = 'BLOCKED_SEARCH'
            elif self.elapsed >= self.policy['reposition_interval_s']:
                self.due = True
                self.reason = 'PERIODIC_CENTER_RETURN'
        return self.due

    def suspend(self):
        self.last = None

    def complete(self, pose):
        if not self.due or not in_box(pose, self.box) or abs(wrap(pose[2])) > 0.15:
            return False
        self.due = False
        self.reason = None
        self.elapsed = 0.0
        return True

    def status(self):
        return dict(
            center_box=list(self.box),
            return_due=self.due,
            return_reason=self.reason,
            search_seconds_since_center=round(self.elapsed, 1),
        )


class SearchMap:
    def __init__(self, data, shape, resolution, origin, pose, soft, hard, rectangle):
        self.grid = np.asarray(data, dtype=np.int8).reshape(shape)
        self.res = float(resolution)
        self.origin = tuple(origin)
        self.soft = tuple(soft)
        self.hard = tuple(hard)
        self.rectangle = tuple(rectangle)
        self.pose = tuple(pose)
        if self.res <= 0 or not np.isfinite([*origin, *pose, *rectangle]).all():
            raise ValueError('Invalid search geometry')
        self.pad = self.res * math.sqrt(0.5) + 0.015
        self.radius = math.hypot(*rectangle) + self.pad
        rows, cols = np.indices(shape)
        self.x = self.origin[0] + (cols + 0.5) * self.res
        self.y = self.origin[1] + (rows + 0.5) * self.res
        # A return from the hard buffer may use it to get back in. It may not
        # move further outward, and once inside the soft region must stay in.
        l, w = rectangle
        c, s = math.cos(pose[2]), math.sin(pose[2])
        ex = abs(c) * l + abs(s) * w + self.pad
        ey = abs(s) * l + abs(c) * w + self.pad
        self.inner = (soft[0] + ex, soft[1] - ex, soft[2] + ey, soft[3] - ey)
        self.outside = box_distance(pose, self.inner)
        self.allowed = (
            min(self.inner[0], pose[0]),
            max(self.inner[1], pose[0]),
            min(self.inner[2], pose[1]),
            max(self.inner[3], pose[1]),
        )

    def footprint_clear(self, pose):
        x, y, a = pose
        l, w = self.rectangle
        c, s = math.cos(a), math.sin(a)
        ex = abs(c) * l + abs(s) * w + self.pad
        ey = abs(s) * l + abs(c) * w + self.pad
        if not in_box(
            (x, y), (self.hard[0] + ex, self.hard[1] - ex, self.hard[2] + ey, self.hard[3] - ey)
        ):
            return False
        x0, y0 = self.origin
        if (
            x - ex < x0
            or y - ey < y0
            or x + ex > x0 + self.grid.shape[1] * self.res
            or y + ey > y0 + self.grid.shape[0] * self.res
        ):
            return False
        c0 = max(0, int((x - ex - x0) / self.res))
        c1 = min(self.grid.shape[1], int((x + ex - x0) / self.res) + 1)
        r0 = max(0, int((y - ey - y0) / self.res))
        r1 = min(self.grid.shape[0], int((y + ey - y0) / self.res) + 1)
        dx = self.x[r0:r1, c0:c1] - x
        dy = self.y[r0:r1, c0:c1] - y
        inside = (np.abs(c * dx + s * dy) <= l + self.pad) & (
            np.abs(-s * dx + c * dy) <= w + self.pad
        )
        return not bool(np.any((self.grid[r0:r1, c0:c1] != 0) & inside))

    def path_clear(self, points, yaw):
        if not points or len(points) > 2000:
            return False
        prev = self.pose[:2]
        outside = self.outside
        for point in points:
            if not np.isfinite(point).all():
                return False
            length = math.dist(prev, point)
            if length > 10.0:
                return False
            for f in np.linspace(0.0, 1.0, max(2, int(math.ceil(length / (self.res * 0.4))) + 1)):
                p = (prev[0] + f * (point[0] - prev[0]), prev[1] + f * (point[1] - prev[1]))
                distance = box_distance(p, self.inner)
                if not in_box(p, self.allowed) or distance > outside + 1e-6:
                    return False
                if not self.footprint_clear((*p, yaw)):
                    return False
                outside = distance
            prev = point
        return True

    def turn(self, preferred, blocked=(), widen=True):
        if not self.footprint_clear(self.pose):
            return None
        options = [preferred]
        # Try the other way around toward the same heading, then useful wider
        # scan sectors. These are angular displacements, never speed increases.
        if abs(preferred) > 0.01:
            options.append(preferred - math.copysign(2 * math.pi, preferred))
        if widen:
            options.extend((math.pi / 3, -math.pi / 3, 2 * math.pi / 3, -2 * math.pi / 3, math.pi))
        for error in options:
            sign = 1 if error > 0 else -1
            if sign in blocked or abs(error) < 0.10:
                continue
            angle = max(-math.pi / 3, min(math.pi / 3, error))
            last = 0.0
            for step in np.linspace(0.0, angle, max(2, int(math.ceil(abs(angle) / 0.035))) + 1):
                if not self.footprint_clear((self.pose[0], self.pose[1], self.pose[2] + step)):
                    break
                # A search spin may not sweep outside the soft area unless it
                # already occupies the buffer; hard bounds always apply.
                if self.outside < 1e-6:
                    l, w = self.rectangle
                    a = self.pose[2] + step
                    ex = abs(math.cos(a)) * l + abs(math.sin(a)) * w + self.pad
                    ey = abs(math.sin(a)) * l + abs(math.cos(a)) * w + self.pad
                    if not in_box(
                        self.pose,
                        (
                            self.soft[0] + ex,
                            self.soft[1] - ex,
                            self.soft[2] + ey,
                            self.soft[3] - ey,
                        ),
                    ):
                        break
                last = float(step)
            if abs(last) >= min(0.35, abs(angle)) - 0.001:
                return last
        return None

    def reachable(self):
        clearance = distance_transform_edt(np.pad(self.grid == 0, 1)) * self.res
        clearance = clearance[1:-1, 1:-1]
        self.clearance = clearance
        safe = (
            (clearance >= self.radius)
            & (self.x >= self.hard[0] + self.radius)
            & (self.x <= self.hard[1] - self.radius)
        )
        safe &= (self.y >= self.hard[2] + self.radius) & (self.y <= self.hard[3] - self.radius)
        allowed = (
            (self.x >= self.allowed[0])
            & (self.x <= self.allowed[1])
            & (self.y >= self.allowed[2])
            & (self.y <= self.allowed[3])
        )
        c = int(math.floor((self.pose[0] - self.origin[0]) / self.res))
        r = int(math.floor((self.pose[1] - self.origin[1]) / self.res))
        if 0 <= r < safe.shape[0] and 0 <= c < safe.shape[1]:
            # The actual start can fall on the inward-only envelope edge while
            # its containing cell center is half a cell outside. Keep that
            # cell eligible, but never override its occupancy/clearance bit.
            allowed[r, c] = True
        safe &= allowed
        components, _ = label(safe)
        if not 0 <= r < safe.shape[0] or not 0 <= c < safe.shape[1] or components[r, c] == 0:
            return np.zeros_like(safe)
        return components == components[r, c]


def decide(
    data,
    shape,
    res,
    origin,
    pose,
    soft,
    hard,
    rectangle,
    box,
    center,
    preferred,
    blocked=(),
    avoided=(),
    sticky=None,
    step=0.5,
):
    """Choose only from this map's reachable component, or a swept short slide."""
    m = SearchMap(data, shape, res, origin, pose, soft, hard, rectangle)
    if not m.footprint_clear(pose):
        return dict(state='SEARCH_WAIT_FOOTPRINT_CLEAR', candidate=None)
    if not center or in_box(pose, box):
        desired = wrap(-pose[2]) if center else preferred
        if desired is not None:
            angle = m.turn(desired, blocked, widen=not center)
            if angle is not None:
                return dict(
                    state='SEARCH_CENTER_ALIGN' if center else 'SEARCH_MAP_TURN',
                    angle=angle,
                    candidate=None,
                )
    reach = m.reachable()
    distance = np.hypot(m.x - pose[0], m.y - pose[1])
    valid = reach & (distance > 0.20)
    for p in avoided:
        valid &= np.hypot(m.x - p[0], m.y - p[1]) > 0.3
    center_x = (box[0] + box[1]) * 0.5
    center_y = (box[2] + box[3]) * 0.5
    center_distance = np.hypot(m.x - center_x, m.y - center_y)
    # No outward wandering during SEARCH. A viewpoint is bounded to one short
    # step and must not worsen edge clearance. Center returns may be longer.
    if center:
        inside = (
            (m.x >= box[0] + 0.12)
            & (m.x <= box[1] - 0.12)
            & (m.y >= box[2] + 0.12)
            & (m.y <= box[3] - 0.12)
        )
        candidates = valid & inside
        if not np.any(candidates):
            current = box_distance(pose, box)
            dbox = np.hypot(
                np.maximum(np.maximum(box[0] - m.x, 0), m.x - box[1]),
                np.maximum(np.maximum(box[2] - m.y, 0), m.y - box[3]),
            )
            candidates = valid & (dbox < current - 0.2)
        score = center_distance + 0.12 * distance
    else:
        candidates = (
            valid
            & (distance <= step + 0.05)
            & (center_distance <= math.dist(pose[:2], (center_x, center_y)) + 0.05)
        )
        score = center_distance + 0.4 * np.abs(distance - step)
    if sticky is not None and not any(math.dist(sticky, p) < 0.3 for p in avoided):
        c = int(math.floor((sticky[0] - origin[0]) / res))
        r = int(math.floor((sticky[1] - origin[1]) / res))
        inside_grid = 0 <= r < reach.shape[0] and 0 <= c < reach.shape[1]
        desired = in_box(sticky, box) if center else math.dist(sticky, pose[:2]) <= step + 0.05
        if inside_grid and reach[r, c] and desired:
            return dict(
                state='SEARCH_CENTER_ROUTE' if center else 'SEARCH_VIEW_ROUTE',
                candidate=list(sticky),
            )
    if np.any(candidates):
        score = np.where(candidates, score, np.inf)
        r, c = np.unravel_index(np.argmin(score), score.shape)
        return dict(
            state='SEARCH_CENTER_ROUTE' if center else 'SEARCH_VIEW_ROUTE',
            candidate=[float(m.x[r, c]), float(m.y[r, c])],
        )
    # A circumscribed circle may overlap while the real rectangle is clear.
    # Allow an inward fixed-heading slide, verified along its whole length.
    if (
        sticky is not None
        and 0.12 < math.dist(sticky, pose[:2]) <= 0.8
        and not any(math.dist(sticky, p) < 0.3 for p in avoided)
        and m.path_clear([sticky], pose[2])
    ):
        return dict(
            state='SEARCH_INWARD_SLIDE',
            candidate=list(sticky),
            direct_points=[list(pose[:2]), list(sticky)],
        )
    best = None
    best_score = math.inf
    for length in (0.30, step, 0.75):
        for a in np.linspace(-math.pi, math.pi, 24, endpoint=False):
            p = (pose[0] + length * math.cos(a), pose[1] + length * math.sin(a))
            if any(math.dist(p, q) < 0.3 for q in avoided):
                continue
            progress = math.dist(pose[:2], (center_x, center_y)) - math.dist(
                p, (center_x, center_y)
            )
            c = int(math.floor((p[0] - origin[0]) / res))
            r = int(math.floor((p[1] - origin[1]) / res))
            turn_room = (
                0 <= r < m.grid.shape[0]
                and 0 <= c < m.grid.shape[1]
                and m.clearance[r, c] >= m.radius
                and in_box(p, hard, m.radius)
            )
            # In the center box itself, a small move AWAY from its exact middle
            # can provide turning room. Outside it, a lateral escape is allowed
            # only if it opens turn room without worsening box distance. The
            # swept path still forbids further outward soft-boundary drift.
            center_adjust = center and in_box(pose, box) and in_box(p, box) and turn_room
            side_escape = (
                center and turn_room and box_distance(p, box) <= box_distance(pose, box) + 0.02
            )
            if progress < 0.10 and not center_adjust and not side_escape:
                continue
            if m.path_clear([p], pose[2]):
                score = (
                    math.dist(p, (center_x, center_y)) + 0.15 * length + (0.0 if turn_room else 0.4)
                )
                if score < best_score:
                    best_score = score
                    best = p
    if best is not None:
        return dict(
            state='SEARCH_INWARD_SLIDE',
            candidate=list(best),
            direct_points=[list(pose[:2]), list(best)],
        )
    return dict(
        state='SEARCH_WAIT_CENTER_ROUTE' if center else 'SEARCH_WAIT_CLEAR_VIEW', candidate=None
    )


def validate_path(data, shape, res, origin, pose, soft, hard, rectangle, points, yaw):
    m = SearchMap(data, shape, res, origin, pose, soft, hard, rectangle)
    return m.path_clear(points, yaw)
