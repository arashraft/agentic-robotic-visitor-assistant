"""Bounded follower viewpoints, evaluated in the existing CPU route worker."""

import math
import numpy as np
from scipy.ndimage import distance_transform_edt, label


def choose_follow(
    data,
    shape,
    res,
    origin,
    pose,
    person,
    distance,
    radius,
    bounds,
    reposition=False,
    avoided=(),
    previous=None,
    soft_margin=0.25,
    soft_bounds=None,
    rectangle=None,
):
    grid = np.asarray(data, np.int8).reshape(shape)
    clearance = distance_transform_edt(grid == 0) * res
    safe = clearance >= radius + res * 0.71
    yy, xx = np.indices(shape, dtype=float)
    x = origin[0] + (xx + 0.5) * res
    y = origin[1] + (yy + 0.5) * res
    edge = np.minimum.reduce((x - bounds[0], bounds[1] - x, y - bounds[2], bounds[3] - y))
    safe &= edge >= radius + res * 0.71
    groups, _ = label(safe, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8))
    ix = int(math.floor((pose[0] - origin[0]) / res))
    iy = int(math.floor((pose[1] - origin[1]) / res))
    if not (0 <= iy < shape[0] and 0 <= ix < shape[1]) or groups[iy, ix] == 0:
        if reposition and rectangle is not None:
            return choose_rectangle_reposition(
                grid, res, origin, pose, person, distance, bounds, rectangle, avoided, soft_bounds
            )
        return dict(state='WAIT_FOOTPRINT_CLEARANCE', candidate=None)
    reachable = groups == groups[iy, ix]
    travel = np.hypot(x - pose[0], y - pose[1])
    human_range = np.hypot(x - person[0], y - person[1])
    current_range = math.dist(pose[:2], person)
    # Never advance closer than the configured standoff band. A person who
    # approaches us may require a modest sideways/inward reposition, but this
    # selector does not drive toward them from an already too-close position.
    minimum_range = max(1.2, min(distance - 0.15, current_range - 0.05))
    candidates = reachable & (human_range >= minimum_range)
    if reposition:
        candidates &= (travel >= 0.30) & (travel <= 0.90)
    for vx, vy in avoided:
        candidates &= np.hypot(x - vx, y - vy) > 0.25
    if not candidates.any():
        return dict(state='WAIT_REACHABLE_VIEW', candidate=None)
    standoff_error = np.abs(human_range - distance)
    # Prefer spare turning room, but the soft margin never becomes a wall.
    soft_cost = np.maximum(0.0, radius + soft_margin - edge)
    score = standoff_error + 0.12 * travel + 0.50 * soft_cost - 0.08 * np.minimum(clearance, 1.0)
    if reposition:
        score += 0.15 * travel - 0.25 * np.minimum(clearance, 1.2)
        if current_range < distance - 0.15:
            # A retreat must gain distance; sideways candidates are useful when
            # straight reverse is blocked. The planner still checks the route.
            candidates &= human_range >= current_range + 0.10
            candidates &= (x - pose[0]) * (pose[0] - person[0]) + (y - pose[1]) * (
                pose[1] - person[1]
            ) >= 0
    if soft_bounds is not None:
        sx0, sx1, sy0, sy1 = soft_bounds
        outside = np.hypot(
            np.maximum.reduce((sx0 - x, x - sx1, np.zeros_like(x))),
            np.maximum.reduce((sy0 - y, y - sy1, np.zeros_like(y))),
        )
        score += 0.40 * outside
    if not candidates.any():
        return dict(state='WAIT_REACHABLE_VIEW', candidate=None)
    if previous is not None:
        score += 0.06 * np.minimum(np.hypot(x - previous[0], y - previous[1]), 1.0)
    score[~candidates] = np.inf
    by, bx = np.unravel_index(np.argmin(score), shape)
    candidate = (float(x[by, bx]), float(y[by, bx]))
    diagnostics = dict(
        candidate=candidate,
        person_range_m=float(human_range[by, bx]),
        boundary_clearance_m=float(edge[by, bx]),
        soft_margin_m=soft_margin,
        reachable_cells=int(reachable.sum()),
    )
    if not reposition and travel[by, bx] <= 0.15:
        return dict(
            state='HOLD_BEST_REACHABLE_VIEW', candidate=None, nearest=candidate, view=diagnostics
        )
    return dict(
        state='REPOSITION_VIEW' if reposition else 'FOLLOW_VIEW',
        candidate=candidate,
        view=diagnostics,
    )


def choose_rectangle_reposition(
    grid, res, origin, pose, person, distance, bounds, rectangle, avoided=(), soft_bounds=None
):
    """Only when the global circumscribed circle rejects the starting cell.

    Fixed-heading straight segments <=0.75 m. Every intersecting occupied or
    unknown grid cell and every hard-boundary corner is checked along the full
    swept rectangle, with half a grid diagonal of extra padding. Execution is
    still subject to the existing live C++ braking/footprint guard.
    """
    half_l, half_w = rectangle
    pad = res * 0.708 + 0.015
    cs, sn = math.cos(pose[2]), math.sin(pose[2])
    h, w = grid.shape
    yy, xx = np.where(grid != 0)
    ox = origin[0] + (xx + 0.5) * res
    oy = origin[1] + (yy + 0.5) * res
    near = np.hypot(ox - pose[0], oy - pose[1]) <= 0.8 + math.hypot(half_l, half_w) + 2 * res
    ox = ox[near]
    oy = oy[near]
    corners = [
        (cs * a - sn * b, sn * a + cs * b)
        for a in (-half_l - pad, half_l + pad)
        for b in (-half_w - pad, half_w + pad)
    ]

    def free(x, y):
        for a, b in corners:
            if not (bounds[0] <= x + a <= bounds[1] and bounds[2] <= y + b <= bounds[3]):
                return False
            ix = int(math.floor((x + a - origin[0]) / res))
            iy = int(math.floor((y + b - origin[1]) / res))
            if not (0 <= ix < w and 0 <= iy < h):
                return False
        dx = ox - x
        dy = oy - y
        return not np.any(
            (np.abs(cs * dx + sn * dy) <= half_l + pad)
            & (np.abs(-sn * dx + cs * dy) <= half_w + pad)
        )

    if not free(*pose[:2]):
        return dict(state='WAIT_ACTUAL_FOOTPRINT_CLEARANCE', candidate=None)
    current = math.dist(pose[:2], person)
    best = None
    for length in (0.30, 0.50, 0.75):
        for angle in np.linspace(-math.pi, math.pi, 24, endpoint=False):
            x = pose[0] + length * math.cos(angle)
            y = pose[1] + length * math.sin(angle)
            human = math.hypot(x - person[0], y - person[1])
            if human < min(distance - 0.15, current + 0.10):
                continue
            if (
                current < distance - 0.15
                and (x - pose[0]) * (pose[0] - person[0]) + (y - pose[1]) * (pose[1] - person[1])
                < 0
            ):
                continue
            if any(math.hypot(x - a, y - b) < 0.20 for a, b in avoided):
                continue
            points = [
                (pose[0] + (x - pose[0]) * t, pose[1] + (y - pose[1]) * t)
                for t in np.linspace(0, 1, int(math.ceil(length / (res * 0.4))) + 1)
            ]
            if not all(free(a, b) for a, b in points):
                continue
            outside = 0.0
            if soft_bounds is not None:
                a, b, c, d = soft_bounds
                outside = math.hypot(max(a - x, 0, x - b), max(c - y, 0, y - d))
            score = abs(human - distance) + 0.15 * length + 0.4 * outside
            if best is None or score < best[0]:
                best = (score, (x, y), points)
    if best is None:
        return dict(state='WAIT_RECTANGLE_ESCAPE_CLEARANCE', candidate=None)
    return dict(
        state='DIRECT_REPOSITION',
        candidate=best[1],
        direct_points=best[2],
        view=dict(method='checked fixed-heading swept rectangle', max_distance_m=0.75),
    )
