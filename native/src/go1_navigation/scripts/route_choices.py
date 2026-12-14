"""Pure CPU reachability selection. Called in one background worker, never ROS callbacks."""

import math
import numpy as np
from scipy.ndimage import distance_transform_edt, label


def validate_goal(x, y, cfg):
    # Global destination may lie at an obstacle/person. Boundary still applies;
    # the selector finds a footprint-safe approximation within the room.
    xmin, xmax, ymin, ymax = cfg['boundary']
    if (
        not all(math.isfinite(v) for v in (x, y))
        or math.hypot(x, y) > cfg['max_goal_distance']
        or not (xmin <= x <= xmax and ymin <= y <= ymax)
    ):
        raise ValueError('Destination outside the configured room/start-frame distance limit')


def choose(data, shape, res, origin, pose, target, radius, escape=False, visited=()):
    grid = np.asarray(data, np.int8).reshape(shape)
    clearance = distance_transform_edt(grid == 0) * res
    safe = clearance >= radius + res * 0.71
    groups, _ = label(safe, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8))
    xy = np.indices(shape, dtype=float)
    x = origin[0] + (xy[1] + 0.5) * res
    y = origin[1] + (xy[0] + 0.5) * res
    start_dist = np.hypot(x - pose[0], y - pose[1])
    # Never jump across an inflated obstacle to seed a disconnected component.
    ix = int(math.floor((pose[0] - origin[0]) / res))
    iy = int(math.floor((pose[1] - origin[1]) / res))
    if not (0 <= iy < shape[0] and 0 <= ix < shape[1]) or groups[iy, ix] == 0:
        return dict(state='WAIT_FOOTPRINT_BLOCKED', candidate=None)
    reachable = groups == groups[iy, ix]
    tx = int(math.floor((target[0] - origin[0]) / res))
    ty = int(math.floor((target[1] - origin[1]) / res))
    if not escape and 0 <= ty < shape[0] and 0 <= tx < shape[1] and reachable[ty, tx]:
        return dict(state='GLOBAL_ROUTE', candidate=tuple(target))
    distance = np.hypot(x - target[0], y - target[1])
    heading = np.abs(
        np.arctan2(
            np.sin(np.arctan2(y - pose[1], x - pose[0]) - pose[2]),
            np.cos(np.arctan2(y - pose[1], x - pose[0]) - pose[2]),
        )
    )
    candidates = reachable.copy()
    if escape:
        candidates &= (start_dist >= 0.55) & (start_dist <= 1.5)
    if not candidates.any():
        return dict(state='WAIT_NO_ROUTE', candidate=None)
    score = distance + 0.10 * start_dist + 0.04 * heading - 0.12 * np.minimum(clearance, 1.0)
    if escape:
        for vx, vy in visited[-6:]:
            score += 0.7 * np.exp(-((x - vx) ** 2 + (y - vy) ** 2) / 0.15)
    else:
        # Closest feasible point first. Travel/heading preferences must not
        # pull a blocked-goal substitute sideways away from the destination.
        score = distance + 1e-4 * start_dist - 1e-5 * np.minimum(clearance, 1.0)
    score[~candidates] = np.inf
    by, bx = np.unravel_index(np.argmin(score), shape)
    candidate = (float(x[by, bx]), float(y[by, bx]))
    if not escape and start_dist[by, bx] <= 0.10:
        return dict(state='WAIT_NEAR_REACHABLE_GOAL', candidate=None, nearest=candidate)
    return dict(state='ESCAPE_WAYPOINT' if escape else 'NEAR_REACHABLE_GOAL', candidate=candidate)
