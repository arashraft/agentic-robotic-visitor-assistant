"""Forward-focused gesture waiting through the installed guarded search actions.

Identity targets remain disabled until a gesture is accepted. This module
selects viewpoints; the native map validator, action cancellation, motion lease
and collision guard still decide whether movement is possible.
"""

import math
import numpy as np
from follower_core import wrap
from people_policy import SearchPattern
from search_map import SearchMap, in_box
from search_runtime import SearchNavigator


class GestureSearchPattern(SearchPattern):
    def __init__(self, policy, intent):
        super().__init__(policy)
        self.intent = intent

    def restart(self, now, wide=False):
        super().restart(now, wide)
        if self.intent.task == 'WAIT_GESTURE':
            self.dwell_until = now + max(5.0, self.policy['search_dwell_s'])

    def finished(self, now, progress=True):
        arrived = self.angles()[self.index % len(self.angles())]
        super().finished(now, progress)
        if self.intent.task == 'WAIT_GESTURE' and abs(wrap(arrived)) < 0.1:
            self.dwell_until = now + max(5.0, self.policy['search_dwell_s'])


def center_viewpoint(
    data, shape, res, origin, pose, soft, hard, rectangle, box, step, index, avoided
):
    """A short straight, swept-clear shift inside the center box, facing forward."""
    empty = dict(state='GESTURE_SEARCH_KEEP_SCANNING', candidate=None)
    if not in_box(pose, box) or abs(wrap(pose[2])) > 0.15:
        return empty
    m = SearchMap(data, shape, res, origin, pose, soft, hard, rectangle)
    if not m.footprint_clear(pose):
        return empty
    reach = m.reachable()
    distance = np.hypot(m.x - pose[0], m.y - pose[1])
    valid = reach & (distance > 0.22) & (distance <= step)
    valid &= (
        (m.x >= box[0] + 0.12)
        & (m.x <= box[1] - 0.12)
        & (m.y >= box[2] + 0.12)
        & (m.y <= box[3] - 0.12)
    )
    for p in avoided:
        valid &= np.hypot(m.x - p[0], m.y - p[1]) > 0.3
    # Bias the next view toward the front half of the center box, then either
    # side and back to center. These are nearby viewpoints, never boundary goals.
    radius = min(step * 0.7, (box[1] - box[0]) * 0.3, (box[3] - box[2]) * 0.3)
    dx, dy = ((1.0, 0.0), (0.5, 1.0), (0.0, 0.0), (0.5, -1.0))[index % 4]
    target = ((box[0] + box[1]) * 0.5 + radius * dx, (box[2] + box[3]) * 0.5 + radius * dy)
    score = np.where(valid, np.hypot(m.x - target[0], m.y - target[1]), np.inf)
    # Bound the CPU work; a blocked view may be skipped while scans continue.
    for flat in np.argsort(score, axis=None)[:12]:
        r, c = np.unravel_index(flat, score.shape)
        if not math.isfinite(float(score[r, c])):
            break
        p = (float(m.x[r, c]), float(m.y[r, c]))
        if m.path_clear([p], pose[2]):
            return dict(
                state='GESTURE_CENTER_VIEWPOINT',
                candidate=list(p),
                direct_points=[list(pose[:2]), list(p)],
            )
    return empty


class GestureSearchNavigator(SearchNavigator):
    def __init__(self, node):
        super().__init__(node)
        self.next_viewpoint = 0.0
        self.viewpoint_index = 0

    def restart_wait(self, now):
        self.next_viewpoint = now + 10.0
        self.center.elapsed = 0.0
        self.center.suspend()

    def select(self, node, pose, now):
        if (
            node.intent.task == 'WAIT_GESTURE'
            and not self.center.due
            and not in_box(pose, self.center.box)
        ):
            self.force_center(node, now, 'GESTURE_SEARCH_OUTSIDE_CENTER')
            return
        # Normal scans, returns, travel and FIND retain their native scheduler.
        if (
            node.intent.task != 'WAIT_GESTURE'
            or self.center.due
            or self.phase == 'TRAVEL'
            or now < self.next_viewpoint
            or now < node.search.dwell_until
            or abs(wrap(pose[2])) > 0.15
        ):
            return super().select(node, pose, now)
        if (
            now < self.retry_at
            or self.future is not None
            or node.pending_path is not None
            or node.plan_send is not None
            or node.plan_result is not None
            or node.goal_handle is not None
            or node.follow_send is not None
            or node.replacing
        ):
            return
        # Share the same bounded navigation worker as the original SearchNavigator.
        if node.choice_future is not None:
            if not node.choice_future.done():
                return
            node.choice_future = None
        snap = self.snapshot(node, pose)
        if snap is None:
            node.stage = 'SEARCH_WAIT_FRESH_MAP'
            node.permit_motion(False)
            return
        self.avoided = [v for v in self.avoided if now < v[1]]
        extra = (
            self.center.box,
            node.behavior['reposition_step_m'],
            self.viewpoint_index,
            tuple(p for p, _ in self.avoided),
        )
        self.future = node.pool.submit(center_viewpoint, *snap, *extra)
        self.job = dict(
            kind='DECIDE',
            pose=tuple(pose),
            revision=node.revision,
            started=now,
            map_time=node.map_time,
            extra=extra,
        )
        self.next_viewpoint = now + node.behavior['reposition_interval_s']
        self.viewpoint_index += 1

    def status(self):
        return dict(
            super().status(),
            gesture_search='FORWARD_CENTER',
            forward_dwell_s=5.0,
            viewpoints_selected=self.viewpoint_index,
        )
