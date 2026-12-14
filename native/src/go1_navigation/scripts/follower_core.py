"""Small, ROS-independent target lock and follow geometry. No motor commands."""

import math


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def track_id(obj):
    # The installed ZED wrapper publishes SDK object.id as label_id.
    # Newer interfaces expose a separate tracking_id. Never use the class label.
    value = getattr(obj, 'tracking_id', getattr(obj, 'label_id', -1))
    return str(int(value)) if int(value) >= 0 else None


class TargetLock:
    def __init__(self, timeout=0.45, reacquire=1.5):
        self.timeout = timeout
        self.reacquire = reacquire
        self.reset()

    def reset(self):
        self.selected = None
        self.candidates = {}
        self.xy = None
        self.raw_xy = None
        self.last_seen = -math.inf
        self.last_frame = -math.inf
        self.good_since = None
        self.hits = 0
        self.visible = False
        self.recovering_long_gap = False
        self.reason = 'WAITING_PERSON'

    def ingest(self, stamp, people, eligible_ids=None):
        """people: [{id, xy}], already validated/converted to fixed odometry.

        FIFO refers to first *observed* capture. Simultaneous arrivals use list
        order. Three distinct observations over 0.12 s confirm the selection.
        Missing/ambiguous detections stop permission; they never select others.
        """
        if stamp <= self.last_frame:
            return
        self.last_frame = stamp
        ids = [p['id'] for p in people]
        if len(ids) != len(set(ids)):
            self.visible = False
            self.good_since = None
            self.hits = 0
            self.reason = 'DUPLICATE_TRACK_ID'
            return
        if self.selected is None:
            acquisition = [p for p in people if eligible_ids is None or p['id'] in eligible_ids]
            present = {p['id'] for p in acquisition}
            self.candidates = {
                k: v
                for k, v in self.candidates.items()
                if k in present and stamp - v['last'] <= 0.3
            }
            for person in acquisition:
                key = person['id']
                if key not in self.candidates:
                    self.candidates[key] = dict(first=stamp, last=stamp, hits=0)
                c = self.candidates[key]
                c['last'] = stamp
                c['hits'] += 1
            eligible = [
                k
                for k, v in self.candidates.items()
                if v['hits'] >= 3 and stamp - v['first'] >= 0.12
            ]
            if not eligible:
                self.reason = 'CONFIRMING_FIRST_PERSON' if people else 'WAITING_PERSON'
                return
            self.selected = min(eligible, key=lambda k: self.candidates[k]['first'])
            self.reason = 'LOCKED'
            self.good_since = self.candidates[self.selected]['first']
            self.hits = 2
        self._expire(stamp)
        matches = [p for p in people if p['id'] == self.selected]
        if not matches:
            self.visible = False
            self.good_since = None
            self.hits = 0
            self.reason = 'TARGET_NOT_VISIBLE'
            return
        p = matches[0]
        # Crossing people can swap SDK IDs. Stop on unresolved spatial overlap.
        if any(q['id'] != self.selected and math.dist(p['xy'], q['xy']) < 0.60 for q in people):
            self.visible = False
            self.good_since = None
            self.hits = 0
            self.reason = 'TARGET_AMBIGUOUS'
            return
        xy = tuple(p['xy'])
        dt = stamp - self.last_seen
        distance_gate = 0.25 + 2.0 * min(
            dt, 2.0 if self.recovering_long_gap and self.good_since is None else 0.5
        )
        if self.raw_xy is not None and math.dist(xy, self.raw_xy) > distance_gate:
            self.visible = False
            self.good_since = None
            self.hits = 0
            self.reason = 'TARGET_POSITION_JUMP'
            return
        if not self.visible and self.good_since is None:
            self.good_since = stamp
        self.hits += 1
        self.raw_xy = xy
        # Low-pass only actual captures. No extrapolation through occlusion.
        alpha = 1.0 if self.xy is None or dt > self.timeout else 1.0 - math.exp(-dt / 0.10)
        self.xy = xy if self.xy is None else tuple(a + alpha * (b - a) for a, b in zip(self.xy, xy))
        self.last_seen = stamp
        required_hits, required_span = (5, 0.35) if self.recovering_long_gap else (3, 0.12)
        self.visible = (
            self.hits >= required_hits and stamp - self.good_since >= required_span - 1e-6
        )
        if self.visible:
            self.recovering_long_gap = False
        self.reason = 'TRACKING' if self.visible else 'CONFIRMING_SAME_TARGET'

    def _expire(self, now):
        if (
            self.selected is not None
            and self.xy is not None
            and now - self.last_seen > self.reacquire
        ):
            # Keep ownership of the first ID. Loss stops movement, but is not
            # a permanent session latch. Recovery requires fresh observations
            # of that SAME ID, spatial consistency, and a longer confirmation.
            self.recovering_long_gap = True
            self.visible = False
            self.good_since = None
            self.hits = 0
            self.reason = 'WAITING_SAME_TARGET'

    def ready(self, now):
        self._expire(now)
        if self.selected is None:
            return False
        if now - self.last_seen > self.timeout or now < self.last_seen - 0.02:
            self.visible = False
            self.good_since = None
            self.hits = 0
            if now - self.last_seen <= self.reacquire:
                self.reason = 'TARGET_STALE'
        return self.visible


class FollowGeometry:
    def __init__(self, distance=1.5):
        if not math.isfinite(distance) or not 1.2 <= distance <= 3.0:
            raise ValueError('Follow distance must be 1.2 to 3.0 m')
        self.distance = distance
        self.translating = False
        self.retreating = False

    def update(self, pose, human):
        dx, dy = human[0] - pose[0], human[1] - pose[1]
        distance = math.hypot(dx, dy)
        yaw = math.atan2(dy, dx) if distance > 0.01 else pose[2]
        error = wrap(yaw - pose[2])
        # Separate hysteresis for approach and retreat prevents oscillation.
        # This requests a planned, guarded step, never an open-loop reverse.
        if distance < self.distance - 0.35:
            self.retreating = True
        elif distance >= self.distance - 0.15:
            self.retreating = False
        if distance <= self.distance + 0.15:
            self.translating = False
        elif distance >= self.distance + 0.30:
            self.translating = True
        target = (
            human[0] - self.distance * math.cos(yaw),
            human[1] - self.distance * math.sin(yaw),
        )
        mode = 'FOLLOWING' if self.translating else 'HOLDING_DISTANCE'
        if abs(error) > (0.40 if self.translating else 0.20):
            mode = 'FACING_TARGET'
        if self.retreating:
            mode = 'RECOVER_DISTANCE'
        return dict(mode=mode, goal=target, yaw=yaw, yaw_error=error, distance=distance)


def boundary_contains(xy, bounds):
    # TF geometry uses NumPy coordinates; keep this predicate a Python bool
    # for both filtering and the observation/status payload.
    return bool(bounds[0] <= xy[0] <= bounds[1] and bounds[2] <= xy[1] <= bounds[3])


def plan_is_current(planned_target, current_target, age):
    # Small updates can preempt a valid path continuously. A stale route to a
    # materially different position must never run while another plan is built.
    return age <= 1.0 and math.dist(planned_target, current_target) <= 0.35


def face_person(path, person):
    """Populate every pose orientation, including the final standoff pose."""
    for stamped in path.poses:
        pose = stamped.pose
        yaw = math.atan2(person[1] - pose.position.y, person[0] - pose.position.x)
        pose.orientation.x = pose.orientation.y = 0.0
        pose.orientation.z = math.sin(yaw / 2.0)
        pose.orientation.w = math.cos(yaw / 2.0)
    return path


def face_heading(path, yaw):
    """Short omnidirectional reposition: retain body heading along the path."""
    for stamped in path.poses:
        q = stamped.pose.orientation
        q.x = q.y = 0.0
        q.z = math.sin(yaw / 2.0)
        q.w = math.cos(yaw / 2.0)
    return path
