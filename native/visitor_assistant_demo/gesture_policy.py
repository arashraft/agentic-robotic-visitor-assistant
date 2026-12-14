"""Capture-time hand admission. No ROS, images, identity inference or motion."""

from collections import deque
import math


def distance(a, b):
    return math.dist(a[:2], b[:2])


def straight(a, b, c):
    u = [a[i] - b[i] for i in range(3)]
    v = [c[i] - b[i] for i in range(3)]
    scale = math.sqrt(sum(x * x for x in u) * sum(x * x for x in v))
    return scale > 1e-8 and sum(x * y for x, y in zip(u, v)) / scale < -0.80


def open_hand(points):
    if len(points) != 21 or any(
        len(p) != 3 or not all(math.isfinite(x) for x in p) for p in points
    ):
        return False
    wrist = points[0]
    span = distance(points[5], points[17])
    if span < 4:
        return False
    for base in (5, 9, 13, 17):
        if not straight(points[base], points[base + 1], points[base + 3]):
            return False
        if distance(wrist, points[base + 3]) < 1.15 * distance(wrist, points[base + 1]):
            return False
    # A spread thumb separates an open hand from four fingers held together.
    return distance(points[4], points[9]) > 0.70 * span and straight(
        points[1], points[2], points[4]
    )


def owner(points, people):
    """Raised wrist in exactly one person's upper-body envelope. Overlap defers."""
    x, y = points[0][:2]
    matches = []
    for person in people:
        x1, y1, x2, y2 = person['box']
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            continue
        if x1 - 0.22 * w <= x <= x2 + 0.22 * w and y1 - 0.35 * h <= y <= y1 + 0.56 * h:
            matches.append(person)
    if len(matches) != 1:
        return None
    p = matches[0]
    if not p.get('front_region'):
        return None
    if sum(points[i][1] for i in (8, 12, 16, 20)) / 4 >= y - 0.20 * distance(points[5], points[17]):
        return None
    return p


class GestureHistory:
    def __init__(self):
        self.tracks = {}
        self.last = -math.inf
        self.epoch = None
        self.blocked = {}

    def update(self, stamp, hands, people, epoch, blocked_track=None):
        if not math.isfinite(stamp):
            return []
        if epoch != self.epoch:
            self.tracks.clear()
            self.last = -math.inf
            self.epoch = epoch
            if blocked_track is not None:
                self.blocked[str(blocked_track)] = None
        if stamp <= self.last:
            return []
        self.last = stamp
        observations = {}
        for hand in hands:
            points = hand['points']
            if hand.get('confidence', 0) < 0.8 or not open_hand(points):
                continue
            p = owner(points, people)
            if p is None:
                continue
            track = str(p['id'])
            w = p['box'][2] - p['box'][0]
            # Relative coordinates reject apparent waves caused by body motion.
            key = (track, int(hand.get('handedness', 0) >= 0.5))
            x = (points[0][0] - p['box'][0]) / w
            observations.setdefault(key, []).append(x)
        raised = {k[0] for k in observations}
        for track, since in list(self.blocked.items()):
            if track in raised:
                self.blocked[track] = None
            elif since is None:
                self.blocked[track] = stamp
            elif stamp - since >= 0.7:
                del self.blocked[track]
        present = set()
        events = []
        for key, xs in observations.items():
            if len(xs) != 1 or key[0] in self.blocked:
                continue
            present.add(key)
            x = xs[0]
            history = self.tracks.get(key, deque())
            if history and (stamp - history[-1][0] > 0.45 or abs(x - history[-1][1]) > 0.5):
                history.clear()
            history.append((stamp, x))
            while history and stamp - history[0][0] > 2.4:
                history.popleft()
            self.tracks[key] = history
            if len(history) < 4:
                continue
            span = stamp - history[0][0]
            xs = [v for _, v in history]
            turns = 0
            direction = 0
            extreme = xs[0]
            for value in xs[1:]:
                if direction == 0 and abs(value - extreme) >= 0.06:
                    direction = 1 if value > extreme else -1
                    extreme = value
                elif direction and (value - extreme) * direction > 0:
                    extreme = value
                elif direction and (value - extreme) * direction <= -0.06:
                    turns += 1
                    direction = -direction
                    extreme = value
            wave = span >= 0.55 and max(xs) - min(xs) >= 0.14 and turns >= 2
            palm = span >= 0.8 and len(history) >= 5
            if wave or palm:
                events.append(
                    dict(
                        track=key[0],
                        confirmed=True,
                        front_region=True,
                        first_capture_s=history[0][0],
                        last_capture_s=stamp,
                        gesture='WAVE' if wave else 'OPEN_HAND',
                    )
                )
        self.tracks = {k: v for k, v in self.tracks.items() if k in present}
        return sorted(events, key=lambda e: (e['first_capture_s'], e['track']))
