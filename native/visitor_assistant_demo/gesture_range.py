"""Native-resolution palm/wave detector, shared by stationary and robot runs.

The same networks and thresholds are used for camera-only observation and robot interaction.
"""

import base64
from collections import deque
import math
import time


def hand_search_regions(people, width, height):
    """Broad context plus four zoom crops cover both sides of raised hands."""
    regions = []
    seen = set()
    for person in people[:8]:
        if not person.get('front_region'):
            continue
        x1, y1, x2, y2 = person['box']
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            continue
        margin = max(0.65 * w, 0.20 * h)
        left = x1 - margin
        right = x2 + margin
        top = y1 - 0.38 * h
        bottom = y1 + 0.63 * h
        side = max(0.60 * h, 0.58 * (right - left))
        for x in (left, right - side):
            for y in (top, bottom - side):
                box = (
                    max(0, int(math.floor(x))),
                    max(0, int(math.floor(y))),
                    min(width, int(math.ceil(x + side))),
                    min(height, int(math.ceil(y + side))),
                )
                if box[2] - box[0] >= 8 and box[3] - box[1] >= 8 and box not in seen:
                    seen.add(box)
                    regions.append(box)
        # A close hand can straddle the zoom tiles. Keep the original broad
        # view too, so adding distant-hand detail does not remove that view.
        broad = (
            max(0, int(x1 - 0.4 * w)),
            max(0, int(y1 - 0.4 * h)),
            min(width, int(x2 + 0.4 * w)),
            min(height, int(y1 + 0.7 * h)),
        )
        if broad[2] - broad[0] >= 8 and broad[3] - broad[1] >= 8 and broad not in seen:
            seen.add(broad)
            regions.append(broad)
    return regions


def raised_hand_owner(points, people):
    # The same envelope on both sides; proximity alone cannot resolve overlaps.
    x, y = points[0][:2]
    matches = []
    for person in people:
        x1, y1, x2, y2 = person['box']
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            continue
        margin = max(0.60 * w, 0.20 * h)
        if x1 - margin <= x <= x2 + margin and y1 - 0.35 * h <= y <= y1 + 0.56 * h:
            matches.append(person)
    if len(matches) != 1 or not matches[0].get('front_region'):
        return None
    span = math.dist(points[5][:2], points[17][:2])
    if sum(points[i][1] for i in (8, 12, 16, 20)) / 4 >= y - 0.20 * span:
        return None
    return matches[0]


class StableGestureHistory:
    """Wrist association, five-of-six palm evidence, and bounded missed frames.

    Model handedness is diagnostic only. Slots never cross ZED person IDs.
    A confirmation always requires a new, valid hand in the current capture.
    """

    def __init__(self, open_check):
        self.open_check = open_check
        self.tracks = {}
        self.blocked = {}
        self.epoch = None
        self.last = -math.inf
        self.serial = 0
        self.frames = deque(maxlen=6)
        self.diagnostics = {}
        self.owners = {}

    def update(self, stamp, hands, people, epoch, blocked_track=None):
        if not math.isfinite(stamp):
            return []
        if epoch != self.epoch:
            self.tracks.clear()
            self.frames.clear()
            self.last = -math.inf
            self.epoch = epoch
            if blocked_track is not None:
                self.blocked[str(blocked_track)] = None
        if stamp <= self.last:
            return []
        self.last = stamp
        self.frames.append(stamp)
        owners = {str(p['id']): p.get('owner_epoch') for p in people}
        self.tracks = {
            k: v
            for k, v in self.tracks.items()
            if k[0] in owners
            and stamp - v['last'] <= 0.55
            and self.owners.get(k[0]) == owners[k[0]]
        }
        self.owners = owners
        observations = {}
        rejected = {}
        details = []

        def reject(reason):
            rejected[reason] = rejected.get(reason, 0) + 1

        for hand in hands:
            points = hand['points']
            confidence = float(hand.get('confidence', 0))
            if not math.isfinite(confidence) or confidence < 0.8:
                reject('LOW_HAND_CONFIDENCE')
                continue
            if not self.open_check(points):
                reject('FINGERS_NOT_OPEN')
                continue
            person = raised_hand_owner(points, people)
            if person is None:
                reject('NO_UNIQUE_RAISED_OWNER')
                continue
            x1, y1, x2, y2 = person['box']
            w = x2 - x1
            h = y2 - y1
            track = str(person['id'])
            x = (points[0][0] - x1) / w
            xy = ((points[0][0] - x1) / h, (points[0][1] - y1) / h)
            observations.setdefault(track, []).append((xy, x))
            details.append(
                dict(
                    track=track,
                    confidence=round(confidence, 3),
                    palm_span_px=round(math.dist(points[5][:2], points[17][:2]), 1),
                )
            )
        for track, since in list(self.blocked.items()):
            if track in observations:
                self.blocked[track] = None
            elif since is None:
                self.blocked[track] = stamp
            elif stamp - since >= 0.7:
                del self.blocked[track]
        events = []
        for track, rows in observations.items():
            if track in self.blocked:
                reject('LOWER_HAND_TO_REARM')
                continue
            if len(rows) > 2:
                reject('AMBIGUOUS_HAND_COUNT')
                continue
            previous = {k: v for k, v in self.tracks.items() if k[0] == track}
            used = set()
            # Closest observations claim slots first. A near tie resets rather
            # than combining evidence from two crossing/overlapping hands.
            order = sorted(
                range(len(rows)),
                key=lambda i: min(
                    (math.dist(rows[i][0], v['xy']) for v in previous.values()), default=math.inf
                ),
            )
            for i in order:
                xy, x = rows[i]
                candidates = sorted(
                    (math.dist(xy, v['xy']), k)
                    for k, v in previous.items()
                    if k not in used and math.dist(xy, v['xy']) <= 0.35
                )
                ambiguous = len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 0.035
                if ambiguous:
                    reject('AMBIGUOUS_HAND_MATCH')
                    for _, key in candidates:
                        used.add(key)
                        self.tracks.pop(key, None)
                    continue
                if candidates:
                    key = candidates[0][1]
                    used.add(key)
                    state = previous[key]
                else:
                    self.serial += 1
                    key = (track, self.serial)
                    state = dict(history=deque(), last=stamp, xy=xy)
                history = state['history']
                if history and abs(x - history[-1][1]) > 0.5:
                    history.clear()
                history.append((stamp, x))
                while history and stamp - history[0][0] > 2.4:
                    history.popleft()
                state.update(last=stamp, xy=xy)
                self.tracks[key] = state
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
                recent = sum(t >= self.frames[0] for t, _ in history)
                wave = span >= 0.55 and recent >= 4 and max(xs) - min(xs) >= 0.14 and turns >= 2
                palm = span >= 0.8 and recent >= 5
                if wave or palm:
                    events.append(
                        dict(
                            track=track,
                            confirmed=True,
                            front_region=True,
                            hand_slot=key[1],
                            owner_epoch=owners[track],
                            first_capture_s=history[0][0],
                            last_capture_s=stamp,
                            gesture='WAVE' if wave else 'OPEN_HAND',
                        )
                    )
        self.diagnostics = dict(
            open_raised_hands=len(details), accepted_hands=details, rejected=rejected
        )
        return sorted(events, key=lambda e: (e['first_capture_s'], e['track']))


class RangeGestureDetector:
    """Reuse installed CUDA networks with native-image zoom crops and diagnostics."""

    def __init__(self, require_cuda=True):
        from visitor_assistant_demo.gesture_model import GestureDetector
        from visitor_assistant_demo.gesture_policy import open_hand

        self.models = GestureDetector(require_cuda=require_cuda)
        self.providers = self.models.providers
        self.history = StableGestureHistory(open_hand)

    def infer(self, image, people, stamp, epoch, blocked_track=None):
        import cv2
        import numpy as np

        began = time.monotonic()
        height, width = image.shape[:2]
        regions = hand_search_regions(people, width, height)
        palms = []
        for left, top, right, bottom in regions:
            for found in self.models.palm.infer(image[top:bottom, left:right])[:3]:
                palm = np.array(found, dtype=np.float64, copy=True)
                if palm.shape != (19,) or not np.isfinite(palm).all():
                    continue
                palm[[0, 2]] += left
                palm[[1, 3]] += top
                palm[4:18].reshape(7, 2)[:] += [left, top]
                palms.append(palm)
        # Group repeated palm proposals. If the strongest crop gives poor
        # landmarks, retain up to two alternate proposals from other views.
        groups = []
        for palm in sorted(palms, key=lambda p: -p[18]):
            area = max(0.0, palm[2] - palm[0]) * max(0.0, palm[3] - palm[1])
            duplicate = False
            for group in groups:
                other = group[0]
                inter = max(0.0, min(palm[2], other[2]) - max(palm[0], other[0])) * max(
                    0.0, min(palm[3], other[3]) - max(palm[1], other[1])
                )
                other_area = max(0.0, other[2] - other[0]) * max(0.0, other[3] - other[1])
                if inter / max(1.0, area + other_area - inter) > 0.30:
                    if len(group) < 3:
                        group.append(palm)
                    duplicate = True
                    break
            if not duplicate:
                groups.append([palm])
        hands = []
        failed = 0
        attempts = 0
        for group in groups[:24]:
            hand = None
            for palm in group:
                if attempts >= 32:
                    break
                attempts += 1
                try:
                    hand = self.models.hand.infer(image, palm)
                except (ValueError, IndexError, cv2.error):
                    hand = None
                if hand is not None:
                    break
                failed += 1
            if hand is None:
                continue
            points = hand[4:67].reshape(21, 3).copy()
            if not np.isfinite(points).all():
                failed += 1
                continue
            span = float(np.linalg.norm(points[5, :2] - points[17, :2]))
            if any(
                math.dist(points[0, :2], h['points'][0][:2])
                < max(8.0, 0.45 * min(span, h['palm_span']))
                for h in hands
            ):
                continue
            hands.append(
                dict(
                    points=points.tolist(),
                    confidence=float(hand[131]),
                    handedness=float(hand[130]),
                    palm_span=span,
                )
            )
        events = self.history.update(stamp, hands, people, epoch, blocked_track)
        diagnostics = dict(
            image_size=[width, height],
            search_crops=len(regions),
            palm_candidates=len(groups),
            landmark_attempts=attempts,
            landmark_rejected=failed,
            people_examined=min(8, len(people)),
            **self.history.diagnostics,
        )
        return dict(
            events=events,
            hands=len(hands),
            inference_s=round(time.monotonic() - began, 4),
            providers=self.providers,
            hand_diagnostics=diagnostics,
        )

    def request(self, req):
        import cv2
        import numpy as np

        if len(req['jpeg']) > 6000000:
            raise ValueError('Gesture image is too large')
        image = cv2.imdecode(
            np.frombuffer(base64.b64decode(req['jpeg'], validate=True), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if image is None or max(image.shape[:2]) > 2048:
            raise ValueError('Invalid gesture image')
        result = self.infer(
            image, req['people'], req['stamp_ns'] * 1e-9, req['epoch'], req.get('blocked_track')
        )
        return dict(result, stamp_ns=req['stamp_ns'], epoch=req['epoch'])
