"""Bind a gesture to one uninterrupted body-track episode, never just an ID.

An SDK track is a temporary observation, not a saved visitor identity. This
module deliberately does no biometric matching or database writes.
"""

import math


class TrackEpisodes:
    def __init__(self):
        self.rows = {}
        self.serial = 0
        self.stamp = -math.inf

    def update(self, stamp, people):
        if not math.isfinite(stamp) or stamp <= self.stamp:
            return
        previous = self.rows
        self.rows = {}
        self.stamp = stamp
        counts = {}
        for p in people:
            counts[str(p['id'])] = counts.get(str(p['id']), 0) + 1
        valid = []
        for p in people:
            key = str(p['id'])
            xy = p.get('xy', ())
            if counts[key] != 1 or len(xy) != 2 or not all(math.isfinite(v) for v in xy):
                continue
            valid.append((key, tuple(xy)))
        for key, xy in valid:
            if any(other != key and math.dist(xy, point) < 0.60 for other, point in valid):
                continue
            old = previous.get(key)
            dt = stamp - old['stamp'] if old else math.inf
            if old and 0 < dt <= 0.5 and math.dist(xy, old['xy']) <= 0.25 + 2.0 * dt:
                episode = old['epoch']
            else:
                self.serial += 1
                episode = self.serial
            self.rows[key] = dict(epoch=episode, stamp=stamp, xy=xy)

    def matches(self, track, epoch, now):
        row = self.rows.get(str(track))
        return bool(
            row and type(epoch) is int and row['epoch'] == epoch and 0 <= now - row['stamp'] <= 0.4
        )


def scene_people(objects, approved, scale, pose, box_of, track_id, episodes):
    """All image-visible bodies compete for hands, even outside the room.

    Only navigation-approved, unambiguous tracks can request approach. Rejected
    or unidentified people are blockers, not invisible competitors.
    """
    rows = []
    counts = {}
    by_id = {str(p['id']): p for p in approved}
    for index, obj in enumerate(objects):
        words = (
            (str(getattr(obj, 'label', '')) + ' ' + str(getattr(obj, 'sublabel', '')))
            .lower()
            .split()
        )
        if not any(word in ('person', 'people', 'human') for word in words):
            continue
        try:
            box = box_of(obj)
            if box is None:
                continue
            box = [float(v) * scale for v in box]
            if (
                len(box) != 4
                or not all(math.isfinite(v) for v in box)
                or box[2] <= box[0]
                or box[3] <= box[1]
            ):
                continue
            try:
                key = track_id(obj)
            except (TypeError, ValueError, OverflowError):
                key = None
            key = str(key) if key is not None else 'unidentified:' + str(index)
            p = by_id.get(key)
            episode = episodes.rows.get(key)
            front = False
            if p and episode and pose:
                dx = p['xy'][0] - pose[0]
                dy = p['xy'][1] - pose[1]
                forward = dx * math.cos(pose[2]) + dy * math.sin(pose[2])
                side = -dx * math.sin(pose[2]) + dy * math.cos(pose[2])
                # Optical range does not expand the original navigation area.
                front = (
                    forward > 0.3
                    and abs(math.atan2(side, forward)) <= math.radians(65)
                    and math.hypot(dx, dy) <= 5.0
                )
            rows.append(
                dict(
                    id=key,
                    box=box,
                    front_region=front,
                    owner_epoch=episode['epoch'] if episode else None,
                )
            )
            counts[key] = counts.get(key, 0) + 1
        except (TypeError, ValueError, AttributeError, IndexError, OverflowError):
            continue
    for p in rows:
        if counts[p['id']] != 1:
            p['front_region'] = False
            p['owner_epoch'] = None
    return rows


def handoff_matches(proof, outcome, revision, gesture=None):
    if (
        not isinstance(proof, dict)
        or proof.get('nav_revision') != revision
        or outcome.get('revision') != revision
        or proof.get('person') != outcome.get('person')
    ):
        return False
    if gesture is not None:
        return (
            proof.get('track') == gesture.get('track')
            and type(gesture.get('owner_epoch')) is int
            and proof.get('gesture_owner_epoch') == gesture['owner_epoch']
            and proof.get('gesture_capture_ns') == gesture.get('capture_ns')
        )
    return True
