"""Admission and inference policy; a hand detector must supply confirmed events.

No image model is implemented here. Capture timestamps must share one camera
clock/epoch. Batch detections from one capture together before choosing a person.
"""

import math


class RequestGate:
    def __init__(self):
        self.active = None
        self.last_completed = {}

    def select(self, events, camera_now):
        if self.active is not None:
            return None
        candidates = []
        for e in events:
            t = e.get('first_capture_s')
            last = e.get('last_capture_s')
            track = e.get('track')
            if (
                e.get('confirmed') is not True
                or e.get('front_region') is not True
                or track is None
                or type(t) not in (int, float)
                or type(last) not in (int, float)
                or not math.isfinite(t)
                or not math.isfinite(last)
                or not 0 <= camera_now - last <= 1.0
                or not t <= last
            ):
                continue
            if t <= self.last_completed.get(track, -math.inf):
                continue
            candidates.append(e)
        if not candidates:
            return None
        chosen = min(candidates, key=lambda e: (e['first_capture_s'], str(e['track'])))
        self.active = chosen['track']
        return chosen

    def finish(self, camera_now):
        if self.active is not None:
            self.last_completed[self.active] = camera_now
        self.active = None
        # Tracks are only session hints; avoid unbounded history.
        self.last_completed = {
            k: v for k, v in self.last_completed.items() if camera_now - v < 60.0
        }


def embedding_policy(state, selected_track=None, target_person=None):
    if state == 'WAIT_HAND_REQUEST':
        return dict(mode='IDLE', track=None, enroll=False)
    if state in ('APPROACH_VISITOR', 'GREET_VISITOR', 'INTERACT_VISITOR'):
        if selected_track is None:
            raise ValueError('Selected visitor track is required')
        return dict(mode='SELECTED_ONLY', track=selected_track, enroll=True)
    if state in ('FIND_SUPERVISOR', 'RETURN_VISITOR'):
        if not target_person:
            raise ValueError('Saved target identity is required')
        return dict(
            mode='TARGET_COMPARISON', person=target_person, enroll=False, require_gesture=False
        )
    return dict(mode='IDLE', track=None, enroll=False)
