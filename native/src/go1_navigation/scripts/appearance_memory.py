"""Short-lived, track-scoped feature history. No images, ROS or motion calls.

A track ID alone is never an identity. Any observation gap, crossing, missing
target or implausible motion starts a new episode and invalidates old requests.
Only a stopped match can promote a supported chain into a saved gallery.
"""

from collections import deque
import math
import numpy as np
from people_core import normalized


class AppearanceMemory:
    def __init__(self, body_dim, face_dim, max_age=30.0, limit=32, gap=0.5):
        self.body_dim = body_dim
        self.face_dim = face_dim
        self.max_age = max_age
        self.gap = gap
        self.samples = deque(maxlen=limit)
        self.epoch = 0
        self.key = None
        self.last_stamp = None
        self.xy = None
        self.reason = 'EMPTY'
        self.last_image = 0

    def reset(self, reason='NEW_TARGET'):
        self.epoch += 1
        self.key = None
        self.last_stamp = None
        self.xy = None
        self.samples.clear()
        self.last_image = 0
        self.reason = reason

    def observe(self, key, stamp, xy, unambiguous):
        if not unambiguous or key is None or xy is None:
            if self.key is not None:
                self.reset('TRACK_CONTINUITY_LOST')
            return
        if self.last_stamp is not None and stamp <= self.last_stamp:
            return
        dt = stamp - self.last_stamp if self.last_stamp is not None else 0.0
        if self.key != key or (
            self.last_stamp is not None
            and (dt > self.gap + 1e-6 or math.dist(xy, self.xy) > 0.25 + 2.0 * dt)
        ):
            self.reset('NEW_CONTINUOUS_EPISODE')
        self.key = key
        self.last_stamp = stamp
        self.xy = tuple(xy)
        self.reason = 'CONTINUOUS'
        while self.samples and stamp - self.samples[0]['stamp'] > self.max_age:
            self.samples.popleft()

    def add(self, result, request, recognized=False):
        if (
            request.get('appearance_epoch') != self.epoch
            or request.get('target_id') != self.key
            or self.last_stamp is None
        ):
            return False
        stamp = int(result['stamp_ns']) * 1e-9
        image = int(result['image_stamp_ns'])
        if not 0.0 <= self.last_stamp - stamp <= 2.0 or image <= self.last_image:
            return False
        body = normalized(result['body'], self.body_dim)
        face = normalized(result['face'], self.face_dim) if result.get('face') is not None else None
        self.samples.append(
            dict(
                stamp=stamp,
                image_stamp_ns=image,
                body=body,
                face=face,
                recognized=bool(recognized),
                metrics=result.get('metrics', {}),
            )
        )
        self.last_image = image
        return True

    def needs_learning(self):
        # One noisy frame is insufficient justification for a repeat approach.
        unknown = [s for s in self.samples if not s['recognized']]
        return len(unknown) >= 2 and unknown[-1]['stamp'] - unknown[0]['stamp'] >= 0.2

    def candidates(self, gallery, index, anchor_bodies, anchor_faces, stamp):
        """Return distinct supported earlier views; never invent a connection.

        Walk backwards from the close capture through a temporally adjacent
        appearance chain. A radically different pose requires an intermediate
        view (or a matching face). Require a second similar view and reject an
        embedding that also plausibly belongs to another saved person.
        """
        if self.last_stamp is None or stamp - self.last_stamp > self.gap:
            return [], []
        rows = [s for s in self.samples if 0 <= stamp - s['stamp'] <= self.max_age]
        supported = [normalized(v, self.body_dim) for v in anchor_bodies]
        faces = [normalized(v, self.face_dim) for v in anchor_faces]
        chain_min = 0.60 if self.body_dim == 512 else 0.70
        chosen = []
        face_chosen = []
        later = stamp
        for sample in reversed(rows):
            if later - sample['stamp'] > 2.5:
                break
            b, f = sample['body'], sample['face']
            paired = any(
                abs(sample['stamp'] - s['stamp']) >= 0.15
                and abs(sample['stamp'] - s['stamp']) <= 3.0
                and float(b @ s['body']) >= 0.80
                for s in rows
                if s is not sample
            )
            chain = max((float(b @ v) for v in supported[-4:]), default=-1.0) >= chain_min
            face_support = (
                f is not None
                and max((float(f @ v) for v in faces), default=-1.0)
                >= gallery.face_threshold + 0.05
            )
            if not chain and not face_support:
                break
            supported.append(b)
            later = sample['stamp']
            other = False
            for j, record in enumerate(gallery.records):
                if j == index:
                    continue
                if (
                    max(float(b @ v) for v in record['body_views'])
                    >= gallery.policy['new_person_body_max']
                ):
                    other = True
                    break
                if (
                    f is not None
                    and max((float(f @ v) for v in record['face_views']), default=-1.0)
                    >= gallery.face_threshold
                ):
                    other = True
                    break
            if paired and not other:
                chosen.append(b)
                if face_support:
                    face_chosen.append(f)
        return list(reversed(chosen)), list(reversed(face_chosen))

    def status(self):
        return dict(
            epoch=self.epoch,
            track=self.key,
            samples=len(self.samples),
            pending_pose_learning=self.needs_learning(),
            reason=self.reason,
        )
