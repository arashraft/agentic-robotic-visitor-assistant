"""Pure mission policy and embedding gallery. No ROS or movement interfaces."""

import json
import math
import os
from pathlib import Path
import time
import numpy as np


def normalized(value, dimension=None):
    a = np.asarray(value, dtype=np.float32).reshape(-1)
    if not a.size or not np.isfinite(a).all() or (dimension is not None and a.size != dimension):
        raise ValueError('Invalid embedding dimensions or non-finite values')
    n = float(np.linalg.norm(a))
    if n < 1e-6:
        raise ValueError('Zero embedding')
    return a / n


def aggregate(samples):
    rows = np.stack([normalized(s) for s in samples])
    return normalized(np.median(rows, axis=0))


def stopped(velocity, angular, pose_age):
    return (
        -0.02 <= pose_age <= 0.25
        and len(velocity) == 2
        and all(math.isfinite(v) for v in (*velocity, angular))
        and math.hypot(*velocity) < 0.04
        and abs(angular) < 0.08
    )


class VisitBook:
    """Track IDs are short-lived hints. The versioned gallery survives restarts.

    Body-only revisit suppression is provisional, uses three observations and
    expires after two hours. Face evidence can support a weaker body match,
    but a missing or weak face never vetoes a strong unambiguous body match.
    Thresholds are demo settings, NOT calibrated identity confidence.
    """

    def __init__(
        self, directory, face_threshold=0.50, body_threshold=0.70, margin=0.08, model_key="legacy"
    ):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.records = []
        self.bindings = {}
        self.cooldowns = {}
        self.face_threshold = face_threshold
        self.body_threshold = body_threshold
        self.margin = margin
        self.model_key = model_key
        self.load_errors = []
        self.probes = {}
        self.body_revisit_threshold = 0.86
        self.body_revisit_margin = 0.08
        self.load()

    def eligible(self, key, xy, stamp):
        if self.cooldowns.get(key, -math.inf) > stamp:
            return False
        binding = self.bindings.get(key)
        if binding is None:
            return True
        # Do not silently trust an ID reused after a long gap or spatial jump.
        dt = stamp - binding['stamp']
        if dt < 0 or dt > 3.0 or math.dist(xy, binding['xy']) > 0.3 + 2.5 * max(dt, 0):
            del self.bindings[key]
            return True
        binding.update(stamp=stamp, xy=tuple(xy))
        return False

    def defer(self, key, stamp, seconds=30.0):
        self.cooldowns[key] = stamp + seconds

    def match(self, face, body):
        return self.recognition_candidate(body, face)['index']

    def commit(self, key, xy, stamp, face_samples, body_samples, metadata):
        if len(body_samples) < 3:
            raise ValueError('Three distinct body captures required')
        body = aggregate([normalized(v, 768) for v in body_samples])
        # Body consistency is required. Unusable optional faces cannot prevent
        # a valid body enrollment or force another approach to the same person.
        if min(float(normalized(v) @ body) for v in body_samples) < 0.75:
            raise ValueError('Inconsistent body capture burst')
        face = None
        face_reason = 'INSUFFICIENT_FACE_SAMPLES'
        if len(face_samples) >= 3:
            try:
                candidate = aggregate([normalized(v, 128) for v in face_samples])
                if min(float(normalized(v) @ candidate) for v in face_samples) >= 0.65:
                    face = candidate
                    face_reason = 'FACE_BURST_ACCEPTED'
                else:
                    face_reason = 'INCONSISTENT_FACE_BURST'
            except (ValueError, TypeError):
                face_reason = 'INVALID_FACE_BURST'
        match = self.match(face, body)
        new = match is None
        if match is not None and self.bound_elsewhere(match, key, stamp):
            new = True
        index = len(self.records) if new else match
        if new:
            index = self.save_record(face, body, stamp, xy, metadata)
        paired = (
            face is not None
            and self.records[index]['face'] is not None
            and float(face @ self.records[index]['face']) >= self.face_threshold
        )
        self.bind(key, xy, stamp, index, provisional=not paired)
        return dict(
            person=self.records[index]['name'],
            new_record=new,
            count=len(self.records),
            enrollment=(
                'FACE_AND_BODY'
                if self.records[index]['face'] is not None
                else 'BODY_ONLY_PROVISIONAL'
            ),
            face_reason=face_reason,
            identity_verified=False,
        )

    def load(self):
        for path in sorted(self.directory.glob('person_*.npz')):
            try:
                with np.load(path, allow_pickle=False) as item:
                    meta = json.loads(str(item['metadata']))
                    if meta.get('schema') != 2 or meta.get('model_key') != self.model_key:
                        self.load_errors.append(path.name + ': incompatible model/schema')
                        continue
                    body = normalized(item['body'], 768)
                    face = normalized(item['face'], 128) if item['face'].size else None
                    created = float(meta['created_unix_s'])
                    if not math.isfinite(created):
                        raise ValueError('Invalid creation time')
                    self.records.append(dict(name=path.stem, body=body, face=face, created=created))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.load_errors.append(path.name + ': ' + str(exc))

    def save_record(self, face, body, stamp, xy, metadata):
        # Never overwrite another record, including files skipped by the loader.
        n = 1
        while (self.directory / ('person_%04d.npz' % n)).exists():
            n += 1
        name = 'person_%04d' % n
        created = time.time()
        manifest = dict(
            schema=2,
            model_key=self.model_key,
            person=name,
            created_unix_s=created,
            capture_stamp_s=stamp,
            position=list(xy),
            metadata=metadata,
            enrollment='FACE_AND_BODY' if face is not None else 'BODY_ONLY_PROVISIONAL',
            identity_verified=False,
        )
        temp = self.directory / (name + '.npz.tmp')
        dest = self.directory / (name + '.npz')
        with temp.open('wb') as f:
            np.savez_compressed(
                f,
                face=face if face is not None else np.empty(0, np.float32),
                body=body,
                metadata=json.dumps(manifest),
            )
            f.flush()
            os.fsync(f.fileno())
        temp.chmod(0o600)
        os.replace(temp, dest)
        self.records.append(dict(name=name, face=face, body=body, created=created))
        return len(self.records) - 1

    def bind(self, key, xy, stamp, index, provisional):
        self.bindings[key] = dict(
            name=self.records[index]['name'], xy=tuple(xy), stamp=stamp, provisional=provisional
        )

    def bound_elsewhere(self, index, key, stamp):
        name = self.records[index]['name']
        return any(
            k != key and b['name'] == name and 0 <= stamp - b['stamp'] < 0.7
            for k, b in self.bindings.items()
        )

    def body_candidate(self, body, face=None):
        body = normalized(body, 768)
        face = self.optional_face(face)
        now = time.time()
        scores = sorted(
            (
                (float(body @ r['body']), i)
                for i, r in enumerate(self.records)
                if 0 <= now - r.get('created', now) < 7200
            ),
            reverse=True,
        )
        if not scores:
            return dict(index=None, reason='NO_RECENT_BODY_RECORD')
        score, index = scores[0]
        runner = scores[1][0] if len(scores) > 1 else -1.0
        report = dict(
            index=None,
            body_cosine=score,
            runner_up=runner,
            margin=score - runner,
            reason='BODY_MATCH_BELOW_THRESHOLD',
        )
        if score < self.body_revisit_threshold or score - runner < self.body_revisit_margin:
            return report
        other = self.records[index]['face']
        if face is not None and other is not None:
            report['face_cosine'] = float(face @ other)
            report['face_supports_body'] = report['face_cosine'] >= self.face_threshold
        report.update(index=index, reason='PROVISIONAL_BODY_MATCH')
        return report

    @staticmethod
    def optional_face(face):
        if face is None:
            return None
        try:
            return normalized(face, 128)
        except (ValueError, TypeError):
            return None

    def recognition_candidate(self, body, face=None):
        """Body first. Separate cosine scales; never take max(face, body)."""
        body = normalized(body, 768)
        face = self.optional_face(face)
        report = self.body_candidate(body, face)
        if report['index'] is not None:
            return report
        if face is None:
            return report
        # A face may help only when the SAME gallery record also has sufficient
        # body similarity. A strong body winner above is never replaced by face.
        scores = sorted(
            (
                (float(face @ r['face']), float(body @ r['body']), i)
                for i, r in enumerate(self.records)
                if r['face'] is not None
            ),
            reverse=True,
        )
        if not scores:
            return report
        f, b, index = scores[0]
        runner = scores[1][0] if len(scores) > 1 else -1.0
        if f >= self.face_threshold and b >= self.body_threshold and f - runner >= self.margin:
            return dict(
                index=index,
                reason='FACE_ASSISTED_BODY_MATCH',
                body_cosine=b,
                face_cosine=f,
                face_runner_up=runner,
                face_margin=f - runner,
            )
        return report

    def revisit(self, key, xy, stamp, body, face=None):
        # Three distinct, temporally consistent observations, never one score.
        report = self.recognition_candidate(body, face)
        index = report['index']
        if index is None:
            self.probes.pop(key, None)
            return dict(report, confirmed=False)
        name = self.records[index]['name']
        if self.bound_elsewhere(index, key, stamp):
            self.probes.pop(key, None)
            return dict(report, confirmed=False, reason='RECORD_ALREADY_VISIBLE_ON_OTHER_TRACK')
        old = self.probes.get(key)
        if old and stamp <= old['stamp']:
            return dict(report, confirmed=False)
        if (
            not old
            or old['index'] != index
            or stamp - old['stamp'] > 2.5
            or math.dist(xy, old['xy']) > 0.3 + 2.5 * (stamp - old['stamp'])
        ):
            old = dict(index=index, count=0, first=stamp, stamp=stamp, xy=tuple(xy))
        old.update(count=old['count'] + 1, stamp=stamp, xy=tuple(xy))
        self.probes[key] = old
        confirmed = old['count'] >= 3 and stamp - old['first'] >= 0.4
        if confirmed:
            self.bind(key, xy, stamp, index, report['reason'] != 'FACE_ASSISTED_BODY_MATCH')
            self.probes.pop(key, None)
        return dict(
            report,
            confirmed=confirmed,
            observations=old['count'],
            person=name,
            identity_verified=False,
        )

    def commit_body(self, key, xy, stamp, body_samples, metadata):
        return self.commit(key, xy, stamp, [], body_samples, metadata)


def capture_ready(follow, linear, angular, odom_age, person_speed):
    if follow is None:
        return False
    return (
        follow['mode'] == 'HOLDING_DISTANCE'
        and abs(follow['yaw_error']) <= 0.15
        and stopped(linear, angular, odom_age)
        and person_speed < 0.25
    )


def roam_points(soft, margin=0.8):
    x0, x1, y0, y1 = soft
    if x1 - x0 <= 2 * margin or y1 - y0 <= 2 * margin:
        raise ValueError('Soft region too small')
    return [
        (x0 + margin, y0 + margin),
        (x1 - margin, y0 + margin),
        (x1 - margin, y1 - margin),
        (x0 + margin, y1 - margin),
        ((x0 + x1) / 2, (y0 + y1) / 2),
    ]


def next_roam(pose, points, last_used, now):
    choices = [(i, p) for i, p in enumerate(points) if math.dist(pose[:2], p) > 0.65]
    if not choices:
        return None
    # Prefer least recently visited regions, then nearer regions for ties.
    i, p = min(choices, key=lambda v: (last_used.get(v[0], -math.inf), math.dist(pose[:2], v[1])))
    last_used[i] = now
    return p
