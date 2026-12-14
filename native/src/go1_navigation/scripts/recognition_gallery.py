"""Demo revisit suppression with separate model scores and bounded view banks.

An ambiguous existing-person score is NOT evidence of a new person. Defer
that observation without asserting identity or creating another gallery file.
Old records are never auto-merged. These decisions do not authorize access.
"""

import json
import math
import os
from pathlib import Path
import time
import numpy as np
from people_core import VisitBook, normalized, aggregate


class DeferredEnrollment(ValueError):
    pass


class RecognitionGallery(VisitBook):
    def __init__(self, directory, model_key, body_dim, face_dim, policy):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.model_key = model_key
        self.body_dim = body_dim
        self.face_dim = face_dim
        self.policy = policy
        self.records = []
        self.bindings = {}
        self.cooldowns = {}
        self.load_errors = []
        self.probes = {}
        self.face_threshold = policy['face_match']
        self.body_threshold = policy['face_body_min']
        self.body_revisit_threshold = policy['body_match']
        self.body_revisit_margin = policy['body_margin']
        self.margin = policy['face_margin']
        self.load()

    def optional_face(self, value):
        if value is None:
            return None
        try:
            return normalized(value, self.face_dim)
        except (ValueError, TypeError):
            return None

    def load(self):
        for path in sorted(self.directory.glob('person_*.npz')):
            try:
                with np.load(path, allow_pickle=False) as item:
                    meta = json.loads(str(item['metadata']))
                    if meta.get('schema') not in (2, 3) or meta.get('model_key') != self.model_key:
                        self.load_errors.append(path.name + ': incompatible model/schema')
                        continue
                    body = normalized(item['body'], self.body_dim)
                    face = normalized(item['face'], self.face_dim) if item['face'].size else None
                    bv = (
                        [normalized(v, self.body_dim) for v in item['body_views']]
                        if 'body_views' in item
                        else [body]
                    )
                    fv = (
                        [normalized(v, self.face_dim) for v in item['face_views']]
                        if 'face_views' in item
                        else ([face] if face is not None else [])
                    )
                    if not bv or len(bv) > 8 or len(fv) > 8:
                        raise ValueError('Invalid view bank')
                    created = float(meta['created_unix_s'])
                    if not math.isfinite(created):
                        raise ValueError('Invalid creation time')
                    self.records.append(
                        dict(
                            name=path.stem,
                            body=body,
                            face=face,
                            created=created,
                            body_views=bv,
                            face_views=fv,
                            metadata=meta,
                        )
                    )
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self.load_errors.append(path.name + ': ' + str(exc))

    @staticmethod
    def persistent_supervisor(record):
        # Existing guided enrollments already carry these confirmation fields.
        # No vector migration or timestamp rewrite is needed on install.
        enrollment = record.get('metadata', {}).get('supervisor_enrollment', {})
        return (
            isinstance(enrollment, dict)
            and enrollment.get('source') == 'GUIDED_SUPERVISOR_ENROLLMENT_V1'
            and enrollment.get('name_confirmed') is True
            and isinstance(enrollment.get('supervisor_id'), str)
            and bool(enrollment['supervisor_id'])
        )

    def scores(self, body, face):
        now = time.time()
        rows = []
        for i, r in enumerate(self.records):
            usable = self.persistent_supervisor(r) or 0 <= now - r['created'] < 7200
            b = max(float(body @ v) for v in r['body_views']) if usable else -1.0
            f = (
                max((float(face @ v) for v in r['face_views']), default=-1.0)
                if face is not None
                else -1.0
            )
            rows.append((b, f, i))
        return sorted(rows, reverse=True)

    def recognition_candidate(self, body, face=None):
        body = normalized(body, self.body_dim)
        face = self.optional_face(face)
        rows = self.scores(body, face)
        if not rows:
            return dict(index=None, reason='EMPTY_GALLERY', ambiguous=False)
        b, f, i = rows[0]
        runner = rows[1][0] if len(rows) > 1 else -1.0
        report = dict(
            index=None,
            reason='BELOW_MATCH_THRESHOLD',
            body_cosine=b,
            face_cosine=f,
            runner_up=runner,
            margin=b - runner,
            ambiguous=False,
            body_threshold=self.body_revisit_threshold,
            body_margin_required=self.body_revisit_margin,
        )
        if b >= self.body_revisit_threshold and b - runner >= self.body_revisit_margin:
            return dict(
                report,
                index=i,
                reason='PROVISIONAL_BODY_MATCH',
                face_supports_body=f >= self.face_threshold,
            )
        faces = sorted(
            ((f, b, i) for b, f, i in rows if f >= 0 and b >= self.body_threshold), reverse=True
        )
        if faces:
            f, b, i = faces[0]
            fr = faces[1][0] if len(faces) > 1 else -1.0
            if f >= self.face_threshold and f - fr >= self.margin:
                return dict(
                    report,
                    index=i,
                    reason='FACE_ASSISTED_BODY_MATCH',
                    body_cosine=b,
                    face_cosine=f,
                    face_margin=f - fr,
                )
        close = [
            i
            for b, f, i in rows
            if b >= self.policy['new_person_body_max']
            or (b >= self.body_threshold and f >= self.policy['new_person_face_max'])
        ]
        if close:
            report.update(
                reason='AMBIGUOUS_EXISTING_PERSON', ambiguous=True, candidates=sorted(close)
            )
        return report

    def body_candidate(self, body, face=None):
        return self.recognition_candidate(body, face)

    def revisit(self, key, xy, stamp, body, face=None, bind_on_confirm=True, defer_ambiguous=True):
        report = self.recognition_candidate(body, face)
        index = report['index']
        if index is None and not report.get('ambiguous'):
            self.probes.pop(key, None)
            return dict(report, confirmed=False, defer=False)
        if index is not None and self.bound_elsewhere(index, key, stamp):
            report = dict(
                report,
                index=None,
                ambiguous=True,
                candidates=[index],
                reason='RECORD_VISIBLE_ON_OTHER_TRACK',
            )
            index = None
        label = (
            ('match', index)
            if index is not None
            else ('ambiguous', tuple(report.get('candidates', [])))
        )
        old = self.probes.get(key)
        if old and stamp <= old['stamp']:
            return dict(report, confirmed=False, defer=False)
        if (
            not old
            or old['label'] != label
            or stamp - old['stamp'] > 2.5
            or math.dist(xy, old['xy']) > 0.3 + 2.5 * max(0.0, stamp - old['stamp'])
        ):
            old = dict(label=label, count=0, first=stamp, stamp=stamp, xy=tuple(xy))
        old.update(count=old['count'] + 1, stamp=stamp, xy=tuple(xy))
        self.probes[key] = old
        enough = old['count'] >= 3 and stamp - old['first'] >= 0.4
        if enough:
            self.probes.pop(key, None)
            if index is None and defer_ambiguous:
                self.defer(key, stamp, 60.0)
            elif index is not None and bind_on_confirm:
                self.bind(key, xy, stamp, index, report['reason'] != 'FACE_ASSISTED_BODY_MATCH')
        return dict(
            report,
            confirmed=enough and index is not None,
            defer=enough and index is None and defer_ambiguous,
            observations=old['count'],
            person=self.records[index]['name'] if index is not None else None,
            identity_verified=False,
        )

    def learn_earlier_views(self, person, memory, body_samples, face_samples, stamp, anchor_report):
        """Promote track-continuous earlier poses only after a stronger close match.

        Called after a stopped consistent capture. Recognition can use the
        permissive demo threshold; automatic template learning needs a clearer
        match to reduce identity drift. This never merges two saved people.
        """
        index = next((i for i, r in enumerate(self.records) if r['name'] == person), None)
        if index is None:
            raise ValueError('Unknown saved person')
        if self.persistent_supervisor(self.records[index]):
            return dict(
                person=person, added=0, reason='SUPERVISOR_TEMPLATES_LOCKED_USE_GUIDED_RECAPTURE'
            )
        report = anchor_report or {}
        body_clear = (
            report.get('body_cosine', -1) >= self.body_revisit_threshold + 0.05
            and report.get('margin', -1) >= self.body_revisit_margin + 0.02
        )
        face_clear = (
            report.get('reason') == 'FACE_ASSISTED_BODY_MATCH'
            and report.get('face_cosine', -1) >= self.face_threshold + 0.05
            and report.get('face_margin', -1) >= self.margin + 0.02
        )
        if report.get('index') != index or not (body_clear or face_clear):
            return dict(person=person, added=0, reason='MATCH_NOT_STRONG_ENOUGH_TO_LEARN')
        bodies, faces = memory.candidates(self, index, body_samples, face_samples, stamp)
        r = self.records[index]
        old_b = list(r['body_views'])
        old_f = list(r['face_views'])
        old_meta = dict(r['metadata'])
        accepted = [b for b in bodies if max(float(b @ v) for v in old_b) < 0.98]
        if not accepted:
            return dict(person=person, added=0, reason='NO_NEW_SUPPORTED_POSE')
        r['body_views'] = self.add_views(old_b.copy(), accepted)
        r['face_views'] = self.add_views(old_f.copy(), faces)
        r['metadata'] = dict(
            old_meta,
            last_pose_learning=dict(
                capture_stamp_s=stamp,
                episode=memory.epoch,
                track=memory.key,
                accepted=len(accepted),
                policy='CONTINUOUS_TRACK_AND_CLOSE_MATCH',
            ),
        )
        try:
            self.persist(index)
        except Exception:
            r.update(body_views=old_b, face_views=old_f, metadata=old_meta)
            raise
        return dict(
            person=person,
            added=len(accepted),
            body_views=len(r['body_views']),
            face_views=len(r['face_views']),
            reason='EARLIER_POSES_LEARNED',
            episode=memory.epoch,
        )

    @staticmethod
    def add_views(bank, values):
        for v in values:
            if not bank or max(float(v @ old) for old in bank) < 0.98:
                bank.append(v.copy())
        # Keep the original view plus the most recently verified different views.
        return bank[:1] + bank[-7:] if len(bank) > 8 else bank

    def persist(self, index):
        r = self.records[index]
        dest = self.directory / (r['name'] + '.npz')
        tmp = dest.with_suffix('.npz.tmp')
        meta = r['metadata']
        meta.update(
            schema=3,
            model_key=self.model_key,
            person=r['name'],
            created_unix_s=r['created'],
            body_dimension=self.body_dim,
            face_dimension=self.face_dim,
            identity_verified=False,
            enrollment='FACE_AND_BODY' if r['face'] is not None else 'BODY_ONLY_PROVISIONAL',
        )
        with tmp.open('wb') as out:
            np.savez_compressed(
                out,
                body=r['body'],
                face=r['face'] if r['face'] is not None else np.empty(0, np.float32),
                body_views=np.stack(r['body_views']),
                face_views=(
                    np.stack(r['face_views'])
                    if r['face_views']
                    else np.empty((0, self.face_dim), np.float32)
                ),
                metadata=json.dumps(meta),
            )
            out.flush()
            os.fsync(out.fileno())
        tmp.chmod(0o600)
        os.replace(tmp, dest)

    def save_record(self, face, body, stamp, xy, metadata):
        n = 1
        while (self.directory / ('person_%04d.npz' % n)).exists():
            n += 1
        r = dict(
            name='person_%04d' % n,
            body=body,
            face=face,
            created=time.time(),
            body_views=[body],
            face_views=[face] if face is not None else [],
            metadata=dict(capture_stamp_s=stamp, position=list(xy), metadata=metadata),
        )
        self.records.append(r)
        try:
            self.persist(len(self.records) - 1)
        except Exception:
            self.records.pop()
            raise
        return len(self.records) - 1

    def commit(self, key, xy, stamp, face_samples, body_samples, metadata):
        if len(body_samples) < 3:
            raise ValueError('Three distinct body captures required')
        bv = [normalized(v, self.body_dim) for v in body_samples]
        body = aggregate(bv)
        if min(float(v @ body) for v in bv) < self.policy['burst_body_min']:
            raise ValueError('Inconsistent body capture burst')
        fv = []
        face = None
        face_reason = 'INSUFFICIENT_FACE_SAMPLES'
        if len(face_samples) >= 3:
            try:
                fv = [normalized(v, self.face_dim) for v in face_samples]
                candidate = aggregate(fv)
                if min(float(v @ candidate) for v in fv) >= self.policy['burst_face_min']:
                    face = candidate
                    face_reason = 'FACE_BURST_ACCEPTED'
                else:
                    fv = []
                    face_reason = 'INCONSISTENT_FACE_BURST'
            except (ValueError, TypeError):
                fv = []
                face_reason = 'INVALID_FACE_BURST'
        report = self.recognition_candidate(body, face)
        index = report['index']
        new = index is None
        if (new and report.get('ambiguous')) or (
            not new and self.bound_elsewhere(index, key, stamp)
        ):
            self.defer(key, stamp, 60.0)
            raise DeferredEnrollment(
                'ENROLLMENT_DEFERRED_POSSIBLE_EXISTING_PERSON: ' + json.dumps(report)
            )
        if new:
            index = self.save_record(face, body, stamp, xy, metadata)
        r = self.records[index]
        # Only a stopped, internally consistent enrollment burst expands a bank;
        # low-resolution moving probes never rewrite saved appearance templates.
        if not self.persistent_supervisor(r):
            r['body_views'] = self.add_views(r['body_views'], [body] + bv)
            if face is not None:
                r['face_views'] = self.add_views(r['face_views'], [face] + fv)
                if r['face'] is None:
                    r['face'] = face
            self.persist(index)
        self.bind(key, xy, stamp, index, face is None)
        return dict(
            person=r['name'],
            new_record=new,
            count=len(self.records),
            enrollment='FACE_AND_BODY' if r['face'] is not None else 'BODY_ONLY_PROVISIONAL',
            face_reason=face_reason,
            body_views=len(r['body_views']),
            face_views=len(r['face_views']),
            identity_verified=False,
            match=report,
        )
