"""Name-only enrollment policies and transactional persistence. No ROS/audio imports."""

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
import unicodedata
import uuid
from difflib import SequenceMatcher


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as out:
            json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def read_json(path, default):
    path = Path(path)
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else copy.deepcopy(default)


def clean_name(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or len(value) > 80
        or any(ord(c) < 32 for c in value)
    ):
        raise ValueError('Name must be 1–80 printable characters')
    return value.strip()


def name_key(value):
    value = ''.join(
        c for c in unicodedata.normalize('NFKD', value.casefold()) if not unicodedata.combining(c)
    )
    words = re.findall(r'[^\W_]+', value, re.UNICODE)
    return ' '.join(w for w in words if w not in ('dr', 'doctor', 'prof', 'professor'))


LETTERS = dict(
    zip(
        (
            'alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar '
            'papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu'
        ).split(),
        'abcdefghijklmnopqrstuvwxyz',
    )
)
LETTERS.update(juliett='j', whisky='w')


def spelling(value):
    words = re.findall(r'[a-z]+', value.casefold())
    # Explicit spelling mode only: never infer a name from arbitrary sentences.
    if not words or any(len(w) != 1 and w not in LETTERS for w in words):
        return ''
    return ''.join(LETTERS.get(w, w) for w in words)


def confirmation(value):
    s = ' '.join(re.findall(r'[a-z]+', value.casefold()))
    if s in (
        'yes',
        'yes correct',
        'yes that is correct',
        'that is correct',
        'correct',
        'yes save',
        'save',
    ):
        return True
    if s in ('no', 'no incorrect', 'incorrect', 'no that is wrong', 'wrong', 'cancel'):
        return False
    return None  # Silence, negated yes, and long ambiguous responses never confirm.


def rank_names(spoken, people, spelled=False):
    query = spelling(spoken) if spelled else name_key(spoken)
    if not spelled:
        for prefix in ('my name is ', 'i am ', 'this is '):
            if query.startswith(prefix):
                query = query[len(prefix) :]
    if not query or len(query.replace(' ', '')) < 3:
        return []
    out = []
    for p in people:
        variants = [name_key(v) for v in [p['name']] + p.get('aliases', [])]
        if spelled:
            variants = [v.replace(' ', '') for v in variants]
        score = max(SequenceMatcher(None, query, v).ratio() for v in variants)
        out.append(dict(id=p['id'], name=p['name'], score=score))
    return sorted(out, key=lambda p: (-p['score'], p['id']))


def propose_name(spoken, people, spelled=False):
    rows = rank_names(spoken, people, spelled)
    # Whisper may render spelled letters as a joined proper name. This still
    # only proposes a roster candidate and always requires explicit confirmation.
    if not rows and spelled and 1 <= len(name_key(spoken).split()) <= 4:
        rows = rank_names(spoken, people, False)
    if not rows or rows[0]['score'] < 0.58:
        return None, 'NO_CLOSE_NAME'
    if len(rows) > 1 and rows[0]['score'] - rows[1]['score'] < 0.08:
        return None, 'AMBIGUOUS_NAME'
    return rows[0], 'PROPOSE_ONLY_REQUIRE_CONFIRMATION'


class Roster:
    def __init__(self, root):
        self.root = Path(root)
        self.directory = self.root / 'data/visitor_assistant'
        self.names_path = self.directory / 'supervisor_names.json'
        self.bindings_path = self.directory / 'supervisor_enrollments.json'
        self.session_path = self.directory / 'supervisor_presence.json'
        self.reload()

    def reload(self):
        self.names = read_json(self.names_path, dict(schema=1, people=[]))
        self.bindings = read_json(self.bindings_path, dict(schema=1, people={}))
        self.session = read_json(self.session_path, dict(schema=1, run=None, people={}))
        for d in (self.names, self.bindings, self.session):
            if d.get('schema') != 1:
                raise ValueError('Unsupported supervisor file schema')
        ids = set()
        for p in self.names['people']:
            self.validate_id(p['id'])
            clean_name(p['name'])
            if p['id'] in ids:
                raise ValueError('Duplicate name-roster ID')
            if set(p) - {'id', 'name', 'aliases'}:
                raise ValueError(
                    'Names roster contains unsupported fields (expertise belongs in KB)'
                )
            for a in p.get('aliases', []):
                clean_name(a)
            ids.add(p['id'])

    @staticmethod
    def validate_id(key):
        if not isinstance(key, str) or not re.fullmatch(r'[a-z][a-z0-9_-]{0,39}', key):
            raise ValueError('ID: lowercase letter, then letters/digits/_/-, up to 40 characters')

    def add(self, key, name, aliases=()):
        self.validate_id(key)
        name = clean_name(name)
        aliases = list(dict.fromkeys(clean_name(a) for a in aliases))
        if len(aliases) > 12:
            raise ValueError('At most 12 aliases')
        data = copy.deepcopy(self.names)
        old = next((p for p in data['people'] if p['id'] == key), None)
        if old and old['name'] != name and key in self.bindings['people']:
            raise ValueError(
                'Bound name cannot be silently renamed; use a new ID or review the saved association'
            )
        if any(p['id'] != key and name_key(p['name']) == name_key(name) for p in data['people']):
            raise ValueError('That canonical name already has another ID')
        value = dict(id=key, name=name, aliases=aliases)
        if old:
            data['people'][data['people'].index(old)] = value
        else:
            data['people'].append(value)
        atomic_json(self.names_path, data)
        self.names = data
        return value

    def require(self, key):
        self.validate_id(key)
        p = next((p for p in self.names['people'] if p['id'] == key), None)
        if p is None:
            raise ValueError('Unknown supervisor ID: ' + key)
        return p

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.names, sort_keys=True).encode()).hexdigest()

    def owner(self, person, model):
        return next(
            (
                key
                for key, b in self.bindings['people'].items()
                if b['person'] == person and b['model_key'] == model
            ),
            None,
        )

    def start_session(self, run):
        if self.session.get('run') != run:
            self.session = dict(schema=1, run=run, session_id=uuid.uuid4().hex, people={})
            atomic_json(self.session_path, self.session)

    def snapshot(self, book, run):
        records = {p['name']: p for p in book.records}
        out = []
        for p in self.names['people']:
            b = self.bindings['people'].get(p['id'], {})
            presence = (
                self.session.get('people', {}).get(p['id'], {})
                if self.session.get('run') == run
                else {}
            )
            person = b.get('person')
            reason = 'READY'
            if not b:
                reason = 'NOT_ENROLLED'
            elif b.get('model_key') != book.model_key:
                reason = 'MODEL_CHANGED'
            elif person not in records:
                reason = 'GALLERY_MISSING'
            # Saved supervisor templates do not expire; availability is session-local.
            available = presence.get('state', 'unknown')
            if not 0 <= time.time() - presence.get('confirmed_unix_s', 0) < 7200:
                available = 'unknown'
            out.append(
                dict(
                    p,
                    person=person,
                    binding_status=reason,
                    availability=available,
                    eligible=reason == 'READY' and available == 'available',
                    expertise_source='KNOWLEDGE_BASE',
                    identity_verified=False,
                )
            )
        return out


class CaptureInterrupted(RuntimeError):
    pass


class Continuity:
    """One participant throughout all poses. Not facial identity authentication."""

    def __init__(self):
        self.target = None
        self.last_seen = None
        self.failed = None
        self.last_stamp = 0

    def update(self, people, stamp, now):
        if self.failed:
            return
        if stamp <= self.last_stamp:
            return
        self.last_stamp = stamp
        if self.target is None:
            return
        if len(people) > 1:
            self.failed = 'SECOND_PERSON_ENTERED'
        elif len(people) == 1 and people[0] != self.target:
            self.failed = 'TRACK_CHANGED_RESTART_NAME_CONFIRMATION'
        elif people:
            self.last_seen = now
        elif self.last_seen is not None and now - self.last_seen > 1.0:
            self.failed = 'PERSON_LEFT_VIEW'

    def lock(self, target, now):
        self.target = target
        self.last_seen = now

    def check(self, now):
        if self.target is not None and self.last_seen is not None and now - self.last_seen > 1.0:
            self.failed = 'PERSON_OR_OBJECT_STREAM_LOST'
        if self.failed:
            raise CaptureInterrupted(self.failed)


def make_pose(samples, book, label):
    from people_core import normalized, aggregate

    unique = {s['image_stamp_ns'] for s in samples}
    if len(samples) < 3 or len(unique) != len(samples):
        raise ValueError('Three distinct RGB captures required')
    if (max(unique) - min(unique)) * 1e-9 < 0.4:
        raise ValueError('Capture span too short')
    bodies = [normalized(s['body'], book.body_dim) for s in samples]
    body = aggregate(bodies)
    if min(float(v @ body) for v in bodies) < book.policy['burst_body_min']:
        raise ValueError('Unstable body pose; hold still')
    faces = []
    stamps = set()
    for s in samples:
        f = book.optional_face(s.get('face'))
        stamp = s.get('face_stamp_s')
        if (
            f is not None
            and isinstance(stamp, (float, int))
            and math.isfinite(stamp)
            and stamp not in stamps
        ):
            faces.append(f)
            stamps.add(stamp)
    face = None
    if len(faces) >= 3:
        candidate = aggregate(faces)
        if min(float(v @ candidate) for v in faces) >= book.policy['burst_face_min']:
            face = candidate
    return dict(
        label=label,
        body=body,
        face=face,
        samples=samples,
        body_samples=len(bodies),
        face_samples=len(faces) if face is not None else 0,
        orientation_verified=False,
    )


def association(book, roster, key, poses):
    """Keep per-pose vectors separate; never average opposite poses together."""
    roster.require(key)
    if not poses:
        raise ValueError('No pose captures supplied')
    if len(poses) >= 4 and poses[-1]['label'] == 'front_check':
        front, last = poses[0], poses[-1]
        same_body = float(front['body'] @ last['body']) >= book.policy['burst_body_min']
        same_face = (
            front['face'] is not None
            and last['face'] is not None
            and float(front['face'] @ last['face']) >= book.policy['face_match']
        )
        if not same_body and not same_face:
            raise ValueError(
                'Final front view does not agree with initial capture; repeat registration'
            )
    reports = [book.recognition_candidate(p['body'], p['face']) for p in poses]
    matches = {book.records[r['index']]['name'] for r in reports if r.get('index') is not None}
    old = roster.bindings['people'].get(key, {})
    bound = old.get('person') if old.get('model_key') == book.model_key else None
    if bound and not any(r['name'] == bound for r in book.records):
        raise ValueError('Previously bound gallery file is missing')
    for person in matches:
        owner = roster.owner(person, book.model_key)
        if owner is not None and owner != key:
            raise ValueError('Capture matches another supervisor: ' + owner)
    if len(matches) > 1 or (bound and matches - {bound}):
        raise ValueError('Different poses match different gallery records; no records merged')
    person = bound or next(iter(matches), None)
    if person is None and any(r.get('ambiguous') for r in reports):
        raise ValueError(
            'Ambiguous existing gallery match; no duplicate created. Inspect saved identities or retry a clearer capture.'
        )
    return dict(person=person, reports=reports)


class FileTransaction:
    """Recoverable multi-file write. A new enrollment refuses an unfinished txn."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.pending = self.root / 'data/visitor_assistant/enrollment_pending.json'
        if self.pending.exists():
            raise RuntimeError(
                'Interrupted save found. Run supervisors.py recover before enrollment.'
            )

    def begin(self, paths):
        directory = self.pending.parent / 'enrollment_backups' / uuid.uuid4().hex
        directory.mkdir(parents=True, mode=0o700)
        entries = []
        for i, value in enumerate(paths):
            path = Path(value).resolve()
            path.relative_to(self.root)
            backup = directory / str(i)
            exists = path.exists()
            if exists:
                shutil.copyfile(path, backup)
                backup.chmod(0o600)
            entries.append(dict(path=str(path), backup=str(backup), existed=exists))
        atomic_json(self.pending, dict(schema=1, root=str(self.root), entries=entries))

    def finish(self):
        self.pending.unlink()

    @staticmethod
    def recover(root):
        root = Path(root).resolve()
        pending = root / 'data/visitor_assistant/enrollment_pending.json'
        if not pending.exists():
            return False
        data = json.loads(pending.read_text())
        if data.get('root') != str(root) or data.get('schema') != 1:
            raise RuntimeError('Invalid pending transaction')
        for e in data['entries']:
            p = Path(e['path']).resolve()
            p.relative_to(root / 'data')
            b = Path(e['backup']).resolve()
            b.relative_to(pending.parent / 'enrollment_backups')
            if e['existed']:
                fd, tmp = tempfile.mkstemp(dir=p.parent)
                with os.fdopen(fd, 'wb') as out:
                    out.write(b.read_bytes())
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(tmp, p)
            else:
                p.unlink(missing_ok=True)
        pending.unlink()
        return True


def commit(book, roster, key, poses, run, roster_fingerprint, confirmed):
    if confirmed is not True:
        raise ValueError('Explicit final confirmation required')
    roster.reload()
    if roster.fingerprint() != roster_fingerprint:
        raise ValueError('Name roster changed; repeat confirmation')
    selection = association(book, roster, key, poses)
    person = selection['person']
    new = person is None
    if new:
        n = 1
        while (book.directory / ('person_%04d.npz' % n)).exists():
            n += 1
        person = 'person_%04d' % n
    destination = book.directory / (person + '.npz')
    labels_path = book.directory / 'labels.json'
    txn = FileTransaction(roster.root)
    txn.begin([destination, labels_path, roster.bindings_path, roster.session_path])
    old_records = copy.deepcopy(book.records)
    try:
        front = poses[0]
        created = time.time()
        face = next((p['face'] for p in poses if p['face'] is not None), None)
        metadata = dict(
            source='GUIDED_SUPERVISOR_ENROLLMENT_V1',
            name_confirmed=True,
            supervisor_id=key,
            name=roster.require(key)['name'],
            poses=[
                dict(
                    label=p['label'],
                    body_samples=p['body_samples'],
                    face_samples=p['face_samples'],
                    orientation_verified=False,
                )
                for p in poses
            ],
        )
        if new:
            book.records.append(
                dict(
                    name=person,
                    body=front['body'],
                    face=face,
                    created=created,
                    body_views=[front['body']],
                    face_views=[],
                    metadata=dict(enrollment_source=metadata['source']),
                )
            )
            index = len(book.records) - 1
        else:
            index = next(i for i, r in enumerate(book.records) if r['name'] == person)
        record = book.records[index]
        # Explicit, finally confirmed recapture REPLACES both template banks.
        # Never retain an old face silently when this capture is body-only.
        record['body'] = front['body'].copy()
        record['face'] = None if face is None else face.copy()
        record['body_views'] = book.add_views([], [p['body'] for p in poses])
        record['face_views'] = book.add_views(
            [], [p['face'] for p in poses if p['face'] is not None]
        )
        record['metadata'].pop('last_pose_learning', None)
        metadata.update(retention='UNTIL_EXPLICIT_RECAPTURE', template_update='REPLACE')
        record['created'] = created
        record['metadata']['supervisor_enrollment'] = metadata
        book.persist(index)
        labels = read_json(labels_path, dict(schema=1, people={}))
        # Existing PeopleDirectory reads arbitrary role labels. Empty expertise
        # is only its wire field; no expertise facts are stored here.
        labels['people'][person] = dict(
            role='supervisor', name=roster.require(key)['name'], expertise=''
        )
        atomic_json(labels_path, labels)
        bindings = copy.deepcopy(roster.bindings)
        bindings['people'][key] = dict(
            person=person,
            model_key=book.model_key,
            name=roster.require(key)['name'],
            associated_unix_s=created,
            source=metadata['source'],
        )
        atomic_json(roster.bindings_path, bindings)
        session = copy.deepcopy(roster.session)
        if session.get('run') != run:
            session = dict(schema=1, run=run, session_id=uuid.uuid4().hex, people={})
        session['people'][key] = dict(state='available', confirmed_unix_s=created)
        atomic_json(roster.session_path, session)
        txn.finish()
        roster.reload()
    except BaseException:
        FileTransaction.recover(roster.root)
        book.records = old_records
        roster.reload()
        raise
    return dict(
        id=key,
        name=roster.require(key)['name'],
        person=person,
        new_record=new,
        body_views=len(record['body_views']),
        face_views=len(record['face_views']),
        template_update='CREATED' if new else 'REPLACED',
        retention='UNTIL_EXPLICIT_RECAPTURE',
    )
