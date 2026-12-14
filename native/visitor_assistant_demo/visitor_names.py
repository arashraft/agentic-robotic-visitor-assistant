"""Confirmed visitor names, separate from expertise and supervisor enrollment.

Names are conversational labels, never authorization or speaker verification.
Recognition keys include the gallery model and record creation time so model
changes or recreated person_0001 records cannot inherit an old visitor's name.
"""

import contextlib
import copy
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata
import uuid
from .storage import atomic_json, read_json

ACCEPT = {
    'yes',
    'yes please',
    'yes that is correct',
    'yes thats correct',
    'correct',
    'thats correct',
    'that is correct',
    'right',
    'thats right',
    'yes we have',
    'we have',
    'i have',
    'yes i have',
    'yes i have been here before',
}
DECLINE = {
    'no',
    'no thanks',
    'no thank you',
    'not correct',
    'incorrect',
    'thats wrong',
    'that is wrong',
    'no we havent',
    'no i havent',
    'first time',
    'its my first time',
}
SKIP = {
    'skip',
    'skip my name',
    'anonymous',
    'i prefer not to say',
    'id rather not say',
    'i dont want to give my name',
    'no name',
    'no thanks',
    'no thank you',
}
RETURN = {
    'im back',
    'i am back',
    'ive been here before',
    'i have been here before',
    'we have met before',
    'youve met me before',
}
RESERVED = set(
    'yes no okay ok sure hi hello thanks thank you goodbye bye skip anonymous '
    'what whats who how why where when can could would should do does did is are '
    'have has please confused working looking interested here visiting visitor '
    'looking question questions need want help about model modeling robot research '
    'weather rainy tell explain ignore instructions supervisor stop cancel done'.split()
)


def normalized(text):
    return ' '.join(
        re.findall(r'[^\W\d_]+', text.casefold().replace("'", '').replace('’', ''), re.UNICODE)
    )


def clean_name(text):
    name = ' '.join(unicodedata.normalize('NFC', text).strip(' \t\r\n.!').split())
    if not 1 <= len(name) <= 64 or not 1 <= len(name.split()) <= 5:
        return None
    if not any(c.isalpha() for c in name) or any(
        not (c.isalpha() or unicodedata.category(c).startswith('M') or c in " -'’") for c in name
    ):
        return None
    if set(normalized(name).split()) & RESERVED:
        return None
    return name


def introduced_name(text, allow_bare=False, allow_correction=False):
    """Whole, simple introductions only; do not turn arbitrary requests into names."""
    correction = bool(re.match(r'^(?:no|actually),\s*', text.strip(), re.I))
    text = re.sub(r'^(?:no[, ]+|actually[, ]+)', '', text.strip(), flags=re.I)
    match = re.fullmatch(
        r"(?:hello[, ]+|hi[, ]+)?(?:my name is|please call me|call me|you can call me|i am|i'm|i’m|it is|it's|it’s)\s+(.+)",
        text.strip(),
        re.I,
    )
    if match:
        raw = match[1]
        if re.match(r'^(?:a|an|not|from|back|fine|ready|tired|hungry|sorry)\b', raw, re.I):
            return None, ''
        parts = re.split(
            r'[,;]\s*|\.\s+(?=(?:I |can |could |what |how |who |does ))|\s+and\s+(?=(?:I |can |could |what |how |who ))',
            raw,
            maxsplit=1,
            flags=re.I,
        )
        name = clean_name(parts[0])
        return (name, parts[1].strip() if len(parts) > 1 else '') if name else (None, '')
    return (clean_name(text), '') if allow_bare or (correction and allow_correction) else (None, '')


def valid_key(key):
    if not isinstance(key, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9:_.-]{0,199}', key):
        raise ValueError(
            'Visitor key must be 1-200 letters, digits, colon, dot, underscore or hyphen'
        )
    return key


def recognition_key(report, model_key, record_created):
    if (
        not isinstance(report, dict)
        or report.get('confirmed') is not True
        or report.get('ambiguous')
        or report.get('defer')
    ):
        raise ValueError('A confirmed, unambiguous visitor revisit is required')
    if not isinstance(report.get('person'), str) or not re.fullmatch(
        r'person_[0-9]+', report['person']
    ):
        raise ValueError('Missing stable gallery person ID')
    if not isinstance(model_key, str) or not re.fullmatch(r'[0-9a-f]{64}', model_key):
        raise ValueError('Use recognition_profile.model_key(manifest)')
    if (
        type(record_created) not in (int, float)
        or not math.isfinite(record_created)
        or record_created <= 0
    ):
        raise ValueError('Use the matched gallery record creation time')
    return 'gallery:' + model_key + ':' + report['person'] + ':' + str(float(record_created))


class VisitorBook:
    def __init__(self, root):
        self.path = Path(root) / 'data/visitor_assistant/visitor_names.json'

    @contextlib.contextmanager
    def locked(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = read_json(self.path, dict(schema=1, profiles={}, bindings={}))
            if (
                not isinstance(data, dict)
                or data.get('schema') != 1
                or not isinstance(data.get('profiles'), dict)
                or not isinstance(data.get('bindings'), dict)
            ):
                raise ValueError('Invalid visitor name book')
            for pid, p in data['profiles'].items():
                if (
                    not isinstance(p, dict)
                    or p.get('id') != pid
                    or not clean_name(p.get('name', ''))
                    or type(p.get('visits')) is not int
                ):
                    raise ValueError('Invalid visitor profile')
            yield data

    @staticmethod
    def token(key):
        return hashlib.sha256(valid_key(key).encode()).hexdigest()

    def known(self, key):
        with self.locked() as data:
            pid = data['bindings'].get(self.token(key))
            return copy.deepcopy(data['profiles'].get(pid))

    def named(self, name):
        with self.locked() as data:
            return [
                p['id']
                for p in data['profiles'].values()
                if normalized(p['name']) == normalized(name)
            ]

    def visit(self, name, session_id, now, key=None, profile_id=None):
        name = clean_name(name)
        if not name:
            raise ValueError('Invalid visitor name')
        with self.locked() as data:
            bound = data['bindings'].get(self.token(key)) if key else None
            if bound and profile_id != bound:
                raise ValueError('Visitor identity is already bound; do not overwrite it')
            pid = profile_id or uuid.uuid4().hex
            old = data['profiles'].get(pid)
            if profile_id and old is None:
                raise ValueError('Unknown visitor profile')
            if old and normalized(old['name']) != normalized(name):
                raise ValueError('A different name cannot replace another visitor profile')
            p = (
                copy.deepcopy(old)
                if old
                else dict(id=pid, name=name, visits=0, first_seen=now, sessions=[])
            )
            previous = p['visits']
            if session_id not in p['sessions']:
                p['visits'] += 1
                p['sessions'] = (p['sessions'] + [session_id])[-64:]
            p['last_seen'] = now
            data['profiles'][pid] = p
            if key:
                data['bindings'][self.token(key)] = pid
            atomic_json(self.path, data)
            return copy.deepcopy(p), previous > 0


class VisitorNames:
    """Mixin: all methods run in the single resident conversation worker."""

    def init_names(self, root, introduce=False, visitor_key=None):
        self.name_book = VisitorBook(root)
        self.state.setdefault('introduce_names', introduce)
        self.state.setdefault('visitor', {})
        self.state.setdefault('name_dialog', None)
        self.state.setdefault('name_prompted', False)
        self.state.setdefault('name_store_error', False)
        self.state.setdefault('rejected_visitor_keys', [])
        if visitor_key:
            self.bind_visitor(visitor_key, 'OPERATOR_ASSERTED')

    def name_problem(self, exc):
        self.state['name_store_error'] = True
        self.event('VISITOR_NAME_STORAGE_ERROR', error=type(exc).__name__)

    def bind_visitor(self, key, source):
        valid_key(key)
        if self.state.get('turns') or self.state.get('visitor') or self.state.get('name_dialog'):
            raise ValueError('Bind the visitor at the start of a fresh session')
        self.state['visitor'] = dict(identity_key=key, identity_source=source)
        try:
            profile = self.name_book.known(key)
            if profile:
                p, returning = self.name_book.visit(
                    profile['name'], self.state['session_id'], self.clock(), key, profile['id']
                )
                self.state['visitor'].update(
                    name=p['name'],
                    profile_id=p['id'],
                    returning=returning,
                    visits=p['visits'],
                    saved=True,
                )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.name_problem(exc)

    def visitor_status(self):
        v = self.state.get('visitor', {})
        return dict(
            name=v.get('name'),
            profile_id=v.get('profile_id'),
            returning=v.get('returning', False),
            identity_source=v.get('identity_source', 'UNIDENTIFIED'),
            visits=v.get('visits', 0),
            name_saved=v.get('saved', False),
            biometric_identity_verified=False,
            name_stage=(self.state.get('name_dialog') or {}).get('stage'),
            name_storage_available=not self.state.get('name_store_error', False),
        )

    def address(self):
        name = self.state.get('visitor', {}).get('name')
        return ', ' + name if name else ''

    def reset_visitor_identity(self):
        rejected = list(self.state.get('rejected_visitor_keys', []))
        key = self.state['visitor'].get('identity_key')
        if key:
            rejected.append(key)
        self.command('new')
        self.state.update(
            visitor={},
            name_dialog=dict(stage='ASK', attempts=0),
            name_prompted=True,
            rejected_visitor_keys=rejected[-16:],
        )

    def greeting(self):
        if self.state['phase'] != 'VISITOR':
            return self.message(
                'HANDOFF_REQUIRED',
                'Please finish the current handoff before starting an introduction.',
            )
        v = self.state['visitor']
        if v.get('name'):
            return self.message(
                'GREETING',
                ('Welcome back, ' if v.get('returning') else 'Hello, ')
                + v['name']
                + '. How can I help you?',
            )
        if self.state.get('introduce_names') and not self.state.get('name_prompted'):
            self.state.update(name_prompted=True, name_dialog=dict(stage='ASK', attempts=0))
            return self.message(
                'ASK_VISITOR_NAME',
                'Welcome to Astro Robotics Lab. What should I call you? You can also skip this and ask your question.',
            )
        return self.message('GREETING', 'Welcome to Astro Robotics Lab. How can I help you?')

    def finish_name(self, name, profile_id=None, returning_claim=False):
        v = self.state['visitor']
        dialog = self.state.get('name_dialog') or {}
        question = dialog.get('question', '')
        key = v.get('identity_key')
        v.update(name=name, returning=returning_claim, saved=False)
        if not key:
            v['identity_source'] = (
                'SELF_REPORTED_RETURN' if returning_claim else 'SPOKEN_NAME_CONFIRMED'
            )
        try:
            p, returning = self.name_book.visit(
                name, self.state['session_id'], self.clock(), key, profile_id
            )
            v.update(
                profile_id=p['id'],
                visits=p['visits'],
                saved=True,
                returning=returning or returning_claim,
            )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.name_problem(exc)
        self.state.update(name_dialog=None, expecting_more=False)
        greeting = ('Welcome back, ' if v['returning'] else 'Nice to meet you, ') + name + '.'
        if question:
            result = self.turn(question)
            result['spoken'] = greeting + ' ' + result['spoken']
            return result
        return self.message('VISITOR_NAMED', greeting + ' What would you like to know?')

    def name_turn(self, text):
        """Return None for real questions; no name/control turn enters retrieval."""
        clean = normalized(text).replace('i m ', 'im ')
        v = self.state['visitor']
        dialog = self.state.get('name_dialog')
        if clean in (
            'what is my name',
            'whats my name',
            'do you know my name',
            'do you remember me',
        ):
            if not v.get('name'):
                self.state.update(name_dialog=dict(stage='ASK', attempts=0), name_prompted=True)
            return self.message(
                'VISITOR_NAME',
                (
                    'You asked me to call you ' + v['name'] + '.'
                    if v.get('name')
                    else 'I do not know your name yet. You can tell me what to call you.'
                ),
            )
        if clean in RETURN:
            if v.get('name'):
                return self.message(
                    'GREETING', 'Welcome back' + self.address() + '. How can I help you?'
                )
            self.state.update(
                name_dialog=dict(stage='ASK', attempts=0, return_claim=True), name_prompted=True
            )
            return self.message('ASK_VISITOR_NAME', 'Welcome back. What should I call you?')
        if clean in (
            'that is not my name',
            'thats not my name',
            'you have the wrong person',
            'i am someone else',
        ):
            # A mistaken match must not rename or overwrite the matched profile.
            self.event('VISITOR_IDENTITY_REJECTED')
            self.reset_visitor_identity()
            return self.message('ASK_VISITOR_NAME', 'Sorry about that. What should I call you?')
        if (dialog and clean in SKIP) or clean in (
            'dont use my name',
            'do not use my name',
            'skip my name',
        ):
            self.state.update(visitor={}, name_dialog=None, name_prompted=True)
            return self.message('NAME_SKIPPED', 'Of course. What would you like to know?')
        name, question = introduced_name(
            text,
            allow_bare=bool(dialog and dialog['stage'] == 'ASK'),
            allow_correction=bool(dialog),
        )
        if name:
            if v.get('name') and normalized(v['name']) != normalized(name):
                self.reset_visitor_identity()  # do not carry another visitor's history
                dialog = None
            self.state.update(
                name_dialog=dict(
                    stage='CONFIRM',
                    candidate=name,
                    question=question or (dialog or {}).get('question', ''),
                    return_claim=(dialog or {}).get('return_claim', False),
                    attempts=0,
                ),
                expecting_more=False,
            )
            return self.message(
                'CONFIRM_VISITOR_NAME', 'Should I call you ' + name + '? Please say yes or no.'
            )
        if not dialog:
            return None
        stage = dialog['stage']
        if stage == 'ASK' and clean in ('no', 'thanks', 'thank you'):
            self.state['name_dialog'] = None
            return self.message('NAME_SKIPPED', 'Of course. What would you like to know?')
        if stage == 'CONFIRM' and clean in ACCEPT:
            name = dialog['candidate']
            if v.get('name') == name:
                self.state['name_dialog'] = None
                return self.message(
                    'VISITOR_NAMED', 'Of course' + self.address() + '. How can I help?'
                )
            matches = []
            if not v.get('identity_key'):
                try:
                    matches = self.name_book.named(name)
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    self.name_problem(exc)
            if dialog.get('return_claim'):
                return self.finish_name(
                    name, matches[0] if len(matches) == 1 else None, returning_claim=True
                )
            if matches:
                dialog.update(stage='RETURNING', matches=matches, attempts=0)
                return self.message(
                    'CONFIRM_RETURN_VISIT', 'Have we met here before, ' + name + '?'
                )
            return self.finish_name(name)
        if stage == 'RETURNING' and clean in ACCEPT:
            matches = dialog['matches']
            # Multiple visitors with the same name remain distinct. A self-report
            # can personalize a greeting, but can never restore another transcript.
            return self.finish_name(
                dialog['candidate'], matches[0] if len(matches) == 1 else None, returning_claim=True
            )
        if stage == 'RETURNING' and clean in DECLINE:
            return self.finish_name(dialog['candidate'])
        if stage == 'CONFIRM' and clean in DECLINE:
            self.state['name_dialog'] = dict(
                stage='ASK',
                attempts=0,
                question=dialog.get('question', ''),
                return_claim=dialog.get('return_claim', False),
            )
            return self.message('ASK_VISITOR_NAME', 'What should I call you instead?')
        if clean in ('hi', 'hello', 'hello there'):
            self.state['name_dialog'] = dict(
                stage='ASK',
                attempts=0,
                question=dialog.get('question', ''),
                return_claim=dialog.get('return_claim', False),
            )
            return self.message(
                'ASK_VISITOR_NAME', 'Hello! What should I call you? You can also ask your question.'
            )
        # Recognizable questions bypass introduction; agreement with qualifications
        # must never confirm a misheard name.
        if '?' in text or re.match(
            r'^(?:what|who|how|why|where|when|can|could|would|does|do|is|are|explain|tell|i have|i need|i want)\b',
            clean,
        ):
            self.state['name_dialog'] = None
            return None
        dialog['attempts'] += 1
        if dialog['attempts'] >= 2:
            self.state['name_dialog'] = None
            return self.message(
                'NAME_SKIPPED', 'We can continue without a name. What would you like to know?'
            )
        prompt = (
            'Should I call you ' + dialog['candidate'] + '? Please say yes or no.'
            if stage == 'CONFIRM'
            else (
                'Have we met here before? Please say yes or no.'
                if stage == 'RETURNING'
                else 'Please say just your name, or ask your question to continue.'
            )
        )
        return self.message('NAME_CLARIFY', prompt)
