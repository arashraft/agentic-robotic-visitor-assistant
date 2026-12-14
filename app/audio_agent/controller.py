"""Durable audio handoff state. No microphone, model, ROS or robot commands here.

Only playback acknowledgement commits a proposed visitor turn or delivery to a
human. Operator role events bind people to the shared microphone explicitly.
"""

import copy
import json
import os
import time
import uuid
from pathlib import Path
from fast_agent import state


class Controller:
    def __init__(self, name, available, people, snapshot=None):
        self.people = people
        self.data = (
            copy.deepcopy(snapshot)
            if snapshot is not None
            else dict(
                version=1,
                session=state.new_session(name, available),
                phase='VISITOR',
                active_request=None,
                draft_reply='',
                outbox=None,
                paused=False,
                events=[],
            )
        )
        self.validate()

    @property
    def session(self):
        return self.data['session']

    @property
    def phase(self):
        return self.data['phase']

    @property
    def outbox(self):
        return self.data['outbox']

    def validate(self):
        if self.data.get('version') != 1:
            raise ValueError('Unsupported audio session version')
        if self.phase not in (
            'VISITOR',
            'WAIT_SUPERVISOR',
            'STAFF_REPLY',
            'STAFF_CONFIRM',
            'WAIT_VISITOR',
            'WAIT_NEW',
        ):
            raise ValueError('Invalid audio phase')
        if self.data['active_request'] is not None:
            self.request()
        # A process restart cannot prove who is now at the microphone.
        # resume_role_check() is called by the CLI, not while normal transitions run.

    def event(self, event_name, **values):
        row = dict(event=event_name, time=time.time(), session=self.session['id'], **values)
        self.data['events'].append(row)
        self.data['events'] = self.data['events'][-100:]
        return row

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        name = self.session['id']
        if not name.isalnum():
            raise ValueError('Invalid session identifier')
        for target in (folder / (name + '.json'), folder / 'last_session.json'):
            tmp = target.with_suffix('.tmp')
            with tmp.open('w') as out:
                json.dump(self.data, out, ensure_ascii=False, indent=2)
                out.flush()
                os.fsync(out.fileno())
            os.replace(tmp, target)

    def request(self):
        rid = self.data['active_request']
        r = next((r for r in self.session['requests'] if r['id'] == rid), None)
        if r is None or r['person'] not in self.people:
            raise ValueError('No valid active supervisor request')
        return r

    def queue(self, text, kind, after, **values):
        if self.outbox:
            raise ValueError('Finish or cancel the saved audio first')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Empty speech')
        self.data['outbox'] = dict(
            id=uuid.uuid4().hex, text=text, remaining=text, kind=kind, after=after, **values
        )

    def greeting(self):
        name = self.session['name']
        self.queue(
            ('Hello, ' + name + '.' if name else 'Hello.') + ' How can I help you?',
            'GREETING',
            'VISITOR',
        )

    def accept_turn(self, result):
        if self.phase != 'VISITOR' or self.outbox:
            raise ValueError('Visitor input is not expected now')
        proposed = copy.deepcopy(result['session'])
        receipt = result.get('receipt')
        rid = receipt['id'] if receipt else None
        if rid:
            r = next((r for r in proposed['requests'] if r['id'] == rid), None)
            if not r or r['status'] != 'SUBMITTED' or r['person'] not in self.people:
                raise ValueError('Handoff receipt has no matching request')
        after = 'WAIT_SUPERVISOR' if rid else ('WAIT_NEW' if proposed['ended'] else 'VISITOR')
        self.queue(
            result['answer'], 'VISITOR_TURN', after, proposed_session=proposed, request_id=rid
        )
        self.event('VISITOR_TURN_PREPARED', handoff=result.get('handoff'), request_id=rid)

    def playback(self, result, outbox_id):
        """Ignore stale acknowledgements. Retry only the remaining completed-chunk suffix."""
        box = self.outbox
        if not box or box['id'] != outbox_id:
            return False
        if result.get('playback_ok') is not True:
            remaining = result.get('remaining_text')
            # The worker computes this using installed speech_chunks, not a char offset.
            if isinstance(remaining, str) and remaining.strip():
                box['remaining'] = remaining
            self.event(
                'PLAYBACK_PENDING',
                kind=box['kind'],
                error=result.get('error'),
                canceled=result.get('canceled', False),
            )
            return False
        if box['kind'] == 'VISITOR_TURN':
            self.data['session'] = box['proposed_session']
            self.data['active_request'] = box['request_id']
            if box['request_id']:
                self.event(
                    'SUPERVISOR_NEEDED',
                    request_id=box['request_id'],
                    person=self.request()['person'],
                    question=self.request()['question'],
                )
        elif box['kind'] == 'STAFF_QUESTION':
            self.request()['delivery_status'] = 'QUESTION_PLAYED_TO_SUPERVISOR'
            self.event('QUESTION_PLAYED_TO_SUPERVISOR', request_id=self.request()['id'])
        elif box['kind'] == 'VISITOR_REPLY':
            r = self.request()
            r.update(
                status='DELIVERED',
                delivery_status='REPLY_PLAYED_TO_VISITOR',
                delivered_at=time.time(),
                acoustic_verified=False,
            )
            message = box['text']
            self.session['history'].append(
                dict(user='[confirmed supervisor reply]', assistant=message, passages=[])
            )
            self.session['history'] = self.session['history'][-4:]
            self.session['context'] = dict(
                user=r['question'],
                query=r['question'],
                request_text=r['question'],
                related_requests=[],
                request_documents=r.get('documents', []),
                documents=r.get('documents', []),
                anchor_documents=r.get('documents', []),
                assistant=message,
                passages=[],
                source='CONFIRMED_HUMAN_SUPERVISOR_REPLY',
                request_id=r['id'],
            )
            self.session.update(ended=False, ended_by=None)
            self.event('REPLY_PLAYED_TO_VISITOR', request_id=r['id'])
            self.data['active_request'] = None
            self.data['draft_reply'] = ''
        self.data['phase'] = box['after']
        self.data['outbox'] = None
        self.event('AUDIO_DELIVERED', kind=box['kind'], acoustic_verified=False)
        if self.phase == 'WAIT_NEW':
            self.event('SEARCH_READY', movement_requested=False)
        return True

    def staff_arrived(self, person):
        if self.phase != 'WAIT_SUPERVISOR' or self.outbox:
            raise ValueError('Not waiting for a supervisor')
        r = self.request()
        if person != r['person']:
            raise ValueError('This question is for ' + r['name'] + ', not ' + person)
        if person not in self.session['available']:
            raise ValueError(r['name'] + ' is marked unavailable')
        r['speaker_identity'] = 'OPERATOR_ASSERTED'
        self.event(
            'SUPERVISOR_AT_MIC', request_id=r['id'], person=person, identity='OPERATOR_ASSERTED'
        )
        if self.data['draft_reply']:
            self.queue(self.readback(), 'STAFF_READBACK', 'STAFF_CONFIRM')
        else:
            self.queue(
                r['name']
                + ', a visitor asked: '
                + r['question']
                + ' What answer should I take back?',
                'STAFF_QUESTION',
                'STAFF_REPLY',
            )

    def readback(self):
        return (
            'I heard: '
            + self.data['draft_reply']
            + ' Is that the answer you want me to take back? Please confirm or give a correction.'
        )

    def staff_reply(self, text):
        if self.phase != 'STAFF_REPLY' or self.outbox:
            raise ValueError('Not recording a supervisor answer')
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Empty supervisor answer')
        self.data['draft_reply'] = text.strip()
        self.request()['delivery_status'] = 'REPLY_AWAITING_CONFIRMATION'
        self.event('STAFF_REPLY_CAPTURED', request_id=self.request()['id'], text=text)
        self.queue(self.readback(), 'STAFF_READBACK', 'STAFF_CONFIRM')

    def staff_confirmation(self, kind, utterance='', operator=False):
        if self.phase != 'STAFF_CONFIRM' or self.outbox:
            raise ValueError('No readback is awaiting approval')
        r = self.request()
        if kind == 'CONFIRM':
            r.update(
                reply=self.data['draft_reply'],
                status='RECEIVED',
                delivery_status='REPLY_CONFIRMED',
                confirmed_at=time.time(),
                confirmation=utterance,
                confirmation_source='OPERATOR' if operator else 'SPOKEN_SEMANTIC_INTERPRETATION',
            )
            self.event(
                'SUPERVISOR_REPLY_CONFIRMED',
                request_id=r['id'],
                person=r['person'],
                reply=r['reply'],
            )
            self.queue(
                'Thank you. I have saved your answer for the visitor.', 'STAFF_ACK', 'WAIT_VISITOR'
            )
        elif kind in ('REPLACE', 'APPEND') and utterance.strip():
            if len(self.data['draft_reply']) + len(utterance) > 4000:
                self.queue(
                    'That answer is too long for this test. Please give one shorter answer.',
                    'STAFF_RETRY',
                    'STAFF_REPLY',
                )
                return
            self.data['draft_reply'] = (
                self.data['draft_reply'] + ' ' if kind == 'APPEND' else ''
            ) + utterance.strip()
            self.queue(self.readback(), 'STAFF_READBACK', 'STAFF_CONFIRM')
        elif kind == 'CANCEL':
            self.cancel_handoff()
        else:
            self.queue(
                'I have not confirmed it. Please give the answer again, or use the confirm command after reviewing it.',
                'STAFF_RETRY',
                'STAFF_REPLY',
            )

    def visitor_arrived(self):
        if self.phase != 'WAIT_VISITOR' or self.outbox:
            raise ValueError('Not waiting for the visitor')
        r = self.request()
        if r.get('delivery_status') == 'REPLY_CONFIRMED':
            self.queue(r['name'] + ' said: ' + r['reply'], 'VISITOR_REPLY', 'VISITOR')
        elif r['status'] == 'CANCELED':
            self.data['active_request'] = None
            self.data['draft_reply'] = ''
            self.session.update(ended=False, ended_by=None)
            self.queue(
                'That consultation was canceled. What else would you like to ask?',
                'NOTICE',
                'VISITOR',
            )
        else:
            raise ValueError('No confirmed reply is ready')

    def cancel_handoff(self):
        if self.data['active_request'] is None:
            # Cancellation during an offer/submission announcement must prevent
            # that saved candidate from subsequently starting the handoff.
            proposed = self.outbox.get('proposed_session') if self.outbox else None
            source = proposed or self.session
            rid = (self.outbox.get('request_id') if self.outbox else None) or (
                source.get('pending') or {}
            ).get('id')
            incoming = next((r for r in source['requests'] if r['id'] == rid), None)
            if incoming is None:
                raise ValueError('No consultation to cancel')
            r = next((r for r in self.session['requests'] if r['id'] == rid), None)
            if r is None:
                r = copy.deepcopy(incoming)
                self.session['requests'].append(r)
            r.update(status='CANCELED', delivery_status='CANCELED')
            self.session['pending'] = None
            self.data['outbox'] = None
            self.event('CONSULTATION_CANCELED', request_id=rid)
            self.queue(
                'I have canceled that request. What else would you like to ask?',
                'NOTICE',
                'VISITOR',
            )
            return
        r = self.request()
        r.update(status='CANCELED', delivery_status='CANCELED')
        was_waiting = self.phase == 'WAIT_SUPERVISOR'
        self.data['outbox'] = None
        self.data['draft_reply'] = ''
        self.data['phase'] = 'VISITOR' if was_waiting else 'WAIT_VISITOR'
        self.event('CONSULTATION_CANCELED', request_id=r['id'])
        if was_waiting:
            self.data['active_request'] = None
            self.session.update(ended=False, ended_by=None)
            self.queue(
                'I have canceled that request. What else would you like to ask?',
                'NOTICE',
                'VISITOR',
            )

    def depart(self):
        self.data['outbox'] = None
        self.data['session'] = state.depart(self.session)
        # Keep confirmed replies and exact requests in the archived session.
        self.data['phase'] = 'WAIT_NEW'
        self.data['paused'] = True
        self.event('VISITOR_DEPARTED', movement_requested=False)
        self.event('SEARCH_READY', movement_requested=False)

    def resume_role_check(self):
        """After restart, never play staff/visitor content to an assumed audience."""
        self.data['paused'] = True
        confirmed = (
            self.data['active_request'] is not None
            and self.request().get('delivery_status') == 'REPLY_CONFIRMED'
        )
        if confirmed and self.phase != 'WAIT_NEW':
            self.data['outbox'] = None
            self.data['phase'] = 'WAIT_VISITOR'
        elif self.phase in ('STAFF_REPLY', 'STAFF_CONFIRM'):
            self.data['outbox'] = None
            self.data['phase'] = 'WAIT_SUPERVISOR'
        elif self.outbox and self.outbox['kind'] in (
            'STAFF_QUESTION',
            'STAFF_READBACK',
            'STAFF_RETRY',
        ):
            self.data['outbox'] = None
            self.data['phase'] = 'WAIT_SUPERVISOR'
        elif self.outbox and self.outbox['kind'] in ('STAFF_ACK', 'VISITOR_REPLY'):
            self.data['outbox'] = None
            self.data['phase'] = 'WAIT_VISITOR'
        self.event('SESSION_RESUMED', phase=self.phase, operator_role_check=True)

    def status(self):
        return dict(
            session=self.session['id'],
            phase=self.phase,
            paused=self.data['paused'],
            pending_audio=self.outbox['kind'] if self.outbox else None,
            active_request=self.data['active_request'],
            visitor=self.session['name'],
            available=self.session['available'],
            requests=[
                {k: r.get(k) for k in ('id', 'person', 'status', 'delivery_status')}
                for r in self.session['requests']
            ],
        )
