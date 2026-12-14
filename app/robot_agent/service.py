"""Physical identity + dialogue/audio controller. No motion calls here.

All operations are serialized. A proposed turn commits only after the mission
acknowledges completed playback with a NEW stopped, continuous gallery proof.
"""

import copy
import json
import time
from audio_agent.controller import Controller
from audio_agent.dialogue import classify_confirmation


class PhysicalError(ValueError):
    pass


class RobotController(Controller):
    def staff_arrived(self, person):
        if self.phase != 'WAIT_SUPERVISOR' or self.outbox:
            raise PhysicalError('Not waiting for a supervisor')
        r = self.request()
        if person != r['person'] or person not in self.session['available']:
            raise PhysicalError('Wrong or unavailable supervisor')
        r['speaker_identity'] = 'STOPPED_CONTINUOUS_GALLERY_TARGET'
        self.event(
            'SUPERVISOR_AT_MIC',
            request_id=r['id'],
            person=person,
            identity='STOPPED_CONTINUOUS_GALLERY_TARGET',
            acoustic_identity_verified=False,
        )
        if self.data['draft_reply']:
            self.queue(self.readback(), 'STAFF_READBACK', 'STAFF_CONFIRM')
        else:
            prefix = 'Solo test: now answer as ' if self.data.get('solo_test') else ''
            self.queue(
                prefix
                + r['name']
                + ', a visitor asked: '
                + r['question']
                + ' What answer should I take back?',
                'STAFF_QUESTION',
                'STAFF_REPLY',
            )


class Bridge:
    """Bind a dialogue controller to one visual identity and one physical consultation.

    c is the durable RobotController; physical is the visitor binding; selection
    is the enrolled supervisor. An outbox is proposed speech awaiting a receipt.
    """

    def __init__(self, engine, audio, book, validate_proof, folder, log=None, solo_name=None):
        self.engine = engine
        self.audio = audio
        self.book = book
        self.validate_proof = validate_proof
        self.folder = folder
        self.log = log or (lambda *a, **kw: None)
        self.c = None
        self.physical = None
        self.speaker_key = None
        self.rows = {}
        self.selection = None
        self.played = None
        self.name_stage = None
        self.proposed_name = None
        self.solo_name = solo_name

    def persist(self):
        if self.c:
            self.c.data['physical_binding'] = self.physical
            self.c.data['supervisor_binding'] = self.selection
            self.c.save(self.folder)

    def roster(self, rows):
        """Refresh eligible staff from enrollment bindings and this run's availability."""
        self.rows = {r['id']: r for r in rows if r.get('id') in self.engine.kb.people}
        if self.c:
            self.c.session['available'] = [
                p for p, r in self.rows.items() if r.get('eligible') is True
            ]

    def proof(self, proof, expected=None):
        """Validate freshness and, when supplied, equality to the expected identity key."""
        key = self.validate_proof(proof)
        if not key:
            raise PhysicalError('Gallery proof has no identity key')
        if expected is not None and key != expected:
            raise PhysicalError('Wrong or changed gallery identity')
        return key

    def check_session(self, req, task=False):
        """Reject commands for an old visitor session or a different consultation task."""
        if not self.c or req.get('session_id') != self.c.session['id']:
            raise PhysicalError('Physical session changed')
        if task and req.get('task_id') != self.c.data['active_request']:
            raise PhysicalError('Physical consultation changed')

    def response(self, action='CONTINUE', details=None):
        c = self.c
        box = c.outbox or {}
        state = box.get('proposed_session') or c.session
        phase = box.get('after', c.phase)
        rid = box.get('request_id') or c.data['active_request']
        record = next((r for r in state['requests'] if r['id'] == rid), None)
        selected = self.selection if record else None
        projected = {
            'STAFF_REPLY': 'SUPERVISOR',
            'STAFF_CONFIRM': 'SUPERVISOR',
            'WAIT_NEW': 'ENDED',
        }.get(phase, phase)
        answer = dict(
            ok=True,
            action=action,
            spoken=box.get('remaining', ''),
            outbox_id=box.get('id'),
            robot_state=dict(
                session_id=c.session['id'],
                phase=projected,
                pending_id=rid,
                selected=selected,
                visitor_person=self.physical['person'],
            ),
            consultation_task=dict(id=rid, consented=True, selected=selected) if record else None,
            dialogue=details,
        )
        self.persist()
        self.log('answer', answer=answer)
        return dict(answer=answer)

    def begin(self, proof):
        """Start a visitor session only after validating a fresh, stopped gallery proof."""
        key = self.proof(proof)
        if self.c and self.c.phase != 'WAIT_NEW':
            raise PhysicalError('Close the old visitor session first')
        known = None if self.solo_name is not None else self.book.known(key)
        name = self.solo_name if self.solo_name is not None else (known['name'] if known else '')
        self.c = RobotController(
            name, [p for p, r in self.rows.items() if r.get('eligible')], self.engine.kb.people
        )
        if self.solo_name is not None:
            self.c.data['solo_test'] = dict(
                visitor_role=name, identity_scope='PRIVATE_RUN_COPY', distinct_people_verified=False
            )
        self.physical = dict(
            key=key,
            person=proof['person'],
            model_key=proof['model_key'],
            record_created=proof['record_created'],
        )
        self.speaker_key = key
        self.selection = None
        self.played = None
        self.name_stage = None if name else 'ASK'
        self.proposed_name = None
        if self.solo_name is not None:
            self.c.queue(
                'Solo test: you are the visitor, ' + name + '. How can I help you?',
                'GREETING',
                'VISITOR',
            )
        elif name:
            self.c.queue('Welcome back, ' + name + '. How can I help you?', 'GREETING', 'VISITOR')
            self.c.outbox.update(save_name=name, profile_id=known['id'])
        else:
            self.c.queue(
                'Welcome. What should I call you? You can also ask your question.',
                'GREETING',
                'VISITOR',
            )
        return self.response('VISITOR_RECOGNIZED')

    async def introduction(self, text):
        """A short semantic name turn only at introduction, never a keyword router."""
        if self.name_stage is None:
            return False
        schema = dict(
            type='object',
            additionalProperties=False,
            required=['act', 'name'],
            properties={
                'act': dict(
                    type='string', enum=['NAME', 'ACCEPT', 'DECLINE', 'ACK', 'CONTENT', 'END']
                ),
                'name': dict(type='string'),
            },
        )
        packet = dict(stage=self.name_stage, proposed_name=self.proposed_name, utterance=text)
        prompt = (
            'Interpret an introduction. NAME only if the entire utterance provides/corrects the '
            'visitor name; copy that name exactly. If it also asks a question, choose CONTENT '
            'so the whole question is answered. ACCEPT only explicitly confirms the proposed '
            'name during CONFIRM; DECLINE skips naming or rejects it. END explicitly ends the '
            'visit. ACK is a greeting or acknowledgement without a name or question; it does not end the visit. Otherwise CONTENT. Never invent a name. Return act and name only.'
        )
        try:
            result = await self.engine.model.generate(
                [
                    dict(role='system', content=prompt),
                    dict(role='user', content=json.dumps(packet)),
                ],
                schema,
                4,
                45,
                'visitor_introduction',
            )
        except Exception:
            self.name_stage = None
            return False  # content still gets its normal bounded attempt
        act = result.get('act') if isinstance(result, dict) else None
        name = result.get('name', '') if isinstance(result, dict) else ''
        if (
            act == 'NAME'
            and isinstance(name, str)
            and name.strip()
            and name.casefold() in text.casefold()
        ):
            from visitor_assistant_demo.visitor_names import clean_name

            try:
                name = clean_name(name)
            except ValueError:
                name = None
            if name:
                self.proposed_name = name
                self.name_stage = 'CONFIRM'
                self.c.queue('Should I call you ' + name + '?', 'NAME_CONFIRM', 'VISITOR')
                return True
        if act == 'ACCEPT' and self.name_stage == 'CONFIRM' and self.proposed_name:
            self.c.session['name'] = self.proposed_name
            self.c.queue(
                'Nice to meet you, ' + self.proposed_name + '. How can I help you?',
                'NAMED',
                'VISITOR',
                save_name=self.proposed_name,
            )
            self.name_stage = None
            return True
        if act == 'ACK' or (
            act == 'ACCEPT' and self.name_stage == 'ASK' and not self.proposed_name
        ):
            self.name_stage = None
            self.c.queue('What would you like to ask?', 'INTRO_ACK', 'VISITOR')
            return True
        if act == 'DECLINE':
            self.name_stage = None
            self.c.queue('Of course. What would you like to ask?', 'NAME_SKIPPED', 'VISITOR')
            return True
        self.name_stage = None
        return False

    async def route(self, text, proof):
        """Process speech for the current role and queue output without committing playback."""
        self.proof(proof, self.speaker_key)
        c = self.c
        if c.outbox:
            return self.response('RESUME_SAVED_OUTPUT')
        if c.phase == 'STAFF_REPLY':
            c.staff_reply(text)
        elif c.phase == 'STAFF_CONFIRM':
            try:
                kind = await classify_confirmation(self.engine.model, c.data['draft_reply'], text)
            except Exception:
                kind = 'RETRY'
            if kind == 'RETRY':
                c.queue(
                    'I have not confirmed the answer. Please say the answer again.',
                    'STAFF_RETRY',
                    'STAFF_REPLY',
                )
            else:
                c.staff_confirmation(kind, text)
        elif c.phase == 'VISITOR':
            if await self.introduction(text):
                return self.response('INTRODUCTION')
            try:
                result = await self.engine.turn(c.session, text)
                receipt = result.get('receipt')
                if receipt:
                    row = self.rows.get(receipt['person'], {})
                    if row.get('eligible') is not True or not row.get('person'):
                        raise PhysicalError('Selected supervisor is no longer eligible')
                    self.selection = {k: row[k] for k in ('id', 'person')}
                    # Include the saved enrollment/generation identity when supplied by the host.
                    self.selection.update(
                        {k: row[k] for k in ('model_key', 'record_created') if k in row}
                    )
                c.accept_turn(result)
                return self.response(
                    'DIALOGUE',
                    {
                        k: result.get(k)
                        for k in (
                            'basis',
                            'sources',
                            'handoff',
                            'seconds',
                            'model_calls',
                            'error',
                            'warning',
                        )
                    },
                )
            except PhysicalError:
                raise
            except Exception as exc:
                self.log('recoverable_dialogue_error', detail=type(exc).__name__ + ': ' + str(exc))
                c.queue(
                    'I could not finish that answer. Please ask again or try another question.',
                    'NOTICE',
                    'VISITOR',
                )
        else:
            raise PhysicalError('Speech input is not expected in this handoff phase')
        return self.response()

    def command(self, req):
        """Handle mission lifecycle requests only after checking session/task bindings."""
        cmd = req['command']
        if cmd == 'begin':
            return self.begin(req.get('proof'))
        self.check_session(req, task=cmd in ('supervisor', 'visitor', 'unavailable'))
        c = self.c
        if cmd == 'end':
            c.depart()
            self.played = None
        elif cmd == 'unavailable':
            r = c.request()
            c.data['outbox'] = None
            self.played = None
            if r.get('delivery_status') != 'REPLY_CONFIRMED':
                r.update(
                    status='UNANSWERED',
                    delivery_status='UNANSWERED',
                    failure_reason=req.get('reason', ''),
                )
            c.data['phase'] = 'WAIT_VISITOR'
        elif cmd == 'supervisor':
            proof = req.get('proof')
            key = self.proof(proof)
            row = self.rows.get(c.request()['person'], {})
            if row.get('eligible') is not True or row.get('person') != self.selection['person']:
                # Availability changes do not authorize choosing a different expert.
                return self.command(dict(req, command='unavailable', reason='AVAILABILITY_CHANGED'))
            if (
                proof['model_key'] != self.physical['model_key']
                or proof['person'] != self.selection['person']
            ):
                raise PhysicalError('Wrong supervisor gallery target')
            if (
                self.selection.get('record_created') is not None
                and proof['record_created'] != self.selection['record_created']
            ):
                raise PhysicalError('Supervisor gallery record changed')
            self.speaker_key = key
            c.staff_arrived(c.request()['person'])
        elif cmd in ('visitor', 'rejoin'):
            self.speaker_key = self.proof(req.get('proof'), self.physical['key'])
            self.played = None
            if cmd == 'visitor':
                if c.request().get('status') == 'UNANSWERED':
                    name = c.request()['name']
                    c.data.update(active_request=None, phase='VISITOR', outbox=None, draft_reply='')
                    c.queue(
                        'I could not get a confirmed answer from '
                        + name
                        + '. What else would you like to ask?',
                        'NOTICE',
                        'VISITOR',
                    )
                else:
                    c.visitor_arrived()
                if self.solo_name is not None and c.outbox:
                    text = (
                        'Solo test: back to the visitor, '
                        + self.solo_name
                        + '. '
                        + c.outbox['text']
                    )
                    c.outbox.update(text=text, remaining=text)
            elif c.outbox:
                pass  # retained output gets a new physical playback/ack after reacquisition
            else:
                if c.phase not in ('VISITOR', 'WAIT_SUPERVISOR'):
                    raise PhysicalError('Cannot rejoin a visitor in the supervisor reply phase')
                c.queue('I am back. Please repeat your last question.', 'NOTICE', c.phase)
        else:
            raise PhysicalError('Unsupported physical command: ' + cmd)
        return self.response(cmd.upper())

    async def say(self, text, proof):
        self.proof(proof, self.speaker_key)
        c = self.c
        box = c.outbox
        if box:
            text = box['remaining']
        self.played = None
        result = await self.audio.request('say', min(600, max(60, len(text) / 8 + 40)), text=text)
        if box:
            result['outbox_id'] = box['id']
            if result.get('playback_ok') is True:
                self.played = dict(
                    id=box['id'],
                    key=self.speaker_key,
                    result=copy.deepcopy(result),
                    at=time.monotonic(),
                )
            else:
                c.playback(result, box['id'])
                # If cancellation races the last chunk, there is still no fresh
                # physical acknowledgement. Never let the old flow advance here.
                if not result.get('remaining_text'):
                    result = dict(result, spoken='', chunks=[], remaining_text=box['remaining'])
        self.persist()
        return result

    def acknowledge(self, req):
        """Commit saved speech only when its receipt and fresh visual identity still match."""
        key = self.proof(req.get('proof'), self.speaker_key)
        if (
            not self.played
            or req.get('outbox_id') != self.played['id']
            or key != self.played['key']
        ):
            raise PhysicalError('No matching completed playback')
        if time.monotonic() - self.played['at'] > 3:
            self.played = None
            return dict(acknowledged=False, replay=True, text=self.c.outbox['remaining'])
        box = self.c.outbox or {}
        name = box.get('save_name')
        if not self.c.playback(self.played['result'], self.played['id']):
            raise PhysicalError('Stale outbox acknowledgement')
        self.played = None
        self.c.session['last_spoken_prompt'] = box.get('text', '')[:700]
        if name and self.solo_name is None:
            try:
                self.book.visit(
                    name,
                    self.c.session['id'],
                    time.time(),
                    key=self.physical['key'],
                    profile_id=box.get('profile_id'),
                )
            except (OSError, ValueError) as exc:
                self.log('name_save_warning', detail=str(exc))
        self.persist()
        return dict(acknowledged=True, session_id=self.c.session['id'])

    async def operation(self, req):
        """Dispatch the serialized worker protocol used by the mission client."""
        if 'roster_rows' in req:
            self.roster(req['roster_rows'])
        op = req['op']
        if op == 'robot_command':
            return self.command(req)
        if op == 'route':
            return await self.route(req['question'], req.get('proof'))
        if op == 'robot_say':
            return await self.say(req['text'], req.get('proof'))
        if op == 'playback_ack':
            return self.acknowledge(req)
        if op == 'listen':
            self.proof(req.get('proof'), self.speaker_key)
            return await self.audio.request('listen', 105)
        if op == 'audio_health':
            if not self.audio.warm:
                await self.audio.request('warm', 180)
            return await self.audio.request('health', 45)
        if op == 'conversation_command':
            if req['command'] == 'end':
                return self.command(dict(req, session_id=self.c.session['id']))
            # No speech must not cause a question, consent, or end the visit.
            if req['command'] == 'silence':
                return self.response('LISTEN_AGAIN')
        raise PhysicalError('Unsupported operation: ' + op)
