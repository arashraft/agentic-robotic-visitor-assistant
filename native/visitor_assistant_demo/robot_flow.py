"""One visitor session and one outstanding worker job. Navigation never waits on ASR/LLM."""

from .stationary import normalize_question
from .gesture_binding import handoff_matches
from .resident_client import AudioOperationError
from .turn_audio import remaining_speech
from .inference_profile import model_timing


class VisitorFlow:
    """Advance one physical interaction using nonblocking worker futures.

    p is the mission port (navigation/proof operations); client is the worker
    transport. Navigation ticks continue while language or speech is in progress.
    """

    def __init__(self, port):
        self.p = port
        self.stage = 'IDLE'
        self.future = None
        self.job = None
        self.after = 'LISTEN'
        self.session = None
        self.task = None
        self.visitor = None
        self.staff = None
        self.ticket = None
        self.requested_gesture = None
        self.last_speech = None
        self.audio_retry = None
        self.deadline = 0.0
        self.interrupted = False
        self.epoch = 0
        self.next_gesture = 0.0
        self.blocked_track = None
        self.capture_end = None
        self.turn_timing = {}
        self.target_wait = None
        self.target_audio_interrupted = False

    def emit(self, event, **data):
        self.p.emit(event, stage=self.stage, **data)

    def submit(self, op, **kw):
        """Start the sole outstanding worker job and record its operation deadline."""
        if self.future is not None:
            raise RuntimeError('An inference job is already running')
        if op == 'robot_say':
            self.last_speech = kw['text']
        if op in ('listen', 'route', 'robot_say'):
            self.emit('TURN_STATE', operation=op, session_id=self.session)
        self.job = op
        self.future = self.p.submit(op, **kw)

    def physical(self, command, **kw):
        self.submit(
            'robot_command', command=command, session_id=self.session, task_id=self.task, **kw
        )

    def idle(self):
        self.target_audio_interrupted = False
        self.last_speech = None
        self.audio_retry = None
        self.p.hold()
        self.p.finish_request()
        self.stage = 'IDLE'
        self.epoch += 1
        self.capture_end = None
        self.turn_timing = {}
        self.target_wait = None
        self.session = None
        self.task = None
        self.visitor = None
        self.staff = None
        self.ticket = None
        self.requested_gesture = None
        self.interrupted = False
        self.p.cancel_audio(False)
        self.p.wait_for_gesture()
        self.emit('WAITING_FOR_PALM_OR_WAVE')

    def navigate(self, kind, person, now):
        """Ask the mission port to find the required person and record the waiting state."""
        self.target_audio_interrupted = False
        self.audio_retry = None
        self.p.cancel_audio(True)
        self.stage = kind
        self.capture_end = None
        self.turn_timing = {}
        self.target_wait = None
        self.ticket = self.p.find(person)
        self.deadline = now + (60 if kind != 'FIND_STAFF' else 45)
        self.emit('FIND_PERSON', person=person, nav_revision=self.ticket)

    def fault(self, reason):
        self.target_audio_interrupted = False
        self.target_wait = None
        self.p.hold()
        self.p.cancel_audio(True)
        self.stage = 'PAUSED'
        self.emit('PAUSED', reason=reason)

    def target_status(self):
        inspect = getattr(self.p, 'target_status', None)
        if inspect is not None:
            return inspect()
        return dict(valid=self.p.target_valid(), same_encounter=False, reason='TARGET_NOT_READY')

    def wait_target(self, now, status):
        # Stop audio immediately. Waiting changes no identity or motion threshold.
        self.target_wait = dict(stage=self.stage, deadline=now + 3.0, ready_since=None, result=None)
        self.interrupted = False
        if self.job == 'robot_say':
            self.target_audio_interrupted = True
        self.p.hold()
        self.p.cancel_audio(True)
        self.stage = 'TARGET_WAIT'
        self.emit('TARGET_WAIT', operation=self.job, diagnostic=status, session_preserved=True)

    def lose_target(self, now, operation=None):
        self.target_audio_interrupted = False
        self.interrupted = False
        self.target_wait = None
        self.emit('INTERRUPTED_RESULT_DISCARDED', operation=operation)
        if self.stage == 'STAFF':
            self.stage = 'STAFF_ABORT'
            self.physical('unavailable', reason='STAFF_VISUAL_CONTINUITY_LOST')
        elif self.visitor:
            self.navigate('REJOIN', self.visitor, now)
        else:
            self.idle()

    def target_tick(self, now):
        """Check target continuity before permitting another speech operation."""
        context = self.target_wait
        status = self.target_status()
        if context is None:
            self.fault('MISSING_TARGET_WAIT_STATE')
            return
        # A different track/appearance episode never inherits this turn.
        if not status.get('same_encounter'):
            context['expired'] = True
        if not context.get('expired'):
            if status.get('valid'):
                if context['ready_since'] is None:
                    context['ready_since'] = now
                if now - context['ready_since'] >= 0.2:
                    self.stage = context['stage']
                    self.target_wait = None
                    self.p.cancel_audio(False)
                    self.emit('TARGET_READY', operation=self.job, diagnostic=status)
                    if context['result'] is not None:
                        op, result = context['result']
                        if op == 'listen':
                            self.emit('INTERRUPTED_CAPTURE_DISCARDED', operation=op)
                        else:
                            self.completed(op, result, now)
                    elif self.future is not None:
                        # A recording spanning the interruption is invalid even
                        # when ASR returns after readiness has been restored.
                        self.interrupted = self.job == 'listen'
                    return
            else:
                context['ready_since'] = None
            if now >= context['deadline']:
                context['expired'] = True
        if self.future is not None:
            if not self.future.done():
                return
            future = self.future
            op = self.job
            self.future = None
            self.job = None
            try:
                result = future.result()
            except AudioOperationError as exc:
                result = dict(
                    playback_ok=False,
                    confident=False,
                    text='',
                    audio_event='DEVICE_ERROR',
                    error=str(exc),
                )
            except Exception as exc:
                self.fault(type(exc).__name__ + ': ' + str(exc))
                return
            context['result'] = (op, result)
        if context.get('expired'):
            self.stage = context['stage']
            op = context['result'][0] if context['result'] else None
            self.lose_target(now, op)

    def audio_wait(self, op, result, now):
        """Keep the session and the pending action; never route a question twice."""
        previous = self.audio_retry or {}
        text = remaining_speech(self.last_speech, result) if op == 'robot_say' else None
        self.audio_retry = dict(
            stage=self.stage,
            op=op,
            text=text,
            output_complete=op == 'robot_say' and bool(self.last_speech) and text is None,
            attempts=previous.get('attempts', 0),
            next_check=now + 2.0,
            error=str(result.get('error') or result.get('reason') or 'Audio interrupted'),
        )
        self.p.hold()
        self.p.cancel_audio(True)
        self.stage = 'AUDIO_WAIT'
        self.emit(
            'AUDIO_WAIT',
            operation=op,
            reason=self.audio_retry['error'],
            session_preserved=True,
            automatic_retries_remaining=max(0, 2 - self.audio_retry['attempts']),
            instruction='Waiting for the selected microphone/speaker. retry checks again; end closes this session.',
        )

    def audio_tick(self, now):
        context = self.audio_retry
        if context is None:
            self.fault('MISSING_AUDIO_RECOVERY_STATE')
            return
        # Keep holding. Losing the visitor during an audio outage must never
        # initiate a search or replay an answer to a different person.
        if not self.p.target_valid():
            if not context.get('target_wait_reported'):
                context['target_wait_reported'] = True
                self.emit(
                    'AUDIO_WAIT_TARGET',
                    diagnostic=self.target_status(),
                    instruction='Waiting for the original verified person. end closes this session.',
                )
            return
        context['target_wait_reported'] = False
        if context['attempts'] >= 2:
            if not context.get('limit_reported'):
                context['limit_reported'] = True
                self.emit(
                    'AUDIO_RETRY_LIMIT',
                    operation=context['op'],
                    session_preserved=True,
                    instruction='Two device playback retries failed. retry checks audio again; end closes this session.',
                )
            return
        if now < context['next_check']:
            return
        self.p.cancel_audio(False)
        context['next_check'] = now + 5.0
        self.submit('audio_health')

    def tick(self, now):
        """Advance deadlines, target checks and completed jobs from the navigation loop."""
        if self.stage == 'ENDING':
            if self.future is not None:
                if not self.future.done():
                    return
                try:
                    self.future.result()
                except Exception:
                    pass
                self.future = None
                self.job = None
            if self.session:
                self.stage = 'CLOSING'
                self.submit('conversation_command', command='end')
            else:
                self.idle()
            return
        if self.stage == 'TARGET_WAIT':
            self.target_tick(now)
            return
        # Audio-health work runs asynchronously. Cancel its PCM check as soon
        # as the original target is no longer ready, including while pending.
        if self.stage == 'AUDIO_WAIT' and not self.p.target_valid():
            self.p.hold()
            self.p.cancel_audio(True)
        # Cancel recordings/playback immediately on a lost, crossed, moving or stale target.
        if self.stage in ('VISITOR', 'STAFF') and not self.p.target_valid():
            status = self.target_status()
            if status.get('same_encounter'):
                self.wait_target(now, status)
                return
            if not self.interrupted:
                self.emit('AUDIO_TARGET_INTERRUPTED', operation=self.job, diagnostic=status)
            self.interrupted = True
            self.p.cancel_audio(True)
            if self.future is None:
                self.interrupted = False
                if self.stage == 'STAFF':
                    self.stage = 'STAFF_ABORT'
                    self.physical('unavailable', reason='STAFF_VISUAL_CONTINUITY_LOST')
                else:
                    self.navigate('REJOIN', self.visitor, now)
                return
        if self.future is not None:
            if not self.future.done():
                return
            future = self.future
            op = self.job
            self.future = None
            self.job = None
            if self.stage == 'PAUSED':
                try:
                    future.result()
                except Exception:
                    pass
                return
            try:
                result = future.result()
            except AudioOperationError as exc:
                if self.stage == 'AUDIO_WAIT':
                    self.audio_retry['next_check'] = now + 5.0
                    self.emit('AUDIO_NOT_READY', reason=str(exc))
                    return
                if op in ('listen', 'robot_say'):
                    self.interrupted = False
                    self.audio_wait(op, dict(error=str(exc)), now)
                    return
                self.fault(str(exc))
                return
            except Exception as exc:
                self.fault(type(exc).__name__ + ': ' + str(exc))
                return
            if self.stage == 'PAUSED':
                return
            if self.interrupted:
                self.interrupted = False
                if self.p.target_valid():
                    if op == 'listen':
                        # Even if the same target is valid again, interrupted
                        # capture cannot authorize consent or become a question.
                        self.emit('INTERRUPTED_CAPTURE_DISCARDED', operation=op)
                        self.p.cancel_audio(False)
                        return
                    # The input was accepted before the temporary interruption.
                    # Retain a completed result, not another inference request.
                    self.emit('COMPLETED_TURN_RETAINED', operation=op)
                    self.p.cancel_audio(False)
                    self.completed(op, result, now)
                    return
                # A real continuity break still requires the original handoff.
                self.emit('INTERRUPTED_RESULT_DISCARDED', operation=op)
                if self.stage == 'STAFF':
                    self.physical('unavailable', reason='STAFF_VISUAL_CONTINUITY_LOST')
                    self.stage = 'STAFF_ABORT'
                elif self.visitor:
                    self.navigate('REJOIN', self.visitor, now)
                else:
                    self.idle()
                return
            self.completed(op, result, now)
            return
        if self.stage == 'AUDIO_WAIT':
            self.audio_tick(now)
            return
        if self.stage == 'IDLE':
            if now < self.next_gesture:
                return
            packet = self.p.gesture_packet(self.epoch, self.blocked_track)
            if packet is not None:
                self.next_gesture = now + 0.15
                self.submit('gesture', **packet)
        elif self.stage in ('APPROACH', 'FIND_STAFF', 'RETURN', 'REJOIN'):
            outcome = self.p.outcome(self.ticket)
            if outcome and outcome.get('state') == 'PERSON_REACHED' and now < self.deadline:
                proof = self.p.proof()
                if proof is None:
                    return
                if not handoff_matches(
                    proof,
                    outcome,
                    self.ticket,
                    self.requested_gesture if self.stage == 'APPROACH' else None,
                ):
                    self.fault('GESTURE_GALLERY_HANDOFF_MISMATCH')
                    return
                person = outcome['person']
                expected = self.staff if self.stage == 'FIND_STAFF' else self.visitor
                if self.stage != 'APPROACH' and person != expected:
                    self.fault('WRONG_NAVIGATION_PERSON')
                    return
                self.p.cancel_audio(False)
                if self.stage == 'APPROACH':
                    self.visitor = person
                    self.stage = 'VISITOR'
                    self.physical('begin', proof=proof)
                elif self.stage == 'FIND_STAFF':
                    self.stage = 'STAFF'
                    self.physical('supervisor', proof=proof)
                elif self.stage == 'RETURN':
                    self.stage = 'VISITOR'
                    self.physical('visitor', proof=proof)
                else:
                    self.stage = 'VISITOR'
                    self.physical('rejoin', proof=proof)
            elif (outcome and outcome.get('state') == 'REQUEST_FAILED') or now >= self.deadline:
                self.p.hold()
                if self.stage == 'FIND_STAFF':
                    self.stage = 'STAFF_ABORT'
                    self.physical('unavailable', reason='SUPERVISOR_NOT_REACHED')
                elif self.stage == 'APPROACH':
                    self.idle()
                else:
                    self.fault('ORIGINAL_VISITOR_NOT_REACHED; end or retry')
        elif self.stage in ('VISITOR', 'STAFF') and self.p.target_valid():
            self.p.cancel_audio(False)
            self.submit('listen', seconds=20)

    def completed(self, op, result, now):
        """Interpret a completed worker response and choose the next physical step."""
        if self.stage == 'CLOSING':
            self.idle()
            return
        if op == 'audio_health':
            context = self.audio_retry
            if self.stage != 'AUDIO_WAIT' or context is None:
                return
            if result.get('ready') is not True:
                context['next_check'] = now + 5.0
                error = str(result.get('error', 'Audio devices are not ready'))
                if error != context.get('last_health_error'):
                    context['last_health_error'] = error
                    self.emit('AUDIO_NOT_READY', reason=error)
                return
            if not self.p.target_valid():
                self.p.cancel_audio(True)
                return
            context['attempts'] += 1
            self.stage = context['stage']
            self.p.cancel_audio(False)
            self.emit(
                'AUDIO_RESUMED',
                operation=context['op'],
                session_id=self.session,
                attempt=context['attempts'],
                rerouted=False,
            )
            if context['op'] == 'robot_say':
                if context.get('output_complete'):
                    self.audio_retry = None
                    self.advance(now)
                    return
                if not context.get('text'):
                    self.fault('MISSING_SAVED_SPEECH; end closes the session')
                    return
                self.submit('robot_say', text=context['text'])
            else:
                self.submit('listen', seconds=20)
            return
        if op == 'gesture':
            chosen = self.p.choose_gesture(result, self.epoch)
            if chosen:
                self.requested_gesture = dict(chosen)
                self.blocked_track = chosen['track']
                self.ticket = self.p.request(chosen)
                self.stage = 'APPROACH'
                self.deadline = now + 45
                self.emit('GESTURE_ACCEPTED', gesture=chosen)
            return
        if op == 'listen':
            self.capture_end = result.get('capture_finished_mono')
            self.turn_timing = dict(asr_s=result.get('asr_s'))
            text = result.get('text', '').strip()
            self.emit(
                'HEARD',
                text=text,
                capture=result.get('capture'),
                asr_s=result.get('asr_s'),
                audio_event=result.get('audio_event'),
                confident=result.get('confident'),
                reason=result.get('reason'),
            )
            event = result.get('audio_event')
            if event in ('DEVICE_ERROR', 'CAPTURE_CANCELED'):
                self.audio_wait('listen', result, now)
                return
            self.audio_retry = None
            if result.get('confident') and text:
                if len(text) > 1200:
                    self.after = 'LISTEN'
                    self.submit('robot_say', text='Please ask a shorter question.')
                else:
                    self.submit('route', question=normalize_question(text), roster='live')
            else:
                self.submit(
                    'conversation_command',
                    command='silence',
                    input_event=result.get('audio_event', 'NO_SPEECH'),
                )
            return
        if op == 'robot_say':
            target_interruption = self.target_audio_interrupted
            self.target_audio_interrupted = False
            requested = result.get('playback_requested_mono')
            latency = (
                (requested - self.capture_end)
                if requested is not None and self.capture_end is not None
                else None
            )
            self.emit(
                'AUDIO_TIMING',
                **self.turn_timing,
                **{k: result.get(k) for k in ('tts_s', 'playback_s', 'canceled')},
                recording_end_to_playback_request_s=(
                    round(latency, 3) if latency is not None else None
                ),
            )
            self.emit('PLAYBACK_RESULT', result=result)
            if target_interruption and result.get('canceled') and not result.get('error'):
                # TARGET_WAIT already revalidated the same encounter and stopped
                # state. This was our own cancellation, not a missing audio device.
                # Do not spend device retry attempts or run another LLM request.
                text = remaining_speech(self.last_speech, result)
                self.emit(
                    'SPEECH_RESUMED_AFTER_TARGET_WAIT',
                    session_id=self.session,
                    remaining_characters=len(text or ''),
                    device_retry_consumed=False,
                    instruction='Continuing saved speech after the original target is ready.',
                )
                if text:
                    self.submit('robot_say', text=text)
                else:
                    self.audio_retry = None
                    self.capture_end = None
                    self.turn_timing = {}
                    self.advance(now)
                return
            if result.get('canceled') or result.get('playback_ok') is False:
                self.audio_wait('robot_say', result, now)
                return
            self.audio_retry = None
            self.capture_end = None
            self.turn_timing = {}
            self.advance(now)
            return
        answer = result['answer']
        state = answer.get('robot_state', {})
        if state:
            self.session = state['session_id']
            self.task = state.get('pending_id')
            self.staff = (state.get('selected') or {}).get('person')
        phase = state.get('phase', answer.get('conversation', {}).get('phase'))
        self.emit('ANSWER', answer=answer)
        self.turn_timing.update(
            retrieval_s=result.get('retrieval_s'),
            llm_s=result.get('llm_s'),
            model_stages=model_timing(answer.get('response', {})),
        )
        if self.stage == 'STAFF_ABORT':
            self.navigate('RETURN', self.visitor, now)
            return
        if not answer.get('ok', True):
            self.after = 'PAUSED'
        elif phase == 'ENDED':
            self.after = 'IDLE'
        elif phase == 'WAIT_SUPERVISOR':
            task = answer.get('consultation_task')
            if not task or task.get('consented') is not True or not self.staff:
                self.fault('NO_VALID_CONSENT_TASK')
                return
            self.after = 'FIND_STAFF'
        elif phase == 'WAIT_VISITOR':
            self.after = 'RETURN'
        elif self.stage == 'STAFF' and phase == 'VISITOR':
            # Expired/revoked staff handoff: return before saying anything to the visitor.
            self.navigate('REJOIN', self.visitor, now)
            return
        else:
            self.after = 'LISTEN'
        if answer.get('spoken'):
            if not self.p.target_valid():
                self.interrupted = True
                return
            self.submit('robot_say', text=answer['spoken'])
        else:
            self.advance(now)

    def advance(self, now):
        """Translate the dialogue phase into listening, speaking or person reacquisition."""
        if self.after == 'IDLE':
            self.idle()
        elif self.after == 'FIND_STAFF':
            self.navigate('FIND_STAFF', self.staff, now)
        elif self.after == 'RETURN':
            self.navigate('RETURN', self.visitor, now)
        elif self.after == 'PAUSED':
            self.fault('MODEL_ERROR; inspect log then type retry')

    def operator(self, command, now):
        if command == 'end':
            self.target_audio_interrupted = False
            self.audio_retry = None
            self.target_wait = None
            self.p.cancel_audio(True)
            self.p.hold()
            # Drain and discard any in-flight audio/LLM result, then close its session.
            self.stage = 'ENDING'
            return
        if command == 'retry' and self.stage == 'AUDIO_WAIT' and self.future is None:
            self.audio_retry.pop('limit_reported', None)
            self.audio_retry['attempts'] = 0
            self.audio_retry['next_check'] = now
            self.audio_tick(now)
            return
        if command == 'retry' and self.stage == 'PAUSED' and self.future is None:
            if self.audio_retry is not None:
                if not self.p.target_valid():
                    self.emit(
                        'AUDIO_RETRY_WAIT',
                        reason='Original visual target must be continuous and stopped; end closes the session',
                    )
                    return
                self.stage = self.audio_retry['stage']
                self.p.cancel_audio(False)
                self.submit('robot_say', text=self.audio_retry['text'])
                return
            if self.visitor:
                self.navigate('REJOIN', self.visitor, now)
            else:
                self.idle()
