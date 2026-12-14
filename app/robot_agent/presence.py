"""Visitor lifecycle only. Navigation/driver and visual handoff authorization stay with PeopleMission."""

import math
from visitor_assistant_demo.resident_client import AudioOperationError
from visitor_assistant_demo.robot_flow import VisitorFlow

GRACE_S = 5.0
MAX_GAP_S = 0.75
FRESH_S = 0.45
RETURN_STABLE_S = 0.20


def frame_sample(ns, people, objects, track_id, pose):
    """Use observed raw IDs (including outside the request filter) for presence, never for identity."""
    visible = set()
    duplicate = set()
    unknown = False
    for obj in objects:
        words = (
            (str(getattr(obj, 'label', '')) + ' ' + str(getattr(obj, 'sublabel', '')))
            .lower()
            .split()
        )
        if not any(w in ('person', 'people', 'human') for w in words):
            continue
        try:
            if not obj.tracking_available:
                unknown = True
                continue
            if int(obj.tracking_state) != 1:
                continue  # predicted/lost is not an observed person
            key = track_id(obj)
            if key is None:
                unknown = True
            elif str(key) in visible:
                duplicate.add(str(key))
            else:
                visible.add(str(key))
        except (AttributeError, ValueError, TypeError, OverflowError):
            unknown = True
    ranges = {}
    for person in people:
        try:
            x, y = person['xy']
            dist = math.hypot(x - pose[0], y - pose[1])
            if math.isfinite(dist):
                ranges[str(person['id'])] = dist
        except (KeyError, ValueError, TypeError, IndexError):
            pass
    return dict(ns=ns, ids=visible, unknown=unknown, duplicates=duplicate, ranges=ranges)


def observation(frame, now_ros, track, same, distance):
    if not frame or not -0.02 <= now_ros - frame['ns'] * 1e-9 <= FRESH_S:
        return ('UNKNOWN', None)
    n = frame['ns']
    if track is None or str(track) in frame['duplicates']:
        return ('UNKNOWN', n)
    if str(track) not in frame['ids']:
        return ('UNKNOWN' if frame['unknown'] else 'ABSENT', n)
    if not same:
        return ('IDENTITY_LOST', n)
    if frame['ranges'].get(str(track), 0) > distance + 1.5:
        return ('AWAY', n)
    return ('PRESENT', n)


class LossWindow:
    """A repeated, missing, stale or out-of-order frame cannot advance the loss timeout."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.first = self.last = self.start_tick = self.last_tick = None

    def update(self, state, stamp, now):
        if state not in ('ABSENT', 'AWAY', 'IDENTITY_LOST') or type(stamp) is not int:
            self.reset()
            return False
        if self.last is not None:
            if stamp == self.last and 0 <= now - self.last_tick <= MAX_GAP_S:
                return False
            if not (
                0 < stamp - self.last <= MAX_GAP_S * 1e9 and 0 <= now - self.last_tick <= MAX_GAP_S
            ):
                self.reset()
        if self.first is None:
            self.first = stamp
            self.start_tick = now
        self.last = stamp
        self.last_tick = now
        return now - self.start_tick >= GRACE_S and (stamp - self.first) * 1e-9 >= GRACE_S


class ClassicFlow(VisitorFlow):
    def __init__(self, port):
        super().__init__(port)
        self.loss = LossWindow()
        self.staff_loss = LossWindow()
        self.grace = self.retiring = None
        self.flow_now = 0.0

    def idle(self):
        self.loss.reset()
        self.staff_loss.reset()
        self.grace = self.retiring = None
        super().idle()

    def operator(self, command, now):
        if self.retiring is not None and command in ('end', 'retry'):
            return
        if command == 'end':
            self.grace = None
            self.loss.reset()
        super().operator(command, now)

    def _physical_ok(self):
        # Permission to re-enter the existing search controller, never an arm or velocity command.
        return self.p.classic_search_ready()

    def _retire(self, now, reason):
        if self.retiring is not None:
            return
        self.p.cancel_audio(True)
        self.p.hold()
        self.retiring = dict(sid=self.session, reason=reason, closing=False, searched=False)
        self.emit(
            'VISITOR_SESSION_RETIRED',
            reason=reason,
            session_id=self.session,
            operation=self.job,
            turn_results_discarded=True,
        )
        self.grace = self.target_wait = self.audio_retry = self.last_speech = None
        self.task = self.session = self.visitor = self.staff = self.ticket = (
            self.requested_gesture
        ) = None
        self.capture_end = None
        self.turn_timing = {}
        self.after = 'LISTEN'
        self.interrupted = self.target_audio_interrupted = False
        self.epoch += 1
        self.loss.reset()
        self.p.finish_request()
        self.stage = 'DEPARTURE_DRAIN'
        self._drain(now)

    def _drain(self, now):
        ctx = self.retiring
        if not ctx['searched'] and self._physical_ok():
            self.p.wait_for_gesture()
            ctx['searched'] = True
            self.emit(
                'DEPARTURE_SEARCH_RESUMED',
                reason=ctx['reason'],
                waiting_for_worker=self.future is not None,
            )
        if self.future is not None:
            if not self.future.done():
                return
            f, op = self.future, self.job
            self.future = self.job = None
            try:
                r = f.result()
            except AudioOperationError:
                r = {}  # acknowledged audio failure, worker remains live
            except Exception as exc:
                self.retiring = None
                self.fault('DEPARTURE_WORKER_FAULT: ' + str(exc))
                return
            if ctx['closing']:
                state = (r.get('answer') or {}).get('robot_state', {})
                if state.get('session_id') != ctx['sid'] or state.get('phase') != 'ENDED':
                    self.retiring = None
                    self.fault('UNCONFIRMED_OLD_SESSION_CLOSE')
                    return
                self.emit('DEPARTURE_CLOSE_ACK', session_id=ctx['sid'])
                ctx['sid'] = None
            else:
                # Covers leaving while begin is still in flight. Never consume an old route/consent result.
                sid = (r.get('answer') or {}).get('robot_state', {}).get('session_id')
                if sid and ctx['sid'] and sid != ctx['sid']:
                    self.retiring = None
                    self.fault('DEPARTURE_SESSION_MISMATCH')
                    return
                ctx['sid'] = ctx['sid'] or sid
                self.emit('DEPARTURE_JOB_DISCARDED', operation=op)
        if ctx['sid'] and not ctx['closing']:
            ctx['closing'] = True
            self.submit('robot_command', command='end', session_id=ctx['sid'], reason=ctx['reason'])
            return
        if not ctx['searched']:
            return  # hold on a real guard/vision outage; never force motion
        self.retiring = None
        self.stage = 'IDLE'
        self.p.cancel_audio(False)
        self.emit('WAITING_FOR_PALM_OR_WAVE')

    def _capture_result(self, grace):
        if self.future is None or not self.future.done():
            return
        f, op = self.future, self.job
        self.future = self.job = None
        try:
            value = f.result()
        except AudioOperationError as exc:
            value = dict(
                playback_ok=False,
                ready=False,
                confident=False,
                text='',
                audio_event='DEVICE_ERROR',
                error=str(exc),
            )
        except Exception as exc:
            self.grace = None
            self.fault('VISITOR_WORKER_FAULT: ' + str(exc))
            return
        grace['result'] = (op, value)

    def _watch(self, now):
        status = self.p.target_status()
        state, stamp = self.p.classic_observation(status)
        valid = bool(status.get('valid') and status.get('same_encounter') and state == 'PRESENT')
        if self.grace is None:
            if valid:
                return False
            self.grace = {'stage': self.stage, 'ready': None, 'result': None}
            self.p.cancel_audio(True)
            self.p.hold()
            if self.job == 'robot_say':
                self.target_audio_interrupted = True
            self.stage = 'VISITOR_GRACE'
            self.emit('VISITOR_PRESENCE_WAIT', observation=state, operation=self.job)
        grace = self.grace
        if self.loss.update(state, stamp, now):
            self._retire(
                now,
                {
                    'AWAY': 'VISITOR_WALKED_AWAY',
                    'ABSENT': 'VISITOR_LEFT_VIEW',
                    'IDENTITY_LOST': 'ORIGINAL_TRACK_CONTINUITY_LOST',
                }[state],
            )
            # A completed begin/route may have been drained into grace before loss was conclusive.
            return True
        if not valid:
            grace['ready'] = None
        elif grace['ready'] is None:
            grace['ready'] = now
        self._capture_result(grace)
        if self.grace is None:
            return True
        # If begin completed during the grace window, retain its ID ONLY for conditional close,
        # even if we never revalidate this or any future source of speech.
        if grace['result'] and not self.session:
            _, saved = grace['result']
            self.session = (saved.get('answer') or {}).get('robot_state', {}).get(
                'session_id'
            ) or self.session
        if not valid or now - grace['ready'] < RETURN_STABLE_S:
            return True
        self.grace = None
        self.stage = grace['stage']
        self.p.cancel_audio(False)
        self.emit('VISITOR_PRESENCE_RESTORED', session_id=self.session)
        if grace['result']:
            op, value = grace['result']
            if op == 'listen':
                self.emit('INTERRUPTED_CAPTURE_DISCARDED', operation=op)
            else:
                self.completed(op, value, now)
        elif self.future is not None:
            self.interrupted = self.job == 'listen'
        return True

    def fault(self, reason):
        # Timeout of a deliberate return/rejoin search, not an emergency/identity/sensor fault.
        if (
            self.stage in ('RETURN', 'REJOIN')
            and self.flow_now >= self.deadline
            and reason == 'ORIGINAL_VISITOR_NOT_REACHED; end or retry'
            and (self.p.outcome(self.ticket) or {}).get('state') != 'REQUEST_FAILED'
        ):
            self._retire(self.flow_now, 'ORIGINAL_VISITOR_NOT_REACHED')
            return
        self.grace = None
        self.retiring = None
        self.loss.reset()
        super().fault(reason)

    def _staff_outage(self, now):
        # Loss of the supervisor does not establish loss of the visitor.
        # Settle any old health probe, mark the pending answer unavailable, then
        # use the existing bounded RETURN flow rather than returning staff audio.
        if self.stage == 'AUDIO_WAIT' and (self.audio_retry or {}).get('stage') == 'STAFF':
            state, stamp = self.p.classic_observation(self.p.target_status())
            if not self.staff_loss.update(state, stamp, now):
                return False
            self.stage = 'STAFF_AUDIO_DRAIN'
            self.p.hold()
            self.p.cancel_audio(True)
            self.audio_retry = None
            self.target_audio_interrupted = False
            self.staff_loss.reset()
            self.emit('STAFF_LEFT_DURING_AUDIO_WAIT', session_id=self.session)
        elif self.stage != 'STAFF_AUDIO_DRAIN':
            self.staff_loss.reset()
            return False
        if self.future is not None:
            if not self.future.done():
                return True
            f = self.future
            self.future = self.job = None
            try:
                f.result()
            except AudioOperationError:
                pass
            except Exception as exc:
                self.fault('STAFF_WORKER_FAULT: ' + str(exc))
                return True
        if not self.session or not self.task or not self.visitor:
            self.fault('STAFF_SESSION_BINDING_MISSING')
            return True
        self.stage = 'STAFF_ABORT'
        self.physical('unavailable', reason='STAFF_VISUAL_CONTINUITY_LOST')
        return True

    def tick(self, now):
        self.flow_now = now
        if self.retiring is not None:
            self._drain(now)
            return
        if self._staff_outage(now):
            return
        visitor_side = self.stage in ('VISITOR', 'VISITOR_GRACE') or (
            self.stage == 'AUDIO_WAIT' and (self.audio_retry or {}).get('stage') == 'VISITOR'
        )
        if visitor_side and self._watch(now):
            return
        if not visitor_side:
            self.loss.reset()
        super().tick(now)
