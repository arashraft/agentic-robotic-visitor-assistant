"""Mission-level recovery using existing actions, map search and motion lease.

No velocity publisher, obstacle erasure, automatic arm, or model reload.
"""

import time


class PeopleRecovery:
    def __init__(self):
        self.active = False
        self.cause = None
        self.hold_key = None
        self.future = None
        self.request_at = 0.0
        self.retry_at = 0.0
        self.blocked_since = None
        self.last_reply = None

    def begin(self, node, now, cause):
        from search_runtime import SearchNavigator

        # Preserve the gallery and orchestrator intent; do not enroll a partial
        # capture or claim that a visitor has been served during recovery.
        node.next_person('RECOVERY_RETURN_CENTER', defer=False)
        if not hasattr(node, 'search_nav'):
            node.search_nav = SearchNavigator(node)
        node.search_nav.force_center(node, now, cause)
        self.active = True
        self.cause = cause
        self.blocked_since = None
        node.event(
            'RECOVERY_RETURN_CENTER', cause=cause, center_box=list(node.search_nav.center.box)
        )

    def tick(self, node, now, state):
        """Before runtime_hold: request a stopped retry for an eligible hold."""
        if self.future is not None and not self.future.done() and now - self.request_at > 3.0:
            # The request may have reached the server. Retrying the exact lease
            # and episode is idempotent; it cannot reset a later stop episode.
            self.future.cancel()
            self.future = None
            self.retry_at = now + 1.0
            self.last_reply = 'RECOVERY_SERVICE_TIMEOUT'
            node.event(self.last_reply)
        if self.future is not None and self.future.done():
            future = self.future
            self.future = None
            try:
                reply = future.result().result
                result = reply.reason
            except Exception as exc:
                result = 'RECOVERY_SERVICE_ERROR: ' + str(exc)
            if result != self.last_reply:
                node.event('RECOVERY_RESPONSE', result=result)
            self.last_reply = result
            self.retry_at = now + 0.5
        if (
            node.paused
            or node.intent.task == 'HOLD'
            or not node.alive
            or now - node.guard_state[0] > 0.30
            or not node.lease_state_matches(state)
            or state.get('armed') is not True
            or state.get('latched_fault')
        ):
            self.blocked_since = None
            return False
        if state.get('hold_reason') == 'NO_MOTION_RESPONSE':
            budget = state.get('motion_recovery', {})
            episode = budget.get('episode')
            key = (node.arm_lease_id, episode)
            if budget.get('protocol') != 'CENTER_RECOVERY_V1' or type(episode) is not int:
                return False
            if self.hold_key != key:
                self.hold_key = key
                self.begin(node, now, 'NO_MOTION_RESPONSE')
            node.permit_motion(False)
            stopped = node.cancel_old()
            if budget.get('remaining', 0) <= 0:
                node.stage = 'RECOVERY_WAIT_OPERATOR_NO_RESPONSE'
                return True
            if not stopped or self.future is not None:
                node.stage = 'RECOVERY_WAIT_ACTION_STOP'
                return True
            node.stage = 'RECOVERY_WAIT_STOPPED_ACK'
            if now < self.retry_at or not state.get('operator_link', {}).get('motion_ok', False):
                return True
            if not node.recover_client.service_is_ready():
                return True
            from rcl_interfaces.msg import Parameter, ParameterValue
            from rcl_interfaces.srv import SetParametersAtomically

            request = SetParametersAtomically.Request()
            request.parameters = [
                Parameter(
                    name='lease_id', value=ParameterValue(type=4, string_value=node.arm_lease_id)
                ),
                Parameter(name='episode', value=ParameterValue(type=2, integer_value=episode)),
            ]
            self.future = node.recover_client.call_async(request)
            self.request_at = now
            return True
        # Never mask any other fault, a failed operator link, or a sensor hold.
        if (
            state.get('hold_reason')
            or state.get('operator_link', {}).get('motion_ok') is False
            or str(state.get('reason', '')).startswith('PAUSED_')
        ):
            self.blocked_since = None
            return False
        guard = state.get('blocking', {})
        blocked = guard.get('sensor_ok') is True and (
            guard.get('reason') in ('PATH_BLOCKED', 'BRAKING_ENVELOPE_BLOCKED')
            or (guard.get('reason') == 'CLEAR_REDUCED' and guard.get('collision') is not None)
        )
        if blocked and node.moving and node.mode in ('SEARCH', 'FOLLOW'):
            if self.blocked_since is None:
                self.blocked_since = now
            if not self.active and now - self.blocked_since >= 0.50:
                self.begin(node, now, guard['reason'])
        else:
            self.blocked_since = None
        return False

    def search(self, node, now, state, pose):
        """Return-center owns search until actual arrival AND forward heading."""
        if not self.active:
            return False
        node.search_tick(now, state, pose)
        if not node.search_nav.center.due:
            self.active = False
            self.cause = None
            self.hold_key = None
            # Discard a temporary SDK target acquired during the return. The
            # next fresh detection can be selected normally after recovery.
            node.lock.reset()
            node.target_history.clear()
            node.event('RECOVERY_COMPLETE_SEARCH_RESUMED', pose=list(pose))
        return True

    def status(self):
        return dict(
            protocol='PEOPLE_CENTER_RECOVERY_V1',
            active=self.active,
            cause=self.cause,
            hold_episode=None if self.hold_key is None else self.hold_key[1],
            service_pending=self.future is not None,
            last_reply=self.last_reply,
            service_age_s=(
                None if self.future is None else max(0.0, time.monotonic() - self.request_at)
            ),
        )
