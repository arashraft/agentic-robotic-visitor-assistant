"""Laptop round-trip freshness and recoverable motion lease; no ROS dependency."""

import math
import secrets
from collections import deque, Counter


class ChallengeReceiver:
    """Old queued datagrams cannot restore permission after a transport gap.

    The laptop echoes a nonce issued by this receiver within 250 ms. No clock
    synchronization or laptop-generated wall timestamp is used.
    """

    def __init__(self, token):
        self.token = token
        self.sequence = -1
        self.challenges = deque(maxlen=32)
        self.last_issue = -math.inf
        self.peer = None
        self.rejected = 0
        self.rejection_reasons = Counter()
        self.last_round_trip = None
        self.max_round_trip = 0.0

    def receive(self, data, peer, now):
        try:
            fields = data.decode('ascii').strip().split(':')
            if len(fields) != 3 or fields[0] != self.token:
                raise ValueError()
            seq = int(fields[1])
            nonce = fields[2]
            if seq < 0:
                raise ValueError()
        except (ValueError, UnicodeError):
            self.rejected += 1
            self.rejection_reasons['BAD_PACKET'] += 1
            return False, None
        self.challenges = deque((x for x in self.challenges if 0 <= now - x[1] <= 0.25), maxlen=32)
        match = next((t for n, t, p in self.challenges if nonce == n and peer == p), None)
        accepted = seq > self.sequence and match is not None
        if accepted:
            self.sequence = seq
            self.last_round_trip = now - match
            self.max_round_trip = max(self.max_round_trip, self.last_round_trip)
        else:
            self.rejected += 1
            self.rejection_reasons[
                'OLD_SEQUENCE' if seq <= self.sequence else 'NO_FRESH_CHALLENGE'
            ] += 1
        reply = None
        if now - self.last_issue >= 0.05 or peer != self.peer:
            nonce = secrets.token_hex(16)
            self.challenges.append((nonce, now, peer))
            self.last_issue = now
            self.peer = peer
            reply = (self.token + ':Q:' + nonce).encode('ascii')
        return accepted, reply

    def diagnostics(self):
        return dict(
            last_challenge_age_s=self.last_round_trip,
            max_challenge_age_s=self.max_round_trip,
            rejected=self.rejected,
            rejection_reasons=dict(self.rejection_reasons),
        )


class OperatorLink:
    def __init__(self, pause_after=0.60, resume_grace=3.0, reconfirm=0.20):
        if (
            not 0.45 <= pause_after <= 0.80
            or not 1.0 <= resume_grace <= 10.0
            or resume_grace <= pause_after
            or not 0.20 <= reconfirm <= 1.0
        ):
            raise ValueError('Invalid bounded heartbeat timing')
        self.pause_after = pause_after
        self.resume_grace = resume_grace
        self.reconfirm = reconfirm
        self.last = -math.inf
        self.requires_resume = False
        self.recovering = True
        self.run_since = None
        self.good = 0

    def observe(self, now):
        if not math.isfinite(now):
            return
        self.status(now)  # latch a long outage BEFORE a fresh message resets age
        gap = now - self.last
        if gap < 0:
            return
        if gap > 0.20:
            self.run_since = now
            self.good = 0
        self.last = now
        self.good += 1
        if self.run_since is not None and self.good >= 3 and now - self.run_since >= self.reconfirm:
            self.recovering = False

    def status(self, now):
        age = now - self.last
        if math.isfinite(self.last) and age >= self.resume_grace:
            self.requires_resume = True
        if age > self.pause_after:
            self.recovering = True
            self.run_since = None
            self.good = 0
        if self.requires_resume:
            state = 'LINK_RESUME_REQUIRED'
        elif not math.isfinite(self.last):
            state = 'WAITING_LAPTOP_LINK'
        elif age > self.pause_after:
            state = 'LINK_PAUSED'
        elif self.recovering:
            state = 'LINK_RECONFIRMING'
        elif age > 0.25:
            state = 'LINK_DEGRADED'
        else:
            state = 'LINK_READY'
        ready = state in ('LINK_READY', 'LINK_DEGRADED')
        scale = (
            max(0.0, min(1.0, (self.pause_after - age) / (self.pause_after - 0.25)))
            if ready
            else 0.0
        )
        return dict(
            state=state,
            motion_ok=ready,
            requires_resume=self.requires_resume,
            age_s=age if math.isfinite(age) else None,
            scale=scale,
            pause_after_s=self.pause_after,
            resume_grace_s=self.resume_grace,
            reconfirm_s=self.reconfirm,
        )

    def resume(self, now):
        self.status(now)
        if now - self.last > 0.20 or self.recovering:
            return False
        self.requires_resume = False
        return True
