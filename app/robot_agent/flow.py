"""Nonblocking mission flow, with audio delivery receipts and visitor departure."""

from .presence import ClassicFlow


class FastFlow(ClassicFlow):
    def completed(self, op, result, now):
        if op == 'robot_say' and result.get('playback_ok') is True and result.get('outbox_id'):
            # The mission thread, not a worker's old snapshot, supplies this proof.
            proof = self.p.proof()
            if proof is None:
                return super().completed(
                    op,
                    dict(
                        result,
                        playback_ok=False,
                        canceled=True,
                        spoken='',
                        chunks=[],
                        error='Target changed before playback acknowledgement',
                    ),
                    now,
                )
            self.ack_result = result
            self.submit('playback_ack', outbox_id=result['outbox_id'], proof=proof)
            return
        if op == 'playback_ack':
            if result.get('replay'):
                self.submit('robot_say', text=result['text'])
                return
            if result.get('acknowledged') is not True:
                self.fault('UNCONFIRMED_PLAYBACK')
                return
            report = self.ack_result
            self.ack_result = None
            return super().completed('robot_say', report, now)
        if op == 'robot_say' and result.get('playback_ok') is not True:
            # The shared controller retains the exact remaining output. Prevent
            # canceled-last-chunk heuristics from advancing without an ack.
            self.target_audio_interrupted = False
            result = dict(result, spoken='', chunks=[])
        return super().completed(op, result, now)

    def audio_wait(self, op, result, now):
        super().audio_wait(op, result, now)
        if op == 'robot_say':
            self.audio_retry.update(
                text=result.get('remaining_text') or self.last_speech, output_complete=False
            )

    def audio_tick(self, now):
        # Bounded health calls, backoff, and responsive controls replace a fixed
        # two-attempt manual latch. Presence still owns departure/reacquisition.
        if self.audio_retry:
            self.audio_retry['attempts'] = min(self.audio_retry['attempts'], 1)
        super().audio_tick(now)
