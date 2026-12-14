"""Visitor-only endpoint recorder; reuse the installed mic selection and ASR.

Waiting for speech and recording an utterance have independent deadlines. A
quiet window is an input event, not evidence that the visitor has left. This
module does not change audio configuration or supervisor enrollment code.
"""

from array import array
from collections import deque
import math
import os
from pathlib import Path
import selectors
import subprocess
import sys
import tempfile
import time
import wave


class Endpoint:
    """Pure PCM endpoint policy, separated from the PulseAudio subprocess."""

    def __init__(self, rate, channels, chunk_ms, threshold, start_chunks, end_silence, preroll):
        self.rate = rate
        self.channels = channels
        self.chunk_ms = chunk_ms
        self.threshold = threshold
        self.start_chunks = start_chunks
        self.end_silence = end_silence
        self.pre = deque(maxlen=max(start_chunks, 1, round(preroll * 1000 / chunk_ms)))
        self.captured = []
        self.speaking = False
        self.hot = 0
        self.silent_s = 0.0
        self.chunks = 0
        self.hot_total = 0
        self.peak = 0.0
        self.sum_rms = 0.0
        self.speech_at = None

    def feed(self, raw, elapsed):
        values = array('h', raw)
        if sys.byteorder != 'little':
            values.byteswap()
        rms = math.sqrt(sum(v * v for v in values) / max(1, len(values))) / 32768.0
        self.chunks += 1
        self.sum_rms += rms
        self.peak = max(self.peak, rms)
        hot = rms >= self.threshold
        self.hot_total += int(hot)
        if not self.speaking:
            self.pre.append(raw)
            self.hot = self.hot + 1 if hot else 0
            if self.hot >= self.start_chunks:
                self.speaking = True
                self.speech_at = elapsed
                self.captured.extend(self.pre)
        else:
            self.captured.append(raw)
            self.silent_s = 0.0 if hot else self.silent_s + self.chunk_ms / 1000.0
            if self.silent_s + 1e-9 >= self.end_silence:
                return True
        return False

    def diagnostics(self):
        return dict(
            chunks=self.chunks,
            hot_chunks=self.hot_total,
            peak_rms=round(self.peak, 6),
            mean_rms=round(self.sum_rms / max(1, self.chunks), 6),
            threshold=self.threshold,
            speech_started=self.speaking,
            speech_start_s=self.speech_at,
            pcm_seconds=round(self.chunks * self.chunk_ms / 1000.0, 3),
        )


class ConversationMicrophone:
    def __init__(self, microphone):
        for key in (
            'source',
            'rate',
            'channels',
            'chunk_ms',
            'threshold',
            'start_chunks',
            'preroll_seconds',
        ):
            setattr(self, key, getattr(microphone, key))
        self.chunk_samples = self.rate * self.chunk_ms // 1000
        self.chunk_bytes = self.chunk_samples * self.channels * 2
        self.max_seconds = 20.0
        self.wait_seconds = 30.0
        self.end_silence = 1.0
        self.last_capture = {}

    def configure(self, wait_seconds=30.0, threshold=None, end_silence=1.0):
        if not math.isfinite(wait_seconds) or not 2 <= wait_seconds <= 120:
            raise ValueError('Speech wait must be 2-120 seconds')
        if not math.isfinite(end_silence) or not 0.3 <= end_silence <= 3:
            raise ValueError('End silence must be 0.3-3 seconds')
        if threshold is not None:
            if not math.isfinite(threshold) or not 0.00001 <= threshold <= 1:
                raise ValueError('Mic threshold must be 0.00001-1')
            self.threshold = threshold
        self.wait_seconds = wait_seconds
        self.end_silence = end_silence
        return self.settings()

    def settings(self):
        return dict(
            source=self.source,
            threshold=self.threshold,
            speech_wait_s=self.wait_seconds,
            utterance_limit_s=self.max_seconds,
            end_silence_s=self.end_silence,
            sample_rate=self.rate,
            channels=self.channels,
            chunk_ms=self.chunk_ms,
            separate_speech_wait=True,
        )

    def record_utterance(self, output_path, *, debug=False):
        if (
            self.rate != 16000
            or self.channels != 1
            or not 10 <= self.chunk_ms <= 500
            or not 1 <= self.start_chunks <= 10
        ):
            raise RuntimeError('Unsupported microphone PCM settings')
        if not 2 <= self.max_seconds <= 20 or not 0.00001 <= self.threshold <= 1:
            raise RuntimeError('Invalid microphone utterance limit or energy threshold')
        started = time.monotonic()
        proc = None
        reader = None
        recorder_errors = None
        reason = 'CAPTURE_ERROR'
        error = ''
        endpoint = Endpoint(
            self.rate,
            self.channels,
            self.chunk_ms,
            self.threshold,
            self.start_chunks,
            self.end_silence,
            self.preroll_seconds,
        )
        self.last_capture = {}
        try:
            # A file avoids a stderr pipe deadlock while retaining the actual
            # PulseAudio failure. Worker temp files already live on the NVMe.
            recorder_errors = tempfile.TemporaryFile()
            proc = subprocess.Popen(
                [
                    'parec',
                    '--device',
                    self.source,
                    '--format=s16le',
                    '--rate=' + str(self.rate),
                    '--channels=' + str(self.channels),
                    '--raw',
                ],
                stdout=subprocess.PIPE,
                stderr=recorder_errors,
                bufsize=0,
            )
            reader = selectors.DefaultSelector()
            reader.register(proc.stdout, selectors.EVENT_READ)
            buffer = bytearray()
            last_data = started
            while True:
                if getattr(self, 'cancel_file', None) is not None and self.cancel_file.exists():
                    reason = 'CAPTURE_CANCELED'
                    raise RuntimeError('Visual target changed; capture discarded')
                now = time.monotonic()
                elapsed = now - started
                deadline = started + (
                    endpoint.speech_at + self.max_seconds
                    if endpoint.speaking
                    else self.wait_seconds
                )
                if now >= deadline:
                    reason = 'UTTERANCE_LIMIT' if endpoint.speaking else 'NO_SPEECH'
                    break
                if now - last_data >= 5.0:
                    reason = 'CAPTURE_STALLED'
                    raise RuntimeError('Microphone stream produced no PCM frames for five seconds')
                ready = reader.select(min(0.1, max(0.001, deadline - now)))
                if not ready:
                    continue
                raw = os.read(proc.stdout.fileno(), self.chunk_bytes - len(buffer))
                if not raw:
                    reason = 'CAPTURE_EOF'
                    raise RuntimeError('Microphone stream closed before the recording finished')
                last_data = time.monotonic()
                buffer.extend(raw)
                if len(buffer) < self.chunk_bytes:
                    continue
                finished = endpoint.feed(bytes(buffer), last_data - started)
                buffer.clear()
                if finished:
                    reason = 'SPEECH_ENDPOINT'
                    break
            if not endpoint.speaking:
                raise RuntimeError('No speech detected in the waiting window')
            if reason == 'UTTERANCE_LIMIT':
                raise RuntimeError('Utterance reached the recording limit before its endpoint')
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(output_path), 'wb') as out:
                out.setnchannels(self.channels)
                out.setsampwidth(2)
                out.setframerate(self.rate)
                out.writeframes(b''.join(endpoint.captured))
            return output_path
        except (OSError, RuntimeError) as exc:
            error = str(exc)
            if reason not in (
                'NO_SPEECH',
                'CAPTURE_EOF',
                'CAPTURE_STALLED',
                'UTTERANCE_LIMIT',
                'CAPTURE_CANCELED',
            ):
                reason = 'CAPTURE_ERROR'
            raise RuntimeError(error) from exc
        finally:
            self.last_capture = dict(
                self.settings(),
                **endpoint.diagnostics(),
                event=reason,
                capture_s=round(time.monotonic() - started, 4),
                error=error,
            )
            if reader is not None:
                reader.close()
            if proc is not None:
                try:
                    stopping = proc.poll() is None
                    self.last_capture['recorder_stopped_by_us'] = stopping
                    if stopping:
                        proc.terminate()
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=1.0)
                finally:
                    self.last_capture['recorder_returncode'] = proc.poll()
                    if proc.stdout:
                        proc.stdout.close()
            if recorder_errors is not None:
                try:
                    size = recorder_errors.seek(0, os.SEEK_END)
                    recorder_errors.seek(max(0, size - 4096))
                    self.last_capture['recorder_stderr'] = (
                        recorder_errors.read(4096).decode(errors='replace').strip()
                    )
                finally:
                    recorder_errors.close()


def listen(speech, seconds):
    """Retain the installed Whisper decoder, attach even failed-capture timings."""
    started = time.monotonic()
    speech.mic.last_capture = {}
    try:
        result = speech.listen(seconds, 'question')
    except (OSError, RuntimeError) as exc:
        diag = dict(speech.mic.last_capture)
        if diag.get('event') not in (
            'CAPTURE_EOF',
            'CAPTURE_STALLED',
            'CAPTURE_ERROR',
            'CAPTURE_CANCELED',
        ):
            raise
        result = dict(text='', confident=False, reason=type(exc).__name__ + ': ' + str(exc))
    diag = dict(speech.mic.last_capture)
    result['capture'] = diag
    result.setdefault('capture_s', diag.get('capture_s', time.monotonic() - started))
    result.setdefault('asr_s', 0.0)
    event = diag.get('event', 'CAPTURE_ERROR')
    if event in ('CAPTURE_EOF', 'CAPTURE_STALLED', 'CAPTURE_ERROR'):
        event = 'DEVICE_ERROR'
        result.update(text='', confident=False)
    elif event == 'UTTERANCE_LIMIT':
        # Do not answer an incomplete question or approve truncated consent.
        result.update(
            text='',
            confident=False,
            reason='The utterance reached its recording limit; please repeat a shorter question.',
        )
        event = 'UTTERANCE_TRUNCATED'
    elif event == 'CAPTURE_CANCELED':
        result.update(text='', confident=False)
    elif event != 'NO_SPEECH':
        event = (
            'SPEECH'
            if result.get('confident') and result.get('text', '').strip()
            else 'UNCLEAR_SPEECH'
        )
    result['audio_event'] = event
    result['listen_started_mono'] = started
    result['capture_finished_mono'] = started + result['capture_s']
    result['asr_finished_mono'] = time.monotonic()
    return result
