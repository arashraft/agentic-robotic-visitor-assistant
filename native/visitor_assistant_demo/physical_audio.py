"""Shared serial-bound duplex recovery; optional physical cancellation gate."""

import json
from pathlib import Path
import time
from .duplex_recovery import DuplexRecovery, SystemBackend, RecoveryCanceled, SERIAL
from .audio_output import emit

HEALTH_TIMEOUT = 40


class PhysicalBackend(SystemBackend):
    def __init__(self, serial=SERIAL):
        super().__init__(serial)
        self.cancel_file = None

    def cancel_requested(self):
        return self.cancel_file is not None and self.cancel_file.exists()

    def profile(self, card, profile):
        if self.cancel_requested():
            raise RecoveryCanceled('AUDIO_CANCELED_BEFORE_PROFILE')
        return super().profile(card, profile)

    def unload(self, plan):
        if self.cancel_requested():
            raise RecoveryCanceled('AUDIO_CANCELED_BEFORE_REPROBE')
        return super().unload(plan)

    # After a successful unload, the bounded load must finish even if a visual
    # cancellation arrives. It restores the device; it does not play or route
    # speech. The next PCM/recording operation still obeys the cancel flag.


def prepare(root, recovery=None):
    """Before the mission is armed: restore both endpoints, then warm speech."""
    selection = Path(root) / 'runtime/visitor_assistant_demo/audio_output.json'
    if selection.is_file():
        speaker = json.loads(selection.read_text()).get('speaker', '')
        if speaker and SERIAL not in speaker:
            raise RuntimeError('Physical duplex recovery requires the configured EMEET speaker')
    if recovery is None:
        recovery = DuplexRecovery(PhysicalBackend(), emit)
    deadline = time.monotonic() + 35.0
    while True:
        result = recovery.tick()
        if result.get('ready'):
            return recovery, result
        if time.monotonic() >= deadline:
            raise RuntimeError('EMEET_DUPLEX_NOT_READY_BEFORE_MISSION: ' + json.dumps(result))
        time.sleep(1.0)


def attach(speech, recovery, ready, cancel_file=None):
    recovery.backend.cancel_file = Path(cancel_file) if cancel_file is not None else None
    speech.visitor_duplex_recovery = recovery
    speech.devices.update(speaker=ready['speaker'], microphone=ready['microphone'])
    speech.mic.source = ready['microphone']


def health(speech):
    recovery = speech.visitor_duplex_recovery
    result = recovery.tick()
    if result.get('ready'):
        # Keep the original configured identity in speech.devices for output
        # recovery. Only the active recorder follows the verified new endpoint.
        speech.mic.source = result['microphone']
    else:
        result.setdefault('error', 'EMEET_DUPLEX_' + result.get('state', 'NOT_READY'))
    return result


def before_listen(speech):
    ready = health(speech)
    if ready.get('ready'):
        return None
    return dict(
        text='',
        confident=False,
        asr_s=0.0,
        duplex=ready,
        audio_event=(
            'CAPTURE_CANCELED' if ready.get('state') == 'AUDIO_CANCELED' else 'DEVICE_ERROR'
        ),
        reason=ready['error'],
    )


def after_listen(speech, result):
    if result.get('audio_event') in ('DEVICE_ERROR', 'CAPTURE_CANCELED'):
        speech.visitor_duplex_recovery.invalidate_pcm()
    return result
