"""Bounded recovery of one configured PulseAudio device; no global audio reset."""

import json
import os
from pathlib import Path
import re
import time
import uuid

REVISION = 'GO1_AUDIO_RECOVERY'
WAIT_SECONDS = 10.0


class RecoveryCanceled(RuntimeError):
    pass


def device_part(name, prefix):
    if not name.startswith(prefix) or '.' not in name[len(prefix) :]:
        return None
    return name[len(prefix) :].rsplit('.', 1)[0]


def card_rows(text):
    """LC_ALL=C fallback for PulseAudio versions without JSON output."""
    result = []
    for block in re.split(r'(?m)^Card #', text)[1:]:
        lines = block.splitlines()
        row = dict(index=int(lines[0]), profiles={}, properties={})
        in_profiles = False
        for line in lines[1:]:
            s = line.strip()
            if s.startswith('Name: '):
                row['name'] = s[6:]
            if s.startswith('Active Profile: '):
                row['active_profile'] = s[16:].strip('<>')
            if s == 'Profiles:':
                in_profiles = True
                continue
            if in_profiles:
                m = re.match(
                    r'([^ ]+): .*\(sinks: (\d+), sources: (\d+), priority: (\d+), available: (\w+)\)',
                    s,
                )
                if m:
                    name, sinks, sources, priority, available = m.groups()
                    row['profiles'][name] = dict(
                        name=name,
                        sinks=int(sinks),
                        sources=int(sources),
                        priority=int(priority),
                        available=available,
                    )
                    continue
                if s and not line.startswith('\t\t'):
                    in_profiles = False
            m = re.match(r'([\w.]+) = "(.*)"$', s)
            if m:
                row['properties'][m[1]] = m[2]
        result.append(row)
    return result


def profiles(card):
    raw = card.get('profiles', {})
    if isinstance(raw, dict):
        return [dict(value, name=name) for name, value in raw.items() if isinstance(value, dict)]
    return [x for x in raw if isinstance(x, dict)] if isinstance(raw, list) else []


def choose_profile(card, speaker, microphone):
    """Restore an input-only/off card without dropping its configured microphone.

    Never toggle a working output profile off/on. Prefer the configured output;
    a single alternative output is allowed only on this exact same ALSA card.
    """
    active = card.get('active_profile', '')
    if isinstance(active, dict):
        active = active.get('name', '')
    current = next((p for p in profiles(card) if p.get('name') == active), None)
    if active != 'off' and (current is None or int(current.get('sinks', 0)) > 0):
        return None, 'OUTPUT_PROFILE_PRESENT_OR_UNKNOWN'
    expected_device = device_part(speaker, 'alsa_output.')
    input_device = device_part(microphone, 'alsa_input.')
    required = {p for p in str(active).split('+') if p.startswith('input:')}
    if input_device == expected_device:
        required.add('input:' + microphone.rsplit('.', 1)[1])
    elif not required:
        # If the card has capture support but the expected input is unknown,
        # do not guess a profile that might disable or rename that microphone.
        if any(int(p.get('sources', 0)) > 0 for p in profiles(card)):
            return None, 'MICROPHONE_PROFILE_UNKNOWN'
    candidates = []
    for p in profiles(card):
        if p.get('available') in ('no', False) or int(p.get('sinks', 0)) < 1:
            continue
        parts = set(p.get('name', '').split('+'))
        if not required.issubset(parts):
            continue
        if required and int(p.get('sources', 0)) < 1:
            continue
        # Do not introduce extra capture profiles either.
        if {x for x in parts if x.startswith('input:')} != required:
            continue
        candidates.append(p)
    exact = [
        p for p in candidates if 'output:' + speaker.rsplit('.', 1)[-1] in p['name'].split('+')
    ]
    selected = exact if exact else candidates
    if len(selected) != 1:
        return None, 'NO_UNAMBIGUOUS_DUPLEX_PROFILE'
    return selected[0]['name'], 'RESTORE_SAME_CARD_OUTPUT'


class Recovery:
    def __init__(self, seconds=WAIT_SECONDS):
        self.seconds = seconds
        self.deadline = None
        self.began = None
        self.profile_attempts = set()
        self.snapshot = {}
        self.events = []
        self.transport_retries = 0

    def check_cancel(self, cancel_file):
        if cancel_file is not None and cancel_file.exists():
            raise RecoveryCanceled('AUDIO_CANCELED')

    def resolve(self, speech, cancel_file=None):
        from .audio_output import preferred_sink, pulse_rows, select_sink, command, emit

        name = preferred_sink(speech)
        mic = speech.devices.get('microphone', '')
        expected = device_part(name, 'alsa_output.')
        card_name = 'alsa_card.' + expected if expected is not None else None
        while True:
            self.check_cancel(cancel_file)
            try:
                sinks = pulse_rows('sinks', deadline=self.deadline or time.monotonic() + 1.0)
                self.snapshot['sinks'] = sinks
                row = select_sink(sinks, name)
                if self.profile_attempts and device_part(mic, 'alsa_input.') == expected:
                    sources = pulse_rows('sources', deadline=self.deadline)
                    self.snapshot['sources'] = sources
                    if not any(x.get('name') == mic for x in sources):
                        raise RuntimeError('MICROPHONE_RESTORE_PENDING')
                if self.began is not None:
                    emit(
                        'AUDIO_DEVICE_RETURNED',
                        speaker=row['name'],
                        waited_s=round(time.monotonic() - self.began, 3),
                    )
                return row
            except RuntimeError as exc:
                last_error = str(exc)
                # Multiple sinks on the same device are not a disconnect.
                same = [
                    r
                    for r in self.snapshot.get('sinks', [])
                    if expected is not None
                    and device_part(r.get('name', ''), 'alsa_output.') == expected
                ]
                if len(same) > 1 and not any(r.get('name') == name for r in same):
                    raise RuntimeError(
                        'SPEAKER_AMBIGUOUS: select an exact profile; ' + last_error
                    ) from exc
            if self.began is None:
                self.began = time.monotonic()
                self.deadline = self.began + self.seconds
                emit('AUDIO_RECOVERY_WAIT', seconds=self.seconds, speaker=name, error=last_error)
            if time.monotonic() >= self.deadline:
                self.snapshot.update(
                    reason='RECOVERY_TIMEOUT',
                    last_error=last_error,
                    speaker=name,
                    microphone=mic,
                    expected_card=card_name,
                )
                raise RuntimeError('SPEAKER_RECOVERY_TIMEOUT: ' + last_error)
            try:
                cards = pulse_rows('cards', deadline=self.deadline)
                self.snapshot['cards'] = cards
                matches = [c for c in cards if c.get('name') == card_name]
                self.snapshot['device_state'] = (
                    'CARD_PRESENT_OUTPUT_MISSING' if len(matches) == 1 else 'CARD_NOT_IN_PULSEAUDIO'
                )
                if len(matches) == 1 and card_name not in self.profile_attempts:
                    profile, reason = choose_profile(matches[0], name, mic)
                    self.snapshot['profile_reason'] = reason
                    if profile:
                        self.check_cancel(cancel_file)
                        self.profile_attempts.add(card_name)
                        action = dict(card=card_name, profile=profile, microphone=mic)
                        self.events.append(action)
                        emit('AUDIO_RESTORE_DUPLEX_PROFILE', **action)
                        remaining = self.deadline - time.monotonic()
                        if remaining <= 0:
                            continue
                        command(
                            ['pactl', 'set-card-profile', card_name, profile],
                            timeout=min(1.0, remaining),
                        )
            except RuntimeError as exc:
                self.snapshot['card_error'] = str(exc)
            self.check_cancel(cancel_file)
            time.sleep(max(0.0, min(0.2, self.deadline - time.monotonic())))

    def report(self):
        return dict(
            waited=self.began is not None,
            elapsed_s=0.0 if self.began is None else round(time.monotonic() - self.began, 3),
            profile_attempts=self.events,
            transport_retries=self.transport_retries,
            last_observation=self.snapshot,
        )


def read_text(path):
    try:
        return Path(path).read_text(errors='replace').strip()[:20000]
    except OSError as exc:
        return 'UNAVAILABLE: ' + str(exc)


def system_snapshot():
    """No subprocesses, resets, recordings, or privileged sysfs writes."""
    cards = read_text('/proc/asound/cards')
    usb = []
    for card in sorted(Path('/sys/class/sound').glob('card[0-9]*')):
        try:
            target = (card / 'device').resolve()
            for parent in (target, *target.parents):
                if (parent / 'idVendor').is_file() and (parent / 'idProduct').is_file():
                    usb.append(
                        dict(
                            card=card.name,
                            path=str(parent),
                            **{
                                k: read_text(parent / k)
                                for k in (
                                    'idVendor',
                                    'idProduct',
                                    'manufacturer',
                                    'product',
                                    'serial',
                                    'power/control',
                                    'power/runtime_status',
                                    'power/autosuspend_delay_ms',
                                )
                            },
                        )
                    )
                    break
        except OSError:
            continue
    return dict(alsa_cards=cards, usb_audio_devices=usb)


def save_failure(speech, recovery, error):
    from .audio_output import emit, preferred_sink

    report = dict(
        revision=REVISION,
        time_unix_s=time.time(),
        error=error,
        speaker=preferred_sink(speech),
        microphone=speech.devices.get('microphone'),
        recovery=recovery.report(),
        system=system_snapshot(),
    )
    root = getattr(speech, 'visitor_audio_root', None)
    path = None
    if root is not None:
        try:
            directory = Path(root) / 'runtime/visitor_assistant_demo/audio_failures'
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / (
                time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8] + '.json'
            )
            with path.open('x') as stream:
                json.dump(report, stream, indent=2)
            path.chmod(0o600)
        except OSError as exc:
            emit('AUDIO_DIAGNOSTIC_SAVE_FAILED', error=str(exc))
            path = None
    emit('AUDIO_DEVICE_DIAGNOSTIC', **report)
    return str(path) if path is not None else None
