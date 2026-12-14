"""Trial recovery for one serial-identified EMEET; no global audio restart.

Run only at an idle audio boundary. Reprobe at most once per USB enumeration.
No audio data is saved by the short PCM readiness check.
"""

import json
import os
from pathlib import Path
import re
import select
import shlex
import subprocess
import tempfile
import time

from .audio_identity import rows, serial_matches, summarize, usb_state
from .audio_identity import stamp

SERIAL = 'EM140c8d78cae2a64d'


class RecoveryCanceled(RuntimeError):
    """Cancellation before a card mutation; no attempt has been consumed."""


def command(args, timeout=1.0):
    try:
        result = subprocess.run(
            args, capture_output=True, text=True, timeout=timeout, env=dict(os.environ, LC_ALL='C')
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError('AUDIO_COMMAND_TIMEOUT: ' + args[1]) from exc
    if result.returncode:
        raise RuntimeError('AUDIO_COMMAND_FAILED: ' + (result.stderr or result.stdout)[:500])
    return result.stdout


def module_rows(text):
    # PulseAudio 15 JSON module listings omit index. Short listings include it.
    result = []
    for line in text.splitlines():
        parts = line.split('\t')
        if len(parts) >= 3 and parts[0].isdigit():
            result.append(dict(index=parts[0], name=parts[1], argument=parts[2]))
    return result


def module_plan(card, modules):
    owner = str(card.get('owner_module', ''))
    matches = [m for m in modules if str(m.get('index')) == owner]
    if len(matches) != 1 or matches[0].get('name') != 'module-alsa-card':
        raise RuntimeError('SELECTED_CARD_MODULE_NOT_VERIFIED')
    raw = matches[0].get('argument', '')
    if not raw or len(raw) > 10000 or any(c in raw for c in '\n\r\t'):
        raise RuntimeError('INVALID_CARD_ARGUMENTS')
    opts = {}
    for part in shlex.split(raw):
        key, sep, value = part.partition('=')
        if not sep or key in opts:
            raise RuntimeError('AMBIGUOUS_CARD_ARGUMENTS')
        opts[key] = value
    if (
        opts.get('device_id') != str(card['properties'].get('alsa.card'))
        or opts.get('card_name') != card.get('name')
        or not str(opts.get('device_id', '')).isdigit()
    ):
        raise RuntimeError('CARD_MODULE_IDENTITY_MISMATCH')
    # A concurrent udev reload must fail a duplicate load, never create card.2.
    if 'namereg_fail' in opts:
        if opts['namereg_fail'] not in ('true', 'false', 'yes', 'no', '1', '0'):
            raise RuntimeError('UNRECOGNIZED_NAMEREG_OPTION')
        argument, count = re.subn(
            r'(?<!\S)namereg_fail=(?:"[^"\\]*"|[^\s]+)', 'namereg_fail=true', raw
        )
        if count != 1:
            raise RuntimeError('AMBIGUOUS_NAMEREG_OPTION')
    else:
        argument = raw + ' namereg_fail=true'
    return dict(
        index=owner,
        argument=argument,
        original_argument=raw,
        card_name=card['name'],
        alsa_card=opts['device_id'],
    )


def duplex_profile(card):
    active = card.get('active_profile', '')
    if isinstance(active, dict):
        active = active.get('name', '')
    profiles = card.get('profiles', {})
    if isinstance(profiles, list):
        profiles = {p['name']: p for p in profiles}
    choices = [
        name
        for name, p in profiles.items()
        if p.get('available') not in (False, 'no')
        and int(p.get('sinks', 0)) == 1
        and int(p.get('sources', 0)) == 1
        and 'input:mono-fallback' in name.split('+')
    ]
    if active in choices:
        return active
    output = [p for p in active.split('+') if p.startswith('output:')]
    same = [p for p in choices if all(x in p.split('+') for x in output)] if output else []
    if len(same) == 1:
        return same[0]
    # Known EMEET PCM profiles, both from this card's advertised profile set.
    for name in (
        'output:analog-stereo+input:mono-fallback',
        'output:iec958-stereo+input:mono-fallback',
    ):
        if name in choices:
            return name
    return choices[0] if len(choices) == 1 else None


def usb_generation(usb):
    if len(usb) != 1:
        return None
    d = usb[0]
    if not all(d.get(k) for k in ('path', 'busnum', 'devnum', 'serial')):
        return None
    return tuple(d[k] for k in ('path', 'busnum', 'devnum', 'serial'))


class SystemBackend:
    def __init__(self, serial, sound_root=Path('/sys/class/sound'), alsa_root=Path('/proc/asound')):
        self.serial = serial
        self.sound_root = sound_root
        self.alsa_root = alsa_root

    def cancel_requested(self):
        return False

    def snapshot(self):
        usb = usb_state(self.serial)
        cards, sinks, sources = rows('cards'), rows('sinks'), rows('sources')
        matches = [c for c in cards if serial_matches(c.get('properties', {}), self.serial)]
        return dict(
            usb=usb,
            cards=cards,
            sinks=sinks,
            sources=sources,
            card=matches[0] if len(matches) == 1 else None,
            summary=summarize(cards, sinks, sources, self.serial, usb),
        )

    def alsa_matches(self, card_index, generation):
        if not str(card_index).isdigit() or generation is None:
            return False
        try:
            device = (self.sound_root / ('card' + str(card_index)) / 'device').resolve(strict=True)
            usb = next(p for p in (device, *device.parents) if (p / 'idVendor').is_file())
            if (
                usb != Path(generation[0]).resolve()
                or (usb / 'serial').read_text().strip() != self.serial
                or (usb / 'idVendor').read_text().strip().lower() != '328f'
                or (usb / 'idProduct').read_text().strip().lower() != '0109'
                or (usb / 'devnum').read_text().strip() != generation[2]
            ):
                return False
            return any((self.alsa_root / ('card' + str(card_index))).glob('pcm*c'))
        except (OSError, StopIteration):
            return False

    def idle(self, observation):
        card = observation['card']
        owner = str(card['owner_module'])
        sinks = {
            str(x['index']) for x in observation['sinks'] if str(x.get('owner_module')) == owner
        }
        sources = {
            str(x['index']) for x in observation['sources'] if str(x.get('owner_module')) == owner
        }
        return not any(str(x.get('sink')) in sinks for x in rows('sink-inputs')) and not any(
            str(x.get('source')) in sources for x in rows('source-outputs')
        )

    def modules(self):
        return module_rows(command(['pactl', 'list', 'short', 'modules']))

    def native_pulse(self):
        info = command(['pactl', 'info'])
        return any(line.strip() == 'Server Name: pulseaudio' for line in info.splitlines())

    def profile(self, card, profile):
        command(['pactl', 'set-card-profile', card['name'], profile], timeout=3.0)

    def unload(self, plan):
        command(['pactl', 'unload-module', plan['index']], timeout=3.0)

    def load(self, plan):
        # A single argument preserves PulseAudio's quoting. No shell is used.
        return command(
            ['pactl', 'load-module', 'module-alsa-card', plan['argument']], timeout=5.0
        ).strip()

    def pcm(self, source):
        started = time.monotonic()
        count = 0
        player = None
        with tempfile.TemporaryFile() as errors:
            try:
                player = subprocess.Popen(
                    [
                        'parec',
                        '--device=' + source,
                        '--raw',
                        '--format=s16le',
                        '--rate=16000',
                        '--channels=1',
                        '--latency-msec=50',
                    ],
                    stdout=subprocess.PIPE,
                    stderr=errors,
                )
                while time.monotonic() - started < 1.5 and count < 3200:
                    if self.cancel_requested():
                        break
                    if select.select([player.stdout], [], [], 0.1)[0]:
                        data = os.read(player.stdout.fileno(), 3200 - count)
                        if not data:
                            break
                        count += len(data)
                    elif player.poll() is not None:
                        break
            finally:
                if player is not None:
                    if player.poll() is None:
                        player.terminate()
                        try:
                            player.wait(timeout=0.5)
                        except subprocess.TimeoutExpired:
                            player.kill()
                            player.wait(timeout=0.5)
                    player.stdout.close()
            errors.seek(0)
            canceled = self.cancel_requested()
            return dict(
                ok=count >= 3200 and not canceled,
                canceled=canceled,
                bytes=count,
                seconds=round(time.monotonic() - started, 3),
                error=errors.read(1000).decode(errors='replace'),
                audio_saved=False,
            )


class DuplexRecovery:
    def __init__(self, backend, emit, clock=time.monotonic):
        self.backend = backend
        self.emit = emit
        self.clock = clock
        self.bad_key = None
        self.bad_since = 0.0
        self.verified = None
        self.reprobed = set()
        self.profiles_tried = set()
        self.pending = None
        self.last_pcm = -100.0
        self.last_status = None

    def invalidate_pcm(self):
        self.verified = None

    def result(self, ready=False, state='', **extra):
        result = dict(ready=ready, state=state, **extra)
        label = (ready, state, extra.get('error'))
        if label != self.last_status:
            self.emit('DUPLEX_STATUS', **result)
            self.last_status = label
        return result

    def tick(self):
        try:
            if getattr(self.backend, 'cancel_requested', lambda: False)():
                self.verified = None
                return self.result(state='AUDIO_CANCELED')
            return self._tick()
        except RecoveryCanceled:
            self.verified = None
            return self.result(state='AUDIO_CANCELED')
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            self.verified = None
            return self.result(state='RECOVERY_ERROR', error=type(exc).__name__ + ': ' + str(exc))

    def _tick(self):
        b = self.backend
        o = b.snapshot()
        s = o['summary']
        card = o['card']
        generation = usb_generation(o['usb'])
        if generation is None:
            self.verified = None
            self.bad_key = None
            return self.result(state='WAIT_UNIQUE_EMEET_USB')
        if card is None:
            self.verified = None
            # Compensating reload after an interrupted/failed load. Never unload twice.
            if (
                self.pending
                and self.pending['generation'] == generation
                and self.pending['loads'] < 2
                and self.clock() - self.pending['last_load'] >= 2.0
                and not any(serial_matches(c.get('properties', {}), b.serial) for c in o['cards'])
                and b.alsa_matches(self.pending['plan']['alsa_card'], generation)
            ):
                return self._load_pending()
            return self.result(state=s['state'])
        if not b.alsa_matches(card['properties'].get('alsa.card'), generation):
            self.verified = None
            return self.result(state='WAIT_ALSA_CAPTURE_ON_MATCHING_USB')
        if s['state'] == 'DUPLEX_READY':
            sink, mic = s['speakers'][0], s['microphones'][0]
            if sink.get('mute') or mic.get('mute'):
                self.verified = None
                return self.result(state='EMEET_MUTED', error='Unmute the selected EMEET device')
            key = (
                generation,
                str(card['owner_module']),
                str(sink['index']),
                str(mic['index']),
                mic['name'],
            )
            if self.verified != key:
                if self.clock() - self.last_pcm < 2.0:
                    return self.result(state='WAIT_PCM_RETRY')
                self.last_pcm = self.clock()
                test = b.pcm(mic['name'])
                self.emit('DUPLEX_PCM_CHECK', microphone=mic['name'], **test)
                if not test.get('ok'):
                    self.verified = None
                    # A listed source can still fail at stream creation. Require
                    # repeated failed probes on this same endpoint before the
                    # existing idle, serial-bound, once-per-USB reprobe.
                    failure_key = (
                        generation,
                        str(card['owner_module']),
                        'MICROPHONE_PCM_FAILED',
                        str(mic['index']),
                    )
                    if self.bad_key != failure_key:
                        self.bad_key = failure_key
                        self.bad_since = self.clock()
                        return self.result(state='MICROPHONE_PCM_FAILED', pcm=test)
                    return self._repair(o, generation, 'MICROPHONE_PCM_FAILED', failure_key)
                # Device can change while the short PCM check is running.
                fresh = b.snapshot()
                fs = fresh['summary']
                if (
                    usb_generation(fresh['usb']) != generation
                    or fs['state'] != 'DUPLEX_READY'
                    or fs['owner_module'] != s['owner_module']
                    or fs['microphones'][0]['index'] != mic['index']
                    or fs['speakers'][0]['index'] != sink['index']
                ):
                    return self.result(state='DEVICE_CHANGED_DURING_PCM_CHECK')
                self.verified = key
            self.bad_key = None
            return self.result(
                True,
                'DUPLEX_READY',
                speaker=sink['name'],
                microphone=mic['name'],
                pcm_verified=True,
                acoustic_verified=False,
            )
        self.verified = None
        return self._repair(o, generation, s['state'])

    def _repair(self, o, generation, missing, failure_key=None):
        b = self.backend
        s = o['summary']
        card = o['card']
        if s['state'].startswith('AMBIGUOUS'):
            return self.result(state=s['state'])
        key = failure_key or (generation, str(card['owner_module']), missing)
        if key != self.bad_key:
            self.bad_key = key
            self.bad_since = self.clock()
        if self.clock() - self.bad_since < 2.0:
            return self.result(state='WAIT_USB_SETTLE', missing=missing)
        if not b.idle(o):
            return self.result(state='WAIT_AUDIO_STREAMS_IDLE')
        profile = duplex_profile(card)
        pkey = (generation, str(card['owner_module']), profile)
        if profile and profile != card.get('active_profile') and pkey not in self.profiles_tried:
            # Recheck generation and owner immediately before mutation.
            fresh = b.snapshot()
            if (
                usb_generation(fresh['usb']) != generation
                or fresh['card'] != card
                or not b.idle(fresh)
            ):
                return self.result(state='DEVICE_CHANGED_BEFORE_PROFILE')
            self.profiles_tried.add(pkey)
            self.emit('DUPLEX_RESTORE_PROFILE', card=card['name'], profile=profile)
            try:
                b.profile(card, profile)
            except RecoveryCanceled:
                self.profiles_tried.discard(pkey)
                raise
            return self.result(state='WAIT_DUPLEX_PROFILE')
        if generation in self.reprobed:
            return self.result(state='REPROBE_USED_WAITING_FOR_DUPLEX', missing=missing)
        if not b.native_pulse():
            return self.result(state='UNSUPPORTED_AUDIO_SERVER')
        plan = module_plan(card, b.modules())
        fresh = b.snapshot()
        if (
            usb_generation(fresh['usb']) != generation
            or fresh['card'] != card
            or not b.alsa_matches(plan['alsa_card'], generation)
            or not b.idle(fresh)
            or module_plan(fresh['card'], b.modules()) != plan
        ):
            return self.result(state='DEVICE_CHANGED_BEFORE_REPROBE')
        self.reprobed.add(generation)
        previous_pending = self.pending
        self.pending = dict(generation=generation, plan=plan, loads=0, last_load=-100.0)
        self.emit('DUPLEX_REPROBE_BEGIN', generation=generation, plan=plan)
        try:
            b.unload(plan)
        except RecoveryCanceled:
            self.reprobed.discard(generation)
            self.pending = previous_pending
            raise
        return self._load_pending()

    def _load_pending(self):
        p = self.pending
        b = self.backend
        o = b.snapshot()
        if usb_generation(o['usb']) != p['generation'] or not b.alsa_matches(
            p['plan']['alsa_card'], p['generation']
        ):
            return self.result(state='DEVICE_CHANGED_AFTER_UNLOAD')
        if any(serial_matches(c.get('properties', {}), b.serial) for c in o['cards']):
            return self.result(state='CARD_RETURNED_NO_DUPLICATE_LOAD')
        p['loads'] += 1
        p['last_load'] = self.clock()
        self.emit('DUPLEX_REPROBE_LOAD', attempt=p['loads'], plan=p['plan'])
        index = b.load(p['plan'])
        self.emit('DUPLEX_REPROBE_LOADED', owner_module=index)
        return self.result(state='WAIT_REPROBED_CARD')


def log_writer(run):
    def emit(event, **fields):
        data = dict(stamp(), event=event, **fields)
        with (Path(run) / 'duplex_recovery.jsonl').open('a', buffering=1) as stream:
            stream.write(json.dumps(data) + '\n')
        print(event + ' ' + json.dumps(fields), flush=True)

    return emit
