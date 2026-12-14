"""Explicit, bounded PulseAudio output shared by stationary and robot speech.

Output-monitor evidence proves digital output, not sound from a loudspeaker.
No microphone recording, models, navigation or dialogue decisions live here.
"""

from array import array
import json
import math
import os
from pathlib import Path
import re
import selectors
import subprocess
import sys
import tempfile
import time
import uuid
import wave

REVISION = 'GO1_AUDIO_PLAYBACK'


def emit(event, **values):
    print(event + ' ' + json.dumps(values, ensure_ascii=False), file=sys.stderr, flush=True)


def command(arguments, timeout=3):
    try:
        result = subprocess.run(
            arguments,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=dict(os.environ, LC_ALL='C'),
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError('AUDIO_COMMAND_FAILED: ' + str(arguments[0]) + ': ' + str(exc)) from exc
    if result.returncode:
        raise RuntimeError(
            'AUDIO_COMMAND_FAILED: ' + ' '.join(arguments[:4]) + ': ' + result.stderr.strip()[:500]
        )
    return result.stdout


def text_rows(text):
    """Older pactl releases without JSON output; LC_ALL=C is required."""
    result = []
    for block in re.split(r'(?m)^(?:Sink|Source)(?: Input| Output)? #', text)[1:]:
        lines = block.splitlines()
        row = {'index': int(lines[0]), 'properties': {}}
        fields = {
            'Name': 'name',
            'Description': 'description',
            'State': 'state',
            'Monitor Source': 'monitor_source',
            'Sink': 'sink',
        }
        for line in lines[1:]:
            stripped = line.strip()
            for label, key in fields.items():
                if stripped.startswith(label + ': '):
                    row[key] = stripped[len(label) + 2 :]
            if stripped.startswith('Mute: '):
                row['mute'] = stripped[6:] == 'yes'
            if stripped.startswith('Volume: '):
                row['volume'] = {
                    str(i): {'value_percent': x + '%'}
                    for i, x in enumerate(re.findall(r'(\d+)%', stripped))
                }
            match = re.match(r'([\w.]+) = "(.*)"$', stripped)
            if match:
                row['properties'][match[1]] = match[2]
        result.append(row)
    return result


def pulse_rows(kind, deadline=None):
    def run(arguments):
        remaining = 3.0 if deadline is None else min(1.0, deadline - time.monotonic())
        if remaining <= 0:
            raise RuntimeError('AUDIO_QUERY_DEADLINE')
        return command(arguments, timeout=remaining)

    try:
        value = json.loads(run(['pactl', '--format=json', 'list', kind]))
        if not isinstance(value, list):
            raise ValueError('Expected list')
        return value
    except (RuntimeError, ValueError):
        raw = run(['pactl', 'list', kind])
        if kind == 'cards':
            from .audio_recovery import card_rows

            return card_rows(raw)
        return text_rows(raw)


def volume(row):
    values = []
    for item in row.get('volume', {}).values():
        if 'value' in item:
            values.append(float(item['value']) / 65536.0)
        elif 'value_percent' in item:
            values.append(float(item['value_percent'].rstrip('%')) / 100.0)
    return max(values) if values else None


def select_sink(rows, name):
    """Exact device or one changed profile of that same ALSA device only."""
    exact = [r for r in rows if r.get('name') == name]
    if len(exact) == 1:
        return exact[0]
    if name.startswith('alsa_output.'):
        device = name.rsplit('.', 1)[0] + '.'
        matches = [r for r in rows if r.get('name', '').startswith(device)]
        if len(matches) == 1:
            emit('AUDIO_SAME_DEVICE_PROFILE', previous=name, current=matches[0]['name'])
            return matches[0]
    raise RuntimeError(
        'SPEAKER_MISSING_OR_AMBIGUOUS: '
        + name
        + '; available='
        + ', '.join(r.get('name', '') for r in rows)
    )


def configure(speech, root):
    speech.visitor_audio_root = Path(root)


def preferred_sink(speech):
    root = getattr(speech, 'visitor_audio_root', None)
    if root is not None:
        path = root / 'runtime/visitor_assistant_demo/audio_output.json'
        if path.exists():
            value = json.loads(path.read_text())
            if value.get('speaker'):
                return str(value['speaker'])
    return str(speech.devices['speaker'])


def devices(speech):
    from .audio_recovery import system_snapshot

    return dict(
        revision=REVISION,
        selected_speaker=preferred_sink(speech),
        selected_microphone=speech.devices['microphone'],
        sinks=pulse_rows('sinks'),
        sources=pulse_rows('sources'),
        cards=pulse_rows('cards'),
        system=system_snapshot(),
    )


def ready_sink(speech, cancel_file=None, recovery=None):
    from .audio_recovery import Recovery

    recovery = recovery if recovery is not None else Recovery()
    row = recovery.resolve(speech, cancel_file)
    name = row['name']
    repairs = []
    # Recover only the explicitly selected speech device; leave defaults alone.
    if row.get('mute') is True:
        command(['pactl', 'set-sink-mute', name, '0'])
        repairs.append('UNMUTED_SELECTED_SPEAKER')
    if volume(row) == 0:
        command(['pactl', 'set-sink-volume', name, '50%'])
        repairs.append('ZERO_SPEAKER_VOLUME_TO_50_PERCENT')
    if repairs:
        emit('AUDIO_DEVICE_RECOVERY', speaker=name, repairs=repairs)
        row = select_sink(pulse_rows('sinks'), name)
    if row.get('mute') or volume(row) == 0:
        raise RuntimeError('SPEAKER_STILL_MUTED_OR_ZERO_VOLUME: ' + name)
    monitor = row.get('monitor_source_name') or row.get('monitor_source')
    row['monitor_source'] = None if monitor is None or monitor == '' else str(monitor)
    return row, repairs


def pcm_stats(raw):
    values = array('h', raw[: len(raw) // 2 * 2])
    if sys.byteorder != 'little':
        values.byteswap()
    n = len(values)
    return dict(
        samples=n,
        peak=max(map(abs, values), default=0),
        rms=math.sqrt(sum(x * x for x in values) / max(n, 1)) / 32768.0,
    )


def prepare_wav(source, target):
    with wave.open(str(source), 'rb') as f:
        rate, channels, width, frames = (
            f.getframerate(),
            f.getnchannels(),
            f.getsampwidth(),
            f.getnframes(),
        )
        if width != 2 or channels not in (1, 2) or not 8000 <= rate <= 96000:
            raise RuntimeError('INVALID_TTS_WAV_FORMAT')
        duration = frames / rate
        if not 0.03 <= duration <= 75:
            raise RuntimeError('INVALID_TTS_WAV_DURATION: ' + str(duration))
        raw = f.readframes(frames)
    if len(raw) != frames * channels * width:
        raise RuntimeError('TRUNCATED_TTS_WAV')
    stats = pcm_stats(raw)
    if stats['peak'] < 2:
        raise RuntimeError('TTS_GENERATED_SILENCE')
    # Small lead/tail prevents the beginning/end being lost when a USB sink wakes.
    with wave.open(str(target), 'wb') as f:
        f.setnchannels(channels)
        f.setsampwidth(width)
        f.setframerate(rate)
        f.writeframes(
            b'\0' * (round(rate * 0.12) * channels * width)
            + raw
            + b'\0' * (round(rate * 0.15) * channels * width)
        )
    return dict(duration_s=duration, sample_rate=rate, channels=channels, **stats)


def stop(process):
    if process is None:
        return
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=0.5)


def canceled(cancel_file):
    return cancel_file is not None and cancel_file.exists()


def repair_own_stream(player, stream_name, sink):
    for row in pulse_rows('sink-inputs'):
        props = row.get('properties', {})
        if (
            str(props.get('application.process.id')) != str(player.pid)
            or props.get('media.name') != stream_name
        ):
            continue
        if str(row.get('sink')) != str(sink['index']):
            # PulseAudio can migrate a live stream when its USB sink vanishes.
            # Stop that stream before inspecting/recovering the selected device.
            stop(player)
            raise RuntimeError(
                'PLAYBACK_ROUTED_TO_WRONG_SINK: expected_index='
                + str(sink['index'])
                + '; observed_index='
                + str(row.get('sink'))
                + '; selected_name='
                + sink['name']
            )
        repairs = []
        if row.get('mute'):
            command(['pactl', 'set-sink-input-mute', str(row['index']), '0'])
            repairs.append('UNMUTED_OWN_STREAM')
        if volume(row) == 0:
            command(['pactl', 'set-sink-input-volume', str(row['index']), '100%'])
            repairs.append('RESTORED_OWN_STREAM_VOLUME')
        if repairs:
            emit('AUDIO_STREAM_RECOVERY', stream=stream_name, repairs=repairs)
        return True
    return False


def play_file(path, sink, cancel_file=None, verify_monitor=False):
    """Normal playback is one paplay process; monitor capture is diagnostic only."""
    player = monitor = reader = None
    chunks = []
    started = None
    stream_seen = False
    stream_name = 'go1-visitor-' + uuid.uuid4().hex
    with wave.open(str(path), 'rb') as f:
        duration = f.getnframes() / f.getframerate()
    with tempfile.TemporaryFile() as errors:
        try:
            if canceled(cancel_file):
                return dict(canceled=True, playback_ok=False)
            if verify_monitor:
                if not sink.get('monitor_source'):
                    raise RuntimeError('SPEAKER_HAS_NO_MONITOR')
                monitor = subprocess.Popen(
                    [
                        'parec',
                        '--device=' + str(sink['monitor_source']),
                        '--format=s16le',
                        '--rate=16000',
                        '--channels=1',
                        '--raw',
                        '--client-name=go1-output-monitor',
                    ],
                    stdout=subprocess.PIPE,
                    stderr=errors,
                )
                reader = selectors.DefaultSelector()
                reader.register(monitor.stdout, selectors.EVENT_READ)
            # Start the monitor before the player; the WAV includes startup padding.
            if canceled(cancel_file):
                return dict(canceled=True, playback_ok=False)
            started = time.monotonic()
            player = subprocess.Popen(
                [
                    'paplay',
                    '--device=' + sink['name'],
                    '--volume=65536',
                    '--client-name=go1-visitor-speech',
                    '--stream-name=' + stream_name,
                    str(path),
                ],
                stdout=subprocess.DEVNULL,
                stderr=errors,
            )
            deadline = started + duration + 6.0
            next_check = started
            finished = None
            while True:
                now = time.monotonic()
                if canceled(cancel_file):
                    return dict(
                        canceled=True,
                        playback_ok=False,
                        playback_requested_mono=started,
                        playback_s=now - started,
                        speaker=sink['name'],
                    )
                if now >= deadline:
                    raise RuntimeError('PLAYBACK_TIMEOUT')
                if monitor is not None and monitor.poll() is not None:
                    raise RuntimeError('OUTPUT_MONITOR_EXITED')
                if now >= next_check and player.poll() is None:
                    stream_seen = repair_own_stream(player, stream_name, sink) or stream_seen
                    next_check = now + 0.2
                for key, _ in reader.select(0.03) if reader is not None else []:
                    block = os.read(key.fileobj.fileno(), 65536)
                    if not block:
                        raise RuntimeError('OUTPUT_MONITOR_EOF')
                    chunks.append(block)
                    if sum(map(len, chunks)) > 16000 * 2 * 85:
                        raise RuntimeError('OUTPUT_MONITOR_LIMIT')
                if reader is None:
                    time.sleep(0.03)
                if player.poll() is not None:
                    if player.returncode:
                        raise RuntimeError('PAPLAY_EXIT_' + str(player.returncode))
                    if finished is None:
                        finished = time.monotonic()
                    if time.monotonic() - finished >= 0.12:
                        break
            stats = pcm_stats(b''.join(chunks))
            if verify_monitor and (stats['samples'] < 320 or stats['peak'] < 2):
                raise RuntimeError('NO_SIGNAL_ON_SELECTED_OUTPUT_MONITOR')
            return dict(
                playback_ok=True,
                canceled=False,
                speaker=sink['name'],
                monitor_source=sink['monitor_source'] if verify_monitor else None,
                monitor=stats if verify_monitor else None,
                stream_seen=stream_seen,
                playback_requested_mono=started,
                playback_s=time.monotonic() - started,
                evidence=(
                    'SELECTED_SINK_DIGITAL_SIGNAL'
                    if verify_monitor
                    else 'EXPLICIT_PAPLAY_COMPLETED'
                ),
                acoustic_verified=False,
            )
        except (OSError, RuntimeError) as exc:
            stop(player)
            stop(monitor)
            errors.seek(0)
            detail = errors.read(2000).decode(errors='replace').strip()
            raise RuntimeError(str(exc) + (': ' + detail if detail else '')) from exc
        finally:
            stop(player)
            stop(monitor)
            if reader is not None:
                reader.close()
            if monitor is not None and monitor.stdout:
                monitor.stdout.close()


def say(speech, text, cancel_file=None, chunk_limit=1100):
    from .stationary import speech_chunks
    from .audio_recovery import Recovery, RecoveryCanceled, save_failure

    recovery = Recovery()
    began = time.monotonic()
    tts_s = playback_s = 0.0
    first = None
    spoken = []
    reports = []
    result = dict(
        playback_ok=False,
        canceled=False,
        spoken='',
        tts_s=0.0,
        playback_s=0.0,
        playback_requested_mono=None,
        revision=REVISION,
        acoustic_verified=False,
        chunk_limit=chunk_limit,
    )
    try:
        if not isinstance(text, str):
            raise ValueError('Speech text must be a string')
        if type(chunk_limit) is not int or not 120 <= chunk_limit <= 1100:
            raise ValueError('Invalid speech chunk limit')
        for chunk in speech_chunks(text, limit=chunk_limit) if text.strip() else []:
            if canceled(cancel_file):
                result['canceled'] = True
                break
            sink, repairs = ready_sink(speech, cancel_file, recovery)
            if canceled(cancel_file):
                result['canceled'] = True
                break
            tts_start = time.monotonic()
            source = Path(speech.synthesize(chunk))
            with tempfile.TemporaryDirectory(
                prefix='visitor_play_', dir=source.parent
            ) as directory:
                path = Path(directory) / 'play.wav'
                wav = prepare_wav(source, path)
                tts_s += time.monotonic() - tts_start
                try:
                    report = play_file(path, sink, cancel_file)
                except RuntimeError as exc:
                    # Replay this WAV once after an observed disconnect or
                    # selected-device re-enumeration. Never accept a fallback
                    # speaker, and never resubmit the question to the model.
                    if recovery.transport_retries:
                        raise
                    replay = False
                    try:
                        rows = pulse_rows('sinks', deadline=time.monotonic() + 1.0)
                        returned = select_sink(rows, preferred_sink(speech))
                        replay = 'WRONG_SINK' in str(exc) and str(returned['index']) != str(
                            sink['index']
                        )
                    except RuntimeError:
                        replay = True
                    if replay:
                        recovery.transport_retries += 1
                        emit(
                            'AUDIO_REPLAY_AFTER_DISCONNECT',
                            text=chunk,
                            note='Replay the current chunk from its beginning; previous completed chunks are retained.',
                        )
                        sink, extra = ready_sink(speech, cancel_file, recovery)
                        repairs += extra
                        report = play_file(path, sink, cancel_file)
                    else:
                        raise exc
                report.update(wav=wav, repairs=repairs)
            reports.append(report)
            if first is None:
                first = report.get('playback_requested_mono')
            playback_s += report.get('playback_s', 0.0)
            if report.get('canceled'):
                result['canceled'] = True
                break
            spoken.append(chunk)
        result['playback_ok'] = not result['canceled']
        if not result['canceled'] and spoken:
            time.sleep(0.15)
    except RecoveryCanceled:
        result['canceled'] = True
    except (OSError, ValueError, RuntimeError, wave.Error) as exc:
        # A device failure is data, so the resident ASR/LLM worker stays alive.
        result['error'] = type(exc).__name__ + ': ' + str(exc)
        try:
            result['diagnostic_file'] = save_failure(speech, recovery, result['error'])
        except Exception as diagnostic_error:
            result['diagnostic_error'] = str(diagnostic_error)
    result.update(
        spoken=' '.join(spoken),
        tts_s=round(tts_s, 4),
        playback_s=round(playback_s, 4),
        playback_requested_mono=first,
        playback_total_s=time.monotonic() - began,
        chunks=reports,
        recovery=recovery.report(),
        note='Playback status is not a physical audibility measurement; check playback_ok and the hardware test.',
    )
    emit('AUDIO_PLAYBACK_RESULT', **result)
    return result
