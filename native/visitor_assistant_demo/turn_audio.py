"""Device readiness and saved-output bookkeeping; no dialogue or navigation."""

import time
from .stationary import speech_chunks


def remaining_speech(text, result):
    if not text:
        return None
    limit = result.get('chunk_limit', 1100)
    if type(limit) is not int or not 120 <= limit <= 1100:
        limit = 1100
    parts = speech_chunks(text, limit=limit)
    # Only complete chunks reported by the output wrapper count as delivered.
    # A partially played chunk resumes at its beginning, never mid-word.
    spoken = result.get('spoken', '')
    for count in range(len(parts), 0, -1):
        if spoken == ' '.join(parts[:count]):
            return ' '.join(parts[count:]) or None
    return ' '.join(parts)


def microphone(rows, expected):
    def is_input(row):
        name = row.get('name', '')
        return (
            name
            and not name.endswith('.monitor')
            and row.get('monitor_of_sink') in (None, '', 4294967295, '4294967295')
        )

    rows = [r for r in rows if is_input(r)]
    exact = [r for r in rows if r.get('name') == expected]
    if len(exact) == 1:
        return exact[0]
    if expected.startswith('alsa_input.'):
        prefix = expected.rsplit('.', 1)[0] + '.'
        same = [r for r in rows if r.get('name', '').startswith(prefix)]
        if len(same) == 1:
            return same[0]
    raise RuntimeError('SELECTED_MICROPHONE_MISSING_OR_AMBIGUOUS: ' + expected)


def health(speech):
    """Check selected devices; physical sessions also verify short microphone PCM."""
    if getattr(speech, 'visitor_duplex_recovery', None) is not None:
        from .physical_audio import health as duplex_health

        return duplex_health(speech)
    from .audio_output import ready_sink, pulse_rows, volume
    from .audio_recovery import Recovery

    try:
        sink, repairs = ready_sink(speech, recovery=Recovery(seconds=1.0))
        row = microphone(
            pulse_rows('sources', deadline=time.monotonic() + 1.0), speech.devices['microphone']
        )
        if row.get('mute') or volume(row) == 0:
            raise RuntimeError('SELECTED_MICROPHONE_MUTED_OR_ZERO_VOLUME')
        # Only the recorder's active source changes, after same-device matching.
        # Preserve the configured identity for future recovery and diagnostics.
        speech.mic.source = row['name']
        return dict(
            ready=True,
            speaker=sink['name'],
            microphone=row['name'],
            repairs=repairs,
            pcm_verified=False,
            acoustic_verified=False,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        return dict(ready=False, error=type(exc).__name__ + ': ' + str(exc))


def wait_ready(client, journal, seconds=35.0, health_timeout=40.0):
    """Bounded stationary recovery; no new input or dialogue operation."""
    from .resident_client import AudioOperationError

    deadline = time.monotonic() + seconds
    previous = None
    print(
        'AUDIO_WAIT: keeping this conversation while the selected audio device reconnects. Ctrl+C exits.',
        flush=True,
    )
    while True:
        try:
            result = client.call('audio_health', timeout=health_timeout)
        except AudioOperationError as exc:
            result = dict(ready=False, error=str(exc))
        journal.write('AUDIO_HEALTH', **result)
        status = (result.get('state', 'UNKNOWN'), result.get('error', ''))
        if not result.get('ready') and status != previous:
            print(
                'AUDIO_RECOVERY: ' + status[0] + (' | ' + status[1] if status[1] else ''),
                flush=True,
            )
            previous = status
        if result.get('ready') is True:
            print('AUDIO_RESUMED: selected microphone and speaker are ready.', flush=True)
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
