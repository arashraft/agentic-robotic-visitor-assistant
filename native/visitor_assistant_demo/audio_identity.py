"""Match the selected EMEET microphone/speaker by serial and owner."""

import json
import os
from pathlib import Path
import subprocess
import time
from datetime import datetime, timezone


def stamp():
    return dict(
        utc=datetime.now(timezone.utc).isoformat(), wall_s=time.time(), monotonic_s=time.monotonic()
    )


def read_small(path):
    try:
        return Path(path).read_text(errors='replace').strip()[:20000]
    except OSError:
        return None


def rows(kind):
    try:
        result = subprocess.run(
            ['pactl', '--format=json', 'list', kind],
            capture_output=True,
            text=True,
            timeout=1.0,
            env=dict(os.environ, LC_ALL='C'),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError('AUDIO_QUERY_TIMEOUT: ' + kind) from exc
    if result.returncode:
        raise RuntimeError('AUDIO_QUERY_FAILED: ' + kind + ': ' + result.stderr[:300])
    value = json.loads(result.stdout)
    if not isinstance(value, list):
        raise ValueError('pactl did not return a list: ' + kind)
    return value


def serial_matches(properties, serial):
    value = str(properties.get('device.serial', ''))
    return (
        bool(serial)
        and (value == serial or value.endswith('_' + serial))
        and str(properties.get('device.vendor.id', '')).lower() == '328f'
        and str(properties.get('device.product.id', '')).lower() == '0109'
    )


def summarize(cards, sinks, sources, serial, usb):
    matches = [c for c in cards if serial_matches(c.get('properties', {}), serial)]
    if len(matches) > 1:
        return dict(state='AMBIGUOUS_SAME_SERIAL_CARDS', cards=[c.get('name') for c in matches])
    if not matches:
        return dict(state='USB_PRESENT_CARD_MISSING' if usb else 'USB_DEVICE_MISSING')
    card = matches[0]
    # Use this observation's owner-module ID, never a saved ALSA/card/sink index.
    owner = str(card.get('owner_module', ''))

    def belongs(row):
        p = row.get('properties', {})
        return bool(
            owner
            and owner not in ('None', '4294967295')
            and str(row.get('owner_module', '')) == owner
            and serial_matches(p, serial)
        )

    outputs = [r for r in sinks if belongs(r)]
    inputs = [
        r
        for r in sources
        if belongs(r)
        and not r.get('name', '').endswith('.monitor')
        and r.get('monitor_of_sink') in (None, '', 4294967295, '4294967295')
    ]
    state = (
        'DUPLEX_READY'
        if len(outputs) == len(inputs) == 1
        else (
            'AMBIGUOUS_ENDPOINTS'
            if len(outputs) > 1 or len(inputs) > 1
            else (
                'CARD_PRESENT_NO_ENDPOINTS'
                if not outputs and not inputs
                else 'MICROPHONE_MISSING' if not inputs else 'SPEAKER_MISSING'
            )
        )
    )
    return dict(
        state=state,
        serial=serial,
        card=card.get('name'),
        card_index=card.get('index'),
        owner_module=owner,
        alsa_card=card.get('properties', {}).get('alsa.card'),
        active_profile=card.get('active_profile'),
        profiles=card.get('profiles', {}),
        speakers=[
            dict(name=r.get('name'), index=r.get('index'), state=r.get('state'), mute=r.get('mute'))
            for r in outputs
        ],
        microphones=[
            dict(name=r.get('name'), index=r.get('index'), state=r.get('state'), mute=r.get('mute'))
            for r in inputs
        ],
        note='Observed candidate endpoints only; no routing or audio reset performed.',
    )


def usb_state(serial, base=Path('/sys/bus/usb/devices')):
    found = []
    for dev in base.iterdir():
        if ':' in dev.name or not (dev / 'idVendor').is_file():
            continue
        if (
            (read_small(dev / 'idVendor') or '').lower() != '328f'
            or (read_small(dev / 'idProduct') or '').lower() != '0109'
            or (read_small(dev / 'serial') or '') != serial
        ):
            continue

        def info(p):
            return dict(
                path=str(p),
                **{
                    n: read_small(p / n)
                    for n in ('devnum', 'busnum', 'speed', 'power/control', 'power/runtime_status')
                },
            )

        parent = dev.resolve().parent
        found.append(
            dict(
                info(dev),
                serial=serial,
                parent=info(parent) if (parent / 'idVendor').is_file() else None,
            )
        )
    return found
