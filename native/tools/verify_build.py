#!/usr/bin/python3
"""Bind native-gate success to exactly the source/configuration that was tested."""
import argparse
import hashlib
import json
from pathlib import Path
import time


def digest(root):
    h = hashlib.sha256()
    for folder in ('src', 'tools', 'tests'):
        for p in sorted((root / folder).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc':
                h.update(str(p.relative_to(root)).encode())
                h.update(p.read_bytes())
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--record', action='store_true')
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    file = root / 'build_verified.json'
    current = digest(root)
    if a.record:
        file.write_text(
            json.dumps(
                dict(sha256=current, native_gate_passed=True, recorded=time.time()), indent=2
            )
        )
        return
    if not file.exists() or json.loads(file.read_text()).get('sha256') != current:
        raise RuntimeError(
            'Build/native gate missing or source changed. Run tools/build.sh before motor launch.'
        )


if __name__ == '__main__':
    main()
