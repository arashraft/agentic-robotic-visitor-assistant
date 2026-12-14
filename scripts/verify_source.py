#!/usr/bin/env python3
"""Compare packaged or installed files with source checksums without running them."""
import argparse
import json
from pathlib import Path
from common import REPO, LAYOUT, read, sha, native_digest


def verify(installed=False, repo=REPO, layout=LAYOUT):
    failures, checked = [], 0
    for record in read(repo / 'config/source-checksums.json'):
        rel = Path(record['repository_path'])
        if rel.is_absolute() or '..' in rel.parts:
            raise ValueError('Invalid checksum path: ' + str(rel))
        if installed:
            if rel.parts[0] not in layout:
                continue
            path = layout[rel.parts[0]].joinpath(*rel.parts[1:])
        else:
            path = repo / rel
        if not path.is_file():
            failures.append({'path': str(path), 'error': 'missing'})
        elif sha(path) != record['sha256']:
            failures.append({'path': str(path), 'error': 'hash differs'})
        checked += 1
    native = layout['native'] if installed else repo / 'native'
    expected = read(repo / 'config/build-inputs.json')['native_source_sha256']
    if native_digest(native) != expected:
        failures.append({'path': str(native), 'error': 'native source set differs from checksum'})
    return {
        'checked': checked,
        'source_matches': not failures,
        'hardware_tested': False,
        'failures': failures,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--installed', action='store_true', help='Inspect the Jetson deployment paths'
    )
    result = verify(parser.parse_args().installed)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['source_matches'] else 1)
