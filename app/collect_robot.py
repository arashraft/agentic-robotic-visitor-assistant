#!/usr/bin/env python3
"""Collect the application run and relevant native logs, without model/embedding/audio files."""
import argparse
import json
from pathlib import Path
import subprocess
import time
import zipfile

ROOT = Path(__file__).resolve().parent
LIMIT = 2 * 1024 * 1024


def tail(path):
    with path.open('rb') as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - LIMIT))
        data = f.read(LIMIT)
    return (b'[earlier bytes omitted]\n' if size > LIMIT else b'') + data


def collect(root=ROOT):
    root = Path(root).resolve()
    folder = Path((root / 'var/LAST_ROBOT_RUN.txt').read_text().strip()).resolve()
    if not folder.is_relative_to(root / 'var/robot_runs'):
        raise ValueError('Unexpected application run path')
    config = json.loads((folder / 'configuration.json').read_text())
    source = Path(config['source']).resolve()
    native = Path(config['native_run']).resolve()
    if not native.is_relative_to(source / 'runs'):
        raise ValueError('Unexpected navigation run path')
    archive = folder.with_suffix('.zip')
    included = []
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as z:

        def add(path, name):
            if path.is_symlink() or not path.is_file():
                return
            z.writestr(name, tail(path))
            included.append(name)

        for path in sorted(folder.rglob('*')):
            if path.suffix.lower() not in ('.json', '.jsonl', '.log', '.txt'):
                continue
            if set(path.relative_to(folder).parts) & {'tmp', 'solo_identity'}:
                continue
            if len(included) >= 100:
                break
            add(path, 'application/' + str(path.relative_to(folder)))
        for path in sorted(native.iterdir()):
            if path.suffix.lower() in ('.json', '.jsonl', '.log', '.txt') and len(included) < 130:
                add(path, 'navigation/' + path.name)
        from robot_check import REQUIRED

        names = set(REQUIRED) | {
            'visitor_assistant_demo/audio_output.py',
            'visitor_assistant_demo/conversation_audio.py',
            'visitor_assistant_demo/audio_recovery.py',
            'supervisor_enrollment/audio_worker.py',
            'src/go1_navigation/scripts/gpu_embeddings.py',
            'models/manifest.json',
        }
        for relative in sorted(names):
            add(source / relative, 'installed_source/' + relative)
        for label, cmd in [
            ('sinks', ['pactl', '-f', 'json', 'list', 'sinks']),
            ('sources', ['pactl', '-f', 'json', 'list', 'sources']),
            ('ollama', ['ollama', 'ps']),
            ('memory', ['free', '-h']),
        ]:
            try:
                result = subprocess.run(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=4
                )
                z.writestr('diagnostics/' + label + '.txt', result.stdout[:LIMIT])
            except (OSError, subprocess.TimeoutExpired) as exc:
                z.writestr('diagnostics/' + label + '.txt', str(exc))
        z.writestr(
            'collection.json',
            json.dumps(
                dict(
                    time=time.time(),
                    files=included,
                    max_bytes_per_file=LIMIT,
                    models_included=False,
                    embeddings_included=False,
                    raw_audio_included=False,
                ),
                indent=2,
            ),
        )
    return archive


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        print('SHARE_ZIP:', collect())
    except Exception as exc:
        raise SystemExit('COLLECTION_ERROR: ' + str(exc))
