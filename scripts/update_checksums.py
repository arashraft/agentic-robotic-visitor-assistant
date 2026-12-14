#!/usr/bin/env python3
"""Record source checksums after reviewed edits; run tests before distributing.

Checksums identify file contents. This command does not create a successful
native build marker or establish that the robot has been tested.
"""
import json
from pathlib import Path
from common import REPO, native_digest, sha


def refresh(repo=REPO):
    repo = Path(repo)
    app = repo / 'app'
    files = sorted(
        p
        for p in app.rglob('*')
        if p.is_file()
        and not {'tests', '__pycache__', 'var'}.intersection(p.parts)
        and p.suffix in ('.py', '.ps1', '.sh', '.md', '.json')
        and p.name != 'source-checksums.json'
    )
    (app / 'source-checksums.json').write_text(
        json.dumps({str(p.relative_to(app)): sha(p) for p in files}, indent=2) + '\n'
    )
    config = repo / 'config'
    config.mkdir(exist_ok=True)
    records = []
    for folder in (
        'app',
        'native',
        'shared_audio',
        'scripts',
        'tests',
        'requirements',
        'config/model-assets',
    ):
        for path in sorted((repo / folder).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
                records.append(
                    {'repository_path': str(path.relative_to(repo)), 'sha256': sha(path)}
                )
    (config / 'source-checksums.json').write_text(json.dumps(records, indent=2) + '\n')
    build = {'native_source_sha256': native_digest(repo / 'native')}
    (config / 'build-inputs.json').write_text(json.dumps(build, indent=2) + '\n')
    return {'source_files': len(records), **build}


if __name__ == '__main__':
    print(json.dumps(refresh(), indent=2))
