"""Host-side processes: isolated GPU vision and dialogue/audio RPC."""

import json
import os
from pathlib import Path
import time
from visitor_assistant_demo.resident_client import ResidentClient


class MissionClient:
    def __init__(self, package, source, output, python, solo_root=None, visitor_name='Maya'):
        self.package = Path(package)
        self.source = Path(source)
        self.output = Path(output)
        self.solo_root = Path(solo_root) if solo_root else None
        output.mkdir(parents=True, exist_ok=True)
        self.settings = json.loads((source / 'visitor_assistant_demo/settings.json').read_text())
        self.audio_root = Path(self.settings['audio_root'])
        command = [
            str(python),
            '-B',
            '-u',
            str(package / 'robot_worker.py'),
            '--source',
            str(source),
            '--output',
            str(output),
        ]
        if self.solo_root:
            command += ['--solo-root', str(self.solo_root), '--visitor-name', visitor_name]
        # Inherit ROS only in this host. The language worker uses its own deps.
        old = {k: os.environ.pop(k, None) for k in ('PYTHONPATH', 'PYTHONHOME')}
        try:
            self.dialogue = ResidentClient(output / 'dialogue_worker.log', command=command)
        finally:
            for k, v in old.items():
                if v is not None:
                    os.environ[k] = v
        self.vision = None

    def start_vision(self):
        cmd = [
            'bash',
            '-c',
            'set -e; export GO1_DEMO_ROOT="$1"; cd -- "$1"; '
            'source "$1/scripts/50_demo_env.sh"; export PYTHONDONTWRITEBYTECODE=1; '
            'exec python3 -B -u "$2" --source "$3"',
            'go1-vision-only',
            str(self.audio_root),
            str(self.package / 'vision_worker.py'),
            str(self.source),
        ]
        self.vision = ResidentClient(self.output / 'vision_worker.log', command=cmd)

    def roster(self):
        from visitor_assistant_demo.roster import supervisor_rows
        from recognition_profile import gallery_for, model_key

        manifest = json.loads((self.source / 'models/manifest.json').read_text())
        book = gallery_for(self.solo_root or self.source, manifest)
        records = {r['name']: r for r in book.records}
        key = model_key(manifest)
        rows = supervisor_rows(self.source, self.settings['supervisors'], key, records)
        for row in rows:
            if row.get('person') in records:
                row.update(model_key=key, record_created=records[row['person']]['created'])
        return rows

    def call(self, op, timeout=60, **values):
        if op in ('warm_gesture', 'gesture'):
            started = time.monotonic()
            try:
                if self.vision is None or self.vision.closed:
                    self.start_vision()
                    ready = self.vision.call('warm_gesture', timeout=180)
                    if op == 'warm_gesture':
                        return ready
                result = self.vision.call(op, timeout=timeout, **values)
                result['rpc_s'] = round(time.monotonic() - started, 4)
                return result
            except Exception as exc:
                if op == 'warm_gesture':
                    raise
                # Discard one failed frame; never use a stale/partial gesture.
                # Automatic process restarts are not done in the control thread.
                return dict(
                    events=[],
                    stamp_ns=values['stamp_ns'],
                    epoch=values['epoch'],
                    error=type(exc).__name__ + ': ' + str(exc),
                )
        if op in ('robot_command', 'route'):
            values['roster_rows'] = self.roster()
        return self.dialogue.call(op, timeout=timeout, **values)

    def close(self):
        try:
            if self.vision:
                self.vision.close()
            self.dialogue.close()
        finally:
            if self.solo_root:
                from robot_agent.solo import verify

                try:
                    result = verify(self.source, self.output)
                except Exception as exc:
                    result = dict(unchanged=None, error=str(exc))
                (self.output / 'solo_identity_check.json').write_text(json.dumps(result, indent=2))
                print('SOLO_ORIGINAL_IDENTITY_CHECK', json.dumps(result), flush=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
