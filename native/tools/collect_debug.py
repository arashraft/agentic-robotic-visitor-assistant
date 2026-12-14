#!/usr/bin/python3
"""Read-only evidence: startup + recent missions. No ROS/SDK/motor connection.

Collects text logs, configuration and code hashes; no photos or embedding
vectors. Does not stop/start the service, modify the gallery or arm anything.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

LIMIT = 40 * 1024 * 1024


def process_evidence(root):
    """Only project-related processes; allowlisted ROS settings, never full env."""
    allowed = {
        'RMW_IMPLEMENTATION',
        'FASTRTPS_DEFAULT_PROFILES_FILE',
        'FASTDDS_DEFAULT_PROFILES_FILE',
        'RMW_FASTRTPS_USE_QOS_FROM_XML',
        'GO1_DDS_PROFILE',
        'ROS_DOMAIN_ID',
        'ROS_LOCALHOST_ONLY',
        'ROS_DISCOVERY_SERVER',
    }
    processes = {}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():
            continue
        try:
            fields = (p / 'stat').read_text().rsplit(')', 1)[1].split()
            args = (p / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
            processes[int(p.name)] = dict(parent=int(fields[1]), state=fields[0], args=args)
        except (OSError, ValueError, IndexError):
            continue
    own_pid = os.getpid()
    selected = {
        pid
        for pid, r in processes.items()
        if str(root) in r['args'] and pid != own_pid and 'collect_debug.py' not in r['args']
    }
    for _ in range(10):
        more = {pid for pid, r in processes.items() if r['parent'] in selected and pid != own_pid}
        if more <= selected:
            break
        selected.update(more)
    records = []
    for pid in sorted(selected):
        p = Path('/proc') / str(pid)
        record = dict(pid=pid, **processes[pid])
        record['ros_environment'] = {}
        try:
            for pair in (p / 'environ').read_bytes().split(b'\0'):
                key, sep, value = pair.partition(b'=')
                if sep and key.decode(errors='replace') in allowed:
                    record['ros_environment'][key.decode()] = value.decode(errors='replace')
            record['threads'] = [
                dict(tid=int(t.name), wchan=(t / 'wchan').read_text().strip())
                for t in (p / 'task').iterdir()
                if t.name.isdigit()
            ]
        except OSError as exc:
            record['read_error'] = str(exc)
        records.append(record)
    return records


def command(args, timeout=20):
    try:
        r = subprocess.run(
            args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, check=False
        )
        return r.stdout[-LIMIT:], dict(command=args, returncode=r.returncode)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc).encode(), dict(command=args, error=str(exc))


def collect(root, runs=3, minutes=60):
    root = root.resolve()
    notes = []
    files = {}
    records = []

    def add(path):
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
            return
        relative = str(path.relative_to(root))
        size = path.stat().st_size
        with path.open('rb') as f:
            if size > LIMIT:
                f.seek(size - LIMIT)
                notes.append(dict(file=relative, tail_only=True, original_bytes=size))
            data = f.read(LIMIT)
        files['project/' + relative] = data
        if path.suffix == '.jsonl':
            for line in data.splitlines():
                try:
                    r = json.loads(line)
                    if isinstance(r, dict):
                        records.append(r)
                except (ValueError, UnicodeDecodeError):
                    pass

    candidates = sorted(
        (p for p in (root / 'runs').glob('*') if p.is_dir() and not p.is_symlink()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )[:runs]
    for directory in candidates:
        for p in directory.rglob('*'):
            if p.suffix in ('.jsonl', '.log', '.txt', '.json', '.yaml'):
                add(p)
    for base in ('src/go1_navigation/config', 'config'):
        for p in (root / base).rglob('*'):
            if p.suffix in ('.json', '.yaml', '.xml'):
                add(p)
    for name in (
        'MODULAR_CHANGESET.json',
        'build_verified.json',
        'native_test_failure.log',
        'runs/LATEST.txt',
    ):
        add(root / name)
    for name, args in (
        (
            'service_journal.txt',
            [
                'journalctl',
                '-u',
                'go1-people.service',
                '--since',
                f'{minutes} minutes ago',
                '--no-pager',
                '-o',
                'short-iso-precise',
            ],
        ),
        (
            'service_state.txt',
            [
                'systemctl',
                'show',
                'go1-people.service',
                '--no-pager',
                '--property=ActiveState,SubState,Result,MainPID,ExecMainStartTimestamp,ExecMainStatus',
            ],
        ),
    ):
        data, info = command(args)
        files[name] = data
        notes.append(info)
    hashes = {}
    files['ros_processes.json'] = json.dumps(process_evidence(root), indent=2).encode()
    for p in (root / 'tools').glob('fastdds*.xml'):
        add(p)
    for folder in ('src', 'tools', 'tests'):
        for p in sorted((root / folder).rglob('*')):
            if (
                p.is_file()
                and not p.is_symlink()
                and '__pycache__' not in p.parts
                and p.suffix != '.pyc'
            ):
                hashes[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    files['source_hashes.json'] = json.dumps(hashes, indent=2).encode()
    states = [r for r in records if r.get('event') == 'MOTION_STATUS']
    summary = dict(
        created_unix_s=time.time(),
        runs=[p.name for p in candidates],
        reasons=dict(Counter(str(r.get('reason')) for r in states)),
        notes=notes,
        note='Counts are samples, not durations. Active files can end with an incomplete line.',
    )
    summary['collisions'] = [
        dict(
            wall_s=r.get('wall_s'),
            pose=r.get('pose'),
            permitted=r.get('permitted'),
            measured=r.get('measured'),
            collision=r.get('blocking', {}).get('collision'),
        )
        for r in states
        if r.get('blocking', {}).get('collision')
    ][-200:]
    summary['link_pauses'] = [
        dict(wall_s=r.get('wall_s'), link=r.get('operator_link'))
        for r in states
        if r.get('operator_link', {}).get('motion_ok') is False
    ][-200:]
    summary['search_recovery'] = [r for r in records if r.get('event') == 'SEARCH_TURN_RECOVERY'][
        -100:
    ]
    summary['startup'] = [
        r
        for r in records
        if r.get('event')
        in (
            'STARTUP_RECOVERY_ACTION',
            'STARTUP_TRACKING_RESET_RESULT',
            'STARTUP_CAMERA_GENERATION',
            'CAMERA_RESTART_ACCEPTED',
            'CAMERA_RESTART_REFUSED',
            'SDK_FLOOR_ORIGIN_NOT_ESTABLISHED',
            'START_FRAME_READY',
        )
    ]
    files['diagnostics_summary.json'] = json.dumps(summary, indent=2).encode()
    target = root / 'go1_people_debug.tgz'
    temp = root / 'go1_people_debug.tgz.tmp'
    with tarfile.open(temp, 'w:gz') as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mtime = int(time.time())
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(data))
    temp.replace(target)
    target.chmod(0o644)
    print('Read-only collection complete. Runs: ' + ', '.join(summary['runs']))
    for info in notes:
        if info.get('returncode', 0) or info.get('error'):
            print('Collection note: ' + str(info))
    print('Saved: ' + str(target))
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=3)
    parser.add_argument('--minutes', type=int, default=60)
    args = parser.parse_args()
    if not 1 <= args.runs <= 5 or not 5 <= args.minutes <= 240:
        parser.error('Use 1–5 runs and 5–240 journal minutes')
    collect(Path(__file__).resolve().parents[1], args.runs, args.minutes)


if __name__ == '__main__':
    main()
