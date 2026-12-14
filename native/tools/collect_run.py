#!/usr/bin/python3
"""Collect one run and summarize where latency or motion permission was lost."""
from collections import Counter
import json
from pathlib import Path
import tarfile
import numpy as np
from run_summary import summarize


def main():
    root = Path(__file__).resolve().parents[1]
    directory = Path((root / 'runs/LATEST.txt').read_text().strip()).resolve()
    if not directory.is_relative_to(root / 'runs'):
        raise RuntimeError('Run path outside navigation runs')
    records = []
    for file in directory.glob('*.jsonl'):
        for line in file.read_text().splitlines():
            try:
                records.append(json.loads(line))
            except ValueError:
                pass
    records.sort(key=lambda r: r.get('wall_s', 0) or 0)
    people_counts = summarize(records)
    states = [r for r in records if r.get('event') == 'MOTION_STATUS']
    summary = {
        'run': directory.name,
        'events': dict(Counter(r.get('event') for r in records)),
        'reason_samples': dict(Counter(r.get('reason') for r in states)),
        'latency_seconds': {},
        'planner_ms': {},
        'people_counts': people_counts,
    }
    for field in ('cloud_age_s', 'obstacle_age_s', 'odom_age_s', 'costmap_age_s'):
        values = [
            r[field]
            for r in states
            if isinstance(r.get(field), (int, float)) and 0 <= r[field] < 10
        ]
        if values:
            summary['latency_seconds'][field] = {
                'p50': float(np.percentile(values, 50)),
                'p95': float(np.percentile(values, 95)),
                'max': max(values),
            }
    timings = [
        r['planner_ms']
        for r in records
        if r.get('event') == 'PATH_READY' and isinstance(r.get('planner_ms'), (float, int))
    ]
    if timings:
        summary['planner_ms'] = {
            'p50': float(np.percentile(timings, 50)),
            'p95': float(np.percentile(timings, 95)),
            'max': max(timings),
        }
    summary['people_states'] = dict(
        Counter(r.get('state') for r in records if r.get('event') == 'PEOPLE')
    )
    summary['visits'] = [r for r in records if r.get('event') == 'PERSON_VISITED']
    summary['capture_reasons'] = dict(
        Counter(r.get('capture_reason') for r in records if r.get('event') == 'PEOPLE')
    )
    summary['embedding_samples'] = [r for r in records if r.get('event') == 'EMBEDDING_SAMPLE']
    summary['revisit_checks'] = [r for r in records if r.get('event') == 'REVISIT_CHECK']
    summary['recognized'] = [r for r in records if r.get('event') == 'PERSON_RECOGNIZED']
    summary['uncertain_skips'] = [
        r for r in records if r.get('event') == 'PERSON_SKIP_UNCERTAIN_EXISTING'
    ]
    summary['enrollment_deferred'] = [
        r for r in records if r.get('event') == 'ENROLLMENT_NOT_SAVED'
    ]
    summary['odom_rejections'] = [r for r in records if r.get('event') == 'ODOM_SAMPLE_REJECTED']
    summary['odom_recoveries'] = [
        r for r in records if r.get('event') == 'ODOM_RECOVERED_SAME_FRAME'
    ]
    summary['startup_recovery'] = [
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
    summary['gallery_sessions'] = [r for r in records if r.get('event') == 'GALLERY_LOADED']
    summary['pose_updates'] = [r for r in records if r.get('event') == 'GALLERY_POSE_UPDATE']
    summary['people_tasks'] = [
        r
        for r in records
        if r.get('event') in ('PEOPLE_TASK', 'PERSON_REACHED', 'PERSON_LABEL_ASSIGNED')
    ]
    summary['driver_fault_snapshot'] = next(
        (
            r.get('driver', {}).get('fault_snapshot')
            for r in states
            if r.get('driver', {}).get('fault_snapshot')
        ),
        None,
    )
    summary['gallery'] = []
    for path in sorted((root / 'data/people_gallery').rglob('person_*.npz')):
        try:
            with np.load(path, allow_pickle=False) as item:
                meta = json.loads(str(item['metadata']))
                summary['gallery'].append(
                    dict(
                        file=str(path.relative_to(root / 'data/people_gallery')),
                        enrollment=meta.get('enrollment'),
                        created_unix_s=meta.get('created_unix_s'),
                        model_key=meta.get('model_key'),
                        face_dimensions=int(item['face'].size),
                        body_dimensions=int(item['body'].size),
                        body_views=len(item['body_views']) if 'body_views' in item else 1,
                        face_views=(
                            len(item['face_views'])
                            if 'face_views' in item
                            else int(item['face'].size > 0)
                        ),
                        last_pose_learning=meta.get('last_pose_learning'),
                    )
                )
        except (OSError, ValueError, KeyError) as exc:
            summary['gallery'].append(dict(file=path.name, error=str(exc)))
    summary['first_fault'] = next(
        (r for r in records if r.get('event') in ('LATCHED_FAULT', 'FRAME_FAULT', 'MOTION_HOLD')),
        None,
    )
    summary['note'] = (
        'Reason counts are samples, not event durations. Real-time performance and obstacle detection require the physical trial.'
    )
    (directory / 'summary.json').write_text(json.dumps(summary, indent=2))
    for name in ('manifest.json', 'gpu_validation.json'):
        source = root / 'models' / name
        if source.is_file():
            (directory / ('embedding_' + name)).write_bytes(source.read_bytes())
    target = root / 'go1_people_latest.tgz'
    with tarfile.open(target, 'w:gz') as archive:
        archive.add(directory, arcname=directory.name)
    print(json.dumps(summary, indent=2))
    print('Saved: ' + str(target))


if __name__ == '__main__':
    main()
