#!/usr/bin/python3
"""Read-only run counts and heartbeat exits, independent of saved gallery files."""
import argparse
import json
from collections import Counter
from pathlib import Path


def summarize(records):
    sessions = []
    current = None
    created = set()
    visits = 0
    updates = 0
    timeouts = []
    gaps = []
    pauses = Counter()
    recoveries = []
    shifts = []
    for r in sorted(records, key=lambda r: r.get('wall_s', 0) or 0):
        event = r.get('event')
        if event == 'GALLERY_LOADED':
            current = dict(
                start_wall_s=r.get('wall_s'),
                gallery=r.get('directory'),
                loaded_records=r.get('records'),
                new_ids=[],
                updated_ids=[],
                last_reported_gallery_count=r.get('records'),
            )
            sessions.append(current)
        elif event == 'PERSON_VISITED':
            visits += 1
            if current is None:
                current = dict(
                    start_wall_s=None,
                    gallery=None,
                    loaded_records=None,
                    new_ids=[],
                    updated_ids=[],
                    last_reported_gallery_count=None,
                )
                sessions.append(current)
            person = r.get('person')
            if r.get('new_record') is True:
                created.add((current['gallery'], person))
                current['new_ids'].append(person)
            elif r.get('new_record') is False:
                updates += 1
                current['updated_ids'].append(person)
            current['last_reported_gallery_count'] = r.get('count')
        elif event == 'HEARTBEAT_TIMEOUT':
            timeouts.append(
                {
                    k: r.get(k)
                    for k in (
                        'wall_s',
                        'timeout_kind',
                        'udp_age_s',
                        'callback_gap_s',
                        'max_console_callback_gap_s',
                    )
                }
            )
        elif event == 'HEARTBEAT_GAP':
            gaps.append({k: r.get(k) for k in ('wall_s', 'timeout_kind', 'udp_age_s')})
        elif event == 'RUNTIME_PAUSE':
            pauses[r.get('reason', 'unknown')] += 1
        elif event == 'RUNTIME_RECOVERED':
            recoveries.append({k: r.get(k) for k in ('wall_s', 'from_reason', 'pause_seconds')})
        elif event == 'ODOM_SMALL_SHIFT_RECOVERED':
            shifts.append({k: r.get(k) for k in ('wall_s', 'translation_m', 'yaw_rad', 'count')})
    return dict(
        new_records_this_run=len(created),
        capture_visits=visits,
        existing_record_updates=updates,
        console_sessions=sessions,
        heartbeat_timeouts=timeouts,
        heartbeat_gaps=gaps,
        runtime_pause_counts=dict(pauses),
        runtime_recoveries=recoveries,
        small_planar_recoveries=shifts,
        note='Counts come from run events. Captures/track IDs/old model galleries are not additional people.',
    )


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    run = args.run or Path((root / 'runs/LATEST.txt').read_text().strip())
    records = []
    for name in ('console.jsonl', 'zed_adapter.jsonl'):
        path = run / name
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            try:
                records.append(json.loads(line))
            except ValueError:
                pass  # live journal may end in an incomplete line
    print(json.dumps(summarize(records), indent=2))


if __name__ == '__main__':
    main()
