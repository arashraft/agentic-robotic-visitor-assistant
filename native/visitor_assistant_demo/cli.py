#!/usr/bin/env python3
"""Manage enrolled supervisor names and availability; no model loading or motion.

The dialogue and KB CLI lives in app/run.sh. This CLI changes only roster data.
Availability is an operator assertion scoped to the current navigation run.
"""
import argparse
import json
import os
from pathlib import Path
from .roster import initialize_names, runtime_snapshot, set_availability, session_roster, STATES
from .storage import read_json

HERE = Path(__file__).resolve().parent


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=HERE.parent)
    sub = p.add_subparsers(dest='command', required=True)
    sub.add_parser('init-roster', help='Add configured names without replacing enrolled identities')
    sub.add_parser('roster', help='Inspect saved enrollment and current availability')
    availability = sub.add_parser('availability', help='Set one supervisor state for this run')
    availability.add_argument('--id', choices=('arash', 'fallah'), required=True)
    availability.add_argument('--state', choices=STATES, required=True)
    session = sub.add_parser(
        'session', help='Set the available supervisors atomically for this run'
    )
    session.add_argument('--available', choices=('none', 'arash', 'fallah', 'both'), default='none')
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    root = args.root.resolve()
    if str(root).startswith('/mnt/nvme/') and not os.path.ismount('/mnt/nvme'):
        raise RuntimeError('/mnt/nvme is not mounted.')
    configured = read_json(root / 'visitor_assistant_demo/settings.json', {})['supervisors']
    if args.command == 'init-roster':
        result = initialize_names(root, configured)
    elif args.command == 'roster':
        result = runtime_snapshot(root, configured)
    elif args.command == 'availability':
        result = set_availability(root, configured, args.id, args.state)
    else:
        # session_roster prints the launcher's existing SESSION_SUPERVISORS event.
        return session_roster(root, args.available)
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()
