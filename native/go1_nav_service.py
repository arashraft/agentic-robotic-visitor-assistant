#!/usr/bin/env python3
"""Manage the navigation launch independently of SSH.
Install does NOT start navigation or enable boot startup. Source/configuration,
operator lease, driver watchdogs and the existing build gate are unchanged.
Use explicit stop to request SIGINT shutdown/stand-down; closing logs is not stop.
"""
import argparse
import datetime
import os
from pathlib import Path
import pwd
import grp
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
NAME = 'go1-people.service'
UNIT = Path('/etc/systemd/system') / NAME
MARKER = '# Managed by go1_nav_service.py PEOPLE_V1'


def unit_text(user='arash', group='arash'):
    return f'''{MARKER}
[Unit]
Description=Go1 navigation runtime (manual start, laptop motion lease required)
After=network.target

[Service]
Type=simple
User={user}
Group={group}
WorkingDirectory={ROOT}
ExecStart=/bin/bash {ROOT}/tools/run_nav.sh
StandardInput=null
StandardOutput=journal
StandardError=journal
SyslogIdentifier=go1-people
Environment=PYTHONUNBUFFERED=1
Restart=no
KillMode=control-group
KillSignal=SIGINT
TimeoutStopSec=25s
SendSIGKILL=yes
UMask=0022
'''


def run(argv, **kw):
    return subprocess.run(argv, check=True, **kw)


def active():
    result = subprocess.run(
        ['systemctl', 'show', NAME, '--property=ActiveState', '--value'],
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() in ('active', 'activating', 'deactivating', 'reloading')


def install():
    if not (ROOT / 'tools/run_nav.sh').is_file():
        raise SystemExit('Navigation tools/run_nav.sh missing. Nothing installed.')
    account = pwd.getpwnam('arash')
    group = grp.getgrgid(account.pw_gid).gr_name
    content = unit_text(account.pw_name, group)
    if UNIT.exists() and MARKER not in UNIT.read_text():
        raise SystemExit(
            'An unmanaged go1-people.service already exists; refusing to overwrite it.'
        )
    if active():
        raise SystemExit('Stop the existing service before installing/updating it.')
    with tempfile.TemporaryDirectory(prefix='go1_unit_check_') as directory:
        candidate = Path(directory) / NAME
        candidate.write_text(content)
        run(['systemd-analyze', 'verify', str(candidate)])
    if UNIT.exists():
        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        backup = Path('/var/backups') / ('go1-people.service.' + stamp)
        backup.write_bytes(UNIT.read_bytes())
    temp = UNIT.with_suffix('.service.tmp')
    temp.write_text(content)
    temp.chmod(0o644)
    os.replace(temp, UNIT)
    run(['systemctl', 'daemon-reload'])
    print('INSTALLED, NOT STARTED. No boot enablement and no automatic restart.')
    print('Navigation sources, build verification and motion checks remain in use.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'action', choices=['install', 'start', 'stop', 'status', 'logs', 'diagnose', 'print-unit']
    )
    args = parser.parse_args()
    if args.action == 'print-unit':
        print(unit_text())
        return
    if os.geteuid() != 0:
        raise SystemExit('Run with sudo for system service management/journal access.')
    if args.action == 'install':
        install()
        return
    if args.action == 'diagnose':
        # Read-only, no process restarts or motor actions.
        subprocess.run(
            [
                'systemctl',
                'show',
                NAME,
                '--property=ActiveState,SubState,Result,ExecMainStatus,MainPID',
            ]
        )
        subprocess.run(
            ['journalctl', '-u', NAME, '--since', '30 minutes ago', '--no-pager', '-n', '250']
        )
        subprocess.run(
            [
                'journalctl',
                '-u',
                'NetworkManager',
                '-u',
                'ssh',
                '--since',
                '30 minutes ago',
                '--no-pager',
                '-n',
                '150',
            ]
        )
        subprocess.run(['journalctl', '-k', '--since', '30 minutes ago', '--no-pager', '-n', '100'])
        return
    if not UNIT.exists() or MARKER not in UNIT.read_text():
        raise SystemExit('Install this managed service first.')
    if args.action == 'start':
        if active():
            print('Service is already active or transitioning. It was NOT restarted.')
        else:
            run(['systemctl', 'start', NAME])
            print(
                'Start requested. Inspect logs for NAV_READY; service active alone does not prove readiness.'
            )
        print('Closing the log viewer does NOT stop navigation. Use the explicit stop command.')
    elif args.action == 'stop':
        run(['systemctl', 'stop', NAME])
        print(
            'Service stopped. SIGINT requested normal driver shutdown; check journal for stand-down acknowledgement.'
        )
    elif args.action == 'status':
        subprocess.run(['systemctl', 'status', NAME, '--no-pager', '--full'])
    elif args.action == 'logs':
        print(
            'READ-ONLY VIEWER: Ctrl+C/disconnect closes this view only. Use explicit stop to shut down Go1.',
            flush=True,
        )
        try:
            subprocess.run(
                [
                    'journalctl',
                    '-u',
                    NAME,
                    '-n',
                    '50',
                    '-f',
                    '--no-pager',
                    '-o',
                    'short-iso-precise',
                ]
            )
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
