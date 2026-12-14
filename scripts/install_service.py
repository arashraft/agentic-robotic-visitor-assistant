#!/usr/bin/env python3
"""Install an inactive managed service for the chosen local robot account.

The manager defaults to arash during installation. This adapter
renders the same unit with a supplied account, without editing its source.
An existing unit is preserved; identical content is an idempotent no-op.
"""
import argparse
import grp
import importlib.util
import os
from pathlib import Path
import pwd
import tempfile
from common import LAYOUT, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--user', required=True)
    args = parser.parse_args()
    if os.geteuid() != 0:
        raise SystemExit('Use sudo for service installation')
    account = pwd.getpwnam(args.user)
    if account.pw_uid == 0:
        raise SystemExit('Choose an unprivileged robot account')
    source = LAYOUT['native'] / 'go1_nav_service.py'
    spec = importlib.util.spec_from_file_location('navigation_service_manager', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    content = module.unit_text(account.pw_name, grp.getgrgid(account.pw_gid).gr_name)
    dest = Path('/etc/systemd/system/go1-people.service')
    if dest.exists():
        if dest.read_text() == content:
            print('Matching service already installed; no change.')
            return
        raise SystemExit(
            'Existing service preserved; compare its account/path before replacing it manually'
        )
    with tempfile.TemporaryDirectory(prefix='go1-service-') as directory:
        candidate = Path(directory) / dest.name
        candidate.write_text(content)
        run(['systemd-analyze', 'verify', candidate])
        # Exclusive creation avoids overwriting a concurrently installed unit.
        with dest.open('x') as stream:
            stream.write(content)
        dest.chmod(0o644)
    run(['systemctl', 'daemon-reload'])
    print('INSTALLED, NOT STARTED OR ENABLED. Continue with supervisor enrollment.')


if __name__ == '__main__':
    main()
