#!/usr/bin/env python3
"""Run offline regression suites. No SSH, ROS launch or robot connection."""
import argparse
import os
import sys
from common import REPO, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--with-native', action='store_true', help='Also compile C++ host tests (requires g++)'
    )
    args = parser.parse_args()
    env = dict(
        os.environ,
        PYTHONDONTWRITEBYTECODE='1',
        LANGSMITH_TRACING='false',
        LANGCHAIN_TRACING_V2='false',
    )
    run([sys.executable, '-B', REPO / 'scripts/verify_source.py'], env=env)
    for folder, suite in (
        (REPO / 'app', 'tests'),
        (REPO / 'native', 'supervisor_enrollment/tests'),
        (REPO, 'tests'),
    ):
        run([sys.executable, '-B', '-m', 'unittest', 'discover', '-s', suite], cwd=folder, env=env)
    if args.with_native:
        run(
            [sys.executable, '-B', REPO / 'native/tools/test_offline.py'],
            cwd=REPO / 'native',
            env=env,
        )
    print('OFFLINE SUITES PASSED. Target ROS/GPU/robot validation remains separate.')


if __name__ == '__main__':
    main()
