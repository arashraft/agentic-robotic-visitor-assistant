#!/usr/bin/python3
"""Host regression suite. No ROS middleware, camera, robot or motor commands."""
import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
import yaml


def main():
    root = Path(__file__).resolve().parents[1]
    pkg = root / 'src/go1_navigation'
    os.environ['GO1_NAV_TEST_ROOT'] = str(root)
    for file in root.rglob('*.py'):
        ast.parse(file.read_text(), filename=str(file))
    for file in (pkg / 'config').glob('*.yaml'):
        yaml.safe_load(file.read_text())
    for file in (pkg / 'behavior_trees').glob('*.xml'):
        ET.parse(file)
    ET.parse(pkg / 'package.xml')
    for file in (root / 'tools').glob('*.sh'):
        subprocess.run(['bash', '-n', str(file)], check=True)
    with tempfile.TemporaryDirectory(prefix='go1_v5_tests_') as tmp:
        for name in (
            'posture_gate',
            'startup_sequence',
            'lifecycle',
            'command_receiver',
            'live_core',
            'telemetry_recovery',
            'capture_sync',
        ):
            exe = str(Path(tmp) / name)
            subprocess.run(
                [
                    'g++',
                    '-std=c++17',
                    '-O2',
                    '-Wall',
                    '-Wextra',
                    '-UNDEBUG',
                    '-I' + str(pkg / 'include'),
                    str(pkg / 'test' / ('test_' + name + '.cpp')),
                    '-o',
                    exe,
                ],
                check=True,
            )
            subprocess.run([exe], check=True)
            print('C++ PASS ' + name, flush=True)
    sys.path[:0] = [str(pkg / 'scripts'), str(root / 'tests'), str(root / 'tools')]
    suite = unittest.defaultTestLoader.discover(str(root / 'tests'))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
    print(
        'OFFLINE PASS. ROS compilation/plugins/DDS and physical latency are checked on Jetson, not by this suite.'
    )


if __name__ == '__main__':
    main()
