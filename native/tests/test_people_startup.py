"""Run the actual people constructor and inherited event logger without ROS.

Transport setup is replaced at its boundary; the constructor, gallery loading,
ContinuousConsole.event and AsyncConsoleJournal.write are production methods.
This catches startup-only failures that __new__-based mission fixtures miss.
"""

import ast
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest.mock import patch

import numpy as np
from nav_common import AsyncConsoleJournal
from people_core import VisitBook, normalized, roam_points


SCRIPTS = Path(__file__).resolve().parents[1] / 'src/go1_navigation/scripts'


def load_class(filename, name):
    tree = ast.parse((SCRIPTS / filename).read_text())
    return next(item for item in tree.body if isinstance(item, ast.ClassDef) and item.name == name)


event = next(
    item
    for item in load_class('continuous_goal.py', 'ContinuousConsole').body
    if isinstance(item, ast.FunctionDef) and item.name == 'event'
)
event_namespace = {}
exec(
    compile(ast.Module(body=[event], type_ignores=[]), str(SCRIPTS / 'continuous_goal.py'), 'exec'),
    event_namespace,
)


class TransportBoundary:
    event = event_namespace['event']

    def __init__(self, args):
        self.cfg = {'soft_boundary': [-1.0, 4.0, -2.0, 2.0]}
        self.target = (0.0, 0.0)
        self.revision = 7
        self.last_event = None
        self.lines = []
        self.output = []
        # Retain the production JSON writer, substituting just its disk sink.
        self.journal = AsyncConsoleJournal.__new__(AsyncConsoleJournal)
        self.journal.disk = types.SimpleNamespace(submit=self.lines.append)
        self.created_endpoints = []

    def emit(self, *args, **kwargs):
        self.output.append(args)

    def create_publisher(self, *args, **kwargs):
        self.created_endpoints.append(('publisher', args[1]))
        return object()

    def create_client(self, *args, **kwargs):
        self.created_endpoints.append(("client", args[1]))
        return object()

    def create_service(self, *args, **kwargs):
        self.created_endpoints.append(("service", args[1]))
        return object()

    def create_subscription(self, *args, **kwargs):
        self.created_endpoints.append(('subscription', args[1]))
        return object()


mission_namespace = dict(
    HumanFollower=TransportBoundary,
    ContinuousConsole=TransportBoundary,
    deque=deque,
    hashlib=hashlib,
    json=json,
    math=math,
    os=os,
    Path=Path,
    time=time,
    VisitBook=VisitBook,
    roam_points=roam_points,
    String=object,
    Odometry=object,
    SetBool=object,
    Trigger=object,
    SetParametersAtomically=object,
    qos_profile_sensor_data=object(),
    NS='/go1_nav5/',
    __file__=str(SCRIPTS / 'people_mission.py'),
)
exec(
    compile(
        ast.Module(body=[load_class('people_mission.py', 'PeopleMission')], type_ignores=[]),
        str(SCRIPTS / 'people_mission.py'),
        'exec',
    ),
    mission_namespace,
)
PeopleMission = mission_namespace['PeopleMission']


class PeopleStartupTests(unittest.TestCase):
    def test_startup_logs_code_and_goal_revisions_and_loads_saved_gallery(self):
        for saved_records in (0, 1):
            with self.subTest(saved_records=saved_records), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / 'models').mkdir()
                manifest = {'body': 'test-only-model-identity'}
                (root / 'models/manifest.json').write_text(json.dumps(manifest))
                if saved_records:
                    model_key = hashlib.sha256(
                        json.dumps(manifest, sort_keys=True).encode()
                    ).hexdigest()
                    book = VisitBook(root / 'data/people_gallery', model_key=model_key)
                    vector = normalized(np.arange(1, 769))
                    book.commit_body('old', (2.0, 0.0), time.time(), [vector] * 3, {})
                with patch.dict(os.environ, GO1_NAV_ROOT=tmp, GO1_NAV_RUN_DIR=tmp):
                    mission = PeopleMission(types.SimpleNamespace())
                self.assertEqual(mission.mode, 'SEARCH')
                self.assertEqual(len(mission.created_endpoints), 10)
                self.assertEqual(len(mission.lines), 1)
                entry = json.loads(mission.lines[0])
                self.assertEqual(entry['event'], 'GALLERY_LOADED')
                self.assertEqual(entry['revision'], 7)
                self.assertEqual(entry['goal'], [0.0, 0.0])
                self.assertEqual(entry['code_revision'], 'PEOPLE_MODULAR_WARM_V1')
                self.assertEqual(entry['records'], saved_records)
                self.assertEqual(entry['skipped'], [])


if __name__ == '__main__':
    unittest.main()
