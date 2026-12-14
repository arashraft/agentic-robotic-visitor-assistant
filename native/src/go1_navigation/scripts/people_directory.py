"""Stable role/name labels and transient location hints, separate from vectors.

Labels are operator-assigned. Locations are session-local observations and are
never persisted across a new odometry origin. They are search hints, not proof
that a moving person is still there.
"""

import json
import math
import os
from pathlib import Path


class PeopleDirectory:
    def __init__(self, directory):
        self.path = Path(directory) / 'labels.json'
        self.labels = {}
        self.locations = {}
        if self.path.exists():
            data = json.loads(self.path.read_text())
            if data.get('schema') != 1 or not isinstance(data.get('people'), dict):
                raise ValueError('Invalid person labels')
            self.labels = data['people']

    def label(self, person, known, role='visitor', name='', expertise=''):
        if person not in known:
            raise ValueError('Unknown saved person: ' + person)
        if role not in ('visitor', 'supervisor_1', 'supervisor_2'):
            raise ValueError('Use visitor, supervisor_1 or supervisor_2')
        if (
            not isinstance(name, str)
            or not isinstance(expertise, str)
            or len(name) > 80
            or len(expertise) > 400
        ):
            raise ValueError('Name or expertise is too long')
        if role != 'visitor' and any(
            p != person and v['role'] == role for p, v in self.labels.items()
        ):
            raise ValueError('Supervisor slot is already assigned; relabel it as visitor first')
        labels = dict(self.labels)
        labels[person] = dict(role=role, name=name, expertise=expertise)
        tmp = self.path.with_suffix('.tmp')
        with tmp.open('w') as out:
            json.dump(dict(schema=1, people=labels), out, indent=2)
            out.flush()
            os.fsync(out.fileno())
        tmp.chmod(0o600)
        os.replace(tmp, self.path)
        self.labels = labels
        return labels[person]

    def seen(self, person, xy, stamp):
        if len(xy) != 2 or not all(math.isfinite(v) for v in (*xy, stamp)):
            return
        previous = self.locations.get(person)
        if previous and stamp <= previous['capture_s']:
            return
        self.locations[person] = dict(xy=list(xy), capture_s=stamp)

    def snapshot(self, records, now):
        result = []
        for record in records:
            name = record['name']
            location = self.locations.get(name)
            result.append(
                dict(
                    person=name,
                    **self.labels.get(name, dict(role='visitor', name='', expertise='')),
                    body_views=len(record['body_views']),
                    face_views=len(record['face_views']),
                    last_seen=location,
                    last_seen_age_s=max(0.0, now - location['capture_s']) if location else None,
                    identity_verified=False,
                )
            )
        return result
