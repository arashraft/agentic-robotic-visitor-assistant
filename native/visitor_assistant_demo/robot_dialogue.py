"""Validate visual identity before a physical conversation handoff.

A proof must be fresh, stopped, continuous and tied to a gallery record.
Visual continuity is not acoustic speaker verification.
"""

import math
import time
from .visitor_names import recognition_key


def validate_proof(proof, now=None):
    now = time.time() if now is None else now
    if not isinstance(proof, dict) or proof.get('protocol') != 'STOPPED_GALLERY_V1':
        raise ValueError('Missing stopped gallery proof')
    stamp = proof.get('observed_unix_s')
    if type(stamp) not in (float, int) or not math.isfinite(stamp) or not -0.05 <= now - stamp <= 3:
        raise ValueError('Stale gallery proof')
    if proof.get('stopped') is not True or proof.get('continuous') is not True:
        raise ValueError('Encounter is not stopped and continuous')
    if not isinstance(proof.get('track'), str) or not proof['track']:
        raise ValueError('Missing observed track')
    if type(proof.get('nav_revision')) is not int or proof['nav_revision'] < 1:
        raise ValueError('Missing navigation revision')
    return recognition_key(
        dict(person=proof['person'], confirmed=True, ambiguous=False, defer=False),
        proof['model_key'],
        proof['record_created'],
    )
