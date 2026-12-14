"""Reuse enrollment identities and live presence; expertise lives only in the KB.

Available is a human/session assertion, not inferred from visibility. A search
failure does not label someone absent. No embedding inference occurs here.
"""

import json
import math
from pathlib import Path
import re
import sys
import time
from .storage import atomic_json, enrollment_lock, read_json

STATES = ('available', 'busy', 'unavailable', 'unknown')


def canonical(text):
    return ' '.join(
        w
        for w in re.findall(r'[a-z0-9]+', text.lower())
        if w not in ('dr', 'doctor', 'prof', 'professor')
    )


def resolve_ids(names, configured):
    """Do not rename/rebind an existing enrolled identity."""
    mapping = {}
    used = set()
    for key, person in configured.items():
        aliases = {canonical(x) for x in [person['name']] + person['aliases']}
        matches = [
            p['id']
            for p in names
            if aliases.intersection(canonical(x) for x in [p['name']] + p.get('aliases', []))
        ]
        if len(matches) > 1:
            raise ValueError('Ambiguous enrollment names for ' + key)
        if matches:
            if matches[0] in used:
                raise ValueError('Two supervisors share one roster identity')
            mapping[key] = matches[0]
            used.add(matches[0])
    return mapping


def supervisor_rows(root, configured, model_key, records, now=None, ttl=7200):
    """Join names, enrollment bindings and run-scoped availability into eligibility rows."""
    root = Path(root)
    now = time.time() if now is None else now
    folder = root / 'data/visitor_assistant'
    names = read_json(folder / 'supervisor_names.json', {'schema': 1, 'people': []})
    bindings = read_json(folder / 'supervisor_enrollments.json', {'schema': 1, 'people': {}})
    presence = read_json(
        folder / 'supervisor_presence.json', {'schema': 1, 'people': {}, 'run': None}
    )
    if any(x.get('schema') != 1 for x in (names, bindings, presence)):
        raise ValueError('Unsupported enrollment schema')
    run_file = root / 'runs/LATEST.txt'
    run = run_file.read_text().strip() if run_file.is_file() else None
    mapping = resolve_ids(names['people'], configured)
    rows = []
    for key, definition in configured.items():
        roster_id = mapping.get(key)
        b = bindings['people'].get(roster_id, {})
        person = b.get('person')
        record = records.get(person)
        reason = 'READY'
        if not b:
            reason = 'NOT_ENROLLED'
        elif b.get('model_key') != model_key:
            reason = 'MODEL_CHANGED'
        elif record is None:
            reason = 'GALLERY_MISSING'
        # Guided supervisor enrollment persists; ttl applies only to availability.
        present = (
            presence.get('people', {}).get(roster_id, {})
            if run and presence.get('run') == run
            else {}
        )
        stamp = present.get('confirmed_unix_s')
        age = None
        if type(stamp) in (float, int) and math.isfinite(stamp):
            age = now - stamp
        availability = (
            present.get('state', 'unknown') if age is not None and 0 <= age < ttl else 'unknown'
        )
        if availability not in STATES:
            availability = 'unknown'
        rows.append(
            dict(
                id=key,
                roster_id=roster_id,
                name=definition['name'],
                person=person,
                binding_status=reason,
                availability=availability,
                available_age_s=age,
                eligible=reason == 'READY' and availability == 'available',
                run=run,
                visibility='unknown',
                expertise_source='KNOWLEDGE_BASE',
            )
        )
    people = [r['person'] for r in rows if r['person']]
    if len(people) != len(set(people)):
        raise ValueError('Supervisors are bound to the same gallery record')
    return rows


def runtime_snapshot(root, configured):
    """Validate saved vectors with the same loader as the running people code."""
    root = Path(root).resolve()
    scripts = root / 'src/go1_navigation/scripts'
    sys.path.insert(0, str(scripts))
    try:
        from recognition_profile import gallery_for, model_key

        manifest = read_json(root / 'models/manifest.json', None)
        if manifest is None:
            raise RuntimeError('Missing installed people model manifest')
        book = gallery_for(root, manifest)  # loads small NPZ vectors, not inference models
        return supervisor_rows(
            root, configured, model_key(manifest), {r['name']: r for r in book.records}
        )
    finally:
        sys.path.remove(str(scripts))


def initialize_names(root, configured):
    """Add only missing names, preserving aliases, embeddings and other rosters."""
    root = Path(root)
    path = root / 'data/visitor_assistant/supervisor_names.json'
    with enrollment_lock():
        names = read_json(path, {'schema': 1, 'people': []})
        if names.get('schema') != 1:
            raise ValueError('Unsupported names schema')
        mapping = resolve_ids(names['people'], configured)
        for key, d in configured.items():
            if key in mapping:
                continue
            if any(p['id'] == key for p in names['people']):
                raise ValueError('Roster ID belongs to another name: ' + key)
            names['people'].append(dict(id=key, name=d['name'], aliases=d['aliases']))
        atomic_json(path, names)
    return resolve_ids(names['people'], configured)


def set_availability(root, configured, key, state, now=None):
    """Update one explicitly selected supervisor under the shared enrollment lock."""
    if key not in configured or state not in STATES:
        raise ValueError('Unknown supervisor or availability state')
    root = Path(root)
    path = root / 'data/visitor_assistant'
    run_path = root / 'runs/LATEST.txt'
    if not run_path.is_file() or not run_path.read_text().strip():
        raise RuntimeError('Start the camera/navigation service first')
    run = run_path.read_text().strip()
    with enrollment_lock():
        names = read_json(path / 'supervisor_names.json', {'people': []})
        mapping = resolve_ids(names['people'], configured)
        if key not in mapping:
            raise ValueError('Run init-roster first')
        session = read_json(
            path / 'supervisor_presence.json', {'schema': 1, 'run': run, 'people': {}}
        )
        if session.get('schema') != 1:
            raise ValueError('Unsupported presence schema')
        if session.get('run') != run:
            session = dict(schema=1, run=run, people={})
        session['people'][mapping[key]] = dict(
            state=state, confirmed_unix_s=time.time() if now is None else now
        )
        atomic_json(path / 'supervisor_presence.json', session)
    return {'id': key, 'availability': state, 'run': run}


def session_roster(root, available, now=None):
    """One atomic availability update; enrollment names and vectors stay intact."""
    if available not in ('none', 'arash', 'fallah', 'both'):
        raise ValueError('Unknown roster selection.')
    selected = (
        set()
        if available == 'none'
        else {'arash', 'fallah'} if available == 'both' else {available}
    )
    settings = read_json(root / 'visitor_assistant_demo/settings.json', {})
    configured = settings['supervisors']
    run_file = root / 'runs/LATEST.txt'
    if not run_file.is_file() or not run_file.read_text().strip():
        raise RuntimeError('Start the managed navigation service before setting real availability.')
    run = run_file.read_text().strip()
    stamp = time.time() if now is None else now
    folder = root / 'data/visitor_assistant'
    with enrollment_lock():
        names = read_json(folder / 'supervisor_names.json', {'schema': 1, 'people': []})
        if names.get('schema') != 1:
            raise ValueError('Unsupported supervisor-name schema.')
        mapping = resolve_ids(names['people'], configured)
        missing = selected - mapping.keys()
        if missing:
            raise RuntimeError(
                'Selected supervisor has no resolved enrolled name: ' + ', '.join(sorted(missing))
            )
        saved = read_json(
            folder / 'supervisor_presence.json', {'schema': 1, 'people': {}, 'run': run}
        )
        if saved.get('schema') != 1:
            raise ValueError('Unsupported supervisor-presence schema.')
        if saved.get('run') != run:
            saved = dict(schema=1, people={}, run=run)
        for key, roster_id in mapping.items():
            saved['people'][roster_id] = dict(
                state='available' if key in selected else 'unavailable', confirmed_unix_s=stamp
            )
        atomic_json(folder / 'supervisor_presence.json', saved)
    result = dict(
        selected=sorted(selected),
        states={k: 'available' if k in selected else 'unavailable' for k in mapping},
        run=run,
    )
    print('SESSION_SUPERVISORS ' + json.dumps(result), flush=True)
    return result
