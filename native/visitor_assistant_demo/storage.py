"""Atomic data writes; the enrollment lock is shared with the existing addon."""

import contextlib
import fcntl
import json
import os
from pathlib import Path
import tempfile


def read_json(path, default):
    p = Path(path)
    return json.loads(p.read_text()) if p.is_file() else default


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as out:
            json.dump(data, out, indent=2, ensure_ascii=False, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextlib.contextmanager
def enrollment_lock(path='/tmp/go1_supervisor_enrollment.lock'):
    with open(path, 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Finish enrollment before updating the roster') from exc
        yield
