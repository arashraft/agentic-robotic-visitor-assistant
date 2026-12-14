"""Per-run identity storage for one-person role testing.

The same observed body may play two logical roles. Real supervisor enrollment is
only read; names and any adaptive gallery writes go to disposable run storage.
This does not fabricate a second biometric identity or relax navigation checks.
"""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil


def _files(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError('Solo identity input must not be a symlink: ' + str(path))
    if not path.exists():
        return []
    if path.is_file():
        return [path]
    result = []
    for item in path.rglob('*'):
        if item.is_symlink():
            raise ValueError('Solo identity input contains a symlink: ' + str(item))
        if item.is_file():
            result.append(item)
    return sorted(result)


def fingerprint(source):
    source = Path(source)
    names = {}
    for relative in (
        'data/people_gallery',
        'data/visitor_assistant/visitor_names.json',
        'config/people_recognition.json',
    ):
        for path in _files(source / relative):
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            names[str(path.relative_to(source))] = digest.hexdigest()
    return names


def prepare(source, output):
    """Copy bytes, never links; don't copy the production visitor-name database."""
    source = Path(source).resolve()
    output = Path(output).resolve()
    root = output / 'solo_identity'
    if root.exists() or root.is_symlink():
        raise ValueError('Solo identity directory must be new')
    gallery = source / 'data/people_gallery'
    if not gallery.is_dir():
        raise ValueError('Existing people gallery is required for the solo test')
    before = fingerprint(source)
    root.mkdir(parents=True, exist_ok=False)
    shutil.copytree(gallery, root / 'data/people_gallery')
    config = source / 'config/people_recognition.json'
    if config.is_file():
        (root / 'config').mkdir()
        shutil.copy2(config, root / 'config/people_recognition.json')
    if fingerprint(source) != before:
        raise RuntimeError(
            'Enrollment changed while making the solo copy; retry after closing enrollment'
        )
    # Also verify that the copied gallery has the intended bytes.
    copied = fingerprint(root)
    expected = {k: v for k, v in before.items() if k != 'data/visitor_assistant/visitor_names.json'}
    if copied != expected:
        raise RuntimeError('Solo gallery copy did not verify')
    (output / 'solo_original_identity.json').write_text(
        json.dumps(dict(source=str(source), files=before), indent=2)
    )
    return root


def verify(source, output):
    before = json.loads((Path(output) / 'solo_original_identity.json').read_text())
    if before['source'] != str(Path(source).resolve()):
        raise ValueError('Wrong solo source root')
    after = fingerprint(source)
    old = before['files']
    changed = sorted(k for k in set(old) | set(after) if old.get(k) != after.get(k))
    return dict(
        unchanged=not changed,
        changed_files=changed,
        note='Original gallery and visitor names checked; no automatic restoration.',
    )


@contextmanager
def gallery_scope(root):
    """Redirect only this process's navigator construction, then restore factory.

    PeopleMission imports gallery_for inside __init__; all subsequent learning
    uses self.book. Model files, robot settings and ROS stay at the normal root.
    """
    if root is None:
        yield
        return
    import recognition_profile

    original = recognition_profile.gallery_for
    identity_root = Path(root).resolve()
    calls = []

    def isolated(_root, manifest):
        book = original(identity_root, manifest)
        if not Path(book.directory).resolve().is_relative_to(identity_root / 'data/people_gallery'):
            raise RuntimeError('Navigator gallery is not inside solo identity storage')
        calls.append(book)
        return book

    recognition_profile.gallery_for = isolated
    try:
        yield
        if not calls:
            raise RuntimeError(
                'Navigator did not use the isolated gallery factory; solo run stopped before navigation'
            )
    finally:
        recognition_profile.gallery_for = original


def worker_root(output, requested):
    if requested is None:
        return None
    expected = Path(output).resolve() / 'solo_identity'
    if (
        Path(requested).is_symlink()
        or Path(requested).resolve() != expected
        or not expected.is_dir()
    ):
        raise ValueError('Solo identity root must be the private directory of this run')
    return expected
