#!/usr/bin/env python3
"""Separate stationary voice enrollment, run before the main people console."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from core import Roster, FileTransaction, CaptureInterrupted, commit, association
from voice_client import Voice, yes_no, resolve_spoken_name, capture_views, stop_child


class ExclusiveEnrollment:
    """The existing console binds 41001; holding it prevents concurrent arming."""

    def __init__(self):
        self.file = open('/tmp/go1_supervisor_enrollment.lock', 'a')
        self.sock = None
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind(('0.0.0.0', 41001))
        except OSError as exc:
            self.close()
            raise RuntimeError(
                'Close every goal/people console and other enrollment first (port 41001 is in use).'
            ) from exc

    def close(self):
        if self.sock is not None:
            self.sock.close()
        self.file.close()


class TextVoice:
    """Optional diagnostic mode; follows exactly the same confirmation policy."""

    def say(self, text, check=lambda: None):
        check()
        print('ROBOT: ' + text, flush=True)

    def listen(self, mode='name', check=lambda: None):
        check()
        text = input('YOU: ')
        check()
        return text

    def close(self):
        pass


def current_run(root):
    path = Path(root) / 'runs/LATEST.txt'
    if not path.is_file():
        raise RuntimeError(
            'Start the existing camera/navigation service first; no current run found'
        )
    value = path.read_text().strip()
    if not value:
        raise RuntimeError('Empty current run marker')
    return value


def registration_loop(voice, node, book, roster, run, root, logs):
    """Readiness gates every transaction, including retries; no spoken busy loop."""
    pending_message = None
    while True:
        node.reset()
        # Unlike initial startup, recovery has no retry/exit countdown. A real
        # driver fault stays visible and paused until fixed; it is never cleared.
        node.wait_ready(seconds=None, stable_seconds=1.0)
        if current_run(root) != run:
            raise RuntimeError('Camera service restarted during registration. Restart enrollment.')
        transaction_started = False
        try:
            if pending_message:
                voice.say(pending_message, check=node.check)
                pending_message = None
            key = resolve_spoken_name(voice, roster, node.check)
            if key is None:
                return
            transaction_started = True
            profile = roster.require(key)
            fingerprint = roster.fingerprint()
            voice.say(
                'Thank you, '
                + profile['name']
                + '. Stand about one point eight to two metres ahead, centered and facing the camera. If your body is cut off, move back slightly.',
                check=node.check,
            )
            node.acquire()
            poses = capture_views(voice, node, book)
            preview = association(book, roster, key, poses)
            print(
                'ENROLLMENT_REVIEW: '
                + json.dumps(
                    dict(
                        id=key,
                        name=profile['name'],
                        person=preview['person'],
                        match_reports=preview['reports'],
                        poses=[
                            dict(label=v['label'], face_samples=v['face_samples']) for v in poses
                        ],
                    )
                ),
                flush=True,
            )
            replacing = preview['person'] is not None
            prompt = (
                (
                    'I will replace the saved body and face templates for '
                    if replacing
                    else 'I will save these captures under '
                )
                + profile['name']
                + '. '
            )
            if replacing and not any(p.get('face') is not None for p in poses):
                prompt += (
                    'No usable face was captured, so this will remove any old face templates. '
                )
            prompt += 'Is that correct?'
            if not yes_no(voice, prompt, node.check):
                pending_message = 'Nothing was saved for this capture. We can try again.'
                continue
            node.check()
            if current_run(root) != run:
                raise RuntimeError(
                    'Camera service restarted during registration. Restart enrollment.'
                )
            result = commit(book, roster, key, poses, run, fingerprint, True)
            print('SUPERVISOR_REGISTERED: ' + json.dumps(result), flush=True)
            with open(logs / 'registered.jsonl', 'a') as events:
                events.write(json.dumps(result) + '\n')
            # Announce only after readiness recovers. A later hold must not say
            # an already committed registration was discarded.
            pending_message = (
                'Registration complete for '
                + profile['name']
                + '. The next supervisor may step forward. Say finish if no one else is here.'
            )
        except (CaptureInterrupted, ValueError) as exc:
            evidence = dict(
                event='ENROLLMENT_PAUSED',
                error=str(exc),
                transaction_discarded=transaction_started,
                first_hold=node.first_hold,
                current=node.snapshot(),
            )
            print('ENROLLMENT_PAUSED: ' + json.dumps(evidence, allow_nan=False), flush=True)
            with open(logs / 'events.jsonl', 'a') as events:
                events.write(json.dumps(evidence, allow_nan=False) + '\n')
            if transaction_started:
                pending_message = 'The interrupted capture was not saved. Please face the camera and register again.'
            # No speech here. Re-enter wait_ready before name, playback or capture.
            # Entire interrupted transaction is discarded, never joined across
            # an uncertain track/robot state.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', default=str(Path(__file__).resolve().parents[1]))
    p.add_argument('--audio-root', default='/mnt/nvme/projects/go1_simple_demo')
    p.add_argument('--face-source', choices=['zed', 'realsense'], default='zed')
    p.add_argument(
        '--text',
        action='store_true',
        help='Typed dialogue for testing camera registration without audio',
    )
    p.add_argument(
        '--check',
        action='store_true',
        help='Warm models, test speech and readiness; do not enroll anyone',
    )
    args = p.parse_args()
    root = Path(args.root).resolve()
    sys.path.insert(0, str(root / 'src/go1_navigation/scripts'))
    from recognition_profile import gallery_for

    roster = Roster(root)
    if not roster.names['people']:
        raise RuntimeError('Add supervisor names with supervisors.py add-name before enrollment')
    run = current_run(root)
    ownership = ExclusiveEnrollment()
    worker = camera = voice = log = None

    def stop(signum, frame):
        raise KeyboardInterrupt()

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)
    logs = root / 'runs' / ('enrollment_' + time.strftime('%Y%m%d_%H%M%S') + '_' + str(os.getpid()))
    logs.mkdir(parents=True, mode=0o700)
    print('Enrollment logs: ' + str(logs), flush=True)
    print('ENROLLMENT_REVISION: ENROLLMENT_QUIET_RECOVERY_V1', flush=True)
    try:
        FileTransaction(root)  # Unfinished writes require explicit recovery first.
        manifest = json.loads((root / 'models/manifest.json').read_text())
        book = gallery_for(root, manifest)
        if book.load_errors:
            raise RuntimeError(
                'Gallery load errors must be reviewed: ' + '; '.join(book.load_errors)
            )
        log = open(logs / 'embedding_worker.log', 'a', buffering=1)
        worker = subprocess.Popen(
            [
                sys.executable,
                str(root / 'src/go1_navigation/scripts/embedding_worker.py'),
                '--models',
                str(root / 'models'),
                '--face-source',
                args.face_source,
                '--calibration',
                str(root / 'config/realsense_extrinsics.json'),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        from capture_ros import Camera

        camera = Camera(book.model_key)
        node = camera.node
        node.worker_process = worker
        node.wait_ready()
        if args.text:
            voice = TextVoice()
        else:
            voice = Voice(args.audio_root, logs / 'audio.log')
            print('Warming existing speech models...', flush=True)
            info = voice.call('warm', check=node.check, timeout=180.0)
            print('AUDIO_MODELS_WARM: ' + json.dumps(info), flush=True)
        voice.say(
            'Supervisor registration is ready. The robot will remain stationary. Only one participant should be visible at a time.',
            check=node.check,
        )
        if args.check:
            print(
                'ENROLLMENT_CHECK_PASS: warm models, camera scale, stationary disarmed driver and audio playback. No gallery writes.',
                flush=True,
            )
            return
        roster.start_session(run)
        registration_loop(voice, node, book, roster, run, root, logs)
        print('ENROLLMENT_FINISHED: ' + json.dumps(roster.snapshot(book, run)), flush=True)
        voice.say('Registration is finished. You can now start the main people console.')
    finally:
        if voice is not None:
            voice.close()
        if camera is not None:
            camera.close()
        stop_child(worker)
        if log is not None:
            log.close()
        ownership.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print(
            'ENROLLMENT_CANCELED: completed registrations retained; current unconfirmed capture discarded.',
            flush=True,
        )
    except Exception as exc:
        print(
            'ENROLLMENT_ERROR: ' + type(exc).__name__ + ': ' + str(exc), file=sys.stderr, flush=True
        )
        raise SystemExit(1)
