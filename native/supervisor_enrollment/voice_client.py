"""Bounded subprocess RPC and guided name/pose dialogue. No ROS/motor interface."""

import json
import os
from pathlib import Path
import queue
import signal
import subprocess
import threading
import time
import uuid
from core import confirmation, propose_name, CaptureInterrupted


def stop_child(process):
    if process is None:
        return
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=4)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=3)


class Voice:
    def __init__(self, audio_root, logfile):
        root = Path(audio_root).resolve()
        if not (root / 'scripts/50_demo_env.sh').is_file():
            raise RuntimeError(
                'Existing visitor audio environment not found: ' + str(root) + '; use --audio-root'
            )
        self.log = open(logfile, 'a', buffering=1)
        worker = str(Path(__file__).resolve().with_name('audio_worker.py'))
        self.process = subprocess.Popen(
            [
                'bash',
                '-c',
                'set -e; export GO1_DEMO_ROOT="$1"; cd -- "$GO1_DEMO_ROOT"; '
                'source "$GO1_DEMO_ROOT/scripts/50_demo_env.sh"; '
                'exec python3 "$2" --root "$GO1_DEMO_ROOT"',
                'enrollment-audio',
                str(root),
                worker,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        self.responses = queue.Queue()
        threading.Thread(target=self.reader, daemon=True).start()

    def reader(self):
        for line in self.process.stdout:
            try:
                self.responses.put(json.loads(line))
            except ValueError:
                self.log.write('Non-JSON audio output: ' + line)
        self.responses.put(dict(ok=False, error='Audio subprocess exited'))

    def call(self, op, check=lambda: None, timeout=60.0, **data):
        # A known hold must prevent the request, not be noticed after playback.
        check()
        key = uuid.uuid4().hex
        if self.process.poll() is not None:
            raise RuntimeError('Audio worker exited; inspect enrollment audio.log')
        self.process.stdin.write(json.dumps(dict(op=op, request_id=key, **data)) + '\n')
        self.process.stdin.flush()
        deadline = time.monotonic() + timeout
        interrupted = None
        while time.monotonic() < deadline:
            if interrupted is None:
                try:
                    check()
                except CaptureInterrupted as exc:
                    interrupted = exc
            try:
                response = self.responses.get(timeout=0.1)
            except queue.Empty:
                continue
            if response.get('request_id') not in (None, key):
                continue
            if interrupted is not None:
                raise interrupted
            if not response.get('ok'):
                raise RuntimeError(response.get('error', 'Audio failure'))
            return response
        raise RuntimeError('Audio operation timed out: ' + op)

    def say(self, text, check=lambda: None):
        check()
        print('ROBOT: ' + text, flush=True)
        return self.call('say', check=check, text=text)

    def listen(self, mode='name', check=lambda: None):
        response = self.call(
            'listen',
            check=check,
            mode=mode,
            seconds=16 if mode == 'spelling' else 6 if mode == 'confirm' else 8,
        )
        print('HEARD: ' + repr(response.get('text', '')), flush=True)
        return response.get('text', '')

    def close(self):
        stop_child(self.process)
        self.log.close()


def yes_no(voice, prompt, check=lambda: None):
    for _ in range(3):
        voice.say(prompt, check=check)
        answer = confirmation(voice.listen('confirm', check=check))
        if answer is not None:
            return answer
        prompt = 'I did not get a clear confirmation. Please say yes, correct, or no.'
    return False


def resolve_spoken_name(voice, roster, check=lambda: None):
    spelled = False
    for attempt in range(6):
        prompt = (
            'Please spell your full name slowly, letter by letter. You can use alpha, bravo, and other NATO words.'
            if spelled
            else 'Please say your full name. Say finish when everyone present is registered.'
        )
        voice.say(prompt, check=check)
        heard = voice.listen('spelling' if spelled else 'name', check=check)
        if heard.strip().lower().strip('.!? ') in ('finish', 'finished', 'done'):
            if yes_no(voice, 'Finish supervisor registration now?', check):
                return None
            continue
        candidate, reason = propose_name(heard, roster.names['people'], spelled)
        if candidate is None:
            voice.say(
                'I could not select one name confidently. Please try your full name or its spelling.',
                check=check,
            )
            spelled = not spelled
            continue
        name = candidate['name']
        spelled_name = ', '.join(c.upper() if c.isalpha() else ' ' for c in name)
        prompt = 'I matched ' + name + '. Is that your name? Please say yes, correct, or no.'
        if spelled:
            prompt = 'I matched ' + name + ', spelled ' + spelled_name + '. Is that correct?'
        if yes_no(voice, prompt, check):
            return candidate['id']
        spelled = True
    raise ValueError(
        'Name unresolved. Check the name-only roster or add a pronunciation alias, then retry.'
    )


POSES = [
    (
        'front',
        'Face the camera, stand about one point eight to two metres away, and keep your arms relaxed.',
    ),
    (
        'right',
        'Turn your whole body about forty five degrees to your right. Stay in the same place.',
    ),
    (
        'left',
        'Now turn to face about forty five degrees to your left from the original forward direction. Stay in place.',
    ),
    ('front_check', 'Face the camera again for the final capture.'),
]


def capture_views(voice, camera, book):
    from core import make_pose

    views = []
    for label, prompt in POSES:
        camera.check()
        voice.say(prompt, check=camera.check)
        if not yes_no(
            voice, 'Are you in position and ready? Please say yes, correct, or no.', camera.check
        ):
            raise CaptureInterrupted('POSE_NOT_CONFIRMED')
        voice.say('Hold still. Capturing now.', check=camera.check)
        samples = camera.capture_burst(label, body_only_wait=4.0)
        pose = make_pose(samples, book, label)
        views.append(pose)
        print(
            json.dumps(
                dict(
                    event='POSE_CAPTURED',
                    pose=label,
                    body_samples=pose['body_samples'],
                    face_samples=pose['face_samples'],
                    orientation_verified=False,
                )
            ),
            flush=True,
        )
        message = (
            'Body capture complete. The face was not clear enough in this view.'
            if pose['face_samples'] == 0 and label in ('front', 'front_check')
            else 'Capture complete.'
        )
        voice.say(message, check=camera.check)
    return views
