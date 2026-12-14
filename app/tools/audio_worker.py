#!/usr/bin/env python3
"""Reuse installed EMEET recovery, Whisper and Piper. No legacy dialogue worker.

Run in the existing GPU audio environment. All output WAVs, cancel flags,
diagnostics and state belong to this candidate's private directory.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback


def compatible(source):
    source = Path(source).resolve()
    sys.path.insert(0, str(source))
    from visitor_assistant_demo import (
        audio_output,
        conversation_audio,
        physical_audio,
        turn_audio,
        duplex_recovery,
    )

    required = [
        (audio_output, 'say', ('speech', 'text', 'cancel_file', 'chunk_limit')),
        (audio_output, 'configure', ('speech', 'root')),
        (physical_audio, 'prepare', ('root', 'recovery')),
        (physical_audio, 'attach', ('speech', 'recovery', 'ready', 'cancel_file')),
        (physical_audio, 'before_listen', ('speech',)),
        (physical_audio, 'after_listen', ('speech', 'result')),
        (physical_audio, 'health', ('speech',)),
        (conversation_audio, 'listen', ('speech', 'seconds')),
        (turn_audio, 'remaining_speech', ('text', 'result')),
    ]
    for module, name, fields in required:
        obj = getattr(module, name, None)
        if obj is None or not set(fields).issubset(inspect.signature(obj).parameters):
            raise RuntimeError(
                'Installed audio API missing: '
                + module.__name__
                + '.'
                + name
                + '. No production files were changed. Share this run archive.'
            )
    if not hasattr(physical_audio, 'PhysicalBackend') or not hasattr(
        duplex_recovery, 'DuplexRecovery'
    ):
        raise RuntimeError(
            'The installed duplex reconnect layer is missing. No production files were changed.'
        )
    speech_file = source / 'supervisor_enrollment/audio_worker.py'
    spec = importlib.util.spec_from_file_location('go1_existing_speech_only', speech_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, 'Speech'):
        raise RuntimeError('Existing Speech class is missing')
    for owner, name in (
        (module, 'audio_settings'),
        (module.Speech, 'listen'),
        (module.Speech, 'synthesize'),
        (conversation_audio, 'ConversationMicrophone'),
    ):
        if not hasattr(owner, name):
            raise RuntimeError('Existing audio interface missing: ' + name)
    modules = [
        audio_output,
        conversation_audio,
        physical_audio,
        turn_audio,
        duplex_recovery,
        module,
    ]
    for imported in modules:
        if not Path(imported.__file__).resolve().is_relative_to(source):
            raise RuntimeError(
                'Audio module resolved outside selected source: ' + str(imported.__file__)
            )
    fingerprint = {
        str(Path(m.__file__).resolve()): hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
        for m in modules
    }
    return (
        audio_output,
        conversation_audio,
        physical_audio,
        turn_audio,
        duplex_recovery,
        module,
    ), fingerprint


class CancelFlags:
    """Read-only union: a child must never clear the navigation-owned stop flag."""

    def __init__(self, *paths):
        self.paths = [Path(p) for p in paths if p]

    def exists(self):
        return any(p.exists() for p in self.paths)


class Worker:
    def __init__(self, source, audio_root, private_root, cancel, external_cancel=None):
        self.source = Path(source).resolve()
        self.audio_root = Path(audio_root).resolve()
        self.root = Path(private_root).resolve()
        self.cancel = Path(cancel).resolve()
        if not self.cancel.is_relative_to(self.root):
            raise ValueError('Cancel flag must be private')
        expected = self.source / 'runtime/visitor_assistant_demo/cancel_audio'
        if external_cancel is not None and Path(external_cancel).resolve() != expected:
            raise ValueError('External cancel must be the selected mission stop flag')
        self.cancel_flags = CancelFlags(self.cancel, external_cancel)
        self.root.mkdir(parents=True, exist_ok=True)
        temp = self.root / 'tmp'
        temp.mkdir(exist_ok=True)
        tempfile.tempdir = str(temp)
        self.mods, self.hashes = compatible(self.source)
        self.output, self.capture, self.physical, self.turn, self.duplex, self.speech_module = (
            self.mods
        )
        self.speech = None
        self.recovery = None
        # Read selection data, not code, into the candidate's output root.
        selection = self.source / 'runtime/visitor_assistant_demo/audio_output.json'
        target = self.root / 'runtime/visitor_assistant_demo/audio_output.json'
        if selection.is_file():
            selected = json.loads(selection.read_text())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(selected))

    def operation(self, req):
        op = req['op']
        if op == 'check':
            _, config = self.speech_module.audio_settings(self.audio_root)
            return dict(
                source_hashes=self.hashes,
                audio_config=config,
                recovery='INSTALLED_DUPLEX',
                private_audio_root=str(self.root),
                speech_models_loaded=False,
                legacy_dialogue_loaded=False,
                hardware_started=False,
            )
        if op == 'warm':
            started = time.monotonic()
            if self.recovery is None:
                backend = self.physical.PhysicalBackend()
                backend.cancel_file = self.cancel_flags
                self.recovery = self.duplex.DuplexRecovery(backend, self.output.emit)
            self.recovery, ready = self.physical.prepare(self.root, self.recovery)
            if self.speech is None:
                self.speech = self.speech_module.Speech(self.audio_root)
            self.output.configure(self.speech, self.root)
            if not isinstance(self.speech.mic, self.capture.ConversationMicrophone):
                self.speech.mic = self.capture.ConversationMicrophone(self.speech.mic)
            self.physical.attach(self.speech, self.recovery, ready, self.cancel)
            self.speech.mic.cancel_file = self.cancel_flags
            self.recovery.backend.cancel_file = self.cancel_flags
            cfg = self.speech.mic.configure(
                float(req.get('wait_seconds', 30)),
                req.get('threshold'),
                float(req.get('end_silence', 1)),
            )
            return dict(
                ready=True,
                model=self.speech.model,
                device='cuda',
                compute=self.speech.compute,
                devices=self.speech.devices,
                capture=cfg,
                pcm_verified=ready.get('pcm_verified', False),
                warm_s=time.monotonic() - started,
                source_hashes=self.hashes,
            )
        if self.speech is None:
            raise RuntimeError('Speech is not warm')
        if op == 'health':
            return self.physical.health(self.speech)
        if op == 'listen':
            fail = self.physical.before_listen(self.speech)
            if fail is not None:
                return fail
            return self.physical.after_listen(self.speech, self.capture.listen(self.speech, 20.0))
        if op == 'say':
            result = self.output.say(self.speech, req['text'], self.cancel_flags, chunk_limit=240)
            result['remaining_text'] = self.turn.remaining_speech(req['text'], result)
            # Invalidate microphone PCM after output transport trouble. The next
            # health/listen must verify duplex readiness, not just an output name.
            if not result.get('playback_ok'):
                self.recovery.invalidate_pcm()
            return result
        raise ValueError('Unknown audio operation: ' + op)


def main():
    p = argparse.ArgumentParser()
    for key in ('source', 'audio-root', 'private-root', 'cancel'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--external-cancel')
    args = p.parse_args()
    worker = None
    for line in sys.stdin:
        req = {}
        try:
            req = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if worker is None:
                    worker = Worker(
                        args.source,
                        args.audio_root,
                        args.private_root,
                        args.cancel,
                        args.external_cancel,
                    )
                result = worker.operation(req)
            response = dict(ok=True, id=req.get('id'), data=result)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            response = dict(ok=False, id=req.get('id'), error=type(exc).__name__ + ': ' + str(exc))
        print(json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
