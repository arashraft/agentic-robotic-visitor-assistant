#!/usr/bin/env python3
"""Resident speech subprocess in the existing visitor-assistant environment.

No ROS imports, LLM, retriever, GPU-package installation or movement commands.
One request at a time. Record only after playback has finished.
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback
import wave


def audio_settings(root):
    """Check the old project's environment contract before audio/GPU imports."""
    root = Path(root).resolve()
    expected = root / 'config/system.yaml'
    configured = os.environ.get('GO1_CONFIG', '')
    demo_root = os.environ.get('GO1_DEMO_ROOT', '')
    if not demo_root or Path(demo_root).resolve() != root:
        raise RuntimeError(
            'GO1_DEMO_ROOT must be set to '
            + str(root)
            + ' before sourcing scripts/50_demo_env.sh; use the enrollment launcher'
        )
    if not configured or Path(configured).resolve() != expected.resolve():
        raise RuntimeError('Speech GO1_CONFIG=' + repr(configured) + '; expected ' + str(expected))
    if not expected.is_file():
        raise FileNotFoundError(
            'Existing visitor audio configuration missing: '
            + str(expected)
            + '; select the existing project with --audio-root'
        )
    os.chdir(root)
    sys.path.insert(0, str(root))
    from config import settings as system_settings
    from visitor_assistant.settings import load_settings

    if Path(system_settings.CONFIG_PATH).resolve() != expected.resolve():
        raise RuntimeError('Imported audio settings use a different system configuration')
    cfg = load_settings(root)
    details = dict(
        revision='ENROLLMENT_AUDIO_ROOT_V1',
        audio_root=str(root),
        system_config=str(expected),
        settings_module=str(system_settings.__file__),
        visitor_config=str(root / 'config/visitor_assistant.json'),
        model=cfg['asr_model'],
        compute=cfg['asr_compute_type'],
    )
    print('AUDIO_CONFIG_READY ' + json.dumps(details), file=sys.stderr, flush=True)
    return cfg, details


class Speech:
    def __init__(self, root):
        root = Path(root).resolve()
        cfg, self.config_details = audio_settings(root)
        from audio.live_audio import LiveMicrophone, play_wav, choose_pulse_device
        from config.settings import get
        from faster_whisper import WhisperModel
        import ctranslate2
        import numpy as np

        try:
            from piper.voice import PiperVoice
        except ImportError:
            from piper import PiperVoice
        self.mic = LiveMicrophone()
        self.play = play_wav
        self.mic.rate = 16000
        self.mic.channels = 1
        self.mic.chunk_samples = self.mic.rate * self.mic.chunk_ms // 1000
        self.mic.chunk_bytes = self.mic.chunk_samples * 2
        self.mic.end_silence = 0.8
        self.devices = dict(
            microphone=choose_pulse_device('source', get('audio.capture_source', 'auto')),
            speaker=choose_pulse_device('sink', get('audio.playback_sink', 'auto')),
        )
        compute = cfg['asr_compute_type']
        if compute not in ctranslate2.get_supported_compute_types('cuda', 0):
            raise RuntimeError('Existing Whisper CUDA backend does not support ' + str(compute))
        self.whisper = WhisperModel(
            cfg['asr_model'],
            device='cuda',
            compute_type=compute,
            local_files_only=True,
            cpu_threads=2,
            num_workers=1,
        )
        self.model = cfg['asr_model']
        self.compute = compute
        voice_path = root / 'tts_models/en_US-amy-low.onnx'
        if not voice_path.is_file():
            from conversation.robot_tts import DEFAULT_MODEL

            voice_path = Path(DEFAULT_MODEL)
        if not voice_path.is_file() or not Path(str(voice_path) + '.json').is_file():
            raise RuntimeError('Existing Piper voice/config missing: ' + str(voice_path))
        # Small Piper remains on CPU; heavy ASR and appearance models use GPU.
        self.voice = PiperVoice.load(str(voice_path), use_cuda=False)
        self.temporary = tempfile.TemporaryDirectory(prefix='go1_enrollment_audio_')
        self.path = Path(self.temporary.name)
        list(
            self.whisper.transcribe(
                np.zeros(16000, np.float32), language='en', beam_size=1, vad_filter=False
            )[0]
        )
        self.synthesize('Ready.')

    def synthesize(self, text):
        if not isinstance(text, str) or not text.strip() or len(text) > 1800:
            raise ValueError('Invalid speech text')
        p = self.path / 'speech.wav'
        with wave.open(str(p), 'wb') as out:
            if hasattr(self.voice, 'synthesize_wav'):
                self.voice.synthesize_wav(text, out)
            else:
                self.voice.synthesize(text, out)
        return p

    def say(self, text):
        self.play(str(self.synthesize(text)))
        # Existing playback is synchronous; start a fresh recording afterward.
        time.sleep(0.4)
        return dict(spoken=text)

    def listen(self, seconds, mode):
        if not 2 <= seconds <= 20:
            raise ValueError('Recording duration out of range')
        self.mic.max_seconds = seconds
        path = self.path / 'microphone.wav'
        started = time.monotonic()
        try:
            self.mic.record_utterance(path)
            capture_s = time.monotonic() - started
            with wave.open(str(path), 'rb') as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                    raise ValueError('Expected mono 16 kHz signed 16-bit microphone audio')
            prompt = 'Spelled letters and NATO alphabet words.' if mode == 'spelling' else None
            # Do not prime with the proposed name or expected yes: that can
            # bias a quiet/unclear confirmation toward the desired response.
            began = time.monotonic()
            segments, _ = self.whisper.transcribe(
                str(path),
                language='en',
                beam_size=5,
                vad_filter=True,
                condition_on_previous_text=False,
                temperature=0.0,
                initial_prompt=prompt,
                no_speech_threshold=0.6,
                log_prob_threshold=-1.0,
            )
            rows = list(segments)
            text = ' '.join(s.text.strip() for s in rows).strip()
            confident = bool(
                text
                and rows
                and all(s.avg_logprob >= -1.0 and s.no_speech_prob < 0.6 for s in rows)
            )
            return dict(
                text=text if confident else '',
                raw_text=text,
                confident=confident,
                capture_s=capture_s,
                asr_s=time.monotonic() - began,
            )
        except RuntimeError as exc:
            return dict(text='', confident=False, reason=str(exc))
        finally:
            path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    args = parser.parse_args()
    speech = None
    for line in sys.stdin:
        req = {}
        response = {}
        try:
            req = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if req['op'] == 'check_config':
                    _, response = audio_settings(args.root)
                    response = dict(response, models_loaded=False)
                elif req['op'] == 'warm':
                    if speech is None:
                        speech = Speech(args.root)
                    response = dict(
                        model=speech.model, device='cuda', compute=speech.compute, **speech.devices
                    )
                elif speech is None:
                    raise RuntimeError('Speech is not warm')
                elif req['op'] == 'say':
                    response = speech.say(req['text'])
                elif req['op'] == 'listen':
                    response = speech.listen(float(req.get('seconds', 8)), req.get('mode', 'name'))
                else:
                    raise ValueError('Unknown speech operation')
            response.update(ok=True, request_id=req.get('request_id'))
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            response = dict(
                ok=False,
                request_id=req.get('request_id'),
                error=type(exc).__name__ + ': ' + str(exc),
            )
        print(json.dumps(response, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
