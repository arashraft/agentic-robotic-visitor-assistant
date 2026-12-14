#!/usr/bin/env python3
"""Stationary audio interaction, with real operator-identified supervisor speech."""
import argparse
import asyncio
import fcntl
import json
import os
from pathlib import Path
import sys
import zipfile
from cli import Console, roster, progress
from fast_agent.knowledge import Knowledge
from fast_agent.model import Model
from fast_agent.logging import RunLog
from audio_agent import REVISION
from audio_agent.client import AudioClient
from audio_agent.controller import Controller
from audio_agent.dialogue import AudioEngine, AudioModel
from audio_agent.app import AudioApp

ROOT = Path(__file__).resolve().parent


def archive(log, snapshot=None):
    if snapshot is not None:
        try:
            (log.folder / 'audio_session.json').write_text(
                json.dumps(snapshot, ensure_ascii=False, indent=2)
            )
        except OSError as exc:
            print('SESSION_COPY_WARNING:', str(exc), flush=True)
    log.file.close()
    log.text.close()
    target = log.folder.with_suffix('.zip')
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as z:
        for path in log.folder.rglob('*'):
            if not path.is_file() or path.suffix not in ('.json', '.jsonl', '.log', '.txt'):
                continue
            if 'tmp' in path.relative_to(log.folder).parts:
                continue
            z.write(path, path.relative_to(log.folder))
    return target


async def main_async(args, var):
    log = RunLog(var, 'audio_' + args.command)
    audio = AudioClient(ROOT, args.source, log.folder / 'audio')
    kb = Knowledge(ROOT, log)
    model = Model(args.model, log)
    app = None
    try:
        log(
            'configuration',
            revision=REVISION,
            model=model.name,
            source=str(args.source),
            stationary=True,
            motion=False,
            real_supervisor_audio=True,
            operator_speaker_identity=True,
            production_modified=False,
            private_enrollment=False,
        )
        print('LOG_FOLDER:', log.folder, flush=True)
        report = await progress(audio.request('check', 45), 'CHECKING_INSTALLED_AUDIO')
        print('AUDIO_COMPATIBILITY', json.dumps(report, ensure_ascii=False), flush=True)
        print('MODEL', json.dumps(await model.check(args.switch_model)), flush=True)
        available = roster(args.available, kb.people)
        if args.command == 'check':
            print(
                'CHECK_OK: installed audio interfaces/config and model present. No microphone capture, speaker playback or motion.'
            )
            return 0
        print('TEXT_MODELS_LOADING', flush=True)
        try:
            print(
                'RETRIEVAL_READY',
                json.dumps(await progress(kb.start(var, args.source), 'PREPARING_PRIVATE_INDEX')),
                flush=True,
            )
        except Exception as exc:
            print(
                'RETRIEVAL_WARNING:',
                str(exc),
                '; using explicit lexical fallback this session.',
                flush=True,
            )
            log('retrieval_start_warning', error=str(exc))
        await progress(model.warm(), 'WARMING_MODEL')
        sessions = var / 'audio_sessions'
        if args.resume:
            saved = json.loads((sessions / 'last_session.json').read_text())
            controller = Controller('', [], kb.people, saved)
            controller.resume_role_check()
            print(
                'RESUME: session retained. Check /status and select /staff ID, /visitor, or /retry as appropriate.',
                flush=True,
            )
        else:
            controller = Controller(args.name, available, kb.people)
            controller.greeting()
        engine = AudioEngine(AudioModel(model), kb, log, args.deadline)
        print(
            'AUDIO_READY_POLICY',
            json.dumps(
                dict(
                    revision=REVISION,
                    model=model.name,
                    dialogue='visitor assistant',
                    available=available,
                    stationary=True,
                    real_replies=True,
                    motion=False,
                    single_llm=True,
                    visitor_deadline_s=args.deadline,
                    operator_speaker_identity=True,
                )
            ),
            flush=True,
        )
        app = AudioApp(controller, engine, audio, Console(), sessions, log, args)
        await app.run()
        return 0
    finally:
        for cleanup in (audio.close, model.close, kb.close):
            try:
                await cleanup()
            except Exception as exc:
                log('cleanup_warning', error=str(exc))
        try:
            print('\nSHARE_ZIP:', archive(log, app.c.data if app else None), flush=True)
        except Exception as exc:
            print('LOG_ARCHIVE_WARNING:', str(exc), '| LOG_FOLDER:', log.folder, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['check', 'chat'], nargs='?', default='chat')
    parser.add_argument('--source', type=Path, default=Path('/mnt/nvme/projects/go1_ros_people_v1'))
    parser.add_argument('--model', default='base')
    parser.add_argument('--switch-model', action='store_true')
    parser.add_argument('--available', default='both')
    parser.add_argument('--name', default='')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--deadline', type=float, default=12)
    parser.add_argument('--speech-wait', type=float, default=30)
    parser.add_argument('--end-silence', type=float, default=1)
    parser.add_argument('--mic-threshold', type=float)
    args = parser.parse_args()
    if not ROOT.is_relative_to(Path('/mnt/nvme')) or not os.path.ismount('/mnt/nvme'):
        parser.error('Extract this application under mounted /mnt/nvme')
    if not 6 <= args.deadline <= 40:
        parser.error('--deadline must be 6–40 seconds')
    if not 2 <= args.speech_wait <= 120:
        parser.error('--speech-wait must be 2–120 seconds')
    if not 0.3 <= args.end_silence <= 3:
        parser.error('--end-silence must be 0.3–3 seconds')
    if args.mic_threshold is not None and not 0.00001 <= args.mic_threshold <= 1:
        parser.error('--mic-threshold must be 0.00001–1')
    os.umask(0o077)
    var = ROOT / 'var'
    var.mkdir(exist_ok=True)
    lock = (var / 'audio_console.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return asyncio.run(main_async(args, var))
    except BlockingIOError:
        print('Another audio console from this folder is running. Close it first.')
        return 2
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print('AUDIO_STARTUP_ERROR:', type(exc).__name__ + ': ' + str(exc), flush=True)
        return 1
    finally:
        lock.close()


if __name__ == '__main__':
    raise SystemExit(main())
