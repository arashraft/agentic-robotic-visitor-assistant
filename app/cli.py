#!/usr/bin/env python3
"""Text-only visitor trial. All inputs stay local; all writes stay in this folder."""
import argparse
import asyncio
import contextlib
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from fast_agent import REVISION
from fast_agent.engine import Engine
from fast_agent.knowledge import Knowledge
from fast_agent.logging import RunLog
from fast_agent.model import Model
from fast_agent import state

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/mnt/nvme/projects/go1_ros_people_v1')


def roster(text, people):
    if text == 'both':
        return list(people)
    if text == 'none':
        return []
    ids = list(dict.fromkeys(text.split(',')))
    if set(ids) - set(people):
        raise ValueError('Unknown supervisor ID: ' + text)
    return ids


async def progress(coroutine, label):
    task = asyncio.create_task(coroutine)
    start = time.monotonic()
    try:
        while not task.done():
            await asyncio.wait({task}, timeout=3)
            if not task.done():
                print(label + ' elapsed_s=' + str(round(time.monotonic() - start)), flush=True)
        return await task
    except BaseException:
        task.cancel()
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await task
        raise


class Console:
    def __init__(self):
        self.loop = asyncio.get_running_loop()
        self.queue = asyncio.Queue()
        self.loop.add_reader(sys.stdin.fileno(), self.read)

    def read(self):
        line = sys.stdin.readline()
        if line == '':
            self.loop.remove_reader(sys.stdin.fileno())
            self.queue.put_nowait(('/quit', time.monotonic()))
        else:
            self.queue.put_nowait((line.rstrip('\n'), time.monotonic()))

    async def get(self):
        return await self.queue.get()

    def close(self):
        self.loop.remove_reader(sys.stdin.fileno())


def deliver(result, log):
    print('\nASSISTANT:', result['answer'], flush=True)
    log.say('ASSISTANT', result['answer'])
    summary = {k: v for k, v in result.items() if k not in ('answer', 'session', 'parts')}
    summary.update(
        ended=result['session']['ended'],
        pending=result['session']['pending'],
        requests=[
            dict(id=r['id'], person=r['person'], status=r['status'])
            for r in result['session']['requests']
        ],
    )
    print('STATE', json.dumps(summary, ensure_ascii=False), flush=True)
    # No state transition is accepted before the result was delivered to terminal.
    save_session(result['session'])
    return result['session']


def save_session(session):
    try:
        state.save(ROOT / 'var' / 'last_session.json', session)
    except (OSError, ValueError) as exc:
        print(
            'SESSION_SAVE_WARNING: ' + str(exc) + '; continuing with this session in memory.',
            flush=True,
        )


async def chat(engine, args, log):
    s = state.new_session(args.name, roster(args.available, engine.kb.people))
    print('SESSION:', s['id'])
    print('TEXT ONLY: simulated supervisor requests; no audio, camera, messages or movement.')
    print(
        'Commands: /new, /status, /available IDs|both|none, /reset-topic, /cancel, /depart, /reply ID TEXT, /recover, /quit'
    )
    print(
        'Type a question. /cancel, /depart and /quit work while generating. Ordinary questions are not queued.'
    )
    console = Console()
    task = None
    reader = None
    notice = None
    ready_at = time.monotonic()
    print('YOU> ', end='', flush=True)
    try:
        while True:
            if not reader:
                reader = asyncio.create_task(console.get())
            waiting = {reader}
            if task:
                waiting.add(task)
            ready, _ = await asyncio.wait(waiting, timeout=1, return_when=asyncio.FIRST_COMPLETED)
            if task and task in ready:
                try:
                    s = deliver(await task, log)
                except asyncio.CancelledError:
                    pass
                except Exception as exc:
                    # Invalid input or an unexpected delivery error must not
                    # terminate the interactive loop. Keep the last session.
                    print('\nTURN_WARNING:', type(exc).__name__ + ': ' + str(exc), flush=True)
                    print(
                        'ASSISTANT: I could not process that turn. You can ask another question.',
                        flush=True,
                    )
                    log('console_turn_error', detail=type(exc).__name__ + ': ' + str(exc))
                task = None
                ready_at = time.monotonic()
                if s['ended']:
                    print(
                        'Visit closed conversationally. Another question can continue; /new starts a different visitor.'
                    )
                print('YOU> ', end='', flush=True)
            if task and time.monotonic() >= notice:
                print(
                    '\nGENERATING elapsed_s='
                    + str(round(time.monotonic() - started))
                    + ' deadline_s='
                    + str(args.deadline),
                    flush=True,
                )
                notice = time.monotonic() + 3
            if reader not in ready:
                continue
            text, received_at = reader.result()
            text = text.strip()
            reader = None
            if not text:
                continue
            if text in ('/cancel', '/depart', '/quit'):
                if task:
                    task.cancel()
                    with contextlib.suppress(Exception, asyncio.CancelledError):
                        await task
                    task = None
                    print('\nTURN_CANCELED: no partial answer or new request was committed.')
                if text == '/depart':
                    s = state.depart(s)
                    save_session(s)
                    print('VISITOR_DEPARTED: session closed; search-ready event only. No movement.')
                if text == '/quit':
                    return
                print('YOU> ', end='', flush=True)
                continue
            if task:
                print('\nNOT_SUBMITTED: wait for the answer or use /cancel.', flush=True)
                continue
            if not text.startswith('/') and received_at < ready_at:
                print(
                    '\nNOT_SUBMITTED: that line arrived before the answer was delivered. Please enter it again.',
                    flush=True,
                )
                print('YOU> ', end='', flush=True)
                continue
            try:
                if text == '/new':
                    s = state.new_session(args.name, s['available'])
                    print('NEW_SESSION', s['id'])
                elif text == '/reset-topic':
                    s = state.reset_topic(s)
                    print('Topic context cleared. Submitted requests remain in this session.')
                elif text == '/status':
                    print(json.dumps(s, ensure_ascii=False, indent=2))
                elif text.startswith('/available '):
                    s['available'] = roster(text.split(' ', 1)[1], engine.kb.people)
                    print('AVAILABLE', s['available'])
                elif text.startswith('/reply '):
                    _, rid, reply = text.split(' ', 2)
                    s, message = state.reply(s, rid, reply, engine.kb.people)
                    print(
                        'ASSISTANT:',
                        message if not s['ended'] else 'Reply saved for the ended session.',
                    )
                    log.say('SUPERVISOR', message)
                elif text == '/recover':
                    await progress(engine.model.recover(), 'RELEASING_MODEL')
                    print(
                        'MODEL_RELEASED. The next question makes a fresh bounded attempt. No old question was replayed.'
                    )
                elif text.startswith('/'):
                    print('Unknown command.')
                elif s['ended'] and s.get('ended_by') != 'MODEL':
                    print('Operator departure ended this visit. Use /new.')
                else:
                    log.say('VISITOR', text)
                    started = time.monotonic()
                    notice = started + 3
                    task = asyncio.create_task(engine.turn(s, text))
                    continue
                save_session(s)
            except Exception as exc:
                print('COMMAND_ERROR:', type(exc).__name__ + ': ' + str(exc), flush=True)
            print('YOU> ', end='', flush=True)
    finally:
        for t in (task, reader):
            if t:
                t.cancel()
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await t
        console.close()


async def main_async(args, var):
    log = RunLog(var, args.command)
    kb = Knowledge(ROOT, log)
    model = Model(args.model, log)
    try:
        log(
            'configuration',
            revision=REVISION,
            model=model.name,
            deadline=args.deadline,
            kb_sha256=kb.corpus.version,
            production_modified=False,
            simulation=True,
            hardware=False,
        )
        if args.command == 'check':
            print(
                'PACKAGE',
                json.dumps(
                    dict(
                        revision=REVISION,
                        documents=kb.corpus.documents,
                        passages=len(kb.corpus.rows),
                        private_folder=str(ROOT),
                        frozen_retriever_source=str(SOURCE),
                        python=sys.executable,
                    )
                ),
            )
            print('MODEL', json.dumps(await model.check(args.switch_model)))
            return 0
        if args.command == 'diagram':
            print(Engine(model, kb).graph.get_graph().draw_mermaid())
            return 0
        if args.lexical:
            print('LEXICAL_TEST_ONLY: GPU retrieval is disabled explicitly.')
        else:
            print('TEXT_MODELS_LOADING', flush=True)
            try:
                ready = await progress(
                    kb.start(var, SOURCE, args.command == 'index'), 'PREPARING_PRIVATE_INDEX'
                )
                print('RETRIEVAL_READY', json.dumps(ready), flush=True)
            except Exception as exc:
                log('retrieval_start_error', detail=str(exc))
                if args.command == 'index':
                    raise
                print(
                    'RETRIEVAL_WARNING: '
                    + str(exc)
                    + '; using explicit LEXICAL_FALLBACK for this session.',
                    flush=True,
                )
        if args.command == 'index':
            return 0
        print('MODEL', json.dumps(await model.check(args.switch_model)), flush=True)
        await progress(model.warm(), 'WARMING_MODEL')
        print(
            'READY',
            json.dumps(
                dict(
                    revision=REVISION,
                    model=model.name,
                    deadline_s=args.deadline,
                    content_turn_calls=2,
                    control_turn_calls=1,
                    automatic_repair_calls=0,
                    hardware=False,
                    private_kb=True,
                )
            ),
            flush=True,
        )
        engine = Engine(model, kb, log, args.deadline)
        if args.command in ('canary', 'replay', 'probe'):
            from fast_agent.live_checks import canary, probe

            return await (probe if args.command == 'probe' else canary)(
                engine, args, log, deliver, progress
            )
        await chat(engine, args, log)
        return 0
    finally:
        for cleanup in (model.close, kb.close):
            try:
                await cleanup()
            except Exception as exc:
                log('cleanup_error', detail=type(exc).__name__ + ': ' + str(exc))
        try:
            print('\nSHARE_ZIP:', log.finish(), flush=True)
        except (OSError, ValueError) as exc:
            print('LOG_ARCHIVE_UNAVAILABLE:', str(exc), 'LOG_FOLDER:', log.folder, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'command',
        choices=['chat', 'check', 'index', 'canary', 'replay', 'probe', 'diagram'],
        nargs='?',
        default='chat',
    )
    parser.add_argument('--model', default='base')
    parser.add_argument('--switch-model', action='store_true')
    parser.add_argument('--available', default='both')
    parser.add_argument('--name', default='')
    parser.add_argument('--deadline', type=float, default=12)
    parser.add_argument(
        '--lexical', action='store_true', help='Explicit CPU lexical-only test mode'
    )
    parser.add_argument(
        '--keep-going',
        action='store_true',
        default=True,
        help='Collect every live case (now the default); preserve all quality failures',
    )
    parser.add_argument(
        '--fail-fast',
        action='store_false',
        dest='keep_going',
        help='Stop the diagnostic canary at its first quality failure',
    )
    args = parser.parse_args()
    if not 6 <= args.deadline <= 40:
        parser.error('--deadline must be between 6 and 40 seconds')
    if not ROOT.is_relative_to(Path('/mnt/nvme')) or not os.path.ismount('/mnt/nvme'):
        parser.error('Extract this package under the mounted /mnt/nvme before running')
    os.umask(0o077)
    var = ROOT / 'var'
    var.mkdir(exist_ok=True)
    lock = (var / 'console.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return asyncio.run(main_async(args, var))
    except BlockingIOError:
        print('Another console from this folder is running. Close it first.')
        return 2
    except KeyboardInterrupt:
        print('\nStopped.')
        return 130
    except Exception as exc:
        print('STARTUP_ERROR:', type(exc).__name__ + ': ' + str(exc))
        return 1
    finally:
        lock.close()


if __name__ == '__main__':
    raise SystemExit(main())
