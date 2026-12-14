#!/usr/bin/env python3
"""One bounded language/audio bridge. Runs in the LangGraph environment."""
import argparse
import asyncio
import contextlib
import json
from pathlib import Path
import signal
import sys
import traceback

ROOT = Path(__file__).resolve().parent


async def run(args):
    sys.path.insert(0, str(args.source))
    from fast_agent.knowledge import Knowledge
    from fast_agent.model import Model
    from audio_agent.client import AudioClient
    from robot_agent.dialogue import RobotEngine, RobotModel
    from robot_agent.service import Bridge
    from visitor_assistant_demo.visitor_names import VisitorBook
    from visitor_assistant_demo.robot_dialogue import validate_proof
    from robot_agent.solo import worker_root

    identity_root = worker_root(args.output, args.solo_root)

    def log(event, **values):
        print(
            json.dumps(dict(event=event, **values), ensure_ascii=False), file=sys.stderr, flush=True
        )

    kb = Knowledge(ROOT, log)
    model = Model(args.model, log)
    audio = AudioClient(
        ROOT,
        args.source,
        args.output / 'audio',
        external_cancel=args.source / 'runtime/visitor_assistant_demo/cancel_audio',
    )
    bridge = Bridge(
        RobotEngine(RobotModel(model), kb, log, 12),
        audio,
        VisitorBook(identity_root or args.source),
        validate_proof,
        args.output / 'sessions',
        log,
        solo_name=args.visitor_name if identity_root else None,
    )
    reader = asyncio.StreamReader(limit=2**21)
    protocol = asyncio.StreamReaderProtocol(reader)
    loop = asyncio.get_running_loop()
    transport, _ = await loop.connect_read_pipe(lambda: protocol, sys.stdin)
    task = asyncio.current_task()
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        loop.add_signal_handler(sig, task.cancel)
    try:
        while line := await reader.readline():
            req = {}
            try:
                req = json.loads(line)
                op = req['op']
                with contextlib.redirect_stdout(sys.stderr):
                    if op == 'check':
                        result = dict(
                            audio=await audio.request('check', 45), model=await model.check(False)
                        )
                    elif op == 'warm_text':
                        result = await kb.start(ROOT / 'var', args.source)
                    elif op == 'warm_llm':
                        report = await model.check(True)
                        await model.warm()
                        result = report
                    elif op == 'warm_speech':
                        result = await audio.request(
                            'warm', 180, threshold=req.get('mic_threshold')
                        )
                    elif op == 'gpu_status':
                        result = await model.request('/api/ps')
                    else:
                        result = await bridge.operation(req)
                out = dict(ok=True, request_id=req.get('request_id'), data=result)
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                out = dict(
                    ok=False,
                    request_id=req.get('request_id'),
                    error=type(exc).__name__ + ': ' + str(exc),
                )
            print(json.dumps(out, ensure_ascii=False), flush=True)
    finally:
        transport.close()
        if bridge.c:
            with contextlib.suppress(Exception):
                bridge.persist()
        for cleanup in (audio.close, model.close, kb.close):
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await cleanup()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', default='base')
    p.add_argument('--solo-root', type=Path)
    p.add_argument('--visitor-name', default='Maya')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        asyncio.run(run(args))
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
