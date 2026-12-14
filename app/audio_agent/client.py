"""One cancellable speech subprocess, isolated from the language-model process."""

import asyncio
import contextlib
import json
import os
from pathlib import Path
import signal
import uuid


class AudioError(RuntimeError):
    pass


class AudioClient:
    def __init__(self, root, source, folder, command=None, external_cancel=None):
        self.root = Path(root)
        self.source = Path(source)
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.cancel_file = self.folder / 'cancel_audio'
        self.command = command
        self.proc = None
        self.log = None
        self.external_cancel = Path(external_cancel) if external_cancel else None
        self.lock = asyncio.Lock()
        self.warm = False

    async def start(self):
        if self.proc is not None and self.proc.returncode is None:
            return
        await self.close()
        if self.command is None:
            settings = json.loads(
                (self.source / 'visitor_assistant_demo/settings.json').read_text()
            )
            audio_root = Path(settings['audio_root']).resolve()
            if not (audio_root / 'scripts/50_demo_env.sh').is_file():
                raise AudioError('Existing audio environment is missing: ' + str(audio_root))
            cmd = [
                'bash',
                '-c',
                'set -e; export GO1_DEMO_ROOT="$1"; cd -- "$1"; '
                'source "$1/scripts/50_demo_env.sh"; export PYTHONDONTWRITEBYTECODE=1; '
                'exec python3 -B -u "$2" --source "$3" --audio-root "$1" --private-root "$4" --cancel "$5"',
                'go1-audio-only',
                str(audio_root),
                str(self.root / 'tools/audio_worker.py'),
                str(self.source),
                str(self.folder),
                str(self.cancel_file),
            ]
            if self.external_cancel:
                cmd[2] += ' --external-cancel "$6"'
                cmd.append(str(self.external_cancel))
        else:
            cmd = self.command
        env = dict(
            os.environ, PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'
        )
        self.log = (self.folder / 'audio_worker.log').open('a', buffering=1)
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=self.log,
                start_new_session=True,
                env=env,
                limit=2**20,
            )
        except BaseException:
            self.log.close()
            self.log = None
            raise

    async def request(self, op, timeout=60, **values):
        async with self.lock:
            await self.start()
            self.cancel_file.unlink(missing_ok=True)
            key = uuid.uuid4().hex

            async def exchange():
                self.proc.stdin.write((json.dumps(dict(op=op, id=key, **values)) + '\n').encode())
                await self.proc.stdin.drain()
                line = await self.proc.stdout.readline()
                if not line:
                    raise EOFError(
                        'Audio worker exited; saved speech and handoff state are retained'
                    )
                r = json.loads(line)
                if r.get('id') != key:
                    raise ValueError('Audio worker response ID mismatch')
                return r

            task = asyncio.create_task(exchange())
            try:
                # Shield lets a cancel flag stop the recorder/player gracefully;
                # wait for its acknowledgement before accepting a new operation.
                r = await asyncio.wait_for(asyncio.shield(task), timeout)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                self.cancel_file.touch()
                try:
                    await asyncio.wait_for(asyncio.shield(task), 2)
                except BaseException:
                    task.cancel()
                    await self.close()
                with contextlib.suppress(BaseException):
                    await task
                raise
            except BaseException:
                task.cancel()
                await self.close()
                with contextlib.suppress(BaseException):
                    await task
                raise
            if not r.get('ok'):
                raise AudioError(r.get('error', 'Audio operation failed'))
            if op == 'warm':
                self.warm = True
            return r['data']

    async def close(self):
        proc = self.proc
        self.proc = None
        self.warm = False
        if proc is not None:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, sig)
                try:
                    await asyncio.wait_for(proc.wait(), 1)
                except asyncio.TimeoutError:
                    continue
            if proc.stdin:
                proc.stdin.close()
        if self.log:
            self.log.close()
            self.log = None
