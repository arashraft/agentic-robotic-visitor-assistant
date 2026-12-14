"""One outstanding request; a deadline kills the entire child process group."""

import json
import os
import queue
import signal
import subprocess
import threading
import time
import uuid


class AudioOperationError(RuntimeError):
    """A completed audio request failed; the worker and its session still exist."""


class ResidentClient:
    def __init__(self, logfile, *, command):
        """Start an explicit worker command; callers select the Python environment.

        Each JSON request has one matching response. A protocol failure or
        deadline closes the whole process group, including recorder/player children.
        """
        if not command:
            raise ValueError('An explicit worker command is required')
        self.log = open(logfile, 'a', buffering=1)
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.log,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
        except BaseException:
            self.log.close()
            raise
        self.responses = queue.Queue(maxsize=32)
        self.closed = False
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                try:
                    row = json.loads(line)
                except ValueError:
                    if not self.log.closed:
                        self.log.write('NON_JSON ' + line[:2000])
                    continue
                try:
                    self.responses.put(row, timeout=0.2)
                except queue.Full:
                    return
        finally:
            try:
                self.responses.put_nowait(dict(ok=False, error='Worker exited'))
            except queue.Full:
                pass

    def call(self, op, timeout=60, **kwargs):
        """Send a correlated JSON request; keep the worker only for completed audio errors."""
        if self.closed or self.process.poll() is not None:
            raise RuntimeError('Resident worker is not running')
        key = uuid.uuid4().hex
        deadline = time.monotonic() + timeout
        try:
            self.process.stdin.write(json.dumps(dict(op=op, request_id=key, **kwargs)) + '\n')
            self.process.stdin.flush()
            while time.monotonic() < deadline:
                try:
                    result = self.responses.get(
                        timeout=min(0.2, max(0.001, deadline - time.monotonic()))
                    )
                except queue.Empty:
                    continue
                if not isinstance(result, dict):
                    raise RuntimeError('Invalid worker response')
                if result.get('request_id') is None:
                    raise RuntimeError(result.get('error', 'Worker response missing request ID'))
                if result.get('request_id') != key:
                    continue
                if not result.get('ok'):
                    # Only a matching response proves the request finished. EOF,
                    # missing IDs, deadlines and protocol failures still close
                    # the process group: never overlap an unknown active job.
                    if result.get('request_id') == key and op in (
                        'listen',
                        'say',
                        'robot_say',
                        'audio_devices',
                        'audio_health',
                        'audio_probe',
                    ):
                        raise AudioOperationError(result.get('error', 'Audio operation failed'))
                    raise RuntimeError(result.get('error', 'Worker failed'))
                return result['data']
            raise TimeoutError('Operation deadline: ' + op + '; worker stopped, no automatic retry')
        except AudioOperationError:
            raise
        except BaseException:
            self.close()
            raise

    def close(self):
        """Terminate the worker process group and close transport/log resources."""
        if self.closed:
            return
        self.closed = True
        # A child may have exited while its recorder/player remains. Clean the group.
        try:
            os.killpg(self.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(self.process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.process.wait(timeout=2)
        # SIGTERM may stop the worker before a descendant exits.
        try:
            os.killpg(self.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.thread.join(timeout=0.5)
        for pipe in (self.process.stdin, self.process.stdout):
            if pipe and not pipe.closed:
                pipe.close()
        self.log.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
