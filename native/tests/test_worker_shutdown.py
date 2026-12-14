"""Exercise actual shutdown code without ROS or a CUDA context."""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
from pathlib import Path
import threading
import types
import unittest

PATH = Path(__file__).resolve().parents[1] / 'src/go1_navigation/scripts/embedding_worker.py'
TREE = ast.parse(PATH.read_text())


class ExternalShutdownException(Exception):
    pass


class ShutdownTests(unittest.TestCase):
    def main_env(self, error):
        calls = []
        lock = io.StringIO()
        node = types.SimpleNamespace(
            close=lambda: calls.append('close'), destroy_node=lambda: calls.append('destroy')
        )

        def spin(n):
            raise error

        parser = argparse.ArgumentParser()
        parser.parse_args = lambda: types.SimpleNamespace()
        env = dict(
            __file__=str(PATH),
            Path=Path,
            argparse=types.SimpleNamespace(ArgumentParser=lambda: parser),
            fcntl=types.SimpleNamespace(flock=lambda *a: None, LOCK_EX=1, LOCK_NB=2),
            open=lambda *a: lock,
            rclpy=types.SimpleNamespace(
                init=lambda: None, spin=spin, try_shutdown=lambda: calls.append('shutdown')
            ),
            Worker=lambda a: node,
            ExternalShutdownException=ExternalShutdownException,
        )
        fn = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(PATH), 'exec'), env)
        return env, calls, lock, node

    def test_external_context_shutdown_is_clean_and_releases_all_resources(self):
        env, calls, lock, node = self.main_env(ExternalShutdownException())
        output = io.StringIO()
        with redirect_stdout(output):
            env['main']()
        self.assertEqual(calls, ['close', 'destroy', 'shutdown'])
        self.assertTrue(lock.closed)
        self.assertIn('EMBEDDING_WORKER_STOPPED', output.getvalue())

    def test_real_worker_error_is_not_hidden_as_normal_shutdown(self):
        env, calls, lock, node = self.main_env(RuntimeError('real failure'))
        with self.assertRaisesRegex(RuntimeError, 'real failure'):
            env['main']()
        self.assertEqual(calls, ['close', 'destroy', 'shutdown'])
        self.assertTrue(lock.closed)

    def test_cleanup_error_does_not_skip_ros_destroy_or_lock_release(self):
        env, calls, lock, node = self.main_env(ExternalShutdownException())

        def fail():
            raise RuntimeError('CUDA cleanup failed')

        node.close = fail
        with (
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(RuntimeError, 'CUDA cleanup failed'),
        ):
            env['main']()
        self.assertEqual(calls, ['destroy', 'shutdown'])
        self.assertTrue(lock.closed)

    def test_unload_runs_on_owner_thread_after_queued_work_and_close_is_idempotent(self):
        cls = next(n for n in TREE.body if isinstance(n, ast.ClassDef))
        env = {'Node': object}
        exec(compile(ast.Module(body=[cls], type_ignores=[]), str(PATH), 'exec'), env)
        node = env[cls.name].__new__(env[cls.name])
        node.pool = ThreadPoolExecutor(max_workers=1)
        calls = []
        node.pool.submit(lambda: calls.append(('infer', threading.get_ident())))
        node.unload = lambda: calls.append(('unload', threading.get_ident()))
        node.close()
        node.close()
        self.assertEqual([c[0] for c in calls], ['infer', 'unload'])
        self.assertEqual(calls[0][1], calls[1][1])
        self.assertNotEqual(calls[0][1], threading.get_ident())
