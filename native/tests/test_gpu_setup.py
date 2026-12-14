"""Exercise the real installer against the TensorRT Python API contract.

No CUDA device, ROS node, download or motor command is used by these tests.
The successful Python profile setter intentionally returns None.
"""

from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'tools/setup_people_gpu.py'
spec = importlib.util.spec_from_file_location('setup_people_gpu_under_test', SCRIPT)
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


def fake_trt(declared, *, setter_error=None, valid=True, stored=None, index=0):
    events = []

    class Profile:
        def set_shape(self, name, minimum, optimum, maximum):
            events.append(('set', name, minimum, optimum, maximum))
            if setter_error:
                raise setter_error
            self.shapes = (minimum, optimum, maximum)
            # Match TensorRT Python: no returned success boolean.

        def get_shape(self, name):
            return self.shapes if stored is None else stored

        def __bool__(self):
            return valid

    class Config:
        def set_memory_pool_limit(self, *args):
            pass

        def set_flag(self, *args):
            pass

        def add_optimization_profile(self, profile):
            events.append(('add',))
            return index

    class Builder:
        def __init__(self, logger):
            pass

        def create_network(self, flags):
            return types.SimpleNamespace(
                num_inputs=1,
                get_input=lambda i: types.SimpleNamespace(name='input.1', shape=declared),
            )

        def create_builder_config(self):
            return Config()

        def create_optimization_profile(self):
            return Profile()

        def build_serialized_network(self, network, config):
            events.append(('build',))
            return b'engine'

    class Parser:
        def __init__(self, network, logger):
            pass

        def parse_from_file(self, path):
            return True

    class Logger:
        INFO = 1

        def __init__(self, level):
            pass

    return (
        types.SimpleNamespace(
            __version__='10.3.0',
            Logger=Logger,
            Builder=Builder,
            OnnxParser=Parser,
            init_libnvinfer_plugins=lambda *a: None,
            NetworkDefinitionCreationFlag=types.SimpleNamespace(EXPLICIT_BATCH=0),
            MemoryPoolType=types.SimpleNamespace(WORKSPACE=0),
            BuilderFlag=types.SimpleNamespace(FP16=0),
        ),
        events,
    )


class ShapeContractTests(unittest.TestCase):
    def build(self, declared, requested=(1, 3, 112, 112), **kw):
        api, events = fake_trt(declared, **kw)
        with patch.dict('sys.modules', tensorrt=api), redirect_stdout(io.StringIO()):
            result = setup.build_model(Path('w600k_r50.onnx'), requested)
        return result, events

    def test_dynamic_batch_setter_returning_none_and_profile_index_zero_succeed(self):
        result, events = self.build((-1, 3, 112, 112))
        self.assertEqual(result, b'engine')
        self.assertEqual([e[0] for e in events], ['set', 'add', 'build'])

    def test_dynamic_scrfd_dimensions_get_fixed_batch_one_profile(self):
        result, events = self.build((-1, 3, -1, -1), (1, 3, 640, 640))
        self.assertEqual(result, b'engine')
        self.assertEqual(events[0][2:], ((1, 3, 640, 640),) * 3)

    def test_static_osnet_needs_no_optimization_profile(self):
        result, events = self.build((1, 3, 256, 128), (1, 3, 256, 128))
        self.assertEqual(result, b'engine')
        self.assertEqual(events, [('build',)])

    def test_true_dimension_mismatch_reports_declared_and_requested(self):
        for declared in ((-1, 4, 112, 112), (-1, 3, 224, 224), (3, 112, 112)):
            with self.subTest(declared=declared):
                with self.assertRaisesRegex(RuntimeError, 'declared=.*requested='):
                    self.build(declared)

    def test_setter_exception_is_preserved_with_model_details(self):
        with self.assertRaisesRegex(RuntimeError, 'w600k_r50.onnx.*rejected by API'):
            self.build((-1, 3, 112, 112), setter_error=ValueError('rejected by API'))

    def test_invalid_or_unset_profile_is_rejected(self):
        for kw in ({'valid': False}, {'stored': []}):
            with self.subTest(kw=kw):
                with self.assertRaisesRegex(RuntimeError, 'Invalid TensorRT profile'):
                    self.build((-1, 3, 112, 112), **kw)

    def test_negative_profile_registration_result_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, 'Cannot register'):
            self.build((-1, 3, 112, 112), index=-1)


class ResumeTests(unittest.TestCase):
    def run_setup(self, verification_error=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / 'models'
            models.mkdir()
            (root / 'assets').mkdir()
            sources = {}
            for key, shape in [
                ('body', (1, 3, 256, 128)),
                ('face', (1, 3, 112, 112)),
                ('detector', (1, 3, 640, 640)),
            ]:
                name = key + '.onnx'
                data = (key + ' ONNX fixture').encode()
                sources[key] = (name, hashlib.sha256(data).hexdigest(), shape)
                (models / name).write_bytes(data)
                if key == 'body':
                    (root / 'assets' / name).write_bytes(data)
            engine = models / 'body_fp16.engine'
            engine.write_bytes(b'previous OSNet engine')
            previous_engine = engine.read_bytes()
            signature = dict(
                source=sources['body'][1],
                tensorrt='10.3.0',
                shape=list(sources['body'][2]),
                precision='FP16',
            )
            setup.write_json(
                models / 'body_build.json',
                dict(signature=signature, engine_sha256=setup.sha(engine)),
            )
            active = models / 'manifest.json'
            active.write_text('{"old":"active"}\n')
            before = active.read_bytes()
            builds = []
            checked = []

            def build(path, shape):
                builds.append(path.name)
                return ('built ' + path.name).encode()

            def verify(directory, manifest):
                checked.append(manifest)
                if verification_error:
                    raise RuntimeError('numerical check failed')
                return {'passed': True}

            modules = {
                'tensorrt': types.SimpleNamespace(__version__='10.3.0'),
                'trt_engine': types.SimpleNamespace(Cuda=lambda: None),
                'check_people_gpu': types.SimpleNamespace(verify=verify),
            }
            output = io.StringIO()
            with (
                patch.dict('sys.modules', modules),
                patch.object(setup, 'ROOT', root),
                patch.object(setup, 'SOURCES', sources),
                patch.object(setup, 'build_model', side_effect=build),
                patch.object(setup, 'download') as download,
                redirect_stdout(output),
            ):
                if verification_error:
                    with self.assertRaisesRegex(RuntimeError, 'numerical check failed'):
                        setup.main()
                    self.assertEqual(active.read_bytes(), before)
                else:
                    setup.main()
                    self.assertEqual(json.loads(active.read_text())['backend'], 'TENSORRT_GPU_FP16')
                    self.assertEqual((models / 'manifest_before_gpu.json').read_bytes(), before)
                download.assert_not_called()
            self.assertEqual(builds, ['face.onnx', 'detector.onnx'])
            self.assertEqual(engine.read_bytes(), previous_engine)
            self.assertIn('REUSING verified engine: body_fp16.engine', output.getvalue())
            self.assertEqual(len(checked), 1)

    def test_resume_reuses_osnet_and_downloads_then_validates_before_activation(self):
        self.run_setup()

    def test_numerical_failure_keeps_prior_model_configuration(self):
        self.run_setup(verification_error=True)


if __name__ == '__main__':
    unittest.main()
