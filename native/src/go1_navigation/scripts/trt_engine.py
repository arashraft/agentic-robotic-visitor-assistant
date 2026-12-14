"""TensorRT 10 named-tensor execution using the installed CUDA runtime.

One owner thread, fixed batch/shape, pinned reusable buffers, one CUDA stream.
No PyCUDA, PyTorch, OpenCV CUDA build, GPU ORT wheel or ROS dependency needed.
"""

import ctypes as C
import ctypes.util
import glob
from pathlib import Path
import threading
import time
import numpy as np


class Cuda:
    def __init__(self):
        candidates = [ctypes.util.find_library('cudart'), '/usr/local/cuda/lib64/libcudart.so']
        candidates += glob.glob('/usr/local/cuda*/targets/aarch64-linux/lib/libcudart.so.*')
        self.lib = None
        for candidate in candidates:
            if not candidate:
                continue
            try:
                self.lib = C.CDLL(candidate)
                break
            except OSError:
                pass
        if self.lib is None:
            raise RuntimeError('CUDA runtime not found; source tools/env.sh and check JetPack')
        signatures = {
            'cudaSetDevice': [C.c_int],
            'cudaGetDeviceCount': [C.POINTER(C.c_int)],
            'cudaMalloc': [C.POINTER(C.c_void_p), C.c_size_t],
            'cudaFree': [C.c_void_p],
            'cudaHostAlloc': [C.POINTER(C.c_void_p), C.c_size_t, C.c_uint],
            'cudaFreeHost': [C.c_void_p],
            'cudaMemcpyAsync': [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_void_p],
            'cudaDeviceGetStreamPriorityRange': [C.POINTER(C.c_int), C.POINTER(C.c_int)],
            'cudaStreamCreateWithPriority': [C.POINTER(C.c_void_p), C.c_uint, C.c_int],
            'cudaStreamSynchronize': [C.c_void_p],
            'cudaStreamDestroy': [C.c_void_p],
        }
        for name, args in signatures.items():
            fun = getattr(self.lib, name)
            fun.argtypes = args
            fun.restype = C.c_int
        self.lib.cudaGetErrorString.argtypes = [C.c_int]
        self.lib.cudaGetErrorString.restype = C.c_char_p
        count = C.c_int()
        self.call('cudaGetDeviceCount', C.byref(count))
        if count.value < 1:
            raise RuntimeError('No CUDA GPU available')
        self.call('cudaSetDevice', 0)

    def call(self, name, *args):
        code = getattr(self.lib, name)(*args)
        if code:
            raise RuntimeError(
                name + ': ' + self.lib.cudaGetErrorString(code).decode(errors='replace')
            )


class Engine:
    def __init__(self, path):
        import tensorrt as trt

        if int(trt.__version__.split('.')[0]) != 10:
            raise RuntimeError('This runner requires installed TensorRT 10.x')
        self.owner = threading.get_ident()
        self.cuda = Cuda()
        self.stream = C.c_void_p()
        self.buffers = {}
        self.closed = False
        self.logger = trt.Logger(trt.Logger.WARNING)
        trt.init_libnvinfer_plugins(self.logger, '')
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(Path(path).read_bytes())
        if self.engine is None:
            raise RuntimeError('Cannot load TensorRT engine; rebuild on this Jetson')
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError('Cannot allocate TensorRT execution context')
        self.inputs = []
        self.outputs = []
        self.last_seconds = 0.0
        try:
            least, greatest = C.c_int(), C.c_int()
            self.cuda.call('cudaDeviceGetStreamPriorityRange', C.byref(least), C.byref(greatest))
            self.cuda.call('cudaStreamCreateWithPriority', C.byref(self.stream), 1, least.value)
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                    self.inputs.append(name)
                    if -1 in self.engine.get_tensor_shape(name):
                        shape = tuple(self.engine.get_tensor_profile_shape(name, 0)[0])
                        if not self.context.set_input_shape(name, shape):
                            raise RuntimeError('Cannot set tensor shape ' + name)
                else:
                    self.outputs.append(name)
            if len(self.inputs) != 1:
                raise RuntimeError('Expected a single image input')
            missing = self.context.infer_shapes()
            if missing:
                raise RuntimeError('TensorRT shape inference needs ' + str(missing))
            for name in self.inputs + self.outputs:
                if self.engine.get_tensor_location(name) != trt.TensorLocation.DEVICE:
                    raise RuntimeError('Expected device tensor ' + name)
                shape = tuple(self.context.get_tensor_shape(name))
                if not shape or any(n <= 0 for n in shape):
                    raise RuntimeError('Unresolved tensor shape ' + name)
                dtype = np.dtype(trt.nptype(self.engine.get_tensor_dtype(name)))
                size = int(np.prod(shape)) * dtype.itemsize
                host = C.c_void_p()
                device = C.c_void_p()
                self.cuda.call('cudaHostAlloc', C.byref(host), size, 0)
                try:
                    self.cuda.call('cudaMalloc', C.byref(device), size)
                except Exception:
                    self.cuda.call('cudaFreeHost', host)
                    raise
                backing = (C.c_ubyte * size).from_address(host.value)
                arr = np.ctypeslib.as_array(backing).view(dtype).reshape(shape)
                self.buffers[name] = (arr, host, device, backing)
                if not self.context.set_tensor_address(name, device.value):
                    raise RuntimeError('Cannot bind tensor ' + name)
            self.input_shape = self.buffers[self.inputs[0]][0].shape
        except Exception:
            self.close()
            raise

    def __call__(self, value):
        if self.closed or threading.get_ident() != self.owner:
            raise RuntimeError('TensorRT engine owner thread mismatch or closed')
        start = time.perf_counter()
        name = self.inputs[0]
        arr, host, device, _ = self.buffers[name]
        if value.shape != arr.shape or not np.isfinite(value).all():
            raise ValueError('Invalid network input shape or values')
        np.copyto(arr, value, casting='same_kind')
        self.cuda.call('cudaMemcpyAsync', device, host, arr.nbytes, 1, self.stream)
        if not self.context.execute_async_v3(stream_handle=self.stream.value):
            raise RuntimeError('TensorRT execution failed')
        for name in self.outputs:
            arr, host, device, _ = self.buffers[name]
            self.cuda.call('cudaMemcpyAsync', host, device, arr.nbytes, 2, self.stream)
        self.cuda.call('cudaStreamSynchronize', self.stream)
        self.last_seconds = time.perf_counter() - start
        return {name: self.buffers[name][0].copy() for name in self.outputs}

    def close(self):
        if self.closed:
            return
        if threading.get_ident() != self.owner:
            raise RuntimeError('Close TensorRT on its owner thread')
        if self.stream.value:
            self.cuda.call('cudaStreamSynchronize', self.stream)
        self.context = None
        self.engine = None
        self.runtime = None
        for arr, host, device, backing in self.buffers.values():
            self.cuda.call('cudaFree', device)
            self.cuda.call('cudaFreeHost', host)
        self.buffers.clear()
        if self.stream.value:
            self.cuda.call('cudaStreamDestroy', self.stream)
        self.closed = True
