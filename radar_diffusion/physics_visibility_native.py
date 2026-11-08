"""Optional compiled raster backend for :mod:`physics_visibility`.

The shared library is built only when callers explicitly select the native
backend.  It is stored under ``runs/physics_visibility_native`` by default,
which is ignored by the repository, and may be overridden by the caller.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import shlex
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np


_COMPILE_FLAGS = ('-O3', '-ffp-contract=off', '-fno-fast-math', '-std=c++11',
                  '-fPIC', '-shared')
_LIBRARIES = {}
_LIBRARIES_LOCK = threading.Lock()


def _source_path():
    return Path(__file__).with_name('physics_visibility_native.cpp')


def _build_spec(cache_dir=None):
    source = _source_path()
    source_bytes = source.read_bytes()
    source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    compiler = os.environ.get('CXX', 'g++')
    compiler_command = tuple(shlex.split(compiler))
    if not compiler_command:
        raise RuntimeError('CXX is empty; set CXX to a working C++ compiler')
    build_identity = '\0'.join((*compiler_command, *_COMPILE_FLAGS)).encode('utf-8')
    build_sha256 = hashlib.sha256(source_bytes + b'\0' + build_identity).hexdigest()
    if cache_dir is None:
        root = Path(__file__).resolve().parents[1]
        cache_dir = root / 'runs' / 'physics_visibility_native'
    cache_dir = Path(cache_dir).expanduser().resolve()
    library_path = cache_dir / f'libphysics_visibility_raster_{build_sha256[:20]}.so'
    return dict(
        source_sha256=source_sha256,
        build_sha256=build_sha256,
        compiler=compiler_command,
        compile_flags=_COMPILE_FLAGS,
        source_path=source,
        library_path=library_path,
    )


def native_build_info(cache_dir=None):
    """Return JSON-friendly provenance without compiling the shared library."""
    spec = _build_spec(cache_dir)
    return {
        'raster_backend': 'native',
        'native_source_sha256': spec['source_sha256'],
        'native_build_sha256': spec['build_sha256'],
        'native_compiler': list(spec['compiler']),
        'native_compile_flags': list(spec['compile_flags']),
        'native_library_path': str(spec['library_path']),
    }


def _compile_library(spec):
    if not sys.platform.startswith('linux'):
        raise RuntimeError(
            'The native visibility raster backend currently requires Linux and g++')
    target = spec['library_path']
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_suffix(target.suffix + '.lock')
    # flock serializes first-use compilation across independent worker processes.
    try:
        import fcntl
    except ImportError as exc:  # pragma: no cover - guarded by Linux-only support
        raise RuntimeError('Native library compilation requires POSIX file locks') from exc

    try:
        with lock_path.open('a+b') as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                if target.is_file():
                    return target
                temporary = target.with_name(
                    f'{target.name}.tmp-{os.getpid()}-{threading.get_ident()}')
                command = [
                    *spec['compiler'], *spec['compile_flags'],
                    str(spec['source_path']), '-o', str(temporary),
                ]
                try:
                    result = subprocess.run(command, check=False, capture_output=True,
                                            text=True)
                except OSError as exc:
                    raise RuntimeError(
                        f'Could not start native compiler {spec["compiler"]!r}: {exc}') from exc
                if result.returncode != 0:
                    temporary.unlink(missing_ok=True)
                    details = '\n'.join(part for part in
                                        (result.stdout.strip(), result.stderr.strip()) if part)
                    raise RuntimeError(
                        'Native visibility library compilation failed with command '
                        f'{command!r} (exit {result.returncode})'
                        + (f':\n{details}' if details else ''))
                if not temporary.is_file():
                    raise RuntimeError(
                        'Native compiler reported success but produced no shared library')
                os.replace(temporary, target)
                return target
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    except OSError as exc:
        raise RuntimeError(f'Cannot prepare native library cache at {target.parent}: {exc}') from exc


def _load_library(cache_dir=None):
    spec = _build_spec(cache_dir)
    if not sys.platform.startswith('linux'):
        raise RuntimeError(
            'The native visibility raster backend currently requires Linux and g++')
    key = str(spec['library_path'])
    library = _LIBRARIES.get(key)
    if library is not None:
        return library
    with _LIBRARIES_LOCK:
        library = _LIBRARIES.get(key)
        if library is None:
            path = _compile_library(spec)
            try:
                library = ctypes.CDLL(str(path))
            except OSError as exc:
                raise RuntimeError(f'Could not load native visibility library {path}: {exc}') from exc
            function = library.physics_visibility_rasterize
            double_ptr = ctypes.POINTER(ctypes.c_double)
            byte_ptr = ctypes.POINTER(ctypes.c_uint8)
            int32_ptr = ctypes.POINTER(ctypes.c_int32)
            function.argtypes = [
                double_ptr, byte_ptr, byte_ptr, double_ptr, double_ptr, byte_ptr,
                ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double,
                int32_ptr, double_ptr,
            ]
            function.restype = ctypes.c_int
            _LIBRARIES[key] = library
    return library


def rasterize(triangles, front, in_front, radar, directions, feasible, n,
              angle_limit_deg, sub_step_deg, *, cache_dir=None):
    """Rasterize triangles to nearest face/range arrays using the C++ backend."""
    triangles = np.ascontiguousarray(triangles, dtype=np.float64)
    front = np.ascontiguousarray(front, dtype=np.uint8).reshape(-1)
    in_front = np.ascontiguousarray(in_front, dtype=np.uint8).reshape(-1, 3)
    radar = np.ascontiguousarray(radar, dtype=np.float64).reshape(3)
    directions = np.ascontiguousarray(directions, dtype=np.float64).reshape(-1, 3)
    feasible = np.ascontiguousarray(feasible, dtype=np.uint8).reshape(-1)
    face_count = len(triangles)
    pixel_count = int(n) * int(n)
    if (triangles.shape != (face_count, 3, 3) or len(front) != face_count
            or in_front.shape != (face_count, 3) or len(directions) != pixel_count
            or len(feasible) != pixel_count):
        raise ValueError('Native raster input arrays have inconsistent shapes')
    depth = np.full(pixel_count, np.inf, dtype=np.float64)
    pixel_face = np.full(pixel_count, -1, dtype=np.int32)
    library = _load_library(cache_dir)
    status = library.physics_visibility_rasterize(
        triangles.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        front.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        in_front.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        radar.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        directions.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        feasible.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int(face_count), ctypes.c_int(int(n)),
        ctypes.c_double(float(angle_limit_deg)), ctypes.c_double(float(sub_step_deg)),
        pixel_face.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        depth.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    if status != 0:
        raise RuntimeError(f'Native visibility rasterizer failed with status {status}')
    return depth, pixel_face
