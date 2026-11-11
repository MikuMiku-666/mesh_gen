"""Adapt an existing upstream PyTorchEMD checkout for PyTorch 2.x + PPU.

Only patches by default. Compilation and runtime checks require explicit flags.
No packages, drivers, SDKs, or training processes are installed or changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


PATCH_VERSION = 'pytorch_emd_torch2_ppu_streams_v1'


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def transform_source(source):
    """Modernize host interfaces, retaining the upstream matching/cost kernels."""
    def replace(old, new, count):
        nonlocal source
        actual = source.count(old)
        if actual != count:
            raise ValueError(f'Unexpected upstream source: expected {count} occurrences of {old!r}, found {actual}')
        source = source.replace(old, new)

    replace('#include <THC/THC.h>', '\n'.join((
        '#include <c10/cuda/CUDAGuard.h>',
        '#include <c10/cuda/CUDAException.h>',
        '#include <c10/cuda/CUDAStream.h>',
    )), 1)
    source, count = re.subn(r'^#include <ATen/cuda/CUDAApplyUtils.cuh>[^\n]*\n', '', source, flags=re.MULTILINE)
    if count != 1:
        raise ValueError('Expected exactly one obsolete CUDAApplyUtils include')
    replace('x.type().is_cuda()', 'x.is_cuda()', 1)
    replace('AT_CHECK(', 'TORCH_CHECK(', 2)
    replace('xyz1.type()', 'xyz1.options()', 5)
    # Modern Tensor pointer access; no kernel arithmetic is changed here.
    if '.data<scalar_t>()' not in source:
        raise ValueError('Expected upstream tensor pointer calls')
    source = source.replace('.data<scalar_t>()', '.data_ptr<scalar_t>()')
    for tensor, axis, expected in (('xyz2', 0, 'b'), ('xyz1', 2, '3'), ('xyz2', 2, '3')):
        old = f'CHECK_EQ({tensor}.size({axis}), {expected});'
        new = f'TORCH_CHECK({tensor}.size({axis}) == {expected}, "Invalid EMD input shape");'
        replace(old, new, 3)
    replace('THCudaCheck(cudaGetLastError());', 'C10_CUDA_KERNEL_LAUNCH_CHECK();', 3)
    replace('CHECK_INPUT(xyz2);', '\n'.join((
        'CHECK_INPUT(xyz2);',
        '  TORCH_CHECK(xyz1.device() == xyz2.device(), "EMD inputs must share a device");',
        '  TORCH_CHECK(xyz1.scalar_type() == xyz2.scalar_type(), "EMD inputs must share a dtype");',
        '  TORCH_CHECK(n > 0 && m > 0, "EMD requires nonempty point sets");',
        '  const c10::cuda::CUDAGuard device_guard(xyz1.device());',
    )), 3)
    source, count = re.subn(
        r'(?m)^(\s*)(approxmatch|matchcost|matchcostgrad1)<scalar_t><<<32,512>>>',
        r'\1\2<scalar_t><<<32,512,0,c10::cuda::getCurrentCUDAStream(xyz1.get_device())>>>', source)
    if count != 3:
        raise ValueError(f'Expected three ordinary kernel launches, found {count}')
    replace('matchcostgrad2<scalar_t><<<dim3(32,32),256>>>',
            'matchcostgrad2<scalar_t><<<dim3(32,32),256,0,c10::cuda::getCurrentCUDAStream(xyz1.get_device())>>>', 1)
    # Upstream reads this before checking k<n. Guard the unused threads when N
    # is not a multiple of the launch width, without changing valid-point math.
    source, count = re.subn(r'scalar_t rl\s*=\s*ratioL\[k\];',
                            'scalar_t rl = k < n ? ratioL[k] : scalar_t(0);', source)
    if count != 1:
        raise ValueError('Expected the upstream ratioL boundary read')
    return '// ' + PATCH_VERSION + '\n' + source


def patch_repo(repo):
    repo = Path(repo).resolve()
    for relative in ('setup.py', 'emd.py', 'cuda/emd.cpp', 'cuda/emd_kernel.cu'):
        if not (repo / relative).is_file():
            raise FileNotFoundError(f'Expected original PyTorchEMD checkout file: {repo / relative}')
    kernel = repo / 'cuda/emd_kernel.cu'
    marker = repo / '.mesh_gen_emd_patch.json'
    original = kernel.read_bytes()
    if marker.exists():
        record = json.loads(marker.read_text(encoding='utf-8'))
        if record.get('version') != PATCH_VERSION or record.get('patched_sha256') != sha256(original):
            raise ValueError('Existing patch or source differs; use a fresh upstream checkout')
        return record
    source = original.decode('utf-8').replace('\r\n', '\n')
    if PATCH_VERSION in source:
        raise ValueError('Patched source has no provenance marker; use a fresh checkout')
    patched = transform_source(source).encode('utf-8')  # Validate everything before writing.
    backup = kernel.with_name('emd_kernel.cu.mesh_gen_original')
    with backup.open('xb') as stream:
        stream.write(original)
    temporary = kernel.with_name('emd_kernel.cu.mesh_gen_tmp')
    temporary.write_bytes(patched)
    temporary.replace(kernel)
    record = dict(version=PATCH_VERSION, source='https://github.com/daerduoCarey/PyTorchEMD',
                  original_sha256=sha256(original), patched_sha256=sha256(patched),
                  backup=backup.name,
                  changes=['PyTorch 2 tensor/check APIs', 'device guard and current CUDA stream',
                           'guard unused-thread ratioL read'],
                  metric='upstream approximate squared transport cost; caller supplies normalization')
    marker.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
    return record


def build(repo, cuda_home, jobs):
    nvcc = cuda_home / 'bin/nvcc'
    if not nvcc.is_file():
        raise FileNotFoundError(f'PPU SDK nvcc wrapper not found: {nvcc}')
    environment = os.environ.copy()
    environment['CUDA_HOME'] = str(cuda_home)
    environment['PATH'] = str(nvcc.parent) + os.pathsep + environment.get('PATH', '')
    environment['LD_LIBRARY_PATH'] = str(cuda_home / 'lib64') + os.pathsep + environment.get('LD_LIBRARY_PATH', '')
    environment['TORCH_CUDA_ARCH_LIST'] = '8.0'
    environment['MAX_JOBS'] = str(jobs)
    print(f'Compiler: {nvcc}', flush=True)
    subprocess.run([str(nvcc), '--version'], env=environment, check=True)
    # Uses the caller's existing PT environment; never pip-installs another torch.
    subprocess.run([sys.executable, 'setup.py', 'build_ext', '--inplace', '--force',
                    '--build-temp', 'build/mesh_gen_ppu'],
                   cwd=repo, env=environment, check=True)


def check(repo, device_spec):
    import torch
    sys.path.insert(0, str(repo))
    from emd import earth_mover_distance
    import emd_cuda
    if Path(emd_cuda.__file__).resolve().parent != repo:
        raise RuntimeError(f'Unexpected extension loaded: {emd_cuda.__file__}')
    device = torch.device(device_spec)
    if device.type != 'cuda' or not torch.cuda.is_available():
        raise RuntimeError('Use the PPU-enabled torch environment with --device cuda:<index>')
    results = []
    with torch.cuda.device(device):
        stream = torch.cuda.Stream(device=device)
        for size in (17, 512):
            with torch.cuda.stream(stream):
                left = torch.full((2, size, 3), 0.125, device=device, requires_grad=True)
                right = left.detach().clone()
                right[:, :, 0] += 1
                right.requires_grad_(True)
                same = earth_mover_distance(left, left.detach(), False) / size
                moved = earth_mover_distance(left, right, False) / size
                moved.mean().backward()
            stream.synchronize()
            torch.testing.assert_close(same, torch.zeros_like(same), atol=1e-5, rtol=0)
            torch.testing.assert_close(moved, torch.ones_like(moved), atol=1e-3, rtol=1e-3)
            for point_set in (left, right):
                if point_set.grad is None or not bool(torch.isfinite(point_set.grad).all()) or not bool(point_set.grad.abs().sum() > 0):
                    raise RuntimeError('EMD backward produced missing, nonfinite, or zero gradients')
            results.append(dict(points=size, self_cost=same.detach().cpu().tolist(),
                                translated_cost=moved.detach().cpu().tolist()))
    print(json.dumps(dict(status='passed', device=torch.cuda.get_device_name(device),
                          torch=torch.__version__, extension=str(emd_cuda.__file__),
                          checks=results), indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--cuda-home', type=Path, default=Path('/usr/local/PPU_SDK/CUDA_SDK'))
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--build', action='store_true', help='Compile using the PPU SDK wrapper')
    parser.add_argument('--check', action='store_true', help='Run forward/backward and non-default-stream checks')
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    repo = args.repo.resolve()
    record = patch_repo(repo)
    print(json.dumps(record, indent=2), flush=True)
    if args.build:
        build(repo, args.cuda_home.resolve(), args.jobs)
    if args.check:
        check(repo, args.device)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
