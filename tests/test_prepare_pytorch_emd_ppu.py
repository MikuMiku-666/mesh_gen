"""Patch/provenance tests; no SDK or accelerator needed for these tests."""
import json

import pytest

from tools.prepare_pytorch_emd_ppu import PATCH_VERSION, patch_repo, transform_source


def original_source():
    # A small host-interface fixture, not a copy of the upstream CUDA algorithm.
    headers = '\n'.join((
        '#include <ATen/cuda/CUDAApplyUtils.cuh> // unused legacy include',
        '#include <THC/THC.h>',
        '#define CHECK_CUDA(x) AT_CHECK(x.type().is_cuda(), "cuda")',
        '#define CHECK_CONTIGUOUS(x) AT_CHECK(x.is_contiguous(), "contiguous")',
    ))
    checks = '\n'.join((
        'CHECK_EQ(xyz2.size(0), b);', 'CHECK_EQ(xyz1.size(2), 3);',
        'CHECK_EQ(xyz2.size(2), 3);', 'CHECK_INPUT(xyz2);',
        'THCudaCheck(cudaGetLastError());',
    ))
    allocations = '\n'.join('auto unused = xyz1.type();' for _ in range(5))
    launches = '\n'.join(f'{name}<scalar_t><<<32,512>>>(xyz1.data<scalar_t>());'
                         for name in ('approxmatch', 'matchcost', 'matchcostgrad1'))
    return '\n'.join((headers, checks, checks, checks, allocations, launches,
                      'matchcostgrad2<scalar_t><<<dim3(32,32),256>>>();',
                      'scalar_t rl=ratioL[k];',
                      '/* ORIGINAL_MATCHING_ARITHMETIC */'))


def make_repo(tmp_path):
    (tmp_path / 'cuda').mkdir()
    for name in ('setup.py', 'emd.py', 'cuda/emd.cpp'):
        (tmp_path / name).write_text('', encoding='utf-8')
    (tmp_path / 'cuda/emd_kernel.cu').write_text(original_source(), encoding='utf-8')
    return tmp_path


def test_transform_modernizes_host_interfaces_and_all_four_launches():
    source = transform_source(original_source())
    for obsolete in ('THC/THC.h', 'AT_CHECK(', 'CHECK_EQ(', 'THCudaCheck(', '.data<scalar_t>()', 'xyz1.type()'):
        assert obsolete not in source
    assert source.count('c10::cuda::getCurrentCUDAStream(') == 4
    assert source.count('CUDAGuard device_guard') == 3
    assert source.count('xyz1.options()') == 5
    assert 'k < n ? ratioL[k]' in source
    assert '/* ORIGINAL_MATCHING_ARITHMETIC */' in source


def test_patch_preserves_backup_and_is_idempotent(tmp_path):
    repo = make_repo(tmp_path)
    original = (repo / 'cuda/emd_kernel.cu').read_bytes()
    first = patch_repo(repo)
    assert first['version'] == PATCH_VERSION
    assert (repo / 'cuda/emd_kernel.cu.mesh_gen_original').read_bytes() == original
    assert patch_repo(repo) == first
    assert json.loads((repo / '.mesh_gen_emd_patch.json').read_text()) == first


def test_unknown_source_fails_before_writing(tmp_path):
    repo = make_repo(tmp_path)
    kernel = repo / 'cuda/emd_kernel.cu'
    kernel.write_text('unknown upstream version', encoding='utf-8')
    with pytest.raises(ValueError, match='Unexpected upstream source'):
        patch_repo(repo)
    assert kernel.read_text() == 'unknown upstream version'
    assert not (repo / '.mesh_gen_emd_patch.json').exists()
    assert not (repo / 'cuda/emd_kernel.cu.mesh_gen_original').exists()


def test_modified_patched_source_is_not_silently_overwritten(tmp_path):
    repo = make_repo(tmp_path)
    patch_repo(repo)
    kernel = repo / 'cuda/emd_kernel.cu'
    kernel.write_text(kernel.read_text() + '\n// additional edit', encoding='utf-8')
    with pytest.raises(ValueError, match='Existing patch or source differs'):
        patch_repo(repo)
