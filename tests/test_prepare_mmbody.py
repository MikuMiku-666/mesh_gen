import json

import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import torch

from radar_diffusion import prepare_mmbody as adapter
from radar_diffusion.data import read_radar_csv
from radar_diffusion.prepare import prepare_cache
from radar_diffusion.prepare_mmbody_split import comparison_manifest


def test_mmwaveflow_split_uses_all_official_train_and_five_test_scenes():
    splits = dict(train=[], val=[], test=[])
    sequences = {}
    for i in range(20):
        name = f'mmbody_people1_train_sequence_{i}'
        splits['train' if i < 18 else 'val'].append(name)
        sequences[name] = dict(source=f'train/sequence_{i}', frames=2000 if i else 1892)
    for scene in ('lab1', 'lab2', 'furnished', 'poor_lighting', 'rain', 'smoke', 'occlusion'):
        for i in range(2):
            name = f'mmbody_people1_test_{scene}_sequence_{i}'
            splits['test'].append(name)
            sequences[name] = dict(source=f'test/{scene}/sequence_{i}',
                                   frames=2207 if (scene, i) == ('lab1', 0) else 2000)
    source = dict(dataset='mmBody', splits=splits, sequences=sequences, window=15)
    result = comparison_manifest(source)
    assert result['splits']['train'] == splits['train'] + splits['val']
    assert result['splits']['val'] == []
    assert len(result['splits']['test']) == 10
    assert result['comparison_protocol']['frame_counts'] == dict(train=39892, val=0, test=20207)
    assert all('/smoke/' not in item['source'] and '/occlusion/' not in item['source']
               for item in result['sequences'].values())
    assert len(source['splits']['test']) == 14 and len(source['sequences']) == 34
    sequences[splits['train'][0]]['frames'] -= 1
    with pytest.raises(ValueError, match='Frame counts differ'):
        comparison_manifest(source)


def test_smpl_person_keeps_world_pelvis_under_root_rotation():
    rotation = Rotation.from_euler('x', 90, degrees=True).as_matrix()
    rest_pelvis = np.array([.1, .2, .3])
    world_pelvis = np.array([.4, 1., -3.])
    person = adapter._smpl_person(rotation, np.tile(np.eye(3), (23, 1, 1)),
                                  np.zeros(10), rest_pelvis, world_pelvis, 5)
    np.testing.assert_allclose(Rotation.from_rotvec(person['Rh']).apply(rest_pelvis)
                               + person['Th'], world_pelvis)
    np.testing.assert_array_equal(np.asarray(person['poses']).reshape(24, 3)[0], np.zeros(3))


def test_parallel_fit_retries_same_frames_after_device_oom(monkeypatch):
    attempted = []
    cache_releases = []

    def convert_batch(batch, convert, identity, crop_margin, *, projected):
        attempted.append(batch)
        if len(batch) > 2:
            raise torch.cuda.OutOfMemoryError('CUDA out of memory')
        return batch, None, None

    monkeypatch.setattr(adapter, '_convert_batch', convert_batch)
    monkeypatch.setattr(torch.cuda, 'empty_cache', lambda: cache_releases.append(True))
    pairs = list(range(5))
    batches = list(adapter._converted_batches(pairs, None, 1, .5, batch_size=4,
                                               projected=False, device='cuda:0'))
    assert attempted == [[0, 1, 2, 3], [0, 1], [2, 3], [4]]
    assert [frame for batch, _ in batches for frame in batch] == pairs
    assert len(cache_releases) == 1


def test_mmbody_frame_ids_cropping_and_cache_input(tmp_path, monkeypatch):
    root, output, repo = tmp_path / 'raw', tmp_path / 'converted', tmp_path / 'smplx'
    for name in ('train/sequence_2', 'train/sequence_10', 'test/lab1/sequence_0'):
        sequence = root / name
        (sequence / 'mesh').mkdir(parents=True)
        (sequence / 'radar').mkdir()
        center = np.array([0., 3., 1.])
        for index in range(17):
            np.savez(sequence / 'mesh' / f'frame_{index}.npz',
                     vertices=center[None], joints=np.tile(center, (22, 1)))
        for index in range(1, 18):
            radar = np.array([[.2, 3., 1.2, 1.e-38, -.3, 0.], [.2, 3., 1.2, 1.e-38, -.3, 0.],
                              [2., 3., 1., 0., 0., 0.]])
            np.save(sequence / 'radar' / f'frame_{index}.npy', radar if index != 8 else radar[2:])

    def fitter(vertices, identity):
        return [dict(id=identity, poses=[0.] * 72, Rh=[0.] * 3, shapes=[0.] * 10,
                     Th=mesh[0].tolist()) for mesh in vertices]

    def build_fitter(*_, iterations, report_error):
        assert iterations == 10 and not report_error
        return fitter

    monkeypatch.setattr(adapter, '_build_fitter', build_fitter)
    for path in (repo / 'config_files/smplx2smpl.yaml', repo / 'transfer_model/transfer_model.py',
                 tmp_path / 'smpl.pkl', tmp_path / 'correspondence.pkl'):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('fixture', encoding='utf-8')
    args = ['--root', str(root), '--output', str(output), '--smplx-repo', str(repo),
            '--smpl-model', str(tmp_path / 'smpl.pkl'), '--correspondence', str(tmp_path / 'correspondence.pkl'),
            '--val-sequences', '1', '--method', 'fit', '--fit-iterations', '10']
    adapter.main(args)
    split_path = output / 'split.json'
    manifest = json.loads(split_path.read_text(encoding='utf-8'))
    assert manifest['conversion']['fit_iterations'] == 10
    name = manifest['splits']['train'][0]
    assert manifest['sequences'][name]['source'] == 'train/sequence_2'
    assert manifest['sequences'][manifest['splits']['val'][0]]['source'] == 'train/sequence_10'
    assert manifest['sequences'][name]['mesh_without_radar'] == 1
    assert manifest['sequences'][name]['radar_without_mesh'] == 1
    points, offsets, times, valid, errors = read_radar_csv(output / name / 'radar.csv')
    assert valid.all() and not errors
    np.testing.assert_allclose(times, np.arange(1, 17) / 14.)
    np.testing.assert_allclose(points[:2], [[.2, 1.2, -3., -.3]] * 2)
    assert np.diff(offsets)[7] == 0

    cache = tmp_path / 'cache'
    prepare_cache(output, split_path, cache)
    with np.load(cache / 'sequences' / f'{name}.npz') as data:
        np.testing.assert_array_equal(data['frame_indices'][data['centers']], [8, 9])
    def unexpected_fit(*_):
        raise AssertionError('Complete sequence was fitted again')

    monkeypatch.setattr(adapter, '_build_fitter', unexpected_fit)
    adapter.main(args)
