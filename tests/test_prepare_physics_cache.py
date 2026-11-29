import json

import numpy as np
import pytest

from radar_diffusion.prepare import prepare_cache
from tools import prepare_physics_cache as tool


class FakeGeometry:
    """Two-triangle plane; avoids a real SMPL asset in this integration test."""

    def __init__(self, model_path, surface_points=48):
        self.template_vertices = np.array(
            [[-.5, -.5, -2.], [.5, -.5, -2.], [.5, .5, -2.], [-.5, .5, -2.]],
            dtype=np.float64)
        self.faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        self.face_indices = np.array([0, 1], dtype=np.int64)
        self.geometry_version = 'fake_geometry_v1'
        self.metadata = dict(asset='fake.pkl', asset_sha256='fake-sha256',
                             geometry_version=self.geometry_version)

    def world_mesh(self, frame):
        return dict(vertices=self.template_vertices, faces=self.faces.copy())


def valid_frame():
    return dict(frame_index=0, persons=[dict(id=0, poses=[0.] * 72, Rh=[0.] * 3,
                                            shapes=[0.] * 10, Th=[0.] * 3)])


def write_base_sequence(base, frames, timestamps):
    features, translations, valid, _, indices = tool.smpl_features(
        frames, timestamps, [0., 0., 2.1], .25)
    # No attributes array: the tool must not read measured points.
    np.savez(base / 'sequences' / 'seq.npz', features=features, translations=translations,
             frame_indices=indices, timestamps=np.asarray(timestamps, dtype=np.float64),
             centers=np.array([0], dtype=np.int64), label_valid=valid)


@pytest.fixture
def cache_case(tmp_path, monkeypatch):
    base = tmp_path / 'base'
    (base / 'sequences').mkdir(parents=True)
    write_base_sequence(base, [valid_frame()], [0.])
    (base / 'index.json').write_text(json.dumps(dict(version=1,
        splits=dict(train=['seq']),
        sequences=dict(seq=dict(file='sequences/seq.npz', samples=1, max_points=0)),
        radar_position_m=[0., 0., 2.1], max_gap_seconds=.25,
        alignment_status='test')), encoding='utf-8')
    root = tmp_path / 'root'
    (root / 'seq' / 'smpl').mkdir(parents=True)
    (root / 'seq' / 'smpl' / 'smpl.json').write_text(
        json.dumps(dict(frames=[valid_frame()])), encoding='utf-8')
    smpl = tmp_path / 'fake.pkl'
    smpl.write_bytes(b'fake')
    monkeypatch.setattr(tool, 'SMPLGeometry', FakeGeometry)
    output = tmp_path / 'output'
    args = ['--base-cache', str(base), '--root', str(root), '--smpl-model', str(smpl),
            '--output', str(output), '--grid-profile', 'debug-current',
            '--origin', '0', '0', '0', '--surface-points', '2',
            '--supersample', '4']
    return args, output, base


def test_physics_cache_writes_versioned_features_without_reading_gt(cache_case):
    args, output, _ = cache_case
    assert tool.main(args) == 0
    index = json.loads((output / 'index.json').read_text(encoding='utf-8'))
    assert index['version'] == tool.VISIBILITY_VERSION
    assert index['summary']['train'] == dict(
        sequences=1, samples=1, frames=1, visibility_valid_frames=1)
    assert index['regions']['surface_points'] == 2
    assert index['sampling']['pixel_step_deg'] == .25
    with np.load(output / 'visibility' / 'seq.npz', allow_pickle=False) as z:
        assert z['region_features'].shape == (1, 2, 13)
        assert z['global_features'].shape == (1, 8)
        assert z['visibility_valid'].all()
        assert z['global_features'][0, 1] == pytest.approx(1., rel=.03)
        assert z['label_valid'].all()
    with np.load(output / 'regions.npz', allow_pickle=False) as z:
        np.testing.assert_array_equal(z['region_face_counts'], [1, 1])
        np.testing.assert_allclose(z['region_neutral_face_area_m2'], [.5, .5])


def test_sequence_map_uses_same_sequence_contract(cache_case):
    args, output, _ = cache_case
    seen = []
    def runner(tasks, state):
        seen.extend(tasks)
        return (tool._prepare_sequence(task, state) for task in tasks)
    assert tool.main(args, sequence_map=runner) == 0
    assert seen == [('train', 'seq')]
    with np.load(output / 'visibility' / 'seq.npz', allow_pickle=False) as z:
        assert z['region_features'].shape == (1, 2, 13)


def test_flat_and_one_radar_recordings_with_same_name_have_separate_cache_files(cache_case, monkeypatch):
    args, output, base = cache_case
    root = base.parent / 'root'
    basename = 'normal_ljz_people1_fast_move_sit_001'
    names = [basename, f'1radar/dataset/{basename}']
    for i, name in enumerate(names):
        labels = root / name / 'smpl/smpl.json'
        labels.parent.mkdir(parents=True)
        labels.write_text(json.dumps(dict(frames=[valid_frame()])), encoding='utf-8')
        cloud = root / name / 'pointcloud/pcdata_aligned.csv'
        cloud.parent.mkdir()
        cloud.write_text(f'0,{i + 1},0,0,0\n', encoding='utf-8')
    split = base.parent / 'split.json'
    origins = {name: dict(origin=[0., 0., i * .2]) for i, name in enumerate(names)}
    (split.parent / 'origins.json').write_text(json.dumps(origins), encoding='utf-8')
    split.write_text(json.dumps(dict(window=1, radar_file='pointcloud/pcdata_aligned.csv',
                                    splits=dict(train=names), radar_origins_file='origins.json')), encoding='utf-8')
    aligned_base = base.parent / 'aligned_base'
    index = prepare_cache(root, split, aligned_base)
    assert index['splits']['train'] == names
    for i, name in enumerate(names):
        assert index['sequences'][name]['file'] == f'sequences/{name}.npz'
        assert index['sequences'][name]['radar_position_m'] == origins[name]['origin']
        with np.load(aligned_base / index['sequences'][name]['file']) as data:
            assert data['attributes'][0, 0] == i + 1
    args[1] = str(aligned_base)
    origin_flag = args.index('--origin')
    del args[origin_flag:origin_flag + 4]
    original = tool.visibility_evidence
    seen = []

    def observe(vertices, faces, position, grid, **kwargs):
        seen.append(position.tolist())
        assert list(grid.config.origin_csv_m) == seen[-1]
        return original(vertices, faces, position, grid, **kwargs)

    monkeypatch.setattr(tool, 'visibility_evidence', observe)
    assert tool.main(args) == 0
    assert seen == [origins[name]['origin'] for name in names]
    visibility = json.loads((output / 'index.json').read_text(encoding='utf-8'))
    assert visibility['splits']['train'] == names
    for name in names:
        assert visibility['sequences'][name]['file'] == f'visibility/{name}.npz'
        assert (output / visibility['sequences'][name]['file']).is_file()


@pytest.mark.parametrize('prefix', ['../', '/', 'other/', '1radar/dataset/../',
                                    '1radar//dataset/', '1radar\\dataset\\', 'C:'])
def test_cache_rejects_unsafe_or_unrecognized_recording_paths(tmp_path, prefix):
    split = tmp_path / 'split.json'
    split.write_text(json.dumps(dict(window=1, radar_file='pc.csv', splits=dict(
        train=[prefix + 'normal_ljz_people1_fast_move_sit_001']))), encoding='utf-8')
    with pytest.raises(ValueError, match='Unsafe/non-single-person sequence'):
        prepare_cache(tmp_path / 'source', split, tmp_path / 'cache')


def test_output_lock_prevents_two_builders(tmp_path):
    output = tmp_path / 'cache'
    with tool._cache_lock(output):
        with pytest.raises(RuntimeError, match='Another cache builder'):
            with tool._cache_lock(output):
                pass
    # The lock file may remain, but a completed/crashed process releases its OS lock.
    with tool._cache_lock(output):
        pass


def test_partial_base_cache_is_rejected(cache_case):
    args, _, base = cache_case
    path = base / 'index.json'
    index = json.loads(path.read_text(encoding='utf-8'))
    index['partial'] = True
    path.write_text(json.dumps(index), encoding='utf-8')
    with pytest.raises(ValueError, match='completed v1'):
        tool.main(args)


def test_resume_checks_alignment_even_when_base_index_is_unchanged(cache_case):
    args, output, base = cache_case
    assert tool.main(args) == 0
    assert tool.main(args) == 0
    path = base / 'sequences' / 'seq.npz'
    with np.load(path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    arrays['timestamps'] = np.array([.1])
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match='cached alignment differs'):
        tool.main(args)


def test_resume_revalidates_accepted_centers(cache_case):
    args, output, _ = cache_case
    assert tool.main(args) == 0
    path = output / 'visibility' / 'seq.npz'
    with np.load(path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    arrays['visibility_valid'][0] = False
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match='no valid mesh frames'):
        tool.main(args)


def test_invalid_noncenter_radar_rows_are_preserved_and_reusable(cache_case):
    args, _, base = cache_case
    root = base.parent / 'root'
    (root / 'seq' / 'smpl' / 'smpl.json').write_text(
        json.dumps(dict(frames=[valid_frame(), {}])), encoding='utf-8')
    write_base_sequence(base, [valid_frame(), {}], [0., np.nan])
    assert tool.main(args) == 0
    assert tool.main(args) == 0


@pytest.mark.parametrize('change', ['frame_index', 'pose'])
def test_same_length_different_smpl_source_is_rejected(cache_case, change):
    args, _, base = cache_case
    path = base.parent / 'root' / 'seq' / 'smpl' / 'smpl.json'
    frame = valid_frame()
    if change == 'frame_index':
        frame['frame_index'] = 1
    else:
        frame['persons'][0]['poses'][0] = .5
    path.write_text(json.dumps(dict(frames=[frame])), encoding='utf-8')
    with pytest.raises(ValueError, match='SMPL no longer matches base cache'):
        tool.main(args)
