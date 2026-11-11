"""Pure-logic regressions for the mmBody two-checkpoint comparison renderer."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from radar_diffusion.video_render import _validate_data
from tools.render_mmbody_checkpoint_comparison import (
    comparison_data, motion_interval, validate_pair)


def make_prediction(counts, *, seed=7, ckpt='aaa', step=3090, cache='cache0'):
    counts = np.asarray(counts, dtype=np.int64)
    frames = len(counts)
    offsets = np.r_[0, np.cumsum(counts)]
    points = np.arange(int(offsets[-1]) * 3, dtype=np.float64).reshape(-1, 3)
    metadata = dict(sequence='toy', checkpoint_step=step, seed=seed, n_samples=1,
                    radar_position_m=[0, 0, 2.1], cache_index_sha256=cache,
                    steps=50, smpl_asset_sha256='smpl0', checkpoint_sha256=ckpt,
                    checkpoint=f'runs/{ckpt}.pt')
    return dict(frame_indices=np.arange(10, 10 + frames), centers=np.arange(10, 10 + frames),
                per_frame_seeds=np.arange(frames) + seed, timestamps=np.arange(frames) / 14,
                translations=np.zeros((frames, 3)),
                gt_points=np.zeros((frames, 3)), gt_offsets=np.arange(frames + 1),
                generated_points=points, generated_offsets=offsets,
                generated_counts=counts, metadata=np.asarray(json.dumps(metadata)))


def test_validate_pair_accepts_matching_runs():
    a = make_prediction([1, 2], ckpt='aaa', step=3090)
    b = make_prediction([2, 1], ckpt='bbb', step=15450)
    pair = validate_pair(a, b)
    assert pair['step_a'] == 3090 and pair['step_b'] == 15450


@pytest.mark.parametrize('change', ['same_ckpt', 'gt', 'seeds', 'frames', 'cache'])
def test_validate_pair_rejects_mismatch(change):
    a = make_prediction([1, 2], ckpt='aaa')
    b = make_prediction([2, 1], ckpt='bbb')
    if change == 'same_ckpt':
        b['metadata'] = a['metadata']
    elif change == 'gt':
        b['gt_points'] = b['gt_points'] + 1
    elif change == 'seeds':
        b['per_frame_seeds'] = b['per_frame_seeds'] + 1
    elif change == 'frames':
        b['frame_indices'] = b['frame_indices'] + 1
    elif change == 'cache':
        meta = json.loads(str(b['metadata'])); meta['cache_index_sha256'] = 'other'
        b['metadata'] = np.asarray(json.dumps(meta))
    with pytest.raises(ValueError):
        validate_pair(a, b)


def test_motion_interval_selects_high_energy_window():
    n = 200
    ids = np.arange(n)
    times = ids / 14
    pose = np.zeros((n, 144))
    pose[60:, 0] = 100.  # single large rotation change at frame 60
    start, stop, score = motion_interval(ids, ids, times, pose, 1.0, .25)
    assert start <= 60 < stop
    assert score == pytest.approx(100.)
    assert times[stop - 1] - times[start] >= 1.0
    assert np.all(np.diff(ids[start:stop]) == 1)


def test_motion_interval_respects_timestamp_gaps():
    ids = np.arange(200)
    times = ids / 14 + (ids >= 100) * 2
    pose = np.zeros((200, 144))
    with pytest.raises(ValueError, match='No continuous'):
        motion_interval(ids, ids, times, pose, 10, .25)


def test_comparison_data_interleaves_samples_and_keeps_empty_frames():
    a = make_prediction([1, 0, 2], ckpt='aaa', step=3090)
    b = make_prediction([0, 1, 1], ckpt='bbb', step=15450)
    a['generated_points'] = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3]], np.float64)
    b['generated_points'] = np.array([[4, 4, 4], [5, 5, 5]], np.float64)
    mesh = dict(vertices=np.zeros((3, 3)), joints=np.zeros((24, 3)), faces=np.array([[0, 1, 2]]))
    body = SimpleNamespace(_parse_frame=lambda f: (None, None, None, np.zeros(3)),
                           world_mesh=lambda f, **kw: mesh)
    document = {'frames': [dict(frame_index=i) for i in (10, 11, 12)]}
    metadata = dict(sequence='toy', checkpoint_step=15450, seed=7, n_samples=2,
                    generated_labels=['A', 'B'], radar_position_m=[0, 0, 2.1])
    data = comparison_data(a, b, 0, 3, document, None, body, metadata)
    np.testing.assert_array_equal(data['generated_offsets'], [0, 1, 1, 1, 2, 4, 5])
    np.testing.assert_array_equal(data['generated_points'],
                                  [[1, 1, 1], [4, 4, 4], [2, 2, 2], [3, 3, 3], [5, 5, 5]])
    checked = _validate_data(data)
    assert checked['metadata']['n_samples'] == 2
    assert checked['metadata']['generated_labels'] == ['A', 'B']
    np.testing.assert_array_equal(checked['gt_points'], a['gt_points'])