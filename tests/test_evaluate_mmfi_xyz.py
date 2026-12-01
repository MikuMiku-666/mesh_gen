from argparse import Namespace

import numpy as np
import pytest

from radar_diffusion.evaluate_mmfi_xyz import evaluate, published_radar_512, sequence_frames


def test_public_mmfi_target_uses_two_sweeps_on_each_side_and_strict_count(tmp_path):
    name = 'E04/S31/A01'
    sequence = tmp_path / 'mmfi' / name
    radar = sequence / 'mmwave'
    radar.mkdir(parents=True)
    np.save(sequence / 'ground_truth.npy', np.zeros((297, 17, 3), dtype=np.float32))
    for i in range(1, 298):
        points = np.zeros((0 if i > 5 else 10 + (i == 1), 5), dtype='<f8')
        points[:, 0] = i / 100
        points.tofile(radar / f'frame{i:03d}.bin')

    frames = dict(sequence_frames(sequence))
    assert len(frames[1]) == 31
    assert len(frames[3]) == 51
    np.testing.assert_allclose(frames[3][[0, 10, 20, 30, 41], 0], [.03, .02, .04, .01, .05])
    assert len(frames[4]) == 40

    args = Namespace(root=tmp_path / 'mmfi', output=tmp_path / 'report.json', sequence=None,
                     predictions=None, device='cpu', seed=1, require_emd=False, emd_repo=None,
                     allow_missing=False, single_frame=False)
    expected = f'{name}/frame003'
    assert evaluate(args)['cohort'] == [expected]

    args.predictions = tmp_path / 'predictions'
    path = args.predictions / name / 'predictions.npz'
    path.parent.mkdir(parents=True)
    np.savez(path, generated_points=published_radar_512(frames[3]) + [0, .2, 0],
             generated_offsets=[0, 512], frame_indices=[3])
    report = evaluate(args)
    row, = report['frames']
    assert row['condition_id'] == expected
    assert row['cd_l2_m2'] == pytest.approx(0., abs=1e-9)
    assert row['chamfer_m'] == pytest.approx(.2, abs=1e-6)
    assert row['emd_m2'] is None
    assert report['missing_predictions'] == 0

    with pytest.raises(ValueError, match='source frames'):
        evaluate(args, prediction_sweeps=True)

    sweeps = dict(sequence_frames(sequence, single_frame=True))
    frame_ids = [1, 2, 3, 4, 5]
    clouds = [sweeps[i] + np.array([0, .2, 0], dtype=np.float32) for i in frame_ids]
    np.savez(path, generated_points=np.concatenate(clouds),
             generated_offsets=np.r_[0, np.cumsum([len(cloud) for cloud in clouds])], frame_indices=frame_ids)
    report = evaluate(args, prediction_sweeps=True)
    row, = report['frames']
    assert report['prediction_mode'] == 'concatenated_sweeps'
    assert row['generated_points'] == row['reference_points'] == 51
    assert row['chamfer_m'] == pytest.approx(.2, abs=1e-6)


def test_mmfi_radar_padding_repeats_in_order_and_samples_remainder_evenly():
    cloud = np.arange(50 * 3, dtype=np.float32).reshape(50, 3)
    padded = published_radar_512(cloud)
    np.testing.assert_array_equal(padded[:500], np.tile(cloud, (10, 1)))
    np.testing.assert_array_equal(padded[500:], cloud[np.linspace(0, 49, 12).astype(int)])
    large = np.tile(cloud, (11, 1))
    np.testing.assert_array_equal(published_radar_512(large), large[:512])
