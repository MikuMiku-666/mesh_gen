import csv
import json

import numpy as np
import pytest
import torch

from radar_diffusion.data import (FEATURE_DIM, RadarFrameDataset, collate_frames,
    parse_radar_row, read_radar_csv, rotation_6d, smpl_features, valid_centers)
from radar_diffusion.prepare import export_condition, prepare_cache


def test_preloaded_sequences_survive_lru_access_without_more_disk_reads(tmp_path, monkeypatch):
    from test_cli import _write_cache

    cache = tmp_path / 'cache'
    _write_cache(cache)
    data = RadarFrameDataset(cache, 'train', memory_sequences=1)
    expected = [data[i] for i in range(len(data))]
    assert data.preload() > 0
    assert set(data.loaded) == set(data.names)

    def unexpected_read(*args, **kwargs):
        raise AssertionError('Preloaded dataset reread a sequence')

    monkeypatch.setattr(np, 'load', unexpected_read)
    for i in reversed(range(len(data))):
        actual = data[i]
        for key in ('features', 'points', 'counts', 'center'):
            assert torch.equal(actual[key], expected[i][key])


def test_validation_noise_average_excludes_empty_samples():
    from radar_diffusion.train import validation_metrics

    class FixedLoss(torch.nn.Module):
        def count_logits(self, features):
            return torch.zeros(len(features), 3)

        def loss(self, features, points, mask, counts, *, generator=None):
            count = torch.tensor(1.)
            noise = torch.tensor(2. if (counts > 0).any() else 0.)
            return dict(loss=count+noise, count_loss=count, diffusion_loss=noise)

    batches = [dict(features=torch.zeros(1, 1, 1), points=torch.zeros(1, 1, 3),
                    counts=torch.tensor([n]), mask=torch.tensor([[bool(n)]])) for n in (0, 1)]
    result = validation_metrics(FixedLoss(), batches, 2, torch.device('cpu'), 1)
    assert result['count_loss'] == 1.
    assert result['diffusion_loss'] == 2.
    assert result['loss'] == 3.


def test_validation_selection_includes_overflow_with_capped_count_loss():
    from radar_diffusion.train import validation_metrics

    class OverflowLoss(torch.nn.Module):
        def count_logits(self, features):
            return torch.zeros(len(features), 2)

        def loss(self, features, points, mask, counts, *, generator=None):
            count = torch.tensor(1.)
            noise = torch.tensor(2.)
            return dict(loss=count+noise, count_loss=count, diffusion_loss=noise)

    batch = dict(
        features=torch.zeros(2, 1, 1),
        points=torch.zeros(2, 2, 3),
        counts=torch.tensor([1, 3]),
        mask=torch.tensor([[True, False], [True, True]]),
    )
    result = validation_metrics(OverflowLoss(), [batch], 1, torch.device('cpu'), 1)

    assert result['examples_seen'] == 2
    assert result['examples'] == 1
    assert result['overflow_examples'] == 1
    assert result['overflow_rate'] == .5
    assert result['count_loss_capped'] == pytest.approx(np.log(2))
    assert result['selection_score'] == pytest.approx(np.log(2) + 2)


def frames(n=9):
    return [dict(frame_index=i, persons=[dict(id=0, Rh=[[0, 0, 0]],
        Th=[[i*.01, 0, 1]], poses=[[0]*72], shapes=[[0]*10])]) for i in range(n)]


def test_channel_blocks_are_paired_not_interleaved():
    timestamp, points = parse_radar_row(['12', '1', '2', '10', '20', '100', '200', '1000', '2000', '', ' '])
    assert timestamp == 12
    np.testing.assert_array_equal(points, [[1, 10, 100, 1000], [2, 20, 200, 2000]])
    _, empty = parse_radar_row(['12', ''])
    assert empty.shape == (0, 4)
    for row in ([], ['1', '2', '3'], ['1', 'nan', '2', '3', '4']):
        with pytest.raises(ValueError):
            parse_radar_row(row)


def test_malformed_radar_row_keeps_its_position(tmp_path):
    p = tmp_path/'radar.csv'
    p.write_text('0,1,2,3,4,\n0.1,bad,\n0.2,5,6,7,8,\n')
    attributes, offsets, timestamps, valid, errors = read_radar_csv(p)
    np.testing.assert_array_equal(offsets, [0, 1, 1, 2])
    assert valid.tolist() == [True, False, True]
    assert np.isnan(timestamps[1])
    assert attributes[1, 0] == 5 and errors[0]['line'] == 2


def test_smpl_features_and_window_breaks():
    f = frames()
    time = np.arange(9)*.1
    feature, center, valid, identity, indices = smpl_features(f, time)
    assert feature.shape == (9, FEATURE_DIM)
    assert np.isfinite(feature).all()
    np.testing.assert_allclose(feature[1, 168:171], [.1, 0, 0], atol=1e-6)
    # All windows touching a missing label or an identity change are removed.
    valid[4] = False
    ids = valid_centers(valid, identity, indices, time, np.ones(9, bool), window=3)
    assert ids.tolist() == [1, 2, 6, 7]
    valid[4] = True
    identity[5:] = 8
    ids = valid_centers(valid, identity, indices, time, np.ones(9, bool), window=3)
    assert 4 not in ids and 5 not in ids
    time[3] = time[2]
    ids = valid_centers(valid, identity, indices, time, np.ones(9, bool), window=3)
    assert 2 not in ids and 3 not in ids
    np.testing.assert_allclose(rotation_6d([[0, 0, 0]])[0], [1, 0, 0, 1, 0, 0])


def build_fake_dataset(tmp_path):
    root, cache = tmp_path/'source', tmp_path/'cache'
    manifest = dict(window=3, radar_file='pointcloud/pcdata_aligned.csv',
        radar_position_m=[0, 0, 2.1], alignment='row_order_test_fixture', splits={})
    for split, person, count, x in [('train', 'a', 2, 1.), ('val', 'b', 7, 1000.), ('test', 'c', 3, 20.)]:
        name = f'normal_{person}_people1_fast_move_walk_001'
        manifest['splits'][split] = [name]
        seq = root/name
        (seq/'smpl').mkdir(parents=True)
        (seq/'pointcloud').mkdir()
        (seq/'smpl/smpl.json').write_text(json.dumps(dict(frames=frames())), encoding='utf-8')
        with (seq/'pointcloud/pcdata_aligned.csv').open('w', newline='') as stream:
            writer = csv.writer(stream)
            for i in range(9):
                writer.writerow([i*.1]+[x]*count+[0]*count+[1]*count+[.5]*count+[''])
    split_path = tmp_path/'split.json'
    split_path.write_text(json.dumps(manifest), encoding='utf-8')
    return root, cache, split_path


def test_prepare_training_statistics_do_not_read_heldout_targets(tmp_path):
    root, cache, split = build_fake_dataset(tmp_path)
    result = prepare_cache(root, split, cache)
    assert result['max_points'] == 2
    assert result['normalization']['fit_split'] == 'train'
    assert result['summary']['val']['out_of_support_samples'] == 7
    assert result['normalization']['xyz_scale'] < 1
    ds = RadarFrameDataset(cache)
    item = ds[0]
    assert len(ds) == 7 and item['features'].shape == (3, FEATURE_DIM)
    np.testing.assert_allclose(item['center'], [.01, 0, 1])
    batch = collate_frames([item, ds[1]])
    assert batch['points'].shape == (2, 2, 3) and batch['mask'].all()
    with np.load(cache/result['sequences'][ds.names[0]]['file']) as z:
        assert z['attributes'].shape[1] == 4
        assert np.all(z['attributes'][:, 3] == .5)
    # Cached replay is deterministic and checks source provenance.
    replay = prepare_cache(root, split, cache)
    assert result['normalization'] == replay['normalization']


def test_bad_frame_count_is_not_silently_truncated(tmp_path):
    root, cache, split = build_fake_dataset(tmp_path)
    name = json.loads(split.read_text())['splits']['train'][0]
    p = root/name/'pointcloud/pcdata_aligned.csv'
    p.write_text(p.read_text()+'1.0,\n')
    with pytest.raises(ValueError, match='not truncating'):
        prepare_cache(root, split, cache)
    assert not (cache/'index.json').exists()


def test_smpl_only_condition_needs_no_target_cloud(tmp_path):
    p = tmp_path/'motion.json'
    p.write_text(json.dumps(dict(frames=frames())), encoding='utf-8')
    out = tmp_path/'condition.npz'
    export_condition(p, out, frame_index=4, fps=10, window=3)
    with np.load(out) as z:
        assert z['raw_features'].shape == (3, FEATURE_DIM)
        np.testing.assert_allclose(z['center'], [.04, 0, 1])
        cached_features, *_ = smpl_features(frames(), np.arange(9)/10)
        np.testing.assert_allclose(z['raw_features'], cached_features[3:6])
    with pytest.raises(ValueError, match='context'):
        export_condition(p, out, frame_index=0, fps=10, window=3)
