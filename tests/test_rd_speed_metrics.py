"""Speed-bucket boundaries, multiplicity, loss decomposition and cache analysis."""

import hashlib
import json

import numpy as np
import pytest
import torch

from radar_diffusion.evaluate_rd_detector import _dilate_1bin
from radar_diffusion.fmcw import VELOCITY_STEP
from radar_diffusion.rd_init import RD_CACHE_VERSION
from radar_diffusion.rd_speed_metrics import (DEFAULT_SPEED_EDGES, SpeedDetectionMetrics,
                                             aggregate_gt_speed, gt_speed_distribution, speed_buckets)
from tools.analyze_rd_speed import main


def test_buckets_partition_columns_and_include_lower_boundary():
    buckets = speed_buckets((VELOCITY_STEP, 2 * VELOCITY_STEP))
    partition = [b['columns'] for b in buckets.values() if b['kind'] == 'partition']
    np.testing.assert_array_equal(np.sum(partition, axis=0), np.ones(128))
    assert np.flatnonzero(partition[0]).tolist() == [64]
    assert np.flatnonzero(partition[1]).tolist() == [63, 65]
    assert partition[2][62] and partition[2][66]
    assert buckets['zero']['columns'][64]
    for b in buckets.values():
        if b['direction'] in ('positive', 'negative'):
            assert not b['columns'][64]
    for edges in ((), (0.,), (-1.,), (1., 1.), (2., 1.), (float('nan'),), (float('inf'),)):
        with pytest.raises(ValueError, match='strictly increasing'):
            speed_buckets(edges)


def test_point_cell_shares_macro_and_empty_frames_have_distinct_denominators():
    cells = np.zeros((2, 128), dtype=np.int64)
    cells[0, [64, 84]] = 1
    points = cells.copy()
    points[0, 64] = 9
    first = gt_speed_distribution(cells, points)
    second_cells = np.zeros((1, 128), dtype=np.int64)
    second_cells[0, 84] = 1
    second = gt_speed_distribution(second_cells, second_cells)
    result = aggregate_gt_speed([first, second])
    fast = result['pooled']['buckets']['abs_ge_1']
    assert fast['gt_point_fraction'] == pytest.approx(2 / 11)
    assert fast['gt_cell_fraction'] == pytest.approx(2 / 3)
    assert fast['mean_gt_points'] == pytest.approx(2 / 3)
    assert fast['frame_presence_fraction'] == pytest.approx(2 / 3)
    assert result['sequence_macro']['abs_ge_1']['gt_point_fraction']['mean'] == pytest.approx(.55)
    empty = gt_speed_distribution(np.zeros((1, 128)), np.zeros((1, 128)))
    assert empty['buckets']['abs_ge_1']['gt_point_fraction'] is None
    macro = aggregate_gt_speed([first, empty])['sequence_macro']['abs_ge_1']['gt_point_fraction']
    assert macro == dict(mean=.1, sequences=1)


@pytest.mark.parametrize('gamma', [0., 2.])
def test_detection_keeps_false_positives_empty_frames_and_cross_bucket_neighbors(gamma):
    gt = np.zeros((2, 128, 128), dtype=bool)
    gt[0, 30, 81] = gt[0, 31, 44] = True
    p = np.full(gt.shape, .001)
    p[0, 30, 81], p[0, 31, 44] = .2, .9
    p[0, 30, 80] = .3  # Neighbor is below 1 m/s; its GT is above 1 m/s.
    p[1, 40, 44] = .7  # False positive in an otherwise empty GT frame.
    logits = np.log(p) - np.log1p(-p)
    metrics = SpeedDetectionMetrics(DEFAULT_SPEED_EDGES, focal_gamma=gamma)
    metrics.update_probabilities(p, logits, gt)
    mask = p >= .25
    dil_gt = _dilate_1bin(torch.from_numpy(gt)).numpy()
    dil_pred = _dilate_1bin(torch.from_numpy(mask)).numpy()
    for key in (.25, 'topk', 'init'):
        metrics.update_mask(key, mask, gt, dil_gt, dil_pred)
    report = metrics.report(.25, (.25,))
    fast = report['buckets']['abs_ge_1']
    chosen = fast['at_selected_threshold']
    assert (chosen['tp'], chosen['fp'], chosen['fn']) == (1, 1, 1)
    assert chosen['precision'] == chosen['recall'] == .5
    assert chosen['tol1_recall'] == 1.
    assert fast['gt_probability']['mean'] == pytest.approx(.55)
    assert fast['ap'] == pytest.approx(5 / 6)
    assert report['buckets']['zero']['ap'] is None
    assert report['buckets']['zero']['at_selected_threshold']['f1'] is None
    bce = np.logaddexp(0., logits) - logits * gt
    bce *= np.where(gt, 1. - p, p) ** gamma
    expected_bce = (bce.sum((1, 2)) / 32).mean()
    partition = [b for b in report['buckets'].values() if b['kind'] == 'partition']
    assert sum(b['bce_norm']['total'] for b in partition) == pytest.approx(expected_bce)
    assert sum(b['bce_norm']['fraction_of_global'] for b in partition) == pytest.approx(1.)
    assert sum(b['gt_cells'] for b in partition) == 2


def test_cli_counts_centers_once_and_checks_cache_hash(tmp_path):
    root = tmp_path / 'rd'
    root.mkdir()
    path = root / 'seq.npz'
    np.savez(path, centers=np.array([1, 0, 1]), gt_valid=np.ones(2, dtype=bool),
             init_valid=np.ones(2, dtype=bool), gt_offsets=np.array([0, 2, 2]),
             gt_cells=np.array([30 * 128 + 64, 31 * 128 + 84]), gt_counts=np.array([9, 1]),
             raw_valid_points=np.array([10, 0]), out_of_bounds_points=np.zeros(2, dtype=int))
    index = dict(version=RD_CACHE_VERSION, preparation_signature='synthetic',
                 splits={'train': ['seq']},
                 sequences={'seq': dict(file='seq.npz', sha256=hashlib.sha256(path.read_bytes()).hexdigest())})
    (root / 'index.json').write_text(json.dumps(index))
    output = tmp_path / 'report.json'
    args = ['--rd-cache', str(root), '--split', 'train', '--output', str(output)]
    assert main(args) == 0
    report = json.loads(output.read_text())['splits']['train']
    assert report['pooled']['frames'] == 2
    assert report['pooled']['gt_points'] == 10
    assert report['pooled']['gt_cells'] == 2
    assert report['pooled']['buckets']['abs_ge_1']['gt_point_fraction'] == .1
    assert report['out_of_bounds_points'] == 0
    index['sequences']['seq']['sha256'] = 'wrong'
    (root / 'index.json').write_text(json.dumps(index))
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        main(args)
