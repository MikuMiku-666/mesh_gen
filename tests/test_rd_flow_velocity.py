from types import SimpleNamespace

import numpy as np
import pytest
import torch

from radar_diffusion.fmcw import RANGE_STEP, VELOCITY_STEP
from radar_diffusion.rd_flow_velocity import (AssignmentConfig, RDFlowVelocityComparison, assignment_configs,
                                             assign_rd_velocity)
from radar_diffusion.train_latent_flow import validate


def _opposing_motion():
    radar = np.array([1., -1., 2.4])
    points = radar + np.array([[0., 0., -1.], [1., 0., 0.]]) * (20 * RANGE_STEP)
    surface_velocity = np.array([[0., 0., -20.], [-20., 0., 0.]]) * VELOCITY_STEP
    probability = np.zeros((128, 128))
    probability[20, 84], probability[20, 44] = .85, .8
    return radar, points, surface_velocity, probability


def test_opposing_peaks_are_ambiguous_until_local_motion_resolves_the_swap():
    radar, points, motion, probability = _opposing_motion()
    without_motion = assign_rd_velocity(points, probability, radar)
    assert not without_motion.valid.any()
    assert np.isnan(without_motion.velocity_mps).all()

    result = assign_rd_velocity(points, probability, radar, anchors=points, surface_velocity=motion)
    np.testing.assert_array_equal(result.source_cells, [20 * 128 + 84, 20 * 128 + 44])
    np.testing.assert_allclose(result.velocity_mps, np.array([20., -20.]) * VELOCITY_STEP)
    np.testing.assert_allclose(result.source_probability, [.85, .8])
    np.testing.assert_array_equal(result.range_bin_offset, [0, 0])


def test_unique_cell_can_be_used_once_and_nearby_range_rows_are_legal():
    points = np.array([[20.1, 0, 0], [19.9, 0, 0], [25., 0, 0], [129., 0, 0]]) * RANGE_STEP
    probability = np.zeros((128, 128))
    probability[21, 74] = .9
    probability[25, 64] = .24
    result = assign_rd_velocity(points, probability, np.zeros(3))
    np.testing.assert_array_equal(result.valid, [True, False, False, False])
    assert result.velocity_mps[0] == pytest.approx(10 * VELOCITY_STEP)
    assert result.range_bin_offset[0] == 1
    assert np.isnan(result.velocity_mps[1:]).all()


def test_direction_mass_resolves_same_range_and_preserves_fallback():
    radar, points, _, probability = _opposing_motion()
    expected = np.array([20., -20.]) * VELOCITY_STEP

    def direction_mass(xyz, origin, cells, eligible):
        np.testing.assert_array_equal(cells, [20 * 128 + 44, 20 * 128 + 84])
        np.testing.assert_array_equal(eligible, np.ones((2, 2), dtype=bool))
        return np.array([[.01, .9], [.8, .01]])

    result = assign_rd_velocity(points, probability, radar, angle_mass=direction_mass)
    np.testing.assert_allclose(result.velocity_mps, expected)
    comparison = RDFlowVelocityComparison(angle_scorer=SimpleNamespace(threshold=.25))
    comparison.add(sequence='one', points=points, ae_velocity=-expected, reference=points,
                   reference_velocity=expected, anchors=points, surface_velocity=None,
                   radar=radar, probability=probability, rd_gt=probability > 0,
                   angle_mass=direction_mass)
    method = comparison.report()['methods']['rd_angle_hybrid']
    assert method['point_pooled']['same_point_method_mae_mps'] == pytest.approx(0.)

    rejected = assign_rd_velocity(points, probability, radar,
                                  angle_mass=lambda *args: np.full((2, 2), .01))
    assert not rejected.valid.any()


def test_comparison_keeps_unknown_velocities_in_full_fast_reference_denominator():
    radar, points, motion, probability = _opposing_motion()
    reference_v = np.array([20., -20.]) * VELOCITY_STEP
    comparison = RDFlowVelocityComparison()
    comparison.add(sequence='one', points=points, ae_velocity=reference_v[::-1], reference=points,
                   reference_velocity=reference_v, anchors=points, surface_velocity=motion,
                   radar=radar, probability=probability, rd_gt=probability > 0)
    methods = comparison.report()['methods']
    for name in ('ae_head', 'rd_range_confidence', 'rd_smpl'):
        assert methods[name]['point_pooled']['fast_gt_points'] == 2
        assert methods[name]['point_pooled']['generated_points'] == 2
        assert methods[name]['point_pooled']['fast_gt_xyz_coverage_5cm'] == 1.
    assert methods['ae_head']['point_pooled']['fast_joint_recall_5cm'] == 0.
    assert methods['rd_range_confidence']['point_pooled']['generated_velocity_coverage'] == 0.
    assert methods['rd_range_confidence']['point_pooled']['fast_joint_recall_5cm'] == 0.
    assert methods['rd_smpl']['point_pooled']['fast_joint_recall_5cm'] == 1.
    assert methods['rd_smpl']['sequence_macro']['rd_exact_f1']['mean'] == 1.


def test_flow_validation_shares_one_geometry_and_uses_raw_velocity(monkeypatch):
    radar, points, motion, probability = _opposing_motion()
    center = np.array([.4, -.6, .3])
    scale = .33
    relative = torch.tensor((points - center) / scale, dtype=torch.float32)
    velocity = torch.tensor([20., -20.]) * VELOCITY_STEP
    surface = torch.zeros(1, 1, 2, 22)
    surface[0, 0, :, :3], surface[0, 0, :, 18:21] = relative, torch.from_numpy(motion)
    mask = torch.ones(1, 1, 2, dtype=torch.bool)
    raw = dict(sequence=['one'], radar_origin=torch.tensor(radar)[None],
               center=torch.tensor(center, dtype=torch.float32)[None, None],
               mask=mask, points=relative[None, None], raw_points=[[relative]],
               velocity=torch.zeros(1, 1, 2), raw_velocity=[[velocity]],
               surface_features=surface, surface_velocity_valid=torch.ones(1, 1, dtype=torch.bool),
               rd_gt=torch.from_numpy(probability > 0)[None, None])
    calls = []

    def decode(*args, **kwargs):
        calls.append('decode')
        return relative[None, None], mask, torch.zeros(1, 1, 2, 128)

    def integrate(*args, **kwargs):
        calls.append('integrate')
        return None

    codec = SimpleNamespace(config=SimpleNamespace(xyz_scale=scale, doppler_step_mps=VELOCITY_STEP,
                                                   count_levels=(2,)),
                            decode_latent=decode, doppler_velocity=lambda *a, **kw: -velocity[None, None])
    flow = SimpleNamespace(eval=lambda: None, integrate=integrate)
    monkeypatch.setattr('radar_diffusion.train_latent_flow._rd_probabilities',
                        lambda *a: torch.from_numpy(probability)[None, None])
    monkeypatch.setattr('radar_diffusion.train_latent_flow._flow_inputs',
                        lambda *a: (None, None, torch.ones(1, 1), torch.ones(1, 1), None))
    comparison = RDFlowVelocityComparison()
    validate(codec, flow, [raw], 'cpu', 8, 1, radar, detector=object(), rd_velocity_comparison=comparison)
    assert calls == ['integrate', 'decode', 'decode']  # Endpoint once and the existing anchor diagnostic.
    result = comparison.report()
    assert result['smpl_motion_frames'] == 1
    assert result['methods']['rd_smpl']['point_pooled']['fast_joint_recall_5cm'] == 1.


def test_ambiguity_rejection_is_reported_and_can_be_disabled():
    radar, points, _, probability = _opposing_motion()
    rejected = assign_rd_velocity(points, probability, radar)
    assert not rejected.valid.any()
    assert (rejected.eligible_points, rejected.affordable_points) == (2, 2)
    assert (rejected.matched_before_ambiguity, rejected.ambiguous_rejected) == (2, 2)

    kept = assign_rd_velocity(points, probability, radar, config=AssignmentConfig(reject_ambiguous=False))
    assert kept.valid.all() and kept.ambiguous_rejected == 0
    # Same-row cells cost the same for both points, so which point gets which cell is arbitrary.
    np.testing.assert_array_equal(np.sort(kept.source_cells), [20 * 128 + 44, 20 * 128 + 84])


def test_hybrid_falls_back_to_the_ae_velocity_for_unassigned_points():
    radar, points, motion, probability = _opposing_motion()
    reference_v = np.array([20., -20.]) * VELOCITY_STEP
    comparison = RDFlowVelocityComparison()
    comparison.add(sequence='one', points=points, ae_velocity=reference_v[::-1], reference=points,
                   reference_velocity=reference_v, anchors=points, surface_velocity=motion,
                   radar=radar, probability=probability, rd_gt=probability > 0)
    methods = comparison.report()['methods']
    assert methods['rd_range_confidence']['point_pooled']['generated_valid_v_points'] == 0
    assert methods['rd_range_hybrid']['point_pooled']['generated_valid_v_points'] == 2
    assert methods['rd_range_hybrid']['overall']['rd_assigned_points']['mean'] == 0.
    assert methods['rd_smpl_hybrid']['overall']['rd_assigned_points']['mean'] == 2.
    assert methods['rd_smpl_hybrid']['sequence_macro']['rd_exact_f1']['mean'] == 1.


def test_named_assignment_configs_are_reported_separately():
    radar, points, motion, probability = _opposing_motion()
    reference_v = np.array([20., -20.]) * VELOCITY_STEP
    comparison = RDFlowVelocityComparison(assignment_configs(
        ['default:', 'loose:reject_ambiguous=false,unmatched_cost=2.5']))
    comparison.add(sequence='one', points=points, ae_velocity=reference_v[::-1], reference=points,
                   reference_velocity=reference_v, anchors=points, surface_velocity=motion,
                   radar=radar, probability=probability, rd_gt=probability > 0)
    report = comparison.report()
    assert set(report['assignment']) == {'default', 'loose'}
    assert report['assignment']['loose']['reject_ambiguous'] is False
    assert report['assignment']['loose']['unmatched_cost'] == 2.5
    methods = report['methods']
    assert methods['rd_range_confidence']['point_pooled']['generated_valid_v_points'] == 0
    assert methods['rd_range_confidence:loose']['point_pooled']['generated_valid_v_points'] == 2
    assert methods['rd_pred:loose']['overall']['rd_exact_f1']['mean'] == 1.


def test_same_point_control_compares_ae_and_assignment_on_identical_pairs():
    points = np.array([[20.1, 0, 0], [19.9, 0, 0], [25., 0, 0], [129., 0, 0]]) * RANGE_STEP
    probability = np.zeros((128, 128))
    probability[21, 74] = .9
    probability[25, 64] = .24
    comparison = RDFlowVelocityComparison()
    comparison.add(sequence='one', points=points, ae_velocity=np.zeros(4), reference=points,
                   reference_velocity=np.array([10., 0., 0., 0.]) * VELOCITY_STEP, anchors=points,
                   surface_velocity=None, radar=np.zeros(3), probability=probability, rd_gt=probability > .5)
    pooled = comparison.report()['methods']['rd_range_confidence']['point_pooled']
    assert pooled['same_point_points'] == 1
    assert pooled['same_point_ae_mae_mps'] == pytest.approx(10 * VELOCITY_STEP)
    assert pooled['same_point_method_mae_mps'] == pytest.approx(0.)
