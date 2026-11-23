import numpy as np
import pytest

from tools.analyze_vqvae2_coarse import body_labels, frame_metrics, transition_metrics


def test_slot_permutation_and_near_ties_are_separated():
    previous = dict(centers=[[-1, 0, 0], [1, 0, 0]],
                    parts=['l_hand', 'r_hand'], confident=[True, True])
    stationary = transition_metrics(previous, previous)
    assert stationary['reassigned_fraction'] == 0
    assert stationary['confident_part_switch_fraction'] == 0
    swapped = dict(centers=previous['centers'][::-1], parts=previous['parts'][::-1], confident=[True, True])
    result = transition_metrics(previous, swapped)
    assert result['assignment_step_mean_m'] == 0
    assert result['identity_step_mean_m'] == 2
    assert result['substantial_reassigned_fraction'] == 1
    assert result['slot_arm_cross'] == [True, True]
    previous['centers'] = (np.asarray(previous['centers']) * .001).tolist()
    swapped['centers'] = previous['centers'][::-1]
    result = transition_metrics(previous, swapped)
    assert result['reassigned_fraction'] == 1
    assert result['substantial_reassigned_fraction'] == 0
    swapped['confident'] = [False, False]
    assert transition_metrics(previous, swapped)['confident_part_switch_fraction'] is None


def test_folding_can_hide_coarse_position_error():
    gt = np.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 0.], [1., 0., 0.]])
    centers = gt[:2] + [0, 0, 1]
    result = frame_metrics(centers, gt, gt)
    assert result['coarse_to_gt_mean_m'] == 1
    assert result['fine_offset_mean_m'] == 1
    assert result['final_to_gt_mean_m'] == 0
    assert result['far_coarse_close_children_fraction'] == 1
    assert result['coarse_zero_gt_mass15_fraction'] == 1
    assert result['gt_query_mass15_mean'] == .5
    offset = np.array([3, -2, 5])
    shifted = frame_metrics(centers + offset, gt + offset, gt + offset)
    for key in ('coarse_to_gt_mean_m', 'fine_offset_mean_m', 'final_to_gt_mean_m'):
        assert shifted[key] == pytest.approx(result[key])


def test_body_proxy_rejects_far_queries():
    joints = np.full((24, 3), 100.)
    joints[16], joints[18], joints[20], joints[22] = [-1, 0, 0], [-1, .4, 0], [-1, .8, 0], [-1, 1, 0]
    joints[17], joints[19], joints[21], joints[23] = [1, 0, 0], [1, .4, 0], [1, .8, 0], [1, 1, 0]
    labels, confident = body_labels(np.array([[-1, .2, 0], [1, .2, 0], [0, -20, 0]]), joints)
    assert labels == ['l_upperarm', 'r_upperarm', 'off_body']
    assert confident.tolist() == [True, True, False]
