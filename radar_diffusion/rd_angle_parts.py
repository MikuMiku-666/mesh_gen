"""Body-part supervision and coverage for points decoded from RD cells."""

import numpy as np
import torch

from .metrics import summarize_metric_rows


# The SMPL distal bones distinguish hands and feet from the forearms and shins.
PART_BONES = (
    ('torso', 3, 12), ('head', 12, 15),
    ('left_upper_arm', 16, 18), ('left_forearm', 18, 20), ('left_hand', 20, 22),
    ('right_upper_arm', 17, 19), ('right_forearm', 19, 21), ('right_hand', 21, 23),
    ('left_thigh', 1, 4), ('left_shin', 4, 7), ('left_foot', 7, 10),
    ('right_thigh', 2, 5), ('right_shin', 5, 8), ('right_foot', 8, 11),
)
PELVIS_BONES = ((0, 1), (0, 2))
PART_NAMES = tuple(name for name, _, _ in PART_BONES) + ('pelvis', 'unmatched')
DISTAL_PARTS = ('left_hand', 'right_hand', 'left_foot', 'right_foot')
PRIORITY_PART_WEIGHTS = dict.fromkeys(DISTAL_PARTS, 3.) | {
    'pelvis': 2.,
    'left_forearm': 1.5, 'right_forearm': 1.5,
    'left_shin': 1.5, 'right_shin': 1.5,
    'left_upper_arm': 1.25, 'right_upper_arm': 1.25,
    'left_thigh': 1.25, 'right_thigh': 1.25,
}
PART_PROTOCOL = 'smpl_bone_parts_v3'
OCCUPANCY_LOSS_PROTOCOL = 'rd_part_occupancy_poisson_v1'
ARM_GATE_PROTOCOL = 'smpl_arm_gate_v1'
_UNMATCHED = len(PART_NAMES) - 1
_COVERAGE_PART_WEIGHTS = tuple(PRIORITY_PART_WEIGHTS.get(name, 1.) for name in PART_NAMES)
_PART_SOFTNESS_M = .04
_MATCH_RADIUS_M = .15
_COVERAGE_BANDWIDTH_M = .10
_COVERAGE_CANDIDATES = 24
_COVERAGE_FRAME_BLOCK = 8
# EasyMocap loses fast arm motion, so fitted arms can sit far from the returns that come from them.
ARM_GATE = dict(raised_degrees=20., top_fraction=.1, hand_distance_m=.35,
                hidden_height_m=.35, hidden_points=10, hands_above_head_m=.15)
_ARM_SHOULDERS = (16, 17)
_ARM_WRISTS = (20, 21)
_ARM_HANDS = (22, 23)
_HEAD_JOINT = 15
_COUNT_METRICS = ('gt_points', 'pred_points', 'count_abs_error', 'count_bias',
                  'gt_share', 'pred_share', 'share_abs_error',
                  'empty_gt_pred_points', 'empty_gt_false_positive_rate')
_RECALL_METRICS = ('recall_5cm', 'recall_10cm')
_METRICS = _COUNT_METRICS + _RECALL_METRICS


def world_joints(batch, xyz_scale):
    joints = batch['joint_features']
    return joints[:, :, joints.shape[2] // 2, :, :3].float() * xyz_scale + batch['center'].float().unsqueeze(-2)


def arm_consistency_flags(reference, reference_mask, joints, **thresholds):
    """Flag frames whose SMPL arms disagree with the measured cloud.

    Two signatures are checked: raised SMPL arms whose hands are far from the highest returns,
    and hands below the head while many returns sit well above it. Returns the per-frame flags
    and the measurements behind them.
    """
    gate = ARM_GATE | thresholds
    points = reference.float()
    valid = reference_mask.bool()
    count = valid.sum(-1)
    height = points[..., 2].masked_fill(~valid, -torch.inf)
    rank = height.argsort(dim=-1, descending=True).argsort(dim=-1)
    top = valid & (rank < (count * gate['top_fraction']).ceil().clamp_min(1).unsqueeze(-1))
    hands = joints[..., list(_ARM_HANDS), :].float()
    head_z = joints[..., _HEAD_JOINT, 2].float()
    arm = joints[..., list(_ARM_WRISTS), :].float() - joints[..., list(_ARM_SHOULDERS), :].float()
    elevation = torch.rad2deg(torch.atan2(arm[..., 2], arm[..., :2].norm(dim=-1))).amax(-1)
    distance = torch.cdist(points, hands).amin(-1)
    ordered = distance.masked_fill(~top, torch.inf).sort(dim=-1).values
    median = ordered.gather(-1, ((top.sum(-1) - 1) // 2).clamp_min(0).unsqueeze(-1)).squeeze(-1)
    above_head = (valid & (points[..., 2] > head_z.unsqueeze(-1) + gate['hidden_height_m'])).sum(-1)
    hands_above_head = hands[..., 2].amax(-1) - head_z
    raised = (elevation > gate['raised_degrees']) & (median > gate['hand_distance_m'])
    hidden = ((hands_above_head < gate['hands_above_head_m']) & (above_head >= gate['hidden_points']))
    flags = (raised | hidden) & (count > 0)
    return flags, dict(arm_elevation_deg=elevation, top_to_hand_m=median,
                       points_above_head=above_head, hands_above_head_m=hands_above_head)


def balanced_part_mean(values, mask, labels, frame_mask=None):
    """Average within frame/part first, keeping sparse parts in the CE objective."""
    if frame_mask is not None:
        mask = mask & frame_mask.bool().unsqueeze(-1)
    shape = (*values.shape[:-1], len(PART_NAMES))
    counts = values.new_zeros(shape).scatter_add_(-1, labels, mask.to(values.dtype))
    sums = values.new_zeros(shape).scatter_add_(-1, labels, values.masked_fill(~mask, 0.))
    return (sums / counts.clamp_min(1.)).sum() / (counts > 0).sum().clamp_min(1)


def occupancy_losses(part_probs, existence, query_mask, residual, reference, reference_mask, joints,
                     frame_weight=None):
    """Count physical RD existence, including empty frames and omitted negative cells."""
    expected = (part_probs * existence.masked_fill(~query_mask, 0.)[..., None]).sum(-2)
    labels = part_membership(reference, joints).argmax(-1)
    target = expected.new_zeros(expected.shape).scatter_add_(-1, labels, reference_mask.float())
    # Poisson deviance / 2 has the same gradients as Poisson NLL and is zero at target.
    deviance = expected - target + torch.xlogy(target, target) - target * (expected + 1e-8).log()
    weight = torch.ones_like(residual) if frame_weight is None else frame_weight.to(residual.dtype)
    count = ((deviance.sum(-1) + residual) * weight).sum() / weight.sum().clamp_min(1.) / (len(PART_NAMES) + 1)
    present = reference_mask.any(-1)
    pred_share = expected / expected.sum(-1, keepdim=True).clamp_min(1e-8)
    gt_share = target / target.sum(-1, keepdim=True).clamp_min(1.)
    kept = present & (weight > 0)
    mass = (.5 * (pred_share - gt_share).abs().sum(-1)).masked_fill(~kept, 0.).sum() / kept.sum().clamp_min(1)
    empty = target == 0
    return dict(part_mass=mass, part_count=count,
                part_count_mae=(expected - target).abs().mean(),
                part_empty_count=expected.masked_fill(~empty, 0.).sum() / empty.sum().clamp_min(1),
                part_rd_residual=residual.mean(),
                part_expected_count=expected.sum(-1).mean())


@torch.no_grad()
def part_membership(points, joints):
    """Assign each world-space point unit mass using the posed SMPL skeleton."""
    starts, ends = zip(*(tuple((start, end) for _, start, end in PART_BONES) + PELVIS_BONES))
    pelvis = joints[..., :1, :]
    points = points.float() - pelvis
    start = joints[..., list(starts), :] - pelvis
    segment = joints[..., list(ends), :] - joints[..., list(starts), :]
    length2 = segment.square().sum(-1).unsqueeze(-2)
    dot = points @ segment.transpose(-1, -2) - (start * segment).sum(-1).unsqueeze(-2)
    along = (dot / length2.clamp_min(1e-8)).clamp(0., 1.)
    start_distance2 = points.square().sum(-1, keepdim=True) + start.square().sum(-1).unsqueeze(-2)
    start_distance2 = start_distance2 - 2 * (points @ start.transpose(-1, -2))
    distance2 = (start_distance2 - 2 * along * dot + along.square() * length2).clamp_min(0.)
    # The two hip bridges contribute one pelvis distance and one share of point mass.
    body, hips = distance2.split((len(PART_BONES), len(PELVIS_BONES)), dim=-1)
    distance2 = torch.cat((body, hips.amin(-1, keepdim=True)), dim=-1)
    nearest2 = distance2.amin(-1, keepdim=True)
    relative = (-(distance2 - nearest2) / (2 * _PART_SOFTNESS_M**2)).softmax(-1)
    inside = ((_MATCH_RADIUS_M - nearest2.sqrt()) / .02).sigmoid()
    return torch.cat((inside * relative, 1. - inside), dim=-1)


def _coverage_terms(candidates, weights, reference, reference_mask, cand_part, ref_part, frame_weight=None):
    numerator = weights.sum() * 0.
    denominator = weights.new_zeros(())
    part_weights = weights.new_tensor(_COVERAGE_PART_WEIGHTS)
    for start in range(0, len(reference), _COVERAGE_FRAME_BLOCK):
        block = slice(start, start + _COVERAGE_FRAME_BLOCK)
        with torch.no_grad():
            distance = torch.cdist(reference[block], candidates[block])
            # Coverage must come from the same part, even when limbs cross in world space.
            same_part = ref_part[block, :, None] == cand_part[block, None, :]
            nearest, indices = distance.masked_fill(~same_part, torch.inf).topk(
                min(_COVERAGE_CANDIDATES, distance.shape[-1]), largest=False)
            kernel = (-.5 * (nearest / _COVERAGE_BANDWIDTH_M).square()).exp()
        prob = weights[block].gather(-1, indices.flatten(1)).reshape_as(kernel)
        # Approximate the uncovered fraction. Multiple near returns have diminishing benefit.
        uncovered = (-(kernel * prob).sum(-1)).exp()
        scored = reference_mask[block] & (ref_part[block] != _UNMATCHED)
        if frame_weight is not None:
            scored = scored & (frame_weight[block] > 0).unsqueeze(-1)
        labels = ref_part[block]
        shape = (len(labels), len(PART_NAMES))
        part_count = uncovered.new_zeros(shape).scatter_add_(1, labels, scored.float())
        part_sum = uncovered.new_zeros(shape).scatter_add_(1, labels, uncovered * scored)
        numerator = numerator + (part_weights * part_sum / part_count.clamp_min(1.)).sum()
        denominator = denominator + (part_weights * (part_count > 0)).sum()
    return numerator / denominator.clamp_min(1.)


def distribution_losses(candidates, weights, query_mask, reference, reference_mask, joints, *, coverage,
                        candidate_mask=None, frame_weight=None):
    """Compare point shares, expected counts and coverage using all valid queries."""
    valid = query_mask.any(-1) & reference_mask.any(-1)
    if frame_weight is not None:
        valid = valid & (frame_weight > 0)
    zero = weights.sum() * 0.
    if not bool(valid.any()):
        return dict(part_mass=zero, part_count=zero, part_coverage=zero)
    queries = query_mask[valid]
    active_candidates = queries.repeat_interleave(weights.shape[-1], dim=-1)
    if candidate_mask is not None:
        active_candidates = active_candidates & candidate_mask[valid].flatten(1, 2)
    candidates = candidates[valid].flatten(1, 2)
    weights = weights[valid].flatten(1, 2).masked_fill(~active_candidates, 0.)
    query_count = queries.sum(-1, keepdim=True)
    captured = weights.sum(-1, keepdim=True).clamp_min(1e-8)
    reference, reference_mask, joints = reference[valid], reference_mask[valid], joints[valid]
    pred_parts = part_membership(candidates, joints)
    ref_parts = part_membership(reference, joints)
    pred_share = (weights.unsqueeze(-2) @ pred_parts).squeeze(-2) / captured
    ref_share = (ref_parts * reference_mask.unsqueeze(-1)).sum(-2) / reference_mask.sum(-1, keepdim=True)
    mass = .5 * (pred_share - ref_share).abs().sum(-1).mean()

    # Use the same hard region labels as the validation counts. Candidate probabilities
    # make the predicted counts differentiable with respect to the angle logits.
    candidate_part, reference_part = pred_parts.argmax(-1), ref_parts.argmax(-1)
    shape = (len(weights), len(PART_NAMES))
    raw_count = weights.new_zeros(shape).scatter_add_(1, candidate_part, weights)
    pred_count = raw_count * (query_count / captured)
    ref_count = weights.new_zeros(shape).scatter_add_(1, reference_part, reference_mask.to(weights.dtype))
    count = (pred_count - ref_count).abs().mean()

    local = zero
    if coverage:
        candidate_part = candidate_part.masked_fill(~active_candidates, -1)
        local = _coverage_terms(candidates, weights, reference, reference_mask, candidate_part, reference_part)
    return dict(part_mass=mass, part_count=count, part_coverage=local)


class BodyPartCoverage:
    def __init__(self):
        self.rows = {}

    def add(self, sequence, generated, pred_label, reference, ref_label):
        distance = torch.cdist(reference, generated).masked_fill(ref_label[:, None] != pred_label[None, :], torch.inf)
        nearest = distance.amin(-1) if len(generated) else reference.new_full((len(reference),), torch.inf)
        pred = torch.bincount(pred_label, minlength=len(PART_NAMES)).numpy()
        gt = torch.bincount(ref_label, minlength=len(PART_NAMES)).numpy()
        hits = [torch.bincount(ref_label[nearest <= r], minlength=len(PART_NAMES)).numpy() for r in (.05, .10)]
        pred_share, gt_share = pred / max(1, len(generated)), gt / max(1, len(reference))
        has_gt = gt > 0
        has_gt[_UNMATCHED] = False
        empty = gt == 0
        count_rows = (gt, pred, abs(pred - gt), pred - gt, gt_share, pred_share, abs(pred_share - gt_share),
                      pred * empty, (pred > 0) * empty)
        recall_rows = np.asarray(hits) / np.maximum(gt, 1) * has_gt
        shape = (len(_METRICS), len(PART_NAMES))
        if sequence not in self.rows:
            self.rows[sequence] = np.zeros(shape), np.zeros(shape, dtype=np.int64)
        total, counts = self.rows[sequence]
        total[:len(_COUNT_METRICS)] += count_rows
        total[len(_COUNT_METRICS):] += recall_rows
        counts[:len(_COUNT_METRICS) - 2] += 1
        counts[len(_COUNT_METRICS) - 2:len(_COUNT_METRICS)] += empty
        counts[len(_COUNT_METRICS):] += has_gt

    def report(self):
        per_part = {}
        for i, name in enumerate(PART_NAMES):
            sequences = [{k: total[m, i] / counts[m, i] if counts[m, i] else None for m, k in enumerate(_METRICS)}
                         for total, counts in self.rows.values()]
            macro = summarize_metric_rows(sequences, _METRICS)
            per_part[name] = dict(sequence_macro=macro,
                                  evaluated_samples_with_gt=sum(int(counts[-1, i]) for _, counts in self.rows.values()))
        recall = {name: row['sequence_macro']['recall_10cm']['mean'] for name, row in per_part.items()}
        distal = [recall[name] for name in DISTAL_PARTS if recall[name] is not None]
        priority = [(recall[name], weight) for name, weight in PRIORITY_PART_WEIGHTS.items()
                    if recall[name] is not None]
        count_mae = [row['sequence_macro']['count_abs_error']['mean'] for name, row in per_part.items()
                     if name != 'unmatched' and row['sequence_macro']['count_abs_error']['mean'] is not None]
        return dict(protocol=PART_PROTOCOL, per_part=per_part,
                    part_count_mae=sum(count_mae) / len(count_mae) if count_mae else None,
                    distal_recall_10cm=sum(distal) / len(distal) if distal else None,
                    distal_parts_with_gt=len(distal),
                    priority_part_weights=PRIORITY_PART_WEIGHTS,
                    priority_recall_10cm=(sum(value * weight for value, weight in priority)
                                          / sum(weight for _, weight in priority)) if priority else None,
                    priority_parts_with_gt=len(priority))
