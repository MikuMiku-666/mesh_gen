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
_UNMATCHED = len(PART_NAMES) - 1
_COVERAGE_PART_WEIGHTS = tuple(PRIORITY_PART_WEIGHTS.get(name, 1.) for name in PART_NAMES)
_PART_SOFTNESS_M = .04
_MATCH_RADIUS_M = .15
_COVERAGE_BANDWIDTH_M = .10
_COVERAGE_CANDIDATES = 24
_COVERAGE_FRAME_BLOCK = 8
_COUNT_METRICS = ('gt_points', 'pred_points', 'count_abs_error', 'count_bias',
                  'gt_share', 'pred_share', 'share_abs_error')
_RECALL_METRICS = ('recall_5cm', 'recall_10cm')
_METRICS = _COUNT_METRICS + _RECALL_METRICS


def world_joints(batch, xyz_scale):
    joints = batch['joint_features']
    return joints[:, :, joints.shape[2] // 2, :, :3].float() * xyz_scale + batch['center'].float().unsqueeze(-2)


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


def _coverage_terms(candidates, weights, reference, reference_mask, cand_part, ref_part):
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
        labels = ref_part[block]
        shape = (len(labels), len(PART_NAMES))
        part_count = uncovered.new_zeros(shape).scatter_add_(1, labels, scored.float())
        part_sum = uncovered.new_zeros(shape).scatter_add_(1, labels, uncovered * scored)
        numerator = numerator + (part_weights * part_sum / part_count.clamp_min(1.)).sum()
        denominator = denominator + (part_weights * (part_count > 0)).sum()
    return numerator / denominator.clamp_min(1.)


def distribution_losses(candidates, weights, query_mask, reference, reference_mask, joints, *, coverage,
                        candidate_mask=None):
    """Compare point shares, expected counts and coverage using all valid queries."""
    valid = query_mask.any(-1) & reference_mask.any(-1)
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
        count_rows = (gt, pred, abs(pred - gt), pred - gt, gt_share, pred_share, abs(pred_share - gt_share))
        recall_rows = np.asarray(hits) / np.maximum(gt, 1) * has_gt
        shape = (len(_METRICS), len(PART_NAMES))
        if sequence not in self.rows:
            self.rows[sequence] = np.zeros(shape), np.zeros(shape, dtype=np.int64)
        total, counts = self.rows[sequence]
        total[:len(_COUNT_METRICS)] += count_rows
        total[len(_COUNT_METRICS):] += recall_rows
        counts[:len(_COUNT_METRICS)] += 1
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
        return dict(protocol=PART_PROTOCOL, per_part=per_part,
                    distal_recall_10cm=sum(distal) / len(distal) if distal else None,
                    distal_parts_with_gt=len(distal),
                    priority_part_weights=PRIORITY_PART_WEIGHTS,
                    priority_recall_10cm=(sum(value * weight for value, weight in priority)
                                          / sum(weight for _, weight in priority)) if priority else None,
                    priority_parts_with_gt=len(priority))
