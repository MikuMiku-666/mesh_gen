"""Score RD velocity candidates against the direction of fixed Flow points."""

from functools import partial

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .data_v5 import collate_clips
from .evaluate_rd_angle import detect
from .fmcw import VELOCITY_STEP
from .rd_angle_data import pack_query_cells
from .rd_angle_model import ANGLE_BINS
from .rd_init import RD_DOPPLER_BINS, RD_TOTAL_CELLS, RD_ZERO_DOPPLER


def collate_flow_angles(items):
    keys = ('rd_init_cells', 'rd_init_anchors')
    batch = collate_clips([{key: value for key, value in item.items() if key not in keys}
                           for item in items])
    for key, fill in zip(keys, (RD_TOTAL_CELLS, 0)):
        padded = pad_sequence([frame for item in items for frame in item[key]],
                              batch_first=True, padding_value=fill)
        if padded.shape[1] == 0:
            padded = padded.new_full((len(padded), 1, *padded.shape[2:]), fill)
        batch[key] = padded.unflatten(0, batch['rd_init'].shape[:2])
    return batch


class RDFlowAngleScorer:
    def __init__(self, model, detector, threshold, radius_bins=2):
        self.model = model
        self.detector = detector
        self.threshold = threshold
        self.radius_bins = radius_bins

    def prepare(self, batch):
        detection = detect(self.detector, batch, self.threshold)
        # Use the same threshold for the query set and for subsequent assignments.
        cells = pack_query_cells(detection['probs'] >= self.threshold)
        hidden, azimuth_logp = self.model(batch, detection, cells, return_direction_features=True)
        cell_ids = cells.cpu().numpy()
        probability = detection['probs'].cpu().numpy()
        return cell_ids, hidden, azimuth_logp, probability

    def frame(self, prepared, b, f):
        cells, hidden, azimuth_logp, probability = prepared
        valid = cells[b, f] < RD_TOTAL_CELLS
        score = partial(self._mass, cells[b, f, valid], hidden[b, f], azimuth_logp[b, f])
        return probability[b, f], score

    @torch.inference_mode()
    def _mass(self, all_cells, hidden, azimuth_logp, points, radar, cells, eligible):
        """Sum joint probability in a square around each point's direction."""
        result = np.zeros(eligible.shape, dtype=np.float32)
        point_id, cell_id = np.where(eligible)
        if not len(point_id):
            return result
        cols = np.searchsorted(all_cells, cells)
        if np.any(cols >= len(all_cells)) or not np.array_equal(all_cells[cols], cells):
            raise ValueError('RD velocity candidates must be a subset of the angle queries')
        device = hidden.device
        xyz = torch.as_tensor(points, device=device, dtype=torch.float32)
        origin = torch.as_tensor(radar, device=device, dtype=torch.float32)
        az, el, valid, lower = self.model._xyz_to_angle_bins(xyz, origin)
        allowed = (valid & lower).cpu().numpy()[point_id]
        point_id, cell_id = point_id[allowed], cell_id[allowed]
        point_index = torch.as_tensor(point_id, device=device)
        cell_index = torch.as_tensor(cols[cell_id], device=device)
        offsets = torch.arange(-self.radius_bins, self.radius_bins + 1, device=device)
        masses = []
        for start in range(0, len(point_id), 1024):
            block = slice(start, start + 1024)
            row, col = point_index[block], cell_index[block]
            a, e = az[row, None] + offsets, el[row, None] + offsets
            valid_a, valid_e = (a >= 0) & (a < ANGLE_BINS), (e >= 0) & (e < ANGLE_BINS)
            a, e = a.clamp(0, ANGLE_BINS - 1), e.clamp(0, ANGLE_BINS - 1)
            az_lp = azimuth_logp[col[:, None], a]
            el_lp = self.model._elevation_logits(hidden[col, None], a).log_softmax(-1)
            joint = az_lp[..., None] + el_lp.gather(-1, e[:, None].expand(-1, a.shape[-1], -1))
            mass = joint.exp().masked_fill(~(valid_a[..., None] & valid_e[:, None]), 0.)
            masses.append(mass.sum(dim=(-1, -2)))
        if masses:
            result[point_id, cell_id] = torch.cat(masses).cpu().numpy()
        return result


def candidate_fast_oracle(nearby, reference_v, cells, eligible):
    """Optimistic recall with independent picks from the available RD candidates."""
    velocity = (cells % RD_DOPPLER_BINS - RD_ZERO_DOPPLER) * VELOCITY_STEP
    matches = (np.abs(reference_v[:, None] - velocity) <= VELOCITY_STEP + 1.e-6)
    matches &= np.sign(reference_v[:, None]) == np.sign(velocity)
    count = 0
    for ri, ci in enumerate(matches):
        if ci.any() and nearby[ri].any():
            count += int(eligible[np.ix_(nearby[ri], ci)].any())
    return count
