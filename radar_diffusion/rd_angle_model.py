"""One direction per active RD cell, using a CVAE or discrete angle logits."""

from dataclasses import dataclass
from math import isfinite, pi, radians, sin

import torch
from torch import nn
import torch.nn.functional as F

from .fmcw import RANGE_STEP, VELOCITY_STEP
from .rd_init import RD_DOPPLER_BINS, RD_TOTAL_CELLS, RD_ZERO_DOPPLER
from .rd_angle_data import lookup_cells
from .rd_angle_parts import PART_NAMES, balanced_part_mean, part_membership, world_joints


ANGLE_MAX_DEGREES = 80
ANGLE_LIMIT = radians(ANGLE_MAX_DEGREES)
ANGLE_BINS = 2 * ANGLE_MAX_DEGREES + 1
ANGLE_PEAK_CANDIDATES = 4
ANGLE_LOSS_ELEVATION_CANDIDATES = 4
ANGLE_LOSS_GT_CANDIDATES = 8
ANGLE_LOSS_GT_RANGE_BINS = 3
ANGLE_LOSS_GT_DOPPLER_BINS = 4
BODY_SLOTS = 12
JOINT_SLOTS = (0, 1, 2, 0, 1, 2, 0, 3, 4, 0, 3, 4, 5, 6, 7, 5, 8, 9, 8, 9, 10, 11, 10, 11)
UNMATCHED_SOFT_PROTOCOL = 'rd_unmatched_joint_angles_v1'


def unmatched_soft_config(weight, sigma, min_mass):
    """Describe enabled soft supervision; absence preserves legacy disabled identities."""
    if not isfinite(weight) or weight < 0:
        raise ValueError('Unmatched soft weight must be finite and nonnegative')
    if len(sigma) != 2 or any(not isfinite(s) or s <= 0 for s in sigma):
        raise ValueError('Unmatched soft RD kernel widths must be finite and positive')
    if not isfinite(min_mass) or min_mass < 0:
        raise ValueError('Unmatched soft minimum mass must be finite and nonnegative')
    if weight == 0:
        return None
    return dict(protocol=UNMATCHED_SOFT_PROTOCOL, weight=float(weight),
                sigma=[float(s) for s in sigma], min_mass=float(min_mass),
                hard_targets='pool_exact_first_v1')


@dataclass(frozen=True)
class RDAngleConfig:
    feature_dim: int
    rd_width: int
    xyz_scale: float
    width: int = 128
    heads: int = 4
    body_latent: int = 8
    cell_latent: int = 4
    local_degrees: float = 4.0
    mode: str = 'two_level'


def lower_direction(raw_xy):
    xy = torch.tanh(raw_xy.float()) * sin(ANGLE_LIMIT)
    radius = torch.linalg.vector_norm(xy, dim=-1, keepdim=True)
    xy = xy / (radius / .9999).clamp_min(1.)
    z = -(1. - xy.square().sum(-1, keepdim=True)).clamp_min(1e-8).sqrt()
    return torch.cat((xy, z), dim=-1)


def refine_direction(coarse, residual, max_degrees):
    """Move on the sphere within the angular cap and distance to the valid boundary."""
    axis = coarse.new_tensor([0., 1., 0.]).expand_as(coarse)
    basis_x = F.normalize(torch.linalg.cross(axis, coarse, dim=-1), dim=-1)
    basis_y = torch.linalg.cross(coarse, basis_x, dim=-1)
    tangent = residual[..., :1].float() * basis_x + residual[..., 1:].float() * basis_y
    magnitude = torch.linalg.vector_norm(tangent, dim=-1, keepdim=True)
    xy_margin = ANGLE_LIMIT - torch.asin(coarse[..., :2].abs()).amax(-1, keepdim=True)
    z_margin = torch.asin((-coarse[..., 2:]).clamp_max(1. - 1e-6))
    limit = torch.minimum(xy_margin, z_margin).clamp(0., radians(max_degrees))
    angle = limit * magnitude.tanh()
    scale = torch.where(magnitude > 1e-5, magnitude.tanh() / magnitude.clamp_min(1e-5), 1.)
    return angle.cos() * coarse + torch.sinc(angle / pi) * limit * scale * tangent


def _masked_mean(values, mask):
    return values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def _distribution(params):
    mean, logvar = params.float().chunk(2, dim=-1)
    return mean, logvar.clamp(-8., 4.)


def _sample(dist, generator=None):
    mean, logvar = dist
    noise = torch.randn(mean.shape, dtype=mean.dtype, device=mean.device, generator=generator)
    return mean + noise * (0.5 * logvar).exp()


def _kl(post, prior):
    mean, logvar = post
    base, base_var = prior
    return .5 * (base_var - logvar + (logvar - base_var).exp()
                 + (mean - base).square() * (-base_var).exp() - 1.)


class CellAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))

    def forward(self, x, mask, bias, key_mask=None):
        b, f, n, width = x.shape
        channels = width // self.heads
        q, k, v = self.qkv(self.norm(x)).reshape(b, f, n, 3, self.heads, channels).unbind(3)
        q, k, v = (t.transpose(-3, -2) for t in (q, k, v))
        logits = (q * channels ** -.5) @ k.transpose(-1, -2)
        logits = logits + bias.unsqueeze(-3)
        # A finite sentinel also keeps all-padding frames finite before the output mask.
        keys = mask if key_mask is None else key_mask
        logits = logits.masked_fill(~keys[:, :, None, None, :], -1e4)
        probs = logits.softmax(-1)
        probs = probs * keys.any(-1)[:, :, None, None, None]
        del logits
        attended = (probs @ v).transpose(-3, -2).reshape(b, f, n, width)
        x = x + self.out(attended)
        return (x + self.ff(x)).masked_fill(~mask[..., None], 0)


class RadarRDAngleModel(nn.Module):
    def __init__(self, config: RDAngleConfig):
        super().__init__()
        if (config.mode not in ('deterministic', 'body', 'two_level', 'logits') or min(config.width, config.heads) < 1
                or config.width % config.heads or not 0 < config.local_degrees < 30):
            raise ValueError('Invalid angle model settings')
        self.config = config
        w, zb, zc = config.width, config.body_latent, config.cell_latent
        self.motion = nn.Linear(config.feature_dim, w)
        self.surface = nn.Linear(22 + 13 + 6, w)
        self.joint = nn.Linear(17 + 6, w)
        self.rd_feature_norm = nn.LayerNorm(config.rd_width)
        self.query = nn.Linear(config.rd_width + 10, w)
        self.body_query = nn.Linear(w, w)
        self.body_key = nn.Linear(w, w)
        self.cell_attention = CellAttention(w, config.heads)
        self.cell_norm = nn.LayerNorm(w)
        self.register_buffer('joint_slots', F.one_hot(torch.tensor(JOINT_SLOTS), BODY_SLOTS).float())
        if config.mode == 'logits':
            self.azimuth_head = nn.Linear(w, ANGLE_BINS)
            self.azimuth_embedding = nn.Embedding(ANGLE_BINS, w)
            self.elevation_head = nn.Sequential(nn.Linear(w, w), nn.SiLU(), nn.Linear(w, ANGLE_BINS))
            sine = torch.arange(-ANGLE_MAX_DEGREES, ANGLE_MAX_DEGREES + 1, dtype=torch.float64).deg2rad().sin()
            remaining = 1. - sine[:, None].square() - sine[None, :].square()
            self.register_buffer('angle_sine', sine.float(), persistent=False)
            self.register_buffer('angle_valid', remaining >= -1e-14, persistent=False)
            self.register_buffer('angle_z', -remaining.clamp_min(0.).sqrt().float(), persistent=False)
            return
        self.refine_attention = CellAttention(w, config.heads)
        self.body_prior = nn.Linear(w, 2 * zb)
        self.body_post = nn.Linear(2 * w, 2 * zb)
        self.target = nn.Linear(3, w)
        self.coarse_head = nn.Sequential(nn.Linear(w + zb, w), nn.SiLU(), nn.Linear(w, 2))
        self.cell_prior = nn.Linear(w + zb + 3, 2 * zc)
        self.cell_post = nn.Linear(w + zb + 6, 2 * zc)
        self.refinement_input = nn.Linear(w + 3 + zc, w)
        self.refine_head = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2))
        nn.init.normal_(self.coarse_head[-1].weight, std=.01)
        nn.init.zeros_(self.coarse_head[-1].bias)

    def _motion(self, features):
        if self.config.feature_dim == 173:
            features = torch.cat((features[..., :160], torch.zeros_like(features[..., 160:163]),
                                  features[..., 163:]), dim=-1)
        return self.motion(features).mean(-2)

    def _body(self, batch):
        surface = batch['surface_features']
        joints = batch['joint_features'][:, :, batch['joint_features'].shape[2] // 2]
        origin = batch['radar_origin'][:, None, None, :]
        positions = torch.cat((surface[..., :3], joints[..., :3]), dim=-2)
        positions = positions * self.config.xyz_scale + batch['center'][:, :, None, :]
        speeds = torch.cat((surface[..., 18:21], joints[..., 14:17]), dim=-2)
        delta = positions - origin
        radius = torch.linalg.vector_norm(delta, dim=-1)
        direction = F.normalize(delta, dim=-1)
        velocity = (speeds * direction).sum(-1)
        mirror = (batch['radar_ground_image'][:, None, None, :] if 'radar_ground_image' in batch
                  else origin * origin.new_tensor([1., 1., -1.]))
        bounced = positions - mirror
        bounce_r = .5 * (radius + torch.linalg.vector_norm(bounced, dim=-1))
        bounce_v = .5 * (speeds * (direction + F.normalize(bounced, dim=-1))).sum(-1)
        incidence = -(surface[..., 3:6] * direction[..., :surface.shape[-2], :]).sum(-1)
        incidence = torch.cat((incidence, torch.zeros_like(velocity[..., -24:])), dim=-1)
        geometry = torch.cat((direction, radius[..., None], velocity[..., None], incidence[..., None]), dim=-1)
        surfaces, joint_geo = geometry.split((surface.shape[-2], joints.shape[-2]), dim=-2)
        # Sensor-relative direction, range and speed come from the current origin.
        surface_local = torch.cat((surface[..., :6], torch.zeros_like(surface[..., 6:18]),
                                   surface[..., 18:21], torch.zeros_like(surface[..., 21:])), dim=-1)
        joints_local = torch.cat((joints[..., :3], torch.zeros_like(joints[..., 3:14]), joints[..., 14:]), dim=-1)
        s = self.surface(torch.cat((surface_local, batch['physics_region_features'], surfaces), dim=-1))
        j = self.joint(torch.cat((joints_local, joint_geo), dim=-1))
        context = self._motion(batch['features'])
        if 'context_features' in batch:
            context = context + self._motion(batch['context_features'])[:, None, :]
        tokens = torch.cat((s, j), dim=-2) + context[..., None, :]
        return tokens, positions, radius, velocity, bounce_r, bounce_v

    def forward(self, batch, detector, cells, *, target_xyz=None, target_mask=None,
                beta=0., free_bits=.15, generator=None, body_generator=None, cell_generator=None,
                sample_angles=False, angle_temperature=1.0, return_angle_candidates=False,
                return_part_probabilities=False, context_mask=None, part_balanced_ce=False,
                part_angle_temperature=1., part_frame_mask=None, unmatched_soft_weight=0.,
                unmatched_soft_sigma=(1.5, 1.5), unmatched_soft_min_mass=.05,
                return_direction_features=False):
        c = self.config
        if return_direction_features and (c.mode != 'logits' or target_xyz is not None):
            raise ValueError('Direction features require logits inference')
        if unmatched_soft_config(unmatched_soft_weight, unmatched_soft_sigma, unmatched_soft_min_mass):
            if c.mode != 'logits':
                raise ValueError('Unmatched soft targets require logits mode')
        if return_angle_candidates and (c.mode != 'logits' or target_xyz is None):
            raise ValueError('Angle candidates require logits training with direction labels')
        mask = cells < RD_TOTAL_CELLS
        ids = cells.masked_fill(~mask, 0)
        r_bin, v_bin = ids // RD_DOPPLER_BINS, ids % RD_DOPPLER_BINS
        radius = r_bin.float() * RANGE_STEP
        velocity = (v_bin.float() - RD_ZERO_DOPPLER) * VELOCITY_STEP
        rd = detector['rd_features'].flatten(-2).transpose(-1, -2)
        rd = rd.gather(-2, ids[..., None].expand(*ids.shape, rd.shape[-1]))
        rd_strength = (torch.linalg.vector_norm(rd.float(), dim=-1, keepdim=True) / rd.shape[-1] ** .5).log1p()
        rd = self.rd_feature_norm(rd)
        prob = detector['probs'].flatten(-2).gather(-1, ids)
        anchors, anchor_mask = lookup_cells(batch['rd_init_cells'], batch['rd_init_anchors'], cells)
        direct = batch['rd_init'][:, :, 0].flatten(-2).gather(-1, ids) > .5
        anchor_mask = anchor_mask & direct
        anchors = anchors.masked_fill(~anchor_mask[..., None], 0.)
        origin = batch['radar_origin'][:, None, None, :]
        height = batch['radar_height_m'].reshape(-1, 1, 1, 1) if 'radar_height_m' in batch else origin[..., 2:]
        anchor_dir = F.normalize(anchors[..., :3] + batch['center'][:, :, None, :] - origin, dim=-1)
        anchor_dir = anchor_dir.masked_fill(~anchor_mask[..., None], 0)
        h = self.query(torch.cat((rd, rd_strength, radius[..., None], velocity[..., None], prob[..., None], anchor_dir,
                                  anchors[..., 3:4], anchor_mask[..., None].float(),
                                  height.expand(*ids.shape, 1)), dim=-1))

        body, xyz_body, br, bv, gr, gv = self._body(batch)
        direct_score = -.5 * (((radius[..., None] - br[..., None, :]) / .24).square()
                              + ((velocity[..., None] - bv[..., None, :]) / .45).square())
        ground_score = -.5 * (((radius[..., None] - gr[..., None, :]) / .24).square()
                              + ((velocity[..., None] - gv[..., None, :]) / .45).square()) - 2.
        geometry_score = torch.logaddexp(direct_score, ground_score)
        similarity = self.body_query(h) @ self.body_key(body).transpose(-1, -2) * c.width ** -.5
        weights = (geometry_score.clamp_min(-50.) + similarity).softmax(-1)
        h = h + weights @ body
        with torch.no_grad():
            rf = r_bin.float()
            vf = v_bin.float()
            delta_r = rf[..., :, None] - rf[..., None, :]
            delta_v = vf[..., :, None] - vf[..., None, :]
            psf = (-.5 * (delta_r.square() + delta_v.square()) / 1.2**2).exp()
            rd_bias = psf - .2 * delta_r.abs()
            del rf, vf, delta_r, delta_v
            if c.mode == 'logits':
                del psf
        body_kernel = (-.5 * torch.cdist(xyz_body, xyz_body).square() / .15**2).exp()
        neighborhood = weights @ body_kernel @ weights.transpose(-1, -2)
        h = self.cell_norm(self.cell_attention(h, mask, rd_bias + 2. * neighborhood, key_mask=context_mask))

        if c.mode == 'logits':
            if return_direction_features:
                return h, self.azimuth_head(h).float().log_softmax(-1)
            return self._discrete_angles(h, mask, origin, radius, velocity, r_bin, v_bin, target_xyz, target_mask,
                                         sample_angles, generator, angle_temperature=angle_temperature,
                                         return_angle_candidates=return_angle_candidates,
                                         gt_ids=batch.get('gt_ids'),
                                         gt_xyz=batch['gt_xyzv'][..., :3] if 'gt_xyzv' in batch else None,
                                         part_joints=world_joints(batch, c.xyz_scale) if (
                                             return_part_probabilities or part_balanced_ce) else None,
                                         return_part_probabilities=return_part_probabilities,
                                         part_balanced_ce=part_balanced_ce,
                                         part_angle_temperature=part_angle_temperature,
                                         part_frame_mask=part_frame_mask,
                                         unmatched_soft_weight=unmatched_soft_weight,
                                         unmatched_soft_sigma=unmatched_soft_sigma,
                                         unmatched_soft_min_mass=unmatched_soft_min_mass)

        surface_slots = self.joint_slots[torch.cdist(xyz_body[..., :-24, :], xyz_body[..., -24:, :]).argmin(-1)]
        joint_slots = self.joint_slots.expand(*surface_slots.shape[:2], -1, -1)
        assignments = torch.cat((surface_slots, joint_slots), dim=-2)
        slot_weights = weights @ assignments
        slots = assignments.transpose(-1, -2) @ body
        slots = slots.sum(1) / assignments.sum((1, 2)).clamp_min(1.)[..., None]
        direction_gt = None if target_xyz is None else F.normalize(target_xyz - origin, dim=-1)
        body_kl = cell_kl = h.new_zeros(())
        body_penalty = cell_penalty = h.new_zeros(())
        z_body = h.new_zeros((*slots.shape[:2], c.body_latent))
        if c.mode != 'deterministic':
            prior = _distribution(self.body_prior(slots))
            dist = prior
            if direction_gt is not None:
                route = slot_weights * target_mask[..., None]
                summary = (route.transpose(-1, -2) @ self.target(direction_gt)).sum(1)
                summary = summary / route.sum((1, 2)).clamp_min(1.)[..., None]
                dist = _distribution(self.body_post(torch.cat((slots, summary), dim=-1)))
                kl = _kl(dist, prior)
                active_slots = (route.sum((1, 2)) > 0)[..., None].expand_as(kl)
                body_kl = _masked_mean(kl, active_slots)
                body_penalty = _masked_mean(F.relu(kl - free_bits), active_slots)
            z_body = _sample(dist, body_generator if body_generator is not None else generator)
        body_sample = slot_weights @ z_body[:, None, :, :]
        candidate = geometry_score.argmax(-1)
        candidate_xyz = xyz_body.gather(-2, candidate[..., None].expand(*candidate.shape, 3))
        candidate_dir = F.normalize(candidate_xyz - origin, dim=-1)
        seed_dir = torch.where(anchor_mask[..., None], anchor_dir, candidate_dir)
        # Keep the seed well inside the tanh transition region. Its correction is trainable.
        seed_xy = torch.atanh((seed_dir[..., :2] / sin(ANGLE_LIMIT)).clamp(-.85, .85))
        coarse = lower_direction(seed_xy + self.coarse_head(torch.cat((h, body_sample), dim=-1)))

        z_cell = h.new_zeros((*mask.shape, c.cell_latent))
        if c.mode == 'two_level':
            inputs = torch.cat((h, body_sample, coarse), dim=-1)
            prior = _distribution(self.cell_prior(inputs))
            dist = prior
            if direction_gt is not None:
                residual = (direction_gt - coarse).masked_fill(~target_mask[..., None], 0)
                dist = _distribution(self.cell_post(torch.cat((inputs, residual), dim=-1)))
                kl = _kl(dist, prior)
                valid = target_mask[..., None].expand_as(kl)
                cell_kl = _masked_mean(kl, valid)
                cell_penalty = _masked_mean(F.relu(kl - free_bits), valid)
            z_cell = _sample(dist, cell_generator if cell_generator is not None else generator)
        rough_xyz = radius[..., None] * coarse
        near = (-.5 * torch.cdist(rough_xyz, rough_xyz).square() / .15**2).exp()
        refine = self.refinement_input(torch.cat((h, coarse, z_cell), dim=-1))
        refine = self.refine_attention(refine, mask, psf + 2. * near)
        direction = refine_direction(coarse, self.refine_head(refine), c.local_degrees)
        xyz = origin + radius[..., None] * direction
        result = dict(xyz=xyz, velocity=velocity, direction=direction, coarse_direction=coarse, mask=mask)
        if target_xyz is not None:
            error = _masked_mean((xyz - target_xyz).square().sum(-1), target_mask)
            coarse_error = _masked_mean((origin + rough_xyz - target_xyz).square().sum(-1), target_mask)
            result['losses'] = dict(loss=error + .25 * coarse_error + beta * (body_penalty + cell_penalty),
                                    xyz_mse=error, coarse_mse=coarse_error, body_kl=body_kl, cell_kl=cell_kl)
        return result

    def _elevation_logits(self, features, azimuth):
        logits = self.elevation_head(features + self.azimuth_embedding(azimuth)).float()
        return logits.masked_fill(~self.angle_valid[azimuth], -torch.inf)

    def _unmatched_soft_losses(self, azimuth_logits, features, mask, target_mask, r_bin, v_bin,
                               origin, gt_ids, gt_xyz, sigma, min_mass):
        """Weighted joint NLL, retaining each GT's (azimuth, elevation) pair.

        Group equal query/azimuth pairs and chunk the conditional head so it never
        materializes a [query, GT, elevation-bin] activation tensor.
        """
        usable = mask & ~target_mask
        if gt_ids is None or gt_xyz is None or not bool(usable.any()):
            return None
        with torch.no_grad():
            gt_valid = gt_ids < RD_TOTAL_CELLS
            gt_azimuth, gt_elevation, gt_angle_valid, lower = self._xyz_to_angle_bins(gt_xyz, origin)
            gt_row = (gt_ids // RD_DOPPLER_BINS).masked_fill(~gt_valid, 0)
            gt_col = (gt_ids % RD_DOPPLER_BINS).masked_fill(~gt_valid, 0)
            delta_r = (r_bin.unsqueeze(-1) - gt_row.unsqueeze(-2)) / sigma[0]
            delta_v = (v_bin.unsqueeze(-1) - gt_col.unsqueeze(-2)) / sigma[1]
            weight = torch.exp(-.5 * (delta_r.square() + delta_v.square()))
            weight.masked_fill_(~(gt_valid & gt_angle_valid & lower).unsqueeze(-2), 0.)
            mass = weight.sum(-1)
            usable = usable & (mass > min_mass)
            if not bool(usable.any()):
                return None
            # usable guarantees positive mass, including when min_mass is zero.
            weights = weight[usable] / mass[usable].unsqueeze(-1)
            azimuth = gt_azimuth.unsqueeze(-2).expand_as(weight)[usable]
            elevation = gt_elevation.unsqueeze(-2).expand_as(weight)[usable]
            target_azimuth = weights.new_zeros((len(weights), ANGLE_BINS))
            target_azimuth.scatter_add_(-1, azimuth, weights)

            query, gt = (weights > 0).nonzero(as_tuple=True)
            pair, inverse = (query * ANGLE_BINS + azimuth[query, gt]).unique(return_inverse=True)
            target_elevation = weights.new_zeros(len(pair) * ANGLE_BINS)
            target_elevation.scatter_add_(0, inverse * ANGLE_BINS + elevation[query, gt], weights[query, gt])
            target_elevation = target_elevation.reshape(-1, ANGLE_BINS)
            query_count = len(weights)
            del weight, weights, delta_r, delta_v, azimuth, elevation, inverse

        azimuth_soft = -(target_azimuth * azimuth_logits[usable].log_softmax(-1)).sum(-1).mean()
        selected_features = features[usable]
        elevation_soft = selected_features.sum() * 0.
        for start in range(0, len(pair), 1024):
            block = slice(start, start + 1024)
            query, azimuth = pair[block] // ANGLE_BINS, pair[block] % ANGLE_BINS
            logits = self._elevation_logits(selected_features[query], azimuth)
            # Only geometrically legal GT pairs have mass. Avoid 0 * -inf on masked bins.
            log_probs = logits.log_softmax(-1).masked_fill(~self.angle_valid[azimuth], 0.)
            elevation_soft = elevation_soft - (target_elevation[block] * log_probs).sum() / query_count
        return azimuth_soft, elevation_soft, usable

    def _grid_direction(self, azimuth, elevation):
        return torch.stack((self.angle_sine[azimuth], self.angle_sine[elevation],
                            self.angle_z[azimuth, elevation]), dim=-1)

    def _xyz_to_angle_bins(self, xyz, origin):
        delta = (xyz - origin).float()
        xy = F.normalize(delta, dim=-1)[..., :2]
        degrees = xy.clamp(-1., 1.).asin().rad2deg().round().long()
        angle_ids = degrees.clamp(-ANGLE_MAX_DEGREES, ANGLE_MAX_DEGREES) + ANGLE_MAX_DEGREES
        azimuth, elevation = angle_ids.unbind(-1)
        valid = (degrees.abs() <= ANGLE_MAX_DEGREES).all(-1) & self.angle_valid[azimuth, elevation]
        return azimuth, elevation, valid, delta[..., 2] < 0

    @torch.no_grad()
    def _gt_angle_candidates(self, r_bin, v_bin, mask, gt_ids, gt_xyz, origin):
        gt_mask = gt_ids < RD_TOTAL_CELLS
        gt_safe = gt_ids.masked_fill(~gt_mask, 0)
        gt_r, gt_v = gt_safe // RD_DOPPLER_BINS, gt_safe % RD_DOPPLER_BINS
        gt_az_all, gt_el_all, gt_grid_valid, gt_lower = self._xyz_to_angle_bins(gt_xyz, origin)
        gt_valid_all = gt_mask & gt_grid_valid & gt_lower
        dr = (r_bin[..., :, None] - gt_r[..., None, :]).abs()
        dv = (v_bin[..., :, None] - gt_v[..., None, :]).abs()
        eligible = (mask[..., :, None] & gt_valid_all[..., None, :]
                    & (dr <= ANGLE_LOSS_GT_RANGE_BINS) & (dv <= ANGLE_LOSS_GT_DOPPLER_BINS))
        score = (dr.square() + .5 * dv.square()).float().masked_fill(~eligible, torch.inf)
        k = min(ANGLE_LOSS_GT_CANDIDATES, gt_ids.shape[-1])
        best_score, idx = score.topk(k, dim=-1, largest=False)
        cand_valid = torch.isfinite(best_score)
        gt_az = gt_az_all.unsqueeze(-2).expand(*mask.shape, gt_ids.shape[-1]).gather(-1, idx)
        gt_el = gt_el_all.unsqueeze(-2).expand(*mask.shape, gt_ids.shape[-1]).gather(-1, idx)
        gt_az = gt_az.masked_fill(~cand_valid, ANGLE_MAX_DEGREES)
        gt_el = gt_el.masked_fill(~cand_valid, ANGLE_MAX_DEGREES)
        return gt_az, gt_el, cand_valid

    def _angle_candidates(self, features, azimuth_logits, origin, radius, mask, r_bin, v_bin,
                          gt_ids=None, gt_xyz=None):
        az_log_probs = azimuth_logits.log_softmax(-1)
        az_scores, az = az_log_probs.topk(ANGLE_PEAK_CANDIDATES, dim=-1)
        if gt_ids is not None and gt_xyz is not None and gt_ids.shape[-1] > 0:
            gt_az, gt_el, gt_valid = self._gt_angle_candidates(r_bin, v_bin, mask, gt_ids, gt_xyz, origin)
            all_az = torch.cat((az, gt_az), dim=-1)
            all_el_lp = self._elevation_logits(features.unsqueeze(-2), all_az).log_softmax(-1)
            model_el_lp, gt_el_lp = all_el_lp.split((ANGLE_PEAK_CANDIDATES, gt_az.shape[-1]), dim=-2)
            el_scores, el = model_el_lp.topk(ANGLE_LOSS_ELEVATION_CANDIDATES, dim=-1)
            model_az = az[..., None].expand_as(el).flatten(-2)
            model_el = el.flatten(-2)
            model_log_joint = (az_scores[..., None] + el_scores).flatten(-2)
            model_valid = mask[..., None] & self.angle_valid[model_az, model_el]
            gt_az_scores = az_log_probs.gather(-1, gt_az)
            gt_el_scores = gt_el_lp.gather(-1, gt_el[..., None]).squeeze(-1)
            gt_log_joint = gt_az_scores + gt_el_scores
            cand_az = torch.cat((model_az, gt_az), dim=-1)
            cand_el = torch.cat((model_el, gt_el), dim=-1)
            cand_log_joint = torch.cat((model_log_joint, gt_log_joint), dim=-1)
            cand_valid = torch.cat((model_valid, gt_valid), dim=-1)
            with torch.no_grad():
                pair_id = (cand_az * ANGLE_BINS + cand_el).masked_fill(~cand_valid, -1)
                same = (pair_id[..., :, None] == pair_id[..., None, :]) & cand_valid[..., :, None]
                cand_valid = cand_valid & ~same.tril(diagonal=-1).any(-1)
        else:
            model_el_lp = self._elevation_logits(features.unsqueeze(-2), az).log_softmax(-1)
            el_scores, el = model_el_lp.topk(ANGLE_LOSS_ELEVATION_CANDIDATES, dim=-1)
            cand_az = az[..., None].expand_as(el).flatten(-2)
            cand_el = el.flatten(-2)
            cand_log_joint = (az_scores[..., None] + el_scores).flatten(-2)
            cand_valid = mask[..., None] & self.angle_valid[cand_az, cand_el]
        safe_log_joint = cand_log_joint.masked_fill(~cand_valid, 0.)
        weights = safe_log_joint.exp().masked_fill(~cand_valid, 0.)
        directions = self._grid_direction(cand_az, cand_el)
        candidates = origin.unsqueeze(-2) + radius[..., None, None] * directions
        return candidates, weights, cand_valid

    def _part_probabilities(self, features, azimuth_logits, mask, origin, radius, joints, temperature=1.):
        """Integrate the full angle grid, evaluating conditional logits only over body rays.

        Every other ray is exactly the unmatched region. Its probability is recovered
        as one minus body mass, so neither angular tails nor empty parts disappear.
        """
        from .rd_angle_parts import _MATCH_RADIUS_M

        az_grid, el_grid = self.angle_valid.nonzero(as_tuple=True)
        directions = self._grid_direction(az_grid, el_grid)
        frame_shape = mask.shape[:-1]
        origins = origin.expand(*mask.shape, 3).reshape(-1, mask.shape[-1], 3)
        frames = zip(features.flatten(0, 1), azimuth_logits.flatten(0, 1), mask.flatten(0, 1),
                     radius.flatten(0, 1), origins, joints.flatten(0, 1))
        result = []
        for feat, az_logits, valid, ranges, radar, skeleton in frames:
            indices = valid.nonzero(as_tuple=True)[0]
            frame = az_logits.sum(-1, keepdim=True).expand(-1, len(PART_NAMES)) * 0.
            if not len(indices):
                result.append(frame)
                continue
            with torch.no_grad():
                unique_r, inverse = ranges[indices].unique(return_inverse=True)
                points = radar[0] + unique_r[:, None, None] * directions[None]
                low = skeleton.amin(0) - _MATCH_RADIUS_M
                high = skeleton.amax(0) + _MATCH_RADIUS_M
                inside = ((points >= low) & (points <= high)).all(-1)
                range_id, ray_id = inside.nonzero(as_tuple=True)
                labels = torch.full((len(unique_r), ANGLE_BINS, ANGLE_BINS), len(PART_NAMES) - 1,
                                    device=feat.device, dtype=torch.long)
                # Geometry is shared by all Doppler cells at the same range.
                for start in range(0, len(ray_id), 32768):
                    block = slice(start, start + 32768)
                    label = part_membership(points[range_id[block], ray_id[block]][None], skeleton[None]).argmax(-1)[0]
                    labels[range_id[block], az_grid[ray_id[block]], el_grid[ray_id[block]]] = label
                body_az = (labels != len(PART_NAMES) - 1).any(-1)
                query_id, az_id = body_az[inverse].nonzero(as_tuple=True)
            body = az_logits[indices].sum(-1, keepdim=True).expand(-1, len(PART_NAMES) - 1) * 0.
            az_probs = (az_logits[indices] / temperature).softmax(-1)
            for start in range(0, len(query_id), 1024):
                block = slice(start, start + 1024)
                q, a = query_id[block], az_id[block]
                elev = (self._elevation_logits(feat[indices[q]], a) / temperature).softmax(-1)
                joint = elev * az_probs[q, a, None]
                part = joint.new_zeros((len(q), len(PART_NAMES))).scatter_add_(1, labels[inverse[q], a], joint)
                body = body.index_add(0, q, part[:, :-1])
            complete = torch.cat((body, (1. - body.sum(-1, keepdim=True)).clamp_min(0.)), dim=-1)
            result.append(frame.index_copy(0, indices, complete))
        return torch.stack(result).reshape(*frame_shape, mask.shape[-1], len(PART_NAMES))

    def _discrete_angles(self, features, mask, origin, radius, velocity, r_bin, v_bin, target_xyz, target_mask,
                         sample_angles, generator, angle_temperature=1.0, return_angle_candidates=False,
                         gt_ids=None, gt_xyz=None, part_joints=None, return_part_probabilities=False,
                         part_balanced_ce=False, part_angle_temperature=1., part_frame_mask=None,
                         unmatched_soft_weight=0., unmatched_soft_sigma=(1.5, 1.5),
                         unmatched_soft_min_mass=.05):
        if (not isfinite(angle_temperature) or angle_temperature <= 0
                or not isfinite(part_angle_temperature) or part_angle_temperature <= 0):
            raise ValueError('angle_temperature must be finite and positive')
        azimuth_logits = self.azimuth_head(features).float()
        if target_xyz is not None:
            target_mask = mask & target_mask if target_mask is not None else mask
            azimuth, elevation, valid, _ = self._xyz_to_angle_bins(target_xyz, origin)
            if (target_mask & ~valid).any():
                raise ValueError('Measured direction falls outside the radar angle grid')
            elevation_logits = self._elevation_logits(features, azimuth)
            count = target_mask.sum().clamp_min(1)
            az_errors = F.cross_entropy(azimuth_logits.flatten(0, -2),
                                       azimuth.masked_fill(~target_mask, -100).flatten(), reduction='none').reshape_as(mask)
            el_errors = F.cross_entropy(elevation_logits.flatten(0, -2),
                                       elevation.masked_fill(~target_mask, -100).flatten(), reduction='none').reshape_as(mask)
            azimuth_ce, elevation_ce = az_errors.sum() / count, el_errors.sum() / count
            if part_balanced_ce:
                labels = part_membership(target_xyz, part_joints).argmax(-1)
                azimuth_ce = balanced_part_mean(az_errors, target_mask, labels, part_frame_mask)
                elevation_ce = balanced_part_mean(el_errors, target_mask, labels, part_frame_mask)
            result = dict(mask=mask, losses=dict(loss=azimuth_ce + elevation_ce, azimuth_ce=azimuth_ce,
                                                elevation_ce=elevation_ce))
            if unmatched_soft_weight > 0:
                soft = self._unmatched_soft_losses(
                    azimuth_logits, features, mask, target_mask, r_bin, v_bin, origin, gt_ids, gt_xyz,
                    unmatched_soft_sigma, unmatched_soft_min_mass)
                if soft is not None:
                    azimuth_soft, elevation_soft, usable = soft
                    result['losses']['unmatched_soft_az_ce'] = azimuth_soft
                    result['losses']['unmatched_soft_el_ce'] = elevation_soft
                    result['losses']['loss'] = (result['losses']['loss']
                                                + unmatched_soft_weight * (azimuth_soft + elevation_soft))
                    result['unmatched_soft_cells'] = int(usable.sum())
            if return_angle_candidates:
                (result['angle_candidates'], result['angle_weights'],
                 result['angle_candidate_mask']) = self._angle_candidates(
                    features, azimuth_logits, origin, radius, mask, r_bin, v_bin,
                    gt_ids=gt_ids, gt_xyz=gt_xyz)
            if return_part_probabilities:
                result['part_probabilities'] = self._part_probabilities(
                    features, azimuth_logits, mask, origin, radius, part_joints, part_angle_temperature)
            return result

        if sample_angles:
            azimuth = _sample_angle_bins(azimuth_logits, generator, angle_temperature)
            elevation = _sample_angle_bins(self._elevation_logits(features, azimuth), generator, angle_temperature)
        else:
            scores, candidates = azimuth_logits.log_softmax(-1).topk(ANGLE_PEAK_CANDIDATES, dim=-1)
            conditional = self._elevation_logits(features.unsqueeze(-2), candidates)
            elevation_score, elevations = conditional.log_softmax(-1).max(-1)
            best = (scores + elevation_score).argmax(-1, keepdim=True)
            azimuth = candidates.gather(-1, best).squeeze(-1)
            elevation = elevations.gather(-1, best).squeeze(-1)
        direction = self._grid_direction(azimuth, elevation)
        xyz = origin + radius[..., None] * direction
        return dict(xyz=xyz, velocity=velocity, direction=direction, mask=mask)


def _sample_angle_bins(logits, generator, temperature=1.0):
    probs = (logits / float(temperature)).flatten(0, -2).softmax(-1)
    return torch.multinomial(probs, 1, generator=generator).reshape(logits.shape[:-1])


RadarRDAngleCVAE = RadarRDAngleModel
