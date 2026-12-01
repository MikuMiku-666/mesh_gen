"""Additive fixed-512 D2M evaluation using the published mmWaveFlow metrics."""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .data import MODEL_CONDITION_KEYS
from .evaluation_protocol import condition_seed
from .metrics import batched_squared_chamfer
from .train import make_generator


def sample_512(points, seed):
    """Match mmBody_DataLoader.pad_data, using a local MT19937 RNG."""
    points = np.asarray(points, dtype=np.float32)
    if len(points) == 0:
        return None
    rng = np.random.RandomState(seed % 2**32)
    if len(points) > 512:
        indices = rng.choice(len(points), size=512, replace=False)
    else:
        repeat, residue = divmod(512, len(points))
        indices = np.concatenate([np.arange(len(points)) for _ in range(repeat)]
                                 + [rng.choice(len(points), size=residue, replace=False)])
    return points[indices]


def published_metrics(reference, generated, emd=None):
    """Published D2M CD and EMD/N on BNC tensors in meters."""
    distances = torch.cdist(reference, generated).square()
    reference_valid = reference.abs().sum(-1) > 0
    forward = distances.amin(2)
    cd = (forward[reference_valid].mean() + distances.amin(1).mean())
    result = dict(cd_l2_m2=float(cd.item()) if reference_valid.any() else None,
                  emd_m2=None)
    if emd is not None:
        result['emd_m2'] = float((emd(reference, generated, False) / reference.shape[1]).mean().item())
    if any(value is not None and not np.isfinite(value) for value in result.values()):
        raise ValueError('Nonfinite mmWaveFlow comparison metric')
    return result


class Fixed512Comparison:
    def __init__(self, device, *, seed, require_emd=False, emd_repo=None):
        self.device, self.seed = device, seed
        self.rows = []
        self.emd = None
        self.emd_source = None
        self.emd_error = None
        if emd_repo is not None:
            sys.path.insert(0, str(Path(emd_repo).resolve()))
        if device.type != 'cuda':
            self.emd_error = 'The official PyTorchEMD extension requires a CUDA-compatible device'
        else:
            for module_name in ('PyTorchEMD.emd', 'emd'):
                try:
                    module = importlib.import_module(module_name)
                    self.emd = module.earth_mover_distance
                    path = Path(module.__file__)
                    self.emd_source = dict(module=module_name, file=str(path),
                                           sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                    break
                except (ImportError, OSError, AttributeError, RuntimeError) as error:
                    self.emd_error = str(error)
        if require_emd and self.emd is None:
            raise RuntimeError('Official mmWaveFlow PyTorchEMD backend unavailable: '
                               + str(self.emd_error))

    def _score(self, reference, generated, center):
        if generated is None:
            return dict(cd_l2_m2=None, emd_m2=None)
        return self.score_centered(reference - center, generated - center)

    def score_centered(self, reference, generated):
        ref = torch.from_numpy(reference).unsqueeze(0).to(self.device)
        gen = torch.from_numpy(generated).unsqueeze(0).to(self.device)
        if self.emd is not None:
            with torch.cuda.device(self.device):
                return published_metrics(ref, gen, self.emd)
        return published_metrics(ref, gen)

    @torch.no_grad()
    def add(self, model, batch, i, *, generated_world, reference_world, scale, steps, sample_id,
            fixed_world=None, native_cd=None):
        identity = f'{batch["sequence"][i]}:{int(batch["frame_index"][i])}'
        reference = sample_512(reference_world, condition_seed(self.seed, 'reference512:' + identity, 0))
        native = sample_512(generated_world, condition_seed(self.seed, 'resampled512:' + identity, sample_id))
        row = dict(condition_id=identity, sample_id=sample_id,
                   reference_point_count=len(reference_world), native_point_count=len(generated_world),
                   reference_digest=hashlib.sha256(np.asarray(reference_world).tobytes()).hexdigest())
        row['native_full'] = dict(cd_l2_m2=None, emd_m2=None)
        if native_cd is not None:
            row['native_full']['cd_l2_m2'] = native_cd
        elif len(generated_world) and len(reference_world):
            gen = torch.as_tensor(generated_world, dtype=torch.float32, device=self.device)[None]
            ref = torch.as_tensor(reference_world, dtype=torch.float32, device=self.device)[None]
            value = batched_squared_chamfer(gen, ref, torch.ones(gen.shape[:2], device=self.device, dtype=torch.bool),
                                            torch.ones(ref.shape[:2], device=self.device, dtype=torch.bool))
            if not bool(torch.isfinite(value).all()):
                raise ValueError('Nonfinite full-point comparison CD')
            row['native_full']['cd_l2_m2'] = float(value.item())
        if reference is None:
            row.update(status='empty_reference', resampled_native=dict(cd_l2_m2=None, emd_m2=None),
                       fixed512_generation=dict(cd_l2_m2=None, emd_m2=None))
            self.rows.append(row)
            return
        # Express both predictions and GT in the same sampled-GT-centered frame.
        # Applying a common translation retains prediction position errors.
        center = reference.mean(0)
        row['resampled_native'] = self._score(reference, native, center)
        if fixed_world is None:
            generator = make_generator(self.device, condition_seed(self.seed, 'fixed512:' + identity, sample_id))
            geometry = {k: batch[k][i:i+1] for k in MODEL_CONDITION_KEYS if k in batch}
            result = model.sample(batch['features'][i:i+1], counts=torch.full(
                (1,), 512, device=self.device, dtype=torch.long), steps=steps, generator=generator, **geometry)
            points = result['points'][0][result['mask'][0]]
            if len(points) != 512 or int(result['counts'][0]) != 512:
                raise ValueError('Fixed-512 comparison generation returned a different point count')
            origin = batch['center'][i].detach().cpu().numpy()
            fixed_world = points.detach().cpu().numpy() * scale + origin
        row.update(status='ok' if native is not None else 'empty_native_generation',
                   fixed512_generation=self._score(reference, fixed_world, center))
        self.rows.append(row)

    @torch.no_grad()
    def add_batch(self, model, batch, native_result, *, scale, steps, sample_id, native_cd):
        """Reuse native samples and generate the fixed-count comparison in one batch."""
        features = batch['features']
        noise = []
        for i, sequence in enumerate(batch['sequence']):
            identity = f'{sequence}:{int(batch["frame_index"][i])}'
            generator = make_generator(self.device, condition_seed(self.seed, 'fixed512:' + identity, sample_id))
            noise.append(torch.randn((512, 3), device=generator.device,
                                     dtype=features.dtype, generator=generator).to(self.device))
        geometry = {k: batch[k] for k in MODEL_CONDITION_KEYS if k in batch}
        fixed = model.sample(features, counts=torch.full((len(features),), 512,
                             device=self.device, dtype=torch.long), initial_noise=torch.stack(noise),
                             steps=steps, **geometry)
        if not bool((fixed['counts'] == 512).all()) or not bool((fixed['mask'].sum(1) == 512).all()):
            raise ValueError('Fixed-512 comparison generation returned a different point count')
        for i in range(len(features)):
            origin = batch['center'][i].detach().cpu().numpy()
            reference = batch['points'][i][batch['mask'][i]].detach().cpu().numpy() * scale + origin
            generated = native_result['points'][i][native_result['mask'][i]].detach().cpu().numpy() * scale + origin
            fixed_world = fixed['points'][i][fixed['mask'][i]].detach().cpu().numpy() * scale + origin
            self.add(model, batch, i, generated_world=generated, reference_world=reference,
                     scale=scale, steps=steps, sample_id=sample_id, fixed_world=fixed_world,
                     native_cd=native_cd[i] if len(reference) and len(generated) else None)

    def report(self, index, *, split, steps, selected_conditions, cohort_seed):
        results = {}
        for mode in ('native_full', 'resampled_native', 'fixed512_generation'):
            metrics = {}
            for key in ('cd_l2_m2', 'emd_m2'):
                values = [r[mode][key] for r in self.rows if r[mode][key] is not None]
                metrics[key] = dict(mean=float(np.mean(values)) if values else None,
                                    scored_samples=len(values), skipped_samples=len(self.rows) - len(values))
            results[mode] = metrics
        published_batch_means = {}
        for mode in ('resampled_native', 'fixed512_generation'):
            metrics = {}
            for key in ('cd_l2_m2', 'emd_m2'):
                means = []
                complete = True
                for sample_id in sorted({r['sample_id'] for r in self.rows}):
                    draw = [r[mode][key] for r in self.rows if r['sample_id'] == sample_id]
                    for start in range(0, len(draw), 256):
                        block = draw[start:start + 256]
                        if any(value is None for value in block):
                            complete = False
                        else:
                            means.append(float(np.mean(block)))
                metrics[key] = float(np.mean(means)) if means and complete else None
            published_batch_means[mode] = metrics
        deltas = {}
        for mode in ('resampled_native', 'fixed512_generation'):
            values = [r[mode]['cd_l2_m2'] - r['native_full']['cd_l2_m2'] for r in self.rows
                      if r[mode]['cd_l2_m2'] is not None and r['native_full']['cd_l2_m2'] is not None]
            deltas[mode] = dict(cd_l2_m2_change=float(np.mean(values)) if values else None,
                                paired_samples=len(values))
        protocol = dict(version='mmwaveflow_public_d2m_fixed512_v1', split=split,
                        sampling_steps=steps, seed=self.seed, cohort_seed=cohort_seed,
                        sampling='uniform without replacement above 512; repeat existing points below 512',
                        coordinates='meters; subtract the sampled GT centroid from both clouds; preserve prediction offset',
                        cd='mean squared GT-to-generated NN over nonzero GT rows + mean squared generated-to-GT NN',
                        emd='official PyTorchEMD approximate squared transport cost / 512',
                        units=dict(cd_l2_m2='m^2', emd_m2='m^2'),
                        emd_backend=self.emd_source,
                        voxel_downsample=False,
                        aggregation='frame means plus unweighted batch means using the released test batch size 256',
                        condition_references=[dict(condition_id=r['condition_id'], reference_digest=r['reference_digest'])
                                              for r in self.rows if r['sample_id'] == 0])
        return dict(protocol=protocol,
                    protocol_fingerprint=hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest(),
                    strict_cd_and_emd_available=self.emd is not None,
                    emd_unavailable_reason=self.emd_error if self.emd is None else None,
                    publication_protocol_fully_matched=False,
                    comparison_limits=[
                        'SMPL temporal conditioning differs from the published single-frame depth input',
                        '15-frame context excludes sequence endpoints',
                        'Common-frame adaptation retains absolute position error; published inputs are separately centered',
                        'Per-condition fixed seeds replace the released global NumPy RNG'],
                    dataset_split_protocol=index.get('split_manifest', {}).get('split_protocol'),
                    official_sequence_split_match=(index.get('split_manifest', {}).get('split_protocol')
                                                   == 'mmwaveflow_mmbody_published_split_v1'),
                    requested_conditions=selected_conditions,
                    scored_conditions=len({r['condition_id'] for r in self.rows}),
                    generated_samples=len(self.rows), metrics=results, paired_deltas_from_native=deltas,
                    published_batch256_means=published_batch_means,
                    condition_samples=self.rows,
                    scope='Additional final-evaluation diagnostics on the same selected conditions; standalone CD and EMD parity with the public implementation')
