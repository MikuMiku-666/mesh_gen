"""Generate world-coordinate radar point clouds from one prepared condition NPZ."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
from radar_diffusion.data import standardize_geometry, relative_to_world

from radar_diffusion.train import load_model_checkpoint, make_generator, resolve_device


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Sample radar points for an SMPL condition")
    parser.add_argument("--checkpoint", required=True, help="Trusted local checkpoint")
    velocity_mode = parser.add_mutually_exclusive_group()
    velocity_mode.add_argument("--velocity-checkpoint", help="Optional measured-V branch trained with this XYZ checkpoint")
    velocity_mode.add_argument('--geometric-velocity', action='store_true',
                               help='Assign nearest surface-anchor V without training or a distance cutoff')
    parser.add_argument('--geometric-velocity-positive', choices=('away', 'toward'), default='away')
    parser.add_argument('--geometric-csv-units-per-mps', type=float, default=1.)
    parser.add_argument("--condition", required=True,
                        help="NPZ exported by prepare, with raw_features[W,F] and center[3]")
    parser.add_argument("--output", required=True, help="Output NPZ path")
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--count", type=int,
                        help="Optional forced point count for diagnosis; otherwise learned count")
    return parser.parse_args(argv)


def _read_condition(path: str | Path, window: int, feature_dim: int):
    with np.load(path, allow_pickle=False) as data:
        if "raw_features" not in data.files or "center" not in data.files:
            raise ValueError("Condition NPZ must contain raw_features and center")
        raw = np.asarray(data["raw_features"], dtype=np.float32)
        center = np.asarray(data["center"], dtype=np.float32)
        feature_version = None
        if "feature_version" in data.files:
            feature_version = data["feature_version"].item()
            if isinstance(feature_version, bytes):
                feature_version = feature_version.decode("utf-8")
            feature_version = str(feature_version)
        radar_position = (np.asarray(data["radar_position_m"], dtype=np.float64)
                          if "radar_position_m" in data.files else None)
    if raw.shape != (window, feature_dim):
        raise ValueError(f"raw_features must have shape ({window}, {feature_dim}); got {raw.shape}")
    if center.shape != (3,):
        raise ValueError(f"center must have shape (3,); got {center.shape}")
    if not np.isfinite(raw).all() or not np.isfinite(center).all():
        raise ValueError("Condition contains nonfinite values")
    if radar_position is not None and (radar_position.shape != (3,) or not np.isfinite(radar_position).all()):
        raise ValueError("Condition radar_position_m must be a finite three-vector")
    return raw, center, feature_version, radar_position


def _save_npz_atomic(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.samples < 1 or args.steps < 1 or (args.count is not None and args.count < 0):
        raise ValueError("samples and steps must be positive; count must be nonnegative")
    if args.geometric_velocity and (not np.isfinite(args.geometric_csv_units_per_mps)
                                   or args.geometric_csv_units_per_mps <= 0):
        raise ValueError('geometric-csv-units-per-mps must be finite and positive')
    device = resolve_device(args.device)
    model, checkpoint, normalization = load_model_checkpoint(args.checkpoint, device)
    config = model.config
    if getattr(config, 'architecture', None) == 'radar_temporal_v5':
        raise ValueError('V5 requires python -m radar_diffusion.sample_v5 with consecutive conditions')
    if args.count is not None and args.count > int(config.max_points):
        raise ValueError(f"Forced count {args.count} exceeds checkpoint cap {config.max_points}")
    raw, center, feature_version, radar_position = _read_condition(
        args.condition, int(config.window), int(config.feature_dim))
    checkpoint_feature_version = checkpoint.get("feature_version")
    checkpoint_radar_position = checkpoint.get("radar_position_m")
    if not checkpoint_feature_version or checkpoint_radar_position is None:
        raise ValueError("Checkpoint is missing feature_version or radar_position_m provenance")
    if feature_version is None:
        raise ValueError("Condition NPZ must include feature_version from prepare export")
    if feature_version != checkpoint_feature_version:
        raise ValueError("Condition feature_version does not match the checkpoint")
    if radar_position is None:
        raise ValueError("Condition NPZ must include radar_position_m from prepare export")
    saved_radar_position = np.asarray(checkpoint_radar_position, dtype=np.float64)
    if (saved_radar_position.shape != (3,) or not np.isfinite(saved_radar_position).all()
            or not np.allclose(radar_position, saved_radar_position, rtol=0, atol=1e-6)):
        raise ValueError("Condition radar_position_m does not match the checkpoint")
    mean = np.asarray(normalization["feature_mean"], dtype=np.float32)
    scale = np.asarray(normalization["feature_scale"], dtype=np.float32)
    normalized = (raw - mean[None, :]) / scale[None, :]
    if not np.isfinite(normalized).all():
        raise ValueError("Normalized condition contains nonfinite values")
    features = torch.from_numpy(np.repeat(normalized[None, :, :], args.samples, axis=0).copy()).to(device)
    geometry_kwargs = {}
    if getattr(config, 'architecture', None) in ('radar_geometry_v2', 'radar_density_v3', 'radar_visibility_v4'):
        expected_geo = checkpoint.get('geometry') or {}
        with np.load(args.condition, allow_pickle=False) as condition:
            for field,key in [('raw_joint_features','joint_features'),
                              ('raw_surface_features','surface_features')]:
                if field not in condition:
                    raise ValueError('v2 sampling requires a geometry condition exported with --smpl-model')
                values = standardize_geometry(condition[field], normalization)
                geometry_kwargs[key] = torch.from_numpy(np.repeat(values[None], args.samples, axis=0)).to(device)
            if ('body_model_sha256' not in condition
                    or str(condition['body_model_sha256']) != expected_geo.get('asset_sha256')):
                raise ValueError('Condition SMPL asset differs from geometry cache/checkpoint')
            direction = np.asarray(condition['radar_direction'], np.float64)
            direction = direction/max(np.linalg.norm(direction), 1e-12)
            if not np.allclose(direction, expected_geo['radar_direction'], atol=1e-6):
                raise ValueError('Condition radar direction differs from checkpoint')
    if getattr(config, 'architecture', None) == 'radar_visibility_v4':
        expected = checkpoint.get('physics')
        if not expected:
            raise ValueError('V4 checkpoint missing physics provenance')
        with np.load(args.condition, allow_pickle=False) as condition:
            if ('physics_provenance_json' not in condition
                    or json.loads(str(condition['physics_provenance_json'])) != expected):
                raise ValueError('Condition physics provenance differs from checkpoint')
            pn = expected['normalization']
            for prefix in ('region', 'global'):
                key = 'raw_physics_'+prefix+'_features'
                if key not in condition:
                    raise ValueError('V4 condition requires independent physical evidence')
                values = (condition[key] - np.asarray(pn[prefix+'_mean'], np.float32)) / np.asarray(pn[prefix+'_scale'], np.float32)
                geometry_kwargs['physics_'+prefix+'_features'] = torch.from_numpy(
                    np.repeat(values.astype(np.float32)[None], args.samples, axis=0)).to(device)
    forced_counts = None
    if args.count is not None:
        forced_counts = torch.full((args.samples,), args.count, dtype=torch.long, device=device)
    generator = make_generator(device, args.seed)
    model.eval()
    with torch.no_grad():
        result = model.sample(features, counts=forced_counts, steps=args.steps, generator=generator,
                              **geometry_kwargs)
        local_diagnostics = ({key: value.cpu().numpy() for key, value in
                              model.local_statistics(features, **geometry_kwargs).items()}
                             if getattr(config, 'architecture', None) in ('radar_density_v3', 'radar_visibility_v4') else {})
    try:
        counts = result["counts"].detach().long().cpu().numpy()
        points = result["points"].detach().float().cpu().numpy()
        mask = result["mask"].detach().bool().cpu().numpy()
    except (KeyError, AttributeError, TypeError) as exc:
        raise ValueError("model.sample must return counts, points, and mask tensors") from exc
    if counts.shape != (args.samples,) or points.ndim != 3 or points.shape[0] != args.samples:
        raise ValueError("model.sample returned arrays with unexpected batch dimensions")
    if points.shape[-1] != 3 or mask.shape != points.shape[:2]:
        raise ValueError("model.sample returned incompatible points/mask shapes")
    if np.any(counts < 0) or np.any(counts > int(config.max_points)):
        raise ValueError("model.sample returned counts outside the configured point cap")
    if not np.array_equal(mask.sum(axis=1), counts):
        raise ValueError("model.sample mask cardinalities do not match returned counts")
    if not np.isfinite(points[mask]).all():
        raise ValueError("model.sample returned nonfinite generated points")
    points_world = np.zeros_like(points, dtype=np.float32)
    points_world[mask] = relative_to_world(points, center, float(normalization['xyz_scale']))[mask]
    metadata = {
        "checkpoint": Path(args.checkpoint).name,
        "checkpoint_step": int(checkpoint.get("step", 0)),
        "condition": Path(args.condition).name,
        "samples": args.samples,
        "steps": args.steps,
        "seed": args.seed,
        "manual_count": args.count is not None,
        "forced_count": args.count,
        "count_mode": "user_forced" if args.count is not None else "model_predicted",
        "coordinate_space": "world; generated normalized-relative points scaled by normalization.xyz_scale and translated by center",
        "center": center.astype(float).tolist(),
        "xyz_scale": float(normalization["xyz_scale"]),
        "feature_version": feature_version,
        "radar_position_m": radar_position.astype(float).tolist(),
        "model_config": {key: (value if isinstance(value,bool) else int(value) if isinstance(value, (int, np.integer)) else value)
                         for key, value in vars(config).items()},
        "training_partial": bool(checkpoint.get("partial", False)),
        "alignment_status": checkpoint.get("alignment_status", "unknown"),
        'geometry': checkpoint.get('geometry'),
        'smpl_reference_unchanged': True,
    }
    velocity_arrays = {}
    if args.geometric_velocity:
        from radar_diffusion.geometric_velocity import surface_radial_velocity
        if 'surface_features' not in geometry_kwargs:
            raise ValueError('Geometric velocity requires a 22D surface-velocity condition')
        surface = geometry_kwargs['surface_features'].detach().cpu().numpy()
        velocity = np.zeros(mask.shape, np.float32)
        valid = np.zeros(mask.shape, bool)
        distance = np.full(mask.shape, np.nan, np.float32)
        anchors = np.full(mask.shape, -1, np.int64)
        for i in range(args.samples):
            predicted = surface_radial_velocity(points[i, mask[i]], surface[i], normalization['xyz_scale'],
                positive_direction=args.geometric_velocity_positive,
                csv_units_per_mps=args.geometric_csv_units_per_mps)
            velocity[i, mask[i]] = predicted['velocity']
            valid[i, mask[i]] = predicted['valid']
            distance[i, mask[i]] = predicted['nearest_distance_m']
            anchors[i, mask[i]] = predicted['nearest_anchor']
        velocity_arrays = dict(velocity=velocity, velocity_valid=valid,
            velocity_nearest_distance_m=distance, velocity_nearest_anchor=anchors,
            points_xyzv=np.concatenate((points_world, velocity[..., None]), axis=-1))
        metadata['velocity'] = dict(method='nearest_surface_anchor_geometric', max_distance_m=None,
            positive_direction=args.geometric_velocity_positive, csv_units_per_mps=args.geometric_csv_units_per_mps,
            source='22D cached/exported SMPL triangle-center velocities; no learned velocity weights',
            units='CSV units configured by geometric-csv-units-per-mps',
            missing='NaN with velocity_valid=false for degenerate sight lines; padded rows are zero')
    if args.velocity_checkpoint:
        from radar_diffusion.velocity import load_velocity_branch
        branch, velocity_payload = load_velocity_branch(args.velocity_checkpoint, args.checkpoint, device)
        with torch.no_grad():
            condition = model._prepare_condition(features, **geometry_kwargs)
            params = branch(result['points'], condition, geometry_kwargs['surface_features'])
            velocity = branch.sample(params, result['mask'], make_generator(device, args.seed + 1000003))
        velocity_values = velocity.cpu().numpy()
        if not np.isfinite(velocity_values[mask]).all():
            raise ValueError('Nonfinite sampled velocity')
        velocity_arrays = dict(velocity=velocity_values,
            points_xyzv=np.concatenate((points_world, velocity_values[..., None]), axis=-1),
            velocity_mean=np.where(mask, branch.mean(params).detach().cpu().numpy(), 0.))
        metadata['velocity'] = dict(checkpoint=Path(args.velocity_checkpoint).name,
            config=velocity_payload['velocity_config'], units='CSV V units; velocity_scale supplied at training',
            sampling='independent Gaussian mixture per point, conditioned on XYZ and SMPL',
            training_partial=velocity_payload['partial'])
    output = Path(args.output)
    _save_npz_atomic(output, counts=counts.astype(np.int64),
                     points=points_world, mask=mask.astype(bool),
                     center=center.astype(np.float32),
                     **local_diagnostics,
                     **velocity_arrays,
                     metadata=np.asarray(json.dumps(metadata, sort_keys=True)))
    print(json.dumps({"output": str(output), "counts": counts.tolist(),
                      "count_mode": metadata["count_mode"], "samples": args.samples},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
