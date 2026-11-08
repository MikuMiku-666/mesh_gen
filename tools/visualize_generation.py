"""Visualize checkpoint samples beside a held-out cached radar point cloud.

Generated and reference points stay in their absolute world-coordinate frame.
No centering, ICP, or other alignment is applied.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

# Keep direct invocation (``python tools/visualize_generation.py``) working as
# well as module invocation from the repository root.
_REPOSITORY_ROOT = str(Path(__file__).resolve().parents[1])
if _REPOSITORY_ROOT not in sys.path:
    sys.path.insert(0, _REPOSITORY_ROOT)

from radar_diffusion.data import RadarFrameDataset, collate_frames, relative_to_world
from radar_diffusion.metrics import evaluate_cloud_pair, summarize_metric_rows
from radar_diffusion.train import (
    _to_device,
    load_model_checkpoint,
    make_generator,
    model_geometry_kwargs,
    resolve_device,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare generated radar points with one held-out cache frame"
    )
    parser.add_argument("--cache", required=True, help="Prepared local cache directory")
    parser.add_argument("--checkpoint", required=True, help="Trusted local model checkpoint")
    parser.add_argument("--output-dir", required=True, help="Directory for comparison artifacts")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--sequence", help="Optional exact sequence name from the selected split")
    parser.add_argument(
        "--frame-index", type=int,
        help="Accepted center frame index; requires --sequence when names are ambiguous",
    )
    parser.add_argument("--samples", type=int, default=4, help="Independent generated samples")
    parser.add_argument("--steps", type=int, default=50, help="DDIM sampling steps")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="auto")
    return parser.parse_args(argv)


def _normalization_matches(left: dict[str, Any], right: dict[str, Any]) -> bool:
    try:
        return (
            np.allclose(left["feature_mean"], right["feature_mean"], rtol=0, atol=1e-7)
            and np.allclose(left["feature_scale"], right["feature_scale"], rtol=0, atol=1e-7)
            and np.isclose(float(left["xyz_scale"]), float(right["xyz_scale"]), rtol=0, atol=1e-7)
        )
    except (KeyError, TypeError, ValueError):
        return False


def _accepted_indices(
    dataset: RadarFrameDataset,
    sequence: str | None,
    frame_index: int | None,
    seed: int,
) -> tuple[int, str, int]:
    if frame_index is not None and sequence is None:
        raise ValueError("--frame-index requires --sequence so the accepted frame is unambiguous")
    if sequence is None:
        if not len(dataset):
            raise ValueError("Selected split contains no accepted frames")
        dataset_index = int(np.random.default_rng(seed).integers(0, len(dataset)))
        item = dataset[dataset_index]
        return dataset_index, str(item["sequence"]), int(item["frame_index"])

    if sequence not in dataset.names:
        raise ValueError(f"Sequence {sequence!r} is not present in the selected split")
    sequence_id = dataset.names.index(sequence)
    start = dataset.cumulative[sequence_id - 1] if sequence_id else 0
    end = dataset.cumulative[sequence_id]
    if start == end:
        raise ValueError(f"Sequence {sequence!r} has no accepted frames in the selected split")

    # Dataset samples correspond exactly to the accepted center list. Consult
    # that sequence's cached indices so a requested frame cannot silently land
    # on a neighboring center.
    data = dataset._load(sequence)
    accepted_frame_indices = np.asarray(data["frame_indices"])[np.asarray(data["centers"], dtype=np.int64)]
    local_indices = np.arange(end - start, dtype=np.int64)
    if frame_index is not None:
        matches = local_indices[accepted_frame_indices == frame_index]
        if not len(matches):
            raise ValueError(
                f"Frame {frame_index} is not an accepted center for sequence {sequence!r}"
            )
        local_index = int(matches[0])
    else:
        local_index = int(np.random.default_rng(seed).integers(0, end - start))
    return start + local_index, sequence, int(accepted_frame_indices[local_index])


def _validate_checkpoint_cache(
    model: torch.nn.Module,
    checkpoint: dict[str, Any],
    normalization: dict[str, Any],
    index: dict[str, Any],
) -> tuple[float, np.ndarray, np.ndarray, bool]:
    if int(index.get("feature_dim", -1)) != int(model.config.feature_dim):
        raise ValueError("Checkpoint feature dimension does not match cache")
    if int(index.get("window", -1)) != int(model.config.window):
        raise ValueError("Checkpoint condition window does not match cache")
    if not _normalization_matches(normalization, index.get("normalization", {})):
        raise ValueError("Checkpoint and cache use different feature/XYZ normalization")
    if (
        checkpoint.get("feature_version") is not None
        and checkpoint["feature_version"] != index.get("feature_version")
    ):
        raise ValueError("Checkpoint and cache use different feature versions")

    if checkpoint.get('physics') != index.get('physics'):
        raise ValueError('Checkpoint and cache physics provenance/normalization differ')
    checkpoint_radar = checkpoint.get("radar_position_m")
    cache_radar = index.get("radar_position_m")
    if checkpoint_radar is not None and cache_radar is not None:
        if not np.allclose(checkpoint_radar, cache_radar, rtol=0, atol=1e-6):
            raise ValueError("Checkpoint and cache use different radar positions")
    radar = np.asarray(
        cache_radar if cache_radar is not None
        else checkpoint_radar if checkpoint_radar is not None
        else [0.0, 0.0, 2.1],
        dtype=np.float64,
    )
    if radar.shape != (3,) or not np.isfinite(radar).all():
        raise ValueError("Radar position must be a finite world-coordinate three-vector")
    direction = np.asarray(
        (index.get("geometry") or {}).get(
            "radar_direction", index.get("radar_direction", [0.0, 0.0, -1.0])
        ),
        dtype=np.float64,
    )
    if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) <= 0:
        raise ValueError("Radar direction must be a finite nonzero three-vector")
    direction /= np.linalg.norm(direction)

    is_v2 = getattr(model.config, "architecture", None) in ("radar_geometry_v2", "radar_density_v3", "radar_visibility_v4")
    cache_geometry = index.get("geometry")
    checkpoint_geometry = checkpoint.get("geometry")
    if is_v2:
        if not isinstance(cache_geometry, dict):
            raise ValueError("A v2 checkpoint requires a geometry-v2 cache")
        if not isinstance(checkpoint_geometry, dict):
            raise ValueError("V2 checkpoint is missing geometry provenance")
        for key in ("version", "asset_sha256", "joint_dim", "surface_dim", "surface_points"):
            if checkpoint_geometry.get(key) != cache_geometry.get(key):
                raise ValueError(f"Checkpoint and cache geometry differ in {key}")
        if int(cache_geometry.get("joint_dim", -1)) != int(model.config.joint_dim):
            raise ValueError("Checkpoint joint dimension does not match cache geometry")
        if int(cache_geometry.get("surface_dim", -1)) != int(model.config.surface_dim):
            raise ValueError("Checkpoint surface dimension does not match cache geometry")
        if int(cache_geometry.get("surface_points", -1)) != int(model.config.surface_points):
            raise ValueError("Checkpoint surface point count does not match cache geometry")
        cache_direction = np.asarray(cache_geometry.get("radar_direction", direction), dtype=np.float64)
        cache_direction /= max(float(np.linalg.norm(cache_direction)), 1e-12)
        checkpoint_direction = np.asarray(
            checkpoint_geometry.get("radar_direction", cache_direction), dtype=np.float64
        )
        checkpoint_direction /= max(float(np.linalg.norm(checkpoint_direction)), 1e-12)
        if not np.allclose(cache_direction, checkpoint_direction, rtol=0, atol=1e-6):
            raise ValueError("Checkpoint and cache use different radar directions")

    return float(normalization["xyz_scale"]), radar, direction, is_v2


def _plot_comparison(
    output_path: Path,
    generated_world: np.ndarray,
    generated_mask: np.ndarray,
    generated_counts: np.ndarray,
    seeds: list[int],
    real_world: np.ndarray,
    surface_world: np.ndarray,
    th_world: np.ndarray,
    radar_world: np.ndarray,
    condition_title: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    coordinate_sets = [real_world, surface_world, th_world[None, :], radar_world[None, :]]
    coordinate_sets.extend(generated_world[i, generated_mask[i]] for i in range(len(seeds)))
    nonempty = [values for values in coordinate_sets if values.size]
    all_points = np.concatenate(nonempty, axis=0) if nonempty else np.vstack((th_world, radar_world))
    if not np.isfinite(all_points).all():
        raise ValueError("Cannot plot nonfinite world-coordinate points")
    minimum = all_points.min(axis=0)
    maximum = all_points.max(axis=0)
    span = maximum - minimum
    padding = np.maximum(span * 0.05, 0.05)
    limits = [(float(minimum[k] - padding[k]), float(maximum[k] + padding[k])) for k in range(3)]

    figure, axes = plt.subplots(
        2, len(seeds), figsize=(4.2 * len(seeds), 7.4), squeeze=False,
        sharex="row", sharey="row", constrained_layout=True,
    )
    views = (("XY", 0, 1, "World Y (m)"), ("XZ", 0, 2, "World Z (m)"))
    for row, (view_name, x_index, y_index, y_label) in enumerate(views):
        for sample_id, seed in enumerate(seeds):
            axis = axes[row, sample_id]
            if len(real_world):
                axis.scatter(
                    real_world[:, x_index], real_world[:, y_index],
                    s=13, c="#9aa0a6", alpha=0.55, linewidths=0,
                    label="Real held-out points", zorder=1,
                )
            generated = generated_world[sample_id, generated_mask[sample_id]]
            if len(generated):
                axis.scatter(
                    generated[:, x_index], generated[:, y_index],
                    s=18, c="#1677d2", alpha=0.82, linewidths=0,
                    label="Generated points", zorder=3,
                )
            if len(surface_world):
                axis.scatter(
                    surface_world[:, x_index], surface_world[:, y_index],
                    s=22, c="#e69127", marker="o", alpha=0.85, linewidths=0.3,
                    edgecolors="white", label="V2 surface anchors", zorder=4,
                )
            axis.scatter(
                [th_world[x_index]], [th_world[y_index]],
                s=75, c="#5b8c36", marker="D", edgecolors="white", linewidths=0.7,
                label="Fixed SMPL Th", zorder=6,
            )
            axis.scatter(
                [radar_world[x_index]], [radar_world[y_index]],
                s=135, c="black", marker="*", edgecolors="white", linewidths=0.5,
                label="Radar", zorder=7,
            )
            axis.set_xlim(*limits[x_index])
            axis.set_ylim(*limits[y_index])
            axis.set_aspect("equal", adjustable="box")
            axis.set_xlabel("World X (m)")
            axis.set_ylabel(y_label)
            axis.grid(True, alpha=0.18, linewidth=0.6)
            axis.set_title(
                f"{view_name} | seed={seed} | sampled N={int(generated_counts[sample_id])}"
            )
            if sample_id == 0:
                axis.legend(loc="best", fontsize=7, framealpha=0.9)

    figure.suptitle(
        f"{condition_title}\nFixed Th; absolute world coordinates; no alignment or recentering",
        fontsize=12,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=170)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.samples < 1:
        raise ValueError("--samples must be at least 1")
    if args.steps < 1:
        raise ValueError("--steps must be at least 1")

    cache_root = Path(args.cache)
    index_path = cache_root / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if args.split not in index.get("splits", {}):
        raise ValueError(f"Cache has no {args.split!r} split")

    device = resolve_device(args.device)
    model, checkpoint, normalization = load_model_checkpoint(args.checkpoint, device)
    xyz_scale, radar_world, radar_direction, is_v2 = _validate_checkpoint_cache(
        model, checkpoint, normalization, index
    )
    if args.steps > int(model.config.diffusion_steps):
        raise ValueError(
            f"--steps cannot exceed checkpoint diffusion_steps ({model.config.diffusion_steps})"
        )

    dataset = RadarFrameDataset(cache_root, split=args.split)
    dataset_index, sequence, frame_index = _accepted_indices(
        dataset, args.sequence, args.frame_index, args.seed
    )
    raw_batch = collate_frames([dataset[dataset_index]])
    batch = _to_device(raw_batch, device)
    geometry_kwargs = model_geometry_kwargs(batch) if is_v2 else {}
    if is_v2 and not {"joint_features", "surface_features"}.issubset(geometry_kwargs):
        raise ValueError("V2 generation requires joint and surface geometry from the cache")
    if int(batch["frame_index"][0].item()) != frame_index or raw_batch["sequence"][0] != sequence:
        raise RuntimeError("Resolved cache condition did not match the selected sequence/frame")

    th_world = raw_batch["center"][0].cpu().numpy().astype(np.float64)
    real_relative = raw_batch["points"][0][raw_batch["mask"][0]].cpu().numpy()
    real_world = relative_to_world(real_relative, th_world, xyz_scale).astype(np.float32)
    surface_world = np.empty((0, 3), dtype=np.float32)
    if is_v2:
        surface_relative = raw_batch["surface_features"][0, :, :3].cpu().numpy()
        surface_world = relative_to_world(surface_relative, th_world, xyz_scale).astype(np.float32)

    sample_seeds = [int(args.seed + i) for i in range(args.samples)]
    generated_clouds: list[np.ndarray] = []
    generated_counts = np.zeros(args.samples, dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for sample_id, seed in enumerate(sample_seeds):
            result = model.sample(
                batch["features"],
                counts=None,
                steps=args.steps,
                generator=make_generator(device, seed),
                **geometry_kwargs,
            )
            counts = result["counts"].detach().to(dtype=torch.long).cpu().numpy()
            points = result["points"].detach().float().cpu().numpy()
            mask = result["mask"].detach().bool().cpu().numpy()
            if counts.shape != (1,) or points.ndim != 3 or points.shape[0] != 1:
                raise ValueError("model.sample returned unexpected single-condition dimensions")
            if points.shape[-1] != 3 or mask.shape != points.shape[:2]:
                raise ValueError("model.sample returned incompatible point/mask shapes")
            if not np.array_equal(mask.sum(axis=1), counts):
                raise ValueError("model.sample counts do not match its valid point mask")
            if counts[0] < 0 or counts[0] > int(model.config.max_points):
                raise ValueError("model.sample returned a count outside the configured point cap")
            if not np.isfinite(points[mask]).all():
                raise ValueError("model.sample returned nonfinite valid points")
            generated_counts[sample_id] = int(counts[0])
            relative = points[0][mask[0]]
            generated_clouds.append(
                relative_to_world(relative, th_world, xyz_scale).astype(np.float32)
            )

    padded_points = np.zeros(
        (args.samples, int(generated_counts.max(initial=0)), 3), dtype=np.float32
    )
    generated_mask = np.zeros(padded_points.shape[:2], dtype=bool)
    for sample_id, cloud in enumerate(generated_clouds):
        padded_points[sample_id, : len(cloud)] = cloud
        generated_mask[sample_id, : len(cloud)] = True

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    condition_id = f"{sequence}/{frame_index}"
    weight_source = (
        "ema_state_dict" if checkpoint.get("ema_state_dict") is not None
        else "model_state_dict/model_state"
    )
    metadata = {
        "coordinate_space": "absolute world meters",
        "alignment": "none; points are not recentered or ICP-aligned",
        "split": args.split,
        "sequence": sequence,
        "frame_index": int(frame_index),
        "condition_id": condition_id,
        "dataset_index": int(dataset_index),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_step": int(checkpoint.get("step", 0)),
        "checkpoint_weight_source": weight_source,
        "architecture": getattr(model.config, "architecture", "legacy_epsilon_diffusion"),
        "samples": int(args.samples),
        "sample_seeds": sample_seeds,
        "steps": int(args.steps),
        "xyz_scale": float(xyz_scale),
        "Th_world": th_world.tolist(),
        "radar_position_world": radar_world.tolist(),
        "sampled_counts": generated_counts.tolist(),
        "v2_surface_anchors_included": bool(is_v2),
    }
    np.savez_compressed(
        output_dir / "pointclouds.npz",
        generated_world_points=padded_points,
        generated_mask=generated_mask,
        generated_counts=generated_counts,
        real_world=real_world,
        Th=th_world.astype(np.float32),
        radar_position_world=radar_world.astype(np.float32),
        surface_world=surface_world,
        sequence=np.asarray(sequence),
        frame_index=np.asarray(frame_index, dtype=np.int64),
        metadata_json=np.asarray(json.dumps(metadata, sort_keys=True)),
    )

    metric_rows: list[dict[str, Any]] = []
    for sample_id, (seed, generated) in enumerate(zip(sample_seeds, generated_clouds)):
        row = evaluate_cloud_pair(
            generated, real_world, radar_world, direction=radar_direction
        )
        row.update(
            condition_id=condition_id,
            sequence=sequence,
            frame_index=int(frame_index),
            sample_id=int(sample_id),
            seed=int(seed),
            generated_point_count=int(generated_counts[sample_id]),
            reference_point_count=int(len(real_world)),
        )
        metric_rows.append(row)
    metrics = {
        "metadata": metadata,
        "per_seed": metric_rows,
        "summary": summarize_metric_rows(metric_rows),
        "summary_note": "Each seed uses a separately seeded count and point sample for the same real held-out condition.",
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
    )
    _plot_comparison(
        output_dir / "comparison.png",
        padded_points,
        generated_mask,
        generated_counts,
        sample_seeds,
        real_world,
        surface_world,
        th_world,
        radar_world,
        condition_title=f"{args.split}: {condition_id}",
    )
    print(json.dumps({"output_dir": str(output_dir.resolve()), **metadata}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
