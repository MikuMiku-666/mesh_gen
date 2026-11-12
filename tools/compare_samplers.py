"""Compare DDIM and DPM-Solver++ under shared counts and initial noise."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from radar_diffusion.data import RadarFrameDataset
from radar_diffusion.evaluation_protocol import DEFAULT_SEED, stratified_indices, to_world
from radar_diffusion.metrics import (
    CHAMFER_TAIL_KEYS,
    REFERENCE_DENSITY_KEYS,
    evaluate_cloud_pair,
    summarize_metric_rows,
)
from radar_diffusion.train import (
    _loader,
    _to_device,
    load_model_checkpoint,
    make_generator,
    model_geometry_kwargs,
    resolve_device,
)

PROTOCOL_VERSION = "sampler_comparison_v1"
METRIC_KEYS = (
    "selection_f1_10cm", "f1_5cm", "f1_10cm", "f1_20cm", "chamfer_m",
    *CHAMFER_TAIL_KEYS, "centroid_l2_m", "voxel_iou_10cm",
    "count_absolute_error", "local_count_mae_all_regions", "local_occupancy_f1",
    "local_unmatched_count_absolute_error", *REFERENCE_DENSITY_KEYS,
)


def _config(text: str) -> tuple[str, int]:
    solver, _, steps = text.partition(":")
    if solver not in ("ddim", "dpmpp_2m") or not steps.isdigit() or int(steps) < 1:
        raise argparse.ArgumentTypeError("config must look like ddim:50 or dpmpp_2m:20")
    return solver, int(steps)


def _synchronize(device: torch.device) -> None:
    backend = getattr(torch, device.type, None)
    synchronize = getattr(backend, "synchronize", None) if backend is not None else None
    if callable(synchronize):
        synchronize()


def _normalization_matches(left: dict, right: dict) -> bool:
    try:
        return (np.allclose(left["feature_mean"], right["feature_mean"], rtol=0, atol=1e-7)
                and np.allclose(left["feature_scale"], right["feature_scale"], rtol=0, atol=1e-7)
                and abs(float(left["xyz_scale"]) - float(right["xyz_scale"])) <= 1e-7)
    except (KeyError, TypeError, ValueError):
        return False


def _draw_noise(shape, device, dtype, generator):
    if generator is None or torch.device(generator.device) == device:
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)
    return torch.randn(
        shape, device=torch.device(generator.device), dtype=torch.float32, generator=generator
    ).to(device=device, dtype=dtype)


def _local_region_metrics(model, batch, index, generated, reference, scale):
    """Same GT-matched region partition as the offline evaluator."""
    if not hasattr(model.config, "local_radius_m"):
        return {}
    from radar_diffusion.density import hard_local_counts
    anchors = batch["surface_features"][index:index + 1, :, :3]
    radius = model.config.local_radius_m / scale

    def region_counts(cloud):
        valid = torch.ones(1, len(cloud), dtype=torch.bool, device=cloud.device)
        return hard_local_counts(cloud[None], valid, anchors, radius)[0]

    generated_regions = region_counts(generated)
    reference_regions = region_counts(reference)
    generated_occupied = generated_regions > 0
    reference_occupied = reference_regions > 0
    true_positive = (generated_occupied & reference_occupied).sum().item()
    denominator = generated_occupied.sum().item() + reference_occupied.sum().item()
    return dict(
        local_count_mae_all_regions=float((generated_regions - reference_regions).abs().mean()),
        local_occupancy_f1=2 * true_positive / denominator if denominator else 1.0,
        local_unmatched_count_absolute_error=float(
            (generated_regions[-1] - reference_regions[-1]).abs()),
    )


def _row(batch, index, result, model, scale, radar_position, radar_direction, sample_id):
    center = batch["center"][index].detach().cpu().numpy().astype(np.float64)
    generated_norm = result["points"][index][result["mask"][index]]
    reference_norm = batch["points"][index][batch["mask"][index]]
    generated = to_world(generated_norm, center, scale)
    truth = to_world(reference_norm, center, scale)
    row = evaluate_cloud_pair(generated, truth, radar_position, radar_direction)
    row.update(_local_region_metrics(
        model, batch, index, generated_norm, reference_norm, scale))
    generated_count = int(result["counts"][index])
    reference_count = int(batch["counts"][index])
    row.update(
        condition_id=f'{batch["sequence"][index]}:{int(batch["frame_index"][index])}',
        sequence=str(batch["sequence"][index]),
        sample_id=sample_id,
        generated_point_count=generated_count,
        reference_point_count=reference_count,
        count_absolute_error=abs(generated_count - reference_count),
        generated_centroid_m=[float(x) for x in generated.mean(0)] if len(generated) else None,
    )
    row["selection_f1_10cm"] = (
        row["f1_10cm"] if row["f1_10cm"] is not None else row["empty_match"]
    )
    return row


def _dispersion(rows):
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["condition_id"], []).append(row)
    f1_spreads, centroid_spreads = [], []
    for group in grouped.values():
        if len(group) < 2:
            continue
        values = np.array([row["selection_f1_10cm"] for row in group], dtype=np.float64)
        f1_spreads.append(float(values.std()))
        centroids = np.array(
            [row["generated_centroid_m"] for row in group if row["generated_centroid_m"] is not None],
            dtype=np.float64,
        )
        if len(centroids) >= 2:
            distances = [
                np.linalg.norm(centroids[i] - centroids[j])
                for i in range(len(centroids)) for j in range(i + 1, len(centroids))
            ]
            centroid_spreads.append(float(np.sqrt(np.mean(np.square(distances)))))
    return dict(
        conditions=len(f1_spreads),
        mean_within_condition_f1_std=float(np.mean(f1_spreads)) if f1_spreads else None,
        mean_within_condition_centroid_rms_m=(
            float(np.mean(centroid_spreads)) if centroid_spreads else None
        ),
    )


def _condition_means(rows, key):
    grouped: dict[str, list[float]] = {}
    for row in rows:
        if row.get(key) is None:
            continue
        grouped.setdefault(row["condition_id"], []).append(float(row[key]))
    return {condition: float(np.mean(values)) for condition, values in grouped.items()}


def _paired(rows, baseline_rows, key):
    candidate = _condition_means(rows, key)
    baseline = _condition_means(baseline_rows, key)
    shared = sorted(set(candidate) & set(baseline))
    deltas = {condition: candidate[condition] - baseline[condition] for condition in shared}
    if not deltas:
        return dict(conditions=0, mean_delta=None)
    values = list(deltas.values())
    return dict(
        conditions=len(values),
        mean_delta=float(np.mean(values)),
        wins=sum(delta > 0 for delta in values),
        losses=sum(delta < 0 for delta in values),
        ties=sum(delta == 0 for delta in values),
        per_condition=deltas,
    )


def _check_shared_counts(results) -> None:
    reference = {}
    for label, spec in results.items():
        for row in spec["rows"]:
            pair = (row["condition_id"], row["sample_id"])
            count = row["generated_point_count"]
            if pair in reference and reference[pair] != count:
                raise ValueError(f"{label} did not reuse the shared count for {pair}")
            reference[pair] = count


def _fmt(value) -> str:
    return "null" if value is None else f"{value:.4f}"


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--configs", nargs="+", type=_config,
                        default=[("ddim", 20), ("ddim", 50), ("ddim", 100), ("dpmpp_2m", 20)])
    parser.add_argument("--max-examples", type=int, default=0,
                        help="Validation frames; 0 uses the whole split")
    parser.add_argument("--samples-per-condition", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--cohort-seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--warmup", type=int, default=1,
                        help="Initial calls per config excluded from timing")
    parser.add_argument("--device", default="auto")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.samples_per_condition < 1 or args.batch_size < 1:
        raise ValueError("samples-per-condition and batch-size must be positive")
    if args.max_examples < 0 or args.warmup < 0:
        raise ValueError("max-examples and warmup must be nonnegative")
    device = resolve_device(args.device)
    model, checkpoint, checkpoint_norm = load_model_checkpoint(args.checkpoint, device)
    root = Path(args.cache)
    index = json.loads((root / "index.json").read_text(encoding="utf-8"))
    if args.split not in index.get("splits", {}):
        raise ValueError(f"Cache has no {args.split!r} split")
    if int(index["feature_dim"]) != int(model.config.feature_dim):
        raise ValueError("Checkpoint feature dimension does not match cache")
    if int(index["window"]) != int(model.config.window):
        raise ValueError("Checkpoint window does not match cache")
    if (checkpoint.get("feature_version") is not None
            and checkpoint["feature_version"] != index.get("feature_version")):
        raise ValueError("Checkpoint and cache use different feature versions")
    if not _normalization_matches(checkpoint_norm, index.get("normalization") or {}):
        raise ValueError("Checkpoint and cache use different feature/XYZ normalization")
    if checkpoint.get("physics") != index.get("physics"):
        raise ValueError("Checkpoint and cache physics provenance/normalization differ")
    saved_radar_position = checkpoint.get("radar_position_m")
    cache_radar_position = index.get("radar_position_m")
    if saved_radar_position is not None and cache_radar_position is not None:
        if not np.allclose(saved_radar_position, cache_radar_position, rtol=0, atol=1e-6):
            raise ValueError("Checkpoint and cache use different radar positions")
    radar_position = np.asarray(
        cache_radar_position if cache_radar_position is not None
        else saved_radar_position if saved_radar_position is not None
        else [0.0, 0.0, 2.1],
        dtype=np.float64)
    radar_direction = np.asarray(
        (index.get("geometry") or {}).get("radar_direction",
                                          index.get("radar_direction", [0.0, 0.0, -1.0])),
        dtype=np.float64)
    xyz_scale = float(checkpoint_norm["xyz_scale"])

    dataset = RadarFrameDataset(root, split=args.split)
    indices = stratified_indices(dataset, args.max_examples, args.cohort_seed)
    if not indices:
        raise ValueError("No frames selected for comparison")
    loader = _loader(Subset(dataset, indices), args.batch_size, 0, device)

    labels = [f"{solver}:{steps}" for solver, steps in args.configs]
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate --configs entries")
    results = {
        label: dict(solver=solver, steps=steps, rows=[], seconds=0.0, conditions=0)
        for label, (solver, steps) in zip(labels, args.configs)
    }
    warmup_left = {label: args.warmup for label in results}
    count_head_seconds = 0.0

    model.eval()
    with torch.no_grad():
        for batch_index, raw in enumerate(loader):
            batch = _to_device(raw, device)
            features = batch["features"]
            geometry = model_geometry_kwargs(batch)
            batch_size = int(len(features))
            for repeat in range(args.samples_per_condition):
                generator = make_generator(device, args.seed + 100003 * repeat + batch_index)
                _synchronize(device)
                start = time.perf_counter()
                probabilities = model.count_logits(features, **geometry).softmax(dim=-1)
                sampling_device = (probabilities.device if generator is None
                                   else torch.device(generator.device))
                counts = torch.multinomial(
                    probabilities.to(sampling_device), 1, generator=generator
                ).squeeze(-1).to(features.device)
                _synchronize(device)
                count_head_seconds += time.perf_counter() - start
                max_count = int(counts.max())
                noise = (_draw_noise((batch_size, max_count, 3), features.device,
                                     features.dtype, generator) if max_count else None)
                for label, spec in results.items():
                    timed = warmup_left[label] == 0
                    if not timed:
                        warmup_left[label] -= 1
                    _synchronize(device)
                    start = time.perf_counter()
                    result = model.sample(
                        features, counts=counts, steps=spec["steps"],
                        initial_noise=noise, solver=spec["solver"], **geometry,
                    )
                    _synchronize(device)
                    if timed:
                        spec["seconds"] += time.perf_counter() - start
                        spec["conditions"] += batch_size
                    for i in range(batch_size):
                        spec["rows"].append(_row(
                            batch, i, result, model, xyz_scale, radar_position,
                            radar_direction, repeat
                        ))

    _check_shared_counts(results)
    baseline_label = labels[0]
    baseline_rows = results[baseline_label]["rows"]
    condition_ids = sorted({row["condition_id"] for row in baseline_rows})

    configs = {}
    for label, spec in results.items():
        rows = spec["rows"]
        seconds = spec["seconds"]
        configs[label] = dict(
            solver=spec["solver"],
            steps=spec["steps"],
            timing=dict(
                sample_seconds=seconds,
                conditions=spec["conditions"],
                milliseconds_per_condition=(
                    1000.0 * seconds / spec["conditions"] if spec["conditions"] else None
                ),
            ),
            metrics=summarize_metric_rows(rows, metric_keys=METRIC_KEYS),
            dispersion=_dispersion(rows),
            paired_vs_baseline=(None if label == baseline_label else dict(
                selection_f1_10cm=_paired(rows, baseline_rows, "selection_f1_10cm"),
                chamfer_m=_paired(rows, baseline_rows, "chamfer_m"),
            )),
        )

    report = dict(
        protocol=dict(
            version=PROTOCOL_VERSION,
            checkpoint=str(args.checkpoint),
            checkpoint_step=checkpoint.get("step"),
            cache=str(args.cache),
            split=args.split,
            seed=args.seed,
            cohort_seed=args.cohort_seed,
            condition_count=len(condition_ids),
            condition_ids=condition_ids,
            samples_per_condition=args.samples_per_condition,
            batch_size=args.batch_size,
            configs=labels,
            baseline=baseline_label,
            shared_draws=(
                "per (batch index, repeat) one count-head draw and one initial-noise "
                "draw, reused by every config; seeds are seed + 100003*repeat + batch_index"
            ),
            pairing=(
                "per (condition, repeat) configs share counts and initial noise; "
                "first-order DPM-Solver++ is algebraically identical to DDIM"
            ),
            timing=(
                "sample_seconds includes internal condition encoding and is synchronized "
                "on the sampler device when the backend exposes synchronize; "
                "count_head_seconds is the separate count-drawing pass; no rendering "
                "in this tool"
            ),
            primary_metric="sequence macro empty-aware F1@10cm",
            interpretation=(
                "F1 is a coverage-based selector, not a complete distribution measure; "
                "read position, density and coverage metrics together"
            ),
        ),
        count_head_seconds=count_head_seconds,
        configs=configs,
        rows=[dict(config=label, **row) for label, spec in results.items() for row in spec["rows"]],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(f"{'config':<13}{'F1@10cm':>9}{'chamfer_m':>10}{'centroid_m':>11}{'ms/cond':>9}{'dF1':>9}")
    for label, entry in configs.items():
        metrics = entry["metrics"]
        f1 = metrics["selection_f1_10cm"]["mean"]
        chamfer = metrics["chamfer_m"]["mean"]
        centroid = metrics["centroid_l2_m"]["mean"]
        milliseconds = entry["timing"]["milliseconds_per_condition"]
        paired = entry["paired_vs_baseline"]
        delta = paired["selection_f1_10cm"]["mean_delta"] if paired else 0.0
        print(f"{label:<13}{_fmt(f1):>9}{_fmt(chamfer):>10}{_fmt(centroid):>11}"
              f"{'null' if milliseconds is None else f'{milliseconds:.1f}':>9}{delta:>+9.4f}")
    print(f"count-head pass: {count_head_seconds:.2f}s; report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
