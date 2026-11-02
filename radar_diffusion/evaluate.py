"""Evaluate a checkpoint on one explicitly selected cache split."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from radar_diffusion.data import RadarFrameDataset
from radar_diffusion.train import (
    _fixed_torch_rng,
    _loader,
    _to_device,
    cache_manifest,
    load_model_checkpoint,
    make_generator,
    resolve_device,
)


def _normalization_matches(left: dict[str, Any], right: dict[str, Any]) -> bool:
    try:
        return (np.allclose(left["feature_mean"], right["feature_mean"], rtol=0, atol=1e-7)
                and np.allclose(left["feature_scale"], right["feature_scale"], rtol=0, atol=1e-7)
                and math.isclose(float(left["xyz_scale"]), float(right["xyz_scale"]),
                                 rel_tol=0, abs_tol=1e-7))
    except (KeyError, TypeError, ValueError):
        return False


def empirical_count_w1(reference: Counter, generated: Counter) -> float | None:
    nr, ng = sum(reference.values()), sum(generated.values())
    if not nr or not ng:
        return None
    largest = max(max(reference, default=0), max(generated, default=0))
    cdf_ref = cdf_gen = distance = 0.0
    for value in range(largest):
        cdf_ref += reference.get(value, 0) / nr
        cdf_gen += generated.get(value, 0) / ng
        distance += abs(cdf_ref - cdf_gen)
    return float(distance)


def chamfer_distance(generated: torch.Tensor, reference: torch.Tensor) -> float | None:
    if generated.ndim != 2 or reference.ndim != 2 or generated.shape[-1] != 3 or reference.shape[-1] != 3:
        raise ValueError("Chamfer inputs must have shape [N, 3] and [M, 3]")
    if len(generated) == 0 or len(reference) == 0:
        return None
    squared_distances = (
        generated.unsqueeze(1) - reference.unsqueeze(0)
    ).square().sum(dim=-1)
    distances = squared_distances.sqrt()
    forward = distances.amin(dim=1).mean()
    backward = distances.amin(dim=0).mean()
    return float((0.5 * (forward + backward)).detach().float().item())


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a radar diffusion checkpoint")
    parser.add_argument("--cache", required=True, help="Prepared local cache directory")
    parser.add_argument("--checkpoint", required=True, help="Trusted local checkpoint")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--max-batches", type=int, default=0,
                        help="Maximum batches; 0 evaluates the entire split")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--sample-steps", type=int, default=0,
                        help="Also sample autonomously for count/spatial diagnostics; 0 disables sampling")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", help="Optional JSON report path")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.max_batches < 0 or args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("max-batches/num-workers must be nonnegative; batch-size must be positive")
    if args.sample_steps < 0:
        raise ValueError("sample-steps must be nonnegative")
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
    saved_radar_position = checkpoint.get("radar_position_m")
    cache_radar_position = index.get("radar_position_m")
    if saved_radar_position is not None and cache_radar_position is not None:
        if (not np.allclose(saved_radar_position, cache_radar_position, rtol=0, atol=1e-6)):
            raise ValueError("Checkpoint and cache use different radar positions")
    cache_norm = index.get("normalization")
    if not _normalization_matches(checkpoint_norm, cache_norm):
        raise ValueError("Checkpoint and cache use different feature/XYZ normalization")
    dataset = RadarFrameDataset(root, split=args.split)
    if len(dataset) == 0:
        raise ValueError(f"Cache split {args.split!r} contains no frames")
    loader = _loader(dataset, args.batch_size, args.num_workers, device)
    manifest = cache_manifest(root, index)
    cap = int(model.config.max_points)

    model.eval()
    count_loss_sum = capped_count_loss_sum = noise_loss_sum = 0.0
    nonempty_scored = 0
    scored = overflow = seen = batches = 0
    overflow_examples: list[dict[str, Any]] = []
    reference_counts: Counter = Counter()
    generated_counts: Counter = Counter()
    absolute_error_sum = exact_count = empty_count = sampled_examples = 0
    chamfer_sum = 0.0
    chamfer_examples = chamfer_skipped_empty = 0
    generator = make_generator(device, args.seed) if args.sample_steps else None
    diffusion_generator = make_generator(device, args.seed + 7001)
    with torch.no_grad(), _fixed_torch_rng(args.seed + 7001):
        for batch_index, raw in enumerate(loader):
            if args.max_batches and batch_index >= args.max_batches:
                break
            batch = _to_device(raw, device)
            features, counts = batch["features"], batch["counts"]
            batch_size = int(len(counts))
            seen += batch_size
            logits = model.count_logits(features)
            capped_count_loss = torch.nn.functional.cross_entropy(logits, counts.clamp_max(cap))
            capped_count_loss_sum += float(capped_count_loss.detach().float().item()) * batch_size
            valid = (counts <= cap) & (counts < logits.shape[-1])
            invalid_indices = (~valid).nonzero(as_tuple=False).flatten().tolist()
            overflow += len(invalid_indices)
            for i in invalid_indices:
                if len(overflow_examples) < 25:
                    overflow_examples.append({
                        "sequence": batch["sequence"][i],
                        "frame_index": int(batch["frame_index"][i].item()),
                        "true_count": int(counts[i].item()),
                        "model_cap": cap,
                    })

            if bool(valid.any()):
                indices = valid.nonzero(as_tuple=False).flatten()
                size = int(len(indices))
                points = batch["points"].index_select(0, indices)[:, :cap]
                mask = batch["mask"].index_select(0, indices)[:, :cap]
                loss_result = model.loss(features.index_select(0, indices), points, mask,
                                         counts.index_select(0, indices), generator=diffusion_generator)
                for key in ("count_loss", "diffusion_loss", "loss"):
                    if key not in loss_result:
                        raise ValueError(f"model.loss did not return required {key!r}")
                count_loss_sum += float(loss_result["count_loss"].detach().float().item()) * size
                nonempty = int((counts.index_select(0, indices) > 0).sum().item())
                noise_loss_sum += float(loss_result["diffusion_loss"].detach().float().item()) * nonempty
                nonempty_scored += nonempty
                scored += size

            if args.sample_steps:
                sample_result = model.sample(features, counts=None, steps=args.sample_steps,
                                             generator=generator)
                predicted = sample_result["counts"].detach().long().cpu().tolist()
                # Autonomous count quality must include every observed label,
                # including counts beyond the classifier's support.
                for i in range(len(counts)):
                    truth = int(counts[i].item())
                    prediction = int(predicted[i])
                    reference_counts[truth] += 1
                    generated_counts[prediction] += 1
                    absolute_error_sum += abs(prediction - truth)
                    exact_count += int(prediction == truth)
                    empty_count += int(prediction == 0)
                    sampled_examples += 1
                    generated_points = sample_result["points"][i][sample_result["mask"][i]]
                    reference_points = batch["points"][i][batch["mask"][i]]
                    distance = chamfer_distance(generated_points, reference_points)
                    if distance is None:
                        chamfer_skipped_empty += 1
                    else:
                        chamfer_sum += distance
                        chamfer_examples += 1
            batches += 1

    count_nll_in_support = count_loss_sum / scored if scored else None
    noise_loss_in_support = ((noise_loss_sum/nonempty_scored if nonempty_scored else 0.)
                             if scored else None)
    combined_loss_in_support = (count_nll_in_support + noise_loss_in_support) if scored else None
    report: dict[str, Any] = {
        "split": args.split,
        "examples_seen": seen,
        "scored_examples": scored,
        "overflow_examples": overflow,
        "overflow_details_first_25": overflow_examples,
        "countNLL": (count_nll_in_support if overflow == 0 else None),
        "countNLL_in_support": count_nll_in_support,
        "countNLL_capped": capped_count_loss_sum / seen if seen else None,
        "countNLL_capped_scope": "all examples; out-of-support targets use the maximum count class",
        "countNLL_scope": "all_examples" if overflow == 0 else "outside_support",
        "noiseLoss": noise_loss_in_support,
        "noiseLoss_scope": "in_support",
        "nonempty_scored_examples": nonempty_scored,
        "loss": combined_loss_in_support if overflow == 0 else None,
        "loss_in_support": combined_loss_in_support,
        "loss_scope": "all_examples" if overflow == 0 else "outside_support",
        "batches": batches,
        "max_batches": args.max_batches,
        "sample_steps": args.sample_steps,
        "generated_count_examples": sampled_examples,
        "countMAE": absolute_error_sum / sampled_examples if sampled_examples else None,
        "countExactRate": exact_count / sampled_examples if sampled_examples else None,
        "generatedEmptyRate": empty_count / sampled_examples if sampled_examples else None,
        "countW1": empirical_count_w1(reference_counts, generated_counts) if sampled_examples else None,
        "count_diagnostic_scope": "all examples; autonomous model counts" if args.sample_steps else None,
        "chamferMean": chamfer_sum / chamfer_examples if chamfer_examples else None,
        "chamferExamples": chamfer_examples,
        "chamferSkippedEmpty": chamfer_skipped_empty,
        "chamferScope": ("auxiliary paired-frame Euclidean Chamfer in normalized SMPL-relative XYZ; "
                         "nonempty generated/reference pairs only") if args.sample_steps else None,
        "true_count_histogram": {str(k): reference_counts[k] for k in sorted(reference_counts)},
        "generated_count_histogram": {str(k): generated_counts[k] for k in sorted(generated_counts)},
        "model_cap": cap,
        "cache_partial": bool(index.get("partial", False)),
        "checkpoint_partial": bool(checkpoint.get("partial", False)),
        "alignment_status": index.get("alignment_status", "unknown"),
        "checkpoint_alignment_status": checkpoint.get("alignment_status", "unknown"),
        "cache_fingerprint_match": (checkpoint.get("cache_manifest", {}).get("fingerprint")
                                    == manifest.get("fingerprint")),
        "checkpoint_step": int(checkpoint.get("step", 0)),
        "seed": args.seed,
    }
    # Keep the console readable; full histograms remain in the optional report.
    console = {k: v for k, v in report.items()
               if k not in {'true_count_histogram', 'generated_count_histogram',
                            'overflow_details_first_25'}}
    if args.output:
        console['report_file'] = str(args.output)
    print(json.dumps(console, indent=2, sort_keys=True, allow_nan=False))
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                          encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
