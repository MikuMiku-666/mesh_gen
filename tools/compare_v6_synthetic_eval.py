#!/usr/bin/env python3
"""Compare V6 GT evaluation against synthetic-cloud evaluations.

Reads ``per_frame.csv`` from the real-data evaluation and from every synthetic
run, pairs rows by ``(sequence, frame)`` and reports frame-weighted and
sequence-macro means over shared frames. No V6 metric is recomputed; this only re-aggregates the
existing per-frame tables.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

METRICS = (
    ("mpjpe_mm", "MPJPE (mm)"),
    ("root_mpjpe_mm", "root MPJPE (mm)"),
    ("mpvpe_mm", "MPVPE (mm)"),
    ("root_mpvpe_mm", "root MPVPE (mm)"),
    ("pa_mpjpe_mm", "PA-MPJPE (mm)"),
    ("pelvis_error_mm", "pelvis error (mm)"),
    ("root_rotation_deg", "root rotation error (deg)"),
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gt-dir", type=Path, required=True, help="Existing GT evaluation directory")
    parser.add_argument("--set", action="append", required=True, metavar="NAME=DIR",
                        help="Synthetic evaluation; repeat for each set")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequences", nargs="+", help="Optional sequence filter")
    return parser.parse_args(argv)


def load_frames(directory: Path) -> dict[tuple[str, int], dict[str, float]]:
    path = Path(directory) / "per_frame.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["sequence"], int(float(row["frame"])))
            if key in rows:
                raise ValueError(f"Duplicate per-frame row {key} in {path}")
            values = {
                metric: float(row[metric])
                for metric, _ in METRICS
                if row.get(metric) not in (None, "", "nan")
            }
            rows[key] = {metric: value for metric, value in values.items() if math.isfinite(value)}
            rows[key]["valid_points"] = float(row.get("valid_points") or "nan")
            rows[key]["action"] = row.get("action", "")
    return rows


def mean(values):
    values = list(values)
    return statistics.fmean(values) if values else None


def summarize(gt, run, sequences=None, common_keys=None):
    keys = set(gt) & set(run)
    if common_keys is not None:
        keys &= common_keys
    if sequences:
        allowed = set(sequences)
        keys = {key for key in keys if key[0] in allowed}
    per_sequence = defaultdict(list)
    summary = {"frames": len(keys)}
    if not keys:
        raise ValueError('No common evaluation frames')
    for metric, _ in METRICS:
        vs = [run[key][metric] for key in keys if metric in run[key] and metric in gt[key]]
        gs = [gt[key][metric] for key in keys if metric in run[key] and metric in gt[key]]
        summary[f"run_{metric}"] = mean(vs)
        summary[f"gt_{metric}"] = mean(gs)
        summary[f"delta_{metric}"] = (mean(vs) - mean(gs)) if vs and gs else None
        summary[f'n_{metric}'] = len(vs)
        grouped = defaultdict(list)
        for key in keys:
            if metric in run[key] and metric in gt[key]:
                grouped[key[0]].append((run[key][metric], gt[key][metric]))
        summary[f'sequence_macro_run_{metric}'] = mean(mean(a for a, _ in pairs) for pairs in grouped.values())
        summary[f'sequence_macro_gt_{metric}'] = mean(mean(b for _, b in pairs) for pairs in grouped.values())
    for key in keys:
        if "mpjpe_mm" in run[key] and "mpjpe_mm" in gt[key]:
            per_sequence[key[0]].append((run[key]["mpjpe_mm"], gt[key]["mpjpe_mm"]))
    pts = [run[key]["valid_points"] for key in keys if math.isfinite(run[key].get('valid_points', float('nan')))]
    summary["run_valid_points"] = mean(pts)
    table = {}
    for sequence, pairs in sorted(per_sequence.items()):
        table[sequence] = {
            "frames": len(pairs),
            "run_mpjpe_mm": mean(a for a, _ in pairs),
            "gt_mpjpe_mm": mean(b for _, b in pairs),
        }
        table[sequence]["delta_mpjpe_mm"] = table[sequence]["run_mpjpe_mm"] - table[sequence]["gt_mpjpe_mm"]
    return summary, table


def main(argv=None) -> int:
    args = parse_args(argv)
    gt = load_frames(args.gt_dir)
    sets = []
    for item in args.set:
        name, _, directory = item.partition("=")
        if not directory:
            raise ValueError(f"Expected NAME=DIR, got {item!r}")
        sets.append((name, Path(directory)))
    if len({name for name, _ in sets}) != len(sets):
        raise ValueError('Duplicate set names')
    runs = {name: load_frames(directory) for name, directory in sets}
    if args.sequences:
        allowed = set(args.sequences)
        gt = {key: row for key, row in gt.items() if key[0] in allowed}
        runs = {name: {key: row for key, row in rows.items() if key[0] in allowed}
                for name, rows in runs.items()}
    common = set(gt).intersection(*(set(run) for run in runs.values()))
    if args.sequences:
        common = {key for key in common if key[0] in set(args.sequences)}
    # Metric-specific finite rows must also be shared by every set.
    metric_common = {metric: {key for key in common if metric in gt[key]
                      and all(metric in run[key] for run in runs.values())} for metric, _ in METRICS}
    def shared_metrics(rows):
        return {key: {metric: value for metric, value in row.items()
                      if metric not in metric_common or key in metric_common[metric]}
                for key, row in rows.items()}
    results = {}
    for name, directory in sets:
        summary, table = summarize(shared_metrics(gt), shared_metrics(runs[name]), common_keys=common)
        pairwise, _ = summarize(gt, runs[name], args.sequences)
        coverage_path = directory / 'coverage.csv'
        coverage = []
        if coverage_path.is_file():
            with coverage_path.open(encoding='utf-8-sig', newline='') as handle:
                coverage = list(csv.DictReader(handle))
            if args.sequences:
                coverage = [row for row in coverage if row['sequence'] in allowed]
            if any(row.get('fps_source') != 'in_memory_fallback' for row in coverage):
                raise ValueError(f'{name}: synthetic evaluation used an FPS cache')
        results[name] = {"summary": summary, "per_sequence": table,
                         'pairwise_summary': pairwise, 'coverage': coverage,
                         'evaluated_frames': len(runs[name]), 'gt_evaluated_frames': len(gt)}

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf-8")

    lines = ["# V6 GT vs synthetic clouds", ""]
    keys = [key for key in results]
    header = "| metric | GT | " + " | ".join(keys) + " |"
    lines += [header, "|---:|---:|" + "|".join("---:" for _ in keys) + "|"]
    for metric, label in METRICS:
        gt_value = results[keys[0]]["summary"].get(f"gt_{metric}")
        cells = []
        for key in keys:
            value = results[key]["summary"].get(f"run_{metric}")
            delta = results[key]["summary"].get(f"delta_{metric}")
            cells.append("n/a" if value is None else f"{value:.4f} ({delta:+.4f})")
        gt_cell = 'n/a' if gt_value is None else f'{gt_value:.4f}'
        lines.append(f"| {label} | {gt_cell} | " + " | ".join(cells) + " |")
    cells = []
    for key in keys:
        value = results[key]["summary"].get("run_valid_points")
        cells.append("n/a" if value is None else f"{value:.1f}")
    lines.append("| mean valid FPS points | n/a | " + " | ".join(cells) + " |")
    lines.append("| common frames | - | " + " | ".join(str(results[key]["summary"]["frames"]) for key in keys) + " |")
    lines.append("")
    lines.append('Values are frame-weighted means on one shared GT/all-sets intersection; deltas are synthetic minus GT. Finite metric rows are shared across all sets.')
    lines += ['', '| set | evaluated frames | pairwise GT common | shared common |', '|---|---:|---:|---:|']
    for key, result in results.items():
        lines.append(f"| {key} | {result['evaluated_frames']} | {result['pairwise_summary']['frames']} | {result['summary']['frames']} |")
    lines += ['', 'Sequence-macro MPJPE (equal weight per sequence):', '', '| set | GT (mm) | synthetic (mm) | delta (mm) |', '|---|---:|---:|---:|']
    for key, result in results.items():
        s = result['summary']
        a, b = s['sequence_macro_gt_mpjpe_mm'], s['sequence_macro_run_mpjpe_mm']
        if a is not None and b is not None:
            lines.append(f'| {key} | {a:.4f} | {b:.4f} | {b-a:+.4f} |')
    lines += ['', '| set | sequence | evaluated / source frames | fraction | FPS source |', '|---|---|---:|---:|---|']
    for key, result in results.items():
        for row in result['coverage']:
            lines.append(f"| {key} | {row['sequence']} | {row['evaluated_frames']} / {row['source_frames']} | {float(row['evaluated_fraction']):.4f} | {row['fps_source']} |")
    (args.output_dir / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    with (args.output_dir / "per_sequence.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["set", "sequence", "common_frames", "run_mpjpe_mm", "gt_mpjpe_mm", "delta_mpjpe_mm"])
        for key in keys:
            for sequence, row in results[key]["per_sequence"].items():
                writer.writerow([key, sequence, row["frames"], f"{row['run_mpjpe_mm']:.6f}",
                                 f"{row['gt_mpjpe_mm']:.6f}", f"{row['delta_mpjpe_mm']:+.6f}"])
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
