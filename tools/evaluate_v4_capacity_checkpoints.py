"""Evaluate saved capacity checkpoints under a new, independent manifest.

The source experiment is read-only. No training command is constructed or run.
All selected checkpoints are evaluated with the source's fixed sampling protocol.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import run_v4_capacity_experiments as runner


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-ids", nargs="+", help="Default: all source runs, including completed ones")
    parser.add_argument("--eval-seeds", nargs="+", type=int,
                        default=[20261103, 20261104, 20261105],
                        help="Generation seeds shared by every model; cohort seed stays fixed")
    parser.add_argument("--devices", nargs="+", default=["0"],
                        help="Visible CUDA indexes; evaluation uses the first device")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    if (not args.devices or any(not d.isdigit() for d in args.devices)
            or len(set(args.devices)) != len(args.devices)):
        parser.error("--devices must contain unique CUDA indexes")
    if args.run_ids and len(set(args.run_ids)) != len(args.run_ids):
        parser.error("--run-ids must not contain duplicates")
    if len(set(args.eval_seeds)) != len(args.eval_seeds) or any(s < 0 for s in args.eval_seeds):
        parser.error("--eval-seeds must contain unique nonnegative integers")
    return args


def build_plan(args):
    source = args.source_root.resolve()
    output = args.output_root.resolve()
    # Keep all new reports, locks and summaries outside the old experiment.
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Source and output roots must be separate, non-nested directories")
    source_manifest = source / "manifest.json"
    manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    config = manifest["identity"]["config"]
    available = {r["run_id"] for r in manifest["runs"]}
    requested = set(args.run_ids) if args.run_ids else available
    if not requested or requested - available:
        raise ValueError(f"Unknown or empty run selection: {sorted(requested - available)}")
    evaluation = config["evaluation"]
    runs = []
    caches = {}
    for original in manifest["runs"]:
        if original["run_id"] not in requested:
            continue
        run_id = original["run_id"]
        if Path(run_id).name != run_id or run_id in (".", ".."):
            raise ValueError(f"Invalid run ID: {run_id}")
        cache = runner._cache_info(Path(original["cache"]), require_valid=True)
        expected = config["caches"][original["dataset"]]
        if cache["index_sha256"] != expected["index_sha256"]:
            raise runner.ManifestConflict(f"Source cache index changed: {original['dataset']}")
        caches[original["dataset"]] = cache
        checkpoint = Path(original["output_dir"]) / "last.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing saved checkpoint: {checkpoint}")
        # Reject output locations that could overwrite a referenced weight or cache.
        for protected in (checkpoint.parent.resolve(), Path(cache["path"]).resolve()):
            if output == protected or protected in output.parents or output in protected.parents:
                raise ValueError(f"Output overlaps a source input: {protected}")
        commands = {}
        for split in ("test", "val"):
            if split == "val" and not cache["val_nonempty"]:
                continue
            commands[split] = [
                sys.executable, "-m", "radar_diffusion.evaluate",
                "--cache", cache["path"], "--checkpoint", str(checkpoint),
                "--split", split, "--max-examples", str(evaluation["max_examples"]),
                "--batch-size", str(evaluation["batch_size"]),
                "--sample-steps", str(evaluation["sample_steps"]),
                "--samples-per-condition", str(evaluation["samples_per_condition"]),
                "--seed", str(evaluation["seed"]),
                "--cohort-seed", str(evaluation["cohort_seed"]),
                "--device", "cuda:0", "--output", str(output / run_id / f"evaluation_{split}.json"),
            ]
        runs.append({
            "run_id": run_id, "dataset": original["dataset"],
            "variant": original["variant"], "seed": original["seed"],
            # Existing summary writer uses output_dir/last.pt as checkpoint location.
            "output_dir": str(checkpoint.parent), "checkpoint_sha256": runner._file_hash(checkpoint),
            "model_parameter_count": original.get("model_parameter_count"),
            "trainable_parameter_count": original.get("trainable_parameter_count"),
            "commands": commands,
        })
    expanded = []
    for spec in runs:
        for seed in args.eval_seeds:
            repeated = copy.deepcopy(spec)
            repeated["source_run_id"] = spec["run_id"]
            repeated["run_id"] = f"{spec['run_id']}__eval_seed{seed}"
            repeated["eval_seed"] = seed
            for split, command in repeated["commands"].items():
                command[command.index("--seed") + 1] = str(seed)
                command[command.index("--output") + 1] = str(
                    output / repeated["run_id"] / f"evaluation_{split}.json")
            expanded.append(repeated)
    runs = expanded
    identity = {"schema_version": 1, "config": {
        "mode": "saved_checkpoint_evaluation_only", "output_root": str(output),
        "source_manifest": str(source_manifest),
        "source_manifest_sha256": runner._file_hash(source_manifest),
        "source_identity": manifest["identity"],
        "code_sha256": runner.code_hash(),
        "evaluation_runner_sha256": runner._file_hash(Path(__file__)),
        "caches": caches, "evaluation": evaluation, "devices": args.devices,
        "eval_seeds": args.eval_seeds,
        "runs": runs,
    }}
    identity["fingerprint"] = runner._canonical_hash(identity)
    return {"identity": identity, "runs": runs}


def verify_inputs(identity):
    config = identity["config"]
    runner._verify_bound_inputs(identity, runner.REPO_ROOT)
    if runner._file_hash(Path(__file__)) != config["evaluation_runner_sha256"]:
        raise runner.ManifestConflict("Evaluation runner changed during evaluation")
    if runner._file_hash(Path(config["source_manifest"])) != config["source_manifest_sha256"]:
        raise runner.ManifestConflict("Source manifest changed during evaluation")
    checked = set()
    for spec in config["runs"]:
        checkpoint = Path(spec["output_dir"]) / "last.pt"
        if checkpoint in checked:
            continue
        checked.add(checkpoint)
        if runner._file_hash(checkpoint) != spec["checkpoint_sha256"]:
            raise runner.ManifestConflict(f"Source checkpoint changed: {checkpoint}")


def write_aggregate(output, manifest):
    """Average seeds equally, retaining per-seed reports and sample standard deviations."""
    groups = {}
    protocols = {}
    for state in manifest["runs"]:
        if state["status"] != "completed":
            raise ValueError("Cannot aggregate an incomplete evaluation")
        groups.setdefault(state["source_run_id"], []).append(state)
        for split in state["commands"]:
            report = json.loads(Path(state[f"{split}_report"]).read_text(encoding="utf-8"))
            fingerprint = report.get("generation_protocol_fingerprint")
            if not fingerprint:
                raise ValueError("Missing generation protocol fingerprint")
            key = (state["dataset"], split, state["eval_seed"])
            if key in protocols and protocols[key] != fingerprint:
                raise runner.ManifestConflict(f"Generation protocols differ between models: {key}")
            protocols[key] = fingerprint
    rows = []
    for source_id, states in groups.items():
        for split in states[0]["commands"]:
            row = {"source_run_id": source_id, "dataset": states[0]["dataset"],
                   "variant": states[0]["variant"], "training_seed": states[0]["seed"],
                   "split": split, "eval_seed_count": len(states),
                   "eval_seeds": ",".join(str(s["eval_seed"]) for s in states)}
            for scope, keys in (("sequence_macro", [k for k, _ in runner.METRIC_EXPORTS]),
                                ("spatial", list(states[0][f"{split}_metrics"]["spatial"])),
                                (None, ["countMAE_all_samples", "countW1_all_samples"])):
                for key in keys:
                    values = [(s[f"{split}_metrics"].get(scope) or {}).get(key) if scope
                              else s[f"{split}_metrics"].get(key) for s in states]
                    name = f"{scope}_{key}" if scope else key
                    valid = all(isinstance(v, (int, float)) for v in values)
                    row[f"{name}_mean"] = statistics.mean(values) if valid else None
                    row[f"{name}_std"] = (statistics.stdev(values)
                                               if valid and len(values) > 1 else None)
            rows.append(row)
    runner._atomic_json(output / "aggregate_summary.json", {
        "scope": "Equal-weight generation-seed means; sample std across seeds, not training variability or confidence intervals",
        "training_replicates": "Saved checkpoints only; training seeds are not pooled",
        "rows": rows,
    })
    temporary = output / "aggregate_summary.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output / "aggregate_summary.csv")


def validate_report(report, spec, split, identity):
    settings = identity["config"]["evaluation"]
    expected = {"seed": spec["eval_seed"], "cohort_seed": settings["cohort_seed"],
                "split": split, "sample_steps": settings["sample_steps"],
                "samples_per_condition": settings["samples_per_condition"],
                "max_examples": settings["max_examples"]}
    if any(report.get(key) != value for key, value in expected.items()):
        raise runner.ManifestConflict(f"Report settings differ from evaluation plan: {spec['run_id']} {split}")
    if not report.get("generation_protocol_fingerprint") or not report.get("generated_conditions"):
        raise ValueError("Missing generation protocol or empty evaluation report")


def run(args, plan):
    output = Path(plan["identity"]["config"]["output_root"])
    with runner._exclusive_manifest_lock(output):
        path = output / "manifest.json"
        if not args.resume and any(p.name != ".runner.lock" for p in output.iterdir()):
            raise FileExistsError(f"Use a new empty output root, or --resume: {output}")
        manifest = runner.open_manifest(path, plan["identity"], plan["runs"], resume=args.resume)
        if not args.resume:
            for state, spec in zip(manifest["runs"], plan["runs"]):
                state.update(copy.deepcopy(spec))
                state["log_path"] = str(output / spec["run_id"] / "runner.log")
        runner._save_manifest(path, manifest, output)
        verify_inputs(plan["identity"])
        for spec, state in zip(plan["runs"], manifest["runs"]):
            if state["status"] == "completed":
                for split in spec["commands"]:
                    report = Path(state[f"{split}_report"])
                    if runner._file_hash(report) != state[f"{split}_report_sha256"]:
                        raise runner.ManifestConflict(f"Saved report changed: {report}")
                continue
            try:
                for split, command in spec["commands"].items():
                    report_path = output / spec["run_id"] / f"evaluation_{split}.json"
                    # Reuse only reports recorded by this manifest, under identical identity.
                    if state.get(f"{split}_report") and report_path.is_file():
                        if runner._file_hash(report_path) != state.get(f"{split}_report_sha256"):
                            raise runner.ManifestConflict(f"Saved report changed: {report_path}")
                        continue
                    state["stage"] = f"evaluate:{split}"
                    verify_inputs(plan["identity"])
                    runner._run_timed_stage(command, spec, manifest, path, output,
                                            f"evaluate:{split}", args)
                    verify_inputs(plan["identity"])
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    validate_report(report, spec, split, plan["identity"])
                    state[f"{split}_metrics"] = runner.extract_report_metrics(report)
                    state[f"{split}_report"] = str(report_path)
                    state[f"{split}_report_sha256"] = runner._file_hash(report_path)
                    runner._save_manifest(path, manifest, output)
                state.update(status="completed", stage="completed", pid=None, error=None)
                state.pop("failed_at", None)
                runner._save_manifest(path, manifest, output)
            except BaseException as exc:
                state.update(status="failed", pid=None, error=f"{type(exc).__name__}: {exc}",
                             failed_at=runner._now())
                runner._save_manifest(path, manifest, output)
                raise
        write_aggregate(output, manifest)
    print(f"Evaluation complete: {output / 'aggregate_summary.csv'}")
    return 0


def main(argv=None):
    args = parse_args(argv)
    plan = build_plan(args)
    if args.plan_only:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return 0
    return run(args, plan)


if __name__ == "__main__":
    raise SystemExit(main())
