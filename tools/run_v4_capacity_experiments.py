"""Run the ordered V4 capacity comparison and evaluate each final checkpoint.

This runner intentionally uses one foreground subprocess at a time. Its manifest
binds the requested experiment to the code and cache indexes, so --resume cannot
silently continue a different experiment.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import signal
import threading
import time
from datetime import datetime, timezone
from typing import Any
from contextlib import contextmanager


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = Path("runs/v4_capacity_20261111")
DEFAULT_CACHES = {
    "mmbody": Path("data_cache/mmbody_fit50_mmwaveflow_v4_s48"),
    "own": Path("data_cache/single_person_v4_visibility_training"),
}
VARIANTS: dict[str, dict[str, Any]] = {
    "baseline": {"width": 192, "blocks": 6, "heads": 6, "inducing": 32, "local": False},
    "inducing64": {"width": 192, "blocks": 6, "heads": 6, "inducing": 64, "local": False},
    "inducing128": {"width": 192, "blocks": 6, "heads": 6, "inducing": 128, "local": False},
    "depth8": {"width": 192, "blocks": 8, "heads": 6, "inducing": 32, "local": False},
    "local": {"width": 192, "blocks": 6, "heads": 6, "inducing": 32, "local": True},
    "combined": {"width": 192, "blocks": 8, "heads": 6, "inducing": 64, "local": True},
}
METRIC_EXPORTS = (
    ("f1_10cm", "selection_f1_10cm"),
    ("chamfer_m", "chamfer_m"),
    ("count_mae", "count_absolute_error"),
    ("voxel_mass_tv_5cm", "voxel_mass_tv_5cm"),
    ("voxel_mass_tv_10cm", "voxel_mass_tv_10cm"),
    ("voxel_mass_tv_20cm", "voxel_mass_tv_20cm"),
    ("neighbor_fraction_w1_5cm", "neighbor_fraction_w1_5cm"),
    ("neighbor_fraction_w1_10cm", "neighbor_fraction_w1_10cm"),
    ("neighbor_fraction_w1_20cm", "neighbor_fraction_w1_20cm"),
)


class ManifestConflict(ValueError):
    """The existing run manifest does not describe this requested experiment."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _canonical_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def code_hash(repo_root: Path = REPO_ROOT) -> str:
    """Hash the runner and Python package sources used by training/evaluation."""
    paths = [Path(__file__).resolve()]
    package = repo_root / "radar_diffusion"
    paths.extend(sorted(package.rglob("*.py")))
    digest = hashlib.sha256()
    for path in paths:
        rel = path.relative_to(repo_root).as_posix()
        digest.update(rel.encode("utf-8") + b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _resolve_path(value: Path | str, repo_root: Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def _cache_info(path: Path, *, require_valid: bool) -> dict[str, Any]:
    index_path = path / "index.json"
    if not index_path.is_file():
        if require_valid:
            raise FileNotFoundError(f"Prepared cache index not found: {index_path}")
        return {"path": str(path), "index_path": str(index_path), "index_sha256": None,
                "train_nonempty": None, "val_nonempty": None, "test_nonempty": None}
    raw = index_path.read_bytes()
    try:
        index = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid cache index {index_path}: {exc}") from exc
    splits = index.get("splits", {})
    info = {
        "path": str(path),
        "index_path": str(index_path),
        "index_sha256": hashlib.sha256(raw).hexdigest(),
        "train_nonempty": bool(splits.get("train")),
        "val_nonempty": bool(splits.get("val")),
        "test_nonempty": bool(splits.get("test")),
    }
    if require_valid:
        if not info["train_nonempty"]:
            raise ValueError(f"Cache has no training split: {index_path}")
        if not info["test_nonempty"]:
            raise ValueError(f"Cache has no test split for final offline evaluation: {index_path}")
    return info


def _run_id(dataset: str, variant: str, seed: int) -> str:
    return f"{dataset}__{variant}__seed{seed}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run sequential V4 capacity experiments and fixed-protocol final evaluations"
    )
    parser.add_argument("--datasets", nargs="+", choices=tuple(DEFAULT_CACHES),
                        default=["mmbody", "own"])
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS),
                        default=list(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1234])
    parser.add_argument("--cache-mmbody", type=Path, default=DEFAULT_CACHES["mmbody"])
    parser.add_argument("--cache-own", type=Path, default=DEFAULT_CACHES["own"])
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--devices", nargs="+", default=["0", "1"],
                        help="CUDA device indexes; one device runs directly, multiple use torchrun + gloo")
    parser.add_argument("--epochs", type=int,
                        help="Override the epoch defaults for both datasets")
    parser.add_argument("--mmbody-epochs", type=int, help="Override the mmBody default of 50 epochs")
    parser.add_argument("--own-epochs", type=int, help="Override the own-data default of 15 epochs")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Per-rank batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--num-workers", type=int, default=4,
                        help="Dataloader workers per rank; 0 starves the GPU on shuffled sequence caches")
    parser.add_argument("--memory-sequences", type=int, default=8)
    parser.add_argument("--preload-data", action="store_true",
                        help="Preload training and selection splits into host memory")
    parser.add_argument("--max-examples", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--samples-per-condition", type=int, default=2)
    parser.add_argument("--sample-steps", type=int, default=50)
    parser.add_argument("--eval-seed", type=int, default=20261103)
    parser.add_argument("--cohort-seed", type=int, default=20261103)
    parser.add_argument("--plan-only", action="store_true",
                        help="Print the complete plan without creating files or starting commands")
    parser.add_argument("--resume", action="store_true",
                        help="Resume the matching manifest; completed runs are skipped")
    args = parser.parse_args(argv)
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("--datasets must not contain duplicates")
    if len(set(args.variants)) != len(args.variants):
        parser.error("--variants must not contain duplicates")
    if len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        parser.error("--seeds must be unique nonnegative integers")
    if not args.devices or len(set(args.devices)) != len(args.devices):
        parser.error("--devices must contain unique CUDA indexes")
    if any(not device.isdigit() for device in args.devices):
        parser.error("--devices expects CUDA device indexes such as 0 1")
    if (args.batch_size < 1 or args.lr <= 0 or args.warmup_steps < 0 or args.save_every < 1
            or args.num_workers < 0 or args.memory_sequences < 1):
        parser.error("batch size/lr/save interval must be positive; warmup/workers nonnegative; memory-sequences positive")
    if (args.max_examples < 1 or args.eval_batch_size < 1 or args.samples_per_condition < 1
            or args.sample_steps < 1):
        parser.error("offline evaluation limits, steps and sample counts must be positive")
    for value in (args.epochs, args.mmbody_epochs, args.own_epochs):
        if value is not None and value < 1:
            parser.error("epoch counts must be positive")
    return args


def _epochs_for(dataset: str, args: argparse.Namespace) -> int:
    dataset_override = args.mmbody_epochs if dataset == "mmbody" else args.own_epochs
    if dataset_override is not None:
        return dataset_override
    return args.epochs if args.epochs is not None else (50 if dataset == "mmbody" else 15)


def _train_common_args(spec: dict[str, Any], args: argparse.Namespace) -> list[str]:
    model = VARIANTS[spec["variant"]]
    values = [
        "--cache", spec["cache"], "--output", spec["output_dir"],
        "--architecture", "v4",
        "--width", str(model["width"]), "--blocks", str(model["blocks"]),
        "--heads", str(model["heads"]), "--inducing", str(model["inducing"]),
        "--diffusion-steps", "1000", "--noise-schedule", "cosine",
        "--epochs", str(spec["epochs"]), "--batch-size", str(args.batch_size),
        "--lr", str(args.lr), "--warmup-steps", str(args.warmup_steps),
        "--seed", str(spec["seed"]), "--ema-decay", "0.999",
        "--eval-every", "0", "--generation-eval-every", "0",
        "--save-every", str(args.save_every),
        "--num-workers", str(args.num_workers),
        "--memory-sequences", str(args.memory_sequences),
    ]
    if args.preload_data:
        values.append("--preload-data")
    if model["local"]:
        values.extend(("--v4-local-geometry", "--v4-local-neighbors", "16",
                       "--v4-local-chunk-size", "128", "--v4-local-gate-power", "2"))
    return values


def training_command(spec: dict[str, Any], args: argparse.Namespace,
                     *, repo_root: Path = REPO_ROOT, resume: bool = False) -> list[str]:
    common = _train_common_args(spec, args)
    last_checkpoint = Path(spec["output_dir"]) / "last.pt"
    if resume and last_checkpoint.is_file():
        common.extend(("--resume", str(last_checkpoint)))
    if len(args.devices) > 1:
        return [sys.executable, "-m", "torch.distributed.run", "--standalone",
                "--nproc-per-node", str(len(args.devices)), "--module", "radar_diffusion.train",
                *common, "--device", "cuda", "--dist-backend", "gloo"]
    return [sys.executable, "-m", "radar_diffusion.train", *common,
            "--device", "cuda:0", "--dist-backend", "gloo"]


def evaluation_command(spec: dict[str, Any], args: argparse.Namespace, split: str,
                       *, repo_root: Path = REPO_ROOT) -> list[str]:
    report_path = Path(spec["output_dir"]) / f"evaluation_{split}.json"
    return [sys.executable, "-m", "radar_diffusion.evaluate",
            "--cache", spec["cache"], "--checkpoint", str(Path(spec["output_dir"]) / "last.pt"),
            "--split", split, "--max-examples", str(args.max_examples),
            "--batch-size", str(args.eval_batch_size), "--sample-steps", str(args.sample_steps),
            "--samples-per-condition", str(args.samples_per_condition),
            "--seed", str(args.eval_seed), "--cohort-seed", str(args.cohort_seed),
            "--device", "cuda:0", "--output", str(report_path)]


def build_plan(args: argparse.Namespace, *, repo_root: Path = REPO_ROOT,
               require_caches: bool = False) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    caches = {
        "mmbody": _resolve_path(args.cache_mmbody, repo_root),
        "own": _resolve_path(args.cache_own, repo_root),
    }
    cache_info = {
        name: _cache_info(caches[name], require_valid=require_caches)
        for name in args.datasets
    }
    output_root = _resolve_path(args.output_root, repo_root)
    runs = []
    for dataset in args.datasets:
        for variant in args.variants:
            for seed in args.seeds:
                run_id = _run_id(dataset, variant, seed)
                spec = {
                    "run_id": run_id,
                    "dataset": dataset,
                    "variant": variant,
                    "seed": seed,
                    "cache": str(caches[dataset]),
                    "cache_index_sha256": cache_info[dataset]["index_sha256"],
                    "epochs": _epochs_for(dataset, args),
                    "output_dir": str(output_root / run_id),
                }
                spec["commands"] = {
                    "train": training_command(spec, args, repo_root=repo_root),
                    "evaluate_test": evaluation_command(spec, args, "test", repo_root=repo_root),
                    "evaluate_val_if_nonempty": evaluation_command(spec, args, "val", repo_root=repo_root),
                }
                runs.append(spec)
    config = {
        "datasets": list(args.datasets), "variants": list(args.variants), "seeds": list(args.seeds),
        "caches": cache_info,
        "output_root": str(output_root),
        "devices": list(args.devices),
        "training": {
            "epochs": {dataset: _epochs_for(dataset, args) for dataset in args.datasets},
            "batch_size_per_rank": args.batch_size, "lr": args.lr,
            "warmup_steps": args.warmup_steps, "save_every": args.save_every,
            "num_workers": args.num_workers, "memory_sequences": args.memory_sequences,
            "preload_data": args.preload_data,
            "diffusion_steps": 1000, "noise_schedule": "cosine", "ema_decay": 0.999,
            "training_validation": False,
        },
        "evaluation": {
            "split": "test", "max_examples": args.max_examples,
            "samples_per_condition": args.samples_per_condition,
            "sample_steps": args.sample_steps, "seed": args.eval_seed,
            "cohort_seed": args.cohort_seed, "batch_size": args.eval_batch_size,
            "validation_report_if_nonempty": True,
        },
        "variant_configs": {name: VARIANTS[name] for name in args.variants},
        "code_sha256": code_hash(repo_root),
    }
    identity = {"schema_version": 1, "config": config}
    identity["fingerprint"] = _canonical_hash(identity)
    return {"identity": identity, "cache_info": cache_info, "runs": runs}


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def open_manifest(path: Path, identity: dict[str, Any], runs: list[dict[str, Any]],
                  *, resume: bool) -> dict[str, Any]:
    if resume:
        if not path.is_file():
            raise FileNotFoundError(f"Cannot resume without manifest: {path}")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest.get("identity") != identity:
            raise ManifestConflict(
                "Requested datasets/configuration/code/cache index differ from the saved manifest"
            )
        saved_runs = {item["run_id"]: item for item in manifest.get("runs", [])}
        if set(saved_runs) != {item["run_id"] for item in runs}:
            raise ManifestConflict("Saved manifest run list differs from the requested plan")
        manifest["runs"] = [saved_runs[item["run_id"]] for item in runs]
        return manifest
    if path.exists():
        raise FileExistsError(f"Manifest already exists; pass --resume to continue: {path}")
    manifest = {
        "schema_version": 1,
        "created_at": _now(),
        "updated_at": _now(),
        "identity": identity,
        "runs": [dict(spec, status="pending", stage="pending", pid=None,
                       log_path=str(Path(spec["output_dir"]) / "runner.log"),
                       test_report=None, val_report=None, test_metrics=None, val_metrics=None,
                       model_parameter_count=None, trainable_parameter_count=None,
                       stage_elapsed_seconds={}, elapsed_seconds=0.0,
                       train_elapsed_seconds=0.0, error=None) for spec in runs],
    }
    _atomic_json(path, manifest)
    return manifest


def _metric_mean(mapping: Any, key: str) -> float | None:
    entry = mapping.get(key) if isinstance(mapping, dict) else None
    if isinstance(entry, dict):
        value = entry.get("mean")
    else:
        value = entry
    return float(value) if isinstance(value, (int, float)) else None


def extract_report_metrics(report: dict[str, Any]) -> dict[str, Any]:
    """Extract known metric paths; absent values remain null rather than zero."""
    generation = report.get("generation_validation") or {}
    sequence_macro = generation.get("sequence_macro") or {}
    spatial = report.get("spatial_metrics") or {}
    spatial_summary = spatial.get("metric_summary") or {}
    macro_values = {
        alias: _metric_mean(sequence_macro, metric_key)
        for alias, metric_key in METRIC_EXPORTS
    }
    spatial_keys = ("f1_10cm", "chamfer_m", "voxel_mass_tv_5cm", "voxel_mass_tv_10cm",
                    "voxel_mass_tv_20cm", "neighbor_fraction_w1_5cm",
                    "neighbor_fraction_w1_10cm", "neighbor_fraction_w1_20cm")
    spatial_values = {key: _metric_mean(spatial_summary, key) for key in spatial_keys}
    return {
        "sequence_macro": macro_values,
        "spatial": spatial_values,
        "countMAE_all_samples": report.get("countMAE"),
        "countW1_all_samples": report.get("countW1"),
        "selected_examples": report.get("selected_examples"),
        "generated_conditions": report.get("generated_conditions"),
        "checkpoint_step": report.get("checkpoint_step"),
    }


def _summary_payload(manifest: dict[str, Any]) -> dict[str, Any]:
    runs = []
    for state in manifest["runs"]:
        runs.append({key: value for key, value in state.items() if key != "commands"})
    return {
        "schema_version": 1,
        "manifest_fingerprint": manifest["identity"]["fingerprint"],
        "generated_at": _now(),
        "runs": runs,
    }


def write_summaries(output_root: Path, manifest: dict[str, Any]) -> None:
    _atomic_json(output_root / "summary.json", _summary_payload(manifest))
    fields = ["run_id", "dataset", "variant", "seed", "status", "stage", "checkpoint",
              "model_parameter_count", "trainable_parameter_count", "elapsed_seconds",
              "train_elapsed_seconds", "test_report", "val_report"]
    metric_columns = []
    for split in ("test", "val"):
        metric_columns.extend(f"{split}_sequence_macro_{alias}" for alias, _ in METRIC_EXPORTS)
        metric_columns.extend(f"{split}_spatial_{key}" for key in
                              ("f1_10cm", "chamfer_m", "voxel_mass_tv_5cm", "voxel_mass_tv_10cm",
                               "voxel_mass_tv_20cm", "neighbor_fraction_w1_5cm",
                               "neighbor_fraction_w1_10cm", "neighbor_fraction_w1_20cm"))
        metric_columns.extend((f"{split}_countMAE_all_samples", f"{split}_countW1_all_samples"))
    fields.extend(metric_columns)
    output_root.mkdir(parents=True, exist_ok=True)
    target = output_root / "summary.csv"
    temporary = target.with_name(target.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for state in manifest["runs"]:
            row = {
                "run_id": state["run_id"], "dataset": state["dataset"],
                "variant": state["variant"], "seed": state["seed"],
                "status": state.get("status"), "stage": state.get("stage"),
                "checkpoint": str(Path(state["output_dir"]) / "last.pt"),
                "model_parameter_count": state.get("model_parameter_count"),
                "trainable_parameter_count": state.get("trainable_parameter_count"),
                "elapsed_seconds": state.get("elapsed_seconds"),
                "train_elapsed_seconds": state.get("train_elapsed_seconds"),
                "test_report": state.get("test_report"), "val_report": state.get("val_report"),
            }
            for split in ("test", "val"):
                metrics = state.get(f"{split}_metrics") or {}
                for alias, _ in METRIC_EXPORTS:
                    row[f"{split}_sequence_macro_{alias}"] = (metrics.get("sequence_macro") or {}).get(alias)
                for key, value in (metrics.get("spatial") or {}).items():
                    row[f"{split}_spatial_{key}"] = value
                row[f"{split}_countMAE_all_samples"] = metrics.get("countMAE_all_samples")
                row[f"{split}_countW1_all_samples"] = metrics.get("countW1_all_samples")
            writer.writerow(row)
    os.replace(temporary, target)


def _save_manifest(path: Path, manifest: dict[str, Any], output_root: Path) -> None:
    manifest["updated_at"] = _now()
    _atomic_json(path, manifest)
    write_summaries(output_root, manifest)


@contextmanager
def _exclusive_manifest_lock(output_root: Path):
    """Protect the whole ordered run from a second simultaneous runner."""
    output_root.mkdir(parents=True, exist_ok=True)
    lock_path = output_root / ".runner.lock"
    try:
        import fcntl
    except ImportError as exc:  # pragma: no cover - runner is intended for Linux server use
        raise RuntimeError("The experiment runner lock requires Linux fcntl support") from exc
    with lock_path.open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another runner holds the experiment lock: {lock_path}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _command_env(spec: dict[str, Any], args: argparse.Namespace) -> dict[str, str]:
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(args.devices)
    return environment


def _run_stage(command: list[str], spec: dict[str, Any], manifest: dict[str, Any],
               manifest_path: Path, output_root: Path, stage: str,
               args: argparse.Namespace) -> None:
    state = next(item for item in manifest["runs"] if item["run_id"] == spec["run_id"])
    log_path = Path(state["log_path"])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    state.update(status="running", stage=stage, pid=None, error=None)
    _save_manifest(manifest_path, manifest, output_root)
    print(f"[{spec['run_id']}] stage={stage}; output tees to console and {log_path}", flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{_now()}] stage={stage} command={json.dumps(command)}\n")
        log.flush()
        process = subprocess.Popen(command, cwd=REPO_ROOT, env=_command_env(spec, args),
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, bufsize=1,
                                   start_new_session=(os.name != "nt"))

        def _pump_output() -> None:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                log.flush()
                try:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                except (BrokenPipeError, ValueError):
                    pass

        pump = threading.Thread(target=_pump_output, daemon=True)
        pump.start()
        try:
            state["pid"] = process.pid
            _save_manifest(manifest_path, manifest, output_root)
            return_code = process.wait()
        except BaseException:
            if process.poll() is None:
                if os.name != "nt":
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                else:
                    process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    if os.name != "nt":
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    else:
                        process.kill()
                    process.wait()
            state["pid"] = None
            try:
                _save_manifest(manifest_path, manifest, output_root)
            except Exception:
                pass
            raise
        finally:
            pump.join()
    state["pid"] = None
    _save_manifest(manifest_path, manifest, output_root)
    if return_code:
        print(f"[{spec['run_id']}] stage={stage} failed with exit code {return_code}", flush=True)
        raise subprocess.CalledProcessError(return_code, command)
    print(f"[{spec['run_id']}] stage={stage} completed", flush=True)


def _run_timed_stage(command: list[str], spec: dict[str, Any], manifest: dict[str, Any],
                     manifest_path: Path, output_root: Path, stage: str,
                     args: argparse.Namespace) -> None:
    state = next(item for item in manifest["runs"] if item["run_id"] == spec["run_id"])
    started = time.monotonic()
    try:
        _run_stage(command, spec, manifest, manifest_path, output_root, stage, args)
    finally:
        elapsed = time.monotonic() - started
        timings = state.setdefault("stage_elapsed_seconds", {})
        timings[stage] = float(timings.get(stage, 0.0)) + elapsed
        state["elapsed_seconds"] = float(state.get("elapsed_seconds", 0.0)) + elapsed
        if stage == "train":
            state["train_elapsed_seconds"] = float(state.get("train_elapsed_seconds", 0.0)) + elapsed
        _save_manifest(manifest_path, manifest, output_root)


def _load_model_parameter_counts(state: dict[str, Any], spec: dict[str, Any]) -> None:
    config_path = Path(spec["output_dir"]) / "config.json"
    if not config_path.is_file():
        return
    config = json.loads(config_path.read_text(encoding="utf-8"))
    state["model_parameter_count"] = config.get("model_parameter_count")
    state["trainable_parameter_count"] = config.get("trainable_parameter_count")


def _verify_bound_inputs(identity: dict[str, Any], repo_root: Path) -> None:
    """Recheck small code/index files before each stage so a live sync cannot mix runs."""
    config = identity["config"]
    actual_code_hash = code_hash(repo_root)
    if actual_code_hash != config["code_sha256"]:
        raise ManifestConflict("Runner or project code changed after this experiment manifest was created")
    for dataset, expected in config["caches"].items():
        current = _cache_info(Path(expected["path"]), require_valid=True)
        if current["index_sha256"] != expected["index_sha256"]:
            raise ManifestConflict(f"Cache index changed after the manifest was created: {dataset}")


def run(args: argparse.Namespace, *, repo_root: Path = REPO_ROOT) -> int:
    plan = build_plan(args, repo_root=repo_root, require_caches=True)
    identity, runs = plan["identity"], plan["runs"]
    output_root = Path(identity["config"]["output_root"])
    with _exclusive_manifest_lock(output_root):
        if not args.resume:
            for spec in runs:
                run_dir = Path(spec["output_dir"])
                if run_dir.exists() and any(run_dir.iterdir()):
                    raise FileExistsError(
                        f"Fresh run output already contains files: {run_dir}; use --resume only with its manifest"
                    )
        manifest_path = output_root / "manifest.json"
        manifest = open_manifest(manifest_path, identity, runs, resume=args.resume)
        _save_manifest(manifest_path, manifest, output_root)

        for spec in runs:
            state = next(item for item in manifest["runs"] if item["run_id"] == spec["run_id"])
            if state.get("status") == "completed":
                continue
            # A prior runner may have stopped between stages. last.pt, when present,
            # is the train module's resumable state and is always preferred.
            try:
                checkpoint = Path(spec["output_dir"]) / "last.pt"
                _verify_bound_inputs(identity, repo_root)
                _run_timed_stage(
                    training_command(spec, args, repo_root=repo_root, resume=checkpoint.is_file()),
                    spec, manifest, manifest_path, output_root, "train", args)
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"Training finished without checkpoint: {checkpoint}")
                _load_model_parameter_counts(state, spec)
                _save_manifest(manifest_path, manifest, output_root)
                for split in ("test", "val"):
                    if split == "val" and not plan["cache_info"][spec["dataset"]]["val_nonempty"]:
                        continue
                    report_path = Path(spec["output_dir"]) / f"evaluation_{split}.json"
                    _verify_bound_inputs(identity, repo_root)
                    _run_timed_stage(
                        evaluation_command(spec, args, split, repo_root=repo_root),
                        spec, manifest, manifest_path, output_root, f"evaluate:{split}", args)
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    state[f"{split}_report"] = str(report_path)
                    state[f"{split}_metrics"] = extract_report_metrics(report)
                    _save_manifest(manifest_path, manifest, output_root)
                state.update(status="completed", stage="completed", pid=None, error=None)
                _save_manifest(manifest_path, manifest, output_root)
            except BaseException as exc:
                state.update(status="failed", stage=state.get("stage", "unknown"), pid=None,
                             error=f"{type(exc).__name__}: {exc}", failed_at=_now())
                _save_manifest(manifest_path, manifest, output_root)
                raise
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    plan = build_plan(args, require_caches=False)
    if args.plan_only:
        print(json.dumps(plan, indent=2, ensure_ascii=False, sort_keys=True))
        return 0
    # Rebuild with strict cache checks before creating the manifest/output tree.
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
