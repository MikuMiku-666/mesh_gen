#!/usr/bin/env python3
"""Export V4-cosine synthetic radar clouds for mm-smpl V6 evaluation.

For each selected cache sequence this writes an mm-smpl-compatible tree:

    <output-root>/<set>/<sequence>/pointcloud/pcdata_aligned.csv
    <output-root>/<set>/<sequence>/smpl/smpl.json          (cloned from source)
    <output-root>/<set>/<sequence>/calibration/...         (cloned when present)

plus one ``split.json`` (smpl_sequence_split_v2) under the output root.  The
manifest lists every exported sequence in the ``test`` group because
eval_smpl.py only evaluates the test members; train/val stay empty.

Sets are declared as ``pred:<seed>`` or ``gt:<seed>``.  ``pred`` draws the
learned count head, ``gt`` forces the real measured point count.  Several
``pred`` sets with different seeds give a variance estimate; ``gt`` is the
count-oracle reference.

Pipeline per frame: diffusion sample -> world renormalization -> train-only
occupancy motif resampling (grid quantization) -> V4-bound VelocityBranch
(geometric surface prior + learned residual, CSV V convention).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from radar_diffusion.data import (  # noqa: E402
    RadarFrameDataset,
    collate_frames,
    relative_to_world,
    world_to_relative,
)
from radar_diffusion.evaluation_protocol import condition_seed  # noqa: E402
from radar_diffusion.grid_occupancy import OccupancyBank  # noqa: E402
from radar_diffusion.sampling_grid import SamplingGrid, grid_profile  # noqa: E402
from radar_diffusion.train import (  # noqa: E402
    load_model_checkpoint,
    make_generator,
    model_geometry_kwargs,
    resolve_device,
)
from radar_diffusion.velocity import file_digest, load_velocity_branch  # noqa: E402
from tools.visualize_generation import _validate_checkpoint_cache  # noqa: E402

CONDITION_FIELDS = (
    "global_feature",
    "joint_tokens",
    "surface_tokens",
    "geometry_tokens",
    "anchor_positions",
    "count_feature",
)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, required=True, help="V4 training cache root")
    parser.add_argument("--checkpoint", type=Path, required=True, help="V4 XYZ checkpoint, e.g. runs/v4_s48_ddp_b128_cosine/best_generated.pt")
    parser.add_argument("--velocity-checkpoint", type=Path,
                        help="VelocityBranch trained with --checkpoint; omit to write zero V (pipeline smoke only)")
    parser.add_argument("--source-data-root", type=Path, required=True,
                        help="Real mm-smpl dataset root to clone smpl.json/calibration and timestamps from")
    parser.add_argument("--source-split-manifest", type=Path, required=True,
                        help="Original checkpoints/smpl/dataset_split.json")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--sequences", nargs="+", help="Optional subset of sequence names")
    parser.add_argument("--sequences-file", type=Path,
                        help="Optional file with one sequence name per line (# comments allowed)")
    parser.add_argument("--sets", default="pred:20261112,pred:20261113,pred:20261114,gt:20261112",
                        help="Comma list of pred:<seed> or gt:<seed>")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--solver", choices=("ddim", "dpmpp_2m"), default="ddim")
    parser.add_argument("--batch-size", type=int, default=8, help="Frames per diffusion sample call")
    parser.add_argument("--grid-profile", default="training-audit")
    parser.add_argument("--origin", nargs=3, type=float, default=[0.0, 0.0, 2.404],
                        help="Sampling-grid CSV origin in metres")
    parser.add_argument("--occupancy-bank", default="runs/single_person_v3_velocity/occupancy/train_motifs_v1.npz",
                        help="Train-only motif bank; pass an empty string to skip occupancy resampling")
    parser.add_argument("--resample-max-move", type=float, default=0.12)
    parser.add_argument("--velocity-output", choices=("mean", "sample"), default="mean")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true", help="Skip sequences whose CSV already exists")
    args = parser.parse_args(argv)
    if args.steps < 1 or args.batch_size < 1:
        parser.error("--steps and --batch-size must be positive")
    if not 0 < args.resample_max_move:
        parser.error("--resample-max-move must be positive")
    bank_path = str(args.occupancy_bank).strip()
    args.occupancy_bank = Path(bank_path) if bank_path else None
    if args.occupancy_bank is not None and not args.occupancy_bank.is_file():
        parser.error(f"Occupancy bank not found: {args.occupancy_bank}")
    if args.sequences_file is not None:
        names = [line.strip() for line in args.sequences_file.read_text(encoding="utf-8").splitlines()]
        names = [name for name in names if name and not name.startswith("#")]
        args.sequences = list(dict.fromkeys((args.sequences or []) + names))
    if args.velocity_checkpoint is None:
        print("WARNING: no --velocity-checkpoint; writing V=0 (smoke mode)", flush=True)
    return args


def parse_sets(spec: str) -> list[tuple[str, str, int]]:
    result = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            mode, seed_text = item.split(":", 1)
            seed = int(seed_text)
        except ValueError as exc:
            raise ValueError(f"Invalid set specification {item!r}") from exc
        if mode not in ("pred", "gt"):
            raise ValueError(f"Unknown count mode {mode!r}")
        result.append((f"{mode}_s{seed}", mode, seed))
    if not result:
        raise ValueError("--sets is empty")
    names = [name for name, _, _ in result]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate set names in --sets")
    return result


def read_timestamps(path: Path) -> list[str]:
    stamps = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                raise ValueError(f'Blank CSV row would shift alignment: {path}')
            stamp = line.split(",", 1)[0]
            if not np.isfinite(float(stamp)):
                raise ValueError(f'Invalid timestamp: {path}')
            stamps.append(stamp)
    return stamps


def collect_sequences(args: argparse.Namespace):
    datasets = {
        split: RadarFrameDataset(args.cache, split, memory_sequences=2, include_velocity=False)
        for split in args.splits
    }
    available: dict[str, tuple[RadarFrameDataset, str]] = {}
    for split, dataset in datasets.items():
        for name in dataset.names:
            if name in available:
                raise ValueError(f"Sequence {name} appears in several splits")
            available[name] = (dataset, split)
    if args.sequences:
        missing = [name for name in args.sequences if name not in available]
        if missing:
            raise ValueError(f"Sequences not found in requested splits: {missing[:5]}")
        selected = list(args.sequences)
    else:
        selected = sorted(available)
    source = json.loads(args.source_split_manifest.read_text(encoding='utf-8-sig'))
    test_names = set(source.get('groups', {}).get('test', []))
    train_names = set(next(iter(datasets.values())).index['splits']['train'])
    if not selected or set(selected) - test_names or set(selected) & train_names:
        raise ValueError('Select nonempty V6 test members outside mesh-gen train')
    return datasets, available, selected


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(temporary, path)


def write_manifest(args: argparse.Namespace, sequences: list[str]) -> Path:
    state = json.loads(Path(args.source_split_manifest).read_text(encoding="utf-8-sig"))
    source_format = state.get("format")
    if source_format not in ("smpl_sequence_split_v2", "smpl_subject_split_v1"):
        raise ValueError("Unsupported source split manifest")
    actions = state.get("actions")
    if not isinstance(actions, dict):
        raise ValueError("Source manifest has no actions map")
    missing = [name for name in sequences if name not in actions]
    if missing:
        raise ValueError(f"Source manifest lacks actions for: {missing[:5]}")
    manifest = dict(state)
    if source_format == "smpl_subject_split_v1":
        if not set(sequences).issubset(state["groups"]["test"]):
            raise ValueError("Subject holdout export requires test recordings")
        # The pose evaluator reads a test-only sequence manifest for these exported inputs.
        manifest["format"] = "smpl_sequence_split_v2"
        manifest.pop("subjects")
    manifest["groups"] = {"train": [], "val": [], "test": list(sequences)}
    manifest["actions"] = {name: actions[name] for name in sequences}
    for key in ("reserved_train", "posttrain_protocol", "posttrain_replay"):
        manifest.pop(key, None)
    path = Path(args.output_root) / "split.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Existing output split differs; use a new output root')
    atomic_json(path, manifest)
    return path


def slice_condition(encoded, index: int) -> SimpleNamespace:
    return SimpleNamespace(**{
        field: getattr(encoded, field)[index:index + 1] for field in CONDITION_FIELDS
        if hasattr(encoded, field)
    })


def format_row(timestamp: str, coords: np.ndarray, velocity: np.ndarray) -> str:
    if len(coords) == 0:
        return timestamp
    values = np.concatenate((coords[:, 0], coords[:, 1], coords[:, 2], velocity))
    return timestamp + "," + ",".join(f"{value:.6f}" for value in values)


def export_sequence(
    *,
    args: argparse.Namespace,
    set_name: str,
    count_mode: str,
    set_seed: int,
    dataset: RadarFrameDataset,
    split: str,
    sequence: str,
    model,
    branch,
    xyz_scale: float,
    grid: SamplingGrid,
    bank: OccupancyBank | None,
    device: torch.device,
) -> dict[str, Any]:
    sequence_root = Path(args.output_root) / set_name / sequence
    csv_path = sequence_root / "pointcloud" / "pcdata_aligned.csv"
    source_root = Path(args.source_data_root) / sequence
    source_csv = source_root / "pointcloud" / "pcdata_aligned.csv"
    source_smpl = source_root / "smpl" / "smpl.json"
    if not source_csv.is_file() or not source_smpl.is_file():
        raise FileNotFoundError(f"Source sequence is incomplete: {source_root}")
    completion_path = sequence_root / 'export_complete.json'
    if args.resume and completion_path.is_file():
        record = json.loads(completion_path.read_text(encoding='utf-8'))
        if (csv_path.is_file() and file_digest(csv_path) == record['csv_sha256']
                and (sequence_root / 'smpl' / 'smpl.json').is_file()
                and file_digest(source_smpl) == record['smpl_sha256']
                and file_digest(sequence_root / 'smpl' / 'smpl.json') == record['smpl_sha256']
                and file_digest(source_csv) == record['source_csv_sha256']):
            return record
        raise ValueError(f'{sequence}: completed export changed; use a new output root')

    data = dataset._load(sequence)
    timestamps = read_timestamps(source_csv)
    frame_count = len(timestamps)
    if frame_count != len(data["timestamps"]):
        raise ValueError(f"{sequence}: source CSV frames {frame_count} != cache frames {len(data['timestamps'])}")
    if not np.array_equal(np.asarray(timestamps, dtype=np.float64), data['timestamps']):
        raise ValueError(f'{sequence}: source/cache timestamps differ')
    labels = json.loads(source_smpl.read_text(encoding='utf-8-sig'))['frames']
    if len(labels) != frame_count or any(f.get('frame_index') != i for i, f in enumerate(labels)):
        raise ValueError(f'{sequence}: SMPL row/frame alignment differs')
    centers = np.asarray(data["centers"], dtype=np.int64)
    if (len(np.unique(centers)) != len(centers) or (centers < 0).any()
            or (centers >= frame_count).any()
            or not np.array_equal(data['frame_indices'][centers], centers)):
        raise ValueError(f'{sequence}: invalid cache row/frame alignment')
    frame_to_local = {int(frame): local for local, frame in enumerate(centers)}
    sequence_position = dataset.names.index(sequence)
    base = dataset.cumulative[sequence_position - 1] if sequence_position else 0
    item_indices = [base + frame_to_local[frame] for frame in sorted(frame_to_local)]

    rows: list[tuple[np.ndarray, np.ndarray] | None] = [None] * frame_count
    count_values: list[int] = []
    displacement: list[float] = []
    for offset in tqdm(range(0, len(item_indices), args.batch_size),
                       desc=f"{set_name} {sequence}", unit="batch", leave=False):
        block = item_indices[offset:offset + args.batch_size]
        items = [dataset[index] for index in block]
        batch = collate_frames(items)
        batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value
                 for key, value in batch.items()}
        first_frame = int(items[0]["frame_index"])
        generator = make_generator(device, condition_seed(set_seed, f"{sequence}:{first_frame}:cloud", 0))
        counts = batch["counts"].to(device) if count_mode == "gt" else None
        if counts is not None and int(counts.max()) > int(model.config.max_points):
            raise ValueError(f"{sequence}: GT count {int(counts.max())} exceeds checkpoint cap")
        with torch.no_grad():
            result = model.sample(batch["features"], counts=counts, steps=args.steps,
                                  solver=args.solver, generator=generator,
                                  **model_geometry_kwargs(batch))
            encoded = (model._prepare_condition(batch["features"], **model_geometry_kwargs(batch))
                       if branch is not None else None)
        for i, item in enumerate(items):
            frame = int(item["frame_index"])
            center = item["center"].numpy()
            mask = result["mask"][i]
            cloud = result["points"][i][mask].cpu().numpy()
            if not np.isfinite(cloud).all() or len(cloud) != int(result["counts"][i]):
                raise ValueError(f"{sequence}/{frame}: invalid generated cloud")
            world = relative_to_world(cloud, center, xyz_scale)
            if bank is not None:
                resampled = bank.resample(
                    grid, world,
                    seed=condition_seed(set_seed, f"{sequence}:{frame}:occupancy", 0),
                    max_move_m=args.resample_max_move,
                )
                coords = np.asarray(resampled["points"], dtype=np.float64)
                displacement.extend(np.asarray(resampled["displacement_m"]).tolist())
            else:
                coords = np.asarray(grid.project(world)["points"], dtype=np.float64)
            if len(coords) == 0:
                rows[frame] = (coords, np.zeros(0))
                count_values.append(0)
                continue
            if branch is None:
                velocity = np.zeros(len(coords), dtype=np.float64)
            else:
                relative = world_to_relative(coords, center, xyz_scale).astype(np.float32)
                points_tensor = torch.from_numpy(relative)[None].to(device)
                with torch.no_grad():
                    parameters = branch(points_tensor, slice_condition(encoded, i),
                                        batch["surface_features"][i:i + 1])
                    if args.velocity_output == "mean":
                        predicted = branch.mean(parameters)[0]
                    else:
                        ones = torch.ones((1, len(coords)), dtype=torch.bool, device=device)
                        predicted = branch.sample(
                            parameters, ones,
                            make_generator(device, condition_seed(set_seed, f"{sequence}:{frame}:V", 0)),
                        )[0]
                velocity = predicted.detach().cpu().numpy().astype(np.float64)
                if not np.isfinite(velocity).all():
                    raise ValueError(f"{sequence}/{frame}: nonfinite predicted V")
            rows[frame] = (coords, velocity)
            count_values.append(len(coords))

    target_dir = sequence_root / "pointcloud"
    target_dir.mkdir(parents=True, exist_ok=True)
    temporary = csv_path.with_name(csv_path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        for frame in range(frame_count):
            row = rows[frame]
            if row is None:
                handle.write(timestamps[frame] + "\n")
            else:
                handle.write(format_row(timestamps[frame], row[0], row[1]) + "\n")
    os.replace(temporary, csv_path)

    (sequence_root / "smpl").mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_smpl, sequence_root / "smpl" / "smpl.json")
    calibration = source_root / "calibration"
    if calibration.is_dir():
        shutil.copytree(calibration, sequence_root / "calibration", dirs_exist_ok=True)

    record = {
        "sequence": sequence,
        "split": split,
        "frames": frame_count,
        "generated_frames": len(item_indices),
        "empty_frames": frame_count - len(item_indices),
        "mean_count": float(np.mean(count_values)) if count_values else 0.0,
        "median_count": float(np.median(count_values)) if count_values else 0.0,
        "min_count": int(np.min(count_values)) if count_values else 0,
        "max_count": int(np.max(count_values)) if count_values else 0,
        "mean_grid_displacement_m": float(np.mean(displacement)) if displacement else None,
        'csv_sha256': file_digest(csv_path),
        'source_csv_sha256': file_digest(source_csv),
        'smpl_sha256': file_digest(source_smpl),
    }
    atomic_json(completion_path, record)
    return record


def main(argv=None) -> int:
    args = parse_args(argv)
    sets = parse_sets(args.sets)
    device = resolve_device(args.device)
    model, checkpoint, normalization = load_model_checkpoint(args.checkpoint, device)
    xyz_scale = float(normalization["xyz_scale"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    branch = None
    velocity_sha = None
    if args.velocity_checkpoint is not None:
        branch, velocity_payload = load_velocity_branch(args.velocity_checkpoint, args.checkpoint, device)
        if (branch.config.positive_direction != 'away' or branch.config.csv_units_per_mps != 1
                or velocity_payload['cache_index_sha256'] != file_digest(args.cache / 'index.json')):
            raise ValueError('Velocity checkpoint must match the cache and use away-positive m/s')
        velocity_sha = file_digest(args.velocity_checkpoint)

    datasets, available, sequences = collect_sequences(args)
    _validate_checkpoint_cache(model, checkpoint, normalization, datasets[args.splits[0]].index)

    grid = SamplingGrid(grid_profile(args.grid_profile, tuple(args.origin)))
    bank = None
    if args.occupancy_bank:
        bank = OccupancyBank.load(args.occupancy_bank)
        bank.check_grid(grid)
        fitted = {entry['sequence'] for entry in bank.metadata['accepted_frames']}
        if fitted & set(sequences):
            raise ValueError('Occupancy bank contains evaluation sequences')

    manifest_path = write_manifest(args, sequences)
    print(f"manifest: {manifest_path} ({len(sequences)} sequences)", flush=True)

    metadata = {
        "format": "v6_synthetic_export_v2",
        "cache": str(Path(args.cache).resolve()),
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": file_digest(args.checkpoint),
        "cache_index_sha256": file_digest(args.cache / 'index.json'),
        "source_split_sha256": file_digest(args.source_split_manifest),
        "occupancy_bank_sha256": file_digest(args.occupancy_bank) if bank else None,
        "velocity_checkpoint": str(Path(args.velocity_checkpoint).resolve()) if args.velocity_checkpoint else None,
        "velocity_checkpoint_sha256": velocity_sha,
        "steps": args.steps,
        "batch_size": args.batch_size,
        "solver": args.solver,
        "grid_profile": args.grid_profile,
        "grid_origin_csv_m": list(args.origin),
        "occupancy_bank": str(Path(args.occupancy_bank).resolve()) if args.occupancy_bank else None,
        "resample_max_move_m": args.resample_max_move,
        "velocity_output": args.velocity_output if branch is not None else "zero",
        "source_data_root": str(Path(args.source_data_root).resolve()),
        "source_split_manifest": str(Path(args.source_split_manifest).resolve()),
        "sequences": sequences,
        "sets": {},
    }

    for set_name, count_mode, set_seed in sets:
        set_root = Path(args.output_root) / set_name
        set_root.mkdir(parents=True, exist_ok=True)
        identity = {key: value for key, value in metadata.items() if key != 'sets'}
        identity.update(set=set_name, count_mode=count_mode, seed=set_seed)
        identity_path = set_root / 'export_identity.json'
        if identity_path.exists():
            if json.loads(identity_path.read_text(encoding='utf-8')) != identity or not args.resume:
                raise ValueError(f'{set_name}: existing export; use --resume with identical settings or a new root')
        elif any(set_root.iterdir()):
            raise ValueError(f'{set_name}: legacy/incomplete identity; use a new output root')
        atomic_json(identity_path, identity)
        stats = []
        for sequence in sequences:
            dataset, split = available[sequence]
            record = export_sequence(
                args=args, set_name=set_name, count_mode=count_mode, set_seed=set_seed,
                dataset=dataset, split=split, sequence=sequence,
                model=model, branch=branch, xyz_scale=xyz_scale,
                grid=grid, bank=bank, device=device,
            )
            stats.append(record)
            print(f"[{set_name}] {sequence}: {record}", flush=True)
        metadata["sets"][set_name] = {"count_mode": count_mode, "seed": set_seed, "sequences": stats}
        atomic_json(set_root / 'export_meta.json', dict(identity=identity, sequences=stats))

    # Separate process reports avoid overwriting another GPU worker's metadata.
    atomic_json(Path(args.output_root) / ('export_meta_' + '_'.join(s[0] for s in sets) + '.json'), metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
