"""Explicit training entry point for the single-frame radar generator.

Training is never started on import. Run with ``python -m radar_diffusion.train``.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import sys
from time import perf_counter
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm
from torch.utils.data import DataLoader

from radar_diffusion.data import RadarFrameDataset, collate_frames
from radar_diffusion.sampling import FullEpochBatchSampler
from radar_diffusion.evaluation_protocol import DEFAULT_SEED

_V4_LOCAL_DEFAULTS = dict(local_geometry=False, local_neighbors=16,
                          local_chunk_size=128, local_gate_power=2.0)


def checkpoint_model_config(config) -> dict[str, Any]:
    """Preserve the identity of old schedules and disabled V4 local branches."""
    values = asdict(config)
    if values.get('noise_schedule') == 'linear':
        del values['noise_schedule']
    if (values.get('architecture') == 'radar_visibility_v4'
            and all(values.get(k, default) == default for k, default in _V4_LOCAL_DEFAULTS.items())):
        for key in _V4_LOCAL_DEFAULTS:
            values.pop(key, None)
    return values


def resolve_device(spec: str) -> torch.device:
    """Resolve auto/cpu/cuda/mps or a registered vendor accelerator."""
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(getattr(torch.backends, "mps", None), "is_available", None)
        if callable(mps) and mps():
            return torch.device("mps")
        try:
            private_name = torch._C._get_privateuse1_backend_name()
        except (AttributeError, RuntimeError):
            private_name = None
        private_backend = getattr(torch.backends, private_name, None) if private_name else None
        available = getattr(private_backend, "is_available", None)
        if private_name and private_name != "privateuseone" and callable(available) and available():
            return torch.device(private_name)
        return torch.device("cpu")
    try:
        device = torch.device(spec)
    except (TypeError, RuntimeError) as exc:
        raise ValueError(f"Invalid device {spec!r}") from exc
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"CUDA device {spec!r} requested, but CUDA is unavailable")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {device.index} is unavailable")
    if device.type == "mps":
        mps = getattr(getattr(torch.backends, "mps", None), "is_available", None)
        if not callable(mps) or not mps():
            raise ValueError("MPS requested, but MPS is unavailable")
    if device.type not in {"cpu", "cuda", "mps"}:
        private_name = None
        try:
            private_name = torch._C._get_privateuse1_backend_name()
        except (AttributeError, RuntimeError):
            pass
        registered_backend = getattr(torch.backends, device.type, None)
        is_registered_private = device.type in {"privateuseone", private_name}
        if not is_registered_private and registered_backend is None:
            raise ValueError(
                f"Unsupported device backend {device.type!r}; use auto, cpu, cuda, mps, "
                "or a registered PyTorch backend"
            )
        available = getattr(registered_backend, "is_available", None)
        if callable(available) and not available():
            raise ValueError(f"Device backend {device.type!r} is registered but unavailable")
    return device


def _init_distributed(args) -> dict[str, Any] | None:
    """Initialize torch.distributed when launched by torchrun with >1 process."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return None
    if not dist.is_available():
        raise RuntimeError("torch.distributed is unavailable; cannot start multi-process training")
    local_rank = args.local_rank
    if local_rank is None:
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "auto" or args.device == "cuda" or args.device.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise ValueError("Distributed CUDA training requested, but CUDA is unavailable")
        if not 0 <= local_rank < torch.cuda.device_count():
            raise ValueError(
                f"LOCAL_RANK {local_rank} is outside available CUDA device count "
                f"{torch.cuda.device_count()}"
            )
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(local_rank)
        expected = f"cuda:{local_rank}"
        if args.device.startswith("cuda:") and args.device != expected:
            print(
                f"Ignoring --device {args.device}; distributed rank {local_rank} uses {expected}",
                flush=True,
            )
    else:
        raise ValueError("Distributed training supports --device auto, cuda, cuda:N, or cpu")
    backend = args.dist_backend
    if backend == "auto":
        backend = (
            "nccl"
            if device.type == "cuda" and dist.is_nccl_available()
            else "gloo"
        )
    if backend == "nccl" and device.type != "cuda":
        raise ValueError("The nccl backend requires CUDA devices")
    if backend == "gloo" and device.type == "cuda":
        print("Warning: gloo with CUDA tensors is slow; use nccl when available", flush=True)
    dist.init_process_group(backend=backend, timeout=timedelta(minutes=args.dist_timeout_minutes))
    rank = dist.get_rank()
    actual_world_size = dist.get_world_size()
    if actual_world_size != world_size:
        raise RuntimeError(
            f"WORLD_SIZE={world_size} disagrees with initialized world size {actual_world_size}"
        )
    return dict(device=device, rank=rank, world_size=world_size,
                local_rank=local_rank, backend=backend)


class _DDPTrainingModule(torch.nn.Module):
    """Expose ``model.loss`` as a tensor forward so DDP owns the reducer.

    DDP expects a tensor (or tuple of tensors) from forward; the scalar loss is
    returned and the full diagnostic dict is kept for rank-0 logging.
    """

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model
        self.last_losses = None

    def forward(self, features, points, mask, counts, generator=None, **condition_kwargs):
        losses = self.model.loss(
            features, points, mask, counts,
            generator=generator, **condition_kwargs,
        )
        self.last_losses = losses
        return losses["loss"]


def load_checkpoint_file(path: str | Path) -> dict[str, Any]:
    """Load a trusted, user-owned local checkpoint (which contains optimizer/RNG state)."""
    # The full training checkpoint is a local artifact created by this project and
    # includes Python/NumPy optimizer state, so it requires weights_only=False.
    # Never use this helper for checkpoints from an untrusted source.
    try:
        payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    except TypeError:  # compatibility with older PyTorch releases
        payload = torch.load(Path(path), map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint {path} must contain a dictionary")
    return payload


def create_model(config_values: dict[str, Any]):
    if config_values.get('architecture') == 'radar_temporal_v5':
        from radar_diffusion.model_v5 import ModelConfigV5, TemporalGeneratorV5
        return TemporalGeneratorV5(ModelConfigV5(**config_values))
    if config_values.get('architecture') == 'radar_visibility_v4':
        from radar_diffusion.model_v4 import ModelConfigV4, SingleFrameGeneratorV4
        return SingleFrameGeneratorV4(ModelConfigV4(**config_values))
    if config_values.get('architecture') == 'radar_density_v3':
        from radar_diffusion.model_v3 import ModelConfigV3, SingleFrameGeneratorV3
        return SingleFrameGeneratorV3(ModelConfigV3(**config_values))
    if config_values.get('architecture') == 'radar_geometry_v2':
        from radar_diffusion.model_v2 import ModelConfigV2, SingleFrameGeneratorV2
        return SingleFrameGeneratorV2(ModelConfigV2(**config_values))
    from radar_diffusion.model import ModelConfig, SingleFrameGenerator

    config = ModelConfig(**config_values)
    return SingleFrameGenerator(config)


def model_geometry_kwargs(batch: dict[str, Any]) -> dict[str, Any]:
    from .data import MODEL_CONDITION_KEYS
    return {key: batch[key] for key in MODEL_CONDITION_KEYS if key in batch}


def subset_geometry_kwargs(batch, indices):
    return {key: value.index_select(0, indices) for key,value in model_geometry_kwargs(batch).items()}


def load_model_checkpoint(path: str | Path, device: torch.device):
    checkpoint = load_checkpoint_file(path)
    config = checkpoint.get("model_config", checkpoint.get("config"))
    if not isinstance(config, dict):
        raise ValueError("Checkpoint is missing its model config")
    model = create_model(config)
    if config.get('architecture') in ('radar_visibility_v4', 'radar_temporal_v5') and not checkpoint.get('physics'):
        raise ValueError('V4/V5 checkpoint missing physics provenance')
    weights = checkpoint.get('ema_state_dict')
    if weights is None:
        weights = checkpoint.get("model_state_dict", checkpoint.get("model_state"))
    if weights is None:
        raise ValueError("Checkpoint is missing model weights")
    model.load_state_dict(weights)
    model.to(device)
    model.eval()
    normalization = checkpoint.get("normalization")
    if not isinstance(normalization, dict):
        raise ValueError("Checkpoint is missing feature/XYZ normalization")
    _validate_normalization(normalization, int(config["feature_dim"]))
    if config.get('architecture') in ('radar_density_v3', 'radar_visibility_v4', 'radar_temporal_v5') and not math.isclose(
            config['xyz_scale'], normalization['xyz_scale'], rel_tol=0, abs_tol=1e-7):
        raise ValueError('V3 local-density XYZ scale differs from checkpoint normalization')
    return model, checkpoint, normalization


def _validate_normalization(value: dict[str, Any], feature_dim: int) -> None:
    try:
        mean = np.asarray(value["feature_mean"], dtype=np.float64)
        scale = np.asarray(value["feature_scale"], dtype=np.float64)
        xyz_scale = float(value["xyz_scale"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("normalization must contain feature_mean, feature_scale, and xyz_scale") from exc
    if (mean.shape != (feature_dim,) or scale.shape != (feature_dim,)
            or not np.isfinite(mean).all() or not np.isfinite(scale).all()
            or np.any(scale <= 0) or not math.isfinite(xyz_scale) or xyz_scale <= 0):
        raise ValueError("Checkpoint normalization has invalid dimensions or nonpositive/nonfinite scales")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    """Prefer device RNG support, with a CPU-generator fallback for vendor backends."""
    try:
        generator = torch.Generator(device=device)
    except (RuntimeError, TypeError, ValueError):
        generator = torch.Generator(device="cpu")
    return generator.manual_seed(seed)


def cache_manifest(root: str | Path, index: dict[str, Any]) -> dict[str, Any]:
    root = Path(root)
    index_bytes = (root / "index.json").read_bytes()
    files = []
    for name in sorted(index.get("sequences", {})):
        rel = str(index["sequences"][name]["file"])
        path = root / rel
        try:
            size = path.stat().st_size
        except OSError as exc:
            raise ValueError(f"Cache sequence file is missing: {path}") from exc
        files.append({"sequence": name, "file": rel, "size": int(size)})
        physics_rel = index['sequences'][name].get('physics_file')
        if physics_rel:
            from .physics_condition import digest
            expected = index['sequences'][name]['physics_sha256']
            if digest(root/physics_rel) != expected:
                raise ValueError(f'{name}: physics cache file changed')
            files.append({'sequence': name, 'physics_file': physics_rel, 'sha256': expected})
        geometry_rel = index['sequences'][name].get('geometry_file')
        if geometry_rel:
            files.append({'sequence': name, 'geometry_file': geometry_rel,
                          'size': (root/geometry_rel).stat().st_size})
    content = {
        "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "files": files,
        "splits": index.get("splits", {}),
        "partial": bool(index.get("partial", False)),
        "alignment_status": index.get("alignment_status", "unknown"),
    }
    fingerprint = hashlib.sha256(
        json.dumps(content, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {**content, "fingerprint": fingerprint}


def train_count_stats(root: str | Path, index: dict[str, Any]) -> dict[str, Any]:
    """Summarize point counts from train sequences only, including empty frames."""
    counts: list[np.ndarray] = []
    for name in index.get("splits", {}).get("train", []):
        path = Path(root) / index["sequences"][name]["file"]
        with np.load(path, allow_pickle=False) as data:
            centers = np.asarray(data["centers"], dtype=np.int64)
            offsets = np.asarray(data["offsets"], dtype=np.int64)
            if centers.size and (centers.min() < 0 or centers.max() + 1 >= len(offsets)):
                raise ValueError(f"Invalid frame offsets in train sequence {name!r}")
            counts.append(offsets[centers + 1] - offsets[centers])
    values = np.concatenate(counts) if counts else np.empty(0, dtype=np.int64)
    if np.any(values < 0):
        raise ValueError("Cache contains negative point counts")
    if not len(values):
        raise ValueError("Training split contains no usable frames")
    return {
        "split": "train",
        "frames": int(len(values)),
        "max_points": int(values.max(initial=0)),
        "mean_points": float(values.mean()),
        "std_points": float(values.std()),
        "empty_frames": int(np.count_nonzero(values == 0)),
        "empty_rate": float(np.mean(values == 0)),
        "p50_points": float(np.quantile(values, .50)),
        "p90_points": float(np.quantile(values, .90)),
        "p99_points": float(np.quantile(values, .99)),
    }


def _loader(dataset, batch_size: int, workers: int, device: torch.device,
            *, batch_sampler=None, seed: int = 0, prefetch_factor: int = 2) -> DataLoader:
    kwargs = dict(batch_size=batch_size, num_workers=workers,
                  collate_fn=collate_frames, pin_memory=(device.type == "cuda"),
                  persistent_workers=(workers > 0),
                  generator=torch.Generator().manual_seed(seed))
    if workers:
        kwargs['prefetch_factor'] = prefetch_factor
    if batch_sampler is not None:
        kwargs.pop('batch_size')
        # Worker base-seed allocation must not consume the model's global RNG.
        return DataLoader(dataset, batch_sampler=batch_sampler, **kwargs)
    return DataLoader(dataset, shuffle=False, **kwargs)


def _rng_snapshot() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng(state: dict[str, Any]) -> None:
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def _fixed_torch_rng(seed: int):
    class _FixedSeed:
        def __enter__(self):
            self.cpu = torch.get_rng_state()
            self.cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        def __exit__(self, *_exc):
            torch.set_rng_state(self.cpu.cpu())
            if self.cuda is not None:
                torch.cuda.set_rng_state_all([x.cpu() for x in self.cuda])
    return _FixedSeed()


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: (value.to(device, non_blocking=(device.type == "cuda"))
                  if isinstance(value, torch.Tensor) else value)
            for key, value in batch.items()}


def validation_metrics(model, loader: DataLoader, max_points: int,
                       device: torch.device, seed: int, *,
                       show_progress: bool = False) -> dict[str, Any] | None:
    if loader is None:
        return None
    previous_mode = model.training
    totals: dict[str, float] = {}
    examples = overflow = batches = nonempty_examples = seen = 0
    capped_count_loss_sum = 0.0
    diffusion_generator = make_generator(device, seed)
    model.eval()
    try:
        with _fixed_torch_rng(seed), torch.no_grad(), tqdm(
                loader, desc="Validation", unit="batch", dynamic_ncols=True,
                leave=False, position=1, disable=not show_progress) as progress:
            for raw in progress:
                batch = _to_device(raw, device)
                counts = batch["counts"]
                logits = model.count_logits(batch["features"], **model_geometry_kwargs(batch))
                bsz_all = int(len(counts))
                capped_count_loss = torch.nn.functional.cross_entropy(
                    logits, counts.clamp_max(max_points)
                )
                capped_count_loss_sum += float(capped_count_loss.detach().float().item()) * bsz_all
                seen += bsz_all
                valid = (counts <= max_points) & (counts < logits.shape[-1])
                overflow += int((~valid).sum().item())
                if not bool(valid.any()):
                    continue
                idx = valid.nonzero(as_tuple=False).squeeze(-1)
                points = batch["points"].index_select(0, idx)[:, :max_points]
                mask = batch["mask"].index_select(0, idx)[:, :max_points]
                result = model.loss(batch["features"].index_select(0, idx), points, mask,
                                    counts.index_select(0, idx), generator=diffusion_generator,
                                    **subset_geometry_kwargs(batch, idx))
                bsz = int(len(idx))
                nonempty = int((counts.index_select(0, idx) > 0).sum().item())
                for key in ("count_loss", "diffusion_loss"):
                    if key not in result:
                        raise ValueError(f"model.loss did not return required {key!r}")
                    value = float(result[key].detach().float().item())
                    weight = bsz if key == 'count_loss' else nonempty
                    totals[key] = totals.get(key, 0.0) + value * weight
                for key in ('epsilon_mse','centroid_loss'):
                    if key in result:
                        totals[key] = totals.get(key,0.) + float(result[key].detach())*nonempty
                if getattr(getattr(model, 'config', None), 'architecture', None) in ('radar_density_v3', 'radar_visibility_v4'):
                    from radar_diffusion.model_v3 import LOCAL_LOSS_WEIGHTS, LOCAL_METRIC_KEYS
                    for key in (*LOCAL_LOSS_WEIGHTS, *LOCAL_METRIC_KEYS):
                        weight = nonempty if key == 'density_loss' else bsz
                        totals[key] = totals.get(key, 0.) + float(result[key].detach()) * weight
                examples += bsz
                nonempty_examples += nonempty
                batches += 1
    finally:
        model.train(previous_mode)
    if not examples:
        return {"examples": 0, "examples_seen": seen, "overflow_examples": overflow,
                "overflow_rate": overflow / seen if seen else 0., "batches": batches,
                "loss": None, "count_loss": None, "count_loss_capped": None,
                "diffusion_loss": None, "selection_score": None}
    answer: dict[str, Any] = {
        'count_loss': totals['count_loss']/examples,
        'count_loss_capped': capped_count_loss_sum/seen,
        'diffusion_loss': totals['diffusion_loss']/nonempty_examples if nonempty_examples else 0.,
    }
    answer['loss'] = answer['count_loss'] + answer['diffusion_loss']
    if 'centroid_loss' in totals:
        answer['centroid_loss'] = totals['centroid_loss']/nonempty_examples if nonempty_examples else 0.
        answer['loss'] += getattr(model.config,'centroid_weight',0.)*answer['centroid_loss']
    if 'epsilon_mse' in totals:
        answer['epsilon_mse'] = totals['epsilon_mse']/nonempty_examples if nonempty_examples else 0.
    if getattr(getattr(model, 'config', None), 'architecture', None) in ('radar_density_v3', 'radar_visibility_v4'):
        from radar_diffusion.model_v3 import LOCAL_LOSS_WEIGHTS, LOCAL_METRIC_KEYS
        for key in (*LOCAL_LOSS_WEIGHTS, *LOCAL_METRIC_KEYS):
            denominator = nonempty_examples if key == 'density_loss' else examples
            answer[key] = totals.get(key, 0.) / denominator if denominator else 0.
            if key in LOCAL_LOSS_WEIGHTS:
                answer['loss'] += getattr(model.config, LOCAL_LOSS_WEIGHTS[key]) * answer[key]
    answer['diffusion_loss_target'] = getattr(getattr(model,'config',None),'prediction_type','epsilon')
    answer.update(examples=examples, examples_seen=seen, nonempty_examples=nonempty_examples,
                  overflow_examples=overflow, overflow_rate=overflow/seen, batches=batches)
    answer["selection_score"] = answer['loss']-answer['count_loss']+answer['count_loss_capped']
    answer["selection_scope"] = "loss proxy: capped count NLL on all frames; denoising/centroid loss on in-support frames"
    if getattr(getattr(model, 'config', None), 'architecture', None) in ('radar_density_v3', 'radar_visibility_v4'):
        answer['selection_scope'] += '; V3 local occupancy/count on in-support frames and signal-weighted density on nonempty frames'
    return answer


def _atomic_torch_save(payload: dict[str, Any], target: Path) -> None:
    temp = target.with_name(target.name + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, target)


def _write_json_line(stream, event: dict[str, Any]) -> None:
    stream.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
    stream.flush()


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the variable-count radar diffusion model")
    parser.add_argument("--cache", required=True, help="Prepared local cache directory")
    parser.add_argument('--expected-surface-points', type=int,
                        help='Require this surface anchor count in the selected cache')
    parser.add_argument("--output", required=True, help="Training artifact directory")
    parser.add_argument("--device", default="auto",
                        help="auto, cpu, cuda[:index], mps, or a registered vendor backend")
    parser.add_argument("--dist-backend", default="auto",
                        help="torch.distributed backend: auto, nccl, gloo, or a vendor backend name")
    parser.add_argument('--dist-timeout-minutes', type=int, default=360,
                        help='Distributed collective timeout, including rank-0 generation evaluation (default: 360)')
    parser.add_argument("--ddp-find-unused-parameters", action="store_true",
                        help="Enable DDP unused-parameter search when a condition branch is inactive")
    parser.add_argument("--local-rank", "--local_rank", dest="local_rank", type=int,
                        default=None, help=argparse.SUPPRESS)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--epochs", type=int,
                          help="Target total complete training-set passes (default: 1)")
    duration.add_argument("--steps", type=int,
                          help="Explicit total step limit for short checks; may stop mid-epoch")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Per-process batch size; distributed global batch is batch_size * world_size")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=0,
                        help="Linear learning-rate warmup over this many optimizer steps (0 disables)")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--width", type=int)
    parser.add_argument('--architecture', choices=('auto','legacy','v2','v3','v4'), default='auto',
                        help='auto selects v4 for physics caches, otherwise v2 for geometry; v3/v4 require 22D surface velocity')
    for option in ('motion-prior', 'density-conditioning'):
        parser.add_argument('--v3-' + option, action=argparse.BooleanOptionalAction, default=None)
    for option in ('occupancy-weight', 'local-count-weight', 'density-weight',
                   'local-radius-m', 'density-bandwidth-m', 'radial-threshold-mps',
                   'radial-transition-mps'):
        parser.add_argument('--v3-' + option, type=float)
    parser.add_argument('--v4-local-geometry', action=argparse.BooleanOptionalAction, default=None,
                        help='Enable noise-gated local point geometry in the V4 denoiser')
    parser.add_argument('--v4-local-neighbors', type=int)
    parser.add_argument('--v4-local-chunk-size', type=int)
    parser.add_argument('--v4-local-gate-power', type=float)
    parser.add_argument('--ema-decay', type=float,
                        help='v2 default .999, legacy default off; 0 disables EMA')
    parser.add_argument('--generation-eval-every', type=int,
                        help='v2 default follows eval-every; legacy default off; 0 disables')
    parser.add_argument('--generation-eval-samples', type=int, default=128)
    parser.add_argument('--generation-eval-split', choices=('val', 'test'), default='val')
    parser.add_argument('--generation-selection-metric', choices=('f1', 'chamfer-l2'), default='f1')
    parser.add_argument('--generation-eval-each-epoch', action='store_true')
    parser.add_argument('--generation-eval-plan', choices=('periodic', 'midpoint-final'), default='periodic',
                        help='midpoint-final runs one brief monitor halfway through training and one final evaluation')
    parser.add_argument('--generation-final-eval-samples', type=int, default=0,
                        help='Final CD cohort for midpoint-final plan; 0 evaluates the full split')
    parser.add_argument('--generation-final-mmwaveflow-512', action='store_true',
                        help='Append fixed-512 comparisons to the final midpoint-final evaluation')
    parser.add_argument('--generation-final-mmwaveflow-emd-repo',
                        help='Optional path to the compiled official PyTorchEMD repository')
    parser.add_argument('--generation-final-mmwaveflow-require-emd', action='store_true',
                        help='Fail before training if the official EMD backend is unavailable')
    parser.add_argument('--generation-eval-repeats', type=int, default=2)
    parser.add_argument('--generation-eval-seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--generation-eval-cohort-seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--validation-batch-size', type=int, default=8)
    parser.add_argument('--validation-seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--generation-eval-steps', type=int, default=50)
    parser.add_argument('--generation-keep-best', type=int, default=3,
                        help='Retain top K generation candidates for larger-cohort reranking')
    parser.add_argument("--blocks", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--inducing", "--inducing-points", dest="inducing", type=int)
    parser.add_argument("--diffusion-steps", type=int)
    parser.add_argument("--noise-schedule", choices=("linear", "cosine"),
                        help="V2/V3/V4 diffusion noise schedule (new runs default to linear; resume uses the checkpoint)")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument('--preload-data', action='store_true', help='Load complete train and selection splits into CPU RAM')
    parser.add_argument('--memory-sequences', type=int, default=8, help='Sequence LRU size when preloading is disabled')
    parser.add_argument('--prefetch-factor', type=int, default=2, help='Batches prefetched per data worker')
    parser.add_argument("--no-progress", action="store_true",
                        help="Disable terminal training/validation progress bars")
    parser.add_argument("--eval-every", type=int, default=1000,
                        help="Validation interval; 0 disables validation")
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--resume", help=(
        "Resume model/optimizer/EMA/RNG and full-epoch sampler cursor from a trusted checkpoint"
    ))
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = _parse_args(argv)
    if args.dist_timeout_minutes < 1:
        raise ValueError('dist-timeout-minutes must be positive')
    if args.memory_sequences < 1 or args.prefetch_factor < 1:
        raise ValueError('memory-sequences and prefetch-factor must be positive')
    if args.generation_final_eval_samples < 0:
        raise ValueError('generation-final-eval-samples must be nonnegative')
    midpoint_final = args.generation_eval_plan == 'midpoint-final'
    if midpoint_final and (args.generation_selection_metric != 'chamfer-l2' or args.generation_eval_samples < 1):
        raise ValueError('midpoint-final requires chamfer-l2 and a positive brief generation-eval-samples')
    if args.generation_final_mmwaveflow_512 and not midpoint_final:
        raise ValueError('generation-final-mmwaveflow-512 requires midpoint-final evaluation plan')
    if (args.generation_final_mmwaveflow_emd_repo is not None or args.generation_final_mmwaveflow_require_emd
            ) and not args.generation_final_mmwaveflow_512:
        raise ValueError('Final mmWaveFlow EMD settings require generation-final-mmwaveflow-512')
    if args.epochs is None and args.steps is None:
        args.epochs = 1
    if ((args.steps is not None and args.steps < 0)
            or (args.epochs is not None and args.epochs < 1)
            or args.batch_size < 1 or args.lr <= 0):
        raise ValueError("steps must be nonnegative; epochs, batch-size and lr must be positive")
    if (args.num_workers < 0 or args.eval_every < 0 or args.save_every < 1
            or args.validation_batch_size < 1 or args.warmup_steps < 0):
        raise ValueError(
            "num-workers/eval-every/warmup-steps must be nonnegative and save-every positive"
        )
    distributed_info = _init_distributed(args)
    if distributed_info is None:
        distributed = False
        device = resolve_device(args.device)
        rank, world_size, local_rank, dist_backend = 0, 1, 0, None
    else:
        distributed = True
        device = distributed_info["device"]
        rank = distributed_info["rank"]
        world_size = distributed_info["world_size"]
        local_rank = distributed_info["local_rank"]
        dist_backend = distributed_info["backend"]
    is_main = rank == 0
    seed_everything(args.seed)
    if distributed:
        print(
            f"Distributed training: rank {rank}/{world_size}, device {device}, "
            f"backend {dist_backend}",
            flush=True,
        )
    else:
        print(f"Training device: {device}", flush=True)
    root = Path(args.cache)
    index_path = root / "index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"Prepared cache index not found: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if args.expected_surface_points is not None:
        cached_surface_points = (index.get('geometry') or {}).get('surface_points')
        if cached_surface_points != args.expected_surface_points:
            raise ValueError(f'Expected {args.expected_surface_points} surface anchors, '
                             f'cache has {cached_surface_points}')
    if "train" not in index.get("splits", {}):
        raise ValueError("Cache index has no train split")
    normalization = index.get("normalization")
    feature_dim = int(index["feature_dim"])
    _validate_normalization(normalization, feature_dim)
    if not index.get("feature_version") or index.get("radar_position_m") is None:
        raise ValueError("Cache index must declare feature_version and radar_position_m")
    radar_position = np.asarray(index["radar_position_m"], dtype=np.float64)
    if radar_position.shape != (3,) or not np.isfinite(radar_position).all():
        raise ValueError("Cache radar_position_m must be a finite three-vector")
    normalization_source = normalization.get(
        "fit_split", index.get("normalization_split", index.get("statistics_split", "unspecified cache index"))
    )
    if str(normalization_source).lower() != "train" and str(normalization_source).lower() != "unspecified cache index":
        raise ValueError("Feature/XYZ normalization must be fit using the train split only")
    print("Reading training-cache statistics...", flush=True)
    stats = train_count_stats(root, index)
    max_points = max(1, stats["max_points"])
    manifest = cache_manifest(root, index)
    partial = bool(index.get("partial", False))
    if index.get('physics') and (partial or args.architecture not in ('auto', 'v4')):
        raise ValueError('Visibility cache requires --architecture v4 and a complete cache')
    if index.get('physics') and args.architecture == 'auto':
        args.architecture = 'v4'
    alignment_status = index.get("alignment_status", "unknown")

    output = Path(args.output)
    if is_main:
        output.mkdir(parents=True, exist_ok=True)
        if not args.resume and any((output/name).exists() for name in ('last.pt', 'best.pt')):
            raise FileExistsError(
                'Output already contains a model; use --resume or a new output directory'
            )
    if distributed:
        dist.barrier()
    if args.resume:
        checkpoint = load_checkpoint_file(args.resume)
        if checkpoint.get('physics') != index.get('physics'):
            raise ValueError('Resume physics provenance/normalization differs from cache')
        saved_manifest = checkpoint.get("cache_manifest", {})
        if saved_manifest.get("fingerprint") != manifest["fingerprint"]:
            raise ValueError("Resume cache does not match the checkpoint cache manifest")
        if bool(checkpoint.get("partial", False)) != partial:
            raise ValueError("Resume cache partial/full status differs from checkpoint")
        old_norm = checkpoint.get("normalization")
        _validate_normalization(old_norm, feature_dim)
        for key in ("feature_mean", "feature_scale"):
            if not np.allclose(old_norm[key], normalization[key], rtol=0, atol=1e-7):
                raise ValueError(f"Resume cache normalization differs in {key}")
        if not math.isclose(float(old_norm["xyz_scale"]), float(normalization["xyz_scale"]),
                            rel_tol=0, abs_tol=1e-7):
            raise ValueError("Resume cache XYZ normalization differs")
        config_values = checkpoint.get("model_config", checkpoint.get("config"))
        if not isinstance(config_values, dict):
            raise ValueError("Resume checkpoint is missing model config")
        saved_architecture = config_values.get('architecture', 'legacy_epsilon_diffusion')
        saved_v2 = saved_architecture in ('radar_geometry_v2', 'radar_density_v3', 'radar_visibility_v4')
        if saved_v2 != bool(index.get('geometry')):
            raise ValueError('Resume architecture and cache geometry disagree; v1/v2 cannot be mixed')
        requested_architecture = {'legacy': 'legacy_epsilon_diffusion',
                                  'v2': 'radar_geometry_v2', 'v3': 'radar_density_v3',
                                  'v4': 'radar_visibility_v4'}
        if args.architecture != 'auto' and requested_architecture[args.architecture] != saved_architecture:
            raise ValueError('Requested architecture conflicts with resume checkpoint')
        for key, value in vars(args).items():
            if key.startswith('v3_') and value is not None:
                if saved_architecture not in ('radar_density_v3', 'radar_visibility_v4') or config_values.get(key[3:]) != value:
                    raise ValueError(f'--{key.replace("_", "-")} conflicts with resumed model config')
        for key, value in vars(args).items():
            if key.startswith('v4_') and value is not None:
                field = key[3:]
                if saved_architecture != 'radar_visibility_v4' or config_values.get(field, _V4_LOCAL_DEFAULTS[field]) != value:
                    raise ValueError(f'--{key.replace("_", "-")} conflicts with resumed model config')
        if saved_architecture in ('radar_density_v3', 'radar_visibility_v4'):
            if not math.isclose(config_values['xyz_scale'], normalization['xyz_scale'], rel_tol=0, abs_tol=1e-7):
                raise ValueError('V3 local-density XYZ scale differs from cache normalization')
            if index.get('geometry', {}).get('surface_dim') != 22:
                raise ValueError('V3 requires the 22D surface-velocity cache')
        for key in ("width", "blocks", "heads", "inducing", "diffusion_steps"):
            requested = getattr(args, key)
            if requested is not None and int(config_values[key]) != requested:
                raise ValueError(f"--{key.replace('_', '-')} conflicts with resumed model config")
        if args.noise_schedule is not None and args.noise_schedule != config_values.get("noise_schedule", "linear"):
            raise ValueError("--noise-schedule conflicts with resumed model config")
        if int(config_values["feature_dim"]) != feature_dim or int(config_values["window"]) != int(index["window"]):
            raise ValueError("Resume model feature/window dimensions do not match cache")
        if int(config_values["max_points"]) != max_points:
            raise ValueError("Resume train point-count cap differs from current train split")
        saved_arguments = checkpoint.get("arguments") or {}
        if "warmup_steps" in saved_arguments and int(saved_arguments["warmup_steps"]) != args.warmup_steps:
            raise ValueError("Resume warmup-steps differs from checkpoint")
        model = create_model(config_values)
        state = checkpoint.get("model_state_dict", checkpoint.get("model_state"))
        if state is None:
            raise ValueError("Resume checkpoint is missing model weights")
        model.load_state_dict(state)
        model.to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_step = int(checkpoint.get("step", 0))
        _restore_rng(checkpoint.get("rng_state", {}))
    else:
        use_v2 = bool(index.get('geometry')) if args.architecture == 'auto' else args.architecture in ('v2','v3','v4')
        if use_v2 != bool(index.get('geometry')):
            raise ValueError('v2 requires a geometry-v2 cache; legacy requires a v1 cache')
        defaults = ({'width':192, 'blocks':6, 'heads':6, 'inducing':32, 'diffusion_steps':1000}
                    if use_v2 else {'width':128, 'blocks':4, 'heads':4, 'inducing':16, 'diffusion_steps':1000})
        config_values = {
            "feature_dim": feature_dim,
            "window": int(index["window"]),
            "max_points": max_points,
            **{key: (getattr(args, key) if getattr(args, key) is not None else value)
               for key, value in defaults.items()},
        }
        if any(int(config_values[k]) < 1 for k in config_values):
            raise ValueError("All model dimensions and diffusion steps must be positive")
        if use_v2:
            geo = index['geometry']
            config_values.update(architecture='radar_geometry_v2', prediction_type='v',
                joint_dim=geo['joint_dim'], surface_dim=geo['surface_dim'],
                surface_points=geo['surface_points'], noise_schedule=args.noise_schedule or 'linear')
        elif args.noise_schedule == 'cosine':
            raise ValueError('--noise-schedule cosine requires V2, V3, or V4')
        v3_options = {key[3:]: value for key, value in vars(args).items()
                      if key.startswith('v3_') and value is not None}
        v4_options = {key[3:]: value for key, value in vars(args).items()
                      if key.startswith('v4_') and value is not None}
        if args.architecture in ('v3', 'v4'):
            config_values.update(architecture='radar_density_v3',
                                 xyz_scale=float(normalization['xyz_scale']), **v3_options)
        if args.architecture == 'v4':
            if not index.get('physics'):
                raise ValueError('V4 requires a prepared visibility training cache')
            config_values['architecture'] = 'radar_visibility_v4'
            config_values.update(v4_options)
        elif args.architecture != 'v3' and v3_options:
            raise ValueError('V3 options require --architecture v3')
        if args.architecture != 'v4' and v4_options:
            raise ValueError('V4 options require --architecture v4')
        model = create_model(config_values).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
        start_step = 0

    is_v2 = getattr(model.config,'architecture',None) in ('radar_geometry_v2', 'radar_density_v3', 'radar_visibility_v4')
    ema_decay = (float(checkpoint.get('ema_decay',0.)) if args.resume and args.ema_decay is None
                 else args.ema_decay if args.ema_decay is not None else .999 if is_v2 else 0.)
    if not 0 <= ema_decay < 1:
        raise ValueError('ema-decay must be in [0,1)')
    ema_model = copy.deepcopy(model).eval() if ema_decay else None
    if ema_model is not None:
        ema_model.requires_grad_(False)
        if args.resume and checkpoint.get('ema_state_dict') is not None:
            ema_model.load_state_dict(checkpoint['ema_state_dict'])
        for module in ema_model.modules():
            if isinstance(module,torch.nn.GRU):
                module.flatten_parameters()
    validation_model = ema_model if ema_model is not None else model
    generation_every = (args.generation_eval_every if args.generation_eval_every is not None
                         else args.eval_every if is_v2 else 0)
    if midpoint_final:
        generation_every = 0
    generation_enabled = bool(generation_every or args.generation_eval_each_epoch or midpoint_final)
    if generation_every < 0 or args.generation_eval_samples < 0 or args.generation_eval_steps < 1 or args.generation_eval_repeats < 1 or args.generation_keep_best < 1:
        raise ValueError('Invalid generation validation settings')
    if args.generation_selection_metric == 'f1' and args.generation_eval_samples == 0:
        raise ValueError('Full-split generation selection requires chamfer-l2')
    if args.generation_selection_metric == 'chamfer-l2' and not is_v2:
        raise ValueError('Variable-count CD selection requires V2/V3/V4')
    if generation_enabled and args.generation_eval_steps > model.config.diffusion_steps:
        raise ValueError('Generation sampling steps exceed diffusion schedule')

    train_module = model
    if distributed:
        ddp_kwargs = dict(
            find_unused_parameters=(
                args.ddp_find_unused_parameters or bool(stats.get("empty_frames", 0))
            )
        )
        if device.type == 'cuda':
            ddp_kwargs.update(device_ids=[device.index], output_device=device.index)
        train_module = DistributedDataParallel(_DDPTrainingModule(model), **ddp_kwargs)

    train_data = RadarFrameDataset(root, split="train", memory_sequences=args.memory_sequences)
    if len(train_data) == 0:
        raise ValueError("Training split contains no usable frames")
    preload_gib = None
    if args.preload_data:
        preload_start = perf_counter()
        print(f'Rank {rank}: preloading all train sequences into CPU RAM', flush=True)
        preload_gib = train_data.preload() / 1024**3
        print(f'Rank {rank}: train preload {preload_gib:.2f} GiB in '
              f'{perf_counter() - preload_start:.1f}s', flush=True)
    train_sampler = FullEpochBatchSampler(
        len(train_data), args.batch_size, args.seed,
        rank=rank, world_size=world_size, distributed=distributed,
    )
    if args.resume:
        if checkpoint.get('train_sampler_state') is not None:
            train_sampler.load_state_dict(checkpoint['train_sampler_state'])
        elif is_main:
            print('Checkpoint has no full-epoch cursor: starting a complete new pass over train; '
                  'existing optimizer step count is retained.', flush=True)
    if args.epochs is not None:
        remaining_steps = max(0, (args.epochs - train_sampler.epoch)
                              * train_sampler.batches_per_epoch - train_sampler.batch_in_epoch)
        target_step = start_step + remaining_steps
    else:
        target_step = max(start_step, args.steps)
    midpoint_step = (target_step + 1) // 2
    training_plan = dict(sampling='shuffle_without_replacement', train_samples=len(train_data),
        batches_per_epoch=train_sampler.batches_per_epoch, target_epochs=args.epochs,
        target_step=target_step, start_step=start_step, drop_last=distributed,
        sampling_scope='global_across_all_train_sequences',
        temporal_order='chronological_within_each_condition_window',
        distributed=distributed, world_size=world_size,
        device=str(device),
        per_rank_batch_size=args.batch_size,
        global_batch_size=train_sampler.global_batch_size,
        dropped_samples_per_epoch=train_sampler.dropped_samples,
        dist_backend=dist_backend if distributed else None,
        warmup_steps=args.warmup_steps,
        data_loading=dict(preload=args.preload_data, preload_gib_per_rank=preload_gib,
                          memory_sequences=train_data.memory_sequences,
                          num_workers=args.num_workers, prefetch_factor=args.prefetch_factor))
    if is_main:
        print(f'Global shuffle: mixing windows across all {len(train_data.names)} train sequences; '
              'temporal order within each window is preserved.', flush=True)
        print(f"Full training set: {len(train_data)} samples, {train_sampler.batches_per_epoch} "
              f"local batches/epoch; target={str(args.epochs)+' epochs' if args.epochs is not None else str(target_step)+' steps'}; "
              f"{target_step-start_step} optimizer steps remaining.", flush=True)
        if distributed:
            print(f"DDP effective batch: {train_sampler.global_batch_size} "
                  f"({args.batch_size} per rank x {world_size}); "
                  f"{train_sampler.dropped_samples} tail samples dropped per epoch.", flush=True)
    train_loader = _loader(train_data, args.batch_size, args.num_workers, device,
                           batch_sampler=train_sampler, seed=args.seed, prefetch_factor=args.prefetch_factor)
    val_available = bool(index.get("splits", {}).get("val"))
    val_loader, val_data = None, None
    if is_main and (args.eval_every or (generation_enabled and args.generation_eval_split == 'val')) and val_available:
        val_data = RadarFrameDataset(root, split="val", memory_sequences=args.memory_sequences)
        if args.preload_data:
            print(f'Validation preload: {val_data.preload() / 1024**3:.2f} GiB', flush=True)
        if len(val_data):
            val_loader = _loader(val_data, args.validation_batch_size, args.num_workers, device,
                                 prefetch_factor=args.prefetch_factor)
    if is_main and not partial and val_loader is None and args.eval_every:
        print("No validation frames found; best.pt will not be produced.", file=sys.stderr)
    generation_available = bool(index.get('splits', {}).get(args.generation_eval_split))
    if generation_enabled and not generation_available and args.generation_eval_split == 'test':
        raise ValueError(f'Generation selection split {args.generation_eval_split!r} is empty')
    generation_data = None
    if is_main and generation_enabled and generation_available:
        generation_data = val_data if args.generation_eval_split == 'val' else RadarFrameDataset(
            root, split=args.generation_eval_split, memory_sequences=args.memory_sequences)
        if generation_data is None or not len(generation_data):
            raise ValueError('Generation selection contains no usable frames')
        if args.preload_data and generation_data is not val_data:
            print(f'Selection preload: {generation_data.preload() / 1024**3:.2f} GiB', flush=True)
    if is_main and midpoint_final:
        print(f'Generation evaluation plan: brief monitor at step {midpoint_step} '
              f'({args.generation_eval_samples} conditions); final evaluation at step {target_step} '
              f'({args.generation_final_eval_samples or "all"} conditions).', flush=True)
    final_fixed512 = None
    if args.generation_final_mmwaveflow_512:
        if model.config.max_points < 512:
            raise ValueError('Final fixed-512 evaluation requires model count support of at least 512')
        if is_main:
            from .mmwaveflow_evaluation import Fixed512Comparison
            final_fixed512 = Fixed512Comparison(device, seed=args.generation_eval_seed,
                require_emd=args.generation_final_mmwaveflow_require_emd,
                emd_repo=args.generation_final_mmwaveflow_emd_repo)
            print('Final evaluation includes batched fixed-512 comparisons; EMD backend: '
                  + ('available' if final_fixed512.emd is not None else 'unavailable (CD only)'), flush=True)

    model_config = checkpoint_model_config(model.config)
    loss_validation_protocol = dict(version='loss_proxy_v2_fixed_batch',batch_size=args.validation_batch_size,
        seed=args.validation_seed,weight_source='ema' if ema_model is not None else 'online')
    if getattr(getattr(model, 'config', None), 'architecture', None) in ('radar_density_v3', 'radar_visibility_v4'):
        loss_validation_protocol.update(version='loss_proxy_v3_local_density_v1',
                                        model_config=model_config)
    generation_settings = dict(conditions=args.generation_eval_samples,repeats=args.generation_eval_repeats,
        steps=args.generation_eval_steps,seed=args.generation_eval_seed,cohort_seed=args.generation_eval_cohort_seed)
    if args.generation_eval_split != 'val' or args.generation_selection_metric != 'f1' or args.generation_eval_each_epoch:
        generation_settings.update(split=args.generation_eval_split, metric=args.generation_selection_metric,
                                   each_epoch=args.generation_eval_each_epoch)
    if midpoint_final:
        generation_settings.update(plan='midpoint-final', midpoint_step=midpoint_step,
                                   final_conditions=args.generation_final_eval_samples,
                                   midpoint_selection_eligible=False, each_epoch=False)
        if args.generation_final_mmwaveflow_512:
            generation_settings.update(final_mmwaveflow_512=True,
                final_mmwaveflow_emd_repo=str(args.generation_final_mmwaveflow_emd_repo)
                    if args.generation_final_mmwaveflow_emd_repo is not None else None,
                final_mmwaveflow_require_emd=args.generation_final_mmwaveflow_require_emd)
    config_record = {
        'model_parameter_count': sum(parameter.numel() for parameter in model.parameters()),
        'trainable_parameter_count': sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        'loss_validation_protocol': loss_validation_protocol,
        'generation_evaluation_settings': generation_settings,
        'checkpoint_meanings': {'best.pt':('generation champion; same weights as best_generated.pt' if generation_enabled
                                         else 'loss proxy fallback because generation validation is disabled'),
            'best_loss.pt':'minimum full-validation loss proxy, not generation champion',
            'best_generated.pt':'maximum fixed generation protocol sequence macro empty-aware F1@10cm',
            'last.pt':'latest resumable state; participates in final generation selection'},
        "model_config": model_config,
        "normalization": normalization,
        "normalization_source": normalization_source,
        "feature_version": index.get("feature_version"),
        "radar_position_m": index.get("radar_position_m"),
        'geometry': index.get('geometry'),
        'physics': index.get('physics'),
        'ema_decay': ema_decay,
        'inference_weight_source': 'ema' if ema_model is not None else 'online',
        "training_point_stats": stats,
        "cache_manifest": manifest,
        "partial": partial,
        "alignment_status": alignment_status,
        "arguments": vars(args),
        "training_plan": training_plan,
    }
    if args.generation_selection_metric == 'chamfer-l2':
        config_record['checkpoint_meanings']['best_generated.pt'] = (
            f'minimum {args.generation_eval_split} frame-mean D2M variable-count squared CD; '
            'best_generation_score is negative CD in m^2')
    if midpoint_final:
        config_record['checkpoint_meanings']['midpoint.pt'] = (
            'halfway training state with brief monitoring results; excluded from checkpoint ranking')
        config_record['checkpoint_meanings']['best_generated.pt'] += (
            '; midpoint-final plan ranks the final evaluated model only')
    if is_main:
        (output / "config.json").write_text(
            json.dumps(config_record, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8")
    if distributed:
        dist.barrier()

    metrics_path = output / "metrics.jsonl"
    best_score = math.inf
    best_generation_score = -math.inf
    best_generation_protocol = None
    best_loss_protocol = None
    loss_protocol_changed = False
    if is_main:
        best_score = float(checkpoint.get("best_score", math.inf)) if args.resume else math.inf
        if args.resume and not (output / "best_loss.pt").exists():
            # A resumed run may target a new artifact directory with no saved best
            # model; let its next validation establish a best checkpoint there.
            best_score = math.inf
        best_generation_score = float(checkpoint.get('best_generation_score',-math.inf)) if args.resume else -math.inf
        if not (output/'best_generated.pt').exists():
            best_generation_score = -math.inf
        best_generation_protocol = checkpoint.get('best_generation_protocol') if args.resume else None
        if args.resume and (output/'best_generated.pt').exists():
            # The champion file is authoritative; last.pt can predate its save.
            champion = load_checkpoint_file(output/'best_generated.pt')
            if (champion.get('cache_manifest',{}).get('fingerprint') != manifest['fingerprint']
                    or champion.get('model_config') != checkpoint.get('model_config')):
                raise ValueError('Existing generation champion belongs to another model/cache')
            best_generation_score = float(champion.get('best_generation_score', -math.inf))
            best_generation_protocol = champion.get('best_generation_protocol')
            del champion
        best_loss_protocol = (checkpoint.get('best_loss_protocol',checkpoint.get('loss_validation_protocol'))
                              if args.resume else None)
        loss_protocol_changed = bool(args.resume and best_loss_protocol != loss_validation_protocol)
        if loss_protocol_changed:
            best_score = math.inf
            print('Loss validation protocol changed: resetting proxy best score; previous champion is archived on replacement.', flush=True)
    diffusion_generator = make_generator(
        device, args.seed + 9001 + (rank if distributed else 0)
    )
    if (args.resume and checkpoint.get("diffusion_generator_rng_state") is not None
            and (not distributed or is_main)):
        diffusion_generator.set_state(checkpoint["diffusion_generator_rng_state"].cpu())

    def make_checkpoint(step: int) -> dict[str, Any]:
        return {
            "format_version": 2,
            "model_state_dict": model.state_dict(),
            'ema_state_dict': ema_model.state_dict() if ema_model is not None else None,
            'ema_decay': ema_decay,
            'inference_weight_source': config_record['inference_weight_source'],
            "model_config": model_config,
            "normalization": normalization,
            "optimizer_state_dict": optimizer.state_dict(),
            "step": step,
            "train_sampler_state": train_sampler.state_dict(),
            "training_plan": training_plan,
            "best_score": best_score,
            'best_generation_protocol': best_generation_protocol,
            'loss_validation_protocol': loss_validation_protocol,
            'best_loss_protocol': best_loss_protocol,
            'generation_evaluation_settings': generation_settings,
            'checkpoint_meanings': config_record['checkpoint_meanings'],
            'best_generation_score': best_generation_score,
            "arguments": vars(args),
            "cache_manifest": manifest,
            "training_point_stats": stats,
            "partial": partial,
            "alignment_status": alignment_status,
            "normalization_source": config_record["normalization_source"],
            "feature_version": config_record["feature_version"],
            "radar_position_m": config_record["radar_position_m"],
            'geometry': config_record['geometry'],
            'physics': config_record.get('physics'),
            "resume_reproducibility": (
                "model, optimizer, EMA, global RNG, explicit diffusion RNG, and consumed-batch "
                "epoch cursor are restored; worker prefetch does not advance the saved cursor; "
                "DDP ranks > 0 reseed their diffusion generator instead of restoring rank-0 RNG"
            ),
            "rng_state": _rng_snapshot(),
            "diffusion_generator_rng_state": diffusion_generator.get_state(),
        }

    def archive_champion(path, step):
        if path.exists():
            destination = path.with_name(f'{path.stem}.previous_protocol_before_step_{step}.pt')
            suffix = 1
            while destination.exists():
                destination = path.with_name(f'{path.stem}.previous_protocol_before_step_{step}_{suffix}.pt')
                suffix += 1
            path.replace(destination)

    def save_loss_best(step):
        nonlocal loss_protocol_changed, best_loss_protocol
        if loss_protocol_changed:
            for name in (('best_loss.pt',) if generation_enabled else ('best.pt','best_loss.pt')):
                archive_champion(output/name,step)
            loss_protocol_changed = False
        best_loss_protocol = loss_validation_protocol
        payload = make_checkpoint(step)
        _atomic_torch_save(payload,output/'best_loss.pt')
        if not generation_enabled:
            _atomic_torch_save(payload,output/'best.pt')

    def evaluate_generation(samples=None, *, final=False):
        samples = args.generation_eval_samples if samples is None else samples
        print(f'Starting {args.generation_eval_split} generation evaluation: '
              f'{len(generation_data) if samples == 0 else min(samples, len(generation_data))} '
              f'conditions, {args.generation_eval_steps} sampling steps, '
              f'{args.generation_eval_repeats} draw(s) each; training waits for completion.', flush=True)
        if args.generation_selection_metric == 'chamfer-l2':
            from .quality import generation_chamfer_validation
            return generation_chamfer_validation(
                validation_model, generation_data, device,
                samples=samples, steps=args.generation_eval_steps,
                seed=args.generation_eval_seed, repeats=args.generation_eval_repeats,
                cohort_seed=args.generation_eval_cohort_seed,
                batch_size=args.validation_batch_size, workers=args.num_workers,
                prefetch_factor=args.prefetch_factor, split=args.generation_eval_split,
                show_progress=not args.no_progress,
                **({'fixed512': final_fixed512} if final and final_fixed512 is not None else {}))
        from .quality import generation_validation
        return generation_validation(
            validation_model, generation_data, device,
            samples, args.generation_eval_steps,
            args.generation_eval_seed, repeats=args.generation_eval_repeats,
            cohort_seed=args.generation_eval_cohort_seed, split=args.generation_eval_split)

    def consider_generation(step, quality, stream):
        nonlocal best_generation_protocol, best_generation_score
        if not quality or partial:
            return
        fingerprint = quality['protocol_fingerprint']
        if best_generation_protocol != fingerprint:
            previous = best_generation_protocol
            archive_champion(output/'best_generated.pt',step)
            archive_champion(output/'best.pt',step)
            best_generation_protocol = fingerprint
            best_generation_score = -math.inf
            (output/'selection_candidates.json').write_text('[]\n')
            (output/'training_status.json').write_text(json.dumps(dict(
                latest_step=step, protocol_fingerprint=fingerprint, best_checkpoint=None,
                selection_state='awaiting_finite_score'), indent=2)+'\n')
            _write_json_line(stream,dict(split='selection_protocol_changed',step=step,
                previous_protocol=previous,new_protocol=fingerprint,
                note='Old scores are not comparable; champion archived and selection restarted.'))
        if quality['selection_score'] is None or not math.isfinite(quality['selection_score']):
            return
        evaluation = dict(step=step, score=quality['selection_score'],
                          protocol_fingerprint=fingerprint, weight_source=config_record['inference_weight_source'])
        if 'chamfer_l2_m2' in quality:
            evaluation.update(selection_metric=quality['selection_metric'],
                              chamfer_l2_m2=quality['chamfer_l2_m2'])
        payload = None
        if quality['selection_score'] > best_generation_score:
            best_generation_score = quality['selection_score']
            payload = make_checkpoint(step)
            payload['generation_evaluation'] = evaluation
            _atomic_torch_save(payload,output/'best_generated.pt')
            _atomic_torch_save(payload,output/'best.pt')
        from .selection import rank_candidates, read_events, training_status
        manifest_path = output/'selection_candidates.json'
        candidates = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
        candidates = [r for r in candidates if r['protocol_fingerprint'] == fingerprint
                      and (output/r['path']).is_file() and r['step'] != step]
        relative = f'candidates/generation_{fingerprint[:12]}_step_{step:09}.pt'
        current = dict(evaluation, path=relative)
        ranking = rank_candidates(candidates+[current])
        retained = ranking[:args.generation_keep_best]
        if current in retained:
            if payload is None:
                payload = make_checkpoint(step)
                payload['generation_evaluation'] = evaluation
            (output/'candidates').mkdir(exist_ok=True)
            _atomic_torch_save(payload,output/relative)
        for row in ranking[args.generation_keep_best:]:
            path = output/row['path']
            if path.parent.resolve() != (output/'candidates').resolve():
                raise ValueError('Candidate manifest path escapes candidate directory')
            path.unlink(missing_ok=True)
        manifest_path.write_text(json.dumps(retained,indent=2)+'\n')
        report = training_status(read_events(metrics_path))
        if args.generation_selection_metric == 'chamfer-l2':
            report = dict(latest_step=step, selection_split=args.generation_eval_split,
                          selection_metric='D2M squared CD, autonomous variable counts',
                          best_chamfer_l2_m2=-best_generation_score)
        report.update(best_checkpoint='best_generated.pt', best_generation_score=best_generation_score,
                      candidate_checkpoints=retained,
                      selection_scope=f'highest score under {quality.get("selection_metric", "sequence macro empty-aware F1@10cm")} on {args.generation_eval_split}')
        (output/'training_status.json').write_text(json.dumps(report,indent=2)+'\n')

    if is_main:
        if generation_enabled and args.resume and (output/'best.pt').exists():
            old_meaning = checkpoint.get('checkpoint_meanings',{}).get('best.pt','')
            if old_meaning != config_record['checkpoint_meanings']['best.pt']:
                archive_champion(output/'best.pt',start_step)
        if generation_enabled and (output/'best_generated.pt').exists() and not (output/'best.pt').exists():
            shutil.copy2(output/'best_generated.pt',output/'best.pt')

    step = start_step
    last_eval_step = start_step
    last_generation_step = start_step
    stream_mode = "a" if args.resume and metrics_path.exists() else "w"
    stream = (metrics_path.open(stream_mode, encoding="utf-8")
              if is_main else open(os.devnull, "w", encoding="utf-8"))
    try:
        with stream, tqdm(
                total=target_step, initial=start_step,
                desc=f"Train [{device}]", unit="step", dynamic_ncols=True,
                mininterval=0.5,
                disable=args.no_progress or not is_main) as progress:
            iterator = iter(train_loader)
            train_module.train()
            for step in range(start_step + 1, target_step + 1):
                epoch, batch_number = train_sampler.epoch, train_sampler.batch_in_epoch
                epoch_label = (f'{epoch+1}/{args.epochs}' if args.epochs is not None
                               else str(epoch+1))
                if is_main:
                    progress.set_description(
                        f'Train [{device}] epoch {epoch_label}', refresh=False)
                try:
                    raw = next(iterator)
                except StopIteration:
                    iterator = iter(train_loader)
                    raw = next(iterator)
                batch = _to_device(raw, device)
                optimizer.zero_grad(set_to_none=True)
                if distributed:
                    loss = train_module(
                        batch["features"], batch["points"][:, :max_points],
                        batch["mask"][:, :max_points], batch["counts"],
                        generator=diffusion_generator,
                        **model_geometry_kwargs(batch),
                    )
                    losses = train_module.module.last_losses
                    if losses is None:
                        raise RuntimeError("DDP training module did not retain its loss dictionary")
                else:
                    losses = model.loss(
                        batch["features"], batch["points"][:, :max_points],
                        batch["mask"][:, :max_points], batch["counts"],
                        generator=diffusion_generator,
                        **model_geometry_kwargs(batch),
                    )
                    loss = losses["loss"]
                if loss.ndim != 0:
                    raise ValueError(f"Training loss must be scalar at step {step}")
                if not distributed and not bool(torch.isfinite(loss).item()):
                    raise FloatingPointError(
                        f"Nonfinite training loss at step {step}")
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if not bool(torch.isfinite(torch.as_tensor(grad_norm)).item()):
                    raise FloatingPointError(
                        f"Nonfinite gradient norm at step {step}")
                if args.warmup_steps:
                    warmup_scale = min(1.0, step / args.warmup_steps)
                    for group in optimizer.param_groups:
                        group["lr"] = args.lr * warmup_scale
                optimizer.step()
                train_sampler.advance()
                if ema_model is not None:
                    with torch.no_grad():
                        for target, source in zip(ema_model.parameters(), model.parameters()):
                            target.mul_(ema_decay).add_(source, alpha=1-ema_decay)
                        for target, source in zip(ema_model.buffers(), model.buffers()):
                            target.copy_(source)

                if is_main:
                    train_event = {"step": step, "split": "train", "epoch": epoch+1,
                                   "batch_in_epoch": batch_number+1,
                                   "batches_per_epoch": train_sampler.batches_per_epoch,
                                   "samples_in_batch": len(batch['counts']),
                                   "world_size": world_size,
                                   "global_batch_size": train_sampler.global_batch_size,
                                   "epoch_complete": train_sampler.batch_in_epoch == 0}
                    for key, value in losses.items():
                        if isinstance(value, torch.Tensor) and value.numel() == 1:
                            train_event[key] = float(value.detach().float().item())
                    train_event["grad_norm"] = float(
                        torch.as_tensor(grad_norm).detach().cpu().item())
                    _write_json_line(stream, train_event)
                    progress.set_postfix(
                        loss=f"{train_event['loss']:.4f}",
                        count=f"{train_event['count_loss']:.4f}",
                        denoise=f"{train_event['diffusion_loss']:.4f}", refresh=False)
                progress.update(1)

                eval_due = bool(args.eval_every and step % args.eval_every == 0
                                and val_available)
                if eval_due:
                    if is_main and val_loader is not None:
                        measured = validation_metrics(
                            validation_model, val_loader, max_points, device,
                            args.validation_seed, show_progress=not args.no_progress)
                        event = {"step": step, "split": "val",
                                 "validation_scope": "partial" if partial else "full",
                                 **(measured or {})}
                        _write_json_line(stream, event)
                        if measured and measured.get("selection_score") is not None:
                            if not partial and math.isfinite(measured["selection_score"]):
                                if measured["selection_score"] < best_score:
                                    best_score = measured["selection_score"]
                                    save_loss_best(step)
                        tqdm.write(
                            f"step {step}: train loss="
                            f"{train_event.get('loss', float('nan')):.6g}; val={measured}")
                    last_eval_step = step
                    if distributed:
                        dist.barrier()

                midpoint_due = midpoint_final and step == midpoint_step and step < target_step
                generation_due = bool(generation_enabled and generation_available and (
                    midpoint_due or (not midpoint_final and (
                        (generation_every and step % generation_every == 0)
                        or (args.generation_eval_each_epoch and train_sampler.batch_in_epoch == 0)))))
                if generation_due:
                    if is_main and (train_sampler.batch_in_epoch == 0 or midpoint_due):
                        # Persist the consumed epoch before potentially long generation evaluation.
                        _atomic_torch_save(make_checkpoint(step), output / 'last.pt')
                    if is_main and generation_data is not None:
                        if midpoint_due:
                            _atomic_torch_save(make_checkpoint(step), output / 'midpoint.pt')
                        quality = evaluate_generation()
                        _write_json_line(
                            stream, dict(step=step, split=args.generation_eval_split + (
                                '_generation_brief' if midpoint_due else '_generation'),
                                        partial=partial, **(quality or {})))
                        if midpoint_due:
                            payload = make_checkpoint(step)
                            payload['midpoint_monitor'] = dict(step=step, selection_eligible=False,
                                selection_score=quality.get('selection_score') if quality else None,
                                conditions=quality.get('conditions') if quality else 0,
                                protocol_fingerprint=quality.get('protocol_fingerprint') if quality else None)
                            _atomic_torch_save(payload, output / 'midpoint.pt')
                        else:
                            consider_generation(step, quality, stream)
                        tqdm.write(
                            f"step {step}: generated {args.generation_eval_split} "
                            f"{quality.get('selection_metric', 'F1@10cm') if quality else ''}="
                            f"{quality['selection_score'] if quality else None}")
                    last_generation_step = step
                    if distributed:
                        dist.barrier()

                if step % args.save_every == 0 or train_sampler.batch_in_epoch == 0:
                    if is_main:
                        _atomic_torch_save(make_checkpoint(step), output / "last.pt")

            final_step = target_step
            final_eval_due = bool(val_available and args.eval_every
                                  and final_step > start_step
                                  and last_eval_step != final_step)
            if final_eval_due:
                if is_main and val_loader is not None:
                    measured = validation_metrics(
                        validation_model, val_loader, max_points, device,
                        args.validation_seed, show_progress=not args.no_progress)
                    _write_json_line(stream, {
                        "step": final_step, "split": "val",
                        "validation_scope": "partial" if partial else "full",
                        **(measured or {}),
                    })
                    if (measured and measured.get("selection_score") is not None
                            and not partial
                            and math.isfinite(measured["selection_score"])
                            and measured["selection_score"] < best_score):
                        best_score = measured["selection_score"]
                        save_loss_best(final_step)
                    tqdm.write(f"step {final_step}: final val={measured}")
                last_eval_step = final_step
                if distributed:
                    dist.barrier()

            final_generation_due = bool(generation_enabled and generation_available
                                        and final_step > start_step
                                        and last_generation_step != final_step)
            if final_generation_due:
                if is_main and generation_data is not None:
                    _atomic_torch_save(make_checkpoint(final_step), output / 'last.pt')
                    quality = evaluate_generation(args.generation_final_eval_samples if midpoint_final else None,
                                                  final=True)
                    if args.generation_final_mmwaveflow_512:
                        report_path = output / 'final_evaluation.json'
                        report_path.write_text(json.dumps(dict(step=final_step,
                            weight_source=config_record['inference_weight_source'],
                            split=args.generation_eval_split, **(quality or {})),
                            indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
                        print(f'Final variable-count and fixed-512 report saved: {report_path}', flush=True)
                    _write_json_line(
                        stream, dict(step=final_step, split=args.generation_eval_split + '_generation',
                                    partial=partial, **(quality or {})))
                    consider_generation(final_step, quality, stream)
                last_generation_step = final_step
                if distributed:
                    dist.barrier()

            if is_main:
                _atomic_torch_save(make_checkpoint(final_step), output / "last.pt")
            if distributed:
                dist.barrier()
    finally:
        if distributed and dist.is_initialized():
            dist.destroy_process_group()
    if is_main:
        print(f"Training stopped at step {target_step}; complete epochs={train_sampler.epoch}, "
              f"batches into next epoch={train_sampler.batch_in_epoch}; artifacts: {output}")
    return 0


if __name__ == "__main__":  # explicit entry point only
    raise SystemExit(main())
