"""Small CLI round-trip checks using a deterministic fake generator model."""
from __future__ import annotations

import importlib
import json
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class _TinyConfig:
    feature_dim: int
    window: int = 3
    width: int = 8
    blocks: int = 1
    heads: int = 2
    inducing: int = 2
    max_points: int = 1
    diffusion_steps: int = 4


class _TinyGenerator(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.count_head = torch.nn.Linear(config.feature_dim, config.max_points + 1)
        self.point_head = torch.nn.Linear(config.feature_dim, config.max_points * 3)

    def _pooled(self, features):
        return features.mean(dim=1)

    def count_logits(self, features):
        return self.count_head(self._pooled(features))

    def loss(self, features, points, mask, counts, *, generator=None):
        logits = self.count_logits(features)
        count_loss = F.cross_entropy(logits, counts)
        prediction = self.point_head(self._pooled(features)).view(-1, self.config.max_points, 3)
        width = min(points.shape[1], prediction.shape[1])
        valid_mask = mask[:, :width, None].to(points.dtype)
        denom = valid_mask.sum().clamp_min(1)
        diffusion_loss = (((prediction[:, :width] - points[:, :width]) ** 2) * valid_mask).sum() / denom
        return {"loss": count_loss + diffusion_loss,
                "count_loss": count_loss,
                "diffusion_loss": diffusion_loss}

    def sample(self, features, counts=None, steps=50, generator=None):
        del steps
        batch = len(features)
        if counts is None:
            counts = self.count_logits(features).argmax(dim=-1)
        size = self.config.max_points
        mask = torch.arange(size, device=features.device)[None, :] < counts[:, None]
        base = self.point_head(self._pooled(features)).view(batch, size, 3)
        noise = torch.randn(base.shape, device=base.device, generator=generator) * .01
        return {"counts": counts, "points": base + noise, "mask": mask}


def _write_cache(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    sequences = {}
    splits = {"train": ["train_a", "train_b"], "val": ["val_a"], "test": ["test_a"]}
    counts_by_sequence = {"train_a": [0, 1, 0], "train_b": [0, 0, 0],
                          "val_a": [0, 1, 0], "test_a": [0, 2, 0]}
    for seq, counts in counts_by_sequence.items():
        centers = np.asarray([1], dtype=np.int64)
        offsets = [0]
        attrs = []
        for count in counts:
            if count:
                attrs.extend([[float(i), 0.25, 1.0, 0.5] for i in range(count)])
            offsets.append(len(attrs))
        filename = f"{seq}.npz"
        np.savez_compressed(
            root / filename,
            centers=centers,
            offsets=np.asarray(offsets, dtype=np.int64),
            attributes=np.asarray(attrs, dtype=np.float32).reshape(-1, 4),
            translations=np.zeros((3, 3), dtype=np.float32),
            features=np.arange(6, dtype=np.float32).reshape(3, 2),
            frame_indices=np.arange(3, dtype=np.int64),
        )
        sequences[seq] = {"samples": 1, "file": filename}
    index = {
        "window": 3,
        "feature_dim": 2,
        "feature_version": "tiny_test_v1",
        "radar_position_m": [0.0, 0.0, 2.1],
        "max_points": 2,
        "partial": False,
        "alignment_status": "confirmed",
        "normalization_split": "train",
        "normalization": {"feature_mean": [0.0, 0.0],
                          "feature_scale": [1.0, 1.0], "xyz_scale": 1.0},
        "splits": splits,
        "sequences": sequences,
    }
    (root / "index.json").write_text(json.dumps(index), encoding="utf-8")


class CliRoundTripTests(unittest.TestCase):
    def test_train_evaluate_and_world_coordinate_sample(self):
        fake_model = types.ModuleType("radar_diffusion.model")
        fake_model.ModelConfig = _TinyConfig
        fake_model.SingleFrameGenerator = _TinyGenerator
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            cache = base / "cache"
            output = base / "run"
            _write_cache(cache)
            with patch.dict(sys.modules, {"radar_diffusion.model": fake_model}):
                for module_name in ("radar_diffusion.train", "radar_diffusion.evaluate",
                                    "radar_diffusion.sample"):
                    if module_name in sys.modules:
                        del sys.modules[module_name]
                train = importlib.import_module("radar_diffusion.train")
                evaluate = importlib.import_module("radar_diffusion.evaluate")
                sample = importlib.import_module("radar_diffusion.sample")

                self.assertEqual(train.main([
                    "--cache", str(cache), "--output", str(output), "--device", "cpu",
                    "--steps", "2", "--batch-size", "2", "--lr", "0.001",
                    "--width", "8", "--blocks", "1", "--heads", "2",
                    "--inducing", "2", "--diffusion-steps", "4",
                    "--eval-every", "1", "--save-every", "1",
                ]), 0)
                self.assertTrue((output / "last.pt").is_file())
                self.assertTrue((output / "best.pt").is_file())
                config = json.loads((output / "config.json").read_text(encoding="utf-8"))
                self.assertEqual(config["training_point_stats"]["max_points"], 1)
                self.assertEqual(config["alignment_status"], "confirmed")

                self.assertEqual(train.main([
                    "--cache", str(cache), "--output", str(output), "--device", "cpu",
                    "--steps", "3", "--batch-size", "2", "--lr", "0.001",
                    "--eval-every", "1", "--save-every", "1", "--resume", str(output / "last.pt"),
                ]), 0)
                resumed = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
                self.assertEqual(resumed["step"], 3)
                self.assertEqual(resumed["format_version"], 2)
                self.assertIn("diffusion_generator_rng_state", resumed)

                val_report_path = base / "val.json"
                self.assertEqual(evaluate.main([
                    "--cache", str(cache), "--checkpoint", str(output / "best.pt"),
                    "--split", "val", "--max-batches", "0", "--sample-steps", "2",
                    "--device", "cpu", "--output", str(val_report_path),
                ]), 0)
                val_report = json.loads(val_report_path.read_text(encoding="utf-8"))
                self.assertEqual(val_report["scored_examples"], 1)
                self.assertIsNotNone(val_report["countNLL"])
                self.assertIsNotNone(val_report["countNLL_capped"])
                self.assertIsNotNone(val_report["countW1"])
                self.assertIn("chamferMean", val_report)

                test_report_path = base / "test.json"
                evaluate.main([
                    "--cache", str(cache), "--checkpoint", str(output / "best.pt"),
                    "--split", "test", "--max-batches", "0", "--device", "cpu",
                    "--output", str(test_report_path),
                ])
                test_report = json.loads(test_report_path.read_text(encoding="utf-8"))
                self.assertEqual(test_report["overflow_examples"], 1)
                self.assertEqual(test_report["scored_examples"], 0)
                self.assertIsNone(test_report["countNLL"])

                condition = base / "condition.npz"
                np.savez_compressed(condition,
                                    raw_features=np.asarray([[1., 2.], [3., 4.], [5., 6.]], np.float32),
                                    center=np.asarray([10., 20., 30.], np.float32),
                                    feature_version=np.asarray("tiny_test_v1"),
                                    radar_position_m=np.asarray([0., 0., 2.1], np.float32))
                generated_path = base / "generated.npz"
                self.assertEqual(sample.main([
                    "--checkpoint", str(output / "best.pt"), "--condition", str(condition),
                    "--output", str(generated_path), "--samples", "2", "--steps", "3",
                    "--count", "0", "--seed", "7", "--device", "cpu",
                ]), 0)
                with np.load(generated_path, allow_pickle=False) as generated:
                    self.assertEqual(generated["counts"].tolist(), [0, 0])
                    self.assertEqual(generated["points"].shape, (2, 1, 3))
                    self.assertFalse(generated["mask"].any())
                    metadata = json.loads(str(generated["metadata"].item()))
                    self.assertTrue(metadata["manual_count"])
                    self.assertEqual(metadata["count_mode"], "user_forced")

                partial_index_path = cache / "index.json"
                partial_index = json.loads(partial_index_path.read_text(encoding="utf-8"))
                partial_index["partial"] = True
                partial_index_path.write_text(json.dumps(partial_index), encoding="utf-8")
                partial_output = base / "partial_run"
                train.main([
                    "--cache", str(cache), "--output", str(partial_output), "--device", "cpu",
                    "--steps", "1", "--batch-size", "2", "--lr", "0.001",
                    "--width", "8", "--blocks", "1", "--heads", "2",
                    "--inducing", "2", "--diffusion-steps", "4",
                    "--eval-every", "1", "--save-every", "1",
                ])
                self.assertFalse((partial_output / "best.pt").exists())
                partial_metrics = [json.loads(line) for line in
                                   (partial_output / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
                partial_validation = [row for row in partial_metrics if row.get("split") == "val"]
                self.assertTrue(partial_validation)
                self.assertEqual(partial_validation[-1]["validation_scope"], "partial")


if __name__ == "__main__":
    unittest.main()
