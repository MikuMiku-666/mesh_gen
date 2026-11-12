import json
from pathlib import Path
import sys

import pytest

from tools import run_v4_capacity_experiments as runner


def _args(tmp_path: Path, *extra: str):
    return runner.parse_args([
        "--output-root", str(tmp_path / "out"),
        "--cache-mmbody", str(tmp_path / "missing_mmbody"),
        "--cache-own", str(tmp_path / "missing_own"),
        *extra,
    ])


def test_plan_lists_default_variants_datasets_and_fixed_training_options(tmp_path):
    args = _args(tmp_path, "--plan-only")
    plan = runner.build_plan(args)

    assert [run["dataset"] for run in plan["runs"][:6]] == ["mmbody"] * 6
    assert [run["variant"] for run in plan["runs"][:6]] == list(runner.VARIANTS)
    assert [run["dataset"] for run in plan["runs"][6:]] == ["own"] * 6
    assert [run["epochs"] for run in plan["runs"][:6]] == [50] * 6
    assert [run["epochs"] for run in plan["runs"][6:]] == [15] * 6

    baseline = plan["runs"][0]["commands"]["train"]
    assert baseline[baseline.index("--noise-schedule") + 1] == "cosine"
    assert baseline[baseline.index("--diffusion-steps") + 1] == "1000"
    assert baseline[baseline.index("--ema-decay") + 1] == "0.999"
    assert baseline[baseline.index("--batch-size") + 1] == "32"
    assert baseline[baseline.index("--eval-every") + 1] == "0"
    assert baseline[baseline.index("--generation-eval-every") + 1] == "0"
    assert baseline[baseline.index("--num-workers") + 1] == "4"
    assert baseline[baseline.index("--memory-sequences") + 1] == "8"
    assert "--no-progress" not in baseline

    local = next(run for run in plan["runs"] if run["variant"] == "local")
    local_command = local["commands"]["train"]
    assert "--v4-local-geometry" in local_command
    assert local_command[local_command.index("--v4-local-neighbors") + 1] == "16"
    assert local_command[local_command.index("--v4-local-chunk-size") + 1] == "128"
    assert local_command[local_command.index("--v4-local-gate-power") + 1] == "2"


def test_data_loading_overrides_are_forwarded_and_manifested(tmp_path):
    args = _args(tmp_path, "--datasets", "own", "--variants", "baseline", "--preload-data",
                 "--num-workers", "4", "--memory-sequences", "24")
    plan = runner.build_plan(args)
    train = plan["runs"][0]["commands"]["train"]

    assert "--preload-data" in train
    assert train[train.index("--num-workers") + 1] == "4"
    assert train[train.index("--memory-sequences") + 1] == "24"
    training_config = plan["identity"]["config"]["training"]
    assert training_config["preload_data"] is True
    assert training_config["num_workers"] == 4
    assert training_config["memory_sequences"] == 24


def test_run_stage_tees_child_output_to_log_and_console(tmp_path, capsys):
    run_dir = tmp_path / "run"
    state = {"run_id": "own__baseline__seed1234", "dataset": "own", "variant": "baseline",
             "seed": 1234, "status": "pending", "stage": "pending", "pid": None,
             "output_dir": str(run_dir), "log_path": str(run_dir / "runner.log")}
    manifest = {"identity": {"fingerprint": "test"}, "runs": [state]}
    args = _args(tmp_path, "--datasets", "own", "--variants", "baseline")
    child = [sys.executable, "-c",
             "print(''.join(['tee', '-', 'output', '-', 'marker']))"]

    runner._run_stage(child, {"run_id": state["run_id"]}, manifest,
                      tmp_path / "manifest.json", tmp_path, "train", args)

    assert state["pid"] is None
    log_text = (run_dir / "runner.log").read_text(encoding="utf-8")
    assert "stage=train" in log_text
    assert "tee-output-marker" in log_text
    assert "tee-output-marker" in capsys.readouterr().out


def test_plan_only_prints_without_creating_output(tmp_path, capsys):
    output = tmp_path / "must_not_exist"
    status = runner.main([
        "--plan-only", "--output-root", str(output),
        "--cache-mmbody", str(tmp_path / "missing_mmbody"),
        "--cache-own", str(tmp_path / "missing_own"),
        "--datasets", "mmbody", "--variants", "baseline",
    ])

    assert status == 0
    assert json.loads(capsys.readouterr().out)["runs"][0]["dataset"] == "mmbody"
    assert not output.exists()


def test_manifest_resume_preserves_status_and_rejects_config_conflict(tmp_path):
    path = tmp_path / "manifest.json"
    identity = {"schema_version": 1, "config": {"code_sha256": "abc"}, "fingerprint": "one"}
    runs = [{"run_id": "mmbody__baseline__seed1234", "output_dir": str(tmp_path / "run")}]

    manifest = runner.open_manifest(path, identity, runs, resume=False)
    manifest["runs"][0]["status"] = "failed"
    runner._atomic_json(path, manifest)
    resumed = runner.open_manifest(path, identity, runs, resume=True)
    assert resumed["runs"][0]["status"] == "failed"

    different = {**identity, "fingerprint": "two"}
    with pytest.raises(runner.ManifestConflict):
        runner.open_manifest(path, different, runs, resume=True)


def test_training_command_only_resumes_an_existing_last_checkpoint(tmp_path):
    args = _args(tmp_path, "--datasets", "mmbody", "--variants", "baseline", "--devices", "2")
    spec = {
        "run_id": "mmbody__baseline__seed1234", "dataset": "mmbody", "variant": "baseline",
        "seed": 1234, "cache": str(tmp_path / "cache"), "output_dir": str(tmp_path / "run"),
        "epochs": 50,
    }
    fresh = runner.training_command(spec, args, resume=True)
    assert "--resume" not in fresh
    assert fresh[fresh.index("--device") + 1] == "cuda:0"

    output = Path(spec["output_dir"])
    output.mkdir()
    checkpoint = output / "last.pt"
    checkpoint.touch()
    resumed = runner.training_command(spec, args, resume=True)
    assert resumed[resumed.index("--resume") + 1] == str(checkpoint)


def test_multigpu_commands_use_visible_device_zero_for_train_and_eval(tmp_path):
    args = _args(tmp_path, "--datasets", "own", "--variants", "baseline", "--devices", "2", "3")
    spec = {
        "run_id": "own__baseline__seed1234", "dataset": "own", "variant": "baseline",
        "seed": 1234, "cache": str(tmp_path / "cache"), "output_dir": str(tmp_path / "run"),
        "epochs": 15,
    }
    train = runner.training_command(spec, args)
    evaluate = runner.evaluation_command(spec, args, "test")
    assert "--nproc-per-node" in train
    assert train[train.index("--device") + 1] == "cuda"
    assert evaluate[evaluate.index("--device") + 1] == "cuda:0"
    assert runner._command_env(spec, args)["CUDA_VISIBLE_DEVICES"] == "2,3"


def test_plan_identity_only_hashes_selected_cache_indexes(tmp_path):
    cache = tmp_path / "mmbody"
    cache.mkdir()
    index = {"splits": {"train": ["a"], "test": ["b"], "val": []}}
    index_path = cache / "index.json"
    index_path.write_text(json.dumps(index), encoding="utf-8")
    args = _args(tmp_path, "--datasets", "mmbody", "--variants", "baseline",
                 "--cache-mmbody", str(cache), "--cache-own", str(tmp_path / "unused"))

    plan = runner.build_plan(args)

    assert list(plan["cache_info"]) == ["mmbody"]
    assert plan["cache_info"]["mmbody"]["test_nonempty"] is True
    assert plan["identity"]["config"]["caches"]["mmbody"]["index_sha256"] == runner._file_hash(index_path)


def test_metric_extraction_uses_documented_nested_summary_schema():
    report = {
        "countMAE": 4.0,
        "countW1": 2.5,
        "generation_validation": {"sequence_macro": {
            "selection_f1_10cm": {"mean": 0.62},
            "chamfer_m": {"mean": 0.18},
            "count_absolute_error": {"mean": 3.5},
            "voxel_mass_tv_10cm": {"mean": 0.21},
            "neighbor_fraction_w1_10cm": {"mean": 0.04},
        }},
        "spatial_metrics": {"metric_summary": {
            "f1_10cm": {"mean": 0.60},
            "chamfer_m": {"mean": 0.20},
            "voxel_mass_tv_10cm": {"mean": 0.23},
            "neighbor_fraction_w1_10cm": {"mean": 0.05},
        }},
    }

    metrics = runner.extract_report_metrics(report)

    assert metrics["sequence_macro"]["f1_10cm"] == pytest.approx(0.62)
    assert metrics["sequence_macro"]["count_mae"] == pytest.approx(3.5)
    assert metrics["spatial"]["voxel_mass_tv_10cm"] == pytest.approx(0.23)
    assert metrics["spatial"]["neighbor_fraction_w1_10cm"] == pytest.approx(0.05)
    assert metrics["countMAE_all_samples"] == pytest.approx(4.0)
