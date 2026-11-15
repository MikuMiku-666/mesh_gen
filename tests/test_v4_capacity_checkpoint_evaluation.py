"""Recovery must never train or modify the original experiment."""
from contextlib import contextmanager
import json
from pathlib import Path

import pytest

from tools import evaluate_v4_capacity_checkpoints as evaluation


@pytest.fixture
def setup(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "index.json").write_text(json.dumps({
        "splits": {"train": ["train"], "test": ["test"], "val": ["val"]}}))
    runs = []
    for variant in ("baseline", "combined"):
        run_id = f"own__{variant}__seed1234"
        directory = source / run_id
        directory.mkdir()
        (directory / "last.pt").write_bytes(b"saved-checkpoint")
        (directory / "runner.log").write_text("original training log")
        runs.append({"run_id": run_id, "dataset": "own", "variant": variant,
                     "seed": 1234, "cache": str(cache), "output_dir": str(directory),
                     "model_parameter_count": 123})
    manifest = {"identity": {"config": {
        "code_sha256": "historical-code-hash",
        "caches": {"own": evaluation.runner._cache_info(cache, require_valid=True)},
        "evaluation": {"max_examples": 512, "batch_size": 8, "sample_steps": 50,
                       "samples_per_condition": 2, "seed": 20261103,
                       "cohort_seed": 20261103}}}, "runs": runs}
    (source / "manifest.json").write_text(json.dumps(manifest))
    args = evaluation.parse_args(["--source-root", str(source), "--output-root",
                                  str(tmp_path / "reports"), "--eval-seeds", "10", "20"])
    calls = []

    @contextmanager
    def lock(output):
        output.mkdir(parents=True, exist_ok=True)
        yield

    def stage(command, spec, manifest, path, output, name, args):
        assert command[1:3] == ["-m", "radar_diffusion.evaluate"]
        assert "train" not in name
        calls.append((spec["run_id"], name))
        seed = int(command[command.index("--seed") + 1])
        split = command[command.index("--split") + 1]
        report = {"generation_protocol_fingerprint": f"protocol-{split}-{seed}",
                  "checkpoint_step": 51300, "selected_examples": 512,
                  "generated_conditions": 512, "countMAE": seed,
                  "seed": seed, "split": split, "cohort_seed": 20261103,
                  "sample_steps": 50, "samples_per_condition": 2, "max_examples": 512,
                  "generation_validation": {"sequence_macro": {
                      "selection_f1_10cm": {"mean": seed / 100}}}}
        evaluation.runner._atomic_json(Path(command[-1]), report)

    monkeypatch.setattr(evaluation.runner, "_exclusive_manifest_lock", lock)
    monkeypatch.setattr(evaluation.runner, "_run_timed_stage", stage)
    return args, source, cache, calls


def test_plan_preserves_protocol_and_expands_shared_seeds_without_training(setup):
    args, source, _, _ = setup
    plan = evaluation.build_plan(args)
    assert len(plan["runs"]) == 4
    assert not args.output_root.exists()
    assert [r["eval_seed"] for r in plan["runs"]] == [10, 20, 10, 20]
    for spec in plan["runs"]:
        assert set(spec["commands"]) == {"test", "val"}
        for split, cmd in spec["commands"].items():
            assert cmd[cmd.index("--cohort-seed") + 1] == "20261103"
            assert cmd[cmd.index("--samples-per-condition") + 1] == "2"
            assert cmd[cmd.index("--sample-steps") + 1] == "50"
            assert cmd[cmd.index("--max-examples") + 1] == "512"
            assert Path(cmd[cmd.index("--checkpoint") + 1]).is_relative_to(source)
            assert Path(cmd[-1]).is_relative_to(args.output_root)


def test_run_keeps_source_unchanged_and_aggregates_seeds(setup):
    args, source, _, calls = setup
    before = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    assert evaluation.main(["--source-root", str(source), "--output-root", str(args.output_root),
                            "--eval-seeds", "10", "20"]) == 0
    assert len(calls) == 8
    assert before == {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    summary = json.loads((args.output_root / "aggregate_summary.json").read_text())
    assert len(summary["rows"]) == 4
    for row in summary["rows"]:
        assert row["eval_seed_count"] == 2
        assert row["sequence_macro_f1_10cm_mean"] == pytest.approx(0.15)
        assert row["sequence_macro_f1_10cm_std"] == pytest.approx(0.070710678)
        assert row["sequence_macro_chamfer_m_mean"] is None
    args.resume = True
    assert evaluation.run(args, evaluation.build_plan(args)) == 0
    assert len(calls) == 8
    report = next(args.output_root.glob("*/evaluation_test.json"))
    report.write_text("{}")
    with pytest.raises(evaluation.runner.ManifestConflict, match="Saved report changed"):
        evaluation.run(args, evaluation.build_plan(args))


def test_resume_after_failure_skips_only_recorded_reports(setup, monkeypatch):
    args, _, _, calls = setup
    original = evaluation.runner._run_timed_stage

    def fail_val(*positional):
        if positional[-2] == "evaluate:val":
            raise RuntimeError("evaluation interrupted")
        original(*positional)

    monkeypatch.setattr(evaluation.runner, "_run_timed_stage", fail_val)
    plan = evaluation.build_plan(args)
    with pytest.raises(RuntimeError, match="interrupted"):
        evaluation.run(args, plan)
    assert len(calls) == 1
    monkeypatch.setattr(evaluation.runner, "_run_timed_stage", original)
    args.resume = True
    evaluation.run(args, evaluation.build_plan(args))
    assert len(calls) == 8


def test_rejects_changed_source_cache_and_missing_checkpoint(setup):
    args, source, cache, _ = setup
    index = cache / "index.json"
    raw = index.read_bytes()
    index.write_bytes(raw + b"\n")
    with pytest.raises(evaluation.runner.ManifestConflict, match="cache index changed"):
        evaluation.build_plan(args)
    index.write_bytes(raw)
    next(source.glob("*/last.pt")).unlink()
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        evaluation.build_plan(args)


def test_input_changes_and_seed_changes_prevent_resume(setup):
    args, source, _, _ = setup
    plan = evaluation.build_plan(args)
    checkpoint = next(source.glob("*/last.pt"))
    raw = checkpoint.read_bytes()
    checkpoint.write_bytes(b"changed")
    with pytest.raises(evaluation.runner.ManifestConflict, match="checkpoint changed"):
        evaluation.verify_inputs(plan["identity"])
    checkpoint.write_bytes(raw)
    evaluation.run(args, plan)
    args.resume = True
    args.eval_seeds = [30]
    with pytest.raises(evaluation.runner.ManifestConflict, match="differ"):
        evaluation.run(args, evaluation.build_plan(args))


def test_only_combined_and_non_nested_output(setup):
    args, source, _, _ = setup
    args.run_ids = ["own__combined__seed1234"]
    assert len(evaluation.build_plan(args)["runs"]) == 2
    args.output_root = source / "new_reports"
    with pytest.raises(ValueError, match="non-nested"):
        evaluation.build_plan(args)


def test_aggregate_rejects_mismatched_model_protocols(setup):
    args, _, _, _ = setup
    evaluation.run(args, evaluation.build_plan(args))
    manifest = json.loads((args.output_root / "manifest.json").read_text())
    report_path = Path(manifest["runs"][-1]["test_report"])
    report = json.loads(report_path.read_text())
    report["generation_protocol_fingerprint"] = "different-cohort"
    report_path.write_text(json.dumps(report))
    with pytest.raises(evaluation.runner.ManifestConflict, match="protocols differ"):
        evaluation.write_aggregate(args.output_root, manifest)


def test_default_generation_seeds_and_duplicate_rejection():
    args = evaluation.parse_args(["--source-root", "source", "--output-root", "out"])
    assert args.eval_seeds == [20261103, 20261104, 20261105]
    with pytest.raises(SystemExit):
        evaluation.parse_args(["--source-root", "source", "--output-root", "out",
                               "--eval-seeds", "1", "1"])


def test_report_rejects_wrong_seed(setup):
    args, _, _, _ = setup
    plan = evaluation.build_plan(args)
    evaluation.run(args, plan)
    report = json.loads(next(args.output_root.glob("*/evaluation_test.json")).read_text())
    report["seed"] = 999
    with pytest.raises(evaluation.runner.ManifestConflict, match="Report settings differ"):
        evaluation.validate_report(report, plan["runs"][0], "test", plan["identity"])
