import json
from collections import Counter, defaultdict
from pathlib import Path

from radar_diffusion.splits import (
    DEFAULT_SEED,
    SPLIT_ORDER,
    build_manifest,
    build_report,
    parse_sequence_name,
)


ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "analysis" / "diffusion_audit_20261102" / "audit.json"


def load_audit() -> dict:
    with AUDIT_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def test_subjects_and_repeated_takes_never_cross_splits() -> None:
    manifest = build_manifest(load_audit())
    split_by_subject: dict[str, set[str]] = defaultdict(set)
    split_by_sequence = {
        sequence: split
        for split, names in manifest["splits"].items()
        for sequence in names
    }
    for split, names in manifest["splits"].items():
        for name in names:
            split_by_subject[manifest["sequence_metadata"][name]["subject"]].add(split)

    assert set(split_by_sequence) == set(manifest["sequence_metadata"])
    assert all(len(splits) == 1 for splits in split_by_subject.values())
    assert split_by_sequence["normal_lzy_people1_fast_move_backwalk_001"] == split_by_sequence[
        "normal_lzy_people1_fast_move_backwalk_003"
    ]
    assert split_by_sequence["normal_qm_people1_fast_move_bend_001"] == split_by_sequence[
        "normal_qm_people1_fast_move_bend_003"
    ]


def test_multi_person_labels_are_excluded_and_all_inventory_is_accounted_for() -> None:
    audit = load_audit()
    manifest = build_manifest(audit)
    input_names = {item["sequence"] for item in audit["inventory"]}
    assigned_names = {
        name for split in SPLIT_ORDER for name in manifest["splits"][split]
    }
    excluded = {item["sequence"] for item in manifest["excluded"]}

    assert len(assigned_names) == 190
    assert len(excluded) == 50
    assert assigned_names.isdisjoint(excluded)
    assert assigned_names | excluded == input_names
    assert Counter(item["people"] for item in manifest["excluded"]) == {2: 45, 3: 5}
    assert all(manifest["sequence_metadata"][name]["people"] == 1 for name in assigned_names)


def test_split_manifest_is_deterministic_and_has_expected_protocol_fields() -> None:
    audit = load_audit()
    manifest = build_manifest(audit)
    repeated = build_manifest(audit)

    assert manifest == repeated
    assert manifest["version"] == 1
    assert manifest["protocol"] == "subject_disjoint"
    assert manifest["seed"] == DEFAULT_SEED == 20261102
    assert manifest["radar_file"] == "pointcloud/pcdata_aligned.csv"
    assert manifest["window"] == 15
    assert manifest["radar_position_m"] == [0, 0, 2.1]
    assert manifest["alignment"] == "row_order_pending_confirmation"
    assert set(manifest["splits"]) == set(SPLIT_ORDER)
    assert "not been verified" in manifest["identity_caveat"]
    assert "70/15/15" in manifest["selection_objective"]

    for split in SPLIT_ORDER:
        metrics = manifest["selection_summary"]["metrics"][split]
        assert metrics["sequences"] == len(manifest["splits"][split])
        assert metrics["frames"] > 0
        assert abs(metrics["sequence_ratio"] - manifest["selection_summary"]["target_ratios"][split]) < 0.10
        assert abs(metrics["frame_ratio"] - manifest["selection_summary"]["target_ratios"][split]) < 0.10
    for name, metadata in manifest["sequence_metadata"].items():
        assert metadata["group"] == metadata["subject"]
        assert metadata["people"] == 1
        assert isinstance(metadata["take"], int)
        assert metadata["action"]
        assert metadata["speed"]
        assert name in assigned_names_for(manifest)


def assigned_names_for(manifest: dict) -> set[str]:
    return {name for names in manifest["splits"].values() for name in names}


def test_parser_extracts_semantic_fields_from_delimited_name() -> None:
    fields = parse_sequence_name("fall_lzh-qm_people2_fast_move_sit-and-fall_007")

    assert fields == {
        "kind": "fall",
        "subject": "lzh-qm",
        "people": 2,
        "speed": "fast",
        "action": "move_sit-and-fall",
        "take": 7,
    }


def test_zero_audit_frame_sequence_is_not_excluded_by_split_builder() -> None:
    audit = load_audit()
    audit = json.loads(json.dumps(audit))
    target = "normal_fzz_people1_fast_move_bend_001"
    next(item for item in audit["inventory"] if item["sequence"] == target)["frames"] = 0

    manifest = build_manifest(audit)

    assert target in manifest["sequence_metadata"]
    assert manifest["sequence_metadata"][target]["frames"] == 0
    report = build_report(manifest)
    assert "empty or incomplete SMPL labels" in report
    assert "zero points should remain as valid count=0 supervision samples" in report
