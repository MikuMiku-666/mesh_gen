"""Build a reproducible subject-disjoint split from an audit inventory.

Only sequence names and audited frame counts are read.  In particular, this
module does not open point-cloud files or inspect model or generation results.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_SEED = 20261102
TARGET_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
SPLIT_ORDER = ("train", "val", "test")
RATIO_ERROR_REGRET_TOLERANCE = 0.005

# Names have a fixed semantic structure, but subject and action strings can
# contain hyphens/underscores.  Capture fields by delimiters rather than by
# assuming a particular number of underscore-separated array positions.
SEQUENCE_NAME_RE = re.compile(
    r"^(?P<kind>[^_]+)_"
    r"(?P<subject>.+?)_people(?P<people>\d+)_"
    r"(?P<speed>[^_]+)_"
    r"(?P<action>.+)_"
    r"(?P<take>\d+)$"
)

IDENTITY_CAVEAT = (
    "subject is parsed from the directory identity code before _peopleN_ and is "
    "used only as a split key. The code-to-person mapping has not been verified, "
    "so real-world identity separation cannot be claimed."
)


def parse_sequence_name(sequence: str) -> dict[str, Any]:
    """Parse the semantic fields in one sequence name or raise ValueError."""
    match = SEQUENCE_NAME_RE.fullmatch(sequence)
    if match is None:
        raise ValueError(f"sequence name does not match the expected pattern: {sequence!r}")
    fields: dict[str, Any] = match.groupdict()
    fields["people"] = int(fields["people"])
    fields["take"] = int(fields["take"])
    if not fields["kind"] or not fields["subject"] or not fields["speed"] or not fields["action"]:
        raise ValueError(f"sequence name has an empty semantic field: {sequence!r}")
    return fields


def _read_inventory(audit: dict[str, Any]) -> list[dict[str, Any]]:
    inventory = audit.get("inventory")
    if not isinstance(inventory, list):
        raise ValueError("audit must contain an inventory list")
    declared_count = audit.get("sequence_count")
    if declared_count is not None and declared_count != len(inventory):
        raise ValueError(
            f"audit sequence_count ({declared_count}) does not match inventory length ({len(inventory)})"
        )

    names: set[str] = set()
    normalized: list[dict[str, Any]] = []
    for item in inventory:
        if not isinstance(item, dict):
            raise ValueError("every inventory entry must be an object")
        name = item.get("sequence")
        frames = item.get("frames")
        if not isinstance(name, str):
            raise ValueError("every inventory entry must have a string sequence field")
        if name in names:
            raise ValueError(f"duplicate sequence name in audit inventory: {name}")
        names.add(name)
        if isinstance(frames, bool) or not isinstance(frames, int) or frames < 0:
            raise ValueError(f"frames must be a nonnegative integer for {name!r}")
        parsed = parse_sequence_name(name)
        normalized.append({"sequence": name, "frames": frames, **parsed})
    return normalized


def _absolute_share_error(actual: list[int], total: int) -> float:
    return sum(
        abs(actual[index] / total - TARGET_RATIOS[split])
        for index, split in enumerate(SPLIT_ORDER)
    )


def _select_subjects(
    sequences: list[dict[str, Any]], seed: int
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sequence in sequences:
        by_subject[sequence["subject"]].append(sequence)

    subjects = sorted(by_subject)
    if len(subjects) < 5:
        raise ValueError(
            "at least five single-person subject codes are required for train plus two val and two test subjects"
        )

    total_sequences = len(sequences)
    total_frames = sum(sequence["frames"] for sequence in sequences)
    if total_sequences == 0 or total_frames <= 0:
        raise ValueError("single-person inventory must have sequences and a positive total frame count")

    actions_by_subject = {
        subject: {sequence["action"] for sequence in by_subject[subject]}
        for subject in subjects
    }
    action_support = Counter(
        action for subject_actions in actions_by_subject.values() for action in subject_actions
    )
    common_action_threshold = max(1, math.ceil(0.30 * len(subjects)))
    major_actions = sorted(
        action
        for action, subject_count in action_support.items()
        if subject_count >= common_action_threshold
    )
    all_actions = sorted(action_support)

    subject_sequences = {
        subject: len(by_subject[subject]) for subject in subjects
    }
    subject_frames = {
        subject: sum(sequence["frames"] for sequence in by_subject[subject])
        for subject in subjects
    }
    subject_has_fall = {
        subject: any(sequence["kind"] == "fall" for sequence in by_subject[subject])
        for subject in subjects
    }

    # Enumerate every assignment of two identities to validation and two to
    # test.  Remaining identities are training identities.  A seeded order is
    # used only to resolve assignments tied on the label-only objective.
    tie_order = subjects.copy()
    random.Random(seed).shuffle(tie_order)
    tie_rank = {subject: rank for rank, subject in enumerate(tie_order)}

    candidates: list[dict[str, Any]] = []
    for val_subjects in itertools.combinations(subjects, 2):
        remaining = [subject for subject in subjects if subject not in val_subjects]
        for test_subjects in itertools.combinations(remaining, 2):
            val_set = set(val_subjects)
            test_set = set(test_subjects)
            train_subjects = [
                subject for subject in subjects if subject not in val_set | test_set
            ]
            chosen = {
                "train": train_subjects,
                "val": list(val_subjects),
                "test": list(test_subjects),
            }

            seq_counts: list[int] = []
            frame_counts: list[int] = []
            action_sets: dict[str, set[str]] = {}
            fall_split_count = 0
            for split in SPLIT_ORDER:
                group_subjects = chosen[split]
                seq_counts.append(sum(subject_sequences[s] for s in group_subjects))
                frame_counts.append(sum(subject_frames[s] for s in group_subjects))
                action_sets[split] = set().union(
                    *(actions_by_subject[s] for s in group_subjects)
                )
                fall_split_count += int(any(subject_has_fall[s] for s in group_subjects))

            missing_major_actions = {
                split: sorted(set(major_actions) - action_sets[split])
                for split in SPLIT_ORDER
            }
            sequence_error = _absolute_share_error(seq_counts, total_sequences)
            frame_error = _absolute_share_error(frame_counts, total_frames)
            combined_ratio_error = (sequence_error + frame_error) / 2
            tie_signature = (
                tuple(sorted(tie_rank[s] for s in chosen["val"])),
                tuple(sorted(tie_rank[s] for s in chosen["test"])),
            )
            candidates.append(
                {
                    "assignment": chosen,
                    "components": {
                        "sequence_counts": dict(zip(SPLIT_ORDER, seq_counts)),
                        "frame_counts": dict(zip(SPLIT_ORDER, frame_counts)),
                        "action_sets": action_sets,
                        "missing_major_actions": missing_major_actions,
                        "fall_covered_splits": fall_split_count,
                        "sequence_ratio_absolute_error": sequence_error,
                        "frame_ratio_absolute_error": frame_error,
                        "combined_ratio_absolute_error": combined_ratio_error,
                    },
                    "missing_major_count": sum(
                        len(missing_major_actions[split]) for split in SPLIT_ORDER
                    ),
                    "tie_signature": tie_signature,
                }
            )

    max_fall_coverage = max(
        candidate["components"]["fall_covered_splits"] for candidate in candidates
    )
    fall_candidates = [
        candidate
        for candidate in candidates
        if candidate["components"]["fall_covered_splits"] == max_fall_coverage
    ]
    best_possible_ratio_error = min(
        candidate["components"]["combined_ratio_absolute_error"]
        for candidate in fall_candidates
    )
    ratio_candidates = [
        candidate
        for candidate in fall_candidates
        if candidate["components"]["combined_ratio_absolute_error"]
        <= best_possible_ratio_error + RATIO_ERROR_REGRET_TOLERANCE + 1e-12
    ]
    selected = min(
        ratio_candidates,
        key=lambda candidate: (
            candidate["missing_major_count"],
            candidate["components"]["combined_ratio_absolute_error"],
            candidate["components"]["frame_ratio_absolute_error"],
            candidate["components"]["sequence_ratio_absolute_error"],
            candidate["tie_signature"],
        ),
    )
    best_assignment = selected["assignment"]
    best_components = selected["components"]
    best_components["best_possible_combined_ratio_error"] = best_possible_ratio_error
    best_components["ratio_error_regret"] = (
        best_components["combined_ratio_absolute_error"] - best_possible_ratio_error
    )
    for split in SPLIT_ORDER:
        best_assignment[split] = sorted(best_assignment[split])
    facts = {
        "subjects": by_subject,
        "total_sequences": total_sequences,
        "total_frames": total_frames,
        "actions": all_actions,
        "major_actions": major_actions,
        "common_action_threshold": common_action_threshold,
        "components": best_components,
    }
    return best_assignment, facts


def build_manifest(audit: dict[str, Any], seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """Create the v1 manifest from audit inventory names and frame counts."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    entries = _read_inventory(audit)
    single_person = [entry for entry in entries if entry["people"] == 1]
    excluded_entries = [entry for entry in entries if entry["people"] != 1]
    if len({entry["subject"] for entry in single_person}) != 13:
        raise ValueError(
            "this v1 manifest requires the audited 13 single-person subject codes"
        )

    assignment, facts = _select_subjects(single_person, seed)
    sequence_to_split = {
        sequence["sequence"]: split
        for split, subjects in assignment.items()
        for subject in subjects
        for sequence in facts["subjects"][subject]
    }
    split_names = {
        split: sorted(
            sequence_name
            for sequence_name, assigned_split in sequence_to_split.items()
            if assigned_split == split
        )
        for split in SPLIT_ORDER
    }
    metadata = {
        entry["sequence"]: {
            "subject": entry["subject"],
            "people": entry["people"],
            "speed": entry["speed"],
            "action": entry["action"],
            "take": entry["take"],
            "kind": entry["kind"],
            "frames": entry["frames"],
            "group": entry["subject"],
        }
        for entry in sorted(single_person, key=lambda item: item["sequence"])
    }

    total_sequences = facts["total_sequences"]
    total_frames = facts["total_frames"]
    components = facts["components"]
    split_metrics: dict[str, Any] = {}
    split_action_coverage: dict[str, Any] = {}
    fall_coverage: dict[str, Any] = {}
    for split in SPLIT_ORDER:
        names = split_names[split]
        frames = sum(metadata[name]["frames"] for name in names)
        actions = sorted({metadata[name]["action"] for name in names})
        fall_names = [name for name in names if metadata[name]["kind"] == "fall"]
        fall_subjects = sorted({metadata[name]["subject"] for name in fall_names})
        split_metrics[split] = {
            "sequences": len(names),
            "frames": frames,
            "sequence_ratio": len(names) / total_sequences,
            "frame_ratio": frames / total_frames,
        }
        split_action_coverage[split] = {
            "covered": actions,
            "missing": sorted(set(facts["actions"]) - set(actions)),
            "major_covered": sorted(set(facts["major_actions"]) & set(actions)),
            "major_missing": sorted(set(facts["major_actions"]) - set(actions)),
        }
        fall_coverage[split] = {
            "sequences": len(fall_names),
            "subjects": fall_subjects,
            "actions": sorted({metadata[name]["action"] for name in fall_names}),
        }

    excluded = [
        {
            "sequence": entry["sequence"],
            "people": entry["people"],
            "reason": f"people={entry['people']}; multi-person label excluded",
        }
        for entry in sorted(excluded_entries, key=lambda item: item["sequence"])
    ]
    selection_objective = (
        "Exhaustively enumerate assignments of two subject codes to val and two to test, "
        "with all remaining codes in train. First maximize the number of splits containing "
        "a fall sequence. Among those candidates, retain assignments whose combined "
        "sequence-share and original-frame-share error from 70/15/15 is within 0.005 of the best possible; "
        "within that band, minimize missing actions present in at least "
        f"{facts['common_action_threshold']} subject codes, then minimize ratio error. "
        f"Seed {seed} resolves exact ties. Uses sequence labels and audited frame counts only."
    )

    return {
        "version": 1,
        "protocol": "subject_disjoint",
        "seed": seed,
        "radar_file": "pointcloud/pcdata_aligned.csv",
        "window": 15,
        "radar_position_m": [0, 0, 2.1],
        "alignment": "row_order_pending_confirmation",
        "identity_caveat": IDENTITY_CAVEAT,
        "selection_objective": selection_objective,
        "selection_summary": {
            "subjects": {
                split: assignment[split] for split in SPLIT_ORDER
            },
            "target_ratios": TARGET_RATIOS,
            "metrics": split_metrics,
            "common_action_support_min_subjects": facts["common_action_threshold"],
            "major_actions": facts["major_actions"],
            "action_coverage": split_action_coverage,
            "fall_coverage": fall_coverage,
            "objective_components": {
                "fall_covered_splits": components["fall_covered_splits"],
                "missing_major_actions_per_split": {
                    split: components["missing_major_actions"][split]
                    for split in SPLIT_ORDER
                },
                "sequence_ratio_absolute_error": components[
                    "sequence_ratio_absolute_error"
                ],
                "frame_ratio_absolute_error": components[
                    "frame_ratio_absolute_error"
                ],
                "combined_ratio_absolute_error": components[
                    "combined_ratio_absolute_error"
                ],
                "best_possible_combined_ratio_error": components[
                    "best_possible_combined_ratio_error"
                ],
                "ratio_error_regret": components["ratio_error_regret"],
                "ratio_error_regret_tolerance": RATIO_ERROR_REGRET_TOLERANCE,
            },
        },
        "splits": split_names,
        "sequence_metadata": metadata,
        "excluded": excluded,
    }


def build_report(manifest: dict[str, Any]) -> str:
    """Render a concise, auditable report from the manifest alone."""
    summary = manifest["selection_summary"]
    lines = [
        "# Single-person subject-disjoint split v1",
        "",
        "## Protocol and scope",
        "",
        "This is a subject-disjoint split for cross-subject generalization. Every sequence, action, and take with the same parsed subject code stays in one split.",
        "",
        "The manifest was derived only from audit inventory sequence labels and frame counts. It did not read point-cloud files or use generation or downstream evaluation results to choose identities.",
        "",
        f"Identity caveat: {manifest['identity_caveat']}",
        "",
        "Sequences labeled people2 or people3 are excluded because the v1 target is a single-person label set. A sequence is not excluded because a radar frame contains no points. The loader should filter windows with empty or incomplete SMPL labels; timestamped radar frames with zero points should remain as valid count=0 supervision samples.",
        "",
        f"Radar reference: `{manifest['radar_file']}`; window: {manifest['window']}; radar position (m): `{manifest['radar_position_m']}`; alignment: `{manifest['alignment']}`.",
        "",
        "## Selection objective",
        "",
        manifest["selection_objective"],
        "",
        "## Split counts and subject codes",
        "",
        "| Split | Subject codes | Subjects | Sequences | Original frames | Sequence share | Frame share | Fall sequences |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    fall_coverage = summary["fall_coverage"]
    for split in SPLIT_ORDER:
        metric = summary["metrics"][split]
        subjects = summary["subjects"][split]
        lines.append(
            f"| {split} | {', '.join(subjects)} | {len(subjects)} | {metric['sequences']} | "
            f"{metric['frames']:,} | {metric['sequence_ratio']:.1%} | {metric['frame_ratio']:.1%} | "
            f"{fall_coverage[split]['sequences']} |"
        )

    all_actions = sorted(
        {
            action
            for coverage in summary["action_coverage"].values()
            for action in coverage["covered"]
        }
    )
    lines.extend(
        [
            "",
            "## Action coverage",
            "",
            f"Action labels present in the single-person set ({len(all_actions)}): {', '.join(all_actions)}.",
            f"Common-action threshold: present in at least {summary['common_action_support_min_subjects']} of 13 subject codes.",
            "",
        ]
    )
    for split in SPLIT_ORDER:
        coverage = summary["action_coverage"][split]
        falls = fall_coverage[split]
        lines.append(f"### {split}")
        lines.append("")
        lines.append(
            f"Covered {len(coverage['covered'])}/{len(all_actions)} action labels: "
            f"{', '.join(coverage['covered'])}."
        )
        missing = coverage["missing"]
        lines.append(
            "Missing action labels: " + (", ".join(missing) if missing else "none") + "."
        )
        major_missing = coverage["major_missing"]
        lines.append(
            "Missing common actions: "
            + (", ".join(major_missing) if major_missing else "none")
            + "."
        )
        lines.append(
            f"Fall coverage: {falls['sequences']} sequences from {len(falls['subjects'])} subject codes "
            f"({', '.join(falls['subjects']) if falls['subjects'] else 'none'}); "
            f"fall action labels: {', '.join(falls['actions']) if falls['actions'] else 'none'}."
        )
        lines.append("")

    excluded_counts = Counter(item["people"] for item in manifest["excluded"])
    total_single_sequences = sum(summary["metrics"][s]["sequences"] for s in SPLIT_ORDER)
    total_single_frames = sum(summary["metrics"][s]["frames"] for s in SPLIT_ORDER)
    lines.extend(
        [
            "## Exclusions and totals",
            "",
            f"Included: {total_single_sequences} single-person sequences and {total_single_frames:,} original frames across {sum(len(summary['subjects'][s]) for s in SPLIT_ORDER)} subject codes.",
            f"Excluded: {len(manifest['excluded'])} sequences (people2: {excluded_counts.get(2, 0)}; people3: {excluded_counts.get(3, 0)}).",
            "",
            "The manifest is a label-list split only. Filtering empty or incomplete SMPL-label windows remains a loader responsibility; timestamped zero-point radar frames remain valid count=0 samples. The pending row-order alignment is not established by matching frame counts.",
            "",
        ]
    )
    return "\n".join(lines)


def generate_files(audit_path: Path, output_path: Path, report_path: Path) -> dict[str, Any]:
    with audit_path.open("r", encoding="utf-8") as handle:
        audit = json.load(handle)
    manifest = build_manifest(audit)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report_path.write_text(build_report(manifest), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build a subject-disjoint single-person split from audit inventory labels."
    )
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = generate_files(args.audit, args.output, args.report)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        parser.error(str(error))
    summary = manifest["selection_summary"]
    for split in SPLIT_ORDER:
        metric = summary["metrics"][split]
        print(
            f"{split}: subjects={','.join(summary['subjects'][split])} "
            f"sequences={metric['sequences']} frames={metric['frames']}"
        )
    print(f"excluded={len(manifest['excluded'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
