#!/usr/bin/env bash
# Invoke with bash; keep each stage in the foreground so failures stop the job.
set -euo pipefail
cd "$(dirname "$0")/.."
MESH_ROOT="$PWD"
PYTHON="${PYTHON:-/root/miniconda3/envs/PT/bin/python}"
SMPL_ROOT="${SMPL_ROOT:-/mnt/data/lzy/workspace/mm-smpl}"
OUT="${OUT:-$MESH_ROOT/runs/v6_synth_v4cosine_v2}"
VELOCITY="${VELOCITY:-$MESH_ROOT/runs/v4_s48_cosine_velocity_v2}"
XYZ="$MESH_ROOT/runs/v4_s48_ddp_b128_cosine/best_generated.pt"
CACHE="$MESH_ROOT/data_cache/single_person_v4_visibility_training"
V6="$SMPL_ROOT/checkpoints/smplv6/v6_ptv2_enc3_g6_8_10_w51_b32/best.pt"
MANIFEST="$SMPL_ROOT/checkpoints/smpl/dataset_split.json"
GT="$SMPL_ROOT/outputs/smpl_evaluation/v6_native_earlystop"
PILOT="${OUT}_pilot"
SETS=(pred_s20261112 pred_s20261113 pred_s20261114 gt_s20261112)

export_clouds() {
  "$PYTHON" tools/export_v6_synthetic.py \
    --cache "$CACHE" --checkpoint "$XYZ" \
    --source-data-root "$SMPL_ROOT/dataset" --source-split-manifest "$MANIFEST" \
    --steps 50 --batch-size 8 --device cuda --resume "$@"
}

evaluate_set() {
  local root="$1" name="$2" report="$3"
  # An existing cache is forbidden even on reruns.
  local empty_cache="$root/unused_fps_cache/$name"
  mkdir -p "$empty_cache"
  if [[ -n "$(find "$empty_cache" -mindepth 1 -print -quit)" ]]; then
    echo "Expected an empty FPS cache: $empty_cache" >&2
    return 1
  fi
  (
    cd "$SMPL_ROOT"
    "$PYTHON" eval_smpl.py --version v6 --checkpoint "$V6" \
      --data-root "$root/$name" --cache-root "$empty_cache" \
      --split-manifest "$root/split.json" --out-dir "$report" --device cuda
  )
  "$PYTHON" - "$report/coverage.csv" <<'PY'
import csv, sys
with open(sys.argv[1], newline='') as handle:
    rows = list(csv.DictReader(handle))
if not rows or any(r['fps_source'] != 'in_memory_fallback' or int(r['evaluated_frames']) <= 0 for r in rows):
    raise SystemExit('Coverage failed: every selected sequence needs evaluated frames and in-memory FPS')
print('Coverage OK:', sum(int(r['evaluated_frames']) for r in rows), 'evaluated frames')
PY
}

stage="${1:-help}"
case "$stage" in
  check)
    bash -n tools/run_v6_synthetic_eval.sh
    for file in "$XYZ" "$CACHE/index.json" "$V6" "$MANIFEST" "$GT/per_frame.csv" \
      "$MESH_ROOT/runs/single_person_v3_velocity/occupancy/train_motifs_v1.npz"; do
      [[ -f "$file" ]] || { echo "Missing: $file" >&2; exit 1; }
    done
    "$PYTHON" -m py_compile tools/export_v6_synthetic.py tools/compare_v6_synthetic_eval.py radar_diffusion/train_velocity.py
    "$PYTHON" -m pytest -q tests/test_v6_synthetic_tools.py tests/test_velocity.py
    ;;
  pilot)
    export_clouds --output-root "$PILOT" --splits test \
      --sequences normal_lzh_people1_fast_move_walking_001 --sets pred:20261112
    evaluate_set "$PILOT" pred_s20261112 "$PILOT/evaluation/pred_s20261112"
    echo 'Pilot uses V=0: inspect runtime/coverage only, not final accuracy.'
    ;;
  velocity)
    "$PYTHON" -m radar_diffusion.train_velocity --cache "$CACHE" --split val \
      --xyz-checkpoint "$XYZ" --output "$VELOCITY" --epochs 10 --batch-size 16 \
      --learning-rate 1e-3 --components 3 --velocity-scale 1 --csv-units-per-mps 1 \
      --velocity-positive away --seed 20261107 --device cuda --no-progress --preload-data
    ;;
  export)
    export_clouds --output-root "$OUT" --splits val test \
      --sequences-file tools/v6_synthetic_sequences.txt --velocity-checkpoint "$VELOCITY/best.pt" \
      --sets pred:20261112,pred:20261113,pred:20261114,gt:20261112
    ;;
  evaluate)
    for name in "${SETS[@]}"; do
      evaluate_set "$OUT" "$name" "$OUT/evaluation/$name"
    done
    ;;
  compare)
    arguments=()
    for name in "${SETS[@]}"; do arguments+=(--set "$name=$OUT/evaluation/$name"); done
    "$PYTHON" tools/compare_v6_synthetic_eval.py --gt-dir "$GT" "${arguments[@]}" --output-dir "$OUT/comparison"
    # Keep validation-selected and held-out generator sequences separate.
    for split in val test; do
      mapfile -t names < <("$PYTHON" - "$CACHE/index.json" "$split" <<'PY'
import json, sys
with open(sys.argv[1]) as handle:
    print('\n'.join(json.load(handle)['splits'][sys.argv[2]]))
PY
      )
      "$PYTHON" tools/compare_v6_synthetic_eval.py --gt-dir "$GT" "${arguments[@]}" \
        --sequences "${names[@]}" --output-dir "$OUT/comparison_$split"
    done
    ;;
  *)
    echo 'Usage: bash tools/run_v6_synthetic_eval.sh {check|pilot|velocity|export|evaluate|compare}'
    echo 'Run check and pilot first; then velocity -> export -> evaluate -> compare.'
    [[ "$stage" == help ]]
    ;;
esac
