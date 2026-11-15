#!/usr/bin/env bash
# Reuse exported clouds; no training, export or source CSV changes.
set -euo pipefail
cd "$(dirname "$0")/.."
MESH_ROOT="$PWD"
PYTHON="${PYTHON:-/root/miniconda3/envs/PT/bin/python}"
SMPL_ROOT="${SMPL_ROOT:-/mnt/data/lzy/workspace/mm-smpl}"
OUT="${OUT:-$MESH_ROOT/runs/v6_synth_v4cosine_v2}"
ABLATION="${ABLATION:-$OUT/velocity_ablation}"
GT="${GT:-$SMPL_ROOT/outputs/smpl_evaluation/v6_native_earlystop}"
V6="$SMPL_ROOT/checkpoints/smplv6/v6_ptv2_enc3_g6_8_10_w51_b32/best.pt"
SETS=(pred_s20261112 pred_s20261113 pred_s20261114 gt_s20261112)
case "${1:-help}" in
  check)
    bash -n tools/run_v6_velocity_ablation.sh
    "$PYTHON" -m py_compile tools/compare_v6_velocity_ablation.py "$SMPL_ROOT/eval_smpl.py"
    (cd "$SMPL_ROOT"; "$PYTHON" -m pytest -q tests/test_eval_smpl_velocity_ablation.py)
    ;;
  evaluate)
    mkdir -p "$ABLATION"
    # Real V=0 must use the SAME real FPS cache as the original baseline.
    # Source report/cache identity is checked by the comparison step.
    (cd "$SMPL_ROOT"
     "$PYTHON" eval_smpl.py --version v6 --checkpoint "$V6" \
       --data-root "$SMPL_ROOT/dataset" --split-manifest "$OUT/split.json" \
       --cache-root "$SMPL_ROOT/dataset/smpl_fps_cache" --require-cache \
       --out-dir "$ABLATION/real_v0" --zero-velocity --device cuda)
    for name in "${SETS[@]}"; do
      empty_cache="$ABLATION/unused_fps_cache/$name"
      mkdir -p "$empty_cache"
      [[ -z "$(find "$empty_cache" -mindepth 1 -print -quit)" ]] || {
        echo "Expected empty synthetic FPS cache: $empty_cache" >&2; exit 1;
      }
      (cd "$SMPL_ROOT"
       "$PYTHON" eval_smpl.py --version v6 --checkpoint "$V6" \
         --data-root "$OUT/$name" --split-manifest "$OUT/split.json" \
         --cache-root "$empty_cache" --out-dir "$ABLATION/$name" \
         --zero-velocity --device cuda)
    done
    ;;
  compare)
    "$PYTHON" tools/compare_v6_velocity_ablation.py --root "$OUT" --ablation "$ABLATION" \
      --gt-dir "$GT" --cache-index "$MESH_ROOT/data_cache/single_person_v4_visibility_training/index.json"
    ;;
  *) echo 'Usage: bash tools/run_v6_velocity_ablation.sh {check|evaluate|compare}'; exit 1 ;;
esac
