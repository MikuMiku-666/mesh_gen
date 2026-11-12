#!/usr/bin/env bash
# Both generation and training are launched by torchrun in the active terminal.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-/root/miniconda3/envs/PT/bin/python}"
# Override an old CUDA_VISIBLE_DEVICES=0 left in an existing tmux shell.
export CUDA_VISIBLE_DEVICES="${VELOCITY_GPUS:-0,1}"
CACHE=data_cache/single_person_v4_visibility_training
XYZ=runs/v4_s48_ddp_b128_cosine/best_generated.pt
BANK=runs/single_person_v3_velocity/occupancy/train_motifs_v1.npz
POOL=data_cache/v4_cosine_velocity_pool_full_d3_ddp_b32_v2
TRAIN=runs/v4_cosine_velocity_mixed_scratch_full_d3_k4_ddp_b32_v2
LOG=runs/velocity_mixed_dual_logs
mkdir -p "$LOG"

prepare() {
  "$PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 \
    tools/prepare_velocity_generated.py --cache "$CACHE" --xyz-checkpoint "$XYZ" \
    --occupancy-bank "$BANK" --output "$1" \
    --max-train-conditions "$2" --max-val-conditions "$3" --draws "$4" \
    --steps 50 --solver ddim --batch-size 32 --seed 20261112 --cohort-seed 20261107 \
    --device cuda --resume
}

train() {
  "$PYTHON" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 \
    --module radar_diffusion.train_velocity_mixed \
    --cache "$CACHE" --generated-cache "$1" --xyz-checkpoint "$XYZ" --output "$2" \
    --epochs "$3" --batch-size 64 --learning-rate 1e-3 --components 3 \
    --velocity-positive away --velocity-scale 1 --csv-units-per-mps 1 \
    --gt-weight .5 --knn-k 4 --knn-radius-m .20 --knn-sigma-m .10 \
    --min-generated-coverage .5 --seed 20261107 --preload-data --device cuda
}

case "${1:-help}" in
  check)
    bash -n tools/run_velocity_mixed_dual.sh
    "$PYTHON" -m py_compile tools/prepare_velocity_generated.py radar_diffusion/velocity_distributed.py \
      radar_diffusion/train_velocity_mixed.py radar_diffusion/velocity_generated.py
    "$PYTHON" -m pytest -q tests/test_velocity_distributed.py tests/test_velocity_pool_distributed.py \
      tests/test_velocity_mixed.py tests/test_velocity.py tests/test_v6_synthetic_tools.py
    ;;
  smoke)
    # Real GPU pipeline on a separate, explicitly partial pool; does not affect full outputs.
    prepare "${POOL}_smoke" 128 32 2 2>&1 | tee -a "$LOG/smoke_prepare.log"
    if [[ ! -e "${TRAIN}_smoke/last.pt" ]]; then
      train "${POOL}_smoke" "${TRAIN}_smoke" 1 2>&1 | tee -a "$LOG/smoke_train.log"
    else
      echo 'Smoke checkpoint already exists; choose a new output for a fresh smoke.'
    fi
    ;;
  prepare) prepare "$POOL" 0 512 3 2>&1 | tee -a "$LOG/prepare.log" ;;
  train) train "$POOL" "$TRAIN" 10 2>&1 | tee -a "$LOG/train.log" ;;
  all)
    prepare "$POOL" 0 512 3 2>&1 | tee -a "$LOG/prepare.log"
    train "$POOL" "$TRAIN" 10 2>&1 | tee -a "$LOG/train.log"
    ;;
  *)
    echo 'Usage: bash tools/run_velocity_mixed_dual.sh {check|smoke|prepare|train|all}'
    echo 'check -> smoke -> all. Generation batch/rank=32; training GLOBAL batch=64 (32/rank).'
    ;;
esac
