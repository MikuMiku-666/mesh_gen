#!/usr/bin/env bash
# Train V4 on the local accelerators with torchrun/DDP.
# BATCH_SIZE and LR are per-rank. Global batch = BATCH_SIZE * NPROC_PER_NODE.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

suffix=''
surface_args=()
if [[ ${1:-} == --surface-points ]]; then
  case ${2:-} in
    48) ;;
    96) suffix='_s96' ;;
    *) printf 'Usage: %s [--surface-points 48|96] [training options]\n' "$0" >&2; exit 2 ;;
  esac
  surface_args=(--expected-surface-points "$2")
  shift 2
fi

nproc=${NPROC_PER_NODE:-2}
batch=${BATCH_SIZE:-64}
lr=${LR:-4e-4}
warmup=${WARMUP_STEPS:-500}

# Avoid one BLAS pool per rank; model work is on the accelerator.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

exec "${PYTHON_BIN:-python}" -m torch.distributed.run \
  --standalone --nproc_per_node="$nproc" \
  --module radar_diffusion.train \
  --cache "data_cache/single_person_v4_visibility_training${suffix}" \
  --output "runs/single_person_v4_visibility${suffix}_ddp" \
  --architecture v4 --device cuda \
  --epochs 10 --batch-size "$batch" --lr "$lr" --warmup-steps "$warmup" --seed 1234 \
  --width 192 --blocks 6 --heads 6 --inducing 32 --diffusion-steps 1000 \
  --ema-decay 0.999 --num-workers 4 \
  --validation-batch-size 8 --validation-seed 20261103 \
  --eval-every 5000 --save-every 1000 \
  --generation-eval-every 5000 --generation-eval-samples 128 \
  --generation-eval-repeats 2 --generation-eval-steps 50 \
  --generation-eval-seed 20261103 --generation-eval-cohort-seed 20261103 \
  --generation-keep-best 3 \
  "$@" "${surface_args[@]}"
