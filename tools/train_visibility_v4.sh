#!/usr/bin/env bash
# Train V4 with the baseline schedule. Select 96 surface anchors with --surface-points 96.
# Invoke explicitly after cache construction and acceptance have completed.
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

exec "${PYTHON_BIN:-python}" -u -m radar_diffusion.train \
  --cache "data_cache/single_person_v4_visibility_training${suffix}" \
  --output "runs/single_person_v4_visibility${suffix}" \
  --architecture v4 --device cuda:1 \
  --epochs 10 --batch-size 16 --lr 0.0002 --seed 1234 \
  --width 192 --blocks 6 --heads 6 --inducing 32 --diffusion-steps 1000 \
  --ema-decay 0.999 --num-workers 4 \
  --validation-batch-size 8 --validation-seed 20261103 \
  --eval-every 5000 --save-every 1000 \
  --generation-eval-every 5000 --generation-eval-samples 128 \
  --generation-eval-repeats 2 --generation-eval-steps 50 \
  --generation-eval-seed 20261103 --generation-eval-cohort-seed 20261103 \
  --generation-keep-best 3 \
  "$@" "${surface_args[@]}"
