#!/usr/bin/env bash
# One MM-Fi development check followed by the fixed 200-epoch D2M benchmark.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if (( $# != 4 )); then
    echo "Usage: $0 MMFI_ROOT CACHE NEW_RUN_ROOT PYTORCH_EMD" >&2
    exit 2
fi
data=$1
cache=$2
out=$3
emd_repo=$4
python_bin=${PYTHON:-python3}
device=${MMFI_DEVICE:-cuda:0}
export PYTHONPATH="$PWD/.deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

[[ ! -e "$out" ]] || { echo "Use a new output directory: $out" >&2; exit 2; }
[[ -f "$emd_repo/emd.py" ]] || { echo 'Compiled PyTorchEMD checkout required' >&2; exit 2; }
start=$SECONDS
until [[ -f "$data/manifest.json" && -f "$data/mmwave.h5" && -f "$data/lidar.h5" ]]; do
    if (( SECONDS - start >= 7200 )); then
        echo "Timed out waiting for the published upload: $data" >&2
        exit 2
    fi
    printf 'Waiting for the verified MM-Fi upload (%s seconds)\n' "$((SECONDS - start))"
    sleep 30
done

if [[ ! -f "$cache/manifest.json" ]]; then
    "$python_bin" -u -m radar_diffusion.prepare_mmfi_d2m \
        --source "$data" --output "$cache" --workers "${MMFI_PREP_WORKERS:-12}"
fi
common=(--cache "$cache" --device "$device" --batch-size 128 --lr .0001 \
        --sample-steps 50 --validation-batch 256 --emd-repo "$emd_repo" --require-emd)
"$python_bin" -u -m radar_diffusion.train_mmfi_d2m "${common[@]}" \
    --mode development --epochs 2 --max-batches 50 --output "$out/development"
"$python_bin" -u -m radar_diffusion.train_mmfi_d2m "${common[@]}" \
    --mode benchmark --epochs 200 --output "$out/benchmark"
