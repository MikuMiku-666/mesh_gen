#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python=python3
data_root=/mnt/data/lzy/dataset_compact
cache_root=data_cache/single_person_smpl_holdout_20261129
cache="$cache_root/training"
rf=data_cache/stage2_rf_top128_holdout_20261129
prior_rf=data_cache/stage2_rf_top128_holdout_20261128
ae=runs/stage2_xyzv_smpl_pooled_b32_holdout_20261129_ae
conditioning="${SMPL_CONDITIONING:-cross_attention}"
case "$conditioning" in
    cross_attention) variant=xattn ;;
    pooled) variant=pooled ;;
    *) echo 'SMPL_CONDITIONING must be cross_attention or pooled' >&2; exit 2 ;;
esac
run="runs/stage2_xyzv_smpl_${variant}_b32_holdout_20261129"
flow="${run}_flow"
joint="${run}_joint"
logs="${run}_launcher"
split=splits/single_person_smpl_holdout_20261129.json
calibrations=splits/radar1_origins_holdout_20261129.json
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1

stage2_only=false
if [[ "${1:-}" == --stage2-only ]]; then
    stage2_only=true
    shift
fi
if (( $# )); then
    echo "Usage: $0 [--stage2-only]" >&2
    exit 2
fi
outputs=("$flow" "$joint")
if ! "$stage2_only"; then
    outputs+=("$ae")
fi
for output in "${outputs[@]}"; do
    if [[ -e "$output" ]]; then
        echo "Refusing to reuse an existing training directory: $output" >&2
        exit 1
    fi
done
mkdir -p "$logs"

check_split() {
    "$python" - "$1" "$split" "$data_root" <<'PY'
import json
from pathlib import Path
import sys

index_path, manifest_path, root = map(Path, sys.argv[1:])
index = json.loads(index_path.read_text(encoding='utf-8'))
manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
expected = manifest['splits']
names = [name for group in expected.values() for name in group]
if (index.get('partial') or Path(index['source_root']).resolve() != root.resolve()
        or index['splits'] != expected or set(index['sequences']) != set(names)
        or len(names) != len(set(names))
        or {key: len(group) for key, group in expected.items()} != {'train': 211, 'val': 21, 'test': 35}):
    raise SystemExit(f'Cache does not match the full new subject split: {index_path}')
PY
}

run_ae() {
    local gpu_status
    gpu_status=$(/usr/local/cuda/bin/nvidia-smi)
    if [[ "$gpu_status" != *Processes:* ]]; then
        echo 'Cannot verify physical card 0 is idle' >&2
        exit 1
    fi
    if awk '/Processes:/ { in_processes=1 } in_processes && /^\|[[:space:]]+0[[:space:]]/ { occupied=1 } END { exit !occupied }' <<< "$gpu_status"; then
        echo 'Physical card 0 is already occupied' >&2
        exit 1
    fi
    echo 'Training Stage A XYZV AE on physical card 0 (650400 steps, batch 8)'
    "$python" -u -m radar_diffusion.train_vqvae2 \
        --cache "$cache" --output "$ae" --device cuda:0 --latent-mode continuous_vector --vector-dim 1024 \
        --doppler-weight 0.02 --steps 650400 --batch-size 8 --preload-data \
        --coarse-points 32 --no-limb-region-queries --coarse-weight 0.1 \
        --budget-aug 256:128:0.5,256:64:0.1,128:64:0.25,64:32:0.25 \
        --lr 0.0002 --lr-schedule cosine --warmup-steps 1000 --min-lr 0.000005 --no-lr-plateau \
        --validation-clips 128 --eval-every 1000 --save-every 1000 --log-every 50
}

if "$stage2_only"; then
    check_split "$cache/index.json"
    "$python" - "$ae/last.pt" <<'PY'
from pathlib import Path
import sys

from radar_diffusion.train import load_checkpoint_file
from radar_diffusion.train_vqvae2 import PROTOCOL

path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(f'Missing Stage A checkpoint: {path}')
saved = load_checkpoint_file(path)
if saved.get('protocol') != PROTOCOL or saved.get('step') != 650400:
    raise SystemExit(f'Expected the completed 650400-step Stage A checkpoint: {path}')
PY
else
    check_split "$cache_root/base/index.json"
    echo 'Preparing simulated XYZV from dataset_compact with compatible exports reused (211 train + 21 validation sequences)'
    CUDA_VISIBLE_DEVICES='' "$python" -u -m radar_diffusion.prepare_latent_flow_rf \
        --cache "$cache_root/base" --data-root "$data_root" --calibrations "$calibrations" \
        --smpl-model assets/smpl/SMPL_NEUTRAL.pkl --output "$rf" --reuse-root "$prior_rf" --split train val \
        --workers "${RF_WORKERS:-16}" > "$logs/rf.log" 2>&1 &
    rf_pid=$!

    if [[ ! -s "$cache/index.json" ]]; then
        echo 'Waiting for the new visibility training cache before starting Stage A'
        while [[ ! -s "$cache/index.json" ]]; do
            if [[ -n "${CACHE_BUILDER_PID:-}" ]] && ! kill -0 "$CACHE_BUILDER_PID" 2>/dev/null \
                    && [[ ! -s "$cache/index.json" ]]; then
                echo 'The new cache builder exited without completing the training cache' >&2
                exit 1
            fi
            if ! kill -0 "$rf_pid" 2>/dev/null; then
                wait "$rf_pid"
            fi
            sleep 30
        done
    fi
    check_split "$cache/index.json"
    run_ae
    echo 'Stage A complete; waiting for the simulated XYZV export'
    wait "$rf_pid"
fi

common=(--codec "$ae/last.pt" --cache "$cache" --rf-root "$rf" --device cuda:0
        --batch-size 32 --source-encoder ptv2 --smpl-conditioning "$conditioning" --no-stage-a-budget-aug
        --preload-data --width 256 --heads 8 --depth 4 --validation-clips 32 --val-steps 8
        --seed 1234 --validation-seed 20261116 --eval-every 1000 --save-every 1000 --log-every 50)
echo "Training XYZV PTv2 and $conditioning Flow with frozen AE (30000 steps, batch 32)"
"$python" -u -m radar_diffusion.train_latent_flow "${common[@]}" \
    --stage flow --output "$flow" --steps 30000 --lr 2e-4 --min-lr 2e-5

finetune=(--stage finetune --output "$joint" --lr 2e-5 --min-lr 2e-6 --decoder-lr 2e-6 --joint-steps 2
          --milestone-validation-every 10000 --milestone-validation-fraction 0.5)
echo 'Joint fine-tuning with original cosine schedule (10000 steps, batch 32)'
"$python" -u -m radar_diffusion.train_latent_flow "${common[@]}" "${finetune[@]}" \
    --steps 10000 --resume "$flow/last.pt"
ln -- "$joint/last.pt" "$joint/finetune_10000.pt" || cp -- "$joint/last.pt" "$joint/finetune_10000.pt"

echo 'Extending joint fine-tuning to 50000 total steps at the minimum learning rate'
"$python" -u -m radar_diffusion.train_latent_flow "${common[@]}" "${finetune[@]}" \
    --steps 50000 --resume "$joint/last.pt"
echo "$conditioning baseline training complete"
