#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${RD_FLOW_GPU:-1}" PYTHONDONTWRITEBYTECODE=1
cache=data_cache/single_person_smpl_holdout_20261129/training
rd_cache=data_cache/rd_first_hit_compact_holdout_20261129
detector=runs/rd_detector_f6_c30_b16_20261129/best_loss.pt
codec=runs/stage2_xyzv_smpl_pooled_b32_holdout_20261129_ae/last.pt
run=runs/stage2_xyzv_rd_pred_xattn_b32_holdout_20261129
flow="${run}_flow"
joint="${run}_joint"

for output in "$flow" "$joint"; do
    if [[ -e "$output" ]]; then
        echo "Training output already exists: $output" >&2
        exit 1
    fi
done

python3 - "$codec" <<'PY'
import sys
from radar_diffusion.train import load_checkpoint_file
from radar_diffusion.evaluate_vqvae2 import PROTOCOL

path = sys.argv[1]
saved = load_checkpoint_file(path)
if saved.get('protocol') != PROTOCOL or saved.get('step') != 650400:
    raise SystemExit(f'Expected the completed 650400-step XYZV AE: {path}')
PY

common=(--cache "$cache" --rd-cache "$rd_cache" --detector "$detector" --codec "$codec"
        --source-encoder rd_2d --smpl-conditioning cross_attention --no-stage-a-budget-aug
        --device cuda:0 --batch-size 32 --preload-data --width 256 --heads 8 --depth 4
        --validation-clips 32 --val-steps 8 --seed 1234 --validation-seed 20261116
        --eval-every 1000 --save-every 1000 --log-every 50)
echo 'Training RD 2D encoder and Flow with the frozen XYZV AE (30000 steps)'
python3 -u -m radar_diffusion.train_latent_flow "${common[@]}" \
    --stage flow --output "$flow" --steps 30000 --lr 2e-4 --min-lr 2e-5

finetune=(--stage finetune --output "$joint" --lr 2e-5 --min-lr 2e-6 --decoder-lr 2e-6 --joint-steps 2
          --milestone-validation-every 10000 --milestone-validation-fraction 0.5)
echo 'Joint fine-tuning of the RD encoder, Flow and XYZV decoder (10000 cosine steps)'
python3 -u -m radar_diffusion.train_latent_flow "${common[@]}" "${finetune[@]}" \
    --steps 10000 --resume "$flow/last.pt"
ln -- "$joint/last.pt" "$joint/finetune_10000.pt" || cp -- "$joint/last.pt" "$joint/finetune_10000.pt"

echo 'Extending joint fine-tuning to 50000 total steps at the minimum learning rate'
python3 -u -m radar_diffusion.train_latent_flow "${common[@]}" "${finetune[@]}" \
    --steps 50000 --resume "$joint/last.pt"
