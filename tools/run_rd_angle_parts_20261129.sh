#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${RD_ANGLE_GPU:-0}"
export PYTHONDONTWRITEBYTECODE=1

cache=data_cache/single_person_smpl_holdout_20261129/training
rd_cache=data_cache/rd_first_hit_compact_holdout_20261129
detector=runs/rd_detector_f6_c30_b16_20261129/best_loss.pt
init="${RD_ANGLE_INIT:-runs/rd_angle_logits_curriculum_1gt_epoch_holdout_20261129/scratch_joint/milestone_70000.pt}"
root="${RD_ANGLE_OUT:-runs/rd_angle_logits_parts_count_holdout_20261129}"
batch_size="${RD_ANGLE_BATCH_SIZE:-16}"

inputs=(--cache "$cache" --rd-cache "$rd_cache" --detector "$detector" --device cuda:0 --batch-size "$batch_size")
case "${1:-}" in
    baseline)
        python3 -u -m radar_diffusion.evaluate_rd_angle "${inputs[@]}" --checkpoint "$init" \
            --split val --validation-fraction .5 --sample-angles --angle-temperature .5 --samples 2 \
            --report-body-parts --output "$root/baseline.json"
        ;;
    control|parts)
        weights=()
        if [[ "$1" == parts ]]; then
            weights=(--part-mass-weight "${RD_ANGLE_PART_MASS_WEIGHT:-1.0}"
                     --part-count-weight "${RD_ANGLE_PART_COUNT_WEIGHT:-0.1}"
                     --part-coverage-weight "${RD_ANGLE_PART_COVERAGE_WEIGHT:-1.0}")
        fi
        python3 -u -m radar_diffusion.train_rd_angle "${inputs[@]}" --mode logits --init-angle "$init" \
            --rd-pred-start 1 --rd-pred-end 1 --report-body-parts \
            --width 128 --heads 4 --threshold .25 --validation-seed 20261116 --seed 1234 \
            --steps "${RD_ANGLE_STEPS:-10000}" --lr 5e-5 --min-lr 1e-5 --warmup-steps 500 \
            --milestone-validation-every "${RD_ANGLE_MILESTONE_EVERY:-5000}" --milestone-validation-fraction .5 \
            --val-sample-angles --val-angle-temperature .5 --val-samples 2 \
            --output "$root/$1" "${weights[@]}"
        ;;
    *)
        echo "Usage: bash $0 {baseline|control|parts}" >&2
        exit 2
        ;;
esac
