#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${RD_ANGLE_GPU:-1}"
export PYTHONDONTWRITEBYTECODE=1

cache=data_cache/single_person_smpl_holdout_20261129/training
rd_cache=data_cache/rd_first_hit_compact_holdout_20261129
detector=runs/rd_detector_f6_c30_b16_20261129/best_loss.pt
baseline=runs/rd_angle_logits_holdout_20261129_gpu1/last.pt
root="${RD_ANGLE_OUT:-runs/rd_angle_logits_curriculum_holdout_20261129}"
batch_size="${RD_ANGLE_BATCH_SIZE:-32}"
steps="${RD_ANGLE_STEPS:-40000}"
ramp_steps="${RD_ANGLE_RAMP_STEPS:-10000}"
joint_start="${RD_ANGLE_JOINT_START:-15000}"
det_lr="${RD_ANGLE_DET_LR:-2e-6}"
# Use last-block + 5e-6 if full-UNet Stage 1 finetuning shows cross-subject overfitting on val.
det_scope="${RD_ANGLE_JOINT_SCOPE:-full}"
rd_weight="${RD_ANGLE_RD_WEIGHT:-1.0}"
val_temp="${RD_ANGLE_VAL_TEMP:-0.5}"
val_samples="${RD_ANGLE_VAL_SAMPLES:-2}"

inputs=(--cache "$cache" --rd-cache "$rd_cache" --detector "$detector"
        --device cuda:0 --batch-size "$batch_size")
train=(python3 -u -m radar_diffusion.train_rd_angle "${inputs[@]}" --mode logits
       --width 128 --heads 4 --threshold .25 --validation-seed 20261116 --seed 1234
       --milestone-validation-every 5000 --milestone-validation-fraction .5
       --val-sample-angles --val-angle-temperature "$val_temp" --val-samples "$val_samples")

case "${1:-}" in
    baseline)
        python3 -u -m radar_diffusion.evaluate_rd_angle "${inputs[@]}" --checkpoint "$baseline" \
            --split val --validation-fraction .5 --output "$root/baseline_joint_topk.json"
        python3 -u -m radar_diffusion.evaluate_rd_angle "${inputs[@]}" --checkpoint "$baseline" \
            --split val --validation-fraction .5 --sample-angles --angle-temperature "$val_temp" \
            --samples "$val_samples" --output "$root/baseline_sample_t${val_temp}_s${val_samples}.json"
        ;;
    scratch-joint|scratch-frozen)
        scratch_root="${RD_ANGLE_OUT:-runs/rd_angle_logits_curriculum_1gt_epoch_holdout_20261129}"
        # 311157 eligible clips at batch size 32 yield 9724 updates, including the partial batch.
        scratch=(--steps "${RD_ANGLE_STEPS:-70000}" --rd-gt-only-steps "${RD_ANGLE_GT_ONLY_STEPS:-9724}"
                 --rd-pred-start 0.0 --rd-pred-end 1.0 --rd-pred-ramp-steps "${RD_ANGLE_RAMP_STEPS:-15000}"
                 --lr 3e-4 --min-lr 2e-5 --warmup-steps 1000)
        if [[ "$1" == scratch-joint ]]; then
            scratch+=(--joint-detector-lr "${RD_ANGLE_DET_LR:-5e-6}"
                      --joint-detector-start-step "${RD_ANGLE_JOINT_START:-39724}"
                      --joint-detector-warmup-steps 500 --joint-detector-scope "$det_scope"
                      --joint-rd-weight "$rd_weight")
        fi
        "${train[@]}" "${scratch[@]}" --output "$scratch_root/${1//-/_}"
        ;;
    curriculum-joint)
        "${train[@]}" --init-angle "$baseline" --output "$root/curriculum_joint" \
            --steps "$steps" --rd-pred-start 0.0 --rd-pred-end 1.0 --rd-pred-ramp-steps "$ramp_steps" \
            --joint-detector-lr "$det_lr" --joint-detector-start-step "$joint_start" \
            --joint-detector-warmup-steps 500 --joint-detector-scope "$det_scope" \
            --joint-rd-weight "$rd_weight" --lr 1e-4 --min-lr 1e-5 --warmup-steps 500
        ;;
    frozen-only)
        "${train[@]}" --init-angle "$baseline" --output "$root/frozen_only" \
            --steps "$steps" --rd-pred-start 0.0 --rd-pred-end 1.0 --rd-pred-ramp-steps "$ramp_steps" \
            --lr 1e-4 --min-lr 1e-5 --warmup-steps 500
        ;;
    *)
        echo "Usage: bash $0 {scratch-joint|scratch-frozen|baseline|curriculum-joint|frozen-only}" >&2
        exit 2
        ;;
esac
