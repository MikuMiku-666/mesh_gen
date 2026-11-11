#!/usr/bin/env bash
# Convert the official mmBody release and build independent V4 S48 caches.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin=${PYTHON_BIN:-python}
source_root=${MMBODY_ROOT:-dataset_mmbody}
smpl_model=${SMPL_MODEL:-assets/smpl/SMPL_NEUTRAL.pkl}
method=${MMBODY_CONVERSION_METHOD:-project}
split_protocol=${MMBODY_SPLIT_PROTOCOL:-native}
case "$split_protocol" in
  native|mmwaveflow) ;;
  *) printf 'Unsupported MMBODY_SPLIT_PROTOCOL %s\n' "$split_protocol" >&2; exit 2 ;;
esac
fit_suffix=${MMBODY_FIT_ITERATIONS:+_fit${MMBODY_FIT_ITERATIONS}}
fit_args=()
if [[ -n "$fit_suffix" ]]; then
  fit_args=(--fit-iterations "$MMBODY_FIT_ITERATIONS")
fi
if [[ -n ${MMBODY_FIT_DEVICES:-} ]]; then
  read -r -a fit_devices <<< "$MMBODY_FIT_DEVICES"
  fit_args+=(--fit-devices "${fit_devices[@]}")
fi
if [[ "$method" == fit ]]; then
  converted_root=${MMBODY_CONVERTED_ROOT:-dataset_mmbody_v4${fit_suffix}}
  cache_prefix=${MMBODY_CACHE_PREFIX:-data_cache/mmbody${fit_suffix}}
  converter=${MMBODY_FIT_PYTHON:-$python_bin}
else
  converted_root=${MMBODY_CONVERTED_ROOT:-dataset_mmbody_v4_projected}
  cache_prefix=${MMBODY_CACHE_PREFIX:-data_cache/mmbody_projected}
  converter=$python_bin
fi
if [[ "$split_protocol" == mmwaveflow && -z ${MMBODY_CACHE_PREFIX:-} ]]; then
  cache_prefix="${cache_prefix}_mmwaveflow"
fi
base_cache="${cache_prefix}_v1"
geometry_cache="${cache_prefix}_geometry_s48"
physics_cache="${cache_prefix}_visibility_s48"
training_cache="${cache_prefix}_v4_s48"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

split_path="$converted_root/split.json"
if [[ "$split_protocol" == mmwaveflow ]]; then
  split_path="${cache_prefix}_split.json"
  "$python_bin" -u -m radar_diffusion.prepare_mmbody_split \
    --root "$converted_root" --output "$split_path"
else
  "$converter" -u -m radar_diffusion.prepare_mmbody --method "$method" \
    --root "$source_root" --output "$converted_root" --smpl-model "$smpl_model" \
    --smplx-repo "${SMPLX_REPO:-assets/smplx_transfer/smplx}" \
    --correspondence "${SMPLX_TO_SMPL:-assets/smplx_transfer/smplx2smpl_deftrafo_setup.pkl}" \
    --fps "${MMBODY_FPS:-14}" --batch-size "${MMBODY_FIT_BATCH_SIZE:-8}" \
    --val-sequences "${MMBODY_VAL_SEQUENCES:-2}" --crop-margin "${MMBODY_CROP_MARGIN:-0.5}" \
    --device "${MMBODY_FIT_DEVICE:-cuda}" "${fit_args[@]}"
fi

"$python_bin" -u -m radar_diffusion.prepare cache \
  --root "$converted_root" --split "$split_path" --output "$base_cache"

smpl_args=(--base-cache "$base_cache" --root "$converted_root" --smpl-model "$smpl_model"
  --surface-points 48)

"$python_bin" -u -m radar_diffusion.prepare_v2 "${smpl_args[@]}" \
  --surface-velocity --output "$geometry_cache"

"$python_bin" -u tools/prepare_physics_cache_parallel.py "${smpl_args[@]}" \
  --geometry-cache "$geometry_cache" --origin 0 0 0 --grid-profile training-audit --supersample 8 \
  --workers "${VISIBILITY_WORKERS:-16}" --raster-backend "${VISIBILITY_RASTER_BACKEND:-native}" \
  --output "$physics_cache"

"$python_bin" -u tools/validate_physics_cache.py --cache "$physics_cache" \
  --require-complete --verify-source

"$python_bin" -u tools/prepare_physics_training_cache.py \
  --cache "$geometry_cache" --physics-cache "$physics_cache" --output "$training_cache"
