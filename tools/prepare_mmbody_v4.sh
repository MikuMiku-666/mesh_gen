#!/usr/bin/env bash
# Convert the official mmBody release and build independent V4 S48 caches.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin=${PYTHON_BIN:-python}
source_root=${MMBODY_ROOT:-dataset_mmbody}
converted_root=${MMBODY_CONVERTED_ROOT:-dataset_mmbody_v4}
smpl_model=${SMPL_MODEL:-assets/smpl/SMPL_NEUTRAL.pkl}
cache_prefix=${MMBODY_CACHE_PREFIX:-data_cache/mmbody}
base_cache="${cache_prefix}_v1"
geometry_cache="${cache_prefix}_geometry_s48"
physics_cache="${cache_prefix}_visibility_s48"
training_cache="${cache_prefix}_v4_s48"

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

"${MMBODY_FIT_PYTHON:-$python_bin}" -u -m radar_diffusion.prepare_mmbody \
  --root "$source_root" --output "$converted_root" --smpl-model "$smpl_model" \
  --smplx-repo "${SMPLX_REPO:-assets/smplx_transfer/smplx}" \
  --correspondence "${SMPLX_TO_SMPL:-assets/smplx_transfer/smplx2smpl_deftrafo_setup.pkl}" \
  --fps "${MMBODY_FPS:-14}" --batch-size "${MMBODY_FIT_BATCH_SIZE:-8}" \
  --val-sequences "${MMBODY_VAL_SEQUENCES:-2}" --crop-margin "${MMBODY_CROP_MARGIN:-0.5}" \
  --device "${MMBODY_FIT_DEVICE:-cuda}"

"$python_bin" -u -m radar_diffusion.prepare cache \
  --root "$converted_root" --split "$converted_root/split.json" --output "$base_cache"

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
