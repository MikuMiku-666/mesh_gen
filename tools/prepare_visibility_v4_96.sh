#!/usr/bin/env bash
# Build the independent 96-anchor geometry, visibility and V4 training caches.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python_bin=${PYTHON_BIN:-python}
base_cache=data_cache/single_person_v1
geometry_cache=data_cache/single_person_v2_surface_velocity_s96
physics_cache=data_cache/single_person_v3_visibility_v2_s96
training_cache=data_cache/single_person_v4_visibility_training_s96
smpl_args=(--base-cache "$base_cache" --root dataset_compact
  --smpl-model assets/smpl/SMPL_NEUTRAL.pkl --surface-points 96)

export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

"$python_bin" -u -m radar_diffusion.prepare_v2 "${smpl_args[@]}" \
  --surface-velocity --output "$geometry_cache"

"$python_bin" -u tools/prepare_physics_cache_parallel.py "${smpl_args[@]}" \
  --geometry-cache "$geometry_cache" --grid-profile training-audit --supersample 8 \
  --workers "${VISIBILITY_WORKERS:-16}" --raster-backend "${VISIBILITY_RASTER_BACKEND:-native}" \
  --output "$physics_cache"

"$python_bin" -u tools/validate_physics_cache.py --cache "$physics_cache" \
  --require-complete --verify-source

"$python_bin" -u tools/prepare_physics_training_cache.py \
  --cache "$geometry_cache" --physics-cache "$physics_cache" --output "$training_cache"
