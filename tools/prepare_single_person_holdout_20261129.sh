#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python="${PYTHON:-python3}"
root="${DATA_ROOT:-/mnt/data/lzy/dataset_compact}"
cache="${HOLDOUT_CACHE:-data_cache/single_person_smpl_holdout_20261129}"
split=splits/single_person_smpl_holdout_20261129.json
geometry=(--base-cache "$cache/base" --root "$root"
          --smpl-model assets/smpl/SMPL_NEUTRAL.pkl --surface-points 48)

"$python" -u -m radar_diffusion.prepare cache --root "$root" --split "$split" --output "$cache/base"
"$python" -u -m radar_diffusion.prepare_v2 "${geometry[@]}" --surface-velocity --output "$cache/surface_velocity"
"$python" -u tools/prepare_physics_cache_parallel.py "${geometry[@]}" \
  --geometry-cache "$cache/surface_velocity" --grid-profile training-audit --supersample 8 \
  --workers "${VISIBILITY_WORKERS:-16}" --raster-backend native --output "$cache/visibility"
"$python" -u tools/validate_physics_cache.py --cache "$cache/visibility" --require-complete --verify-source
"$python" -u tools/prepare_physics_training_cache.py --cache "$cache/surface_velocity" \
  --physics-cache "$cache/visibility" --output "$cache/training"
