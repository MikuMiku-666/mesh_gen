#!/usr/bin/env bash
# Prepare MM-Fi source, visibility training, and paired RD caches.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if (( $# < 4 )); then
    echo "Usage: $0 MMFI_ROOT SMPL_FITS SMPL_MODEL OUTPUT [--val-subject Sxx] [--sequence E0x/Sxx/Axx]" >&2
    exit 2
fi
raw=$1
fits=$2
asset=$3
out=$4
shift 4

python_bin=${PYTHON:-python3}
workers=${MMFI_PREPARE_WORKERS:-8}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

source="$out/source"
geometry=(--base-cache "$out/base" --root "$source" --smpl-model "$asset" --surface-points 48)
"$python_bin" -u -m radar_diffusion.prepare_mmfi_training \
    --root "$raw" --fits "$fits" --output "$source" "$@"
"$python_bin" -u -m radar_diffusion.prepare cache --root "$source" \
    --split "$source/split.json" --output "$out/base"
"$python_bin" -u -m radar_diffusion.prepare_v2 "${geometry[@]}" --surface-velocity \
    --output "$out/surface_velocity"
"$python_bin" -u tools/prepare_physics_cache_parallel.py "${geometry[@]}" \
    --geometry-cache "$out/surface_velocity" --grid-profile training-audit --supersample 8 \
    --workers "$workers" --raster-backend native --output "$out/visibility"
"$python_bin" -u tools/validate_physics_cache.py --cache "$out/visibility" --require-complete --verify-source
"$python_bin" -u tools/prepare_physics_training_cache.py --cache "$out/surface_velocity" \
    --physics-cache "$out/visibility" --output "$out/training"
"$python_bin" -u tools/prepare_rd_cache.py --cache "$out/training" --data-root "$source" \
    --smpl-model "$asset" --origins "$source/radar_origins.json" --ground-plane-normal 0 1 0 \
    --workers "$workers" --raster-backend native --output "$out/rd"
