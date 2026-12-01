#!/usr/bin/env bash
# Reproduce the fixed MM-Fi E04 XYZ pilot in a new evaluation-only output directory.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if (( $# < 4 )); then
    echo "Usage: $0 MMFI_ROOT CHECKPOINT SMPL_MODEL OUTPUT_DIR [E04/Sxx/Axx ...]" >&2
    exit 2
fi
data=$1
checkpoint=$2
smpl_model=$3
out=$4
shift 4
sequences=("$@")
if (( ${#sequences[@]} == 0 )); then
    sequences=(E04/S31/A01 E04/S31/A18 E04/S35/A01 E04/S35/A18 E04/S39/A01 E04/S39/A18)
fi
python_bin=${PYTHON:-python3}
device=${MMFI_DEVICE:-cuda:0}
[[ -f "$data/mmwave.h5" && -d "$data/E04" && -f "$checkpoint" && -f "$smpl_model" ]] || {
    echo 'Expected packed mmwave.h5, extracted E04, a checkpoint and its SMPL template' >&2
    exit 2
}
[[ ! -e "$out" ]] || { echo "Use a new evaluation output directory: $out" >&2; exit 2; }
"$python_bin" -c 'import h5py, smplx, torch; from radar_diffusion.evaluate_mmfi_v5 import fit_lidar_smpl'

selection=()
for sequence in "${sequences[@]}"; do
    selection+=(--sequence "$sequence")
    "$python_bin" -u -m radar_diffusion.evaluate_mmfi_v5 \
        --root "$data" --checkpoint "$checkpoint" --smpl-model "$smpl_model" \
        --output "$out/predictions" --sequence "$sequence" --first-frame "${MMFI_FIRST_FRAME:-100}" \
        --device "$device"
done

score=(--root "$data" --predictions "$out/predictions" --allow-missing --device "$device" "${selection[@]}")
"$python_bin" -u -m radar_diffusion.evaluate_mmfi_xyz "${score[@]}" --single-frame --output "$out/same_frame_xyz.json"
emd=()
if [[ -n ${MMFI_EMD_REPO:-} ]]; then
    emd=(--emd-repo "$MMFI_EMD_REPO" --require-emd)
fi
"$python_bin" -u -m radar_diffusion.evaluate_mmfi_xyz "${score[@]}" "${emd[@]}" --output "$out/mmwaveflow_xyz.json"
