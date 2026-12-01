#!/usr/bin/env bash
# Launch 2-PPU subject-sharded MM-Fi SMPL v2 fitting in the background.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if (( $# < 1 || $# > 5 )); then
    echo "Usage: $0 OUTPUT_ROOT [MMFI_ROOT] [SMPL_MODEL] [LIVEHPS_REPO] [LIVEHPS_CKPT]" >&2
    exit 2
fi

out=$1
mmfi_root=${2:-/mnt/data/lzy/MMFi_Dataset/mmfi_d2m}
smpl_model=${3:-/mnt/data/lzy/workspace/mesh_gen/assets/smpl/SMPL_NEUTRAL.pkl}
livehps_repo=${4:-$PWD/third_party/LiveHPS}
livehps_ckpt=${5:-$PWD/runs/mmfi_livehps_assets/livehps.t7}

python_bin=${PYTHON:-/usr/local/bin/python3}
export PYTHONPATH="$PWD:$PWD/.offline_deps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

[[ -f "$mmfi_root/lidar.h5" ]] || { echo "Missing $mmfi_root/lidar.h5" >&2; exit 2; }
[[ -f "$smpl_model" ]] || { echo "Missing $smpl_model" >&2; exit 2; }
[[ -f "$livehps_repo/models.py" ]] || { echo "Missing $livehps_repo/models.py" >&2; exit 2; }
[[ -f "$livehps_ckpt" ]] || { echo "Missing $livehps_ckpt" >&2; exit 2; }

mkdir -p "$out/fit"
for shard in 0 1; do
    pid_file="$out/shard${shard}.pid"
    if [[ -f "$pid_file" ]]; then
        old_pid=$(cat "$pid_file")
        if [[ -n "$old_pid" ]] && kill -0 "$old_pid" 2>/dev/null; then
            echo "Shard $shard already running as PID $old_pid" >&2
            exit 2
        fi
    fi
done

"$python_bin" -c 'import h5py, smplx, torch; from radar_diffusion.fit_mmfi_smpl import main'

common=(
    --root "$mmfi_root"
    --smpl-model "$smpl_model"
    --output "$out/fit"
    --livehps-repo "$livehps_repo"
    --livehps-checkpoint "$livehps_ckpt"
    --num-shards 2
)

nohup "$python_bin" -u -m radar_diffusion.fit_mmfi_smpl "${common[@]}" \
    --shard-index 0 --device cuda:0 > "$out/shard0.log" 2>&1 < /dev/null &
echo $! > "$out/shard0.pid"

sleep 2

nohup "$python_bin" -u -m radar_diffusion.fit_mmfi_smpl "${common[@]}" \
    --shard-index 1 --device cuda:1 > "$out/shard1.log" 2>&1 < /dev/null &
echo $! > "$out/shard1.pid"

echo "Launched shard0 (PID $(cat "$out/shard0.pid"), cuda:0) and shard1 (PID $(cat "$out/shard1.pid"), cuda:1) -> $out"
