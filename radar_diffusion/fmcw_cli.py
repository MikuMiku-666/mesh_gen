"""Replay a CAL60S244-IB capture or synthesize ADC from an aligned SMPL track."""

import argparse
from contextlib import nullcontext
import csv
from decimal import Decimal
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import loadmat, savemat
from scipy.spatial.transform import Rotation

from .fmcw import (
    BACKGROUND_POWER_RATIO, BACKGROUND_UPDATE_RATE, CFAR_GUARD, CFAR_PFA, CFAR_TRAINING,
    PointCloudProcessor, RANGE_STEP, RAW_FRAME_BYTES, RadarPose,
    SLOW, VELOCITY_STEP, portable_ca_cfar, read_adc,
)
from .fmcw_simulation import SurfaceSampler, synthesize_adc
from .geometry import SMPLGeometry


def read_timestamps(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        timestamps = [row[0].strip() for row in csv.reader(stream) if row]
    parsed = [Decimal(t) for t in timestamps]
    if not parsed or not all(t.is_finite() for t in parsed) or any(b <= a for a, b in zip(parsed, parsed[1:])):
        raise ValueError("Frame timestamps must be finite and strictly increasing")
    return timestamps, np.array([float(t - parsed[0]) for t in parsed])


def matlab_ca_cfar_initializer(directory, workdir, executable):
    """Call the installed MATLAB MEX once per replay, on the simulated or real frame zero."""
    def quote(path):
        return str(path.resolve()).replace("'", "''")

    if not (directory / "myCACFAR.mexw64").is_file():
        raise ValueError("Expected myCACFAR.mexw64 in --matlab-cfar")

    def initialize(power):
        source, result = workdir / "first_rd_power.mat", workdir / "first_cfar_mask.mat"
        savemat(source, {"power": power})
        command = (
            f"addpath('{quote(directory)}'); load('{quote(source)}','power'); "
            f"[mask,~,~]=myCACFAR(power,{CFAR_PFA},{CFAR_GUARD},{CFAR_GUARD},"
            f"{CFAR_TRAINING},{CFAR_TRAINING},mean(power(:))); "
            f"save('{quote(result)}','mask');"
        )
        subprocess.run([executable, "-batch", command], check=True, timeout=180)
        return loadmat(result)["mask"] != 0

    return initialize


def measured_frames(path, first, stop, timestamp_count):
    size = path.stat().st_size
    if size != timestamp_count * RAW_FRAME_BYTES:
        raise ValueError("Raw byte count and timestamp count disagree")
    with path.open("rb") as stream:
        stream.seek(first * RAW_FRAME_BYTES)
        for i in range(first, stop):
            adc = read_adc(stream)
            if adc is None:
                raise ValueError(f"Missing raw ADC frame {i}")
            yield i, adc, None, None


def synthetic_frames(args, pose, seconds, stop):
    frames = json.loads(args.smpl.read_text(encoding="utf-8-sig"))["frames"]
    if len(frames) < stop or any(int(f["frame_index"]) != i for i, f in enumerate(frames[:stop])):
        raise ValueError("SMPL input must have contiguous, zero-based frame indices covering the requested interval")
    if len(frames) > len(seconds):
        raise ValueError("SMPL input has more frames than the timestamp list")
    if args.motion_fps:
        seconds = np.arange(len(seconds), dtype=float) / args.motion_fps
    sampler = SurfaceSampler(SMPLGeometry(args.model, surface_points=1), pose, args.patches, args.seed)
    first = args.background_start
    meshes = {}
    for i in range(first, stop):
        for j in range(max(0, i - 1), min(i + 2, len(frames))):
            if j not in meshes:
                meshes[j] = sampler.mesh(frames[j])
        neighbors = [(seconds[j] - seconds[i], mesh) for j, mesh in meshes.items()
                     if j != i and abs(seconds[j] - seconds[i]) <= .25]
        scatterers = sampler.scatterers(meshes[i], neighbors)
        generator = np.random.default_rng(np.random.SeedSequence([args.seed, i]))
        adc, clipped = synthesize_adc(scatterers, generator, gain=args.gain, noise_std=args.noise_std)
        yield i, adc, len(scatterers), clipped
        meshes.pop(i - 1, None)


def write_cloud(writer, timestamp, points):
    # Match emit_offline.m: XYZV grouped by axis, zero placeholder for <2 points.
    values = points.T.ravel() if len(points) >= 2 else np.zeros(4)
    writer.writerow([timestamp, *(f"{x:.6f}" for x in values), ""])


def reference_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {Decimal(line.split(",", 1)[0].strip()): line.rstrip().rstrip(",").partition(",")[2]
                for line in stream if line.strip()}


def compare_frame(points, timestamp, rows, pose, detected):
    key = Decimal(timestamp)
    if key not in rows:
        raise ValueError(f"Reference CSV has no frame at timestamp {timestamp}")
    fields = rows[key]
    gt = np.fromstring(fields, sep=",").reshape(4, -1).T if fields else np.empty((0, 4))
    gt = gt[np.any(gt != 0, axis=1)]
    points = points if len(points) >= 2 else points[:0]

    def rd_bins(xyzv):
        r = np.rint(np.linalg.norm(pose.local(xyzv[:, :3]), axis=1) / RANGE_STEP).astype(int)
        d = np.rint(xyzv[:, 3] / VELOCITY_STEP).astype(int) + SLOW // 2
        return set(zip(d, r))

    reference_bins, output_bins = rd_bins(gt), rd_bins(points)
    cfar_bins = set(zip(*np.nonzero(detected)))
    return {
        "reference_points": len(gt), "output_points": len(points),
        "abs_point_count_error": abs(len(points) - len(gt)),
        "xyzv_rounded_matches": len(set(map(tuple, np.round(points, 6))) & set(map(tuple, np.round(gt, 6)))),
        "reference_rd_bins": len(reference_bins), "output_rd_bins": len(output_bins),
        "matched_rd_bins": len(reference_bins & output_bins),
        "reference_bins_detected_by_cfar": len(reference_bins & cfar_bins),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw", type=Path, help="Header-free rowdata.dat")
    source.add_argument("--smpl", type=Path, help="Frame-aligned EasyMocap smpl.json")
    parser.add_argument("--model", type=Path, help="Trusted SMPL_NEUTRAL.pkl for --smpl")
    parser.add_argument("--timestamps", type=Path, required=True)
    parser.add_argument("--origin", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--sensor-origin", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="Physical SMPL illumination origin, if distinct from the CSV output origin")
    parser.add_argument("--rotation-deg", type=float, nargs=3, default=(0., 0., 0.),
                        help="Extrinsic xyz Euler angles from level radar CSV axes to world")
    parser.add_argument("--crop", nargs=6, type=float, default=(-1.2, 1.2, -1.2, 1.2, 0., 2.1),
                        help="Open CSV world bounds xmin xmax ymin ymax zmin zmax")
    parser.add_argument("--start", type=int, default=0, help="First emitted frame (zero-based)")
    parser.add_argument("--frames", type=int, help="Number of emitted frames")
    parser.add_argument("--background-start", type=int, default=0,
                        help="First processed frame for CFAR initialization")
    parser.add_argument("--background-power-ratio", type=float, default=BACKGROUND_POWER_RATIO,
                        help="RD power/background threshold after the first frame (default: 7)")
    parser.add_argument("--matlab-cfar", type=Path,
                        help="Directory containing the original first-frame CA-CFAR MEX. "
                             "Omit for an approximate Python initializer.")
    parser.add_argument("--matlab-exe", default="matlab")
    parser.add_argument("--patches", type=int, default=384)
    parser.add_argument("--gain", type=float, default=50000.)
    parser.add_argument("--noise-std", type=float, default=25.)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--motion-fps", type=float,
                        help="Use a fixed SMPL frame rate for motion instead of the supplied capture timestamps")
    parser.add_argument("--reference-csv", type=Path, help="Compare emitted frames by exact timestamp")
    parser.add_argument("--save-adc", action="store_true", help="Save emitted synthetic ADC frames")
    parser.add_argument("--save-rd", action="store_true", help="Save per-frame RD power and CFAR masks")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.smpl and not args.model:
        parser.error("--smpl requires --model")
    if args.raw and args.save_adc:
        parser.error("--save-adc is only for --smpl")
    if args.raw and args.sensor_origin is not None:
        parser.error("--sensor-origin is only for --smpl")
    ts, seconds = read_timestamps(args.timestamps)
    stop = len(ts) if args.frames is None else args.start + args.frames
    if not 0 <= args.background_start <= args.start < stop <= len(ts):
        parser.error("Expected 0 <= background-start <= start < stop <= timestamp count")
    if not np.isfinite(args.background_power_ratio) or args.background_power_ratio <= 0:
        parser.error("--background-power-ratio must be finite and positive")
    if (args.patches < 1 or args.seed < 0 or not np.isfinite([args.gain, args.noise_std]).all()
            or args.gain < 0 or args.noise_std < 0
            or (args.motion_fps is not None and not 0 < args.motion_fps < np.inf)):
        parser.error("Invalid simulation parameters")
    crop = np.array(args.crop).reshape(3, 2)
    physical_origin = args.origin if args.sensor_origin is None else args.sensor_origin
    if (not np.isfinite([*args.crop, *args.origin, *physical_origin, *args.rotation_deg]).all()
            or np.any(crop[:, 0] >= crop[:, 1])):
        parser.error("Invalid crop or radar pose")
    rotation = Rotation.from_euler("xyz", args.rotation_deg, degrees=True).as_matrix()
    pose = RadarPose(np.array(args.origin), rotation)
    sensor_pose = RadarPose(np.array(physical_origin), rotation)
    refs = reference_rows(args.reference_csv) if args.reference_csv else None
    if refs is not None and any(Decimal(t) not in refs for t in ts[args.start:stop]):
        parser.error("Reference CSV does not cover the requested timestamps")
    if args.raw and args.raw.stat().st_size != len(ts) * RAW_FRAME_BYTES:
        parser.error("Raw byte count and timestamp count disagree")

    args.output.mkdir(parents=True, exist_ok=False)
    if args.save_rd:
        (args.output / "rd").mkdir()
    if args.matlab_cfar:
        initializer = matlab_ca_cfar_initializer(args.matlab_cfar, args.output, args.matlab_exe)
        initializer_name = "myCACFAR"
    else:
        initializer = portable_ca_cfar
        initializer_name = "portable_ca_cfar"
    print(f"Detection: first-frame {initializer_name}; later frames use historical background")
    processor = PointCloudProcessor(pose, initial_cfar=initializer, crop=crop,
                                    background_power_ratio=args.background_power_ratio)
    if args.raw:
        frames = measured_frames(args.raw, args.background_start, stop, len(ts))
    else:
        frames = synthetic_frames(args, sensor_pose, seconds, stop)
    with ((args.output / "points.csv").open("w", newline="", encoding="utf-8") as output,
          (args.output / "frames.jsonl").open("w", encoding="utf-8") as log,
          (args.output / "rowdata.dat").open("wb") if args.save_adc else nullcontext() as adc_output):
        writer = csv.writer(output)
        for i, adc, scatterer_count, clipped in frames:
            points, power, mask = processor.process(adc)
            if i < args.start:
                continue
            write_cloud(writer, ts[i], points)
            if args.save_adc:
                adc_output.write(adc.tobytes())
            if args.save_rd:
                np.savez_compressed(args.output / "rd" / f"{i:06d}.npz", power=power, cfar=mask)
            record = {
                "frame": i, "timestamp": ts[i], "cfar_bins": int(mask.sum()),
                "point_count": len(points) if len(points) >= 2 else 0,
                "scatterers": scatterer_count, "clipped_adc_samples": clipped,
            }
            if refs is not None:
                record.update(compare_frame(points, ts[i], refs, pose, mask))
            log.write(json.dumps(record) + "\n")
    report = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    report["initial_cfar"] = initializer_name
    report["detection"] = {
        "first_frame": {
            "method": "ca_cfar", "implementation": initializer_name, "pfa": CFAR_PFA,
            "guard_cells_per_side": CFAR_GUARD, "training_cells_per_side": CFAR_TRAINING,
        },
        "later_frames": {
            "method": "historical_background", "power_ratio": processor.background_power_ratio,
            "undetected_cell_update_rate": BACKGROUND_UPDATE_RATE,
        },
    }
    report["rd_axes"] = ["doppler", "range"]
    report["emitted_frames"] = stop - args.start
    (args.output / "config.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Processed frames {args.background_start}–{stop - 1}, emitted {stop - args.start} to {args.output}")


if __name__ == "__main__":
    main()
