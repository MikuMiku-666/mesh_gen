"""Replay a CAL60S244-IB capture or synthesize ADC from an aligned SMPL track."""

import argparse
from contextlib import nullcontext
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import loadmat, savemat
from scipy.spatial.transform import Rotation

from .fmcw import (
    BACKGROUND_POWER_RATIO, BACKGROUND_UPDATE_RATE, C, CFAR_GUARD, CFAR_PFA, CFAR_TRAINING,
    PointCloudProcessor, RANGE_STEP, RAW_FRAME_BYTES, RadarPose,
    SLOW, VELOCITY_STEP, portable_ca_cfar, read_adc,
)
from .fmcw_simulation import SurfaceSampler, synthesize_adc
from .geometry import SMPLGeometry
from .ground_reflection import GroundReflection, element_fit_error, element_positions
from .rf_edges import load_wedges, wedge_paths
from .rf_materials import CENTER_HZ, TEXTILES, load_field_pattern, material_profile
from .rf_wavefront import ChannelPaths, PhysicalOptics
from .scattering import AntennaPattern, SurfaceMaterial


DISTRIBUTION_FIELDS = ("output_points", "reference_points", "abs_point_count_error",
                       "sim_high_speed_fraction", "reference_high_speed_fraction")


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
            yield i, adc, None, None, 0, 0


def synthetic_frames(args, pose, seconds, stop, ground, material, antenna, rf=None):
    frames = json.loads(args.smpl.read_text(encoding="utf-8-sig"))["frames"]
    if len(frames) < stop or any(int(f["frame_index"]) != i for i, f in enumerate(frames[:stop])):
        raise ValueError("SMPL input must have contiguous, zero-based frame indices covering the requested interval")
    if len(frames) > len(seconds):
        raise ValueError("SMPL input has more frames than the timestamp list")
    if args.motion_fps:
        seconds = np.arange(len(seconds), dtype=float) / args.motion_fps
    geometry = SMPLGeometry(args.model, surface_points=1) if rf is None else rf[1]
    sampler = SurfaceSampler(geometry, pose, args.patches, args.seed, material=material, antenna=antenna)
    first = args.background_start
    meshes = {}
    for i in range(first, stop):
        for j in range(max(0, i - 1), min(i + 2, len(frames))):
            if j not in meshes:
                meshes[j] = sampler.mesh(frames[j])
        neighbors = [(seconds[j] - seconds[i], mesh) for j, mesh in meshes.items()
                     if j != i and abs(seconds[j] - seconds[i]) <= .25]
        generator = np.random.default_rng(np.random.SeedSequence([args.seed, i]))
        if rf is None:
            scatterers = sampler.scatterers(meshes[i], neighbors)
            paths = sampler.ground_paths(meshes[i], neighbors, ground) if ground is not None else None
            adc, clipped = synthesize_adc(scatterers, generator, gain=args.gain, noise_std=args.noise_std,
                                          ground_paths=paths)
            yield i, adc, len(scatterers), clipped, 0 if paths is None else len(paths), 0
        else:
            optics, _, wedges, vertex_indices = rf
            current = meshes[i]
            direct = optics.surface_paths(current, neighbors)
            ground_parts = []
            if args.rf_floor:
                ground_parts += [optics.surface_paths(current, neighbors, direct=False, ground=True),
                                 optics.static_floor_path(current)]
            floor_paths = ChannelPaths.stack(ground_parts)
            edges = wedge_paths(optics, pose, wedges, current, neighbors, vertex_indices)
            paths = ChannelPaths.stack((direct, floor_paths, edges))
            if args.save_pir and i >= args.start:
                np.savez_compressed(
                    args.output / "pir" / f"{i:06d}.npz", delay_s=paths.ranges / C,
                    round_trip_rate_mps=paths.speeds, voltage=paths.voltage,
                    path_type=np.repeat(("surface", "floor", "wedge"),
                                        (len(direct), len(floor_paths), len(edges))))
            adc, clipped = synthesize_adc((), generator, gain=args.gain, noise_std=args.noise_std,
                                          coherent_paths=paths)
            yield i, adc, len(direct), clipped, len(floor_paths), len(edges)
        meshes.pop(i - 1, None)


def write_cloud(writer, timestamp, points):
    # Match emit_offline.m: XYZV grouped by axis, zero placeholder for <2 points.
    values = points.T.ravel() if len(points) >= 2 else np.zeros(4)
    writer.writerow([timestamp, *(f"{x:.6f}" for x in values), ""])


def reference_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {Decimal(line.split(",", 1)[0].strip()): line.rstrip().rstrip(",").partition(",")[2]
                for line in stream if line.strip()}


def compare_frame(points, timestamp, rows, pose, detected, *, evaluate_cloud_pair=None):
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
    result = {
        "reference_points": len(gt), "output_points": len(points),
        "abs_point_count_error": abs(len(points) - len(gt)),
        "xyzv_rounded_matches": len(set(map(tuple, np.round(points, 6))) & set(map(tuple, np.round(gt, 6)))),
        "reference_rd_bins": len(reference_bins), "output_rd_bins": len(output_bins),
        "matched_rd_bins": len(reference_bins & output_bins),
        "reference_bins_detected_by_cfar": len(reference_bins & cfar_bins),
    }
    if evaluate_cloud_pair is not None:
        result["distribution"] = evaluate_cloud_pair(
            points[:, :3], gt[:, :3], pose.origin, -pose.radar_to_world[:, 2])
        result["sim_high_speed_fraction"] = float(np.mean(np.abs(points[:, 3]) > 2.)) if len(points) else None
        result["reference_high_speed_fraction"] = float(np.mean(np.abs(gt[:, 3]) > 2.)) if len(gt) else None
    return result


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
    parser.add_argument("--ground-height", type=float, default=0.,
                        help="World Z of the single horizontal ground plane (default: 0)")
    parser.add_argument("--ground-human", action="store_true",
                        help="Add single-bounce human-ground paths (TX-ground-H-RX and TX-H-ground-RX)")
    parser.add_argument("--ground-static", action="store_true",
                        help="Add the static TX-ground-RX return")
    parser.add_argument("--ground-static-amplitude", type=float, default=.01,
                        help="Nominal pre-gain voltage of the static ground return; "
                             "fix it before a controlled comparison (default: .01)")
    parser.add_argument("--ground-reflection-magnitude", type=float, default=.5,
                        help="Constant ground reflection magnitude |Gamma| (default: .5)")
    parser.add_argument("--ground-reflection-phase-deg", type=float, default=180.,
                        help="Constant ground reflection phase in degrees (default: 180)")
    parser.add_argument("--ground-fresnel", action="store_true",
                        help="Use angle-dependent Fresnel ground reflection instead of the constant coefficient")
    parser.add_argument("--ground-epsilon-r", type=float, default=5.5,
                        help="Nominal ground relative permittivity (default: 5.5)")
    parser.add_argument("--ground-conductivity", type=float, default=.01,
                        help="Nominal ground conductivity in S/m (default: .01)")
    parser.add_argument("--ground-polarization", choices=("h", "v", "power"), default="h",
                        help="Polarization for the Fresnel ground coefficient (default: h)")
    parser.add_argument("--ground-roughness-m", type=float, default=0.,
                        help="Gaussian ground height standard deviation in metres (default: 0)")
    parser.add_argument("--scattering", choices=("legacy", "physical", "rf-genesis"), default="legacy",
                        help="Select the area proxy, Fresnel+Lambertian+Beckmann, or PIR+physical optics")
    parser.add_argument("--surface-albedo", type=float, default=.3,
                        help="Diffuse albedo for the physical surface model (default: .3)")
    parser.add_argument("--surface-epsilon-r", type=float, default=3.,
                        help="Nominal surface relative permittivity (default: 3)")
    parser.add_argument("--surface-conductivity", type=float, default=.01,
                        help="Nominal surface conductivity in S/m (default: .01)")
    parser.add_argument("--surface-specular-fraction", type=float, default=.5,
                        help="Specular share for the physical surface model (default: .5)")
    parser.add_argument("--surface-roughness-slope", type=float, default=.3,
                        help="Beckmann slope for the physical surface model (default: .3)")
    parser.add_argument("--surface-polarization", choices=("h", "v", "power"),
                        default="power", help="Polarization for the surface Fresnel term (default: power)")
    parser.add_argument("--antenna-cosine-exponent", type=float,
                        help="Voltage antenna pattern cos(theta)**q; omit for no pattern")
    rf_options = parser.add_argument_group("RF Genesis physical front end")
    rf_options.add_argument("--rf-textile", choices=TEXTILES, default="cotton")
    rf_options.add_argument("--rf-cloth-gap-m", type=float, default=0.,
                            help="Air gap between cloth and epidermis (default: contact)")
    rf_options.add_argument("--rf-floor", action=argparse.BooleanOptionalAction, default=True,
                            help="Include the floor return and both human–floor paths")
    rf_options.add_argument("--rf-floor-material", choices=("floorboard", "wood"), default="floorboard")
    rf_options.add_argument("--rf-materials", type=Path, help="Override published dielectric properties from JSON")
    rf_options.add_argument("--rf-polarization", choices=("h", "v"), default="h")
    rf_options.add_argument("--rf-pir-limit-deg", type=float, default=80.)
    rf_options.add_argument("--rf-pir-step-deg", type=float, default=2.)
    rf_options.add_argument("--rf-pir-refinements", type=int, choices=range(3), default=1)
    rf_options.add_argument("--rf-pir-backend", choices=("numpy", "native"), default="numpy")
    rf_options.add_argument("--rf-wedges", type=Path, help="Scene JSON describing physical wedge edges")
    rf_options.add_argument("--rf-antenna-pattern", type=Path,
                            help="Measured one-way TX and RX complex voltage tables (.npz)")
    rf_options.add_argument("--save-pir", action="store_true",
                            help="Save per-frame channel delays, length rates and complex voltages")
    parser.add_argument("--rda-aggregate", action=argparse.BooleanOptionalAction,
                        help="Group cells matching one complex point response. Default on for rf-genesis.")
    parser.add_argument("--rd-top-k", type=int,
                        help="Cap detected RD bins by descending power before angle estimation")
    parser.add_argument("--reference-csv", type=Path, help="Compare emitted frames by exact timestamp")
    parser.add_argument("--score-distribution", action="store_true",
                        help="Report matched-frame F1, Chamfer and GT-reference spatial distribution metrics")
    parser.add_argument("--save-adc", action="store_true", help="Save emitted synthetic ADC frames")
    parser.add_argument("--save-rd", action="store_true", help="Save per-frame RD power and CFAR masks")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.rd_top_k is not None and args.rd_top_k < 1:
        parser.error("--rd-top-k must be a positive integer")
    rf_mode = args.scattering == "rf-genesis"
    aggregate_rda = rf_mode if args.rda_aggregate is None else args.rda_aggregate
    if not rf_mode and (args.rf_wedges or args.rf_antenna_pattern or args.rf_materials or args.save_pir):
        parser.error("RF geometry, antenna/material files and PIR export require --scattering rf-genesis")
    if args.score_distribution and not args.reference_csv:
        parser.error("--score-distribution requires --reference-csv")
    if rf_mode:
        if (not np.isfinite([args.rf_cloth_gap_m, args.rf_pir_limit_deg, args.rf_pir_step_deg]).all()
                or args.rf_cloth_gap_m < 0 or not 0 < args.rf_pir_limit_deg <= 85.
                or not 0 < args.rf_pir_step_deg <= args.rf_pir_limit_deg):
            parser.error("Invalid cloth gap or PIR angle grid")
        steps = args.rf_pir_limit_deg / args.rf_pir_step_deg
        if not np.isfinite(steps) or steps * (2 ** (1 + args.rf_pir_refinements)) > 2048:
            parser.error("The refined PIR grid must fit within 2048 pixels per axis")
        if not np.isclose(steps, round(steps), rtol=0., atol=1e-8):
            parser.error("The PIR angle limit must be a multiple of the PIR step")
        if args.rf_antenna_pattern is not None and args.antenna_cosine_exponent is not None:
            parser.error("Choose one antenna voltage pattern")
        if args.ground_human or args.ground_static or args.ground_fresnel:
            parser.error("In rf-genesis mode, select the ground model with --rf-floor and --rf-floor-material")
    if args.smpl and not args.model:
        parser.error("--smpl requires --model")
    if args.raw and args.save_adc:
        parser.error("--save-adc is only for --smpl")
    if args.raw and args.sensor_origin is not None:
        parser.error("--sensor-origin is only for --smpl")
    if args.raw and (args.ground_human or args.ground_static):
        parser.error("Ground reflection is only for --smpl")
    if args.raw and (args.scattering != "legacy" or args.antenna_cosine_exponent is not None):
        parser.error("Surface scattering and antenna pattern are only for --smpl")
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
    if (not np.isfinite([args.ground_height, args.ground_static_amplitude,
                         args.ground_reflection_magnitude, args.ground_reflection_phase_deg,
                         args.ground_epsilon_r, args.ground_conductivity, args.ground_roughness_m,
                         args.surface_albedo, args.surface_epsilon_r, args.surface_conductivity,
                         args.surface_specular_fraction, args.surface_roughness_slope]).all()
            or args.ground_static_amplitude < 0 or args.ground_reflection_magnitude < 0
            or args.ground_epsilon_r <= 0 or args.ground_conductivity < 0 or args.ground_roughness_m < 0
            or not 0 <= args.surface_albedo <= 1 or args.surface_epsilon_r <= 0
            or args.surface_conductivity < 0 or not 0 <= args.surface_specular_fraction <= 1
            or args.surface_roughness_slope < 0
            or (args.antenna_cosine_exponent is not None
                and (not np.isfinite(args.antenna_cosine_exponent)
                     or args.antenna_cosine_exponent < 0))):
        parser.error("Invalid ground reflection or surface scattering parameters")
    crop = np.array(args.crop).reshape(3, 2)
    physical_origin = args.origin if args.sensor_origin is None else args.sensor_origin
    if (not np.isfinite([*args.crop, *args.origin, *physical_origin, *args.rotation_deg]).all()
            or np.any(crop[:, 0] >= crop[:, 1])):
        parser.error("Invalid crop or radar pose")
    if (args.ground_human or args.ground_static or (rf_mode and args.rf_floor)) and args.ground_height >= physical_origin[2]:
        parser.error("--ground-height must be below the radar origin")
    rotation = Rotation.from_euler("xyz", args.rotation_deg, degrees=True).as_matrix()
    pose = RadarPose(np.array(args.origin), rotation)
    sensor_pose = RadarPose(np.array(physical_origin), rotation)
    refs = reference_rows(args.reference_csv) if args.reference_csv else None
    if refs is not None and any(Decimal(t) not in refs for t in ts[args.start:stop]):
        parser.error("Reference CSV does not cover the requested timestamps")
    if args.raw and args.raw.stat().st_size != len(ts) * RAW_FRAME_BYTES:
        parser.error("Raw byte count and timestamp count disagree")

    antenna = AntennaPattern(args.antenna_cosine_exponent)
    rf = None
    if rf_mode:
        try:
            textile, floor, rf_materials = material_profile(
                args.rf_textile, args.rf_floor_material, args.rf_materials)
            pattern = load_field_pattern(args.rf_antenna_pattern) if args.rf_antenna_pattern else None
            antenna_digest = sha256(args.rf_antenna_pattern.read_bytes()).hexdigest() if args.rf_antenna_pattern else None
            wedge_digest = sha256(args.rf_wedges.read_bytes()).hexdigest() if args.rf_wedges else None
            geometry = SMPLGeometry(args.model, surface_points=1)
            wedges = None
            vertex_indices = None
            if args.rf_wedges:
                vertex_count = len(geometry.template_vertices)
                wedges = load_wedges(args.rf_wedges, geometry.faces, vertex_count)
                vertices, indices = np.unique(geometry.faces.ravel(), return_index=True)
                vertex_indices = np.full(vertex_count, -1, dtype=int)
                vertex_indices[vertices] = indices
            optics = PhysicalOptics(
                sensor_pose, textile, args.rf_cloth_gap_m, floor,
                args.ground_height, args.ground_roughness_m, args.rf_polarization, antenna, pattern,
                limit=args.rf_pir_limit_deg, step=args.rf_pir_step_deg,
                refinements=args.rf_pir_refinements, backend=args.rf_pir_backend)
            rf = optics, geometry, wedges, vertex_indices
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.error(f"Invalid RF Genesis input: {exc}")

    args.output.mkdir(parents=True, exist_ok=False)
    if args.save_rd:
        (args.output / "rd").mkdir()
    if args.save_pir:
        (args.output / "pir").mkdir()
    if args.matlab_cfar:
        initializer = matlab_ca_cfar_initializer(args.matlab_cfar, args.output, args.matlab_exe)
        initializer_name = "myCACFAR"
    else:
        initializer = portable_ca_cfar
        initializer_name = "portable_ca_cfar"
    print(f"Detection: first-frame {initializer_name}; later frames use historical background")
    processor = PointCloudProcessor(pose, initial_cfar=initializer, crop=crop,
                                    background_power_ratio=args.background_power_ratio,
                                    aggregate_rda=aggregate_rda, rd_top_k=args.rd_top_k)
    ground = None
    if args.ground_human or args.ground_static:
        ground = GroundReflection(
            height=args.ground_height, magnitude=args.ground_reflection_magnitude,
            phase_deg=args.ground_reflection_phase_deg,
            static_amplitude=args.ground_static_amplitude,
            human=args.ground_human, static=args.ground_static,
            model="fresnel" if args.ground_fresnel else "constant",
            epsilon_r=args.ground_epsilon_r, conductivity=args.ground_conductivity,
            polarization=args.ground_polarization, roughness_m=args.ground_roughness_m)
    material = SurfaceMaterial(
        model=args.scattering, albedo=args.surface_albedo,
        epsilon_r=args.surface_epsilon_r, conductivity=args.surface_conductivity,
        specular_fraction=args.surface_specular_fraction,
        roughness_slope=args.surface_roughness_slope,
        polarization=args.surface_polarization)
    if args.raw:
        frames = measured_frames(args.raw, args.background_start, stop, len(ts))
    else:
        frames = synthetic_frames(args, sensor_pose, seconds, stop, ground, material, antenna, rf)
    score_clouds = None
    distribution_rows = []
    if args.score_distribution:
        from .metrics import (
            SPATIAL_METRIC_KEYS, evaluate_cloud_pair, reference_distribution_standard, summarize_metric_rows,
        )
        score_clouds = evaluate_cloud_pair
    with ((args.output / "points.csv").open("w", newline="", encoding="utf-8") as output,
          (args.output / "frames.jsonl").open("w", encoding="utf-8") as log,
          (args.output / "rowdata.dat").open("wb") if args.save_adc else nullcontext() as adc_output):
        writer = csv.writer(output)
        for i, adc, scatterer_count, clipped, ground_count, wedge_count in frames:
            points, power, mask = processor.process(adc)
            if i < args.start:
                continue
            write_cloud(writer, ts[i], points)
            if args.save_adc:
                adc_output.write(adc.tobytes())
            if args.save_rd:
                report_arrays = {"power": power, "cfar": mask}
                if aggregate_rda:
                    report_arrays["point_peaks"] = processor.peak_mask
                if args.rd_top_k is not None:
                    report_arrays["aoa_candidates"] = processor.angle_mask
                np.savez_compressed(args.output / "rd" / f"{i:06d}.npz", **report_arrays)
            record = {
                "frame": i, "timestamp": ts[i], "cfar_bins": int(mask.sum()),
                "point_count": len(points) if len(points) >= 2 else 0,
                "scatterers": scatterer_count, "ground_paths": ground_count,
                "clipped_adc_samples": clipped,
            }
            if rf_mode:
                record["wedge_paths"] = wedge_count
            if aggregate_rda:
                record["rda_peaks"] = int(processor.peak_mask.sum())
            if args.rd_top_k is not None:
                record["aoa_bins"] = int(processor.angle_mask.sum())
            if refs is not None:
                record.update(compare_frame(points, ts[i], refs, pose, mask, evaluate_cloud_pair=score_clouds))
            if score_clouds is not None:
                distribution_rows.append({
                    **record["distribution"],
                    **{key: record[key] for key in DISTRIBUTION_FIELDS},
                })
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
        "point_response_aggregation": "complex_fft_point_spread" if aggregate_rda else None,
        "rd_top_k": processor.rd_top_k,
    }
    report["rd_axes"] = ["doppler", "range"]
    report["emitted_frames"] = stop - args.start
    if score_clouds is not None:
        report["reference_distribution_standard"] = reference_distribution_standard()
        report["frame_macro"] = summarize_metric_rows(
            distribution_rows, (*SPATIAL_METRIC_KEYS, *DISTRIBUTION_FIELDS))
    report["scattering"] = {
        "surface_model": material.model, "surface_albedo": material.albedo,
        "surface_epsilon_r": material.epsilon_r,
        "surface_conductivity": material.conductivity,
        "surface_specular_fraction": material.specular_fraction,
        "surface_roughness_slope": material.roughness_slope,
        "surface_polarization": material.polarization,
        "antenna_cosine_exponent": antenna.cosine_exponent,
        "note": "Fresnel+Lambertian+Beckmann approximation; parameters nominal and uncalibrated",
    }
    if ground is not None:
        tx_elements, rx_elements = element_positions()
        report["ground"] = {
            "human_paths": ground.human, "static_return": ground.static,
            "height_m": ground.height, "reflection_model": ground.model,
            "reflection_magnitude": ground.magnitude,
            "reflection_phase_deg": ground.phase_deg,
            "epsilon_r": ground.epsilon_r, "conductivity": ground.conductivity,
            "polarization": ground.polarization, "roughness_m": ground.roughness_m,
            "static_amplitude": ground.static_amplitude,
            "phase_center": "virtual-array centroid at the CSV origin",
            "tx_local_m": tx_elements.tolist(), "rx_local_m": rx_elements.tolist(),
            "element_fit": element_fit_error(),
        }
    else:
        report["ground"] = {"human_paths": False, "static_return": False}
    if rf_mode:
        tx_elements, rx_elements = element_positions()
        report["scattering"] = {
            "surface_model": "rf-genesis", "polarization": args.rf_polarization,
            "model_frequency_hz": CENTER_HZ, "textile_material": args.rf_textile,
            "textile": rf_materials["textile"], "skin_backing": "epidermis_over_dermis",
            "air_gap_m": args.rf_cloth_gap_m,
            "antenna": ("measured_one_way_voltage" if args.rf_antenna_pattern
                        else "cosine_voltage" if antenna.cosine_exponent is not None else "isotropic"),
            "antenna_pattern_sha256": antenna_digest, "wedge_geometry_sha256": wedge_digest,
            "tx_local_m": tx_elements.tolist(), "rx_local_m": rx_elements.tolist(),
            "element_fit": element_fit_error(),
        }
        report["ground"] = {
            "human_paths": args.rf_floor, "static_return": args.rf_floor,
            "height_m": args.ground_height, "reflection_model": "fresnel",
            "material": args.rf_floor_material,
            **rf_materials["floor"],
            "roughness_m": args.ground_roughness_m,
        }
    (args.output / "config.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Processed frames {args.background_start}–{stop - 1}, emitted {stop - args.start} to {args.output}")


if __name__ == "__main__":
    main()
