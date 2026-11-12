"""Render an absolute-world 3D SMPL/radar sequence comparison video."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Mapping

import numpy as np
from tqdm import tqdm


_SMPL_PARENT = np.asarray(
    [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21],
    dtype=np.int64,
)
_BONE_EDGES = np.column_stack((np.arange(1, 24, dtype=np.int64), _SMPL_PARENT[1:]))

VELOCITY_PALETTE_NAME = 'blue_black_red_v3'
VELOCITY_NEAR_ZERO_COLOR = '#000000'
VELOCITY_PALETTE = (
    (0.00, '#1168b5'),  # away from radar
    (0.44, VELOCITY_NEAR_ZERO_COLOR),
    (0.56, VELOCITY_NEAR_ZERO_COLOR),  # flat low-speed band around zero
    (1.00, '#d32f28'),  # toward radar
)

VELOCITY_GREEN_PALETTE_NAME = 'blue_green_red_v4'
VELOCITY_GREEN_NEAR_ZERO_COLOR = '#b7f0b1'
VELOCITY_GREEN_PALETTE = (
    (0.00, '#1168b5'),  # away from radar
    (0.44, VELOCITY_GREEN_NEAR_ZERO_COLOR),
    (0.56, VELOCITY_GREEN_NEAR_ZERO_COLOR),  # light-green low-speed band
    (1.00, '#d32f28'),  # toward radar
)
VELOCITY_GREEN_DARK_PALETTE_NAME = 'blue_green_red_v5'
VELOCITY_GREEN_DARK_NEAR_ZERO_COLOR = '#7ccf6a'
VELOCITY_GREEN_DARK_PALETTE = (
    (0.00, '#1168b5'),  # away from radar
    (0.44, VELOCITY_GREEN_DARK_NEAR_ZERO_COLOR),
    (0.56, VELOCITY_GREEN_DARK_NEAR_ZERO_COLOR),  # deeper green low-speed band
    (1.00, '#d32f28'),  # toward radar
)
VELOCITY_PALETTES = {
    VELOCITY_PALETTE_NAME: (VELOCITY_PALETTE, VELOCITY_NEAR_ZERO_COLOR, 'black'),
    VELOCITY_GREEN_PALETTE_NAME: (VELOCITY_GREEN_PALETTE, VELOCITY_GREEN_NEAR_ZERO_COLOR,
                                  'light green'),
    VELOCITY_GREEN_DARK_PALETTE_NAME: (VELOCITY_GREEN_DARK_PALETTE,
                                       VELOCITY_GREEN_DARK_NEAR_ZERO_COLOR, 'green'),
}


def resolve_ffmpeg(ffmpeg: str | os.PathLike[str] | None = None) -> str:
    """Return an executable FFmpeg path or raise an actionable error."""
    if ffmpeg is not None:
        supplied = os.fspath(ffmpeg)
        found = shutil.which(supplied)
        if found is None:
            candidate = Path(supplied).expanduser()
            if candidate.is_file():
                found = str(candidate.resolve())
        if found is None:
            raise FileNotFoundError(f"FFmpeg executable was not found: {supplied}")
        return str(Path(found).resolve())

    found = shutil.which("ffmpeg")
    if found is not None:
        return str(Path(found).resolve())

    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]
    except ImportError:
        imageio_ffmpeg = None
    if imageio_ffmpeg is not None:
        try:
            bundled = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception as exc:
            raise FileNotFoundError(
                "FFmpeg was not found on PATH and imageio-ffmpeg could not provide an encoder. "
                "Install FFmpeg or install the optional imageio-ffmpeg package."
            ) from exc
        if bundled and Path(bundled).is_file():
            return str(Path(bundled).resolve())

    raise FileNotFoundError(
        "FFmpeg was not found. Install FFmpeg and add it to PATH, or install the optional "
        "imageio-ffmpeg package."
    )


def _integer_vector(value: Any, name: str, *, length: int | None = None) -> np.ndarray:
    result = np.asarray(value)
    if result.ndim != 1 or (length is not None and result.shape != (length,)):
        expected = "one-dimensional" if length is None else f"shape [{length}]"
        raise ValueError(f"{name} must have {expected}")
    if result.dtype.kind not in "iu":
        raise ValueError(f"{name} must contain integers")
    if result.dtype.kind == "u" and result.size and int(result.max()) > np.iinfo(np.int64).max:
        raise ValueError(f"{name} contains a value too large for int64")
    return result.astype(np.int64, copy=False)


def _coordinate_array(value: Any, name: str, shape: tuple[int | None, ...]) -> np.ndarray:
    raw = np.asarray(value)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a numeric array")
    if raw.ndim != len(shape) or any(
        expected is not None and actual != expected
        for actual, expected in zip(raw.shape, shape)
    ):
        expected_text = "x".join("N" if size is None else str(size) for size in shape)
        raise ValueError(f"{name} must have shape [{expected_text}]")
    result = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite coordinates")
    return result


def _offsets(value: Any, name: str, *, length: int, point_count: int) -> np.ndarray:
    result = _integer_vector(value, name, length=length)
    if result[0] != 0:
        raise ValueError(f"{name} must start at zero")
    if np.any(result[1:] < result[:-1]):
        raise ValueError(f"{name} must be monotonic")
    if int(result[-1]) != point_count:
        raise ValueError(f"{name} must end at the number of points ({point_count})")
    return result


def _parse_metadata(data: Mapping[str, Any]) -> dict[str, Any]:
    if "metadata" in data:
        raw: Any = data["metadata"]
    elif "metadata_json" in data:
        raw = data["metadata_json"]
    else:
        raise ValueError("data must include metadata as a JSON scalar or mapping")

    if isinstance(raw, np.ndarray):
        if raw.ndim != 0:
            raise ValueError("metadata must be a scalar JSON value")
        raw = raw.item()
    elif isinstance(raw, np.generic):
        raw = raw.item()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("metadata must contain valid JSON") from exc
    if not isinstance(raw, Mapping):
        raise ValueError("metadata JSON must describe an object")

    sequence = raw.get("sequence")
    if not isinstance(sequence, str) or not sequence:
        raise ValueError("metadata.sequence must be a nonempty string")

    def metadata_integer(key: str, *, minimum: int | None = None) -> int:
        value = raw.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"metadata.{key} must be an integer")
        result = int(value)
        if minimum is not None and result < minimum:
            raise ValueError(f"metadata.{key} must be at least {minimum}")
        return result

    checkpoint_step = metadata_integer("checkpoint_step", minimum=0)
    seed = metadata_integer("seed")
    n_samples = metadata_integer("n_samples", minimum=0)
    if n_samples not in (1, 2):
        raise ValueError("metadata.n_samples must be 1 or 2")
    generated_labels = raw.get("generated_labels", ["Generated A", "Generated B"][:n_samples])
    if (not isinstance(generated_labels, (list, tuple)) or len(generated_labels) != n_samples
            or any(not isinstance(label, str) or not label for label in generated_labels)):
        raise ValueError("metadata.generated_labels must contain one nonempty string per sample")
    radar = _coordinate_array(raw.get("radar_position_m"), "metadata.radar_position_m", (3,))
    return {
        "sequence": sequence,
        "checkpoint_step": checkpoint_step,
        "seed": seed,
        "n_samples": n_samples,
        "generated_labels": list(generated_labels),
        "radar_position_m": radar,
    }


def _validate_data(data: Mapping[str, Any]) -> dict[str, Any]:
    frame_indices = _integer_vector(data.get("frame_indices"), "frame_indices")
    frame_count = len(frame_indices)
    if frame_count == 0:
        raise ValueError("frame_indices must contain at least one frame")
    if np.any(frame_indices[1:] <= frame_indices[:-1]):
        raise ValueError("frame_indices must be strictly increasing")

    timestamps = _coordinate_array(data.get("timestamps"), "timestamps", (frame_count,))
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("timestamps must be strictly increasing")

    vertices = _coordinate_array(data.get("smpl_vertices"), "smpl_vertices", (frame_count, None, 3))
    if vertices.shape[1] == 0:
        raise ValueError("smpl_vertices must contain at least one vertex per frame")
    joints = _coordinate_array(data.get("smpl_joints"), "smpl_joints", (frame_count, 24, 3))

    faces_raw = np.asarray(data.get("smpl_faces"))
    if faces_raw.ndim != 2 or faces_raw.shape[1:] != (3,) or faces_raw.shape[0] == 0:
        raise ValueError("smpl_faces must have shape [F, 3] with at least one triangle")
    if faces_raw.dtype.kind not in "iu":
        raise ValueError("smpl_faces must contain integer vertex indices")
    if faces_raw.dtype.kind == "u" and int(faces_raw.max()) > np.iinfo(np.int64).max:
        raise ValueError("smpl_faces contains an index too large for int64")
    faces = faces_raw.astype(np.int64, copy=False)
    if np.any(faces < 0) or np.any(faces >= vertices.shape[1]):
        raise ValueError("smpl_faces contains a vertex index outside smpl_vertices")

    gt_points = _coordinate_array(data.get("gt_points"), "gt_points", (None, 3))
    gt_offsets = _offsets(
        data.get("gt_offsets"), "gt_offsets", length=frame_count + 1,
        point_count=len(gt_points),
    )
    generated_points = _coordinate_array(
        data.get("generated_points"), "generated_points", (None, 3)
    )
    metadata = _parse_metadata(data)
    generated_offsets = _offsets(
        data.get("generated_offsets"), "generated_offsets", length=frame_count * metadata['n_samples'] + 1,
        point_count=len(generated_points),
    )
    bounds_raw = data.get("bounds_points")
    bounds_points = (_coordinate_array(bounds_raw, "bounds_points", (None, 3))
                     if bounds_raw is not None else np.empty((0, 3)))

    all_bounds_parts = [vertices.reshape(-1, 3), gt_points, generated_points, bounds_points,
                        metadata["radar_position_m"][None, :]]
    nonempty = [part for part in all_bounds_parts if len(part)]
    combined = np.concatenate(nonempty, axis=0)
    minimum = combined.min(axis=0)
    maximum = combined.max(axis=0)
    span = maximum - minimum
    if not np.isfinite(span).all():
        raise ValueError("coordinate bounds are not finite")
    padding = np.maximum(span * 0.05, 0.025)
    return {
        "frame_indices": frame_indices,
        "timestamps": timestamps,
        "vertices": vertices,
        "joints": joints,
        "faces": faces,
        "gt_points": gt_points,
        "gt_offsets": gt_offsets,
        "generated_points": generated_points,
        "generated_offsets": generated_offsets,
        "metadata": metadata,
        "world_bounds_min": minimum,
        "world_bounds_max": maximum,
        "view_bounds_min": minimum - padding,
        "view_bounds_max": maximum + padding,
        "box_aspect": span + 2*padding,
    }


def _validate_number(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    return result


def _validate_dimensions(width: Any, height: Any) -> tuple[int, int]:
    result: list[int] = []
    for value, name in ((width, "width"), (height, "height")):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(f"{name} must be a positive even integer")
        try:
            number = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a positive even integer") from exc
        try:
            exact = float(value) == number
        except (TypeError, ValueError, OverflowError):
            exact = False
        if not exact or number <= 0 or number % 2:
            raise ValueError(f"{name} must be a positive even integer")
        result.append(number)
    return result[0], result[1]


def _update_scatter(scatter: Any, points: np.ndarray) -> None:
    # Matplotlib's 3D scatter has no public coordinate-update method.
    scatter._offsets3d = (points[:, 0], points[:, 1], points[:, 2])
    scatter.stale = True


def _geometric_radial_velocities(data: Mapping[str, Any], radius: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Project nearby SMPL vertex motion onto each radar point's line of sight."""
    from .geometric_velocity import nearest_radial_velocity

    vertices, timestamps = data["vertices"], data["timestamps"]
    if len(timestamps) < 2:
        raise ValueError("Radial velocity coloring requires at least two frames")
    radar = data["metadata"]["radar_position_m"]
    gt = np.full(len(data["gt_points"]), np.nan)
    generated = np.full(len(data["generated_points"]), np.nan)
    for frame, mesh in enumerate(vertices):
        previous = max(0, frame - 1)
        current = max(1, frame)
        if data["frame_indices"][current] - data["frame_indices"][previous] != 1:
            continue
        delta_time = timestamps[current] - timestamps[previous]
        velocity = (vertices[current] - vertices[previous]) / delta_time
        for key, stride, result in (("gt", 1, gt), ("generated", data['metadata']['n_samples'], generated)):
            offsets = data[f"{key}_offsets"]
            frame_slice = slice(offsets[frame * stride], offsets[(frame + 1) * stride])
            points = data[f"{key}_points"][frame_slice]
            predicted = nearest_radial_velocity(points, mesh, velocity, radar,
                max_distance_m=radius, positive_direction='toward')
            result[frame_slice] = predicted['velocity']
    return gt, generated


def _temporary_path(directory: Path, suffix: str) -> Path:
    descriptor, name = tempfile.mkstemp(prefix=".video-render-", suffix=suffix, dir=directory)
    os.close(descriptor)
    path = Path(name)
    path.unlink()
    return path


def _reserve_output(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    except FileExistsError as exc:
        raise FileExistsError(f"Refusing to overwrite existing output: {path}") from exc
    os.close(descriptor)


def _stderr_message(stream: Any) -> str:
    stream.seek(0)
    text = stream.read().decode("utf-8", errors="replace").strip()
    if not text:
        return "FFmpeg returned no diagnostic text."
    return text[-8000:]


def _stop_encoder(process: subprocess.Popen[bytes] | None) -> None:
    if process is None:
        return
    if process.stdin is not None and not process.stdin.closed:
        try:
            process.stdin.close()
        except OSError:
            pass
    if process.poll() is not None:
        return
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def render_video(
    data: Mapping[str, Any],
    output: str | os.PathLike[str],
    *,
    fps: float | None = None,
    elev: float = 20.0,
    azim: float = -65.0,
    rotate_camera: bool = False,
    width: int = 1920,
    height: int = 720,
    mesh_alpha: float = 0.10,
    point_size: float = 10.0,
    ffmpeg: str | os.PathLike[str] | None = None,
    radial_velocity: bool = False,
    gt_csv_velocity: np.ndarray | None = None,
    gt_csv_sign: str = "away",
    velocity_radius_m: float | None = 0.15,
    predicted_velocity_toward_mps: np.ndarray | None = None,
    velocity_limit_mps: float = 2.0,
    velocity_palette: str | None = None,
    velocity_sources: tuple[str, str, str] | None = None,
    frame_annotations: list[str] | None = None,
    progress_position: int = 0,
    velocity_comparison_note: str | None = None,
) -> dict[str, Any]:
    """Write a two- or three-panel 3D comparison and first-frame preview.

    Panels show the same full SMPL surface alongside GT and one or two generated
    samples. All geometry remains in its supplied
    absolute world coordinates and uses one shared view range for the sequence.
    """
    if not isinstance(data, Mapping):
        raise ValueError("data must be a mapping of NumPy arrays")
    validated = _validate_data(data)
    n_samples = validated['metadata']['n_samples']
    panel_count = n_samples + 1
    if frame_annotations is not None and (len(frame_annotations) != len(validated['frame_indices'])
            or any(not isinstance(s,str) for s in frame_annotations)):
        raise ValueError('frame_annotations must provide one string per frame')
    velocity_radius = velocity_radius_m
    if velocity_radius is not None and (not np.isfinite(velocity_radius) or velocity_radius <= 0):
        raise ValueError('velocity_radius_m must be positive and finite, or None for unrestricted')
    velocity_limit = _validate_number(velocity_limit_mps, 'velocity_limit_mps')
    if velocity_limit <= 0:
        raise ValueError('velocity_limit_mps must be positive')
    palette_name = VELOCITY_PALETTE_NAME if velocity_palette is None else velocity_palette
    try:
        palette_colors, near_zero_color, near_zero_label = VELOCITY_PALETTES[palette_name]
    except KeyError as exc:
        raise ValueError(f'Unknown velocity palette: {palette_name}') from exc
    if predicted_velocity_toward_mps is not None and not radial_velocity:
        raise ValueError('Predicted velocity colors require radial_velocity')
    if velocity_sources is not None and (len(velocity_sources) != 3
            or any(not isinstance(s, str) or not s for s in velocity_sources)):
        raise ValueError('velocity_sources requires three nonempty labels')
    if radial_velocity:
        if predicted_velocity_toward_mps is not None:
            if gt_csv_velocity is None:
                raise ValueError('Predicted velocity comparison requires measured GT V')
            generated_velocity = _coordinate_array(predicted_velocity_toward_mps, 'predicted_velocity',
                                                   (len(validated['generated_points']),))
            gt_velocity = np.empty(len(validated['gt_points']))
        else:
            gt_velocity, generated_velocity = _geometric_radial_velocities(validated, velocity_radius)
        if gt_csv_velocity is not None:
            gt_velocity = _coordinate_array(gt_csv_velocity, "gt_csv_velocity", (len(gt_velocity),))
            if gt_csv_sign not in ("away", "toward"):
                raise ValueError("gt_csv_sign must be 'away' or 'toward'")
            if gt_csv_sign == "away":
                gt_velocity = -gt_velocity
    width, height = _validate_dimensions(width, height)
    elevation = _validate_number(elev, "elev")
    azimuth = _validate_number(azim, "azim")
    if not -90.0 <= elevation <= 90.0:
        raise ValueError("elev must be between -90 and 90 degrees")
    if not isinstance(rotate_camera, (bool, np.bool_)):
        raise ValueError("rotate_camera must be a boolean")
    mesh_alpha_value = _validate_number(mesh_alpha, "mesh_alpha")
    if not 0.0 <= mesh_alpha_value <= 1.0:
        raise ValueError("mesh_alpha must be in [0, 1]")
    marker_size = _validate_number(point_size, "point_size")
    if marker_size <= 0.0:
        raise ValueError("point_size must be greater than zero")

    timestamps = validated["timestamps"]
    if fps is None:
        if len(timestamps) < 2:
            raise ValueError("Cannot infer fps from one frame; pass fps explicitly")
        frame_rate = 1.0 / float(np.median(np.diff(timestamps)))
    else:
        frame_rate = _validate_number(fps, "fps")
    if not math.isfinite(frame_rate) or frame_rate <= 0.0:
        raise ValueError("fps must be finite and greater than zero")

    output_path = Path(output).expanduser().resolve()
    if output_path.suffix.lower() != ".mp4":
        raise ValueError("output must use the .mp4 extension")
    preview_path = output_path.with_suffix(".preview.png")
    encoder_path = resolve_ffmpeg(ffmpeg)

    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize, LinearSegmentedColormap
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
    from PIL import Image

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_video: Path | None = None
    temporary_preview: Path | None = None
    reserved_paths: list[Path] = []
    published_paths: list[Path] = []
    error_log: Any = None
    process: subprocess.Popen[bytes] | None = None
    figure: Any = None
    try:
        _reserve_output(output_path)
        reserved_paths.append(output_path)
        _reserve_output(preview_path)
        reserved_paths.append(preview_path)
        temporary_video = _temporary_path(output_path.parent, ".mp4")
        temporary_preview = _temporary_path(output_path.parent, ".png")

        figure = plt.figure(
            figsize=(width / 100.0, height / 100.0), dpi=100, facecolor="white"
        )
        grid = figure.add_gridspec(
            1, panel_count, left=0.018, right=0.965 if radial_velocity else 0.995,
            bottom=0.105, top=0.835, wspace=0.035,
        )
        axes: list[Any] = []
        meshes: list[Any] = []
        bones: list[Any] = []
        cloud_artists: list[Any] = []
        radar_artists: list[Any] = []
        cloud_colors = ("#4b515a", "#246dc2", "#df7b24")
        first_vertices = validated["vertices"][0]
        first_mesh = first_vertices[validated["faces"]]
        first_bones = validated["joints"][0][_BONE_EDGES]
        bounds_min = validated["view_bounds_min"]
        bounds_max = validated["view_bounds_max"]
        box_aspect = validated["box_aspect"]
        radar = validated["metadata"]["radar_position_m"]

        for panel_index in range(panel_count):
            axis = figure.add_subplot(grid[0, panel_index], projection="3d")
            axes.append(axis)
            try:
                axis.set_proj_type("ortho")
            except AttributeError:
                pass
            mesh = Poly3DCollection(
                first_mesh,
                facecolors=(0.48, 0.50, 0.53, mesh_alpha_value),
                edgecolors="none",
                linewidths=0.0,
                zsort="average",
            )
            axis.add_collection3d(mesh)
            meshes.append(mesh)
            bone_collection = Line3DCollection(
                first_bones,
                colors="#626a73",
                linewidths=0.7,
                alpha=0.8,
            )
            axis.add_collection3d(bone_collection)
            bones.append(bone_collection)
            cloud = axis.scatter(
                [], [], [], s=marker_size, c=cloud_colors[panel_index],
                alpha=0.95, linewidths=0.0, depthshade=False,
            )
            cloud_artists.append(cloud)
            radar_artist = axis.scatter(
                [radar[0]], [radar[1]], [radar[2]], marker="*", s=78,
                c="#171a1e", edgecolors="white", linewidths=0.5, depthshade=False,
            )
            radar_artists.append(radar_artist)
            axis.set_xlim(float(bounds_min[0]), float(bounds_max[0]))
            axis.set_ylim(float(bounds_min[1]), float(bounds_max[1]))
            axis.set_zlim(float(bounds_min[2]), float(bounds_max[2]))
            axis.set_box_aspect(box_aspect)
            axis.set_xlabel("World X (m)", labelpad=4, fontsize=9)
            axis.set_ylabel("World Y (m)", labelpad=4, fontsize=9)
            axis.set_zlabel("World Z (m)", labelpad=4, fontsize=9)
            axis.tick_params(labelsize=8, pad=0)
            axis.grid(True, alpha=0.18, linewidth=0.5)
            axis.set_title("", pad=10, fontsize=11)

        header = figure.suptitle("", y=0.965, fontsize=13)
        point_legend = 'dark gray / blue' if n_samples == 1 else 'dark gray / blue / orange'
        legend = f"Radar points: {point_legend}    |    SMPL: translucent gray surface and joints    |    Radar: star"
        if radial_velocity:
            match_label = 'unrestricted nearest vertex' if velocity_radius is None else f'{velocity_radius:g} m match radius'
            legend = f"Gray points: velocity unavailable ({match_label})    |    SMPL: translucent surface and joints    |    Radar: star"
            if gt_csv_velocity is not None:
                legend = (f"GT CSV assumed m/s and positive {gt_csv_sign} before conversion"
                          f"    |    Generated: SMPL estimate ({match_label})    |    Gray: velocity unavailable")
            if predicted_velocity_toward_mps is not None:
                legend = (f'Learned V on GT XYZ: pointwise comparison    |    '
                          f'Learned V on generated XYZ: distribution comparison'
                          f'    |    Shared m/s color scale; {near_zero_label} near zero, '
                          f'red toward, blue away')
                if velocity_comparison_note is not None:
                    legend = velocity_comparison_note
            velocity_colormap = LinearSegmentedColormap.from_list(
                palette_name, palette_colors, N=257)
            velocity_colors = ScalarMappable(Normalize(-velocity_limit, velocity_limit),
                                             velocity_colormap.with_extremes(bad='#9ba3af'))
            bar = figure.colorbar(velocity_colors, cax=figure.add_axes([0.27, 0.062, 0.46, 0.018]),
                                  orientation="horizontal", extend="both")
            bar.ax.tick_params(labelsize=8)
            bar.set_label(f"Radial velocity (m/s)    |    Blue: away    "
                          f"{near_zero_label.capitalize()}: near zero    Red: toward    "
                          f"Gray: unavailable", fontsize=8)
        figure.text(
            0.5, 0.885,
            legend,
            ha="center", va="center", fontsize=9, color="#343a40",
        )

        def draw_frame(frame_number: int) -> np.ndarray:
            gt_start = int(validated["gt_offsets"][frame_number])
            gt_end = int(validated["gt_offsets"][frame_number + 1])
            generated_offsets = validated["generated_offsets"]
            slices = [slice(int(generated_offsets[frame_number*n_samples+s]),
                            int(generated_offsets[frame_number*n_samples+s+1]))
                      for s in range(n_samples)]
            clouds = [validated['gt_points'][gt_start:gt_end]] + [
                validated['generated_points'][s] for s in slices]
            frame_vertices = validated["vertices"][frame_number]
            frame_mesh = frame_vertices[validated["faces"]]
            frame_bones = validated["joints"][frame_number][_BONE_EDGES]
            for mesh, bone in zip(meshes, bones):
                mesh.set_verts(frame_mesh)
                bone.set_segments(frame_bones)
            counts = [len(cloud) for cloud in clouds]
            generated_labels = validated["metadata"]["generated_labels"]
            panel_labels = [f"GT | N = {counts[0]}"] + [
                f"{label} | N = {count}" for label, count in zip(generated_labels, counts[1:])]
            if radial_velocity:
                velocities = [gt_velocity[gt_start:gt_end]] + [generated_velocity[s] for s in slices]
                sources = ("CSV V" if gt_csv_velocity is not None else "SMPL V", "SMPL V", "SMPL V")
                if velocity_sources is not None:
                    sources = velocity_sources
            for panel_index, (axis, cloud, label) in enumerate(zip(axes, clouds, panel_labels)):
                _update_scatter(cloud_artists[panel_index], cloud)
                if radial_velocity:
                    cloud_artists[panel_index].set_facecolors(velocity_colors.to_rgba(velocities[panel_index]))
                    label += f" | {sources[panel_index]}"
                axis.set_title(label, pad=10, fontsize=11)

            timestamp = float(timestamps[frame_number])
            elapsed = timestamp - float(timestamps[0])
            frame_index = int(validated["frame_indices"][frame_number])
            header.set_text(
                f"{validated['metadata']['sequence']}  |  frame {frame_index}  |  elapsed {elapsed:.3f} s"
                + (f'  |  {frame_annotations[frame_number]}' if frame_annotations is not None else '')
            )
            if bool(rotate_camera) and len(timestamps) > 1:
                progress = elapsed / float(timestamps[-1] - timestamps[0])
                camera_azimuth = azimuth + 360.0 * progress
            else:
                camera_azimuth = azimuth
            for axis in axes:
                axis.view_init(elev=elevation, azim=camera_azimuth)

            figure.canvas.draw()
            rgba = np.asarray(figure.canvas.buffer_rgba())
            rgb = np.ascontiguousarray(rgba[:, :, :3])
            if rgb.shape != (height, width, 3):
                raise RuntimeError(
                    f"Matplotlib rendered {rgb.shape[1]}x{rgb.shape[0]} pixels; "
                    f"requested {width}x{height}"
                )
            return rgb

        first_frame = draw_frame(0)
        Image.fromarray(first_frame, mode="RGB").save(temporary_preview, format="PNG")

        command = [
            encoder_path,
            "-hide_banner",
            "-loglevel", "error",
            "-nostdin",
            "-y",
            "-f", "rawvideo",
            "-pixel_format", "rgb24",
            "-video_size", f"{width}x{height}",
            "-framerate", f"{frame_rate:.12g}",
            "-i", "pipe:0",
            "-an",
            "-frames:v", str(len(timestamps)),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-f", "mp4",
            str(temporary_video),
        ]
        error_log = tempfile.TemporaryFile(mode="w+b")
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=error_log,
            shell=False,
        )
        assert process.stdin is not None
        try:
            process.stdin.write(first_frame.tobytes())
            for frame_number in tqdm(range(1, len(timestamps)),initial=1,total=len(timestamps),
                                     desc='Render synchronized 3D views',unit='frame',
                                     position=progress_position,dynamic_ncols=True):
                rgb_frame = draw_frame(frame_number)
                process.stdin.write(rgb_frame.tobytes())
            process.stdin.close()
        except (BrokenPipeError, OSError) as exc:
            _stop_encoder(process)
            details = _stderr_message(error_log)
            raise RuntimeError(f"FFmpeg stopped while receiving frames: {details}") from exc

        return_code = process.wait()
        if return_code != 0:
            details = _stderr_message(error_log)
            raise RuntimeError(f"FFmpeg video encoding failed with exit code {return_code}: {details}")
        if not temporary_video.is_file() or temporary_video.stat().st_size == 0:
            raise RuntimeError("FFmpeg reported success but did not produce an MP4 file")
        if not temporary_preview.is_file() or temporary_preview.stat().st_size == 0:
            raise RuntimeError("The first-frame preview was not written")

        os.replace(temporary_video, output_path)
        published_paths.append(output_path)
        reserved_paths.remove(output_path)
        os.replace(temporary_preview, preview_path)
        published_paths.append(preview_path)
        reserved_paths.remove(preview_path)

        bounds = {
            "min_m": validated["world_bounds_min"].tolist(),
            "max_m": validated["world_bounds_max"].tolist(),
            "view_min_m": validated["view_bounds_min"].tolist(),
            "view_max_m": validated["view_bounds_max"].tolist(),
        }
        return {
            "output": str(output_path),
            "preview": str(preview_path),
            "encoder": encoder_path,
            "sequence": validated["metadata"]["sequence"],
            "checkpoint_step": validated["metadata"]["checkpoint_step"],
            "seed": validated["metadata"]["seed"],
            "n_samples": validated["metadata"]["n_samples"],
            "radar_position_m": radar.tolist(),
            "coordinate_space": "absolute world coordinates in meters; z-up",
            "panels": ["GT", *validated["metadata"]["generated_labels"]],
            "fps": frame_rate,
            "fps_source": "explicit" if fps is not None else "median timestamp interval",
            "frame_count": len(timestamps),
            "frame_indices": validated["frame_indices"].tolist(),
            "timestamps_s": timestamps.tolist(),
            "rotate_camera": bool(rotate_camera),
            "camera_elevation_deg": elevation,
            "camera_azimuth_start_deg": azimuth,
            "world_bounds_m": bounds,
            "width": width,
            "height": height,
            "video_codec": "H.264 (libx264), yuv420p",
            **({"radial_velocity_coloring": {
                "gt": "CSV V, assumed m/s and converted to positive toward radar" if gt_csv_velocity is not None else "SMPL geometric estimate",
                "generated": "learned prediction, positive toward radar, m/s" if predicted_velocity_toward_mps is not None else "SMPL geometric estimate, positive toward radar, m/s",
                "shared_color_limit_mps": velocity_limit,
                "palette": palette_name,
                "near_zero_color": near_zero_color,
                "missing_color": "#9ba3af",
                "nearest_vertex_radius_m": None if predicted_velocity_toward_mps is not None else velocity_radius,
                "velocity_sources": list(velocity_sources) if velocity_sources else None,
                "gt_csv_assumed_positive_direction": gt_csv_sign if gt_csv_velocity is not None else None,
            }} if radial_velocity else {}),
        }
    except Exception:
        _stop_encoder(process)
        for path in published_paths:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        for path in reserved_paths:
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        raise
    finally:
        if figure is not None:
            plt.close(figure)
        if error_log is not None:
            error_log.close()
        for path in (temporary_video, temporary_preview):
            if path is not None:
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
