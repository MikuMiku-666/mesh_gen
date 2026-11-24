#!/usr/bin/env python3
"""Render GT vs synthetic radar points with the posed SMPL body.

The canvas (panels, grids, axes, legend, colorbar, 3D camera) is built once as
a static template.  The SMPL body, GT and synthetic clouds move; the layout and
world limits are fixed for the whole sequence.  Frames are rendered in parallel
processes and assembled into an MP4 with the bundled imageio-ffmpeg.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from matplotlib import colormaps
from matplotlib.colors import Normalize

BG = (255, 255, 255)
GRID = (228, 228, 228)
AXIS = (35, 35, 35)
GT_RING = (15, 15, 15)
RADAR = (200, 40, 40)
SMPL_DOT = (165, 165, 165)
SMPL_BONE = (80, 80, 80)
V_RANGE = 3.0

SMPL_PARENT = np.asarray(
    [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21],
    dtype=np.int64,
)

_TPL: Image.Image | None = None
_LAYOUT: dict | None = None
_FACES: np.ndarray | None = None
_FONT = None
_FONT_MONO = None


def load_clouds(path: Path) -> dict[Decimal, np.ndarray]:
    out: dict[Decimal, np.ndarray] = {}
    with path.open(encoding="utf-8-sig", buffering=1024 * 1024) as stream:
        for line in stream:
            fields = [x for x in line.strip().split(",") if x.strip()]
            if not fields:
                continue
            values = np.asarray([float(x) for x in fields], dtype=np.float64)
            n = (len(values) - 1) // 4
            out[Decimal(fields[0])] = (
                values[1:1 + 4 * n].reshape(4, n).T.astype(np.float32)
                if n else np.empty((0, 4), np.float32)
            )
    return out


def read_frames(sim_dir: Path) -> list[dict]:
    rows = [json.loads(line) for line in (sim_dir / "frames.jsonl").open(encoding="utf-8") if line.strip()]
    rows.sort(key=lambda r: int(r["frame"]))
    return rows


def project(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y, z = points[:, 0], points[:, 1], points[:, 2] - 1.1
    yaw, pitch = math.radians(35.0), math.radians(18.0)
    x1 = math.cos(yaw) * x + math.sin(yaw) * y
    y1 = -math.sin(yaw) * x + math.cos(yaw) * y
    sx = x1
    sy = z * math.cos(pitch) + y1 * math.sin(pitch)
    return np.column_stack((sx, sy)), y1


def to_px(points, box, limits):
    x0, y0, x1, y1 = box
    u = (points[:, 0] - limits[0][0]) / (limits[0][1] - limits[0][0])
    v = (points[:, 1] - limits[1][0]) / (limits[1][1] - limits[1][0])
    px = x0 + 6 + u * (x1 - x0 - 12)
    py = y1 - 6 - v * (y1 - y0 - 24)
    return np.column_stack((px, py))


def layout_boxes(width: int, height: int, header: int, footer: int):
    left, right, gap = 20, width - 20, 14
    top, bottom = header + 10, height - footer - 10
    w3 = int((right - left - gap) * 0.46)
    box3d = (left, top, left + w3, bottom)
    rx0, rx1 = left + w3 + gap, right
    ph = (bottom - top - 2 * gap) // 3
    views = [
        ("Top  X-Y", (rx0, top, rx1, top + ph), (0, 1)),
        ("Front  X-Z", (rx0, top + ph + gap, rx1, top + 2 * ph + gap), (0, 2)),
        ("Side  Y-Z", (rx0, top + 2 * (ph + gap), rx1, bottom), (1, 2)),
    ]
    return views, box3d


def fixed_limits(verts_list, gt_list, radar):
    pts = [p for p in list(verts_list) if len(p)] + [g[:, :3] for g in gt_list if len(g)] + [radar[None, :]]
    allp = np.concatenate(pts, axis=0)
    lo = np.percentile(allp, 0.2, axis=0)
    hi = np.percentile(allp, 99.8, axis=0)
    margin = 0.06 * (hi - lo) + 0.03
    xlim = (float(lo[0] - margin[0]), float(hi[0] + margin[0]))
    ylim = (float(lo[1] - margin[1]), float(hi[1] + margin[1]))
    zlim = (0.0, float(max(hi[2] + margin[2], radar[2] + 0.05)))
    proj, _ = project(allp)
    plo = np.percentile(proj, 0.2, axis=0)
    phi = np.percentile(proj, 99.8, axis=0)
    pm = 0.06 * (phi - plo) + 0.03
    lim3 = ((float(plo[0] - pm[0]), float(phi[0] + pm[0])),
            (float(plo[1] - pm[1]), float(phi[1] + pm[1])))
    return (xlim, ylim, zlim), lim3


def draw_grid(draw, box, title, font, limits):
    x0, y0, x1, y1 = box
    draw.rectangle(box, outline=AXIS, width=1)
    draw.text((x0 + 8, y0 + 4), title, fill=AXIS, font=font)
    for i in range(6):
        f = i / 5
        px = x0 + f * (x1 - x0)
        py = y0 + f * (y1 - y0)
        draw.line([(px, y0), (px, y1)], fill=GRID, width=1)
        draw.line([(x0, py), (x1, py)], fill=GRID, width=1)
    draw.text((x0 + 8, y1 - 18), f"{limits[0][0]:.1f}", fill=AXIS, font=font)
    draw.text((x1 - 40, y1 - 18), f"{limits[0][1]:.1f}", fill=AXIS, font=font)


def build_template(width, height, header, footer, title, views, box3d, lim3, count_box, path):
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 13)
        font_big = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 16)
    except OSError:
        font = font_big = ImageFont.load_default()
    draw.text((20, 10), title, fill=AXIS, font=font_big)
    for name, box, axes in views:
        draw_grid(draw, box, name, font, _LAYOUT["limits"][axes])
    draw_grid(draw, box3d, "SMPL body + clouds  (oblique 3D)", font, lim3)
    # fixed ground grid in 3D
    for gx in np.linspace(-1.0, 1.0, 5):
        pts = np.column_stack((np.full(9, gx), np.linspace(-1.0, 1.0, 9), np.zeros(9)))
        draw.line([tuple(p) for p in to_px(project(pts)[0], box3d, lim3)], fill=GRID, width=1)
    for gy in np.linspace(-1.0, 1.0, 5):
        pts = np.column_stack((np.linspace(-1.0, 1.0, 9), np.full(9, gy), np.zeros(9)))
        draw.line([tuple(p) for p in to_px(project(pts)[0], box3d, lim3)], fill=GRID, width=1)
    draw.text((20, height - footer + 8),
              "gray = SMPL body; dark lines = skeleton; black rings = GT; colored dots = synthetic (blue negative V, red positive V)",
              fill=AXIS, font=font)
    cmap = colormaps["coolwarm"]
    cb_x0, cb_x1 = width - 240, width - 40
    cb_y0, cb_y1 = height - footer + 10, height - footer + 26
    for i in range(cb_x1 - cb_x0):
        c = cmap(i / max(1, cb_x1 - cb_x0 - 1))
        draw.line([(cb_x0 + i, cb_y0), (cb_x0 + i, cb_y1)],
                  fill=(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255)), width=1)
    draw.text((cb_x0 - 26, cb_y0 - 2), f"-{V_RANGE:.0f}", fill=AXIS, font=font)
    draw.text((cb_x1 + 4, cb_y0 - 2), f"+{V_RANGE:.0f}", fill=AXIS, font=font)
    draw.rectangle(count_box, fill=BG)
    image.save(path)


def init_worker(template_path: str, layout: dict, faces: np.ndarray | None):
    global _TPL, _LAYOUT, _FACES, _FONT, _FONT_MONO
    _TPL = Image.open(template_path).convert("RGB")
    _LAYOUT = layout
    _FACES = faces
    try:
        _FONT = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 13)
        _FONT_MONO = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 13)
    except OSError:
        _FONT = _FONT_MONO = ImageFont.load_default()


def draw_smpl_3d(image, verts, joints, box, lim3):
    if verts is None or _FACES is None or not len(verts):
        return image
    p2, depth = project(verts)
    px = to_px(p2, box, lim3)
    v0 = verts[_FACES[:, 0]]
    n = np.cross(verts[_FACES[:, 1]] - v0, verts[_FACES[:, 2]] - v0)
    norm = np.linalg.norm(n, axis=1)
    n = n / np.maximum(norm, 1e-9)[:, None]
    light = np.asarray([0.3, -0.5, 0.8])
    light = light / np.linalg.norm(light)
    shade = 0.55 + 0.45 * np.clip(n @ light, 0, 1)
    order = np.argsort(depth[_FACES].mean(axis=1))
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = box
    for i in order:
        poly = px[_FACES[i]]
        if poly[:, 0].max() < x0 or poly[:, 0].min() > x1 or poly[:, 1].max() < y0 or poly[:, 1].min() > y1:
            continue
        g = int(175 + 55 * shade[i])
        draw.polygon([tuple(p) for p in poly], fill=(g, g, g))
    if joints is not None and len(joints):
        pj, _ = project(joints)
        q = to_px(pj, box, lim3)
        for j in range(1, len(SMPL_PARENT)):
            p = SMPL_PARENT[j]
            if p >= 0:
                draw.line([tuple(q[j]), tuple(q[p])], fill=SMPL_BONE, width=2)
        for x, y in q:
            draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=SMPL_BONE)
    return image


def face_shading(verts):
    v0 = verts[_FACES[:, 0]]
    n = np.cross(verts[_FACES[:, 1]] - v0, verts[_FACES[:, 2]] - v0)
    n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    light = np.asarray([0.3, -0.5, 0.8])
    light = light / np.linalg.norm(light)
    return 0.55 + 0.45 * np.clip(n @ light, 0, 1)


def draw_smpl_2d(image, verts, joints, box, axes, limits):
    if verts is None or _FACES is None or not len(verts):
        return image
    px = to_px(verts[:, axes], box, limits)
    depth_axis = {(0, 1): 2, (0, 2): 1, (1, 2): 0}[tuple(axes)]
    depth = verts[:, depth_axis]
    shade = face_shading(verts)
    order = np.argsort(depth[_FACES].mean(axis=1))
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = box
    for i in order:
        poly = px[_FACES[i]]
        if poly[:, 0].max() < x0 or poly[:, 0].min() > x1 or poly[:, 1].max() < y0 or poly[:, 1].min() > y1:
            continue
        g = int(180 + 55 * shade[i])
        draw.polygon([tuple(p) for p in poly], fill=(g, g, g))
    if joints is not None and len(joints):
        q = to_px(joints[:, axes], box, limits)
        for j in range(1, len(SMPL_PARENT)):
            p = SMPL_PARENT[j]
            if p >= 0:
                draw.line([tuple(q[j]), tuple(q[p])], fill=SMPL_BONE, width=2)
        for x, y in q:
            draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=SMPL_BONE)
    return image


def draw_points(image, gt, sim, box, axes, limits, lim3=None):
    cmap = colormaps["coolwarm"]
    norm = Normalize(-V_RANGE, V_RANGE)
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    if len(sim):
        pts = project(sim[:, :3])[0] if lim3 is not None else sim[:, axes]
        px = to_px(pts, box, lim3 if lim3 is not None else limits)
        colors = cmap(norm(np.clip(sim[:, 3], -V_RANGE, V_RANGE)))
        for (x, y), c in zip(px, colors):
            if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
                od.ellipse([x - 2.8, y - 2.8, x + 2.8, y + 2.8],
                           fill=(int(c[0] * 255), int(c[1] * 255), int(c[2] * 255), 205))
    image = Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(image)
    if len(gt):
        pts = project(gt[:, :3])[0] if lim3 is not None else gt[:, axes]
        px = to_px(pts, box, lim3 if lim3 is not None else limits)
        for x, y in px:
            if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
                draw.ellipse([x - 3.8, y - 3.8, x + 3.8, y + 3.8], outline=GT_RING, width=2)
    return image


def render_frame(task):
    frame_idx, timestamp, gt, sim, verts, joints, out_path = task
    image = _TPL.copy()
    draw = ImageDraw.Draw(image)
    count_box = _LAYOUT["count_box"]
    draw.rectangle(count_box, fill=BG)
    ratio = len(sim) / max(1, len(gt))
    draw.text((count_box[0], count_box[1] + 2),
              f"frame {frame_idx:04d}   t={float(timestamp):.3f}   "
              f"GT {len(gt):4d}   sim {len(sim):4d}   ratio {ratio:5.2f}",
              fill=AXIS, font=_FONT_MONO)
    for name, box, axes in _LAYOUT["views"]:
        limits = _LAYOUT["limits"][axes]
        image = draw_smpl_2d(image, verts, joints, box, axes, limits)
        image = draw_points(image, gt, sim, box, axes, limits)
    box = _LAYOUT["box3d"]
    image = draw_smpl_3d(image, verts, joints, box, _LAYOUT["lim3"])
    image = draw_points(image, gt, sim, box, None, None, _LAYOUT["lim3"])
    radar2 = to_px(project(_LAYOUT["radar"][None, :])[0], box, _LAYOUT["lim3"])[0]
    draw = ImageDraw.Draw(image)
    if box[0] <= radar2[0] <= box[2] and box[1] <= radar2[1] <= box[3]:
        draw.polygon([tuple(radar2 + np.array([0, -7])), tuple(radar2 + np.array([-6, 5])),
                      tuple(radar2 + np.array([6, 5]))], fill=RADAR)
    image.save(out_path)
    return str(out_path)


def contact_sheet(paths, out_path, cols=3, thumb_w=460):
    ims = [Image.open(p).convert("RGB") for p in paths]
    thumbs = []
    for im in ims:
        h = int(im.height * thumb_w / im.width)
        thumbs.append(im.resize((thumb_w, h), Image.LANCZOS))
    th = thumbs[0].height
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * thumb_w, rows * th), BG)
    for i, im in enumerate(thumbs):
        sheet.paste(im, ((i % cols) * thumb_w, (i // cols) * th))
    sheet.save(out_path)


def load_smpl_meshes(smpl_json: Path, model: Path, frame_indices: list[int], cache: Path | None):
    if cache is not None and cache.is_file():
        data = np.load(cache)
        stored = data["frames"].astype(int).tolist()
        if stored == frame_indices:
            verts = {f: data[f"v{f}"] for f in frame_indices}
            joints = {f: data[f"j{f}"] for f in frame_indices}
            return verts, joints, data["faces"].astype(np.int32)
    from radar_diffusion.geometry import SMPLGeometry
    payload = json.loads(smpl_json.read_text(encoding="utf-8-sig"))
    by_idx = {int(fr["frame_index"]): fr for fr in payload["frames"]}
    geom = SMPLGeometry(str(model), surface_points=1)
    verts, joints = {}, {}
    for fi in frame_indices:
        fr = by_idx.get(fi)
        if fr is None or not fr["persons"]:
            verts[fi] = np.zeros((0, 3), np.float32)
            joints[fi] = np.zeros((0, 3), np.float32)
            continue
        out = geom.world_mesh(fr["persons"][0])
        verts[fi] = out["vertices"].astype(np.float32)
        joints[fi] = out["joints"].astype(np.float32)
    faces = geom.faces.astype(np.int32)
    if cache is not None:
        arrays = {"frames": np.asarray(frame_indices, dtype=np.int32), "faces": faces}
        for fi in frame_indices:
            arrays[f"v{fi}"] = verts[fi]
            arrays[f"j{fi}"] = joints[fi]
        np.savez_compressed(cache, **arrays)
    return verts, joints, faces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-dir", type=Path, required=True)
    parser.add_argument("--reference-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--smpl-json", type=Path)
    parser.add_argument("--smpl-model", type=Path)
    parser.add_argument("--smpl-cache", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--width", type=int, default=1400)
    parser.add_argument("--height", type=int, default=1000)
    parser.add_argument("--title", default=None)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame_dir = args.output_dir / "frames"
    frame_dir.mkdir(exist_ok=True)
    header, footer = 62, 40
    frames = read_frames(args.sim_dir)
    if args.limit is not None:
        frames = frames[:args.limit]
    ref = load_clouds(args.reference_csv)
    sim = load_clouds(args.sim_dir / "points.csv")

    frame_indices = [int(r["frame"]) for r in frames]
    gt_list = [ref.get(Decimal(str(r["timestamp"])), np.empty((0, 4), np.float32)) for r in frames]
    smpl_verts = smpl_joints = None
    faces = None
    if args.smpl_json is not None:
        if args.smpl_model is None:
            raise SystemExit("--smpl-json requires --smpl-model")
        smpl_verts, smpl_joints, faces = load_smpl_meshes(
            args.smpl_json, args.smpl_model, frame_indices, args.smpl_cache)
    radar = np.asarray([0.0, 0.0, 2.404])
    verts_for_limits = [smpl_verts[f] for f in frame_indices] if smpl_verts else []
    (xlim, ylim, zlim), lim3 = fixed_limits(verts_for_limits, gt_list, radar)
    views, box3d = layout_boxes(args.width, args.height, header, footer)
    limits = {(0, 1): (xlim, ylim), (0, 2): (xlim, zlim), (1, 2): (ylim, zlim)}
    count_box = (20, 32, 900, 60)
    title = args.title or f"{args.sim_dir.name}   SMPL + GT + synthetic"
    template_path = args.output_dir / "template.png"
    global _LAYOUT
    _LAYOUT = {"views": views, "box3d": box3d, "limits": limits, "lim3": lim3,
               "radar": radar, "count_box": count_box}
    build_template(args.width, args.height, header, footer, title, views, box3d, lim3,
                   count_box, template_path)

    tasks = []
    for rec, gt in zip(frames, gt_list):
        fi = int(rec["frame"])
        key = Decimal(str(rec["timestamp"]))
        tasks.append((fi, rec["timestamp"], gt, sim.get(key, np.empty((0, 4), np.float32)),
                      smpl_verts[fi] if smpl_verts else None,
                      smpl_joints[fi] if smpl_joints else None,
                      str(frame_dir / f"{fi:06d}.png")))
    print(f"rendering {len(tasks)} frames with {args.workers} workers (static template, SMPL={smpl_verts is not None})")
    paths = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(str(template_path), _LAYOUT, faces)) as pool:
        for i, p in enumerate(pool.map(render_frame, tasks, chunksize=2), 1):
            paths.append(p)
            if i % 25 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}")
    paths.sort()

    mp4 = args.output_dir / "comparison.mp4"
    try:
        import imageio.v2 as imageio
        writer = imageio.get_writer(mp4, fps=args.fps, codec="libx264", quality=8,
                                    pixelformat="yuv420p", macro_block_size=None)
        for p in paths:
            writer.append_data(np.asarray(Image.open(p).convert("RGB")))
        writer.close()
        print("wrote", mp4)
    except Exception as exc:
        gif = args.output_dir / "comparison.gif"
        ims = [Image.open(p).convert("RGB") for p in paths]
        ims[0].save(gif, save_all=True, append_images=ims[1:], duration=int(1000 / args.fps), loop=0)
        print(f"mp4 failed ({exc}); wrote {gif}")

    picks = [paths[i] for i in np.linspace(0, len(paths) - 1, min(12, len(paths))).astype(int)]
    contact_sheet(picks, args.output_dir / "contact_sheet.png")
    print("wrote", args.output_dir / "contact_sheet.png")


if __name__ == "__main__":
    main()