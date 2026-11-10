"""SMPL mesh and radar-view geometry features.

The SMPL pickle is expected to be a trusted local asset.  EasyMocap's
historical neutral model stores ``shapedirs`` as a chumpy object; the tiny
unpickling adapter below extracts its stored NumPy array without requiring
chumpy to be installed.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

GEOMETRY_VERSION = "single_person_single_radar_smpl_geometry_v2"
JOINT_FEATURE_DIM = 17
SURFACE_FEATURE_DIM = 18
SURFACE_VELOCITY_FEATURE_DIM = 22
SURFACE_VELOCITY_VERSION = "single_person_single_radar_smpl_geometry_v2_surface_velocity_v1"
JOINT_COUNT = 24
SHAPE_COUNT = 10
PROJECTED_GEOMETRY_FILE = 'projected_geometry.npy'
MMBODY_PROJECTED_FEATURE_VERSION = 'mmbody_smplx_parameters_6d_projected_geometry_v1'


class _LegacyChumpyArray:
    """Minimal pickle compatibility for the Ch class used by old SMPL pkls."""

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        elif isinstance(state, tuple) and len(state) == 2 and isinstance(state[1], dict):
            self.__dict__.update(state[1])
        else:
            self.state = state

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        for name in ("x", "_x", "r"):
            if name in self.__dict__:
                result = np.asarray(self.__dict__[name], dtype=dtype)
                return result.copy() if copy else result
        raise TypeError("legacy chumpy value has no stored array payload")


class _TrustedSMPLUnpickler(pickle.Unpickler):
    """Load EasyMocap SMPL assets while replacing only legacy Ch objects."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "chumpy.ch" and name == "Ch":
            return _LegacyChumpyArray
        return super().find_class(module, name)


def _as_dense(value: Any, dtype: Any = np.float32) -> np.ndarray:
    if hasattr(value, "toarray"):
        value = value.toarray()
    return np.asarray(value, dtype=dtype)


def _axis_angle_to_matrix(vector: np.ndarray) -> np.ndarray:
    """Rodrigues map for a single axis-angle vector, stable at zero."""
    vector = np.asarray(vector, dtype=np.float64).reshape(3)
    theta2 = float(np.dot(vector, vector))
    x, y, z = vector
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    if theta2 < 1e-12:
        # Taylor expansions avoid losing the small-angle contribution.
        return np.eye(3) + skew + 0.5 * (skew @ skew)
    theta = np.sqrt(theta2)
    return np.eye(3) + (np.sin(theta) / theta) * skew + ((1.0 - np.cos(theta)) / theta2) * (skew @ skew)


def _unit(vector: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.linalg.norm(vector, axis=-1, keepdims=True)
    result = np.divide(vector, lengths, out=np.zeros_like(vector), where=lengths > 1e-8)
    return result, lengths[..., 0]


def _vector3(value: Any, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.shape != (3,) or not np.isfinite(array).all():
        raise ValueError(f"{name} must contain three finite values")
    return array


def _digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_projected_geometry(smpl_path, document, asset_sha256=None):
    info = document.get('projected_geometry')
    if document.get('feature_version') != MMBODY_PROJECTED_FEATURE_VERSION:
        if info is not None:
            raise ValueError(f'{smpl_path}: projected geometry requires its own feature version')
        return None
    if info is None or (asset_sha256 is not None and info['asset_sha256'] != asset_sha256):
        raise ValueError(f'{smpl_path}: missing projected geometry or mismatched SMPL asset')
    path = smpl_path.with_name(PROJECTED_GEOMETRY_FILE)
    if _digest_file(path) != info['sha256']:
        raise ValueError(f'{path}: projected geometry changed')
    array = np.load(path, mmap_mode='r', allow_pickle=False)
    if (array.dtype != np.float32 or array.ndim != 3 or array.shape[2] != 3
            or array.shape[0] != len(document['frames'])):
        raise ValueError(f'{path}: invalid projected geometry array')
    return array


def _load_asset(path: Path) -> dict[str, np.ndarray]:
    with path.open("rb") as stream:
        raw = _TrustedSMPLUnpickler(stream, encoding="latin1").load()

    required = ("f", "J_regressor", "kintree_table", "v_template", "shapedirs", "posedirs", "weights")
    missing = [key for key in required if key not in raw]
    if missing:
        raise ValueError(f"SMPL asset is missing required entries: {missing}")

    vertices = _as_dense(raw["v_template"])
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("SMPL v_template must have shape [V, 3]")
    vertex_count = vertices.shape[0]

    shape_dirs = _as_dense(raw["shapedirs"])
    if shape_dirs.ndim != 3 or shape_dirs.shape[:2] != vertices.shape or shape_dirs.shape[2] < SHAPE_COUNT:
        raise ValueError("SMPL shapedirs must have shape [V, 3, >=10]")

    pose_dirs = _as_dense(raw["posedirs"])
    if pose_dirs.ndim == 2 and pose_dirs.shape[0] == vertex_count * 3:
        pose_dirs = pose_dirs.reshape(vertex_count, 3, -1)
    if pose_dirs.ndim != 3 or pose_dirs.shape[:2] != vertices.shape or pose_dirs.shape[2] < (JOINT_COUNT - 1) * 9:
        raise ValueError("SMPL posedirs must have shape [V, 3, >=207]")

    regressor = _as_dense(raw["J_regressor"])
    weights = _as_dense(raw["weights"])
    faces = np.asarray(raw["f"], dtype=np.int64)
    tree = np.asarray(raw["kintree_table"], dtype=np.int64)
    if regressor.shape != (JOINT_COUNT, vertex_count):
        raise ValueError(f"SMPL J_regressor must have shape [24, {vertex_count}]")
    if weights.shape != (vertex_count, JOINT_COUNT):
        raise ValueError(f"SMPL weights must have shape [{vertex_count}, 24]")
    if tree.shape != (2, JOINT_COUNT):
        raise ValueError("SMPL kintree_table must have shape [2, 24]")
    if faces.ndim != 2 or faces.shape[1] != 3 or faces.size == 0:
        raise ValueError("SMPL faces must have shape [F, 3]")
    if faces.min() < 0 or faces.max() >= vertex_count:
        raise ValueError("SMPL face index is outside the vertex array")

    parents = tree[0].copy()
    parents[0] = -1
    for joint in range(1, JOINT_COUNT):
        if parents[joint] < 0 or parents[joint] >= joint:
            raise ValueError("SMPL parents must precede their children in kinematic order")

    return {
        "v_template": vertices,
        "shapedirs": shape_dirs[:, :, :SHAPE_COUNT],
        "posedirs": pose_dirs[:, :, :((JOINT_COUNT - 1) * 9)],
        "J_regressor": regressor,
        "weights": weights,
        "faces": faces,
        "parents": parents,
    }


def _spread_face_indices(vertices: np.ndarray, faces: np.ndarray, count: int) -> np.ndarray:
    """Deterministic farthest-point sampling over neutral face centroids."""
    if count < 1 or count > len(faces):
        raise ValueError(f"surface_points must be in [1, {len(faces)}]")
    centroids = vertices[faces].mean(axis=1)
    center = centroids.mean(axis=0)
    first = int(np.argmin(np.sum((centroids - center) ** 2, axis=1)))
    selected = np.empty(count, dtype=np.int64)
    selected[0] = first
    min_distance2 = np.sum((centroids - centroids[first]) ** 2, axis=1)
    min_distance2[first] = -1.0
    for index in range(1, count):
        chosen = int(np.argmax(min_distance2))
        selected[index] = chosen
        distance2 = np.sum((centroids - centroids[chosen]) ** 2, axis=1)
        min_distance2 = np.minimum(min_distance2, distance2)
        min_distance2[selected[:index + 1]] = -1.0
    return selected


class SMPLGeometry:
    """Encode true posed SMPL joints and surface views relative to one radar.

    Args:
        model_path: Path to a trusted SMPL neutral pickle, or its containing
            directory.  EasyMocap's directory convention ``SMPL_NEUTRAL.pkl``
            is supported.
        surface_points: Number of fixed, spread-out faces sampled per frame.
        surface_velocity: Append world velocity xyz and signed radial velocity
            (toward a fixed radar positive). Unknown temporal velocity is
            flagged separately; legacy 18D geometry remains the default.

    A frame can be an EasyMocap record with exactly one entry in ``persons``;
    a direct person record with ``poses``, ``Rh``, ``Th``, and ``shapes`` is
    also accepted.  A missing identity keeps valid per-frame geometry but
    disables temporal velocity at that frame and its adjacent transitions.
    """

    def __init__(self, model_path: str | os.PathLike[str], surface_points: int = 48,
                 surface_velocity: bool = False) -> None:
        supplied_path = Path(model_path)
        if supplied_path.is_dir():
            supplied_path = supplied_path / "SMPL_NEUTRAL.pkl"
        if not supplied_path.is_file():
            raise FileNotFoundError(f"SMPL model not found: {supplied_path}")
        if surface_points < 1:
            raise ValueError("surface_points must be at least one")

        self.model_path = supplied_path
        self._asset = _load_asset(supplied_path)
        self.surface_points = int(surface_points)
        self.surface_velocity = bool(surface_velocity)
        self.surface_dim = SURFACE_VELOCITY_FEATURE_DIM if self.surface_velocity else SURFACE_FEATURE_DIM
        self.geometry_version = SURFACE_VELOCITY_VERSION if self.surface_velocity else GEOMETRY_VERSION
        self.face_indices = _spread_face_indices(
            self._asset["v_template"], self._asset["faces"], self.surface_points
        )
        self.metadata = {
            "geometry_version": self.geometry_version,
            "asset": supplied_path.name,
            "asset_sha256": _digest_file(supplied_path),
            "joint_count": JOINT_COUNT,
            "joint_feature_dim": JOINT_FEATURE_DIM,
            "surface_points": self.surface_points,
            "surface_feature_dim": self.surface_dim,
            "coordinates": {
                "units": "meters",
                "world_axes": "label world axes are used unchanged; the configured sensor is at z=2.1 and points along -z",
                "easy_mocap_world_transform": "world = Rodrigues(Rh) @ LBS(poses, shapes) + Th",
                "root_pose": "poses[0:3] remains in the LBS root joint; total body-root rotation is Rodrigues(Rh) @ Rodrigues(poses[0:3])",
                "local_xyz": "posed world point minus frame Th; SMPL pelvis retains its regressed offset from Th",
                "radar_direction": "unit world direction from radar toward the scene",
            },
            "lbs_protocol": "NumPy reproduction of EasyMocap SMPL body_model.py and lbs.py: first ten shape coefficients, 207 pose blend terms, 24-joint regressor and weights; the legacy zero-filled F.pad rest-joint vector yields adjusted skin translation global_joint - R_global @ J_rest",
            "surface_sampling": {
                "method": "deterministic farthest-point sampling over neutral SMPL face centroids",
                "face_indices": self.face_indices.tolist(),
                "positions_and_normals": "posed triangle centers and oriented triangle normals; no visibility or occlusion claim",
            },
            "feature_order": {
                "joint": ["local_xyz_m[3]", "joint_minus_sensor_m[3]", "radar_to_joint_unit[3]", "range_m", "off_axis_cosine", "radar_to_joint_unit_in_root_frame[3]", "world_joint_velocity_mps[3]"],
                "surface": ["local_xyz_m[3]", "world_normal[3]", "surface_to_sensor_unit[3]", "range_m", "signed_facing_cosine", "off_axis_cosine", "radar_to_surface_unit_in_root_frame[3]", "surface_minus_sensor_m[3]"],
            },
        }
        if self.surface_velocity:
            self.metadata['feature_order']['surface'] += [
                'world_surface_velocity_mps[3]', 'surface_radial_velocity_toward_radar_mps']
            self.metadata['surface_velocity'] = {
                'enabled': True,
                'difference': 'backward over adjacent valid geometry, equal known identity, consecutive frame_index when present, 0 < dt <= max_gap',
                'time_source': 'timestamps supplied by caller; cache uses radar timestamps under row-order pairing assumption',
                'radial_sign': 'positive toward fixed radar; dot(world velocity, surface_to_sensor_unit)',
                'validity': 'surface_velocity_valid per frame; false means unknown, not measured zero motion',
                'source': 'SMPL deformed triangle-center trajectory; no measured CSV V used',
            }

    @property
    def template_vertices(self) -> np.ndarray:
        """Neutral template vertices used to select the fixed face set."""
        return self._asset["v_template"]

    @property
    def faces(self) -> np.ndarray:
        """SMPL triangle indices corresponding to cached surface features."""
        return self._asset["faces"]

    @staticmethod
    def _parse_frame(frame: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int | None, int | None]:
        if not isinstance(frame, Mapping):
            raise ValueError("frame must be a mapping")
        if "persons" in frame:
            persons = frame["persons"]
            if not isinstance(persons, Sequence) or isinstance(persons, (str, bytes)) or len(persons) != 1:
                raise ValueError("frame must contain exactly one person")
            person = persons[0]
        else:
            person = frame
        if not isinstance(person, Mapping):
            raise ValueError("person label must be a mapping")

        poses = np.asarray(person["poses"], dtype=np.float64).reshape(-1)
        if poses.size != JOINT_COUNT * 3:
            raise ValueError("poses must contain 72 axis-angle values")
        poses = poses.reshape(JOINT_COUNT, 3)
        rh = _vector3(person["Rh"], "Rh")
        shapes = np.asarray(person["shapes"], dtype=np.float64).reshape(-1)
        if shapes.size != SHAPE_COUNT:
            raise ValueError("shapes must contain ten coefficients")
        th = _vector3(person["Th"], "Th")
        if not all(np.isfinite(array).all() for array in (poses, shapes)):
            raise ValueError("poses and shapes must be finite")

        identity: int | None = None
        raw_identity = person.get("id")
        if raw_identity is not None:
            numeric_identity = float(raw_identity)
            if not np.isfinite(numeric_identity) or numeric_identity != int(numeric_identity):
                raise ValueError("identity must be a finite integer")
            identity = int(numeric_identity)

        frame_index: int | None = None
        raw_frame_index = frame.get("frame_index")
        if raw_frame_index is not None:
            numeric_index = float(raw_frame_index)
            if not np.isfinite(numeric_index) or numeric_index != int(numeric_index):
                raise ValueError("frame_index must be a finite integer")
            frame_index = int(numeric_index)
        return poses, rh, shapes, th, identity, frame_index

    def _forward(
        self,
        poses: np.ndarray,
        rh: np.ndarray,
        shapes: np.ndarray,
        th: np.ndarray,
        vertex_indices: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        asset = self._asset
        template = asset["v_template"]
        shaped = template + np.einsum("vck,k->vc", asset["shapedirs"], shapes, optimize=True)
        rest_joints = asset["J_regressor"] @ shaped

        pose_rotations = np.stack([_axis_angle_to_matrix(value) for value in poses]).astype(np.float32)
        pose_feature = (pose_rotations[1:] - np.eye(3, dtype=np.float32)).reshape(-1)
        pose_offset = np.einsum("k,vck->vc", pose_feature, asset["posedirs"], optimize=True)
        posed = shaped + pose_offset

        transforms = np.zeros((JOINT_COUNT, 4, 4), dtype=np.float32)
        local_translation = rest_joints.copy()
        local_translation[1:] -= rest_joints[asset["parents"][1:]]
        for joint in range(JOINT_COUNT):
            local = np.eye(4, dtype=np.float32)
            local[:3, :3] = pose_rotations[joint]
            local[:3, 3] = local_translation[joint]
            parent = int(asset["parents"][joint])
            transforms[joint] = local if parent < 0 else transforms[parent] @ local

        joints_lbs = transforms[:, :3, 3].copy()
        skin_transforms = transforms.copy()
        rotated_rest_joints = np.einsum("jxy,jy->jx", transforms[:, :3, :3], rest_joints)
        # This matches EasyMocap's lbs.py exactly: F.pad(joints, [...]) uses
        # zero fill, so the homogeneous rest-joint vector is [J, 0], making
        # the adjusted translation global_joint - R_global @ J_rest.
        skin_transforms[:, :3, 3] = transforms[:, :3, 3] - rotated_rest_joints
        if vertex_indices is None:
            vertex_indices = np.arange(posed.shape[0], dtype=np.int64)
        else:
            vertex_indices = np.asarray(vertex_indices, dtype=np.int64).reshape(-1)
        selected_weights = asset["weights"][vertex_indices]
        vertex_transforms = np.einsum("vj,jab->vab", selected_weights, skin_transforms, optimize=True)
        vertices_lbs = (
            np.einsum("vab,vb->va", vertex_transforms[:, :3, :3], posed[vertex_indices], optimize=True)
            + vertex_transforms[:, :3, 3]
        )

        rh_rotation = _axis_angle_to_matrix(rh).astype(np.float32)
        vertices_world = vertices_lbs @ rh_rotation.T + th.astype(np.float32)
        joints_world = joints_lbs @ rh_rotation.T + th.astype(np.float32)
        body_root_rotation = rh_rotation @ pose_rotations[0]
        return vertices_world, joints_world, body_root_rotation

    def _posed_geometry(self, frame, poses, rh, shapes, th, projected, vertex_indices=None):
        if bool(frame.get('projected_geometry')) != (projected is not None):
            raise ValueError('Frame and projected geometry must be supplied together')
        if projected is None:
            return self._forward(poses, rh, shapes, th, vertex_indices=vertex_indices)
        vertex_count = len(self._asset['v_template'])
        if projected.shape != (vertex_count + JOINT_COUNT, 3) or not np.isfinite(projected).all():
            raise ValueError('Invalid posed vertices or joints for the SMPL topology')
        vertices, joints = projected[:vertex_count], projected[vertex_count:]
        if vertex_indices is not None:
            vertices = vertices[vertex_indices]
        root_rotation = _axis_angle_to_matrix(rh) @ _axis_angle_to_matrix(poses[0])
        return vertices, joints, root_rotation.astype(np.float32)

    def world_mesh(self, frame: Mapping[str, Any], *, projected_geometry=None) -> dict[str, np.ndarray]:
        """Return the full posed mesh in world meters, as used by cached geometry."""
        poses, rh, shapes, th, _, _ = self._parse_frame(frame)
        vertices, joints, _ = self._posed_geometry(frame, poses, rh, shapes, th, projected_geometry)
        return dict(vertices=vertices,joints=joints,faces=self._asset['faces'].copy())

    def encode(
        self,
        frames: Sequence[Mapping[str, Any]],
        timestamps: Sequence[float],
        radar_position: Sequence[float] = (0.0, 0.0, 2.1),
        radar_direction: Sequence[float] = (0.0, 0.0, -1.0),
        max_gap: float = 0.25,
        *,
        projected_geometry=None,
    ) -> dict[str, np.ndarray]:
        """Return per-frame joint and surface radar-view features.

        Invalid rows remain in place, with all-zero features and a false
        ``geometry_valid`` entry.  No body points are culled by facing or
        occlusion: signed cosines are continuous geometry features only.
        """
        frame_count = len(frames)
        if projected_geometry is not None and len(projected_geometry) != frame_count:
            raise ValueError('Projected geometry must have one entry per frame')
        times = np.asarray(timestamps, dtype=np.float64).reshape(-1)
        if times.shape != (frame_count,):
            raise ValueError("timestamps must have one entry per frame")
        if not np.isfinite(max_gap) or max_gap < 0:
            raise ValueError("max_gap must be finite and nonnegative")
        sensor = _vector3(radar_position, "radar_position")
        sensor_direction, direction_norm = _unit(_vector3(radar_direction, "radar_direction"))
        if direction_norm <= 1e-8:
            raise ValueError("radar_direction must be nonzero")

        joint_features = np.zeros((frame_count, JOINT_COUNT, JOINT_FEATURE_DIM), dtype=np.float32)
        surface_features = np.zeros((frame_count, self.surface_points, self.surface_dim), dtype=np.float32)
        world_surfaces = np.zeros((frame_count, self.surface_points, 3), dtype=np.float32) if self.surface_velocity else None
        surface_velocity_valid = np.zeros(frame_count, dtype=bool)
        geometry_valid = np.zeros(frame_count, dtype=bool)
        world_joints = np.zeros((frame_count, JOINT_COUNT, 3), dtype=np.float32)
        identities = np.zeros(frame_count, dtype=np.int64)
        identity_valid = np.zeros(frame_count, dtype=bool)
        frame_indices: list[int | None] = [None] * frame_count
        sampled_faces = self._asset["faces"][self.face_indices]
        sampled_vertex_indices = np.unique(sampled_faces)
        vertex_lookup = np.full(self._asset["v_template"].shape[0], -1, dtype=np.int64)
        vertex_lookup[sampled_vertex_indices] = np.arange(len(sampled_vertex_indices))
        sampled_face_local_indices = vertex_lookup[sampled_faces]

        for index, frame in enumerate(frames):
            try:
                poses, rh, shapes, th, identity, frame_index = self._parse_frame(frame)
                projected = projected_geometry[index] if projected_geometry is not None else None
                vertices, joints, root_rotation = self._posed_geometry(
                    frame, poses, rh, shapes, th, projected, vertex_indices=sampled_vertex_indices
                )
            except (KeyError, TypeError, ValueError, OverflowError, FloatingPointError, IndexError):
                continue

            frame_indices[index] = frame_index
            if identity is not None:
                identities[index] = identity
                identity_valid[index] = True
            geometry_valid[index] = True
            world_joints[index] = joints

            joint_relative = joints - sensor
            joint_unit, joint_range = _unit(joint_relative)
            joint_root_ray = joint_unit @ root_rotation
            joint_features[index, :, 0:3] = joints - th
            joint_features[index, :, 3:6] = joint_relative
            joint_features[index, :, 6:9] = joint_unit
            joint_features[index, :, 9] = joint_range
            joint_features[index, :, 10] = joint_unit @ sensor_direction
            joint_features[index, :, 11:14] = joint_root_ray

            tri = vertices[sampled_face_local_indices]
            centers = tri.mean(axis=1)
            if world_surfaces is not None:
                world_surfaces[index] = centers
            normals, _ = _unit(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
            to_sensor = sensor - centers
            surface_to_sensor_unit, surface_range = _unit(to_sensor)
            surface_from_sensor_unit = -surface_to_sensor_unit
            surface_root_ray = surface_from_sensor_unit @ root_rotation
            surface_features[index, :, 0:3] = centers - th
            surface_features[index, :, 3:6] = normals
            surface_features[index, :, 6:9] = surface_to_sensor_unit
            surface_features[index, :, 9] = surface_range
            surface_features[index, :, 10] = np.sum(normals * surface_to_sensor_unit, axis=-1)
            surface_features[index, :, 11] = surface_from_sensor_unit @ sensor_direction
            surface_features[index, :, 12:15] = surface_root_ray
            surface_features[index, :, 15:18] = centers - sensor

        for index in range(1, frame_count):
            previous = index - 1
            if not (geometry_valid[index] and geometry_valid[previous]
                    and identity_valid[index] and identity_valid[previous]
                    and identities[index] == identities[previous]):
                continue
            current_index = frame_indices[index]
            previous_index = frame_indices[previous]
            if current_index is not None or previous_index is not None:
                if current_index is None or previous_index is None or current_index != previous_index + 1:
                    continue
            dt = times[index] - times[previous]
            if not np.isfinite(dt) or dt <= 0.0 or dt > max_gap:
                continue
            velocity = (world_joints[index] - world_joints[previous]) / dt
            joint_features[index, :, 14:17] = velocity
            if world_surfaces is not None:
                surface_velocity = (world_surfaces[index] - world_surfaces[previous]) / dt
                surface_features[index, :, 18:21] = surface_velocity
                surface_features[index, :, 21] = np.sum(
                    surface_velocity * surface_features[index, :, 6:9], axis=-1)
                surface_velocity_valid[index] = True

        # Protect the all-zero invalid-label contract if malformed values ever
        # pass parsing but produce nonfinite geometry.
        finite_rows = (np.isfinite(joint_features).all(axis=(1, 2))
                       & np.isfinite(surface_features).all(axis=(1, 2)))
        geometry_valid &= finite_rows
        joint_features[~geometry_valid] = 0.0
        surface_features[~geometry_valid] = 0.0

        result = {
            "joint_features": joint_features,
            "surface_features": surface_features,
            "geometry_valid": geometry_valid,
        }
        if self.surface_velocity:
            surface_velocity_valid &= geometry_valid
            surface_velocity_valid[1:] &= geometry_valid[:-1]
            result['surface_velocity_valid'] = surface_velocity_valid
        return result

    def metadata_json(self, *, indent: int | None = 2) -> str:
        """Serialize the protocol metadata with stable key ordering."""
        return json.dumps(self.metadata, indent=indent, sort_keys=True)
