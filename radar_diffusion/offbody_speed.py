"""Paired offline diagnostics of clustered fast radar echoes and arm coverage."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import wasserstein_distance

from .fmcw import VELOCITY_STEP
from .geometry import SMPLGeometry, load_projected_geometry
from .prepare import _outside_source
from .repair_jumpjack import ARMS, segment_distances
from .splits import parse_sequence_name
from .xyzv_metrics import joint_velocity_hits


PROTOCOL = 'fast_offbody_clusters_v1'
FAST_MPS = 2.
OFFBODY_M = .25
NEAR_ARM_M = .15
LINK_M = .12
MIN_CLUSTER_POINTS = 5
JOINT_XYZ_M = .05
RANGE_EDGES_M = np.arange(.25, 8.25, .25)
SIGNED_SPEED_EDGES_MPS = np.arange(-4., 4.25, .25)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _cluster_members(xyz, candidates):
    indices = np.flatnonzero(candidates)
    mask = np.zeros(len(xyz), dtype=bool)
    if len(indices) < MIN_CLUSTER_POINTS:
        return mask, np.empty(0, dtype=int)
    pairs = cKDTree(xyz[indices]).query_pairs(LINK_M, output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs), dtype=np.int8), (pairs[:, 0], pairs[:, 1])),
                       shape=(len(indices), len(indices)))
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    mask[indices] = sizes[labels] >= MIN_CLUSTER_POINTS
    return mask, sizes[sizes >= MIN_CLUSTER_POINTS]


@dataclass
class _Cloud:
    xyzv: np.ndarray
    fast: np.ndarray
    offbody: np.ndarray
    groups: dict
    cluster_sizes: np.ndarray


def _describe(xyzv, mesh, arms):
    xyz, velocity = xyzv[:, :3], xyzv[:, 3]
    fast = np.isfinite(velocity) & (np.abs(velocity) >= FAST_MPS)
    offbody = mesh.query(xyz)[0] > OFFBODY_M
    candidates = fast & offbody
    cluster, sizes = _cluster_members(xyz, candidates)
    near_arm = fast & ~offbody
    arm_distance = segment_distances(xyz[near_arm], arms[:, :-1], arms[:, 1:])
    near_arm[near_arm] = arm_distance.min(axis=(1, 2)) <= NEAR_ARM_M
    return _Cloud(xyzv, fast, offbody,
                  dict(near_arm=near_arm, offbody=candidates, offbody_cluster=cluster), sizes)


class _Population:
    def __init__(self):
        self.counts = Counter(frames=0, points=0, fast_points=0, offbody_frames=0,
                              fast_offbody_frames=0, cluster_frames=0, cluster_points=0)
        self.sizes = []
        self.ranges = []
        self.velocities = []

    def add(self, cloud, radar):
        members = cloud.xyzv[cloud.groups['offbody_cluster']]
        self.counts.update(
            frames=1, points=len(cloud.xyzv), fast_points=int(cloud.fast.sum()),
            offbody_frames=int(cloud.offbody.any()),
            fast_offbody_frames=int(cloud.groups['offbody'].any()),
            cluster_frames=int(bool(len(members))), cluster_points=len(members))
        if len(members):
            self.sizes.extend(cloud.cluster_sizes.tolist())
            self.ranges.append(np.linalg.norm(members[:, :3] - radar, axis=1))
            self.velocities.append(members[:, 3].copy())

    def report(self, ranges, velocities):
        c = self.counts
        return dict(
            **c, clusters=len(self.sizes),
            offbody_frame_fraction=_ratio(c['offbody_frames'], c['frames']),
            fast_offbody_frame_fraction=_ratio(c['fast_offbody_frames'], c['frames']),
            cluster_frame_fraction=_ratio(c['cluster_frames'], c['frames']),
            cluster_point_fraction=_ratio(c['cluster_points'], c['points']),
            cluster_fraction_of_fast_points=_ratio(c['cluster_points'], c['fast_points']),
            points_per_cluster=(dict(mean=float(np.mean(self.sizes)),
                                     p50=float(np.percentile(self.sizes, 50)),
                                     p90=float(np.percentile(self.sizes, 90))) if self.sizes else None),
            cluster_slant_range_counts=_histogram(ranges, RANGE_EDGES_M),
            cluster_signed_velocity_counts=_histogram(velocities, SIGNED_SPEED_EDGES_MPS))


def _histogram(values, edges):
    return np.bincount(np.searchsorted(edges, values, side='right'),
                       minlength=len(edges) + 1).tolist()


def _concatenate(arrays):
    return np.concatenate(arrays) if arrays else np.empty(0)


class _Comparison:
    def __init__(self):
        self.gt = _Population()
        self.generated = _Population()
        self.coverage = {name: Counter() for name in ('near_arm', 'offbody', 'offbody_cluster')}

    def report(self):
        rr, rg = _concatenate(self.gt.ranges), _concatenate(self.generated.ranges)
        vr, vg = _concatenate(self.gt.velocities), _concatenate(self.generated.velocities)
        return dict(
            gt=self.gt.report(rr, vr), generated=self.generated.report(rg, vg),
            cluster_slant_range_w1_m=float(wasserstein_distance(rr, rg)) if len(rr) and len(rg) else None,
            cluster_signed_velocity_w1_mps=float(wasserstein_distance(vr, vg)) if len(vr) and len(vg) else None,
            fast_recall={name: dict(
                gt_points=int(counts['gt_points']), xyz_hits=int(counts['xyz_hits']),
                joint_hits=int(counts['joint_hits']),
                xyz_recall_5cm=_ratio(counts['xyz_hits'], counts['gt_points']),
                joint_recall_5cm_1bin=_ratio(counts['joint_hits'], counts['gt_points']))
                for name, counts in self.coverage.items()})


@dataclass
class _Frame:
    mesh: cKDTree
    arms: np.ndarray
    radar: np.ndarray
    fast_gt: np.ndarray
    groups: dict
    comparisons: tuple


class FastOffbodyReport:
    """Use original raw XYZV and the matched posed mesh for each evaluated frame."""

    def __init__(self, base, smpl_model, smpl_root=None):
        self.base = base
        source = smpl_root if smpl_root is not None else base.index.get('source_root')
        if not source:
            raise ValueError('Supply --offbody-smpl-root for a cache without source_root')
        self.source_root = Path(source)
        self.encoder = SMPLGeometry(smpl_model, surface_points=1)
        self.asset_hash = self.encoder.metadata['asset_sha256']
        expected = base.index.get('geometry', {}).get('asset_sha256')
        if expected and self.asset_hash != expected:
            raise ValueError('Off-body evaluation requires the SMPL asset used by the checkpoint cache')
        self.labels = {}
        self.conditions = set()
        self.overall = _Comparison()
        self.by_action = defaultdict(_Comparison)

    def _sequence(self, sequence, data):
        if sequence not in self.labels:
            path = self.source_root / sequence / 'smpl' / 'smpl.json'
            payload = path.read_bytes()
            expected = self.base.index['sequences'][sequence].get('smpl_sha256')
            if not expected or hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError(f'{sequence}: original cache-matched SMPL labels required at {path}')
            document = json.loads(payload.decode('utf-8-sig'))
            frames = document['frames']
            if len(frames) != len(data['frame_indices']):
                raise ValueError(f'{sequence}: SMPL and cache frame counts differ')
            valid = np.flatnonzero(data['label_valid'])
            positions = {int(data['frame_indices'][i]): int(i) for i in valid}
            if len(positions) != len(valid):
                raise ValueError(f'{sequence}: SMPL frame IDs must be unique for paired evaluation')
            projected = load_projected_geometry(path, document, self.asset_hash)
            try:
                action = parse_sequence_name(Path(sequence).name)['action']
            except ValueError:
                action = 'unknown'
            self.labels[sequence] = (frames, positions, projected, action)
        return self.labels[sequence]

    def prepare_frame(self, sequence, frame_index, radar):
        data = self.base._load(sequence)
        frames, positions, projected, action = self._sequence(sequence, data)
        pos = positions.get(frame_index)
        if pos is None:
            raise ValueError(f'{sequence}: no valid SMPL label for evaluated frame {frame_index}')
        if int(frames[pos]['frame_index']) != frame_index:
            raise ValueError(f'{sequence}: cache differs from SMPL frame {frame_index}')
        geometry = self.encoder.world_mesh(
            frames[pos], projected_geometry=projected[pos] if projected is not None else None)
        vertices = cKDTree(geometry['vertices'])
        arms = geometry['joints'][np.asarray(ARMS)]
        rows = data['attributes'][data['offsets'][pos]:data['offsets'][pos + 1]]
        if rows.shape[1] != 4 or not np.isfinite(rows).all():
            raise ValueError(f'{sequence}, frame {frame_index}: expected finite measured XYZV rows')
        measured = rows[(rows != 0.).any(axis=1)]
        radar = np.asarray(radar, dtype=np.float64)
        cloud = _describe(measured, vertices, arms)
        comparisons = (self.overall, self.by_action[action])
        condition = (sequence, frame_index)
        if condition not in self.conditions:
            for comparison in comparisons:
                comparison.gt.add(cloud, radar)
            self.conditions.add(condition)
        return _Frame(vertices, arms, radar, measured[cloud.fast],
                      {key: mask[cloud.fast] for key, mask in cloud.groups.items()}, comparisons)

    def add_prediction(self, frame, xyz, velocity):
        generated = _describe(np.column_stack((xyz, velocity)), frame.mesh, frame.arms)
        nearby = cdist(frame.fast_gt[:, :3], generated.xyzv[:, :3]) <= JOINT_XYZ_M
        xyz_hits = nearby.any(axis=1)
        joint_hits = joint_velocity_hits(nearby, frame.fast_gt[:, 3], generated.xyzv[:, 3])
        for comparison in frame.comparisons:
            comparison.generated.add(generated, frame.radar)
            for name, mask in frame.groups.items():
                comparison.coverage[name].update(
                    gt_points=int(mask.sum()), xyz_hits=int(xyz_hits[mask].sum()),
                    joint_hits=int(joint_hits[mask].sum()))

    def report(self):
        ids = json.dumps(sorted(self.conditions), separators=(',', ':')).encode('utf-8')
        return dict(
            protocol=PROTOCOL, condition_ids_sha256=hashlib.sha256(ids).hexdigest(),
            smpl_asset_sha256=self.asset_hash, alignment_status=self.base.index.get('alignment_status'),
            fast_mps=FAST_MPS, offbody_vertex_distance_m=OFFBODY_M, near_arm_segment_distance_m=NEAR_ARM_M,
            cluster_link_m=LINK_M, min_cluster_points=MIN_CLUSTER_POINTS,
            joint_xyz_tolerance_m=JOINT_XYZ_M, joint_velocity_tolerance_mps=VELOCITY_STEP,
            slant_range_edges_m=RANGE_EDGES_M.tolist(),
            signed_velocity_edges_mps=SIGNED_SPEED_EDGES_MPS.tolist(),
            histogram_bins='Counts for (-inf, e[0]), [e[i], e[i+1]), and [e[-1], inf)',
            aggregation='GT counts once per condition; generated counts and GT recall use every draw',
            overall=self.overall.report(),
            by_action={action: value.report() for action, value in sorted(self.by_action.items())})


def add_offbody_arguments(parser):
    parser.add_argument('--offbody-smpl-model', type=Path,
                        help='Enable the fast off-body report using the cache-matched SMPL model')
    parser.add_argument('--offbody-smpl-root', type=Path,
                        help='Override the training cache source_root for SMPL labels')


def optional_offbody_report(args, base):
    if args.offbody_smpl_model is None:
        if args.offbody_smpl_root is not None:
            raise ValueError('--offbody-smpl-root requires --offbody-smpl-model')
        return None
    report = FastOffbodyReport(base, args.offbody_smpl_model, args.offbody_smpl_root)
    _outside_source(report.source_root, args.output)
    _outside_source(args.offbody_smpl_model, args.output)
    return report
