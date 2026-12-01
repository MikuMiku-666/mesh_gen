"""Export synchronized MM-Fi SMPL and XYZV for the existing radar cache builders."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .mmfi_mount import RADAR_NATIVE_TO_LOCAL, mount_for_sequence
from .prepare import _json_write, _outside_source
from .prepare_mmfi import FRAMES, PackedRadar, RADAR_FILE


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Packed MM-Fi dataset directory')
    parser.add_argument('--fits', type=Path, required=True, help='Output of fit_mmfi_smpl')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sequence', action='append', help='Limit preparation to the listed sequences')
    parser.add_argument('--val-subject', action='append', help='Hold out this training-pool subject for validation')
    args = parser.parse_args(argv)
    _outside_source(args.root, args.output)
    _outside_source(args.fits, args.output)
    fit_manifest = json.loads((args.fits / 'manifest.json').read_text(encoding='utf-8'))
    splits = {'train': [], 'val': [], 'test': []}
    origins = {}
    radar_file = 'radar_xyzv.csv'
    origins_file = 'radar_origins.json'
    with PackedRadar(args.root / RADAR_FILE) as packed:
        names = sorted(set(args.sequence) if args.sequence else packed.indices)
        if not set(names) <= packed.indices.keys():
            parser.error(f'Unknown MM-Fi sequence: {sorted(set(names) - packed.indices.keys())}')
        subjects = set(args.val_subject or ())
        if not subjects <= {name.split('/')[1] for name in packed.indices if not name.startswith('E04/')}:
            parser.error('Validation subjects must belong to E01–E03')
        fit_paths = {name: args.fits / name / 'smpl/smpl.json' for name in names}
        missing = [name for name, path in fit_paths.items() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f'{len(missing)} SMPL fits are still missing, starting with {missing[0]}')
        args.output.mkdir(parents=True, exist_ok=False)
        frame_ids = list(range(1, FRAMES + 1))
        for name, fit_path in fit_paths.items():
            scene, subject, _ = name.split('/')
            split = 'test' if scene == 'E04' else 'val' if subject in subjects else 'train'
            fitted = json.loads(fit_path.read_text(encoding='utf-8'))
            if (fitted.get('sequence') != name or fitted.get('provenance') != fit_manifest
                    or [frame['frame_index'] for frame in fitted['frames']] != frame_ids):
                raise ValueError(f'{fit_path}: expected a complete fit matching the source manifest')
            mount = mount_for_sequence(name)
            origin = np.array([0., mount.radar_height_m, 0.])
            frames = [mount.mount_frame(frame) for frame in fitted['frames']]
            for frame in frames:
                person, = frame['persons']
                person['Th'] = (np.asarray(person['Th']) + origin).tolist()
            folder = args.output / name
            _json_write(folder / 'smpl/smpl.json', dict(sequence=name, frames=frames))
            with (folder / radar_file).open('w', encoding='utf-8', newline='') as stream:
                writer = csv.writer(stream)
                for frame_id, raw in zip(frame_ids, packed.sequence(name), strict=True):
                    # The binary layout is [X, Y, Z, intensity, Doppler].
                    xyzv = raw[:, [0, 1, 2, 4]]
                    xyzv[:, :3] = xyzv[:, :3] @ RADAR_NATIVE_TO_LOCAL.T + origin
                    if not np.isfinite(xyzv).all():
                        raise ValueError(f'{name} frame {frame_id}: nonfinite radar row')
                    writer.writerow([frame_id / fit_manifest['fps'], *xyzv.T.ravel().tolist()])
            origins[name] = dict(origin=origin.tolist(),
                                 lidar_to_local_rotation=mount.lidar_to_radar.tolist(),
                                 radar_origin_in_lidar_m=mount.radar_origin_in_lidar_m.tolist())
            splits[split].append(name)
            print(f'{split}: {name}: {len(frames)} synchronized frames', flush=True)
    _json_write(args.output / origins_file, origins)
    _json_write(args.output / 'split.json', dict(
        dataset='mmfi', window=15, radar_file=radar_file, radar_origins_file=origins_file,
        alignment='MM-Fi synchronized original frame IDs', splits=splits,
        smpl_fit=fit_manifest, radar_source=str((args.root / RADAR_FILE).resolve()),
        radar_axes_assumption='released radar XYZ is radar-native; radar level and facing the subject area',
        world_axes='X right, Y up from floor, -Z forward',
        radar_native_to_world_rotation=RADAR_NATIVE_TO_LOCAL.tolist(),
        radar_doppler='original binary column 5, original sign'))


if __name__ == '__main__':
    main()
