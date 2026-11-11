"""Build the published mmWaveFlow mmBody split from completed conversions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .geometry import MMBODY_PROJECTED_FEATURE_VERSION, PROJECTED_GEOMETRY_FILE
from .prepare import _json_write, _outside_source


TEST_SCENES = ('lab1', 'lab2', 'furnished', 'poor_lighting', 'rain')
PROTOCOL = 'mmwaveflow_mmbody_published_split_v1'


def comparison_manifest(source):
    if source.get('dataset') != 'mmBody':
        raise ValueError('Expected a completed mmBody conversion manifest')
    sequences = source['sequences']
    membership = [name for group in source['splits'].values() for name in group]
    if len(membership) != len(set(membership)) or set(membership) != set(sequences):
        raise ValueError('Source split has duplicate or unassigned sequences')
    by_source = {}
    for name, item in sequences.items():
        if Path(name).name != name or '_people1_' not in name:
            raise ValueError(f'Unsafe converted sequence name: {name}')
        if item['source'] in by_source:
            raise ValueError(f'Duplicate original sequence: {item["source"]}')
        by_source[item['source']] = name
    expected = dict(
        train=[f'train/sequence_{i}' for i in range(20)],
        val=[],
        test=[f'test/{scene}/sequence_{i}' for scene in TEST_SCENES for i in range(2)])
    missing = [path for group in expected.values() for path in group if path not in by_source]
    if missing:
        raise ValueError(f'Missing sequences required by the published split: {missing}')
    splits = {split: [by_source[path] for path in paths] for split, paths in expected.items()}
    selected = {name: sequences[name] for group in splits.values() for name in group}
    frame_counts = {split: sum(sequences[name]['frames'] for name in names)
                    for split, names in splits.items()}
    if frame_counts != dict(train=39892, val=0, test=20207):
        raise ValueError(f'Frame counts differ from the published mmWaveFlow split: {frame_counts}')
    manifest = dict(source)
    manifest.update(splits=splits, sequences=selected,
                    split_protocol=PROTOCOL,
                    comparison_protocol=dict(
                        version=PROTOCOL,
                        reference='https://github.com/suchang-99/mmWaveFlow/blob/main/dataloader/mmBody_DataLoader.py',
                        train_sequences=20, test_sequences=10, test_scenes=list(TEST_SCENES),
                        frame_counts=frame_counts,
                        excluded_sequences={name: item['source'] for name, item in sequences.items()
                                            if name not in selected},
                        validation='empty; choose training duration using a separate development run',
                        temporal_context='inherits source window; complete-window centers can be fewer than raw frames',
                        scope='sequence and raw-frame membership; point sampling, input modality and metrics require separate matching'))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Completed converted mmBody dataset')
    parser.add_argument('--output', type=Path, required=True, help='New split JSON outside the converted dataset')
    args = parser.parse_args(argv)
    root, output = args.root.resolve(), args.output.resolve()
    _outside_source(root, output)
    source_bytes = (root / 'split.json').read_bytes()
    source = json.loads(source_bytes.decode('utf-8-sig'))
    manifest = comparison_manifest(source)
    manifest['comparison_protocol']['source_manifest_sha256'] = hashlib.sha256(source_bytes).hexdigest()
    for name, item in manifest['sequences'].items():
        folder = root / name
        marker = json.loads((folder / 'conversion.json').read_text(encoding='utf-8'))
        if marker.get('sequence') != item or marker.get('config') != manifest['conversion']:
            raise ValueError(f'{name}: conversion completion marker differs from source manifest')
        if not (folder / source['radar_file']).is_file() or not (folder / 'smpl/smpl.json').is_file():
            raise ValueError(f'{name}: completed conversion is missing a data file')
        if (source.get('feature_version') == MMBODY_PROJECTED_FEATURE_VERSION
                and not (folder / 'smpl' / PROJECTED_GEOMETRY_FILE).is_file()):
            raise ValueError(f'{name}: projected geometry is missing')
    if output.exists() and json.loads(output.read_text(encoding='utf-8')) != manifest:
        raise ValueError('Output already contains a different split; choose a new --output')
    _json_write(output, manifest)
    print(json.dumps(manifest['comparison_protocol'], ensure_ascii=False, indent=2), flush=True)
    print('Comparison split:', output, flush=True)


if __name__ == '__main__':
    main()
