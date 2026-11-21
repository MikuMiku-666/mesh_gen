"""Server-side regressions for V6 export identity and comparison cohorts."""
import csv
import json
from types import SimpleNamespace

import pytest
import numpy as np
import torch

from tools.compare_v6_synthetic_eval import main, summarize
from tools.export_v6_synthetic import export_sequence, read_timestamps, write_manifest
from tools.evaluate_v6_xyz_pair import pelvis_comparison
from tools import export_v6_xyz_pair as paired_export
from tools.export_v6_xyz_pair import select_clip_rows


def test_paired_full_export_keeps_gaps_and_preview_is_contiguous():
    starts = list(range(3, 9)) + list(range(18, 24))
    assert select_clip_rows(starts, 3, 0, 20) == [3, 6, 18, 21]
    assert select_clip_rows(starts, 3, 6, 20) == [18, 21]
    with pytest.raises(ValueError, match='continuous'):
        select_clip_rows(starts, 3, 9, 20)


def test_paired_export_can_generate_only_v5(tmp_path, monkeypatch):
    source, output = tmp_path/'source', tmp_path/'output'
    radar, smpl = paired_export.source_files(source/'seq')
    radar.parent.mkdir(parents=True)
    smpl.parent.mkdir()
    radar.write_text('1,0,0,1,0\n2,0,1,1,0\n', encoding='utf-8')
    smpl.write_text(json.dumps({'frames': [{'frame_index': 0}, {'frame_index': 1}]}),
                    encoding='utf-8')
    args = SimpleNamespace(source_data_root=source, output_root=output,
                           frames_per_sequence=2, v4_batch_clips=1, sample_steps=1, seed=0)
    arrays = dict(timestamps=np.array([1., 2.]), frame_indices=np.arange(2))
    class Dataset(list):
        base = SimpleNamespace(_load=lambda name: arrays)
        index = {'normalization': {'xyz_scale': 1.}}

    dataset = Dataset([dict(sequence='seq', frame_index=torch.arange(2))])
    monkeypatch.setattr(paired_export, 'select_clips', lambda *args: [0])
    monkeypatch.setattr(paired_export, 'collate_clips', lambda items: {'features': torch.zeros(1, 2, 1)})
    monkeypatch.setattr(paired_export, 'clip_kwargs', lambda batch: {})
    monkeypatch.setattr(paired_export, 'v5_clouds',
                        lambda *args, **kwargs: [np.ones((1, 3)), np.empty((0, 3))])

    record = paired_export.export_sequence(args, 'seq', dataset, {'v5': object()},
                                           torch.device('cpu'), [])

    assert set(record['input_hashes']) == {'real', 'v5'}
    assert record['empty_predictions'] == {'v5': 1}
    assert not (output/'v4').exists()
    assert read_timestamps(paired_export.source_files(output/'v5/seq')[0]) == ['1', '2']
    paired_export.verified_inputs(output, 'seq', record, ('real', 'v5'))


def test_pelvis_comparison_uses_only_consecutive_shared_endpoints(tmp_path):
    for version, shift in [('real', 0.), ('v4', .002), ('v5', .001)]:
        folder = tmp_path/version
        folder.mkdir()
        fields = ['sequence', 'frame', 'pelvis_error_mm'] + [
            f'{kind}_pelvis_{axis}_m' for kind in ('predicted', 'gt') for axis in 'xyz']
        with (folder/'per_frame.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(fields)
            for frame in ([0, 1, 3] if version == 'v4' else [0, 1, 2, 3]):
                x = frame * .001
                error = shift if frame else 0.
                writer.writerow(['test', frame, error*1000, x+error, 0, 0, x, 0, 0])
    pelvis_comparison(tmp_path, tmp_path, {'sequences': {'test': {'original_start': 100}}})
    report = json.loads((tmp_path/'pelvis_temporal.json').read_text())
    assert report['common_frames'] == 3 and report['consecutive_pairs'] == 1
    assert report['temporal']['v4_step_error_mm']['mean'] == pytest.approx(2.)
    assert report['temporal']['v5_step_error_mm']['mean'] == pytest.approx(1.)
    with (tmp_path/'pelvis_steps.csv').open(newline='') as handle:
        assert next(csv.DictReader(handle))['original_frame'] == '101'


def test_shared_cohort_and_missing_metrics(tmp_path):
    def write(name, frames):
        root = tmp_path / name
        root.mkdir()
        with (root / 'per_frame.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['sequence', 'frame', 'mpjpe_mm', 'pa_mpjpe_mm'])
            writer.writerows(frames)
        return root
    gt = write('gt', [('a', 0, 10, 'nan'), ('a', 1, 100, 20)])
    a = write('a', [('a', 0, 11, 15), ('a', 1, 110, 30)])
    b = write('b', [('a', 0, 12, 16)])
    out = tmp_path / 'out'
    main(['--gt-dir', str(gt), '--set', f'a={a}', '--set', f'b={b}', '--output-dir', str(out)])
    result = json.loads((out / 'comparison.json').read_text())
    assert result['a']['summary']['gt_mpjpe_mm'] == 10
    assert result['a']['summary']['delta_mpjpe_mm'] == 1
    assert result['a']['summary']['frames'] == result['b']['summary']['frames'] == 1
    assert result['a']['summary']['run_pa_mpjpe_mm'] is None
    assert result['a']['pairwise_summary']['frames'] == 2


def test_sequence_macro_is_distinct_from_frame_mean():
    gt = {('a', 0): {'mpjpe_mm': 0}, ('a', 1): {'mpjpe_mm': 0}, ('b', 0): {'mpjpe_mm': 0}}
    run = {key: {'mpjpe_mm': 3 if key[0] == 'b' else 0} for key in gt}
    summary, _ = summarize(gt, run)
    assert summary['run_mpjpe_mm'] == 1
    assert summary['sequence_macro_run_mpjpe_mm'] == 1.5
    with pytest.raises(ValueError, match='No common'):
        summarize(gt, {})


def test_manifest_refuses_changed_sequences(tmp_path):
    source = tmp_path / 'source.json'
    source.write_text(json.dumps(dict(format='smpl_sequence_split_v2', actions={'a': 'walk', 'b': 'sit'})))
    args = SimpleNamespace(source_split_manifest=source, output_root=tmp_path / 'out')
    write_manifest(args, ['a'])
    write_manifest(args, ['a'])
    with pytest.raises(ValueError, match='split differs'):
        write_manifest(args, ['b'])


def test_subject_manifest_exports_only_test_recordings(tmp_path):
    source = tmp_path / 'source.json'
    test_key = '1radar/dataset/normal_ljz_people1_fast_move_sit_001'
    train_key = 'normal_qm_people1_fast_move_walking_001'
    source.write_text(json.dumps(dict(format='smpl_subject_split_v1',
        groups=dict(train=[train_key], val=[], test=[test_key]),
        subjects=dict(train=['qm'], val=[], test=['ljz']),
        actions={train_key: 'walk', test_key: 'sit'})), encoding='utf-8')
    args = SimpleNamespace(source_split_manifest=source, output_root=tmp_path / 'out')
    result = json.loads(write_manifest(args, [test_key]).read_text(encoding='utf-8'))
    assert result['format'] == 'smpl_sequence_split_v2'
    assert result['groups'] == dict(train=[], val=[], test=[test_key])
    assert result['actions'] == {test_key: 'sit'}
    assert 'subjects' not in result
    with pytest.raises(ValueError, match='requires test recordings'):
        write_manifest(args, [train_key])


def test_csv_blank_rows_do_not_silently_shift_frames(tmp_path):
    path = tmp_path / 'cloud.csv'
    path.write_text('1.000\n\n2.000\n')
    with pytest.raises(ValueError, match='Blank CSV'):
        read_timestamps(path)


def test_export_gaps_and_resume_integrity(tmp_path):
    source = tmp_path / 'source' / 'a'
    (source / 'pointcloud').mkdir(parents=True)
    (source / 'smpl').mkdir()
    csv_path = source / 'pointcloud' / 'pcdata_aligned.csv'
    csv_path.write_text('1\n2\n3\n')
    (source / 'smpl' / 'smpl.json').write_text(json.dumps(dict(
        frames=[dict(frame_index=i, persons=[]) for i in range(3)])))

    class Dataset:
        names = ['a']
        cumulative = [2]

        def _load(self, name):
            return dict(timestamps=np.array([1., 2., 3.]), centers=np.array([0, 2]),
                        frame_indices=np.arange(3))

        def __getitem__(self, index):
            return dict(frame_index=index * 2, sequence='a', counts=torch.tensor(0),
                        features=torch.zeros(1, 173), points=torch.zeros(0, 3), center=torch.zeros(3))

    class Model:
        def sample(self, features, **kwargs):
            n = len(features)
            return dict(points=torch.zeros(n, 0, 3), counts=torch.zeros(n, dtype=torch.long),
                        mask=torch.zeros(n, 0, dtype=torch.bool))

    args = SimpleNamespace(output_root=tmp_path / 'out', source_data_root=tmp_path / 'source',
                           resume=True, batch_size=2, steps=1, solver='ddim')
    kwargs = dict(args=args, set_name='pred_s1', count_mode='pred', set_seed=1,
                  dataset=Dataset(), split='test', sequence='a', model=Model(), branch=None,
                  xyz_scale=1., grid=SimpleNamespace(project=lambda points: {'points': points}),
                  bank=None, device=torch.device('cpu'))
    record = export_sequence(**kwargs)
    assert record['frames'] == 3 and record['generated_frames'] == 2
    assert export_sequence(**kwargs) == record
    # A CSV alone is not a completion marker; interruption during label copy must regenerate.
    completion = tmp_path / 'out' / 'pred_s1' / 'a' / 'export_complete.json'
    completion.unlink()
    assert export_sequence(**kwargs) == record
    csv_path.write_text('1\n2\n4\n')
    with pytest.raises(ValueError, match='completed export changed'):
        export_sequence(**kwargs)
