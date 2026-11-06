import json

import numpy as np

from radar_diffusion.video_render import _validate_data
from test_sequence_video import tiny_video_data
from tools import render_temporal_noise_batch as batch


def master_video_data():
    data = tiny_video_data()
    metadata = json.loads(str(data['metadata']))
    metadata.update(n_samples=3, modes=['independent', 'noise_rho_0p4', 'noise_rho_0p8'])
    data['generated_points'] = np.arange(18, dtype=np.float32).reshape(6, 3) / 100
    data['generated_offsets'] = np.arange(7)
    data['metadata'] = np.asarray(json.dumps(metadata))
    return data


def test_paired_view_preserves_frame_major_mode_order_and_shared_bounds():
    view = batch.paired_view(master_video_data(), .4)
    np.testing.assert_array_equal(view['generated_offsets'], [0, 1, 2, 3, 4])
    np.testing.assert_allclose(view['generated_points'][:, 0], [0, .03, .09, .12])
    np.testing.assert_array_equal(view['bounds_points'], master_video_data()['generated_points'])
    validated = _validate_data(view)
    assert validated['metadata']['generated_labels'] == ['Independent (rho=0)', 'AR(1) rho=0.4']


def test_action_selection_uses_earliest_valid_sequence_and_requested_rhos(tmp_path, monkeypatch):
    names = ['normal_s1_people1_fast_move_walking_001',
             'normal_s1_people1_fast_move_walking_002',
             'normal_s1_people1_fast_move_waving_001']
    (tmp_path / 'index.json').write_text(json.dumps(dict(
        splits=dict(test=names), sequences={name: dict(file=name + '.npz') for name in names})))
    def interval(cache, entry, length, max_gap):
        if 'walking_001' in entry['file']:
            raise ValueError('no continuous interval')
        return dict(start_frame=10, end_frame=10 + length - 1, frames=length,
                    pose_motion_score=1.)
    monkeypatch.setattr(batch, 'choose_clip', interval)
    clips = batch.select_action_clips(tmp_path, 'test', 300, 1, [.4, .6])
    assert [clip['sequence'] for clip in clips] == [names[1], names[2]]
    assert all([video['rho'] for video in clip['videos']] == [.4, .6] for clip in clips)
    assert all(clip['end_frame'] == 309 for clip in clips)


def test_offline_gallery_escapes_metadata_and_links_videos(tmp_path):
    clip = dict(sequence='normal_s_people1_fast_move_<walking>_001', action='<walking>',
                start_frame=1, end_frame=300, frames=300, data='clouds.npz',
                videos=[dict(rho=.4, output='comparison.mp4')])
    batch.write_gallery(tmp_path, dict(frames=300, split='test'), [clip])
    page = (tmp_path / 'index.html').read_text(encoding='utf-8')
    assert '&lt;walking&gt;' in page and '<walking>' not in page
    assert 'src="comparison.mp4"' in page and 'poster="comparison.preview.png"' in page
    assert '同步从头播放' in page
