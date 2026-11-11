"""Server-side regressions for continuous clips and the two-panel video path."""
import json

import numpy as np
import pytest

from tools.predict_mmbody_v4 import preview_interval, preview_data
from radar_diffusion.video_render import _validate_data, render_video, resolve_ffmpeg
from test_sequence_video import tiny_video_data


def test_preview_uses_capture_seconds_and_does_not_bridge_missing_frames():
    ids = np.r_[np.arange(30), np.arange(100, 300)]
    times = np.arange(len(ids)) / 14
    start, stop = preview_interval(ids, np.arange(len(ids)), times, 12, .25)
    assert start == 30
    assert times[stop-1] - times[start] >= 12
    assert np.all(np.diff(ids[start:stop]) == 1)
    with pytest.raises(ValueError, match='No continuous'):
        preview_interval(np.arange(100), np.arange(100), np.arange(100)/14, 10, .25)


def test_timestamp_gap_breaks_clip_even_when_frame_ids_are_consecutive():
    ids = np.arange(200)
    times = ids / 14 + (ids >= 100) * 2
    with pytest.raises(ValueError, match='No continuous'):
        preview_interval(ids, ids, times, 10, .25)


def two_panel_data():
    data = tiny_video_data()
    metadata = json.loads(str(data['metadata']))
    metadata.update(n_samples=1, generated_labels=['V4 prediction'])
    data.update(metadata=np.asarray(json.dumps(metadata)),
                generated_points=np.array([[0, 0, .5], [9, -7, 6]], np.float32),
                generated_offsets=np.array([0, 1, 2]))
    return data


def test_two_panel_validation_retains_isolated_prediction():
    data = two_panel_data()
    checked = _validate_data(data)
    assert checked['metadata']['n_samples'] == 1
    assert checked['world_bounds_max'][0] >= 9
    assert checked['world_bounds_min'][1] <= -7
    bad = dict(data, generated_offsets=np.array([0, 1, 1, 2, 2]))
    with pytest.raises(ValueError, match='generated_offsets'):
        _validate_data(bad)


def test_two_panel_real_video(tmp_path):
    try:
        encoder = resolve_ffmpeg()
    except FileNotFoundError:
        pytest.skip('FFmpeg is not installed')
    output = tmp_path / 'two.mp4'
    result = render_video(two_panel_data(), output, width=640, height=320, ffmpeg=encoder)
    assert result['panels'] == ['GT', 'V4 prediction']
    assert result['frame_count'] == 2
    assert output.stat().st_size > 1000
    assert output.with_suffix('.preview.png').is_file()


def test_projected_mesh_is_used_in_preview():
    from types import SimpleNamespace
    calls = []
    mesh = dict(vertices=np.zeros((3, 3)), joints=np.zeros((24, 3)), faces=np.array([[0, 1, 2]]))
    body = SimpleNamespace(_parse_frame=lambda f: (None, None, None, np.zeros(3)),
                           world_mesh=lambda f, **kw: (calls.append(kw) or mesh))
    prediction = dict(centers=np.array([1, 2]), frame_indices=np.array([11, 12]),
                      timestamps=np.array([0., .1]), translations=np.zeros((2, 3)),
                      gt_points=np.empty((0, 3)), gt_offsets=np.array([0, 0, 0]),
                      generated_points=np.array([[1., 2., 3.]]), generated_offsets=np.array([0, 0, 1]))
    projected = np.ones((3, 27, 3))
    data = preview_data(prediction, 0, 2, {'frames': [dict(frame_index=i) for i in (10, 11, 12)]},
                        projected, body, {})
    assert len(calls) == 2
    np.testing.assert_array_equal(calls[0]['projected_geometry'], projected[1])
    np.testing.assert_array_equal(data['generated_offsets'], [0, 0, 1])
