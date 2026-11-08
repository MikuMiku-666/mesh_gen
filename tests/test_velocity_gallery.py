import json

from tools.build_velocity_gallery import build_gallery


def grid_clip(directory,action,status,summary):
    name=action+'.mp4'
    (directory/name).write_bytes(b'video')
    (directory/(action+'.json')).write_text(json.dumps(dict(sampling_grid={},
        grid_velocity_output='mean',grid_velocity_epoch=1,frame_count=2,
        projection_summary=summary)),encoding='utf-8')
    return dict(sequence=action,action=action,output=name,start_frame=0,end_frame=1,status=status)


def test_gallery_skips_unfinished_clips_and_prefers_resampled_move(tmp_path):
    clips=[grid_clip(tmp_path,'walking','complete',dict(
            projection_displacement_m=dict(mean=.01),resampled_displacement_m=dict(mean=.02),
            rearranged_from_projection_points=3)),
        grid_clip(tmp_path,'running','running',dict(projection_displacement_m=dict(mean=.04)))]
    (tmp_path/'manifest.json').write_text(json.dumps(dict(settings=dict(split='val'),clips=clips)),
        encoding='utf-8')
    output,count=build_gallery(tmp_path)
    page=output.read_text(encoding='utf-8')
    assert count==1
    assert 'data-action="running"' not in page
    assert '平均移动 <b>2.00</b> cm' in page
    assert '平均移动 <b>1.00</b> cm' not in page
