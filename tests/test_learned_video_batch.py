import json
from pathlib import Path
import sys

import numpy as np
import pytest

from tools import render_sequence_batch as batch


def test_one_per_action_prioritizes_requested_actions_and_tries_other_sequences(tmp_path,monkeypatch):
    names=['normal_a_people1_fast_move_walking_001','normal_b_people1_fast_move_walking_001',
        'normal_a_people1_fast_move_boxing_001','normal_a_people1_fast_move_jumpjack_001',
        'normal_a_people1_fast_move_sit_001']
    index=dict(splits=dict(val=names),sequences={n:dict(file=n) for n in names})
    def choose(cache,entry,length,gap):
        if entry['file']==names[0]:raise ValueError('too short')
        return dict(start_frame=10,end_frame=259,frames=length,pose_motion_score=1.)
    monkeypatch.setattr(batch,'choose_clip',choose)
    clips,skipped=batch.plan_clips(tmp_path,index,'val',250,True,['jumpjack','walking','boxing'])
    assert [c['action'] for c in clips]==['jumpjack','walking','boxing','sit']
    assert clips[1]['sequence']==names[1]
    assert len(skipped)==1 and skipped[0]['sequence']==names[0]
    assert all(c['frames']==250 and c['end_frame']==259 for c in clips)


def test_choose_clip_never_bridges_invalid_time_gaps(tmp_path):
    name=tmp_path/'sequence.npz'
    np.savez(name,centers=np.arange(8),frame_indices=np.arange(8),
        timestamps=np.array([0.,.1,.2,.3,2.,2.1,2.2,2.3]),features=np.zeros((8,173)))
    with pytest.raises(ValueError,match='No continuous'):
        batch.choose_clip(tmp_path,dict(file=name.name),5,.25)
    result=batch.choose_clip(tmp_path,dict(file=name.name),4,.25)
    assert result['start_frame']==0 and result['end_frame']==3


def test_batch_forwards_learned_v_and_progress_options(tmp_path,monkeypatch):
    cache=tmp_path/'cache';cache.mkdir()
    name='normal_a_people1_fast_move_jumpjack_001'
    (cache/'index.json').write_text(json.dumps(dict(splits=dict(val=[name]),sequences={name:dict(file='a')})))
    xyz,velocity=tmp_path/'xyz.pt',tmp_path/'v.pt'
    xyz.write_bytes(b'xyz');velocity.write_bytes(b'velocity')
    monkeypatch.setattr(batch,'choose_clip',lambda *a:dict(start_frame=10,end_frame=259,frames=250,pose_motion_score=1.))
    commands=[]
    def run(command,path,live):
        commands.append(command)
        assert live is True
        return 0
    monkeypatch.setattr(batch,'run_logged',run)
    output=tmp_path/'videos'
    args=['--cache',str(cache),'--checkpoint',str(xyz),'--velocity-checkpoint',str(velocity),
          '--data-root',str(tmp_path),'--smpl-model',str(tmp_path/'body.pkl'),'--output-dir',str(output),
          '--split','val','--one-per-action','--frames','250','--workers','1']
    assert batch.main(args)==0
    command=commands[0]
    assert command[command.index('--velocity-checkpoint')+1]==str(velocity.resolve())
    assert command[command.index('--progress-position')+1]=='1'
    assert command[command.index('--frames')+1]=='250'
    manifest=json.loads((output/'manifest.json').read_text())
    assert manifest['clips'][0]['status']=='complete'
    assert manifest['settings']['velocity_checkpoint_sha256']==batch.digest(velocity)
    velocity.write_bytes(b'other model')
    with pytest.raises(ValueError,match='settings differ'):batch.main(args)


def test_child_progress_is_live_and_preserves_carriage_returns(tmp_path,capsys):
    log=tmp_path/'progress.log'
    code="import sys; sys.stdout.buffer.write(b'phase 1\\rphase 2\\n'); sys.stdout.flush()"
    assert batch.run_logged([sys.executable,'-c',code],log,True)==0
    assert log.read_bytes()==b'phase 1\rphase 2\n'
    assert 'phase 2' in capsys.readouterr().err
