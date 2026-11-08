import json
from pathlib import Path
import threading

from tools import render_occupancy_batch as batch


def setup_batch(tmp_path):
    source=tmp_path/'source';source.mkdir()
    clips=[]
    for action in ('jumpjack','walking'):
        (source/(action+'.npz')).write_bytes(b'archive')
        clips.append(dict(sequence=action,action=action,output=action+'.mp4',start_frame=0,frames=250))
    (source/'manifest.json').write_text(json.dumps(dict(settings=dict(split='val'),clips=clips)))
    args=['--source-dir',str(source),'--output-dir',str(tmp_path/'output'),'--cache',str(tmp_path)]
    for key in ('occupancy-bank','xyz-checkpoint','velocity-checkpoint'):
        path=tmp_path/(key+'.npz');path.write_bytes(key.encode());args+=['--'+key,str(path)]
    return args,tmp_path/'output',tmp_path/'occupancy-bank.npz'


def test_parallel_children_overlap_and_completed_clips_resume_at_another_worker_count(tmp_path,monkeypatch):
    args,out,bank=setup_batch(tmp_path)
    barrier=threading.Barrier(2);lock=threading.Lock();state=dict(active=0,maximum=0,calls=0)
    def fake(command,log,live):
        assert live is False
        with lock:
            state['active']+=1;state['calls']+=1
            state['maximum']=max(state['maximum'],state['active'])
        barrier.wait(timeout=10)
        target=Path(command[command.index('--output')+1]);target.write_bytes(b'video')
        target.with_suffix('.json').write_text(json.dumps(dict(occupancy_bank_sha256=batch.digest(bank))))
        with lock:state['active']-=1
        return 0
    monkeypatch.setattr(batch,'run_logged',fake)
    monkeypatch.setattr(batch,'build_gallery',lambda path:None)
    assert batch.main([*args,'--workers','2'])==0
    assert state['maximum']==2
    m=json.loads((out/'manifest.json').read_text())
    assert all(c['status']=='complete' for c in m['clips'])
    assert 'workers' not in m['settings']
    assert batch.main([*args,'--workers','1'])==0
    assert state['calls']==2


def test_worker_exception_is_recorded_without_losing_other_clips(tmp_path,monkeypatch):
    args,out,_=setup_batch(tmp_path)
    def fake(command,log,live):
        if 'jumpjack' in str(log):raise RuntimeError('simulated worker failure')
        return 0
    monkeypatch.setattr(batch,'run_logged',fake)
    monkeypatch.setattr(batch,'build_gallery',lambda path:None)
    assert batch.main([*args,'--workers','2'])==1
    statuses={c['action']:c['status'] for c in json.loads((out/'manifest.json').read_text())['clips']}
    assert statuses==dict(jumpjack='failed',walking='complete')
