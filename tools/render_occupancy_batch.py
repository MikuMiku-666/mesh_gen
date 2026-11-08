"""Batch occupancy replay of saved action clips; does not rerun XYZ diffusion."""
import argparse
import json
from pathlib import Path
import sys
import time

from tqdm import tqdm

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.render_sequence_batch import digest,run_logged,save
from tools.build_velocity_gallery import build_gallery


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('source-dir','output-dir','occupancy-bank','cache','xyz-checkpoint','velocity-checkpoint'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--grid-profile',choices=('debug-current','training-audit'),default='training-audit')
    p.add_argument('--origin',type=float,nargs=3)
    p.add_argument('--frames',type=int,default=250);p.add_argument('--seed',type=int,default=20261108)
    p.add_argument('--device',default='cuda:1');p.add_argument('--resample-max-move',type=float,default=.12)
    p.add_argument('--velocity-output',choices=('mean','sample'),default='mean')
    p.add_argument('--velocity-limit',type=float,default=2.)
    p.add_argument('--actions',nargs='+',help='Optional subset; otherwise all saved actions')
    a=p.parse_args(argv)
    if a.frames<1:p.error('frames must be positive')
    source=Path(a.source_dir).resolve();out=Path(a.output_dir).resolve()
    if source==out:raise ValueError('Use a separate output directory')
    original=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    clips=[]
    for c in original['clips']:
        if a.actions and c['action'] not in a.actions:continue
        name=Path(c['output']).name
        archive=(source/name).with_suffix('.npz')
        if not archive.is_file():raise FileNotFoundError(archive)
        clips.append({**c,'output':Path(name).stem+'_occupancy.mp4','source_archive':str(archive),
                      'status':'pending','frames':a.frames,'end_frame':c['start_frame']+a.frames-1})
    if not clips:raise ValueError('No saved clips selected')
    if a.actions and set(a.actions)-{c['action'] for c in clips}:raise ValueError('Requested action not found')
    settings={**vars(a),'source_dir':str(source),'output_dir':str(out),'split':original['settings']['split']}
    for key in ('occupancy_bank','xyz_checkpoint','velocity_checkpoint'):
        settings[key]=str(Path(getattr(a,key)).resolve());settings[key+'_sha256']=digest(settings[key])
    out.mkdir(parents=True,exist_ok=True);manifest_path=out/'manifest.json'
    if manifest_path.exists():
        m=json.loads(manifest_path.read_text())
        if m['settings']!=settings:raise ValueError('Manifest settings differ; use a new output directory')
        clips=m['clips']
    else:m=dict(settings=settings,clips=clips);save(manifest_path,m)
    print(f'{len(clips)} saved clips; no new XYZ diffusion sampling',flush=True)
    script=Path(__file__).with_name('render_sampling_grid_video.py')
    with tqdm(clips,desc='Occupancy videos',unit='video',position=0,dynamic_ncols=True) as progress:
        for c in progress:
            target=out/c['output'];side=target.with_suffix('.json')
            if target.is_file() and target.stat().st_size and side.is_file():
                d=json.loads(side.read_text())
                if d.get('occupancy_bank_sha256')==settings['occupancy_bank_sha256']:
                    c['status']='complete';save(manifest_path,m);continue
            if any(target.with_suffix(s).exists() for s in ('.mp4','.npz','.json','.preview.png')):
                c.update(status='failed',error='Partial output exists; inspect or use a new output directory')
                save(manifest_path,m);continue
            for key in ('occupancy_bank','xyz_checkpoint','velocity_checkpoint'):
                if digest(settings[key])!=settings[key+'_sha256']:raise ValueError('Input weights/bank changed during batch')
            command=[sys.executable,str(script),'--input',c['source_archive'],'--output',str(target),
                '--grid-profile',a.grid_profile,'--cache',a.cache,'--occupancy-bank',settings['occupancy_bank'],
                '--xyz-checkpoint',settings['xyz_checkpoint'],'--velocity-checkpoint',settings['velocity_checkpoint'],
                '--velocity-source','recompute','--velocity-output',a.velocity_output,
                '--resample-max-move',str(a.resample_max_move),'--frames',str(a.frames),
                '--seed',str(a.seed),'--device',a.device,'--velocity-limit',str(a.velocity_limit),
                '--progress-position','1']
            if a.origin is not None:command+=['--origin',*map(str,a.origin)]
            c.update(status='running');save(manifest_path,m)
            tqdm.write(c['action']+' | '+c['sequence']);started=time.monotonic()
            code=run_logged(command,target.with_suffix('.log'),True)
            c.update(status='complete' if code==0 else 'failed',elapsed_seconds=round(time.monotonic()-started,2))
            if code:c['error']='Exit '+str(code)+'; see per-video log'
            save(manifest_path,m)
            if any((out/x['output']).is_file() and (out/x['output']).with_suffix('.json').is_file() for x in clips):
                build_gallery(out)
            progress.set_postfix(complete=sum(x['status']=='complete' for x in clips),refresh=False)
    failed=[c['sequence'] for c in clips if c['status']!='complete']
    print(json.dumps(dict(total=len(clips),failed=failed,gallery=str(out/'index.html'))),flush=True)
    return int(bool(failed))


if __name__=='__main__':raise SystemExit(main())
