"""Preselected validation action midpoints, V2 motion vs V3, world coordinates."""
import sys
from pathlib import Path
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from radar_diffusion.data import RadarFrameDataset,collate_frames,relative_to_world
from radar_diffusion.train import load_model_checkpoint,make_generator,model_geometry_kwargs
from radar_diffusion.evaluation_protocol import condition_seed

def main():
    torch.set_num_threads(2)
    out=Path(__file__).resolve().parent
    data=RadarFrameDataset('Z:/workspace/mesh_gen/data_cache/single_person_v2_surface_velocity','val')
    models=[load_model_checkpoint(out/'checkpoints'/f'{n}.pt',torch.device('cuda')) for n in ['v2_velocity_best','v3_best']]
    fig,axes=plt.subplots(2,4,figsize=(17,9));arrays={};meta=[]
    for col,action in enumerate(['frontfall','bend','sit','walking']):
        name=next(n for n in data.names if f'_move_{action}_' in n)
        seq=data.names.index(name);start=data.cumulative[seq-1] if seq else 0
        item=data[start+(data.cumulative[seq]-start)//2];raw=collate_frames([item])
        batch={k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in raw.items()}
        center=item['center'].numpy();norm=data.index['normalization'];truth=relative_to_world(item['points'].numpy(),center,norm['xyz_scale'])
        clouds=[truth];seed=condition_seed(20261103,f"{name}:{item['frame_index']}",0)
        for model,cp,normalization in models:
            assert normalization==norm
            with torch.no_grad():result=model.sample(batch['features'],steps=50,generator=make_generator(torch.device('cuda'),seed),**model_geometry_kwargs(batch))
            q=result['points'][0][result['mask'][0]].cpu().numpy()
            clouds.append(relative_to_world(q,center,norm['xyz_scale']))
        for k,cloud in zip(['real','v2_velocity','v3'],clouds):arrays[f'{action}_{k}']=cloud
        meta.append(dict(sequence=name,frame_index=item['frame_index'],seed=seed,counts=[len(x) for x in clouds]))
        for row,dims in enumerate([(0,1),(0,2)]):
            ax=axes[row,col]
            for cloud,label,color in zip(clouds,['Real','V2 + velocity','V3 density'],['#777777','#157db7','#e98b29']):ax.scatter(cloud[:,dims[0]],cloud[:,dims[1]],s=9,c=color,alpha=.6,label=label,linewidths=0)
            points=np.concatenate(clouds);lo=points[:,dims].min(0)-.08;hi=points[:,dims].max(0)+.08
            ax.set_xlim(lo[0],hi[0]);ax.set_ylim(lo[1],hi[1]);ax.set_aspect('equal',adjustable='box');ax.grid(alpha=.2)
            ax.set_xlabel('World X (m)');ax.set_ylabel('World '+('Y' if row==0 else 'Z')+' (m)')
            if row==0:ax.set_title(f"{action}; frame {item['frame_index']}\nN real/V2/V3 = "+'/'.join(str(len(x)) for x in clouds))
        if col==0:axes[0,col].legend(fontsize=8)
        print('Rendered',name,flush=True)
    fig.suptitle('V2 + surface velocity (best 125000) vs V3 (best 120000), EMA\nPreselected held-out action midpoints; autonomous counts; no alignment or outlier clipping',fontsize=12)
    fig.tight_layout(rect=(0,0,1,.93));fig.savefig(out/'generation_comparison.png',dpi=150);plt.close(fig)
    np.savez_compressed(out/'generation_comparison.npz',**arrays)
    (out/'generation_comparison.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')

if __name__=='__main__':main()
