"""Train-only relative occupancy motifs and density-guided lattice resampling."""
from dataclasses import asdict
from collections import deque
from itertools import product
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

NEIGHBORS=np.array([v for v in product((-1,0,1),repeat=3) if any(v)],dtype=int)


def cells(grid,points):
    p=grid.project(points)
    angles=grid.beam_angles[p['beam_index']]/grid.config.angle_step_deg
    return np.column_stack((p['range_bin'],np.rint(angles).astype(int)))


def decode(grid,indices):
    indices=np.asarray(indices)
    b,e=np.deg2rad(indices[:,1:]*grid.config.angle_step_deg).T
    u,v=np.sin(b),np.sin(e);remaining=1-u*u-v*v
    valid=((indices[:,0]>=grid.first)&(indices[:,0]<=grid.last)
        &(np.abs(indices[:,1:]*grid.config.angle_step_deg)<=grid.config.angle_limit_deg).all(axis=1)
        &(remaining>=-1e-12))
    r=indices[:,0]*grid.config.range_step_m
    points=np.column_stack((-r*u,-r*v,-r*np.sqrt(np.maximum(0,remaining))))+grid.config.origin_csv_m
    return points,valid


def extract_motif(indices,anchor,max_points,rng):
    """Connected local prefix, including repeated detections in the same cell."""
    occupied={}
    for row in indices:
        key=tuple(row);occupied[key]=occupied.get(key,0)+1
    center=indices[anchor];queue=deque([tuple(center)]);seen={tuple(center)};result=[]
    while queue and len(result)<max_points:
        current=queue.popleft()
        result.extend([np.asarray(current)-center]*min(occupied[current],max_points-len(result)))
        for delta in NEIGHBORS[rng.permutation(len(NEIGHBORS))]:
            key=tuple(np.asarray(current)+delta)
            if key in occupied and key not in seen:seen.add(key);queue.append(key)
    return np.asarray(result,dtype=np.int16)


def occupancy_descriptor(grid,points):
    c=cells(grid,points);unique=np.unique(c,axis=0);occupied={tuple(x) for x in unique}
    degrees=[sum(tuple(x+d) in occupied for d in NEIGHBORS) for x in unique]
    return dict(points=len(c),occupied_cells=len(unique),
        repeated_point_fraction=1-len(unique)/len(c) if len(c) else None,
        neighbor_degree_histogram=(np.bincount(degrees,minlength=27)/len(unique)).tolist() if len(unique) else None,
        neighbor_occupied_fraction=float(np.mean(np.asarray(degrees)>0)) if len(unique) else None,
        axis_link_fraction={name:float(np.mean([tuple(x+d) in occupied or tuple(x-d) in occupied for x in unique]))
            if len(unique) else None for name,d in zip(('range','beam_b','beam_e'),np.eye(3,dtype=int))})


def occupancy_error(candidate,reference):
    a,b=candidate['neighbor_degree_histogram'],reference['neighbor_degree_histogram']
    result=dict(neighbor_degree_tv=float(.5*np.abs(np.asarray(a)-b).sum()) if a is not None and b is not None else None)
    x,y=candidate['repeated_point_fraction'],reference['repeated_point_fraction']
    result['repeat_fraction_abs_error']=abs(x-y) if x is not None and y is not None else None
    for key in ('range','beam_b','beam_e'):
        x,y=candidate['axis_link_fraction'][key],reference['axis_link_fraction'][key]
        result[key+'_link_fraction_abs_error']=abs(x-y) if x is not None and y is not None else None
    return result


class OccupancyBank:
    def __init__(self,offsets,lengths,ranges,metadata):
        self.offsets=np.asarray(offsets,dtype=int);self.lengths=np.asarray(lengths,dtype=int)
        self.ranges=np.asarray(ranges,dtype=float);self.metadata=metadata
        if (self.offsets.ndim!=3 or self.offsets.shape[-1]!=3 or not len(self.offsets)
                or self.lengths.shape!=(len(self.offsets),) or self.ranges.shape!=self.lengths.shape
                or (self.lengths<1).any() or (self.lengths>self.offsets.shape[1]).any()
                or not np.isfinite(self.ranges).all() or (self.offsets[:,0]!=0).any()):
            raise ValueError('Invalid occupancy motif bank')
        if metadata.get('fit_split')!='train' or metadata.get('version')!='grid_occupancy_motifs_v1':
            raise ValueError('Requires a train-only compatible occupancy bank')

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as z:
            return cls(z['offsets'],z['lengths'],z['ranges'],json.loads(str(z['metadata'])))

    def check_grid(self,grid):
        for key in ('range_step_m','angle_step_deg','angle_limit_deg','range_min_m','range_max_m'):
            if self.metadata['grid'][key]!=asdict(grid.config)[key]:
                raise ValueError(f'Occupancy bank grid differs in {key}')

    def resample(self,grid,points,*,seed,max_move_m=.12,attempts=16):
        """Place correlated motifs near diffusion proposals, with a per-point move cap.

        Does not query GT or SMPL targets. A small assignment problem pairs new
        locations with existing proposal identities. Failed motifs fall back to
        single-point lattice projection, and are explicitly counted.
        """
        self.check_grid(grid)
        if not np.isfinite(max_move_m) or max_move_m<=0 or attempts<1:raise ValueError('Invalid resampling limits')
        points=np.asarray(points,float);base=grid.project(points);indices=cells(grid,points)
        output=base['points'].copy();available=np.ones(len(points),bool);rng=np.random.default_rng(seed)
        motif_points=patches=truncated=fallback=singletons=0
        for anchor in rng.permutation(len(points)):
            if not available[anchor]:continue
            nearby=np.flatnonzero(available & (np.linalg.norm(points-points[anchor],axis=1)<=max_move_m))
            nearby=nearby[np.argsort(np.linalg.norm(points[nearby]-points[anchor],axis=1),kind='stable')]
            pool=np.flatnonzero(np.abs(self.ranges-base['range_bin'][anchor]*grid.config.range_step_m)<=.5)
            if not len(pool):pool=np.arange(len(self.offsets))
            accepted=False
            for _ in range(attempts):
                template=int(rng.choice(pool));size=min(int(self.lengths[template]),len(nearby))
                if self.lengths[template]==1:
                    available[anchor]=False;singletons+=1;accepted=True;break
                if size<2:continue
                locations,valid=decode(grid,indices[anchor]+self.offsets[template,:size])
                if not valid.all():continue
                group=nearby[:size]
                cost=np.linalg.norm(locations[:,None]-points[group][None],axis=-1)
                rows,cols=linear_sum_assignment(cost)
                if np.max(cost[rows,cols])>max_move_m:continue
                output[group[cols]]=locations[rows];available[group]=False
                motif_points+=size;patches+=1;truncated+=int(size<self.lengths[template]);accepted=True
                break
            if not accepted:available[anchor]=False;fallback+=1
        return dict(points=output,displacement_m=np.linalg.norm(output-points,axis=-1),
            motif_points=motif_points,motif_patches=patches,truncated_patches=truncated,
            singleton_fallback_points=fallback,sampled_singleton_points=singletons,max_move_m=max_move_m,
            rearranged_from_projection_points=int((np.linalg.norm(output-base['points'],axis=-1)>1e-6).sum()),
            macro_preserved_fraction=float(np.mean(np.linalg.norm(output-points,axis=-1)<=max_move_m+1e-9)) if len(points) else None)
