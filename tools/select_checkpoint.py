"""Re-evaluate retained checkpoints together on one larger validation protocol.

Writes a new selection directory; never overwrites a training run's weights.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from radar_diffusion.evaluate import main as evaluate_main
from radar_diffusion.selection import rank_candidates, read_events, training_status
from radar_diffusion.train import load_checkpoint_file, _atomic_torch_save


def inference_digest(checkpoint):
    weights = checkpoint.get('ema_state_dict')
    if weights is None:
        weights = checkpoint['model_state_dict']
    digest = hashlib.sha256(json.dumps(checkpoint['model_config'],sort_keys=True).encode())
    for key, value in sorted(weights.items()):
        digest.update(key.encode())
        digest.update(str((value.shape,value.dtype)).encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--conditions',type=int,default=512)
    p.add_argument('--repeats',type=int,default=4)
    p.add_argument('--steps',type=int,default=50)
    p.add_argument('--seed',type=int,default=20261105)
    p.add_argument('--cohort-seed',type=int,default=20261104)
    p.add_argument('--device',default='auto')
    args=p.parse_args(argv)
    if args.conditions < 1 or args.repeats < 1 or args.steps < 1:
        p.error('conditions, repeats and steps must be positive')
    if args.output.exists():
        p.error('Use a new output directory so previous selection evidence is retained')
    cache_index=json.loads((args.cache/'index.json').read_text())
    if cache_index.get('partial'):
        p.error('Partial caches cannot select a generation champion')
    paths=[args.run/name for name in ('best.pt','best_generated.pt','best_loss.pt','last.pt')]
    manifest=args.run/'selection_candidates.json'
    if manifest.exists():
        for row in json.loads(manifest.read_text()):
            candidate=args.run/row['path']
            if candidate.parent.resolve() != (args.run/'candidates').resolve():
                p.error('Candidate path escapes the run candidate directory')
            paths.append(candidate)
    paths=list(dict.fromkeys(path for path in paths if path.is_file()))
    if not paths:
        p.error('No candidate checkpoints found')
    (args.output/'inputs').mkdir(parents=True)
    snapshots={}
    for path in paths:
        payload=load_checkpoint_file(path)
        if payload.get('partial'):
            raise ValueError(f'Partial checkpoint cannot be selected: {path}')
        digest=inference_digest(payload)
        if digest not in snapshots:
            snapshot=args.output/'inputs'/f'{digest[:16]}.pt'
            _atomic_torch_save(payload,snapshot)
            snapshots[digest]=dict(snapshot=snapshot,step=int(payload['step']),sources=[])
        snapshots[digest]['sources'].append(str(path))
        del payload
    candidates=[]
    for digest, item in snapshots.items():
        report_path=args.output/f'evaluation_{digest[:16]}.json'
        evaluate_main(['--cache',str(args.cache),'--checkpoint',str(item['snapshot']),
            '--split','val','--max-examples',str(args.conditions),'--samples-per-condition',str(args.repeats),
            '--sample-steps',str(args.steps),'--seed',str(args.seed),'--cohort-seed',str(args.cohort_seed),
            '--device',args.device,'--output',str(report_path)])
        report=json.loads(report_path.read_text())
        quality=report['generation_validation']
        candidates.append(dict(score=quality['selection_score'],step=item['step'],
            protocol_fingerprint=quality['protocol_fingerprint'],sources=item['sources'],
            snapshot=str(item['snapshot']),report=str(report_path),inference_sha256=digest))
    ranking=rank_candidates(candidates)
    winner=ranking[0]
    payload=load_checkpoint_file(winner['snapshot'])
    payload.update(generation_evaluation=winner,best_generation_score=winner['score'],
                   best_generation_protocol=winner['protocol_fingerprint'])
    payload['selection_scope']='larger fixed validation protocol among retained candidates including last; not universal/test best'
    _atomic_torch_save(payload,args.output/'best.pt')
    status=training_status(read_events(args.run/'metrics.jsonl')) if (args.run/'metrics.jsonl').exists() else None
    result=dict(selected=winner,ranking=ranking,training_status=status,
        note='Every available retained candidate uses the same confirmation protocol. Larger validation cohort may overlap training-time selection cohort. No test data used.')
    (args.output/'selection.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(best_checkpoint=str(args.output/'best.pt'),selected_step=winner['step'],score=winner['score'])))
    return result


if __name__=='__main__':
    main()
