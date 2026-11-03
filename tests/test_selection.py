import json

import pytest
import torch

from radar_diffusion.selection import rank_candidates, training_status, read_events


def test_ranking_requires_one_protocol_and_retains_best_not_latest():
    rows=[dict(step=s,score=q,protocol_fingerprint='same') for s,q in [(1,.8),(2,.9),(3,.7)]]
    assert rank_candidates(rows)[0]['step']==2
    rows[-1]['score']=.9
    assert rank_candidates(rows)[0]['step']==2
    with pytest.raises(ValueError,match='protocol'):
        rank_candidates(rows+[dict(step=4,score=.99,protocol_fingerprint='other')])


@pytest.mark.parametrize('scores,state', [([.1,.2,.3,.4,.5,.6],'improving'),
    ([.5,.5,.5,.5,.5,.5],'plateau'),([.8,.7,.6,.5,.4,.3],'degrading')])
def test_training_budget_uses_generation_trend(scores,state):
    events=[dict(split='val_generation',step=i,selection_score=s,protocol_fingerprint='p') for i,s in enumerate(scores)]
    events.append(dict(split='train',step=6,epoch=2,epoch_complete=False))
    result=training_status(events)
    assert result['generation_state']==state
    assert result['epoch']==2
    # Evaluations with a different protocol cannot manufacture a long trend.
    events[-2]['protocol_fingerprint']='new'
    assert training_status(events)['generation_state']=='insufficient_evidence'


def test_diagnostics_ignore_partial_and_incomplete_lines(tmp_path):
    p=tmp_path/'metrics.jsonl'
    events=[dict(split='train',step=4,epoch=1),dict(split='val_generation',step=3,
        selection_score=.8,protocol_fingerprint='p',partial=True)]
    p.write_text('\n'.join(json.dumps(e) for e in events)+'\n{"incomplete":')
    assert training_status(read_events(p))['generation_state']=='insufficient_evidence'


def test_confirmation_reranks_all_candidates_including_last_without_overwriting_run(tmp_path,monkeypatch):
    from tools import select_checkpoint as selector
    run=tmp_path/'run'; run.mkdir();cache=tmp_path/'cache';cache.mkdir()
    (cache/'index.json').write_text('{}')
    for name,step in [('best_generated.pt',1),('last.pt',2)]:
        torch.save(dict(step=step,model_config={'fake':True},
            model_state_dict={'w':torch.tensor(float(step))}),run/name)
    originals={p.name:p.read_bytes() for p in run.glob('*.pt')}
    def evaluate(argv):
        snapshot=selector.load_checkpoint_file(argv[argv.index('--checkpoint')+1])
        step=snapshot['step']
        # Last genuinely wins the larger fixed validation cohort.
        report=dict(generation_validation=dict(selection_score=.7 if step==1 else .9,
                                               protocol_fingerprint='confirmation'))
        output=argv[argv.index('--output')+1]
        from pathlib import Path
        Path(output).write_text(json.dumps(report))
    monkeypatch.setattr(selector,'evaluate_main',evaluate)
    output=tmp_path/'confirmation'
    result=selector.main(['--run',str(run),'--cache',str(cache),'--output',str(output),
                          '--conditions','2','--repeats','2','--steps','2','--device','cpu'])
    assert result['selected']['step']==2
    assert result['selected']['score']>=min(r['score'] for r in result['ranking'])
    selected=selector.load_checkpoint_file(output/'best.pt')
    assert selected['step']==2 and selected['best_generation_score']==.9
    assert {p.name:p.read_bytes() for p in run.glob('*.pt')}==originals
    with pytest.raises(SystemExit):
        selector.main(['--run',str(run),'--cache',str(cache),'--output',str(output)])
