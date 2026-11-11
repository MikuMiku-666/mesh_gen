"""Selection and reporting use identical cohorts, repeats and RNG streams."""
import copy
import json

import numpy as np
import pytest
import torch

from radar_diffusion.data import collate_frames
from radar_diffusion.evaluation_protocol import (stratified_indices, sample_condition,
    generation_summary, condition_seed, DEFAULT_SEED)
from radar_diffusion.quality import generation_validation
from radar_diffusion.evaluate import main as evaluate_main
from radar_diffusion.train import main as train_main, load_model_checkpoint
from tools.compare_evaluations import compare_reports


@pytest.mark.parametrize('empty_prediction', [False, True])
def test_variable_count_cd_preserves_all_points_masks_and_world_scale(empty_prediction):
    from torch.utils.data import Dataset
    from types import SimpleNamespace
    from radar_diffusion.quality import generation_chamfer_validation

    class TestClouds(Dataset):
        cumulative = [3]
        index = dict(normalization=dict(xyz_scale=2.))

        def __len__(self):
            return 3

        def __getitem__(self, i):
            points = torch.zeros(513, 3)
            points[-1, 0] = 4.
            return dict(features=torch.full((1, 1), float(i + 1)), points=points,
                        counts=torch.tensor(513), center=torch.zeros(3),
                        sequence='one', frame_index=i)

    class ShiftedCloud(torch.nn.Module):
        config = SimpleNamespace(max_points=3)

        def sample(self, features, *, count_uniform, initial_noise, **kwargs):
            assert 'counts' not in kwargs
            counts = features[:, 0, 0].long()
            if empty_prediction:
                counts[counts != 2] = 0
            points = torch.zeros_like(initial_noise)
            points[..., 0] = 1.
            mask = torch.arange(3)[None, :] < counts[:, None]
            points[~mask] = 99.
            return dict(points=points, mask=mask, counts=counts)

    model = ShiftedCloud()
    result = generation_chamfer_validation(model, TestClouds(), torch.device('cpu'),
                                           samples=0, batch_size=2, steps=2)
    assert model.training
    assert result['conditions'] == 3 and result['generated_samples'] == 3
    expected = 4 * (1 + (512 + 9) / 513)
    assert result['chamfer_l2_m2'] == pytest.approx(expected)
    if empty_prediction:
        assert result['selection_score'] is None and result['empty_mismatches'] == 2
    else:
        assert result['selection_score'] == pytest.approx(-expected)
        assert [r['generated_point_count'] for r in result['condition_samples']] == [1, 2, 3]
    assert all(r['reference_point_count'] == 513 for r in result['condition_samples'])
    assert result['protocol']['split'] == 'test'


def test_squared_chamfer_chunks_retain_directional_point_weights():
    from radar_diffusion.metrics import batched_squared_chamfer

    generated = torch.zeros(1, 513, 3)
    generated[0, -1, 0] = 4.
    reference = torch.zeros(1, 2, 3)
    score = batched_squared_chamfer(generated, reference,
                                    torch.ones(1, 513, dtype=torch.bool),
                                    torch.ones(1, 2, dtype=torch.bool))
    assert score.item() == pytest.approx(16 / 513)


def test_test_selection_runs_at_each_epoch_with_no_validation_split(tmp_path, monkeypatch):
    from test_cli import _write_cache, _TinyConfig, _TinyGenerator
    from radar_diffusion import model as module, quality

    monkeypatch.setattr(module, 'ModelConfig', _TinyConfig)
    monkeypatch.setattr(module, 'SingleFrameGenerator', _TinyGenerator)
    scores = iter([-2., -1.])

    def evaluate(model, dataset, device, *args, **kwargs):
        assert dataset.names == ['test_a'] and kwargs['split'] == 'test'
        return dict(selection_score=next(scores), protocol_fingerprint='epoch_test_protocol')

    monkeypatch.setattr(quality, 'generation_validation', evaluate)
    cache, run = tmp_path / 'cache', tmp_path / 'run'
    _write_cache(cache)
    path = cache / 'index.json'
    index = json.loads(path.read_text())
    index['splits']['val'] = []
    path.write_text(json.dumps(index))
    train_main(['--cache', str(cache), '--output', str(run), '--device', 'cpu',
                '--width', '8', '--blocks', '1', '--heads', '2', '--inducing', '2', '--diffusion-steps', '4',
                '--epochs', '2', '--batch-size', '1', '--eval-every', '0',
                '--generation-eval-every', '0', '--generation-eval-each-epoch',
                '--generation-eval-split', 'test', '--generation-eval-steps', '2',
                '--preload-data', '--no-progress'])
    events = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    assert [r['step'] for r in events if r['split'] == 'test_generation'] == [2, 4]
    best = torch.load(run / 'best_generated.pt', map_location='cpu', weights_only=False)
    assert best['step'] == 4 and best['best_generation_score'] == -1.


def test_epoch_checkpoint_is_saved_before_generation_failure(tmp_path, monkeypatch):
    from test_cli import _write_cache, _TinyConfig, _TinyGenerator
    from radar_diffusion import model as module, quality

    monkeypatch.setattr(module, 'ModelConfig', _TinyConfig)
    monkeypatch.setattr(module, 'SingleFrameGenerator', _TinyGenerator)
    cache, run = tmp_path / 'cache', tmp_path / 'run'
    _write_cache(cache)

    def fail(*args, **kwargs):
        raise RuntimeError('generation failed')

    monkeypatch.setattr(quality, 'generation_validation', fail)
    with pytest.raises(RuntimeError, match='generation failed'):
        train_main(['--cache', str(cache), '--output', str(run), '--device', 'cpu',
                    '--width', '8', '--blocks', '1', '--heads', '2', '--inducing', '2',
                    '--diffusion-steps', '4', '--epochs', '2', '--batch-size', '1',
                    '--eval-every', '0', '--generation-eval-every', '0',
                    '--generation-eval-each-epoch', '--generation-eval-split', 'test',
                    '--generation-eval-steps', '2', '--no-progress'])
    checkpoint = torch.load(run / 'last.pt', map_location='cpu', weights_only=False)
    assert checkpoint['step'] == 2
    assert checkpoint['train_sampler_state']['epoch'] == 1


@pytest.mark.parametrize('append_fixed512', [False, True])
def test_midpoint_final_plan_runs_two_cohorts_and_never_selects_the_brief_monitor(tmp_path, monkeypatch,
                                                                              append_fixed512):
    from test_cli import _write_cache, _TinyConfig, _TinyGenerator
    from radar_diffusion import model as module, quality

    class ComparisonGenerator(_TinyGenerator):
        def __init__(self, config):
            super().__init__(config)
            self.config.architecture = 'radar_geometry_v2'

    monkeypatch.setattr(module, 'ModelConfig', _TinyConfig)
    monkeypatch.setattr(module, 'SingleFrameGenerator', ComparisonGenerator)
    cache, run = tmp_path / 'cache', tmp_path / 'run'
    _write_cache(cache)
    if append_fixed512:
        index_path = cache / 'index.json'
        index = json.loads(index_path.read_text())
        index['max_points'] = 512
        index_path.write_text(json.dumps(index))
        sequence_path = cache / 'train_a.npz'
        with np.load(sequence_path) as source:
            sequence = {key: source[key] for key in source.files}
        sequence['attributes'] = np.repeat(sequence['attributes'], 512, axis=0)
        sequence['offsets'] = np.array([0, 0, 512, 512], dtype=np.int64)
        np.savez(sequence_path, **sequence)
    calls = []

    def evaluate(model, dataset, device, **kwargs):
        calls.append(kwargs['samples'])
        assert not (run / 'best_generated.pt').exists()
        assert ('fixed512' in kwargs) == (append_fixed512 and kwargs['samples'] == 0)
        result = dict(selection_score=-.01 if kwargs['samples'] else -1.,
                    selection_metric='negative CD', chamfer_l2_m2=.01 if kwargs['samples'] else 1.,
                    conditions=1, protocol_fingerprint='brief' if kwargs['samples'] else 'full')
        if 'fixed512' in kwargs:
            result['mmwaveflow_fixed512'] = dict(test_marker=True)
        return result

    monkeypatch.setattr(quality, 'generation_chamfer_validation', evaluate)
    train_main(['--cache', str(cache), '--output', str(run), '--device', 'cpu',
                '--epochs', '4', '--batch-size', '1', '--width', '8', '--blocks', '1',
                '--heads', '2', '--inducing', '2', '--diffusion-steps', '4',
                '--eval-every', '0', '--generation-eval-every', '1', '--generation-eval-each-epoch',
                '--generation-eval-plan', 'midpoint-final', '--generation-eval-split', 'test',
                '--generation-selection-metric', 'chamfer-l2', '--generation-eval-samples', '128',
                '--generation-final-eval-samples', '0', '--generation-eval-steps', '2', '--no-progress']
               + (['--generation-final-mmwaveflow-512'] if append_fixed512 else []))
    assert calls == [128, 0]
    middle = torch.load(run / 'midpoint.pt', map_location='cpu', weights_only=False)
    best = torch.load(run / 'best_generated.pt', map_location='cpu', weights_only=False)
    assert middle['step'] == 4 and middle['midpoint_monitor']['selection_eligible'] is False
    assert best['step'] == 8 and best['best_generation_score'] == -1.
    events = [json.loads(line) for line in (run / 'metrics.jsonl').read_text().splitlines()]
    assert [r['step'] for r in events if r['split'] == 'test_generation_brief'] == [4]
    assert [r['step'] for r in events if r['split'] == 'test_generation'] == [8]
    if append_fixed512:
        final_report = json.loads((run / 'final_evaluation.json').read_text())
        assert final_report['step'] == 8 and final_report['weight_source'] == 'ema'
        assert final_report['mmwaveflow_fixed512'] == dict(test_marker=True)
    else:
        assert not (run / 'final_evaluation.json').exists()


class ToyDataset:
    def __init__(self):
        self.cumulative=[(i+1)*10 for i in range(31)]
    def __len__(self): return self.cumulative[-1]


def test_budget_is_exact_not_rounded_down_to_one_frame_per_sequence():
    dataset=ToyDataset()
    chosen=stratified_indices(dataset,32,DEFAULT_SEED)
    assert len(chosen)==len(set(chosen))==32
    assert len({i//10 for i in chosen})==31
    assert chosen==stratified_indices(dataset,32,DEFAULT_SEED)
    assert chosen!=stratified_indices(dataset,32,DEFAULT_SEED+1)


class VariableCountModel:
    def sample(self,features,steps,generator):
        count=int(features[0,0,0])
        points=torch.randn(1,count,3,generator=generator)
        return dict(points=points,mask=torch.ones(1,count,dtype=torch.bool),counts=torch.tensor([count]))


def item(name,count):
    return dict(features=torch.tensor([[float(count)]]),points=torch.zeros(1,3),
                counts=torch.tensor(1),center=torch.zeros(3),sequence=name,frame_index=7)


def test_per_condition_rng_survives_other_conditions_count_and_order_changes():
    model=VariableCountModel()
    batch=collate_frames([item('a',1),item('b',3)])
    other=collate_frames([item('b',3),item('a',5)])
    args=(2,DEFAULT_SEED,0,dict(xyz_scale=1.),[0,0,2.1],[0,0,-1])
    _,_,first,row=sample_condition(model,batch,1,*args)
    _,_,second,other_row=sample_condition(model,other,0,*args)
    np.testing.assert_array_equal(first,second)
    assert row['generation_seed']==other_row['generation_seed']
    assert condition_seed(DEFAULT_SEED,'b:7',0)!=condition_seed(DEFAULT_SEED,'b:7',1)


def test_sequence_macro_is_not_condition_macro_and_keeps_empty_success():
    rows=[]
    for sequence, identities, score in [('a',3,1.),('b',1,0.)]:
        for i in range(identities):
            for seed in range(2):
                rows.append(dict(sequence=sequence,condition_id=f'{sequence}:{i}',sample_id=seed,
                    reference_digest=str(i),reference_point_count=1,generated_point_count=1,
                    count_absolute_error=0,selection_f1_10cm=score,f1_10cm=score))
    summary=generation_summary(rows,2,DEFAULT_SEED,DEFAULT_SEED)
    assert summary['selection_score']==.5
    assert summary['spatial']['f1_10cm']['mean']==.75
    assert summary['conditions']==4 and summary['generated_samples']==8
    empty=item('empty',0); empty['points']=torch.empty(0,3); empty['counts']=torch.tensor(0)
    _,_,_,row=sample_condition(VariableCountModel(),collate_frames([empty]),0,2,DEFAULT_SEED,0,
                             dict(xyz_scale=1.),[0,0,2.1],[0,0,-1])
    assert row['f1_10cm'] is None
    assert row['selection_f1_10cm']==1.


def test_online_offline_match_and_changed_protocol_archives_previous_champion(tmp_path,monkeypatch):
    from test_cli import _write_cache,_TinyConfig,_TinyGenerator
    from radar_diffusion import model as module
    from radar_diffusion.data import RadarFrameDataset
    monkeypatch.setattr(module,'ModelConfig',_TinyConfig)
    monkeypatch.setattr(module,'SingleFrameGenerator',_TinyGenerator)
    cache=tmp_path/'cache'; _write_cache(cache)
    run=tmp_path/'run'
    common=['--cache',str(cache),'--output',str(run),'--device','cpu','--batch-size','1',
        '--width','8','--blocks','1','--heads','2','--inducing','2','--diffusion-steps','4',
        '--eval-every','1','--generation-eval-every','1','--generation-eval-samples','2',
        '--generation-eval-steps','2','--save-every','1','--no-progress']
    train_main(common+['--steps','2'])
    assert (run/'best_loss.pt').is_file()
    champion=torch.load(run/'best_generated.pt',map_location='cpu',weights_only=False)
    last=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
    rows=[json.loads(line) for line in (run/'metrics.jsonl').read_text().splitlines()]
    generation=[r for r in rows if r['split']=='val_generation']
    assert champion['best_generation_score']==max(r['selection_score'] for r in generation)
    assert champion['step']==next(r['step'] for r in generation
        if r['selection_score']==max(v['selection_score'] for v in generation))
    assert champion['best_generation_score']>=generation[-1]['selection_score']
    alias=torch.load(run/'best.pt',map_location='cpu',weights_only=False)
    assert alias['step']==champion['step']
    assert alias['generation_evaluation']['score']==champion['best_generation_score']
    assert (run/'training_status.json').is_file()
    assert (run/'selection_candidates.json').is_file()
    model,_,_=load_model_checkpoint(run/'last.pt',torch.device('cpu'))
    online=generation_validation(model,RadarFrameDataset(cache,'val'),torch.device('cpu'),
                                 samples=2,steps=2)
    paths=[]
    for batch_size in [1,3]:
        output=tmp_path/f'eval_{batch_size}.json';paths.append(output)
        evaluate_main(['--cache',str(cache),'--checkpoint',str(run/'last.pt'),
            '--max-examples','2','--batch-size',str(batch_size),'--sample-steps','2',
            '--one-nna-cd','--output',str(output),'--device','cpu'])
    a,b=[json.loads(p.read_text()) for p in paths]
    for offline in [a['generation_validation'],b['generation_validation']]:
        assert offline['protocol_fingerprint']==online['protocol_fingerprint']
        assert offline['selection_score']==online['selection_score']
        assert offline['set_level']==online['set_level']
        assert [{k:r[k] for k in online['condition_samples'][0]} for r in offline['condition_samples']] == online['condition_samples']
        payload = offline['one_nna_cd']
        assert payload['version'] == 'one_nna_cd_v2'
        assert payload['paired']['direction'] == 'lower_is_better'
        assert payload['unmatched']['direction'] == 'closer_to_chance_is_better'
        assert len(payload['paired']['draws']) == 2
        assert len(payload['unmatched']['draws']) == 2
        assert all(draw['accuracy'] is None for draw in payload['paired']['draws'])
        assert all(draw['accuracy'] is None for draw in payload['unmatched']['draws'])
    assert a['generation_validation']['one_nna_cd'] == b['generation_validation']['one_nna_cd']
    assert a['generation_validation']['condition_samples']==b['generation_validation']['condition_samples']
    comparison = compare_reports([a,b])
    assert comparison['paired_vs_first'][0]['sequence_macro_difference']==0.
    # The tiny val cohort has one frame, so set_level cannot be compared.
    assert online['set_level']['status']=='insufficient_conditions'
    assert comparison['set_level_version'] is None
    comparable=copy.deepcopy(a)
    comparable['generation_validation']['set_level']['status']='ok'
    assert compare_reports([comparable,copy.deepcopy(comparable)])['set_level_version']=='set_level_v2'
    different_band=copy.deepcopy(comparable)
    different_band['generation_validation']['set_level']['max_band_pairs'] += 1
    comparison = compare_reports([comparable,different_band])
    assert comparison['set_level_version'] is None
    assert comparison['paired_vs_first'][0]['sequence_macro_difference']==0.
    mismatch=copy.deepcopy(b);mismatch['generation_validation']['protocol_fingerprint']='wrong'
    with pytest.raises(ValueError,match='protocols differ'): compare_reports([a,mismatch])
    with pytest.raises(ValueError,match='Legacy'): compare_reports([{},{}])
    old_hash=last['best_generation_protocol']
    train_main(common+['--steps','3','--resume',str(run/'last.pt'),'--generation-eval-repeats','3'])
    archived=list(run.glob('best_generated.previous_protocol*.pt'))
    assert len(archived)==1
    old=torch.load(archived[0],map_location='cpu',weights_only=False)
    new=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
    assert old['best_generation_protocol']==old_hash
    assert new['best_generation_protocol']!=old_hash
    assert new['step']==3


@pytest.mark.parametrize('interval,scores,expected_step',[(1,[.8,.2],1),(3,[.8],2),(1,[.2,.8],2)])
def test_final_checkpoint_participates_but_never_overwrites_better_champion(tmp_path,monkeypatch,interval,scores,expected_step):
    from test_cli import _write_cache,_TinyConfig,_TinyGenerator
    from radar_diffusion import model as module, quality
    monkeypatch.setattr(module,'ModelConfig',_TinyConfig)
    monkeypatch.setattr(module,'SingleFrameGenerator',_TinyGenerator)
    best_score=max(scores)
    scores=iter(scores)
    monkeypatch.setattr(quality,'generation_validation',lambda *a,**k:
        dict(selection_score=next(scores),protocol_fingerprint='fixed_test_protocol'))
    cache=tmp_path/'cache';_write_cache(cache)
    run=tmp_path/'run'
    train_main(['--cache',str(cache),'--output',str(run),'--device','cpu','--steps','2',
        '--width','8','--blocks','1','--heads','2','--inducing','2','--diffusion-steps','4',
        '--eval-every','0','--generation-eval-every',str(interval),
        '--generation-eval-steps','2','--no-progress'])
    best=torch.load(run/'best_generated.pt',map_location='cpu',weights_only=False)
    last=torch.load(run/'last.pt',map_location='cpu',weights_only=False)
    assert best['step']==expected_step
    assert best['best_generation_score']==best_score
    assert last['step']==2
    alias=torch.load(run/'best.pt',map_location='cpu',weights_only=False)
    assert alias['step']==best['step']
