import importlib
import json

import pytest
import torch

from radar_diffusion.train import load_checkpoint_file
from radar_diffusion.vqvae2_lr import CodecLRScheduler, LR_DEFAULTS
from radar_diffusion.physics_condition import prepare_training_cache
from test_physics_training_cache import fixture


def settings(**overrides):
    return LR_DEFAULTS | dict(lr=1., min_lr=.1, warmup_steps=2) | overrides


def test_warmup_cosine_endpoints_and_plateau_composition():
    schedule = CodecLRScheduler(settings(), 6)
    assert [schedule.rate(i) for i in range(6)] == pytest.approx([.5, 1., 1., .775, .325, .1])
    assert schedule.rate(100) == .1
    schedule = CodecLRScheduler(settings(lr_plateau=True, lr_plateau_patience=2), 6)
    assert not schedule.observe(1., 1) and schedule.best is None
    assert not schedule.observe(1., 2)
    assert not schedule.observe(float('nan'), 3) and schedule.bad_validations == 0
    assert not schedule.observe(1., 3)
    assert schedule.observe(1., 4)
    assert schedule.rate(4) == pytest.approx(.1625)
    assert schedule.rate(5) == .1
    assert schedule.reductions == 1


def test_plateau_only_patience_improvement_and_floor():
    schedule = CodecLRScheduler(settings(lr_schedule='constant', warmup_steps=0,
        lr_plateau=True, lr_plateau_patience=2, lr_plateau_threshold=.01, min_lr=.2), 100)
    assert not schedule.observe(1., 1)
    assert not schedule.observe(.995, 2)  # Less than the required relative improvement.
    assert schedule.observe(1.01, 3)
    assert schedule.rate(3) == .5
    assert not schedule.observe(.9, 4) and schedule.bad_validations == 0
    for step in range(5, 40):
        schedule.observe(.9, step)
    assert schedule.rate(40) == .2
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(()))], lr=1.)
    assert schedule.apply(optimizer, 40) == optimizer.param_groups[0]['lr'] == .2


def test_scheduler_state_restores_patience_and_cosine_horizon():
    data = settings(lr_plateau=True, lr_plateau_patience=2)
    schedule = CodecLRScheduler(data, 8)
    schedule.observe(1., 2)
    schedule.observe(1., 3)
    restored = CodecLRScheduler(data, 8)
    restored.load_state_dict(schedule.state_dict())
    assert restored.observe(1., 4) == schedule.observe(1., 4)
    assert restored.state_dict() == schedule.state_dict()
    with pytest.raises(ValueError, match='original total training duration'):
        CodecLRScheduler(data, 9).load_state_dict(schedule.state_dict())
    with pytest.raises(ValueError, match='requires saved LR scheduler state'):
        restored.load_state_dict(None)
    legacy = CodecLRScheduler(settings(lr_schedule='constant', warmup_steps=0, min_lr=0), 2)
    legacy.load_state_dict(None)
    assert legacy.rate(1) == 1.


@pytest.mark.parametrize('change', [dict(min_lr=2.), dict(warmup_steps=-1),
    dict(lr_plateau_patience=0), dict(lr_plateau_factor=1.), dict(lr_plateau_factor=float('nan')),
    dict(lr_plateau_threshold=float('nan'))])
def test_invalid_schedule_options(change):
    with pytest.raises(ValueError, match='invalid learning-rate'):
        CodecLRScheduler(settings(**change), 8)


def test_scheduled_training_resume_is_identical(fixture, tmp_path, monkeypatch):
    module = importlib.import_module('radar_diffusion.train_vqvae2')
    geometry, physics, cache = fixture
    prepare_training_cache(geometry, physics, cache)
    common = ['--cache', str(cache), '--device', 'cpu', '--steps', '6', '--batch-size', '2',
        '--eval-every', '1', '--save-every', '1', '--log-every', '1', '--validation-clips', '1',
        '--clip-frames', '3', '--context-frames', '6', '--count-levels', '2', '4', '8', '--coarse-points', '4',
        '--width', '12', '--heads', '3', '--point-width', '12', '--point-groups', '3',
        '--point-depths', '1', '1', '1', '--top-slots', '2', '--bottom-slots', '4',
        '--latent-dim', '8', '--top-codes', '8', '--bottom-codes', '16',
        '--lr-schedule', 'cosine', '--warmup-steps', '2', '--min-lr', '.00002',
        '--lr-plateau', '--lr-plateau-patience', '1']
    evaluate, save = module.evaluate_reconstruction, module._atomic_torch_save

    def constant_validation(*args, **kwargs):
        report = evaluate(*args, **kwargs)
        report['losses']['reconstruction'] = 1.
        return report

    def interrupt_after_save(payload, path):
        save(payload, path)
        if path.name == 'last.pt' and payload['step'] == 3:
            raise RuntimeError('simulated interruption after checkpoint')

    monkeypatch.setattr(module, 'evaluate_reconstruction', constant_validation)
    output = tmp_path / 'resumed'
    monkeypatch.setattr(module, '_atomic_torch_save', interrupt_after_save)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        module.main([*common, '--output', str(output)])
    monkeypatch.setattr(module, '_atomic_torch_save', save)
    for changed in (['--steps', '7'], ['--eval-every', '2'], ['--min-lr', '.00001']):
        with pytest.raises(ValueError, match='duration|validation interval|same codec'):
            module.main([*common, '--output', str(output), '--resume', str(output / 'last.pt'), *changed])
    module.main([*common, '--output', str(output), '--resume', str(output / 'last.pt')])
    uninterrupted = tmp_path / 'uninterrupted'
    module.main([*common, '--output', str(uninterrupted)])
    resumed = load_checkpoint_file(output / 'last.pt')
    direct = load_checkpoint_file(uninterrupted / 'last.pt')
    for name, value in resumed['model_state_dict'].items():
        torch.testing.assert_close(value, direct['model_state_dict'][name], rtol=0, atol=0)
    assert resumed['lr_scheduler_state_dict'] == direct['lr_scheduler_state_dict']
    assert resumed['lr_scheduler_state_dict']['reductions'] > 0
    def lr_rows(directory):
        return [(r['step'], r['lr']) for r in map(json.loads, (directory / 'train.jsonl').read_text().splitlines())]
    assert lr_rows(output) == lr_rows(uninterrupted)
    reports = list(map(json.loads, (output / 'validation.jsonl').read_text().splitlines()))
    assert reports[2]['lr_reduced_on_plateau']
    assert reports[-1]['lr_next'] == .00002
