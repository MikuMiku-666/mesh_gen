import json
from pathlib import Path

from radar_diffusion.prepare_latent_flow_rf import _identity, _reuse


def test_reuse_requires_matching_motion_calibration_and_timestamps(tmp_path, monkeypatch):
    old = tmp_path / 'old'
    new = tmp_path / 'new'
    old.mkdir()
    new.mkdir()
    for root in (old, new):
        (root / 'smpl.json').write_text('{"frames": []}', encoding='utf-8')
    model = tmp_path / 'smpl.pkl'
    model.write_bytes(b'model')
    calibration = {'origin': [0, 0, 2.404]}
    prior = tmp_path / 'prior'
    prior.mkdir()
    previous_plan = (old / 'smpl.json', old / 'capture.csv', calibration)
    (prior / 'export.json').write_text(json.dumps(_identity(previous_plan, model, None)), encoding='utf-8')
    (prior / 'frames.jsonl').write_text('{"timestamp": "1.00"}\n{"timestamp": "2"}\n', encoding='utf-8')
    (prior / 'points.csv').touch()
    (prior / 'config.json').touch()

    capture = new / 'capture.csv'
    capture.write_text('1,changed,gt\n2.0,changed,gt\n', encoding='utf-8')
    plan = (new / 'smpl.json', capture, calibration)
    target = tmp_path / 'output' / 'sequence'
    links = []
    monkeypatch.setattr(Path, 'symlink_to', lambda path, source, **_: links.append((path, source)))
    assert _reuse(target, prior, plan, model, None)
    assert links == [(target, prior.resolve())]

    assert not _reuse(target, prior, (*plan[:2], {'origin': [0, 0, 2.275]}), model, None)
    capture.write_text('1,changed,gt\n2.1,changed,gt\n', encoding='utf-8')
    assert not _reuse(target, prior, plan, model, None)
    capture.write_text('1,changed,gt\n2,changed,gt\n', encoding='utf-8')
    (new / 'smpl.json').write_text('{"frames": [1]}', encoding='utf-8')
    assert not _reuse(target, prior, plan, model, None)
