"""CLI regression for optional V4 local geometry settings."""
import pytest

from radar_diffusion.train import _parse_args, main, checkpoint_model_config
from test_cli import _write_cache


def test_v4_local_options_remain_unspecified_for_old_runs():
    args = _parse_args(['--cache', 'cache', '--output', 'out'])
    assert args.v4_local_geometry is None
    assert args.v4_local_neighbors is None
    assert args.v4_local_gate_power is None


def test_old_v4_serialized_identity_is_preserved():
    from dataclasses import asdict
    from radar_diffusion.model_v4 import ModelConfigV4
    config = ModelConfigV4()
    expected = asdict(config)
    for key in ('local_geometry', 'local_neighbors', 'local_chunk_size', 'local_gate_power', 'noise_schedule'):
        expected.pop(key, None)
    assert checkpoint_model_config(config) == expected
    enabled = checkpoint_model_config(ModelConfigV4(local_geometry=True, noise_schedule='cosine'))
    assert enabled['local_geometry'] is True
    assert enabled['noise_schedule'] == 'cosine'


def test_v4_local_options_parse_explicit_values():
    args = _parse_args(['--cache', 'cache', '--output', 'out', '--architecture', 'v4',
                        '--v4-local-geometry', '--v4-local-neighbors', '8',
                        '--v4-local-chunk-size', '64', '--v4-local-gate-power', '3'])
    assert args.v4_local_geometry is True
    assert args.v4_local_neighbors == 8
    assert args.v4_local_chunk_size == 64
    assert args.v4_local_gate_power == 3
    disabled = _parse_args(['--cache', 'cache', '--output', 'out', '--no-v4-local-geometry'])
    assert disabled.v4_local_geometry is False


def test_local_options_reject_legacy_cache_instead_of_silently_ignoring(tmp_path):
    cache = tmp_path / 'cache'
    _write_cache(cache)
    with pytest.raises(ValueError, match='V4 options require'):
        main(['--cache', str(cache), '--output', str(tmp_path / 'out'),
              '--steps', '0', '--device', 'cpu', '--v4-local-geometry'])
