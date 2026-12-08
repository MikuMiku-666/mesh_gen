import os
from pathlib import Path
import subprocess
import sys

import pytest

from radar_diffusion import fmcw
from radar_diffusion.rd_init import verify_rd_grid
from radar_diffusion.sampling_grid import SamplingGridConfig


REPO = Path(__file__).resolve().parents[1]
MMFI_VELOCITY_STEP = 0.6043490171432495


def _probe(statement, **environment):
    env = dict(os.environ, PYTHONPATH=str(REPO), **environment)
    return subprocess.run([sys.executable, '-c', statement], cwd=REPO, env=env,
                          capture_output=True, text=True)


def test_default_velocity_step_is_the_hardware_step():
    expected = fmcw.C / (2 * fmcw.START_HZ * fmcw.TX * fmcw.CHIRP_PERIOD * fmcw.SLOW)
    assert fmcw.VELOCITY_STEP == pytest.approx(expected)


def test_velocity_step_env_override_applies_everywhere():
    probe = _probe('import radar_diffusion.fmcw as f, radar_diffusion.sampling_grid as s;'
                   'print(f.VELOCITY_STEP, s.SamplingGridConfig((0., 0., 0.)).doppler_step_mps)',
                   MESH_GEN_VELOCITY_STEP=str(MMFI_VELOCITY_STEP))
    assert probe.returncode == 0, probe.stderr
    step, grid_step = (float(value) for value in probe.stdout.split())
    assert step == pytest.approx(MMFI_VELOCITY_STEP)
    assert grid_step == pytest.approx(MMFI_VELOCITY_STEP)


@pytest.mark.parametrize('value', ['0', '-1', 'nan', 'not-a-number'])
def test_invalid_velocity_step_override_is_rejected(value):
    probe = _probe('import radar_diffusion.fmcw', MESH_GEN_VELOCITY_STEP=value)
    assert probe.returncode != 0
    assert 'MESH_GEN_VELOCITY_STEP' in probe.stderr


def test_sampling_grid_default_keeps_hardware_step_without_override():
    assert SamplingGridConfig((0., 0., 0.)).doppler_step_mps == pytest.approx(fmcw.VELOCITY_STEP)


def test_verify_rd_grid_accepts_matching_and_legacy_indices():
    verify_rd_grid({})
    verify_rd_grid({'grid': dict(range_bins=128, doppler_bins=128, zero_doppler_bin=64,
                                 range_step_m=fmcw.RANGE_STEP,
                                 velocity_step_mps=fmcw.VELOCITY_STEP)})


@pytest.mark.parametrize('field,value', [
    ('velocity_step_mps', MMFI_VELOCITY_STEP),
    ('range_step_m', fmcw.RANGE_STEP * 2),
    ('doppler_bins', 64),
    ('zero_doppler_bin', 32),
    ('range_bins', 256),
])
def test_verify_rd_grid_rejects_a_cache_built_on_another_grid(field, value):
    grid = dict(range_bins=128, doppler_bins=128, zero_doppler_bin=64,
                range_step_m=fmcw.RANGE_STEP, velocity_step_mps=fmcw.VELOCITY_STEP)
    grid[field] = value
    with pytest.raises(ValueError, match='RD cache grid differs'):
        verify_rd_grid({'grid': grid})
