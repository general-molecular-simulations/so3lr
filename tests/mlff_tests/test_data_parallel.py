"""Data-parallel training (training.data_parallel) on simulated CPU devices.

The device count is fixed when JAX initialises, so all checks share one fresh
module-scoped interpreter with ``--xla_force_host_platform_device_count=4``.
"""

import json
import pathlib
import subprocess
import sys

import pytest

from tests.subprocess_env import so3lr_subprocess_env

NUM_DEVICES = 4
DRIVER = pathlib.Path(__file__).with_name('_data_parallel_driver.py')


@pytest.fixture(scope='module')
def dp_results(tmp_path_factory):
    """Run all simulated multi-device checks in one cold interpreter."""
    workdir = tmp_path_factory.mktemp('data_parallel')
    env = so3lr_subprocess_env({
        'XLA_FLAGS': f'--xla_force_host_platform_device_count={NUM_DEVICES}',
        'JAX_PLATFORMS': 'cpu',
    })
    result = subprocess.run(
        [sys.executable, str(DRIVER), str(NUM_DEVICES)],
        env=env, capture_output=True, text=True, timeout=900, cwd=str(workdir),
    )
    assert result.returncode == 0, result.stdout + result.stderr
    marker = [ln for ln in result.stdout.splitlines() if ln.startswith('DP_RESULTS:')]
    assert marker, result.stdout + result.stderr
    return json.loads(marker[-1].removeprefix('DP_RESULTS:'))


def test_data_parallel_step_matches_averaged_gradient_update(dp_results):
    """One batch per device == one update on the averaged gradient (Adam and Muon);
    the same batch on every device == the single-device training step."""
    assert dp_results['step'] == 'OK', dp_results['step']


def test_fit_from_iterator_data_parallel_matches_single_device(dp_results):
    """fit_from_iterator(data_parallel=True) on n batches per step reproduces a
    single-device run on the averaged batches, writes single-device checkpoints,
    resumes from them, and refuses a resume on another device count or an epoch
    with fewer batches than devices."""
    assert dp_results['fit'] == 'OK', dp_results['fit']
