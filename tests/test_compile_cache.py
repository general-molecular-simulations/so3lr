"""The so3lr command's on-disk compile cache (so3lr.cli.compile_cache)."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

from so3lr.cli import compile_cache

ROOT = Path(__file__).parents[1]
WATER = ROOT / 'tests' / 'test_data' / 'water_64.xyz'


def _entry(root, name, size, age):
    path = root / 'cpu' / f'jit_{name}-{name * 64}-cache'
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b'x' * size)
    os.utime(path, (1e9 - age, 1e9 - age))
    return path


def test_on_by_default_under_the_cache_directory(tmp_path):
    env = {'XDG_CACHE_HOME': str(tmp_path)}
    path = compile_cache.enable(env)
    assert path.is_dir() and path.parent == tmp_path / 'so3lr' / 'xla'
    assert env['JAX_COMPILATION_CACHE_DIR'] == str(path)
    assert env['JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS'] == '0'


def test_elsewhere_on_request(tmp_path):
    path = compile_cache.enable({'SO3LR_COMPILE_CACHE': str(tmp_path / 'mine')})
    assert path.is_dir() and path.parent == tmp_path / 'mine'


@pytest.mark.parametrize('env', [
    {'SO3LR_COMPILE_CACHE': '0'},
    {'JAX_COMPILATION_CACHE_DIR': '/theirs'},
    {'SO3LR_CPU_COMPILE_CACHE': '/theirs'},
])
def test_off_on_request_and_beside_a_cache_of_the_users_own(tmp_path, env):
    env = {'XDG_CACHE_HOME': str(tmp_path), **env}
    before = dict(env)
    assert compile_cache.enable(env) is None
    assert env == before and not list(tmp_path.iterdir())


def test_a_directory_that_cannot_be_made_leaves_it_off(tmp_path):
    (tmp_path / 'file').write_text('')
    env = {'SO3LR_COMPILE_CACHE': str(tmp_path / 'file')}
    assert compile_cache.enable(env) is None
    assert 'JAX_COMPILATION_CACHE_DIR' not in env


def test_prune_deletes_the_oldest_entries_and_nothing_else(tmp_path):
    old, mid, new = (_entry(tmp_path, n, 100, age) for n, age in (('a', 30), ('b', 20), ('c', 10)))
    other = tmp_path / 'cpu' / 'thesis-cache'
    other.write_bytes(b'x' * 1000)
    os.utime(other, (0, 0))
    compile_cache.prune(tmp_path, max_bytes=300)
    assert old.exists()
    compile_cache.prune(tmp_path, max_bytes=250)
    assert not old.exists() and mid.exists() and new.exists() and other.exists()


def test_md_turns_it_on_before_jax_starts(tmp_path):
    """`so3lr nvt` sets it before JAX is imported: a second start reads all the first compiled."""
    code = (
        'import sys\n'
        'from so3lr.cli import so3lr_cli as app\n'
        'seen = []\n'
        'enable = app.compile_cache.enable\n'
        'def spy():\n'
        '    assert "jax" not in sys.modules\n'
        '    enable()\n'
        '    from jax import monitoring\n'
        '    monitoring.register_event_listener(lambda name, **kw: seen.append(name.split("/")[-1]))\n'
        'app.compile_cache.enable = spy\n'
        'app.run = lambda settings: print("CACHE", seen.count("cache_hits"), seen.count("cache_misses"))\n'
        f'sys.argv = ["so3lr", "nvt", "--input", {str(WATER)!r}, "--output", "a.xyz", "--overwrite"]\n'
        'app.main()\n')
    env = {**os.environ, 'SO3LR_COMPILE_CACHE': str(tmp_path / 'cc'), 'JAX_PLATFORMS': 'cpu',
           'PYTHONPATH': os.pathsep.join([str(ROOT), os.environ.get('PYTHONPATH', '')])}
    env.pop('JAX_COMPILATION_CACHE_DIR', None)
    counts = []
    for _ in range(2):
        out = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, env=env, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr[-3000:]
        counts.append([int(n) for n in out.stdout.split('CACHE')[1].split()[:2]])
    (hits, misses), (hits2, misses2) = counts
    assert misses > 0
    assert (hits2, misses2) == (hits + misses, 0)
