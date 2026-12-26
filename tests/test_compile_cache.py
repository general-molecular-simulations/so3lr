"""The so3lr command's on-disk compile cache (so3lr.cli.compile_cache)."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

from so3lr.cli import compile_cache

ROOT = Path(__file__).parents[1]
WATER = ROOT / 'tests' / 'test_data' / 'water_64.xyz'


def _entry(root, name, size, used):
    path = root / 'so3lr-0123456789ab' / f'jit_{name}-{name * 64}-cache'
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b'x' * size)
    os.utime(path, (used, 0))
    return path


@pytest.mark.parametrize('choice', [{}, {'SO3LR_COMPILE_CACHE': '1'}, {'SO3LR_COMPILE_CACHE': 'on'}])
def test_on_by_default_under_the_cache_directory(tmp_path, choice):
    env = {'XDG_CACHE_HOME': str(tmp_path), **choice}
    path = compile_cache.enable(env)
    assert path.is_dir() and path.parent == tmp_path / 'so3lr' / 'xla'
    assert env['JAX_COMPILATION_CACHE_DIR'] == str(path)
    assert env['JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS'] == '0'
    assert env['JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES'] == 'none'


def test_elsewhere_on_request(tmp_path):
    path = compile_cache.enable({'SO3LR_COMPILE_CACHE': str(tmp_path / 'mine')})
    assert path.is_dir() and path.parent == tmp_path / 'mine'


def test_a_folder_for_each_number_of_cpus(tmp_path, monkeypatch):
    """JAX would take a program compiled on 1 CPU for a run on 32, where it is slower."""
    env = {'XDG_CACHE_HOME': str(tmp_path)}
    paths = []
    for cpus in (1, 32, 32):
        monkeypatch.setattr(os, 'sched_getaffinity', lambda pid, cpus=cpus: set(range(cpus)), raising=False)
        paths.append(compile_cache.enable(dict(env)))
    assert paths[0] != paths[1] == paths[2]


@pytest.mark.parametrize('env', [
    {'SO3LR_COMPILE_CACHE': '0'},
    {'SO3LR_COMPILE_CACHE': 'off'},
    {'SO3LR_COMPILE_CACHE': 'False'},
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


def test_prune_deletes_the_entries_unused_longest_and_nothing_else(tmp_path):
    old, mid, new = (_entry(tmp_path, name, 100, used) for name, used in (('c', 10), ('b', 20), ('a', 30)))
    other = old.with_name('thesis-cache')
    other.write_bytes(b'x' * 1000)
    os.utime(other, (0, 0))
    compile_cache.prune(tmp_path, max_bytes=300)
    assert old.exists()
    compile_cache.prune(tmp_path, max_bytes=250)
    assert not old.exists() and mid.exists() and new.exists() and other.exists()


def test_prune_leaves_another_programs_jax_cache_alone(tmp_path):
    ours = _entry(tmp_path, 'a', 100, 20)
    theirs = [tmp_path / folder / f'jit_train-{"b" * 64}-cache' for folder in ('training', '0123456789ab')]
    for path in theirs:
        path.parent.mkdir()
        path.write_bytes(b'x' * 100)
        os.utime(path, (10, 10))
    compile_cache.prune(tmp_path, max_bytes=50)
    assert not ours.exists() and all(path.exists() for path in theirs)


def test_prune_counts_what_another_run_deleted(tmp_path, monkeypatch):
    first, second = (_entry(tmp_path, name, 100, used) for name, used in (('a', 10), ('b', 20)))
    unlink = Path.unlink

    def after_another_run(path, **kw):
        os.remove(path)
        unlink(path, **kw)

    monkeypatch.setattr(Path, 'unlink', after_another_run)
    compile_cache.prune(tmp_path, max_bytes=100)
    assert not first.exists() and second.exists()


def _start(tmp_path, before=''):
    """Start `so3lr nvt` without its simulation; the cache's files and what the terminal showed."""
    code = ('import sys\n'
            'from so3lr.cli import so3lr_cli as app\n'
            f'{before}'
            'app.run = lambda settings: None\n'
            f'sys.argv = ["so3lr", "nvt", "--input", {str(WATER)!r}, "--output", "a.xyz", "--overwrite"]\n'
            'app.main()\n')
    env = {**os.environ, 'SO3LR_COMPILE_CACHE': str(tmp_path / 'cc'), 'JAX_PLATFORMS': 'cpu',
           'PYTHONPATH': os.pathsep.join([str(ROOT), os.environ.get('PYTHONPATH', '')])}
    env.pop('JAX_COMPILATION_CACHE_DIR', None)
    out = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-3000:]
    return set((tmp_path / 'cc').glob('*/*')), out.stdout + out.stderr


def test_md_turns_it_on_before_jax_starts(tmp_path):
    """JAX reads the setting when it is imported: `so3lr nvt` fills the cache, and a second start
    adds nothing to it."""
    first, second = _start(tmp_path)[0], _start(tmp_path)[0]
    assert first and second == first


def test_a_full_disk_leaves_no_broken_entries_and_broken_ones_are_replaced(tmp_path):
    """The programs of jax_md's import, with room for the first 4,000 bytes of each file alone:
    the entries that do not fit are left out, not cut short. Entries broken in another way are
    written again by the next start. The terminal shows nothing of it."""
    full = ('import resource\n'
            'soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)\n'
            'setup = app.setup_logger\n'
            'def full_disk(*args):\n'
            '    resource.setrlimit(resource.RLIMIT_FSIZE, (4000, hard))\n'
            '    import so3lr.cli.so3lr_md\n'
            '    resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))\n'
            '    return setup(*args)\n'
            'app.setup_logger = full_disk\n')
    from jax._src.compilation_cache import decompress_executable
    some, shown = _start(tmp_path, before=full)
    entries, shown_later = _start(tmp_path)
    assert some and some < entries
    empty, cut, *_ = sorted(entries)
    empty.write_bytes(b'')
    cut.write_bytes(cut.read_bytes()[:-50])
    healed, shown_last = _start(tmp_path)
    assert healed == entries
    for path in healed:
        assert decompress_executable(path.read_bytes())
    assert 'persistent compilation cache' not in shown + shown_later + shown_last


def test_a_jax_that_moved_its_private_cache_class_still_starts(tmp_path):
    moved = ('setup = app.setup_logger\n'
             'def without_the_class(*args):\n'
             '    import jax._src.compilation_cache\n'
             '    sys.modules["jax._src.lru_cache"] = None\n'
             '    return setup(*args)\n'
             'app.setup_logger = without_the_class\n')
    entries, _ = _start(tmp_path, before=moved)
    assert entries          # written by JAX's own class
