"""JAX's on-disk compile cache for so3lr's MD commands and `so3lr opt`, so that a start reuses
what earlier ones compiled. (Not `so3lr eval`: each structure it reads would add its own.)

On by default, in ~/.cache/so3lr/xla (``$XDG_CACHE_HOME``), at most ``MAX_BYTES``.
``SO3LR_COMPILE_CACHE=<dir>`` puts it elsewhere and ``SO3LR_COMPILE_CACHE=0`` (or no, off, false)
turns it off. A cache of the user's own (``JAX_COMPILATION_CACHE_DIR``,
``SO3LR_CPU_COMPILE_CACHE``) is left alone.
"""
import hashlib
import os
from pathlib import Path
import platform
import uuid

from .updates import cache_path

MAX_BYTES = 2 ** 30     # a system takes about 30 MB
OWN = 'so3lr-' + '[0-9a-f]' * 12    # the folders enable makes: other programs' JAX caches may lie beside them


def _cpu():
    """The CPU's model and features, and how many CPUs this process may use. JAX's keys hold none of
    it, and the machines of a cluster share a home directory: programs for the CPU run on its kind
    alone, and with their loops split for the CPUs they were compiled on (MD from programs
    compiled on 1 CPU was up to 1.7x slower on 32)."""
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count()
    try:
        first = Path('/proc/cpuinfo').read_text().split('\n\n')[0]
    except OSError:
        first = ''
    return '\n'.join([platform.machine(), str(cpus)] + [
        line for line in first.splitlines()
        if line.split(':')[0].strip() in ('model name', 'flags', 'CPU part', 'Features')])


def prune(root, max_bytes=MAX_BYTES):
    """Delete the entries unused the longest until those left take ``max_bytes``. Only files named
    as JAX names its entries, or the parts of one a killed run left, in so3lr's own folders:
    ``root`` may be a directory the user keeps other things in, another program's JAX cache among
    them."""
    entries = []
    for path in Path(root).glob(OWN + '/*-' + '[0-9a-f]' * 64 + '-cache*'):
        try:
            stat = path.stat()
        except OSError:             # another run deleted it
            continue
        entries.append((max(stat.st_atime, stat.st_mtime), stat.st_size, path))
    excess = sum(size for _, size, _ in entries) - max_bytes
    for _, size, path in sorted(entries):
        if excess <= 0:
            return
        try:
            path.unlink(missing_ok=True)    # deleted by another run: as good
        except OSError:
            continue
        excess -= size


def enable(environ=None):
    """Turn the cache on through JAX's environment variables; call it before JAX is imported.
    Returns its directory, or None where it stays off."""
    environ = os.environ if environ is None else environ
    choice = environ.get('SO3LR_COMPILE_CACHE', '').strip()
    if (choice.lower() in ('0', 'false', 'no', 'off') or environ.get('JAX_COMPILATION_CACHE_DIR')
            or environ.get('SO3LR_CPU_COMPILE_CACHE')):
        return None
    default = choice.lower() in ('', '1', 'true', 'yes', 'on')
    root = cache_path(environ, 'xla') if default else Path(choice).expanduser()
    path = root / f'so3lr-{hashlib.sha256(_cpu().encode()).hexdigest()[:12]}'
    try:
        path.mkdir(parents=True, exist_ok=True)
        if not os.access(path, os.W_OK):
            return None
        prune(root)
    except OSError:                 # no home directory, or a full or read-only one
        return None
    environ['JAX_COMPILATION_CACHE_DIR'] = str(path)
    # not XLA's own autotuning files beside JAX's entries: a run stops where it cannot write them
    # (a full disk), and JAX's entries hold their results already
    environ.setdefault('JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES', 'none')
    # JAX keeps only what took a second to compile; a start is mostly programs faster than that
    environ.setdefault('JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS', '0')
    return path


def write_whole_entries():
    """Have JAX write each entry of so3lr's cache beside its place and move it there complete. JAX
    writes in place and never replaces an entry, so one that a full disk or a killed run cut short
    would stay: every later run would fail to read it and compile its program again. An entry that
    is broken all the same is replaced by the first run that cannot read it. Call this before
    jax_md is imported, which compiles programs."""
    import jax
    if not Path(jax.config.jax_compilation_cache_dir or '').match(OWN):
        return
    try:
        from jax._src.lru_cache import LRUCache     # not public: JAX as it is where it has moved
        in_place = LRUCache.put
    except (ImportError, AttributeError):
        return

    def put(self, key, value):
        if self.eviction_enabled:       # $JAX_COMPILATION_CACHE_MAX_SIZE: JAX keeps books on its entries
            return in_place(self, key, value)
        entry = Path(self.path) / f'{key}-cache'
        part = entry.with_name(f'{entry.name}.{uuid.uuid4().hex[:8]}')
        try:
            part.write_bytes(value)
            part.replace(entry)
        except BaseException:
            part.unlink(missing_ok=True)
            raise

    LRUCache.put = put
