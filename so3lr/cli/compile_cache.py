"""JAX's on-disk compile cache for so3lr's MD commands and `so3lr opt`, so that a start reuses
what earlier ones compiled: most of the start-up of a repeated or restarted run, and the parts
every system shares of a new one. (Not `so3lr eval`: each structure it reads would add its own.)

On by default, in ~/.cache/so3lr/xla (``$XDG_CACHE_HOME``), at most ``MAX_BYTES``.
``SO3LR_COMPILE_CACHE=<dir>`` puts it elsewhere and ``SO3LR_COMPILE_CACHE=0`` turns it off. A
cache of the user's own (``JAX_COMPILATION_CACHE_DIR``, ``SO3LR_CPU_COMPILE_CACHE``) is left
alone. JAX's keys hold the program, the compiler's version and options and the GPU, so an
update or another GPU compiles anew.
"""
import hashlib
import os
from pathlib import Path
import platform
import re

MAX_BYTES = 2 ** 30     # a system takes about 30 MB


def _cpu():
    """The CPU's model and features: programs for the CPU run on its kind alone, and the
    machines of a cluster share a home directory."""
    try:
        first = Path('/proc/cpuinfo').read_text().split('\n\n')[0]
    except OSError:
        return platform.machine()
    return '\n'.join(line for line in first.splitlines()
                     if line.split(':')[0].strip() in ('model name', 'flags', 'CPU part', 'Features'))


def prune(root, max_bytes=MAX_BYTES):
    """Delete the entries written first until those left take ``max_bytes``. Only files named as
    JAX names its entries: ``root`` may be a directory the user keeps other things in."""
    entries = []
    for path in Path(root).glob('*/*-cache'):
        if re.search(r'-[0-9a-f]{64}-cache$', path.name):
            try:
                stat = path.stat()
            except OSError:         # another run deleted it
                continue
            entries.append((stat.st_mtime, stat.st_size, path))
    excess = sum(size for _, size, _ in entries) - max_bytes
    for _, size, path in sorted(entries):
        if excess <= 0:
            return
        try:
            path.unlink()
        except OSError:
            continue
        excess -= size


def enable(environ=None):
    """Turn the cache on through JAX's environment variables; call it before JAX is imported.
    Returns its directory, or None where it stays off."""
    environ = os.environ if environ is None else environ
    choice = environ.get('SO3LR_COMPILE_CACHE', '').strip()
    if choice == '0' or environ.get('JAX_COMPILATION_CACHE_DIR') or environ.get('SO3LR_CPU_COMPILE_CACHE'):
        return None
    cache = environ.get('XDG_CACHE_HOME') or os.path.join(os.path.expanduser('~'), '.cache')
    root = Path(choice).expanduser() if choice else Path(cache) / 'so3lr' / 'xla'
    path = root / hashlib.sha256(_cpu().encode()).hexdigest()[:12]
    try:
        path.mkdir(parents=True, exist_ok=True)
        if not os.access(path, os.W_OK):
            return None
        prune(root)
    except OSError:                 # no home directory, or a full or read-only one
        return None
    environ['JAX_COMPILATION_CACHE_DIR'] = str(path)
    # JAX keeps only what took a second to compile; a start is mostly programs faster than that
    environ.setdefault('JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS', '0')
    return path
