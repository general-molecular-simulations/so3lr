"""SO3LR on CPUs: the CPU engine.

The flash engine's model (radial filters as cubic Hermite tables of r, layer 0 on element-pair
tables, the long range's tabulated electrostatics and dispersion, PME) with its energy, forces and
dE/d(strain) from C++/OpenMP kernels that XLA calls through its FFI on the host (``so3lr/flash/cpp``):
one jitted program a call (the neighbour rows, the layers, the heads, the long range, the PME
meshes, and their backward passes, which are written by hand). Where the kernels do not build,
the same model runs as jnp ops (kernels="jax", far slower; "auto" falls back to it, "cpp" raises).

It runs from

* the command line: ``so3lr nve|nvt|nvt-langevin|npt|opt ... --engine cpu`` (``flash.md.CpuEngine``:
  the flash engine's MD and FIRE loops, one force call a step);
* Python: ``So3lrEngine(numbers, engine="cpu")`` (``so3lr.engine``), or this class::

      eng = CpuSO3LR(params, statics, z, box, positions=R0)   # params, statics: loader.load_params
      energy, forces = eng.energy_forces(R)                   # eV, eV/A
      energy, forces, dE_dstrain = eng.energy_forces_strain(R)

It takes boxes of any shape and orientation at least twice the larger cutoff across, between every
pair of opposite faces (its rows hold one image of each partner, the minimum image), or free space
(box None); the long range in real space or with
PME or P3M (not Ewald); float32, float64, or a float32 model around float64 positions (mixed).
energy_forces (MD) runs a compiled call of its own that does not differentiate by the strain,
energy_forces_strain (NPT, stress) one that does. Rows that fill up widen (one compile). Its
energy and forces are so3lr's: float64 matches the neighbour-list model to rounding; the float32
model's results do not depend on the threads for two or more threads (the same bits across
multi-thread counts, while single-thread runs can differ by ~1e-6 eV/A), while float64 calls
differ in the last bits from call to call (forces ~1e-15 relative).

Building: the kernels are compiled with the system's C++ compiler on first use (a few
minutes; cached by source, flags, compiler, CPU model and JAX version: ``cpp``). They need C++17:
GCC 11 or newer with OpenMP on Linux (cpp.MIN_GCC; RHEL 8's system g++ 8.5 does not build them),
or Apple clang on macOS (which uses a native C++ thread pool with ARM NEON and, on M4/M5+ chips,
SME2 FP32/FP64 matrix acceleration; no Homebrew or external libomp required).

Before JAX starts: import this module (or build So3lrEngine(engine="cpu")) before any JAX
computation in the process, or set MALLOC_ARENA_MAX=1. It caps glibc's malloc arenas at one
(cpp.single_arena), without which each call's scratch (~80 KiB an atom) is mmapped and
munmapped every call (~40% of an MD step at 1.5k-12k atoms). The CLI does it for --engine cpu
(``check.prepare_cpu_engine``), and also runs JAX on its CPU backend there.

Threads (the team): at most one per 16 atoms and $SO3LR_CPU_THREADS (default: the physical cores
the process may run on; from 65536 atoms all its CPUs); on one socket or all of them
($SO3LR_CPU_SOCKETS: auto starts on one socket below 150 atoms per core of all the sockets, else
on all, and times the other team, and on two sockets both keep modes of the attention, over a few
calls, then keeps the fastest); a team smaller than the cores is pinned to the first of them
(one socket's, its chiplets in a row) unless $SO3LR_CPU_THREADS is set below the cores (a node
shared with other processes: left to the scheduler).

Environment variables, for users:

  SO3LR_CPU_THREADS        the kernels' threads (above)
  SO3LR_CPU_SOCKETS        auto (default), rule (auto's start, not timed), 1, all
  SO3LR_CPU_PIN            1 (default), 0 (no pinning), compact (pin even below the cores)
  SO3LR_CPU_INTERLEAVE     through the CLI, where the CPUs span several NUMA nodes: auto (default:
                           pages interleaved over the first socket's nodes below 64 atoms per core,
                           over all nodes up to 32768 atoms, first touch from there and where a
                           socket spans fewer than four nodes), socket, all,
                           0 (first touch; cpp.numa_interleave)
  SO3LR_CXX                the C++ compiler (default g++, then c++)
  SO3LR_CPU_CACHE          where the built kernels go (default ~/.cache/so3lr/flash_cpu)
  SO3LR_CPU_COMPILE_CACHE  a directory for JAX's persistent compilation cache (opt-in): a new
                           process's first call skips most compiles (3.5 -> 1.6 s at 42 atoms)
  SO3LR_CPU_KEEP_MEMORY    0: leave glibc's malloc as it is (default: freed memory is kept,
                           one arena)
  MALLOC_ARENA_MAX=1       where JAX starts before this module is imported (above)
  OMP_WAIT_POLICY, GOMP_SPINCOUNT
                           PASSIVE and 10000 unless set (OpenMP's threads spin briefly, then
                           sleep between calls)

Developer knobs (the defaults are the measured best; for experiments and the tests):

  SO3LR_CPU_ATOMS_PER_THREAD  at most one thread per this many atoms (16)
  SO3LR_CPU_ATTN           the attention's path: auto (default: hybrid for >=8192 atoms on
                           >=16 threads, or >=8 threads with SME2, or >=32768 atoms on two
                           sockets, else gather), gather, hybrid
  SO3LR_ATTN_HALO_ATOMS    where auto takes hybrid on two sockets (32768)
  SO3LR_ATTN_HYBRID_ATOMS, SO3LR_ATTN_HYBRID_PER_THREAD, SO3LR_ATTN_HYBRID_THREADS
                           where auto takes hybrid (8192 atoms, 128 atoms/thread, 8 threads with
                           SME2 else 16)
  SO3LR_CPU_TABLE_INTERVALS, SO3LR_CPU_PAIR_INTERVALS
                           cubic Hermite table intervals (default 512 / 2048 in float32,
                           4096 / 16384 in float64)
  SO3LR_ATTN_RPT, SO3LR_ATTN_RANGES
                           the hybrid schedule's ranges per thread, or in all
  SO3LR_CPU_SERIAL         auto (default: from 4096 atoms, or 1024 on a pinned subset of the cores),
                           server, off: the kernels on the library's own thread (serial.cc)
  SO3LR_CPU_SERVER_HOME, SO3LR_CPU_SERVER_SPIN
                           0: that thread not kept on the team's first CPU; its spins
  SO3LR_PME_FFT_SERIAL     PME meshes of fewer points run their FFTs on one thread (32768)
  SO3LR_CPU_SME            1 (default): use ARMv9 SME2 FP32/FP64 kernels where supported;
                           0/false/off/no: NEON
  SO3LR_MAC_SPIN_US        pre-sleep spin window in microseconds for the macOS thread pool (35)
  SO3LR_CPU_FLAGS          extra compiler flags (a library of their own)
"""
from __future__ import annotations

import functools
import os
import time
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp

from .cell import box_matrix, box_numbers, standard_cell, widths
from .check import CpuBoxLimitError, cpu_box_problem as box_problem
from .cpp import compile_cache, single_arena

single_arena()          # before anything starts JAX's CPU client (cpp.single_arena: 40% of an MD step)
compile_cache()         # $SO3LR_CPU_COMPILE_CACHE: JAX's persistent compilation cache (opt-in)

from so3lr.mlff.nn.embed.embed_sparse import PAIR_FLOOR_WIDTH  # noqa: E402
from so3lr.mlff.utils.kspace_utils import net_force_weights, remove_net_force_array  # noqa: E402
from . import engine as E  # noqa: E402

ROW_HEADROOM = 1.10           # partners per row allowed over the most found when a row is sized
ROW_MULTIPLE = 4
ATOMS_PER_THREAD = 16       # the kernels' threads: at most one per this many atoms (42 atoms: ~40% faster a call on
# 3 threads than on 32; 192 atoms ~20% faster on 12 threads than on 8. With one-socket teams 1.5k water got ~25%
# faster from 16 to 32 threads of one CPU, and stayed level from 32 to 64 on another)
TWO_SOCKET_ATOMS = 150      # start on one socket below this many atoms per core of all of them (team): the
# crossover is the CPU's (12k water MD steps: one socket ~20% faster than both on one two-socket node, both ~20%
# faster on another; 41k: both ~20% faster on either), so the calls time the other team (CpuSO3LR._tune);
# this only sets where single points and short runs start
TUNE_ATOMS = 65536          # the two teams timed (CpuSO3LR._tune) up to this many atoms (above, all sockets were
                            # 20-37% faster on both CPUs tried: 41k, 98k; the timing cost 0.3-0.75 s there)
TUNE_CALLS = 3              # calls timed per team, after one call to settle in
TUNE_WARM = 4               # the first calls (the compile's and the next three) not timed: the start's
                            # first timed calls were 3-9% slower than its steady state (12k T-M), which made
                            # the tuner take the other keep 1 run in 3
TUNE_MARGIN = 0.03          # the other team taken when its median call is at least this much faster
SMT_ATOMS = 65536           # from here the threads are the CPUs (both hardware threads of a core; _workers)
COMPACT_MIN = 32            # pin.h's: smaller teams are not pinned to the first cores
ARENA_ATOMS = 800           # from here a call's scratch passes 64 MiB, the most a thread's own malloc arena holds
# Cubic Hermite table intervals in float32: finer grids (4096/16384) suffer (f0 - f1)/h
# cancellation in float32 Hermite derivatives and spill L2/L3 (~8-16 MiB/layer); 512/2048
# reduces float32 force error 3-9x while shrinking the radial tables 8x (float64 keeps
# engine.TABLE_INTERVALS / PAIR_INTERVALS for ~1e-15 accuracy).
TABLE_INTERVALS_F32 = 512
PAIR_INTERVALS_F32 = 2048
_GAMMA_FIT = (-0.00433008, 0.24428889, 0.04125273, -0.00078893)    # so3lr's gamma(R_vdW) cubic
_WARNED = {}


def _checked_box(box, cutoff, lr_cutoff):
    """(cell.py's three or six numbers, float64, the rotation into their frame or None) of a box
    (lattice vectors as rows, or the sides of an orthorhombic one), checked; (None, None) for free
    space (None)."""
    if box is None:
        return None, None
    arr = np.asarray(box, np.float64)
    why = box_problem(arr, cutoff, lr_cutoff)
    if why:
        raise CpuBoxLimitError(
            f"CPU engine: {why}. Use --engine flash or --engine standard, or a smaller --lr-cutoff.")
    if arr.shape == (3,):
        return arr.copy(), None
    H, rot = standard_cell(arr)
    return np.array(box_numbers(H)), rot


def _fractional(R, L):
    """Positions R in the box of numbers L, in units of its lattice vectors."""
    return R / L if L.size == 3 else R @ np.linalg.inv(box_matrix(L))


def _spatial_order(R, L, cell):
    """Atoms by the 3D Hilbert curve index (Skilling 2004) of their cells (cell-wide, the box's
    (its numbers L) or the positions' bounding box), stable within a cell. Continuous distance-1
    steps eliminate Morton's octant jump discontinuities, shrinking cross-range halo surfaces
    ~25-35% and improving partner cache locality."""
    if L is not None:
        x = np.mod(R, L) / L if L.size == 3 else np.mod(_fractional(R, L), 1.0)
        nc = np.maximum(np.floor(np.array(widths(L)) / cell), 1)
    else:
        lo, hi = R.min(0), R.max(0)
        ext = np.maximum(hi - lo, 1e-9)
        x = (R - lo) / ext
        nc = np.maximum(np.ceil(ext / cell), 1)
    c = np.minimum((x * nc).astype(np.int64), (nc - 1).astype(np.int64))
    c = np.minimum(c, 1023)

    def spread(v):                       # 10 bits -> every third of 30
        v = v.astype(np.uint64)
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        return (v | (v << 2)) & 0x09249249

    bits = min(10, max(1, int(np.ceil(np.log2(max(int(nc.max()), 2))))))
    X = c.astype(np.uint32).copy()
    M = np.uint32(1 << (bits - 1))
    Q = M
    while Q > 1:
        P = Q - np.uint32(1)
        for i in range(3):
            hi = (X[:, i] & Q) != 0
            X[:, 0] = np.where(hi, X[:, 0] ^ P, X[:, 0])
            t = np.where(hi, np.uint32(0), (X[:, 0] ^ X[:, i]) & P)
            X[:, 0] ^= t
            X[:, i] ^= t
        Q >>= np.uint32(1)
    X[:, 1] ^= X[:, 0]
    X[:, 2] ^= X[:, 1]
    t = np.zeros(len(X), dtype=np.uint32)
    Q = M
    while Q > 1:
        t ^= np.where((X[:, 2] & Q) != 0, Q - np.uint32(1), np.uint32(0))
        Q >>= np.uint32(1)
    X[:, 0] ^= t
    X[:, 1] ^= t
    X[:, 2] ^= t
    key = (spread(X[:, 0]) << 2) | (spread(X[:, 1]) << 1) | spread(X[:, 2])
    return np.argsort(key, kind="stable")


def _mac_perf0_cores():
    from .cpp import sysctl
    val = sysctl("hw.perflevel0.physicalcpu")
    return int(val) if val and val.isdigit() else 0


def _workers(n=0):
    """Threads for the kernels and the neighbour search: $SO3LR_CPU_THREADS, else, below
    SMT_ATOMS atoms (n), the physical cores of the CPUs this process may run on (a core's second
    hardware thread left idle), else its CPUs. Water MD on every CPU of a two-socket node, threads
    two a core against one: 3-15% slower at 12k-98k on one, ~15% slower at 12k and ~4% faster at
    98k on another. On macOS, small systems (<= 256 atoms) cap at perflevel0's physical cores so
    work stays within the top performance cluster's shared L2 cache."""
    if os.environ.get("SO3LR_CPU_THREADS"):
        return max(1, int(os.environ["SO3LR_CPU_THREADS"]))
    socks = _sockets() if n < SMT_ATOMS else []
    if socks:
        return sum(socks)
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:            # macOS
        ncpu = os.cpu_count() or 1
        p0 = _mac_perf0_cores()
        if 0 < n <= 256 and 0 < p0 < ncpu:
            return p0                 # stay on perflevel0's shared L2 cluster for small systems
        return ncpu


_SYSFS_CPU = "/sys/devices/system/cpu"
_SOCKETS_CACHE = {}


def _sockets_for(cpus):
    cached = _SOCKETS_CACHE.get(cpus)
    if cached is not None:
        return cached
    cores = {}
    for c in cpus:
        try:
            with open(f"{_SYSFS_CPU}/cpu{c}/topology/physical_package_id") as f:
                pkg = int(f.read())
            with open(f"{_SYSFS_CPU}/cpu{c}/topology/core_id") as f:
                core = int(f.read())
        except (OSError, ValueError):
            return ()
        cores.setdefault(pkg, set()).add(core)
    out = tuple(sorted((len(v) for v in cores.values()), reverse=True))
    if out:
        _SOCKETS_CACHE[cpus] = out
    return out


def _sockets():
    """The physical cores of the CPUs this process may run on, per socket (package), in the
    kernels' order (pin.h's ordered_cpus: the socket with the most of them first); [] where the
    topology is unknown (not Linux). Cached per CPU affinity set."""
    try:
        cpus = tuple(sorted(os.sched_getaffinity(0)))
    except AttributeError:
        return []
    return list(_sockets_for(cpus))


def team(n):
    """The kernels' teams for an engine of n atoms: (traced, start, other, compact).

    traced: the threads the program is traced with (the kernels' "threads" attribute; the
    attention's path, hybrid or gather, follows it); start: the team the calls run with at first
    (serial.cc's run-time team); other: the team timed against it after a few calls
    (CpuSO3LR._tune; None: no choice to make); compact: whether a team smaller than the cores is
    pinned to the first of them (pin.h's cpupin::compact). The candidates:

    - all: at most one thread per ATOMS_PER_THREAD atoms ($SO3LR_CPU_ATOMS_PER_THREAD) and at most
      $SO3LR_CPU_THREADS (default: the physical cores this process may run on, from SMT_ATOMS
      atoms its CPUs; _workers);
    - one socket: that, but at most the first socket's cores (the kernels' order: the larger).

    $SO3LR_CPU_SOCKETS: auto (default) starts on one socket while the atoms are fewer than
    TWO_SOCKET_ATOMS per core of all the sockets, else on all, and times the other (a timing: the
    choice can differ between runs where the two are close; logged, CpuSO3LR.team and
    team_times); rule the same start without the timing; 1 one socket; all all. auto and rule make
    no socket choice where the larger socket has fewer than COMPACT_MIN cores (its team would not
    be pinned; 1 there runs unpinned). A team is compact unless
    $SO3LR_CPU_THREADS is set below the cores (taken as CPUs shared with other engines or
    processes, whose teams would all pin to the same cores: such teams are left to the scheduler
    and the socket choice is not made) or $SO3LR_CPU_PIN=0; $SO3LR_CPU_PIN=compact pins those
    too."""
    per = max(int(os.environ.get("SO3LR_CPU_ATOMS_PER_THREAD", ATOMS_PER_THREAD)), 1)
    full = max(1, min(_workers(n), -(-n // per)))
    socks = _sockets()
    cores = sum(socks)
    pin = os.environ.get("SO3LR_CPU_PIN", "1").strip().lower()
    user = os.environ.get("SO3LR_CPU_THREADS")
    shared = bool(user) and cores > 0 and int(user) < cores
    compact = pin != "0" and (pin == "compact" or not shared)
    mode = os.environ.get("SO3LR_CPU_SOCKETS", "auto").strip().lower()
    if mode not in ("auto", "rule", "1", "all"):
        raise ValueError(f"SO3LR_CPU_SOCKETS must be auto, rule, 1 or all (not {mode!r})")
    if len(socks) < 2 or full <= socks[0] or shared or mode == "all" or (mode != "1" and socks[0] < COMPACT_MIN):
        return full, full, None, compact
    one = socks[0]
    if mode == "1":
        return one, one, None, compact
    start = one if n < TWO_SOCKET_ATOMS * cores else full
    # pages interleaved over both sockets' nodes (cpp.numa_interleave, the CLI from 64 atoms per
    # core): all sockets first, the other timed. On one socket such a team reads half its pages
    # from the other: 12k water (T-M) 51.8 ms a step against 43.4 on both, where the tuner had
    # kept the one-socket start by its margin
    from .cpp import numa_interleave_wide
    if numa_interleave_wide():
        start = full
    other = (full if start == one else one) if mode == "auto" and n <= TUNE_ATOMS else None
    return full, start, other, compact


def _panels(W, dt):
    """W [K, N], its columns zero-padded to whole 256-bit vectors, packed into contiguous
    2-vector (64-byte cache-line) panels for full pairs of column vectors plus a trailing 1-vector
    panel if N_pad / W8 is odd (dense.h / post.cc layout). Eliminates 4/8 KiB L1d set-aliasing
    between adjacent weight vectors in Post, Proj, and Heads dense layers."""
    w8 = 32 // np.dtype(dt).itemsize
    b2 = 2 * w8
    W = np.asarray(W, np.float64)
    K, N = W.shape
    W = np.pad(W, ((0, 0), (0, -N % w8)))
    npad = W.shape[1]
    nfull = (npad // b2) * b2
    parts = []
    if nfull:
        parts.append(W[:, :nfull].reshape(K, nfull // b2, b2).transpose(1, 0, 2).reshape(-1))
    if nfull < npad:
        parts.append(W[:, nfull:].reshape(-1))
    return jnp.asarray(np.concatenate(parts) if len(parts) > 1 else parts[0], dt)


def _panels_nb(W, dt):
    """2-vector cache-line panels (via _panels) when N is divisible by 2*W8, else row-major unchanged."""
    W = np.asarray(W, np.float64)
    return _panels(W, dt) if W.shape[1] % (2 * (32 // np.dtype(dt).itemsize)) == 0 else jnp.asarray(W, dt)


def _heads_cotangents(ct, el, disp, none):
    """The heads' outputs' cotangents (E, q, alpha, C6, then q again with PME electrostatics and
    w with dispersion PME) in the heads kernels' order (E, q, q again, alpha, C6, w), none for
    the outputs not there."""
    ge, gq, gal, gc6 = ct[:4]
    rest = list(ct[4:])
    gq2 = rest.pop(0) if el else none
    gw = rest.pop(0) if disp else none
    return ge, gq, gq2, gal, gc6, gw


def _vjp_with_state(run_fn, fwd_fn, bwd_fn):
    """Wrap (args..., state) -> out as a custom_vjp whose trailing state arg gets None cotangent."""
    def fn(*args_and_state):
        return run_fn(args_and_state[:-1], args_and_state[-1])

    def fwd(*args_and_state):
        args, state = args_and_state[:-1], args_and_state[-1]
        out, res = fwd_fn(args, state)
        return out, (res, state)

    def bwd(saved, ct):
        res, state = saved
        return tuple(bwd_fn(res, state, ct)) + (None,)

    f = jax.custom_vjp(fn)
    f.defvjp(fwd, bwd)
    return f


class _CommonState(NamedTuple):
    elem: jax.Array
    z: jax.Array
    md: jax.Array
    cdeg: jax.Array
    yc: jax.Array
    spacing: jax.Array


class _GeoL0State(NamedTuple):
    rmin: jax.Array
    geo_cst: jax.Array
    l0_tabs: tuple


class _PostProjState(NamedTuple):
    Wf: tuple
    Wb: tuple
    tab0: jax.Array | None
    v1: jax.Array | None
    tabx: jax.Array
    lr: jax.Array
    PWf: jax.Array
    PWb: jax.Array


class _PostHeadsState(NamedTuple):
    Wf: tuple
    Wb: tuple
    Hf: tuple
    W1t: jax.Array


class _RepState(NamedTuple):
    rep_a: jax.Array
    rep_b: jax.Array
    cst: jax.Array


class _AttendState(NamedTuple):
    filt: tuple
    tables: jax.Array
    w2t: tuple


class CpuSO3LR:
    """Energy, forces and dE/d(strain) of SO3LR for atoms ``z`` in a periodic ``box`` of any shape
    (lattice vectors as rows, A) or in free space (None). params, statics as for
    ``FlashSO3LR`` (``loader.load_params``: its precision is the model's; float64 positions
    with a float32 model is mixed precision, the displacements formed in float64). total_charge
    is what the charge embedding sees, equilibration_charge what the charges sum to (default
    total_charge), total_spin the unpaired electrons; pme_electrostatics, pme_dispersion:
    (smearing, spacing) in A for PME, None for real space up to the long-range cutoff;
    position_dtype: the positions' (default float64 with x64, else the model's); positions: if
    given, the atoms are kept in a space-filling-curve order of these (memory locality; the
    calls take and give the caller's order); kernels: "cpp"
    for the attention layers as C++ (OpenMP) kernels, "jax" for jnp, "auto" (default) the C++
    ones where they build."""

    def __init__(self, params, statics, z, box=None, *, total_charge=0.0, total_spin=0.0,
                 equilibration_charge=None, pme_electrostatics=None, pme_dispersion=None, pme_bspline=False,
                 position_dtype=None, kernels="auto", positions=None, remove_net_force=False, masses=None):
        z = np.asarray(z).astype(np.int32).reshape(-1)
        self.n = int(z.shape[0])
        if self.n < 1:
            raise ValueError("CPU engine: structure has no atoms")
        # the box as the kernels take it (cell.py's numbers), and the rotation into their frame
        box_L, rot = _checked_box(box, statics["cutoff"], statics["long_range_cutoff"])
        # atoms in space-filling-curve order of ``positions`` (each atom's partners near it in
        # memory); the calls take and give the caller's order
        self.perm = None if positions is None else _spatial_order(
            self._turn(np.asarray(positions, np.float64).reshape(self.n, 3), rot), box_L, float(statics["cutoff"]))
        self._unperm = None
        if self.perm is not None:
            z = z[self.perm]
            self._unperm = np.argsort(self.perm)        # the caller's order from the engine's (forces)
            # flattened [n, 3] gather indices for np.take on the jnp host-row path
            self._pidx3 = (self.perm[:, None] * 3 + np.arange(3)).reshape(-1).astype(np.intp)
        if self.n >= ARENA_ATOMS and single_arena() is False and not _WARNED.get("arena"):
            _WARNED["arena"] = True
            import logging
            logging.getLogger("SO3LR").warning(
                "CPU engine: JAX started before so3lr.flash.cpu was imported, so each call's scratch "
                "(~80 KiB an atom) is mmapped and munmapped by glibc every call (40% of an MD step at 1.5k-12k "
                "atoms). Set MALLOC_ARENA_MAX=1 in the environment, or import so3lr.flash.cpu (or build "
                "So3lrEngine(engine='cpu')) before any JAX computation.")
        self.periodic = box_L is not None
        model_dt = np.dtype(statics.get("dtype", jnp.float32))
        pos_dt = (np.dtype(position_dtype) if position_dtype is not None
                  else np.dtype(np.float64 if jax.config.jax_enable_x64 else model_dt))
        if pos_dt == np.float64 and not jax.config.jax_enable_x64:
            raise ValueError(
                "CPU engine: position_dtype=float64 requires JAX x64 "
                "(set JAX_ENABLE_X64=1 or jax.config.update('jax_enable_x64', True))")
        ti_default = TABLE_INTERVALS_F32 if model_dt == np.float32 else E.TABLE_INTERVALS
        pi_default = PAIR_INTERVALS_F32 if model_dt == np.float32 else E.PAIR_INTERVALS
        ti = int(os.environ.get("SO3LR_CPU_TABLE_INTERVALS", ti_default))
        pi = int(os.environ.get("SO3LR_CPU_PAIR_INTERVALS", pi_default))
        # the flash engine's model: its parameters, tables and per-atom functions (no GPU layout/kernels)
        self.m = m = E.FlashSO3LR(
            params, statics, z, None if box_L is None else box_matrix(box_L), total_charge=total_charge,
            total_spin=total_spin, equilibration_charge=equilibration_charge,
            pme_electrostatics=pme_electrostatics, pme_dispersion=pme_dispersion, pme_bspline=pme_bspline,
            table_intervals=ti, pair_intervals=pi, layout=False)
        self.params, self.statics = params, statics
        self.box, self.rot = box_L, rot
        self.dtype = m.dtype
        self.rc, self.rc_lr = m.rc, m.rc_lr
        self.G, self.ND, self.M = m.G, m.nh, m.M
        self.md = m.mdeg[:self.M]
        self.yc = E._ycols(self.md, jnp.arange(self.M), m.ys)
        self.inv_nc, self.spacing = m.scal[0], float(m.scal[1])
        self.z = jnp.asarray(z)
        self.elem = m.elem
        self.T = int(m.x0_table.shape[0])
        self._layer0 = self._layer0_tables()
        # the long range: every partner within lr_cutoff (switching functions on), phi past
        # its table's end in closed form
        lp = m.lr_params
        self.lr = {k: float(lp[k]) for k in ("phs", "ke", "dstart", "gsc", "fs", "hartree", "bohr", "r_tab")}
        self.far = m.r_tab < self.rc_lr
        # threads for the kernels (team: the atoms' cap, one socket or all): the traced team
        # (workers), the run-time one (team) and the one timed against it after a few calls (_tune)
        self.workers, self.team, self._other, self._compact = team(self.n)
        self._tuning = None if self._other is None else {"calls": 0, "times": {}, "i": 0}
        self._cands = None if self._other is None else [int(self.team), int(self._other)]
        self.team_times = None
        self.position_dtype = pos_dt
        self._remove_net_force = bool(remove_net_force)
        self._net_weights = None if masses is None else net_force_weights(self.n, masses)
        self.meshes = (m.mesh_el, m.mesh_disp)
        self.K = {"sr": None, "lr": None}
        self.builds = 0
        self._evictions = 0
        self._proj = {}
        self._calls = {}
        self._vg_calls = {}
        self._state = None
        self._cpp_geol0 = self._cpp_postproj = self._cpp_postheads = None
        self.hybrid = False
        self._box_key = self._box_now = None
        self._dev = self._dev_key = None
        self._kern = self._kern_key = self._kern_fn = None
        self.kernels = self._kernels(kernels)

    @property
    def remove_net_force(self):
        """Whether net force is subtracted from forces (read-only; baked into compiled calls)."""
        return self._remove_net_force

    def describe(self):
        """One-line summary of this engine's runtime configuration for logging."""
        if self.kernels != "cpp":
            return f"CPU engine: {self.n} atoms, jnp kernels"
        t = (f"{self.team} threads"
             + (f", {self._other} timed against them after a few calls" if self._other else ""))
        path = "hybrid" if self.hybrid else "gather"
        return (f"CPU engine: {self.n} atoms, C++ kernels on {t}, {path} attention"
                + (", kernels on their own thread" if self.server else ""))

    # ---- C++ kernels ----------------------------------------------------------------------
    def _kernels(self, kernels):
        """"cpp" or "jax": the attention layers' kernels; for "cpp" the FFI targets' prefix."""
        if kernels not in ("auto", "cpp", "jax"):
            raise ValueError(f"CPU engine: kernels must be auto, cpp or jax (not {kernels!r})")
        self._prefix = None
        self.server = False
        if kernels == "jax" or self.statics["num_layers"] < 2:
            return "jax"
        from . import cpp
        p = self.params["layers_1"]["attention_block"]
        variant = (self.G * self.ND, self.ND, self.M, p["spherical_filter1_layer_1"]["kernel"].shape[1])
        try:
            self._prefix, self._lib = cpp.load(variant)
        except cpp.BuildError as exc:
            if kernels == "cpp":
                raise
            import logging
            logging.getLogger("SO3LR").info("CPU engine: the C++ kernels are not available, jnp instead (%s)", exc)
            return "jax"
        self._lib.so3lr_pin_compact(int(self._compact))          # before any kernel's team (pin.h)
        self._lib.so3lr_team_set(int(self.workers), int(self.team))
        # large systems: every kernel on the library's own thread, one OpenMP team for them all
        # (cpp.use_server, serial.cc); from fewer atoms where the calls start on a pinned subset of
        # the cores (one socket)
        cores = sum(_sockets())
        subset = self._compact and COMPACT_MIN <= self.team < cores
        self.server = cpp.use_server(self.n, self.workers, subset)
        if self.server:
            self._prefix += cpp.SERVER_SUFFIX
            self._lib.so3lr_server_warm(int(self.workers))     # its thread and team made now, not in a call
        req = os.environ.get("SO3LR_CPU_ATTN", "auto").strip().lower()
        if req == "auto":
            self.hybrid = bool(self._lib.so3lr_attn_hybrid(int(self.workers), int(self.n)))
        elif req in ("gather", "hybrid"):
            self.hybrid = req == "hybrid"
        else:
            raise ValueError(f"SO3LR_CPU_ATTN={req!r} (expected auto, gather, or hybrid)")
        # the layers' kernels and explicit array state made now, outside any trace (passing weights,
        # tables, z, elem and permutation as pytree arguments keeps HLO executables small and lets
        # SO3LR_CPU_COMPILE_CACHE hit across different starting coordinates)
        st = self.statics
        fused_post = bool(st["ln1"] and st["rms_norm"] and not st["ln2"])
        m, dt = self.m, self.dtype
        state = {}
        with jax.ensure_compile_time_eval():
            state["common"] = _CommonState(
                elem=jnp.asarray(self.elem, jnp.int32),
                z=jnp.asarray(self.z, jnp.int32),
                md=jnp.asarray(self.md, jnp.int32),
                cdeg=jnp.asarray(m.cdeg, dt),
                yc=jnp.asarray(self.yc, jnp.int32),
                spacing=jnp.asarray([self.spacing], dt),
            )
            if self.perm is not None:
                state["perm"] = jnp.asarray(self.perm, jnp.int32)
                state["unperm"] = jnp.asarray(self._unperm, jnp.int32)
            if self._remove_net_force and self._net_weights is not None:
                state["net_weights"] = self._net_weights
            self._cpp_layers, state["layers"] = {}, {}
            for li in range(1, st["num_layers"]):
                self._cpp_layers[li], state["layers"][li] = self._make_cpp_attend(li)
            self._cpp_rep, self._cpp_lr, state["rep"], state["lr"] = self._make_cpp_pairs()
            self._cpp_geol0, state["geol0"] = self._make_cpp_geol0()
            if fused_post and not st["legacy"]:
                self._cpp_postproj, state["postproj"] = {}, {}
                for li in range(st["num_layers"] - 1):
                    self._cpp_postproj[li], state["postproj"][li] = self._make_cpp_postproj(li)
                self._cpp_postheads, state["postheads"] = self._make_cpp_postheads()
            state["pme"] = {k: self._pme_cst(k) for k, on in ((0, m.pme_el), (1, m.pme_disp)) if on}
        self._state = state
        return "cpp"

    def _pme_cst(self, kind):
        """Mesh-independent PME constants array for kind (0: electrostatics, 1: dispersion)."""
        m, c = self.m, self.lr
        _, raw = E._pme_potential("coulomb" if kind == 0 else "c6")
        if kind == 0:
            smearing, sign, kdiv = m.pme_el[0], c["ke"], 1.0
        else:
            smearing, sign, kdiv = m.pme_disp[0] / c["bohr"], -c["hartree"], c["bohr"]
        bg = float(raw.correction_background(smearing))
        return jnp.asarray([0.5 * sign, sign, -sign, float(raw.correction_self(smearing)), 2.0 * bg, sign * bg, kdiv],
                           self.position_dtype)

    def meshes_for(self, L):
        """PME mesh shapes (mesh_el, mesh_disp) for a box's numbers L, honoring zero energy scales."""
        return self.m._meshes(L)

    def set_meshes(self, meshes):
        """Switch active PME mesh shapes without rebuilding weights, tables, K or the team."""
        self.meshes = E.check_pme_meshes(meshes)

    def _heads_weights(self):
        """Pack Tauri output head weights and element tables for post.cc's PostHeads/HeadsPost."""
        m, dt = self.m, self.dtype
        p, hi = self.params, int(self.statics["head_index"])
        ep = p["observables_0"]
        pq, pa, pc = ep["electrostatic_energy"]["partial_charges"], p["observables_2"], p["observables_3"]
        hidden = [ep["energy_dense_regression"], pq["charge_dense_regression_vec"],
                  pa["hirshfeld_ratios_dense_regression"], pc["c6_ratios_dense_regression"]]
        finals = [np.asarray(ep["energy_dense_final"]["kernel"], np.float64)[:, hi]] + [
            np.asarray(q["kernel"], np.float64)[:, 0] for q in (pq["charge_dense_final_vec"],
                                                                pa["hirshfeld_ratios_dense_final"],
                                                                pc["c6_ratios_dense_final"])]
        sizes = [int(np.shape(h["kernel"])[1]) for h in hidden]
        w8 = 32 // np.dtype(dt).itemsize
        pad = -sum(sizes) % w8
        W1 = np.pad(np.concatenate([np.asarray(h["kernel"], np.float64) for h in hidden], 1), ((0, 0), (0, pad)))
        b1 = np.pad(np.concatenate([np.asarray(h["bias"], np.float64) for h in hidden]), (0, pad))
        w2 = np.pad(np.concatenate(finals), (0, pad))
        zt = np.zeros(self.T, np.int64)
        zt[np.asarray(self.elem)] = np.asarray(self.z)
        col = lambda a, rows: np.asarray(a, np.float64)[rows]
        tab = np.stack([col(ep["atomic_scales"], zt)[:, hi], col(ep["energy_offset"], zt)[:, hi],
                        col(pq["Embed_0"]["embedding"], zt)[:, 0], col(pa["Embed_0"]["embedding"], zt)[:, 0],
                        col(pc["Embed_0"]["embedding"], zt)[:, 0], col(m.alphas, zt - 1), col(m.c6tab, zt - 1),
                        np.zeros(self.T)], 1)
        cst = [float(np.asarray(q["bias"]).reshape(-1)[0]) for q in (
            pq["charge_dense_final_vec"], pa["hirshfeld_ratios_dense_final"], pc["c6_ratios_dense_final"])]
        Wf = (_panels(W1, dt), jnp.asarray(b1, dt), jnp.asarray(w2, dt),
              jnp.asarray(tab.reshape(-1), dt), jnp.asarray(cst + [m.total_charge], dt))
        W1t = _panels(W1.T, dt)
        kw = dict(he=np.int64(sizes[0]), hq=np.int64(sizes[1]), ha=np.int64(sizes[2]), hc=np.int64(sizes[3]))
        return Wf, W1t, kw, W1.shape[1]

    def _proj_panels(self, li):
        """Layer li's per-head projections (q1 k1 v1 q2 k2) as projblk.h / post.cc take them: per
        head the five as one dense layer, forward [G in, 5G out], backward its transpose [5G, G]."""
        dt, G, ND = self.dtype, self.G, self.ND
        p = self.params[f"layers_{li}"]["attention_block"]
        W = np.stack([np.asarray(p[w], np.float64) for w in ("Wq1", "Wk1", "Wv1", "Wq2", "Wk2")])   # [5, NH, G, G]
        Wf = jnp.concatenate([_panels(W[:, h].transpose(2, 0, 1).reshape(G, 5 * G), dt) for h in range(ND)])
        Wb = jnp.concatenate([_panels(W[:, h].reshape(5 * G, G), dt) for h in range(ND)])
        return Wf, Wb

    def _post_weights(self, li):
        """Layer li's post block weights as post.cc takes them: (forward's, backward's)."""
        m, dt = self.m, self.dtype
        p = self.params[f"layers_{li}"]
        F, NE = self.G * self.ND, self.ND
        w8 = 32 // np.dtype(dt).itemsize                # the kernel's vector lanes

        def dense(q, width):
            b = q.get("bias")
            return np.asarray(q["kernel"], np.float64), np.zeros(width) if b is None else np.asarray(b, np.float64)
        W1, b1 = dense(p["res_mlp_1_layer_1"], F)
        W2, b2 = dense(p["res_mlp_1_layer_2"], F)
        We, be = dense(p["exchange_block"]["mlp_layer_2"], F + NE)
        Wf = (_panels(W1, dt), jnp.asarray(b1, dt), _panels(W2, dt), jnp.asarray(b2, dt), _panels(We, dt),
              jnp.asarray(np.pad(be, (0, -be.size % w8)), dt))
        Wb = (_panels(W1.T, dt), _panels(W2.T, dt), _panels(We.T, dt))
        return Wf, Wb

    def _make_cpp_pme(self, kind, shape, strain=True):
        """PME mesh kind (0: electrostatics, 1: dispersion) whole as one C++ kernel (pme.cc's
        PmeMesh: spread, FFTs, k-space products and sums, gather and per-atom terms):
        (R, w, eps, L0, K, dK, cst) -> E as (hi, lo), its VJP from the gradients the same call gives
        (dE/dR = -forces, dE/dw, dE/d(strain); none flows through R (1 + eps): the strain
        derivative holds the positions' share). strain False: the kernel skips the virial sums
        (dE/d(strain) zero), for calls that do not differentiate by the strain."""
        dt, sds = self.dtype, jax.ShapeDtypeStruct
        pdt = self.position_dtype
        bs = self.m.pme_bspline if kind == 0 else False
        kw = dict(n0=np.int64(shape[0]), n1=np.int64(shape[1]), n2=np.int64(shape[2]),
                  strain=np.int64(bool(strain)), bspline=np.int64(int(bs)))
        n = self.n

        def run(args, cst):
            R, w, eps, L0, K, dK = args
            return self._call("pme_mesh", (sds((2,), dt), sds((n,), dt), sds((n, 3), dt), sds((3,), dt)),
                              R, eps, L0, w.astype(dt), K.astype(dt), dK.astype(dt), cst, pdt=pdt, **kw)

        def fwd(args, cst):
            e2, g, f, ds = run(args, cst)
            return e2, (g, f, ds, args)

        def bwd(res, _cst, ct):
            g, f, ds, (R, w, eps, L0, K, dK) = res
            c0 = ct[0]
            return ((-f * c0).astype(R.dtype), (g * c0).astype(w.dtype), (ds * c0).astype(eps.dtype),
                    jnp.zeros_like(L0), jnp.zeros_like(K), jnp.zeros_like(dK))
        return _vjp_with_state(lambda args, cst: run(args, cst)[0], fwd, bwd)

    def _make_cpp_postproj(self, li):
        """Layer li's post block with its input/output edges and layer li + 1's projections fused
        into one C++ kernel each way (post.cc's PostProj, ProjPost): a function of (pe, mev, (W, com))
        (layer 0) or (x_in, mx, ev, mev, (W, com)) returning (x, ev, ev, q1, k1, v1, q2, k2)."""
        dt, sds = self.dtype, jax.ShapeDtypeStruct
        G, ND, M, T = self.G, self.ND, self.M, self.T
        F, NE = G * ND, ND
        W_pack = _PostProjState(*self._post_weights(li), *self._post_edges(li), *self._proj_panels(li + 1))
        norm = np.int64(bool(self.statics["qk_norm"]))
        n, mode = self.n, np.int64(2 if li == 0 else 1)

        def run(args, state, keep):
            W, com = state
            none = jnp.zeros((0,), dt)
            xa, xb, eva, evb = (args[0], none, args[1], none) if li == 0 else args
            tab0, v1 = (W.tab0, W.v1) if li == 0 else (none, none)
            rows = n if keep else 0
            irows = n if keep and norm else 0
            outs = (sds((n, F), dt), sds((n, M), dt), sds((rows, F), dt), sds((rows, NE), dt), sds((rows, F), dt),
                    sds((rows, M), dt)) + (sds((n, F), dt),) * 5 + (sds((irows, 4 * ND), dt),)
            return self._call("postproj_fwd", outs, *(v.astype(dt) for v in (xa, xb, eva, evb)), tab0, v1, com.elem,
                              W.tabx, W.lr, *W.Wf, com.cdeg, com.md, W.PWf, mode=mode, norm=norm)

        def out(o):
            return (o[0], o[1], o[1]) + tuple(o[6:11])

        def fwd(args, state):
            o = run(args, state, True)
            q1, k1, _, q2, k2, inv = o[6:12]
            return out(o), (o[2], o[3], o[4], o[5], q1, k1, q2, k2, inv)

        def bwd(res, state, ct):
            sp, upe, x1k, ev1k, q1, k1, q2, k2, inv = res
            W, com = state
            v1 = W.v1 if li == 0 else jnp.zeros((0,), dt)
            gx, geva, gevb, gq1, gk1, gv1, gq2, gk2 = ct
            g1, gev1 = self._call("projpost_bwd", (sds((n, T, NE) if li == 0 else (n, F), dt), sds((n, M), dt)),
                                  x1k, ev1k, sp, upe, *W.Wb, com.cdeg, com.md, v1, W.tabx, W.lr, q1, k1, q2, k2, inv,
                                  W.PWb, *(g.astype(dt) for g in (gq1, gk1, gv1, gq2, gk2, gx, geva, gevb)), mode=mode,
                                  norm=norm)
            return (g1, gev1) if li == 0 else (g1, g1, gev1, gev1)
        return _vjp_with_state(lambda args, st: out(run(args, st, False)), fwd, bwd), W_pack

    def _make_cpp_postheads(self):
        """The last layer's post block fused with the Tauri output heads (post.cc's PostHeads /
        HeadsPost): (x_in, mx, ev, mev, (W, com)) -> (E as (hi, lo), q, alpha, C6, and PME weights)."""
        m, dt, sds = self.m, self.dtype, jax.ShapeDtypeStruct
        li = self.statics["num_layers"] - 1
        F, M, NE = self.G * self.ND, self.M, self.ND
        Hf, W1t, kwh, HP = self._heads_weights()
        W_pack = _PostHeadsState(*self._post_weights(li), Hf, W1t)
        n = self.n
        el, disp = bool(m.pme_el), bool(m.pme_disp)

        def run(args, state, keep):
            W, com = state
            xa, xb, eva, evb = args
            rows = n if keep else 0
            outs = (sds((n, F), dt), sds((0, M), dt), sds((rows, F), dt), sds((rows, NE), dt), sds((rows, F), dt),
                    sds((rows, M), dt), sds((2,), dt), sds((n,), dt), sds((n,), dt), sds((n,), dt),
                    sds((n if disp else 0,), dt), sds((rows, HP), dt))
            return self._call("postheads_fwd", outs, *(v.astype(dt) for v in (xa, xb, eva, evb)), com.elem,
                              *W.Wf, com.cdeg, com.md, *W.Hf, **kwh)

        def out(o):
            e2, q, al, c6, w = o[6:11]
            return (e2, q, al, c6) + ((q,) if el else ()) + ((w,) if disp else ())

        def fwd(args, state):
            o = run(args, state, True)
            return out(o), (o[2], o[3], o[4], o[5], o[11])

        def bwd(res, state, ct):
            sp, upe, x1k, ev1k, pre = res
            W, com = state
            none = jnp.zeros((0,), dt)
            g1, gev1 = self._call("headspost_bwd", (sds((n, F), dt), sds((n, M), dt)),
                                  x1k, ev1k, sp, upe, *W.Wb, com.cdeg, com.md, com.elem, *W.Hf, W.W1t, pre,
                                  *(g.astype(dt) for g in _heads_cotangents(ct, el, disp, none)), **kwh)
            return g1, g1, gev1, gev1
        return _vjp_with_state(lambda args, st: out(run(args, st, False)), fwd, bwd), W_pack

    def _make_cpp_geol0(self):
        """The short-range slots' geometry (a copy for each layer) and layer 0 as one C++ kernel
        forward (terms.cc's GeoL0Fwd), a function of (R, L, nbr, cnt, rev, (W, com)) returning
        ((ce, rt, u) for each layer after the first, r, pe, mev)."""
        m, dt, sds = self.m, self.dtype, jax.ShapeDtypeStruct
        pdt = self.position_dtype
        (C1, P1v, P1d), (C2, P2v, P2d) = self._layer0[0]
        W_pack = _GeoL0State(
            rmin=jnp.asarray(m.rmin, dt),
            geo_cst=jnp.asarray([self.rc, float(self.inv_nc), PAIR_FLOOR_WIDTH], dt),
            l0_tabs=tuple(jnp.asarray(t, dt) for t in (C1, P1v, P1d, C2, P2v, P2d)),
        )
        kw = dict(zmax=np.int64(m.zmax))
        n, T, ND, M = self.n, self.T, self.ND, self.M
        copies = self.statics["num_layers"] - 1
        z0 = jax.dtypes.float0

        def run(args, state):
            R, L, nbr, cnt, rev = args
            W, com = state
            K = nbr.shape[1]
            outs = (sds((n, K), dt), sds((n, K), dt), sds((n, K, 3), dt), sds((n, K), dt), sds((n, T, ND), dt),
                    sds((n, M), dt))
            return self._call("geol0_fwd", outs, R, L, nbr, cnt, rev, com.z, W.rmin, W.geo_cst,
                              com.elem, *W.l0_tabs, com.md, com.yc, com.spacing, pdt=pdt, **kw)

        def out(o):
            ce, rt, u, rr, pe, mev = o
            return (ce, rt, u) * copies + (rr, pe, mev)

        def fwd(args, state):
            o = run(args, state)
            return out(o), (*args, o[0], o[1], o[2])

        def bwd(res, state, ct):
            R, L, nbr, cnt, rev, ce, rt, u = res
            W, com = state
            K = nbr.shape[1]
            g0 = self._call("l0_bwd", (sds((n, K), dt), sds((n, K), dt), sds((n, K, 3), dt)),
                            nbr, ce, rt, u, com.elem, *W.l0_tabs, com.md, com.yc, com.spacing,
                            ct[-2].astype(dt), ct[-1].astype(dt))
            gR, gL = self._call("geox_bwd", (sds(R.shape, dt), sds(L.shape, dt)),
                                R, L, nbr, cnt, rev, com.z, W.rmin, W.geo_cst, ct[-3], *g0, *ct[:-3], pdt=pdt, **kw)
            return (gR.astype(R.dtype), gL.astype(L.dtype)) + tuple(np.zeros(v.shape, z0) for v in (nbr, cnt, rev))
        return _vjp_with_state(lambda args, st: out(run(args, st)), fwd, bwd), W_pack

    def _call(self, name, outs, *args, pdt=None, **attrs):
        """The C++ kernel `name` through XLA's FFI on the traced team (self.workers): its build for
        the model's precision (F64, F32), or for float64 positions (pdt, the positions' dtype,
        where the kernel takes them) around a float32 model the mixed one (D32)."""
        sfx = "F64" if self.dtype == jnp.float64 else ("D32" if pdt == np.float64 else "F32")
        return jax.ffi.ffi_call(f"{self._prefix}_{name}_{sfx}", outs)(*args, threads=np.int64(self.workers), **attrs)

    def _post_edges(self, li):
        """Layer li's (li < num_layers - 1) post block input/output edge tensors for post.cc's PostProj."""
        m, dt = self.m, self.dtype
        if li == 0:
            tab0 = jnp.asarray(m._x_in(0, None, jnp.arange(self.T)), dt).reshape(-1)
            v1 = jnp.asarray(self._layer0[1], dt).reshape(-1)
        else:
            tab0 = v1 = None
        tabx = jnp.asarray(self.params["x0_lambdas"][li + 1] * m.x0_table, dt).reshape(-1)
        lr = jnp.asarray(self.params["resid_lambdas"][li + 1], dt).reshape(1)
        return tab0, v1, tabx, lr

    def _make_cpp_pairs(self):
        """The repulsion of (nbr, r, (W, com)) and the long range of (R, eps, L, q, alpha, C6, W)
        from the C++ kernels, which give the energy and its gradient in one pass."""
        m, c, dt, sds = self.m, self.lr, self.dtype, jax.ShapeDtypeStruct
        n = self.n
        rep_w = _RepState(
            rep_a=jnp.asarray(m.rep_a, dt),
            rep_b=jnp.asarray(m.rep_b, dt),
            cst=jnp.asarray([E.ASE_UNITS["ke"], self.rc], dt),
        )

        def rep_both(args, state):
            nbr, r = args
            W, com = state
            return self._call("rep", (sds((), dt), sds(r.shape, dt)), nbr, r, com.z, W.rep_a, W.rep_b, W.cst,
                              zmax=np.int64(m.zmax))

        def rep_fwd(args, state):
            e, gr = rep_both(args, state)
            return e, (args[0], gr)
        rep = _vjp_with_state(lambda args, st: rep_both(args, st)[0], rep_fwd,
                              lambda res, _st, ct: (np.zeros(res[0].shape, jax.dtypes.float0), ct * res[1]))
        c6lr = (m.c6lr_v, m.c6lr_d) if m.pme_disp else (m.phi_v, m.phi_d)
        lr_w = tuple(jnp.asarray(t, dt) for t in (m.phi_v, m.phi_d) + tuple(c6lr)) + (
            jnp.asarray([self.rc_lr, c["phs"], c["ke"], c["dstart"], c["gsc"], c["fs"], c["hartree"], c["bohr"],
                         c["r_tab"]], dt),)
        flags = np.int64(int(bool(m.elec)) | int(bool(m.disp)) << 1 | int(bool(m.pme_disp)) << 2 | int(self.far) << 3)
        pdt = self.position_dtype

        # positions and box scaled by 1 + eps here; dE/d(eps) the kernel's strain derivative
        # (exact at eps = 0, where the engine takes it), so none flows through R (1 + eps)
        def lr_all(args, lr_w_):
            R, eps, L0, q, al, c6 = args
            box = E.strained_numbers(L0, eps) if self.periodic else jnp.zeros(3, R.dtype)
            outs = (sds((), dt), sds((n, 3), dt), sds((3,), dt)) + (sds((n,), dt),) * 3
            return self._call("lr", outs, R * (1 + eps), box, q, al, c6, *lr_w_, pdt=pdt, flags=flags)

        def lr_fwd(args, lr_w_):
            e, *g = lr_all(args, lr_w_)
            return e, (tuple(g), args)

        def lr_bwd(res, _lr_w, ct):
            (gR, gW, gq, gal, gc6), (R, eps, L0, q, al, c6) = res
            return ((ct * gR).astype(R.dtype), (ct * gW).astype(eps.dtype), jnp.zeros_like(L0), ct * gq, ct * gal,
                    ct * gc6)
        lr = _vjp_with_state(lambda args, st: lr_all(args, st)[0], lr_fwd, lr_bwd)
        return rep, lr, rep_w, lr_w

    def _make_cpp_attend(self, li):
        """Layer li's messages (mx [n, F], mev [n, M]) from attn.cc, as a function of
        (nbr, rev, pidx, ce, rt, u, q1, k1, v1, q2, k2, ev, (W, com)) with its custom VJP."""
        m, dt = self.m, self.dtype
        p = self.params[f"layers_{li}"]["attention_block"]
        filt = []
        for c in (1, 2):
            filt.append(jnp.asarray(p[f"spherical_filter{c}_layer_1"]["kernel"], dt))
            filt.append(jnp.asarray(p[f"spherical_filter{c}_layer_1"]["bias"], dt))
            filt.append(_panels_nb(p[f"spherical_filter{c}_layer_2"]["kernel"], dt))
            filt.append(jnp.asarray(p[f"spherical_filter{c}_layer_2"]["bias"], dt))
        W_pack = _AttendState(
            filt=tuple(filt),
            tables=jnp.asarray(jnp.stack(m.tables[li], axis=1), dt),      # [nodes, 4, F]
            w2t=tuple(_panels_nb(np.asarray(p[f"spherical_filter{c}_layer_2"]["kernel"]).T, dt) for c in (1, 2)),
        )
        n, F, M = self.n, self.G * self.ND, self.M
        sds = jax.ShapeDtypeStruct
        z0 = jax.dtypes.float0
        hybrid = self.hybrid

        def w_args(state):
            W, com = state
            return (*W.filt, W.tables, com.cdeg, com.md, com.yc, com.spacing, *W.w2t)

        def kernel(args, state):
            nbr, rev, pidx, *a = args
            K = nbr.shape[1]
            rows = n * K // 2 + 1
            keep = ((1,), (n, K, 2 * self.ND)) if hybrid else ((rows, 2 * F), (n, K, 2 * self.ND))
            outs = (sds((n, F), dt), sds((n, M), dt)) + tuple(sds(k, dt) for k in keep)
            return self._call("attn_fwd", outs, nbr, rev, pidx, *a, *w_args(state))

        def fwd(args, state):
            mx, mev, wst, S = kernel(args, state)
            return (mx, mev), (args, wst, S)

        def bwd(res, state, ct):
            args, wst, S = res
            K = args[0].shape[1]
            outs = (sds((n, K), dt), sds((n, K), dt), sds((n, K, 3), dt)) + (sds((n, F), dt),) * 5 + (sds((n, M), dt),)
            scratch = ((sds((n, K, 2 * self.ND), dt), sds((1,), dt)) if hybrid else
                       (sds((n, K, 2 * self.ND), dt), sds((n * K // 2 + 1, self.ND), dt)))
            g = self._call("attn_bwd", outs + scratch, *args, *w_args(state), wst, S, *ct)
            return tuple(np.zeros(v.shape, z0) for v in args[:3]) + tuple(g[:len(outs)])
        return _vjp_with_state(lambda args, st: kernel(args, st)[:2], fwd, bwd), W_pack

    # ---- neighbour rows (host) ------------------------------------------------------
    def _tree(self, R, L):
        """(positions, the KD-tree of them, whose atom each of its points is: None, its own)."""
        from scipy.spatial import cKDTree
        if L is None:
            return R, cKDTree(R), None
        if L.size == 3:
            Rw = np.mod(R, L)
            Rw = np.where(Rw >= L, Rw - L, Rw)          # mod can round onto L
            return Rw, cKDTree(Rw, boxsize=L), None
        # a tilted cell (cKDTree knows no such box): the atoms and their images within the longer
        # cutoff of the cell, at most one cell away (the box is at least two cutoffs wide)
        f = np.mod(_fractional(R, L), 1.0)
        margin = max(self.rc, self.rc_lr) / np.array(widths(L)) + 1e-9
        points, owner = [f], [np.arange(self.n)]
        for shift in np.ndindex(3, 3, 3):
            g = f + (np.array(shift) - 1)
            near = np.flatnonzero(((g > -margin) & (g < 1.0 + margin)).all(1))
            if shift != (1, 1, 1):
                points.append(g[near])
                owner.append(near)
        points = np.concatenate(points) @ box_matrix(L)
        return points[:self.n], cKDTree(points), np.concatenate(owner + [[self.n]])   # (n: no partner)

    def _rows(self, which, cut, tree_R):
        """Each atom's partners within cut as [n, K] indices and a validity mask, K widened
        (a new compile) when an atom has more than the rows hold."""
        Rq, tree, owner = tree_R
        n = self.n

        def nearest(k):
            idx = tree.query(Rq, k=k, distance_upper_bound=cut, workers=self.workers)[1].reshape(n, k)
            return idx if owner is None else owner[idx]
        K = self.K[which]
        if K is not None:
            k = min(K + 1, n)
            idx = nearest(k)
            if k == n or (idx[:, -1] >= n).all():          # no row is full: none was cut short
                return self._pack(idx)
        most = int(tree.query_ball_point(Rq, cut, return_length=True, workers=self.workers).max()) - 1
        return self._pack(nearest(min(self._widen(which, most) + 1, n)))

    @staticmethod
    def _host_box(L):
        """The box as rows.cc's host-side builders take it: six numbers, or None."""
        return None if L is None else np.concatenate([L, np.zeros(6 - L.size)])

    def _rows_cpp(self, which, cut, R, L, pairs=False, need_pidx=False, size_only=False):
        """The C++ builder's rows ([n, K] indices, sorted; counts; optionally rev and pidx), K
        widened (a new compile) when an atom has more partners than they hold. size_only: only
        size and set K[which] without building the full rows."""
        n = self.n
        R = np.ascontiguousarray(R, np.float64)
        box = self._host_box(L)

        def build(K, with_pairs=False):
            nbr, cnt = np.empty((n, K), np.int32), np.empty(n, np.int32)
            rev = np.empty((n, K), np.int32) if with_pairs else None
            pidx = np.empty((n, K), np.int32) if (with_pairs and need_pidx) else None
            most = self._host("so3lr_rows")(
                R.ctypes.data, n, None if box is None else box.ctypes.data, float(cut), K, int(self.team),
                nbr.ctypes.data, cnt.ctypes.data,
                None if rev is None else rev.ctypes.data,
                None if pidx is None else pidx.ctypes.data)
            return most, nbr, cnt, rev, pidx
        K = self.K[which]
        if K is None and size_only:
            return self._widen(which, build(1, False)[0])
        if K is not None:
            most, nbr, cnt, rev, pidx = build(K, pairs)
            if most <= K:
                return (nbr, cnt, rev, pidx) if pairs else (nbr, cnt)
        else:
            most = build(1, False)[0]
        _, nbr, cnt, rev, pidx = build(self._widen(which, most), pairs)
        return (nbr, cnt, rev, pidx) if pairs else (nbr, cnt)

    def _widen(self, which, most):
        """Rows `which` ("sr", "lr") sized again for `most` partners: ROW_HEADROOM over, a multiple
        of ROW_MULTIPLE, at most n - 1 (a new compile). Drops old-K compiled programs."""
        K = int(np.ceil(max(most, 1) * ROW_HEADROOM / ROW_MULTIPLE) * ROW_MULTIPLE)
        self.K[which] = K = min(K, max(self.n - 1, 1))
        if which == "sr":
            kept = {k: v for k, v in self._calls.items() if k[0] == K}
            if len(kept) < len(self._calls):
                self._evictions += 1
            self._calls = kept
        self.builds += 1
        return K

    def _host(self, name):
        """rows.cc's host-side builder `name` (ctypes, from Python's thread), on the library's own
        thread when the kernels run there (serial.cc: an OpenMP team started from another thread
        would make libgomp's threads sleep at once after every region, the server's team's too)."""
        return getattr(self._lib, name + ("_srv" if self.server else ""))

    def _attn_sched(self, K):
        """Length of the hybrid attention SCH2 halo schedule for rows of K, or None for gather."""
        return int(self._lib.so3lr_sched_size(self.n, K)) if self.hybrid else None

    def rows(self, R, L):
        """The short- and long-range rows at positions R in the box of numbers L (None: free space)."""
        if self.kernels == "cpp":
            nbr, cnt, rev, pidx = self._rows_cpp("sr", self.rc, R, L, pairs=True, need_pidx=not self.hybrid)
            K = nbr.shape[1]
            if self.hybrid:
                S = self._attn_sched(K)
                pidx = np.empty(S, np.int32)
                Rd = np.ascontiguousarray(R, np.float64)
                box = self._host_box(L)
                self._host("so3lr_sched")(Rd.ctypes.data, self.n, None if box is None else box.ctypes.data,
                                          float(self.rc), nbr.ctypes.data, cnt.ctypes.data, rev.ctypes.data, K,
                                          int(self.team), pidx.ctypes.data, S)
            valid = np.arange(K)[None, :] < cnt[:, None]
            return tuple(jnp.asarray(v) for v in (nbr, valid, rev, pidx, cnt)), None
        tree = self._tree(R, L)
        return self._rows("sr", self.rc, tree), self._rows("lr", self.rc_lr, tree)

    def _pack(self, idx):
        n = self.n
        valid = (idx < n) & (idx != np.arange(n)[:, None])
        return jnp.asarray(np.where(valid, idx, 0).astype(np.int32)), jnp.asarray(valid)

    # ---- the model ----------------------------------------------------------------------
    def _geometry(self, R, nbr, valid, L, cut):
        """Displacements to the partners (formed in R's precision, then the model's), their
        distances (2 cut where invalid) and the mask of real partners."""
        d = R[nbr] - R[:, None, :]
        if L is not None:
            d = (E._min_image(d, L) if L.shape[0] == 3 else
                 jnp.stack(E._min_images([d[..., a] for a in range(3)], tuple(L)), -1))
        d = d.astype(self.dtype)
        r2 = (d * d).sum(-1)
        ok = valid & (r2 > 0)
        r = jnp.where(ok, jnp.sqrt(jnp.where(ok, r2, 1.0)), 2.0 * cut)
        return d, r, ok

    def _cut(self, r):
        return E._cutoff(r, self.rc)[0]

    def _floor(self, r, nbr):
        """The distance the radial filters see (so3lr's descriptor floor)."""
        m = self.m
        za, zb = self.z[:, None], self.z[nbr]
        lo, hi = jnp.minimum(za, zb) - 1, jnp.maximum(za, zb) - 1
        d_off = m.rmin[lo * m.zmax + hi] + PAIR_FLOOR_WIDTH
        t = jnp.exp(-2.0 * jnp.maximum((d_off - r) / PAIR_FLOOR_WIDTH, 0.0))
        return jnp.where(r >= d_off, r, d_off - PAIR_FLOOR_WIDTH * (1 - t) / (1 + t))

    def _ylm(self, d, r):
        u = d / r[..., None]
        return jnp.stack(E._ylm_components(u[..., 0], u[..., 1], u[..., 2], E._consts(self.dtype)), -1)[..., self.yc]

    def _spherical(self, diff, p, name):
        """A spherical filter: an MLP of |ev_j - ev_i|^2 per degree entry."""
        d2 = diff * diff
        c = jnp.stack([jnp.where(self.md == e, d2, 0.0).sum(-1) * self.m.cdeg[e] for e in range(self.ND)], -1)
        l1, l2 = p[f"{name}_layer_1"], p[f"{name}_layer_2"]
        return jax.nn.silu(c @ l1["kernel"] + l1["bias"]) @ l2["kernel"] + l2["bias"]

    def _attend(self, li, x, ev, d, r, ok, nbr):
        """Layer li's attention: (x_in + messages, ev + messages)."""
        m, ND, G = self.m, self.ND, self.G
        p = self.params[f"layers_{li}"]["attention_block"]
        t1v, t1d, t2v, t2d = m.tables[li]
        x_in = m._x_in(li, x, self.elem)
        q1, k1, v1, q2, k2 = self._project(li, x_in)
        ce = jnp.where(ok, self._cut(r), 0.0) * self.inv_nc
        i0, u = E._table_coords(self._floor(r, nbr), self.spacing, t1v.shape[0] - 1, column=False)
        u = u[..., None]

        def radial(tv, td):
            return E._hermite(tv[i0], tv[i0 + 1], td[i0], td[i0 + 1], u, self.spacing)
        diff = jnp.where(ok[..., None], ev[nbr] - ev[:, None, :], 0.0)
        w1 = self._spherical(diff, p, "spherical_filter1") + radial(t1v, t1d)
        w2 = self._spherical(diff, p, "spherical_filter2") + radial(t2v, t2d)

        def heads(v):
            return v.reshape(v.shape[:-1] + (ND, G))
        a1 = ce[..., None] * (heads(q1)[:, None] * heads(w1) * heads(k1)[nbr]).sum(-1)
        a2 = ce[..., None] * (heads(q2)[:, None] * heads(w2) * heads(k2)[nbr]).sum(-1)
        x1 = x_in + jnp.einsum("nkh,nkhg->nhg", a1, heads(v1)[nbr]).reshape(self.n, -1)
        ev1 = ev + jnp.einsum("nkm,nkm->nm", a2[..., self.md], self._ylm(d, r))
        return x1, ev1

    def _proj_matrix(self, li):
        """Layer li's block-diagonal [F, 5F] projection matrix (cached per layer)."""
        if li not in self._proj:
            p = self.params[f"layers_{li}"]["attention_block"]
            ND, G = self.ND, self.G
            Wt = np.zeros((ND * G, 5 * ND * G))
            for c, w in enumerate(("Wq1", "Wk1", "Wv1", "Wq2", "Wk2")):
                Wh = np.asarray(p[w], np.float64)                    # [heads, out, in]
                for h in range(ND):
                    Wt[h * G:(h + 1) * G, c * ND * G + h * G:c * ND * G + (h + 1) * G] = Wh[h].T
            self._proj[li] = Wt
        return self._proj[li]

    def _project(self, li, x_in):
        """q1 k1 v1 q2 k2 of layer li as the engine's _project, in one product with the five
        per-head projections as a block-diagonal [F, 5F] matrix (one GEMM, not five batched
        small ones: XLA's CPU backend runs the latter slowly)."""
        out = jnp.split(x_in @ jnp.asarray(self._proj_matrix(li), x_in.dtype), 5, axis=-1)
        if self.statics["qk_norm"]:
            from .blocks import functional_rms_norm
            n = x_in.shape[0]
            out = [functional_rms_norm(o.reshape(n, self.ND, self.G)).reshape(n, -1) if i in (0, 1, 3, 4) else o
                   for i, o in enumerate(out)]
        return out

    def _layer0_tables(self):
        """Layer 0 sees ev = 0 and x0 per element, so each head's score is a function of the
        two elements and r: the radial tables contracted with q k per element pair, and the
        spherical filters' constant (their input is 0). (C, values, d/dr) per channel, and v
        per element."""
        m, ND, G, T = self.m, self.ND, self.G, self.T
        p = self.params["layers_0"]["attention_block"]
        xe = m._x_in(0, None, jnp.arange(T))
        q1, k1, v1, q2, k2 = [o.reshape(T, ND, G) for o in m._project(0, xe)]
        out = []
        for (q, k), name, (tv, td) in (((q1, k1), "spherical_filter1", m.tables[0][:2]),
                                       ((q2, k2), "spherical_filter2", m.tables[0][2:])):
            l1, l2 = p[f"{name}_layer_1"], p[f"{name}_layer_2"]
            const = (jax.nn.silu(l1["bias"]) @ l2["kernel"] + l2["bias"]).reshape(ND, G)
            qk = q[:, None] * k[None, :]
            out.append(((qk * const).sum(-1).reshape(T * T, ND),
                        jnp.einsum("abhg,shg->absh", qk, tv.reshape(-1, ND, G)).reshape(T * T, -1, ND),
                        jnp.einsum("abhg,shg->absh", qk, td.reshape(-1, ND, G)).reshape(T * T, -1, ND)))
        return out, v1

    def _attend0(self, d, r, ok, nbr):
        (C1, P1v, P1d), (C2, P2v, P2d) = self._layer0[0]
        ce = jnp.where(ok, self._cut(r), 0.0) * self.inv_nc
        i0, u = E._table_coords(self._floor(r, nbr), self.spacing, P1v.shape[1] - 1, column=False)
        u = u[..., None]
        eb = self.elem[nbr]
        pair = self.elem[:, None] * self.T + eb

        def table(Pv, Pd):
            return E._hermite(Pv[pair, i0], Pv[pair, i0 + 1], Pd[pair, i0], Pd[pair, i0 + 1], u, self.spacing)
        s1 = ce[..., None] * (C1[pair] + table(P1v, P1d))
        s2 = ce[..., None] * (C2[pair] + table(P2v, P2d))
        per_elem = jnp.einsum("nkh,nke->neh", s1, jax.nn.one_hot(eb, self.T, dtype=self.dtype))
        x1 = self.m._x_in(0, None, self.elem) + jnp.einsum("neh,ehg->nhg", per_elem, self._layer0[1]).reshape(self.n, -1)
        ev1 = jnp.einsum("nkm,nkm->nm", s2[..., self.md], self._ylm(d, r))
        return x1, ev1

    def _repulsion(self, r, ok, nbr):
        """so3lr's short-range repulsion (NLH, or the legacy model's ZBL): half of each pair
        from each end."""
        m = self.m
        za, zb = self.z[:, None], self.z[nbr]
        lo, hi = jnp.minimum(za, zb) - 1, jnp.maximum(za, zb) - 1
        tab = ((lo * m.zmax + hi) * m.nk)[..., None] + jnp.arange(m.nk)
        screen = (m.rep_a[tab] * jnp.exp(-m.rep_b[tab] * r[..., None])).sum(-1)
        e = E._switch(r, 0.0, 1.5)[0] * self._cut(r) * E.ASE_UNITS["ke"] * (za * zb).astype(self.dtype) / r * screen
        return 0.5 * jnp.where(ok, e, 0.0).sum()

    def _long_range(self, r, ok, nbr, q, a0, c6):
        """Electrostatics (tabulated phi, with PME its real-space part) and dispersion (with
        dispersion PME the real-space residual): half of each pair from each end."""
        m, c = self.m, self.lr
        e = jnp.zeros((), self.dtype)
        i0, u = E._table_coords(jnp.minimum(r, c["r_tab"]) if self.far else r, c["phs"], m.phi_v.shape[0] - 1,
                                column=False)

        def table(tv, td):
            return E._hermite(tv[i0], tv[i0 + 1], td[i0], td[i0 + 1], u, c["phs"])
        if m.elec:
            phi = table(m.phi_v, m.phi_d)
            if self.far:
                phi = jnp.where(r > c["r_tab"], E._far_field(r, self.rc_lr, True)[0], phi)
            e = e + 0.5 * jnp.where(ok, c["ke"] * q[:, None] * q[nbr] * phi, 0.0).sum()
        if m.disp:
            al = m.alphas[self.z - 1] * a0
            c6s = m.c6tab[self.z - 1] * c6
            al_a, al_b, c6_a, c6_b = al[:, None], al[nbr], c6s[:, None], c6s[nbr]
            c6p = 2.0 * c6_a * c6_b * al_a * al_b / (al_a * al_a * c6_b + al_b * al_b * c6_a)
            a17 = jnp.exp(jnp.log(0.5 * (al_a + al_b)) / 7.0)
            rv = c["fs"] * a17
            b0, b1, b2, b3 = _GAMMA_FIT
            sg = ((b3 * rv + b2) * rv + b1) * rv + b0
            ig = 2.0 * sg * sg                               # 1 / gamma
            p = c["gsc"] * 5.08 * a17
            R = r / c["bohr"]
            R2, p2 = R * R, p * p
            R6, p6 = R2 * R2 * R2, p2 * p2 * p2
            v = (-c6p / (R6 + p6) - 5.0 * ig * c6p / (R6 * R2 + p6 * p2)
                 - 245.0 / 8.0 * ig * ig * c6p / (R6 * R2 * R2 + p6 * p2 * p2))
            if m.pme_disp:
                v = v + jnp.sqrt(c6_a * c6_b) * table(m.c6lr_v, m.c6lr_d)
            w = E._switch(r, c["dstart"], self.rc_lr)[0]
            e = e + 0.5 * jnp.where(ok, c["hartree"] * w * v, 0.0).sum()
        return e

    def _pme_kernel(self, shape, Lk, smearing, kind, bspline=False):
        """K(k^2) on the half spectrum of the mesh and dK/d(k^2): the box's (computed once per box)."""
        pot_fn, _ = E._pme_potential(kind)
        k2 = sum(E._k2_axes(shape, Lk, self.dtype))
        K, dK = jax.jvp(functools.partial(pot_fn.lr, smearing), (k2,), (jnp.ones_like(k2),))
        if bspline:
            inf = E.p3m_influence(shape, 4, self.dtype)
            K, dK = K * inf, dK * inf
        return K, dK

    def _mesh_cpp(self, R, L0, eps, q, w_disp, kerns, strain, meshes, pme_cst):
        """PME mesh terms on the C++ path (pme.cc for power-of-two meshes, else XLA FFT fallback)."""
        active = [(k, sh) for k, sh in enumerate(meshes) if sh is not None]
        if active and all(v > 1 and (v & (v - 1)) == 0 for _, sh in active for v in sh):
            acc = jnp.promote_types(R.dtype, self.dtype)
            e = jnp.zeros((), acc)
            for k, sh in active:
                w = q if k == 0 else w_disp
                e2 = self._make_cpp_pme(k, sh, strain=strain)(R, w, eps, L0, *kerns[k], pme_cst[k])
                e = e + e2[0].astype(acc) + e2[1].astype(acc)
            return e
        return self._mesh(R, L0, eps, q, None, w_disp=w_disp, meshes=meshes)

    def _mesh(self, R, L0, eps, q, c6, w_disp=None, meshes=None):
        """PME's mesh parts via XLA FFTs (jnp path and non-power-of-two fallback)."""
        m, c, dt = self.m, self.lr, self.dtype
        mesh_el, mesh_disp = self.meshes if meshes is None else meshes

        def run(R, w, eps, L0, kind):
            L = E.strained_numbers(L0, eps)
            pos3 = tuple((R * (1 + eps))[:, a] for a in range(3))
            if kind == 0:
                e, g, f, s = E.pme_electrostatics(pos3, w, L, mesh_el, m.pme_el[0], c["ke"], dt,
                                                  bspline=m.pme_bspline)
            else:
                e, g, f, s = E.pme_dispersion(pos3, w, L, mesh_disp, m.pme_disp[0], c["bohr"], c["hartree"], dt)
            return e.sum(), (g.astype(w.dtype), jnp.stack(f, -1).astype(R.dtype), s.astype(eps.dtype), L0)
        part = jax.custom_vjp(lambda R, w, eps, L0, kind: run(R, w, eps, L0, kind)[0], nondiff_argnums=(4,))
        part.defvjp(lambda R, w, eps, L0, kind: run(R, w, eps, L0, kind),
                    lambda kind, res, ct: (-res[1] * ct, res[0] * ct, res[2] * ct, jnp.zeros_like(res[3])))
        e = jnp.zeros((), dt)
        if m.pme_el:
            e = e + part(R, q, eps, L0, 0)
        if m.pme_disp:
            if w_disp is None:
                w_disp = jnp.sqrt(jnp.maximum(m.c6tab[self.z - 1] * c6, 0.0))
            e = e + part(R, w_disp, eps, L0, 1)
        return e

    def pme_kernels(self, L):
        """The PME meshes' kernels (K, dK/dk^2) for a box's numbers L and the active meshes (computed
        once per box)."""
        m, c = self.m, self.lr
        if not (m.pme_el or m.pme_disp):
            return (None, None)
        meshes = self.meshes
        key = (tuple(np.asarray(L, np.float64).tolist()), meshes)
        if self._kern_key != key:
            if self._kern_fn is None:
                def f(L, ms):
                    el = (self._pme_kernel(ms[0], L, m.pme_el[0], "coulomb", bspline=m.pme_bspline)
                          if m.pme_el else None)
                    disp = (self._pme_kernel(ms[1], L / c["bohr"], m.pme_disp[0] / c["bohr"], "c6")
                            if m.pme_disp else None)
                    return el, disp
                self._kern_fn = jax.jit(f, static_argnums=1)
            self._kern = self._kern_fn(jnp.asarray(L, self.position_dtype), meshes)
            self._kern_key = key
        return self._kern

    def _energy_cpp(self, R, L, eps, sr, kerns, state, meshes, strain=True):
        """Fused C++ forward/backward energy pipeline (GeoL0 -> PostProj/Attn -> PostHeads -> Rep/LR/PME)."""
        m, dt = self.m, self.dtype
        com = state["common"]
        nbr, rev, pidx, cnt = sr
        Rs = R * (1 + eps)
        Ls = jnp.zeros(3, R.dtype) if L is None else E.strained_numbers(L, eps)
        o = self._cpp_geol0(Rs, Ls, nbr, cnt, rev, (state["geol0"], com))
        rr, pe, ev1 = o[-3:]
        nl = self.statics["num_layers"]
        slots = [None] + [o[3 * c:3 * c + 3] for c in range(nl - 1)]
        if self._cpp_postproj is not None:
            outs = self._cpp_postproj[0](pe, ev1, (state["postproj"][0], com))
            for li in range(1, nl):
                x_res, ev, ev_res, q1, k1, v1, q2, k2 = outs
                mx, mev = self._cpp_layers[li](nbr, rev, pidx, *slots[li], q1, k1, v1, q2, k2, ev.astype(dt),
                                               (state["layers"][li], com))
                if li == nl - 1:
                    outs = self._cpp_postheads(x_res, mx, ev_res, mev, (state["postheads"], com))
                else:
                    outs = self._cpp_postproj[li](x_res, mx, ev_res, mev, (state["postproj"][li], com))
        else:
            x1 = m._x_in(0, None, com.elem) + jnp.einsum("neh,ehg->nhg", pe, self._layer0[1]).reshape(self.n, -1)
            x, ev = m._post(0, x1, ev1)
            for li in range(1, nl):
                x_in = m._x_in(li, x, com.elem)
                q1, k1, v1, q2, k2 = self._project(li, x_in)
                mx, mev = self._cpp_layers[li](nbr, rev, pidx, *slots[li],
                                               *(v.astype(dt) for v in (q1, k1, v1, q2, k2)), ev.astype(dt),
                                               (state["layers"][li], com))
                x, ev = m._post(li, x_in + mx, ev + mev)
        acc = jnp.promote_types(R.dtype, dt)
        if self._cpp_postheads is not None:
            e2, q, al, c6s, *pme = outs
            e_loc = e2[0].astype(acc) + e2[1].astype(acc)
            q_mesh = pme.pop(0) if m.pme_el else None
            w_disp = pme.pop(0) if m.pme_disp else None
        else:
            e_heads, raw_q, a0, c6 = m._heads(x, com.z)
            e_loc = e_heads.astype(acc).sum()
            q = q_mesh = m._equilibrated(raw_q)
            al = (m.alphas[com.z - 1] * a0).astype(dt)
            c6s = (m.c6tab[com.z - 1] * c6).astype(dt)
            w_disp = jnp.sqrt(jnp.maximum(m.c6tab[com.z - 1] * c6, 0.0)) if m.pme_disp else None
        e = e_loc + self._cpp_rep(nbr, rr, (state["rep"], com)).astype(acc)
        if m.elec or m.disp:
            e_lr = self._cpp_lr(R, eps, jnp.zeros(3, R.dtype) if L is None else L, q.astype(dt), al, c6s, state["lr"])
            e = e + e_lr.astype(acc)
        if m.pme_el or m.pme_disp:
            e = e + self._mesh_cpp(R, L, eps, q_mesh, w_disp, kerns, strain, meshes, state["pme"]).astype(acc)
        return e

    def _energy(self, R, L, eps, sr, lr, meshes):
        """The energy at positions R in the box L (None: free space) strained by eps per
        axis (positions and box scaled by 1 + eps; derivative at 0), the partners sr, lr."""
        m = self.m
        Ls = None if L is None else E.strained_numbers(L, eps)
        Rs = R * (1 + eps)
        d, r, ok = self._geometry(Rs, sr[0], sr[1], Ls, self.rc)
        nbr = sr[0]
        x, ev = None, jnp.zeros((self.n, self.M), self.dtype)
        for li in range(self.statics["num_layers"]):
            x1, ev1 = self._attend0(d, r, ok, nbr) if li == 0 else self._attend(li, x, ev, d, r, ok, nbr)
            x, ev = m._post(li, x1, ev1)
        e_loc, raw_q, a0, c6 = m._heads(x, self.z)
        q = m._equilibrated(raw_q)
        acc = jnp.promote_types(R.dtype, self.dtype)
        _, rl, okl = self._geometry(Rs, *lr, Ls, self.rc_lr)
        e_lr = self._long_range(rl, okl, lr[0], q, a0, c6)
        e = e_loc.astype(acc).sum() + self._repulsion(r, ok, nbr).astype(acc) + e_lr.astype(acc)
        if m.pme_el or m.pme_disp:
            e = e + self._mesh(R, L, eps, q, c6, meshes=meshes).astype(acc)
        return e

    # ---- calls ----------------------------------------------------------------------------
    def energy_forces_strain(self, R, box=None, *, as_arrays=False):
        """(energy, forces [n, 3], dE/d(strain) per axis [3]) at positions R (A) in the
        engine's box, or ``box`` (one of the same PME mesh). The axes are those of the box in
        cell.py's standard form (``rotation``: None where it is given that way; the three add up
        to the same in any frame). as_arrays: return JAX arrays directly without NumPy conversion."""
        e, F, geps = self._evaluate(R, box, True)
        if as_arrays:
            return e, F, geps
        return float(e), np.asarray(F, np.float64), np.asarray(geps, np.float64)

    def energy_forces(self, R, box=None, *, as_arrays=False):
        """(energy, forces [n, 3]) as energy_forces_strain, from a compiled call that does not
        differentiate by the strain (the C++ kernels; the jnp path's call is the same)."""
        e, F, _ = self._evaluate(R, box, False)
        if as_arrays:
            return e, F
        return float(e), np.asarray(F, np.float64)

    def _box(self, box):
        """(the box's numbers, the rotation into their frame) of ``_checked_box`` (the engine's when
        None), checked once per box."""
        if box is None:
            return self.box, self.rot
        arr = np.asarray(box, np.float64)
        key = (arr.shape, arr.tobytes())
        if key != self._box_key:
            now = _checked_box(arr, self.rc, self.rc_lr)
            if not self.periodic:
                raise ValueError("CPU engine: a box for an engine built for free space")
            self._box_now = now
            self._box_key = key
        return self._box_now

    def rotation(self, box=None):
        """The rotation that takes the box (default the engine's) to its standard form (cell.py), None
        where it is in it already."""
        return self._box(box)[1]

    @staticmethod
    def _turn(R, rot):
        return R if rot is None else R @ rot

    def _evaluate(self, R, box, strain):
        L, rot = self._box(box)
        pd = self.position_dtype
        if not np.isfinite(R).all():
            acc = jnp.promote_types(pd, self.dtype)
            return (jnp.asarray(jnp.nan, acc), jnp.full((self.n, 3), jnp.nan, pd),
                    jnp.full((3,), jnp.nan, pd) if strain else None)
        # the box and eps (zeros) as device arrays, made again only when the box changes
        lkey = None if L is None else (L.tobytes(), None if rot is None else rot.tobytes())
        if self._dev is None or self._dev_key != lkey:
            self._dev = (None if L is None else jnp.asarray(L, pd), None if rot is None else jnp.asarray(rot, pd),
                         jnp.zeros(3, pd))
            self._dev_key = lkey
        Lj, rotj, eps = self._dev
        if self.kernels == "cpp":
            # the run-time team (serial.cc; the process's, for calls traced with self.workers:
            # set before every call, other engines may share the traced value)
            self._lib.so3lr_pin_compact(int(self._compact))
            self._lib.so3lr_team_set(int(self.workers), int(self.team))
            # rows, energy, forces (permuted/negated/net-free inside jit) in one program; rows cut
            # short (more partners than K) widen and the call runs again
            if self.K["sr"] is None:
                # Neighbour count per atom is invariant under atom permutation.
                self._rows_cpp("sr", self.rc, self._turn(np.asarray(R, np.float64).reshape(self.n, 3), rot), L,
                               size_only=True)
            new = (len(self._calls), self.builds)
            # the positions in as numpy (or an already-matching JAX array) and the outputs out by
            # np.asarray: the jitted call's own (C++) dispatch moves them, where jnp.asarray and
            # jax.device_get took ~0.2 ms a call in Python (a 40-atom molecule on one core ~10%
            # faster a call, the same bits)
            if isinstance(R, jax.Array) and R.dtype == pd and R.shape == (self.n, 3):
                Rn = R
            else:
                Rn = np.ascontiguousarray(R, pd).reshape(self.n, 3)
            kerns = self.pme_kernels(L) if self.periodic else (None, None)
            t0 = time.perf_counter()
            while True:
                e, F, geps, most = self._call_cpp(self.K["sr"], strain, self.meshes)(
                    Rn, Lj, eps, kerns, self._state, rotj)
                if int(most) <= self.K["sr"]:
                    break
                self._widen("sr", int(most))
            if self._tuning is not None:
                self._tune(time.perf_counter() - t0, strain, new == (len(self._calls), self.builds))
            return e, F, geps
        R = self._turn(np.asarray(R, np.float64).reshape(self.n, 3), rot)
        if self.perm is not None:
            R = np.take(R.reshape(-1), self._pidx3, mode="clip").reshape(self.n, 3)
        sr, lr = self.rows(R, L)
        return self._call_jnp(self.meshes)(jnp.asarray(R, pd), Lj, eps, sr, lr, rotj)

    def _call_jnp(self, meshes):
        """Jitted jnp (energy, forces, dE/d(strain)) keyed by PME meshes, with unperm/net-force fused."""
        if meshes not in self._vg_calls:
            unperm = None if self._unperm is None else jnp.asarray(self._unperm, jnp.int32)
            net_free = self._remove_net_force
            net_weights = self._net_weights

            def call(R, L, eps, sr, lr, rot=None):
                e, (gR, geps) = jax.value_and_grad(
                    lambda R_, eps_: self._energy(R_, L, eps_, sr, lr, meshes), argnums=(0, 1))(R, eps)
                F = E._turned(-gR, rot, back=True)
                if unperm is not None:
                    F = F[unperm]
                if net_free:
                    F = remove_net_force_array(F, net_weights)
                return e, F, geps
            self._vg_calls[meshes] = jax.jit(call)
        return self._vg_calls[meshes]

    def _set_team(self, threads, release=True, stop_tuning=True):
        """The calls from now on on `threads` threads (serial.cc's run-time team; the traced
        team, self.workers, is the program's). release: the heap's free pages given back first
        (cpp.release_memory: the next call faults them in where the new team's threads run)."""
        threads = max(1, int(threads))
        if threads != self.team and release:
            from . import cpp
            cpp.release_memory()
        self.team = threads
        if stop_tuning:
            self._tuning = None
        if self.kernels == "cpp":
            self._lib.so3lr_team_set(int(self.workers), threads)

    def _tune(self, dt, strain, clean):
        """Time candidate thread teams (one socket vs all) and pick the faster one."""
        tu = self._tuning
        tu["calls"] += 1
        if tu["calls"] <= TUNE_WARM or not clean:
            return
        cands = self._cands
        if "kind" in tu and strain != tu["kind"]:
            # Call kind changed mid-tuning (e.g. FIRE ended and NPT began): restart timing for the
            # new kind from cands[0] so the engine is never left stranded on a trial team.
            tu["kind"] = strain
            tu["times"] = {}
            tu["i"] = 0
            if self.team != cands[0]:
                self._set_team(cands[0], stop_tuning=False)
                tu["settle"] = True
                return
            tu.pop("settle", None)
        else:
            tu.setdefault("kind", strain)
        if tu.pop("settle", False):
            return
        times = tu["times"].setdefault(cands[tu["i"]], [])
        times.append(dt)
        if len(times) < TUNE_CALLS:
            return
        if tu["i"] + 1 < len(cands):
            tu["i"] += 1
            self._set_team(cands[tu["i"]], stop_tuning=False)
            tu["settle"] = True
            return
        med = {k: float(np.median(v)) for k, v in tu["times"].items()}
        first = cands[0]
        best = min(med, key=med.get)
        pick = best if med[best] < (1.0 - TUNE_MARGIN) * med[first] else first
        self._set_team(pick, release=False, stop_tuning=True)
        self.team_times = med
        if self.kernels == "cpp":
            from . import cpp
            cpp.release_memory()
        import logging
        logging.getLogger("SO3LR").info(
            "CPU engine: %d atoms, running on %d threads (median call %s)", self.n, pick,
            ", ".join(f"{k}t {1e3 * v:.1f} ms" for k, v in med.items()))

    def _call_cpp(self, K, strain, meshes):
        """The jitted (energy, forces, dE/d(strain), most partners) with rows of K built in the
        program (rows.cc's FFI call), atom permutation/negation/net-force removal fused inside the
        jitted call, weights/tables passed as explicit pytree args, and keyed by (K, strain, meshes).
        strain False: dE/d(strain) None (PME meshes skip virial sums)."""
        key = (K, bool(strain), meshes)
        if key not in self._calls:
            sds = jax.ShapeDtypeStruct
            n = self.n
            sfx = "F64" if self.position_dtype == np.float64 else "F32"
            S = self._attn_sched(K)
            has_perm = self.perm is not None
            net_free = self._remove_net_force
            rows = jax.ffi.ffi_call(f"{self._prefix}_rows_{sfx}", (sds((n, K), jnp.int32), sds((n,), jnp.int32),
                                                                  sds((n, K), jnp.int32),
                                                                  sds((n, K) if S is None else (S,), jnp.int32),
                                                                  sds((1,), jnp.int32)))

            def call(R, L, eps, kerns, state, rot=None):
                R = E._turned(R, rot)
                R_ord = R[state["perm"]] if has_perm else R
                box = jnp.zeros(3, R_ord.dtype) if L is None else L
                nbr, cnt, rev, pidx, most = rows(R_ord, box, cut=np.float64(self.rc), threads=np.int64(self.workers))
                sr = (nbr, rev, pidx, cnt)
                if not strain:
                    e, gR = jax.value_and_grad(
                        lambda R_: self._energy_cpp(R_, L, eps, sr, kerns, state, meshes, strain=False))(R_ord)
                    geps = None
                else:
                    e, (gR, geps) = jax.value_and_grad(
                        lambda R_, eps_: self._energy_cpp(R_, L, eps_, sr, kerns, state, meshes, strain=True),
                        argnums=(0, 1))(R_ord, eps)
                F = E._turned(-gR, rot, back=True)
                if has_perm:
                    F = F[state["unperm"]]
                if net_free:
                    F = remove_net_force_array(F, state.get("net_weights"))
                return e, F, geps, most[0]
            self._calls[key] = jax.jit(call)
        return self._calls[key]
