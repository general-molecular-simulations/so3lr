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

* many structures at once: ``so3lr.flash.many`` (pinned single-core worker processes).

It takes orthorhombic boxes at least twice the larger cutoff across (its rows hold one image of
each partner, the minimum image) or free space (box None); the long range in real space or with
PME (not Ewald or P3M); float32, float64, or a float32 model around float64 positions (mixed).
energy_forces (MD) runs a compiled call of its own that does not differentiate by the strain,
energy_forces_strain (NPT, stress) one that does. Rows that fill up widen (one compile). Its
energy and forces are so3lr's: float64 matches the neighbour-list model to rounding; the float32
model's results do not depend on the threads (the same bits on 24, 48 and 96 threads for 1.5k
waters), while float64 calls differ in the last bits from call to call (forces ~1e-15 relative).

Building: the kernels are compiled with the system's C++ compiler on first use (a few
minutes; cached by source, flags, compiler, CPU model and JAX version: ``cpp``). They need C++17 and
OpenMP: GCC 11 or newer (cpp.MIN_GCC; RHEL 8's system g++ 8.5 does not build them); Apple's clang has no OpenMP, so
on macOS they run on one thread.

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
  SO3LR_CPU_ATTN           the attention's path: auto (default: halo from 32768 atoms on a team
                           spanning two sockets, else gather), gather, halo, colour (less memory,
                           never faster)
  SO3LR_ATTN_KEEP          filters | none: whether the gather path keeps each pair's filters for
                           the backward (default: none on a team spanning two sockets, or from 16
                           threads at F = 128, else filters; the tuner times the other too)
  SO3LR_B3_RING_KB, SO3LR_B3_WIN
                           keeping none: a thread's ring of its recent filter builds (512 KiB; 0:
                           off) and, in a -DNO_B23 build, the window in atoms B3 reuses it over
  SO3LR_ATTN_HALO_ATOMS    where auto takes the halo path (32768)
  SO3LR_ATTN_RPT, SO3LR_ATTN_RANGES
                           the halo schedule's ranges per thread, or in all
  SO3LR_ATTN_K, SO3LR_ATTN_BETA
                           the colour schedule's colours per axis and its cost model
  SO3LR_ATTN_SPIN          spins at the attention's barriers before sleeping (2000)
  SO3LR_CPU_SERIAL         auto (default: from 4096 atoms, or 1024 on a pinned subset of the cores),
                           server, off: the kernels on the library's own thread (serial.cc)
  SO3LR_CPU_SERVER_HOME, SO3LR_CPU_SERVER_SPIN
                           0: that thread not kept on the team's first CPU; its spins
  SO3LR_PME_FFT_SERIAL     PME meshes of fewer points run their FFTs on one thread (32768)
  SO3LR_CPU_GLUE           the per-atom glue run as C++ kernels (default heads,post,geo,pme,fuse;
                           empty: XLA's ops; fuse: each post block with the next layer's
                           projections or the heads as one kernel each way)
  SO3LR_CPU_PROJ=xla, SO3LR_CPU_FFT=xla
                           XLA's projections, XLA's FFTs
  SO3LR_CPU_FLAGS          extra compiler flags (a library of their own)
  SO3LR_SHARE_TABLES=0     so3lr.flash.many: each worker keeps its own radial tables (cpp/shro.h)
  SO3LR_MANY_CPUS          internal: so3lr.flash.many's worker CPU sets
"""
from __future__ import annotations

import os
import time

import numpy as np
import jax
import jax.numpy as jnp

from .check import cpu_box_problem as box_problem
from .cpp import compile_cache, single_arena

single_arena()          # before anything starts JAX's CPU client (cpp.single_arena: 40% of an MD step)
compile_cache()         # $SO3LR_CPU_COMPILE_CACHE: JAX's persistent compilation cache (opt-in)

from so3lr.mlff.nn.embed.embed_sparse import PAIR_FLOOR_WIDTH  # noqa: E402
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
KEEP_SPARE = 16             # attn.cc's: the run-time keep buffer's spare elements after the filters' rows
ARENA_ATOMS = 800           # from here a call's scratch passes 64 MiB, the most a thread's own malloc arena holds
_GAMMA_FIT = (-0.00433008, 0.24428889, 0.04125273, -0.00078893)    # so3lr's gamma(R_vdW) cubic
_WARNED = {}


def _spatial_order(R, box, cell):
    """Atoms by the Morton (Z-order) index of their cells (cell-wide, the box's or the
    positions' bounding box), stable within a cell."""
    if box is not None:
        L = np.diag(np.asarray(box, np.float64).reshape(3, 3))
        x = np.mod(R, L) / L
        nc = np.maximum(np.floor(L / cell), 1)
    else:
        lo, hi = R.min(0), R.max(0)
        ext = np.maximum(hi - lo, 1e-9)
        x = (R - lo) / ext
        nc = np.maximum(np.ceil(ext / cell), 1)
    c = np.minimum((x * nc).astype(np.int64), (nc - 1).astype(np.int64))
    c = np.minimum(c, 1023)

    def spread(v):                       # 10 bits -> every third of 30
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        return (v | (v << 2)) & 0x09249249
    key = spread(c[:, 0]) | (spread(c[:, 1]) << 1) | (spread(c[:, 2]) << 2)
    return np.argsort(key, kind="stable")


def _workers(n=0):
    """Threads for the kernels and the neighbour search: $SO3LR_CPU_THREADS, else, below
    SMT_ATOMS atoms (n), the physical cores of the CPUs this process may run on (a core's second
    hardware thread left idle), else its CPUs. Water MD on every CPU of a two-socket node, threads
    two a core against one: 3-15% slower at 12k-98k on one, ~15% slower at 12k and ~4% faster at
    98k on another."""
    if os.environ.get("SO3LR_CPU_THREADS"):
        return max(1, int(os.environ["SO3LR_CPU_THREADS"]))
    socks = _sockets() if n < SMT_ATOMS else []
    if socks:
        return sum(socks)
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:            # macOS
        return os.cpu_count() or 1


def _sockets():
    """The physical cores of the CPUs this process may run on, per socket (package), in the
    kernels' order (pin.h's ordered_cpus: the socket with the most of them first); [] where the
    topology is unknown (not Linux)."""
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except AttributeError:
        return []
    cores = {}
    for c in cpus:
        try:
            with open(f"/sys/devices/system/cpu/cpu{c}/topology/physical_package_id") as f:
                pkg = int(f.read())
            with open(f"/sys/devices/system/cpu/cpu{c}/topology/core_id") as f:
                core = int(f.read())
        except (OSError, ValueError):
            return []
        cores.setdefault(pkg, set()).add(core)
    return sorted((len(v) for v in cores.values()), reverse=True)


def team(n):
    """The kernels' teams for an engine of n atoms: (traced, start, other, compact).

    traced: the threads the program is traced with (the kernels' "threads" attribute; the
    attention's path, halo or gather, follows it); start: the team the calls run with at first
    (serial.cc's run-time team; whether the gather path keeps its filters follows that: attn.cc's
    so3lr_attn_keep, CpuSO3LR._keep_plan); other: the team timed against it after a few calls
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
    """W [K, N], its columns zero-padded to whole 256-bit vectors, as panels of one vector of
    columns (dense.h's layout: panel p = W[:, p W8:(p + 1) W8], row-major, one after another)."""
    w8 = 32 // np.dtype(dt).itemsize
    W = np.asarray(W, np.float64)
    K, N = W.shape
    W = np.pad(W, ((0, 0), (0, -N % w8)))
    return jnp.asarray(W.reshape(K, -1, w8).transpose(1, 0, 2).reshape(-1), dt)


def _heads_cotangents(ct, el, disp, none):
    """The heads' outputs' cotangents (E, q, alpha, C6, then q again with PME electrostatics and
    w with dispersion PME) in the heads kernels' order (E, q, q again, alpha, C6, w), none for
    the outputs not there."""
    ge, gq, gal, gc6 = ct[:4]
    rest = list(ct[4:])
    gq2 = rest.pop(0) if el else none
    gw = rest.pop(0) if disp else none
    return ge, gq, gq2, gal, gc6, gw


class CpuSO3LR:
    """Energy, forces and dE/d(strain) of SO3LR for atoms ``z`` in an orthorhombic ``box``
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
                 equilibration_charge=None, pme_electrostatics=None, pme_dispersion=None, position_dtype=None,
                 kernels="auto", positions=None):
        z = np.asarray(z).astype(np.int32).reshape(-1)
        self.n = int(z.shape[0])
        # atoms in space-filling-curve order of ``positions`` (each atom's partners near it in
        # memory); the calls take and give the caller's order
        self.perm = None if positions is None else _spatial_order(
            np.asarray(positions, np.float64).reshape(self.n, 3), box, float(statics["cutoff"]))
        if self.perm is not None:
            z = z[self.perm]
            unperm = np.argsort(self.perm)              # the caller's order from the engine's (forces)
            # the orders as indices into the flattened [n, 3] arrays, for np.take (one gather of n 3
            # values: numpy's row indexing took 0.17-0.19 ms each way at 12k atoms)
            self._pidx3 = (self.perm[:, None] * 3 + np.arange(3)).reshape(-1).astype(np.intp)
            self._uidx3 = (unperm[:, None] * 3 + np.arange(3)).reshape(-1).astype(np.intp)
        why = box_problem(box, statics["cutoff"], statics["long_range_cutoff"])
        if why:
            raise ValueError(f"CPU engine: {why}")
        if self.n >= ARENA_ATOMS and single_arena() is False and not _WARNED.get("arena"):
            _WARNED["arena"] = True
            import logging
            logging.getLogger("SO3LR").warning(
                "CPU engine: JAX started before so3lr.flash.cpu was imported, so each call's scratch "
                "(~80 KiB an atom) is mmapped and munmapped by glibc every call (40% of an MD step at 1.5k-12k "
                "atoms). Set MALLOC_ARENA_MAX=1 in the environment, or import so3lr.flash.cpu (or build "
                "So3lrEngine(engine='cpu')) before any JAX computation.")
        self.periodic = box is not None
        # the flash engine's model: its parameters, tables and per-atom functions (no kernels run)
        self.m = m = E.FlashSO3LR(
            params, statics, z, None if box is None else np.asarray(box, np.float64), total_charge=total_charge,
            total_spin=total_spin, equilibration_charge=equilibration_charge,
            pme_electrostatics=pme_electrostatics, pme_dispersion=pme_dispersion,
            size=None if self.periodic else 10.0, kernels="pallas", layer0_tables=False, sort_atoms=False)
        self.params, self.statics = params, statics
        self.box = None if box is None else np.diag(np.asarray(box, np.float64).reshape(3, 3)).copy()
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
        lrs = [float(v) for v in m.lrs]
        self.lr = dict(phs=lrs[1], ke=lrs[3], dstart=lrs[4], gsc=lrs[5], fs=lrs[6], hartree=lrs[7], bohr=lrs[8],
                       r_tab=float(m.r_tab))
        self.far = m.r_tab < self.rc_lr
        # threads for the kernels (team: the atoms' cap, one socket or all): the traced team
        # (workers), the run-time one (team) and the one timed against it after a few calls (_tune)
        self.workers, self.team, self._other, self._compact = team(self.n)
        # the (team, keep) candidates timed against each other (_tune): the two teams and, on the
        # gather path, a team that keeps no filters (so3lr_attn_keep) with both keep modes (_keep_plan;
        # dropped where there is only one candidate)
        mode = os.environ.get("SO3LR_CPU_SOCKETS", "auto").strip().lower()
        forced = os.environ.get("SO3LR_ATTN_KEEP", "").strip().lower() in ("filters", "none")
        self._keep_timed = mode in ("auto", "all") and self.n <= TUNE_ATOMS and not forced
        self._tuning = None if self._other is None and not self._keep_timed else {"calls": 0, "times": {}, "i": 0}
        self._cands = None                          # [(threads, keep width)] while timed, the start first
        self._keep_fixed = None                     # the timed choice's keep width, once timed
        self.team_times = None                      # the timed candidates' median calls (s), once timed
        self.position_dtype = (np.dtype(position_dtype) if position_dtype is not None
                               else np.dtype(np.float64 if jax.config.jax_enable_x64 else self.dtype))
        self.K = {"sr": None, "lr": None}          # partners per row, short and long range
        self.builds = 0
        self._proj = {}                             # layers' fused projections (numpy, [F, 5F])
        self._calls = {}                            # the C++ kernels' jitted calls, by row width
        # the per-atom glue between the kernels as kernels too, else XLA's ops ($SO3LR_CPU_GLUE:
        # which; heads: the heads, equilibration and the long range's inputs; post: the post blocks'
        # edges; geo: the layers' slot cotangents added in the geometry's backward; pme: each PME
        # mesh whole; fuse: each post block with the next layer's projections, one kernel each way)
        self._glue = set(os.environ.get("SO3LR_CPU_GLUE", "heads,post,geo,pme,fuse").split(","))
        # the C++ kernels' functions (_kernels; None: not built, XLA's ops or jnp instead) and the
        # attention's path (_make_cpp_attend)
        self._cpp_proj = self._cpp_post = self._cpp_pme = None
        self._cpp_geol0 = self._cpp_postproj = self._cpp_postheads = None
        self._attn_colour = self._keep_mixed = False
        # the last box checked (_box), its device arrays (_evaluate; None: not made yet) and its
        # PME meshes' kernels (pme_kernels)
        self._box_key = self._box_L = None
        self._dev = self._dev_key = None
        self._kern = self._kern_key = self._kern_fn = None
        self.kernels = self._kernels(kernels)
        self._vg = jax.jit(jax.value_and_grad(self._energy, argnums=(0, 2)))     # the jnp path's call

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
        # the layers' kernels and constants made now, outside any trace (cached across traces)
        with jax.ensure_compile_time_eval():
            self._cpp_layers = {li: self._make_cpp_attend(li) for li in range(1, self.statics["num_layers"])}
            self._cpp_l0 = self._make_cpp_layer0()
            self._cpp_rep, self._cpp_lr = self._make_cpp_pairs()
            # each layer its own copy of the slots' geometry, their cotangents added in the
            # backward kernel
            self._geo_copies = self.statics["num_layers"] if "geo" in self._glue else 1
            self._cpp_geo = self._make_cpp_geometry(self._geo_copies)
            # the geometry and layer 0 as one kernel forward (terms.cc's GeoL0Fwd)
            self._cpp_geol0 = (self._make_cpp_geol0() if "fuse" in self._glue
                               and self._geo_copies == self.statics["num_layers"] else None)
            self._cpp_proj = ({li: self._make_cpp_project(li) for li in range(1, self.statics["num_layers"])}
                              if os.environ.get("SO3LR_CPU_PROJ", "cpp") != "xla" else {})
            st = self.statics
            # the per-atom block after each attention as one C++ kernel: faster than XLA's small
            # dense layers on one thread too, and they scale poorly with threads
            self._cpp_post = ({li: self._make_cpp_post(li) for li in range(st["num_layers"])}
                              if st["ln1"] and st["rms_norm"] and not st["ln2"] else None)
            self._cpp_heads = self._make_cpp_heads() if "heads" in self._glue and not st["legacy"] else None
            # the post blocks with their input and output edges (residual adds, the next layer's
            # input, layer 0's per-element products) folded in
            self._cpp_postx = ({li: self._make_cpp_postx(li) for li in range(st["num_layers"])}
                               if self._cpp_post is not None and "post" in self._glue else None)
            # and each but the last with the next layer's projections folded in (post.cc's PostProj,
            # ProjPost): one kernel each way instead of two
            self._cpp_postproj = ({li: self._make_cpp_postproj(li) for li in range(st["num_layers"] - 1)}
                                  if self._cpp_postx is not None and "fuse" in self._glue
                                  and len(self._cpp_proj) == st["num_layers"] - 1 else None)
            # and the last with the heads folded in (post.cc's PostHeads, HeadsPost)
            self._cpp_postheads = (self._make_cpp_postheads() if self._cpp_postproj is not None
                                   and self._cpp_heads is not None else None)
            # each PME mesh whole as one kernel (its FFTs fft.h's radix-2: sides powers of two)
            m = self.m
            meshes = [(k, getattr(m, a)) for k, on, a in ((0, m.pme_el, "mesh_el"), (1, m.pme_disp, "mesh_disp")) if on]
            pow2 = all(v > 1 and v & (v - 1) == 0 for _, sh in meshes for v in sh)
            self._cpp_pme = ({k: self._make_cpp_pme(k) for k, _ in meshes}
                             if meshes and pow2 and "pme" in self._glue
                             and os.environ.get("SO3LR_CPU_FFT", "cpp") != "xla" else None)
            # the same without the virial sums, for force-only calls (energy_forces)
            self._cpp_pme_forces = ({k: self._make_cpp_pme(k, strain=False) for k in self._cpp_pme}
                                    if self._cpp_pme else None)
        return "cpp"

    def _make_cpp_heads(self):
        """The heads (engine._heads), the charge equilibration and the long range's per-atom
        inputs as one C++ kernel each way (heads.cc): x -> (E as (hi, lo), q, alpha, C6) and,
        for PME, q again (its cotangent apart: the kernel adds the two) and dispersion PME's
        weights sqrt(max(C6, 0)); its VJP the backward kernel. so3lr-tauri only (the legacy
        model's heads differ: XLA's)."""
        m, dt, sds = self.m, self.dtype, jax.ShapeDtypeStruct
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
        # per element (the engine's order): the energy's scale and offset, the three embeddings,
        # the free atom's alpha and C6
        zt = np.zeros(self.T, np.int64)
        zt[np.asarray(self.elem)] = np.asarray(self.z)

        def col(a, rows):
            return np.asarray(a, np.float64)[rows]
        tab = np.stack([col(ep["atomic_scales"], zt)[:, hi], col(ep["energy_offset"], zt)[:, hi],
                        col(pq["Embed_0"]["embedding"], zt)[:, 0], col(pa["Embed_0"]["embedding"], zt)[:, 0],
                        col(pc["Embed_0"]["embedding"], zt)[:, 0], col(m.alphas, zt - 1), col(m.c6tab, zt - 1),
                        np.zeros(self.T)], 1)
        cst = [float(np.asarray(q["bias"]).reshape(-1)[0]) for q in (
            pq["charge_dense_final_vec"], pa["hirshfeld_ratios_dense_final"], pc["c6_ratios_dense_final"])]
        Wf = [jnp.asarray(self.elem, jnp.int32), _panels(W1, dt), jnp.asarray(b1, dt), jnp.asarray(w2, dt),
              jnp.asarray(tab.reshape(-1), dt), jnp.asarray(cst + [m.total_charge], dt)]
        W1t = _panels(W1.T, dt)
        n, F = self.n, self.G * self.ND
        el, disp = bool(m.pme_el), bool(m.pme_disp)
        kw = dict(he=np.int64(sizes[0]), hq=np.int64(sizes[1]), ha=np.int64(sizes[2]), hc=np.int64(sizes[3]))
        none = jnp.zeros((0,), dt)
        HP = W1.shape[1]
        self._heads_args = (Wf, W1t, kw, HP)          # (_make_cpp_postheads)

        def kernel(x, keep):
            # keep: the hidden layer before silu [n, HP] too, for the backward (not computed again)
            e2, q, al, c6, w, pre = self._call("heads_fwd", (
                sds((2,), dt), sds((n,), dt), sds((n,), dt), sds((n,), dt), sds((n if disp else 0,), dt),
                sds((n if keep else 0, HP), dt)), x.astype(dt), *Wf, **kw)
            return (e2, q, al, c6) + ((q,) if el else ()) + ((w,) if disp else ()), pre

        def run_fwd(x):
            out, pre = kernel(x, True)
            return out, (x, pre)

        def run_bwd(res, ct):
            x, pre = res
            gx = self._call("heads_bwd", sds((n, F), dt), x.astype(dt), *Wf, W1t, pre,
                            *(g.astype(dt) for g in _heads_cotangents(ct, el, disp, none)), **kw)
            return (gx.astype(x.dtype),)
        f = jax.custom_vjp(lambda x: kernel(x, False)[0])
        f.defvjp(run_fwd, run_bwd)
        return f

    def _proj_panels(self, li):
        """Layer li's per-head projections (q1 k1 v1 q2 k2) as proj.cc takes them: per head the
        five as one dense layer, forward [G in, 5G out] (column c G + i: W_c[h][i][:]), backward
        its transpose [5G, G]."""
        dt, G, ND = self.dtype, self.G, self.ND
        p = self.params[f"layers_{li}"]["attention_block"]
        W = np.stack([np.asarray(p[w], np.float64) for w in ("Wq1", "Wk1", "Wv1", "Wq2", "Wk2")])   # [5, NH, G, G]
        Wf = jnp.concatenate([_panels(W[:, h].transpose(2, 0, 1).reshape(G, 5 * G), dt) for h in range(ND)])
        Wb = jnp.concatenate([_panels(W[:, h].reshape(5 * G, G), dt) for h in range(ND)])
        return Wf, Wb

    def _make_cpp_project(self, li):
        """Layer li's per-head projections (q1 k1 v1 q2 k2, q and k RMS-normed) as a C++ kernel:
        a function of x_in with its VJP the backward kernel, which takes the forward's normed
        outputs and their 1/rms instead of x (no projection again)."""
        dt, sds = self.dtype, jax.ShapeDtypeStruct
        Wf, Wb = self._proj_panels(li)
        n, F, ND = self.n, self.G * self.ND, self.ND
        norm = bool(self.statics["qk_norm"])
        kw = dict(norm=np.int64(norm))

        def run(x, keep):
            rows = n if keep and norm else 0            # the normed projections' 1/rms: for the backward
            return self._call("proj_fwd", (sds((n, F), dt),) * 5 + (sds((rows, 4 * ND), dt),), x.astype(dt), Wf, **kw)

        def run_fwd(x):
            q1, k1, v1, q2, k2, inv = run(x, True)
            return (q1, k1, v1, q2, k2), (q1, k1, q2, k2, inv, jnp.zeros((0,), x.dtype))

        def run_bwd(res, ct):
            *y, inv, x0 = res
            gx = self._call("proj_bwd", sds((n, F), dt), *y, inv, Wb, *(c.astype(dt) for c in ct), **kw)
            return (gx.astype(x0.dtype),)
        f = jax.custom_vjp(lambda x: tuple(run(x, False)[:5]))
        f.defvjp(run_fwd, run_bwd)
        return f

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
        tail = [jnp.asarray(m.cdeg, dt), jnp.asarray(self.md, jnp.int32)]
        Wf = [_panels(W1, dt), jnp.asarray(b1, dt), _panels(W2, dt), jnp.asarray(b2, dt), _panels(We, dt),
              jnp.asarray(np.pad(be, (0, -be.size % w8)), dt)] + tail
        Wb = [_panels(W1.T, dt), _panels(W2.T, dt), _panels(We.T, dt)] + tail
        return Wf, Wb

    def _make_cpp_post(self, li):
        """Layer li's per-atom block after the attention (engine._post: RMS norm, residual MLP,
        exchange) as one C++ kernel, a function of (x1, ev1) with its VJP the backward kernel
        (from the intermediates the forward keeps: silu' of the hidden layer, the exchange's
        vector gates)."""
        dt, sds = self.dtype, jax.ShapeDtypeStruct
        F, M, NE = self.G * self.ND, self.M, self.ND
        Wf, Wb = self._post_weights(li)
        n = self.n

        def run(x1, ev1, keep):
            rows = n if keep else 0                     # empty: the intermediates are not kept
            return self._call("post_fwd", (sds((n, F), dt), sds((n, M), dt), sds((rows, F), dt), sds((rows, NE), dt)),
                              x1.astype(dt), ev1.astype(dt), *Wf)

        def run_fwd(x1, ev1):
            x, ev, sp, upe = run(x1, ev1, True)
            return (x, ev), (x1, ev1, sp, upe)

        def run_bwd(res, ct):
            x1, ev1, sp, upe = res
            g = self._call("post_bwd", (sds((n, F), dt), sds((n, M), dt)), x1.astype(dt), ev1.astype(dt), sp, upe, *Wb,
                           ct[0].astype(dt), ct[1].astype(dt))
            return g[0].astype(x1.dtype), g[1].astype(ev1.dtype)
        f = jax.custom_vjp(lambda x1, ev1: tuple(run(x1, ev1, False)[:2]))
        f.defvjp(run_fwd, run_bwd)
        return f

    def _make_cpp_pme(self, kind, strain=True):
        """PME mesh kind (0: electrostatics, 1: dispersion) whole as one C++ kernel (pme.cc's
        PmeMesh: _pme_part_cpp's spread, FFTs, k-space products and sums, gather and per-atom
        terms, where _pme_part_cpp runs ~20 XLA ops between its kernels): (R, w, eps, L0, K, dK)
        -> E as (hi, lo), its VJP from the gradients the same call gives (dE/dR = -forces, dE/dw,
        dE/d(strain); none flows through R (1 + eps): the strain derivative holds the positions'
        share). strain False: the kernel skips the virial sums (dE/d(strain) zero), for calls
        that do not differentiate by the strain."""
        m, c, dt, sds = self.m, self.lr, self.dtype, jax.ShapeDtypeStruct
        pdt = self.position_dtype
        _, raw = E._pme_potential("coulomb" if kind == 0 else "c6")
        if kind == 0:
            shape, smearing, sign, kdiv = m.mesh_el, m.pme_el[0], c["ke"], 1.0
        else:
            shape, smearing, sign, kdiv = m.mesh_disp, m.pme_disp[0] / c["bohr"], -c["hartree"], c["bohr"]
        bg = float(raw.correction_background(smearing))
        # so3lr's Python numbers as _pme_part forms them (XLA rounds each to the model's dtype)
        cst = jnp.asarray([0.5 * sign, sign, -sign, float(raw.correction_self(smearing)), 2.0 * bg, sign * bg, kdiv],
                          pdt)
        kw = dict(n0=np.int64(shape[0]), n1=np.int64(shape[1]), n2=np.int64(shape[2]), strain=np.int64(bool(strain)))
        n = self.n

        def run(R, w, eps, L0, K, dK):
            return self._call("pme_mesh", (sds((2,), dt), sds((n,), dt), sds((n, 3), dt), sds((3,), dt)),
                              R, eps, L0, w.astype(dt), K.astype(dt), dK.astype(dt), cst, pdt=pdt, **kw)

        def run_fwd(R, w, eps, L0, K, dK):
            e2, g, f, ds = run(R, w, eps, L0, K, dK)
            return e2, (g, f, ds, R, w, eps, L0, K, dK)

        def run_bwd(res, ct):
            g, f, ds, R, w, eps, L0, K, dK = res
            c0 = ct[0]
            return ((-f * c0).astype(R.dtype), (g * c0).astype(w.dtype), (ds * c0).astype(eps.dtype),
                    jnp.zeros_like(L0), jnp.zeros_like(K), jnp.zeros_like(dK))
        f = jax.custom_vjp(lambda *a: run(*a)[0])
        f.defvjp(run_fwd, run_bwd)
        return f

    def _make_cpp_postx(self, li):
        """Layer li's post block (_make_cpp_post's) with the XLA ops around it folded in
        (post.cc's PostX): its input x_in + mx, ev + mev (layer 0: layer 0's input per element
        plus the per-element score sums pe times v1 per element, and mev), and its output
        written as the next layer's input resid_lambda x + x0_lambda x0 (the last layer: x). A
        function of (pe, mev) (layer 0) or (x_in, mx, ev, mev) returning (x_in', x_in', ev, ev):
        each twice, so that their cotangents (the projections' and the next post block's; the
        attention's and the next block's) arrive apart and the backward kernel adds them; the
        last layer's (x,). Its VJP the backward kernel, which gives pe's cotangent for layer 0."""
        dt, sds = self.dtype, jax.ShapeDtypeStruct
        F, M, NE, T = self.G * self.ND, self.M, self.ND, self.T
        last = li == self.statics["num_layers"] - 1
        Wf, Wb = self._post_weights(li)
        tab0, v1, tabx, lr, elem = self._post_edges(li)
        none = jnp.zeros((0,), dt)
        n, mode = self.n, np.int64(2 if li == 0 else 1)

        def run(args, keep):
            xa, xb, eva, evb = (args[0], none, args[1], none) if li == 0 else args
            rows = n if keep else 0
            outs = (sds((n, F), dt), sds((0 if last else n, M), dt), sds((rows, F), dt), sds((rows, NE), dt),
                    sds((rows, F), dt), sds((rows, M), dt))
            return self._call("postx_fwd", outs, *(v.astype(dt) for v in (xa, xb, eva, evb)), tab0, v1, elem, tabx, lr,
                              *Wf, mode=mode)

        def out(x, ev):
            return (x,) if last else (x, x, ev, ev)

        def run_fwd(*args):
            x, ev, sp, upe, x1k, ev1k = run(args, True)
            return out(x, ev), (sp, upe, x1k, ev1k)

        def run_bwd(res, ct):
            gxa, gxb, geva, gevb = (ct[0], none, none, none) if last else ct
            g1, gev1 = self._call("postx_bwd", (sds((n, T, NE) if li == 0 else (n, F), dt), sds((n, M), dt)),
                                  *res[2:], *res[:2], *Wb, v1, tabx, lr,
                                  *(g.astype(dt) for g in (gxa, gxb, geva, gevb)), mode=mode)
            return (g1, gev1) if li == 0 else (g1, g1, gev1, gev1)
        f = jax.custom_vjp(lambda *args: out(*run(args, False)[:2]))
        f.defvjp(run_fwd, run_bwd)
        return f

    def _make_cpp_postproj(self, li):
        """Layer li's post block with its edges (_make_cpp_postx's) and layer li + 1's projections
        (_make_cpp_project's) as one C++ kernel each way (post.cc's PostProj, ProjPost): a function of
        (pe, mev) (layer 0) or (x_in, mx, ev, mev) returning (x, ev, ev, q1, k1, v1, q2, k2): x the next
        layer's input (the next post block's residual: its projections are inside), ev twice (the
        attention's and the next post block's cotangents arrive apart). Its VJP the backward kernel,
        which computes dE/dx from the projections' cotangents block by block and goes on with the post
        block's backward. Each block's rows of x are projected while in the thread's cache, and dE/dx is
        neither written nor read between kernels; the values are the two kernels'."""
        dt, sds = self.dtype, jax.ShapeDtypeStruct
        G, ND, M, T = self.G, self.ND, self.M, self.T
        F, NE = G * ND, ND
        Wf, Wb = self._post_weights(li)
        tab0, v1, tabx, lr, elem = self._post_edges(li)
        PWf, PWb = self._proj_panels(li + 1)
        none = jnp.zeros((0,), dt)
        norm = np.int64(bool(self.statics["qk_norm"]))
        n, mode = self.n, np.int64(2 if li == 0 else 1)

        def run(args, keep):
            xa, xb, eva, evb = (args[0], none, args[1], none) if li == 0 else args
            rows = n if keep else 0
            irows = n if keep and norm else 0
            outs = (sds((n, F), dt), sds((n, M), dt), sds((rows, F), dt), sds((rows, NE), dt), sds((rows, F), dt),
                    sds((rows, M), dt)) + (sds((n, F), dt),) * 5 + (sds((irows, 4 * ND), dt),)
            return self._call("postproj_fwd", outs, *(v.astype(dt) for v in (xa, xb, eva, evb)), tab0, v1, elem, tabx,
                              lr, *Wf, PWf, mode=mode, norm=norm)

        def out(o):
            return (o[0], o[1], o[1]) + tuple(o[6:11])

        def run_fwd(*args):
            o = run(args, True)
            q1, k1, _, q2, k2, inv = o[6:12]
            return out(o), (o[2], o[3], o[4], o[5], q1, k1, q2, k2, inv)

        def run_bwd(res, ct):
            sp, upe, x1k, ev1k, q1, k1, q2, k2, inv = res
            gx, geva, gevb, gq1, gk1, gv1, gq2, gk2 = ct
            g1, gev1 = self._call("projpost_bwd", (sds((n, T, NE) if li == 0 else (n, F), dt), sds((n, M), dt)),
                                  x1k, ev1k, sp, upe, *Wb, v1, tabx, lr, q1, k1, q2, k2, inv, PWb,
                                  *(g.astype(dt) for g in (gq1, gk1, gv1, gq2, gk2, gx, geva, gevb)), mode=mode,
                                  norm=norm)
            return (g1, gev1) if li == 0 else (g1, g1, gev1, gev1)
        f = jax.custom_vjp(lambda *args: out(run(args, False)))
        f.defvjp(run_fwd, run_bwd)
        return f

    def _make_cpp_postheads(self):
        """The last layer's post block with its edges (_make_cpp_postx's: x as it is, ev not given)
        and the heads (_make_cpp_heads') as one C++ kernel each way (post.cc's PostHeads, HeadsPost): a
        function of (x_in, mx, ev, mev) returning the heads' (E as (hi, lo), q, alpha, C6, and for PME q
        again and w); its VJP the backward kernel, which computes dE/dx from the heads block by block and
        goes on with the post block's backward. The values are the two kernels'."""
        m, dt, sds = self.m, self.dtype, jax.ShapeDtypeStruct
        li = self.statics["num_layers"] - 1
        F, M, NE = self.G * self.ND, self.M, self.ND
        Wf, Wb = self._post_weights(li)
        Hf, W1t, kwh, HP = self._heads_args               # [elem, W1, b1, w2, tab, cst], W1t, sizes
        none = jnp.zeros((0,), dt)
        one = jnp.ones((1,), dt)
        n, mode = self.n, np.int64(1)
        el, disp = bool(m.pme_el), bool(m.pme_disp)

        def run(args, keep):
            xa, xb, eva, evb = args
            rows = n if keep else 0
            outs = (sds((n, F), dt), sds((0, M), dt), sds((rows, F), dt), sds((rows, NE), dt), sds((rows, F), dt),
                    sds((rows, M), dt), sds((2,), dt), sds((n,), dt), sds((n,), dt), sds((n,), dt),
                    sds((n if disp else 0,), dt), sds((rows, HP), dt))
            return self._call("postheads_fwd", outs, *(v.astype(dt) for v in (xa, xb, eva, evb)), none, none, Hf[0],
                              none, one, *Wf, *Hf[1:], mode=mode, **kwh)

        def out(o):
            e2, q, al, c6, w = o[6:11]
            return (e2, q, al, c6) + ((q,) if el else ()) + ((w,) if disp else ())

        def run_fwd(*args):
            o = run(args, True)
            return out(o), (o[2], o[3], o[4], o[5], o[11])

        def run_bwd(res, ct):
            sp, upe, x1k, ev1k, pre = res
            g1, gev1 = self._call("headspost_bwd", (sds((n, F), dt), sds((n, M), dt)),
                                  x1k, ev1k, sp, upe, *Wb, none, none, one, *Hf, W1t, pre,
                                  *(g.astype(dt) for g in _heads_cotangents(ct, el, disp, none)), mode=mode, **kwh)
            return g1, g1, gev1, gev1
        f = jax.custom_vjp(lambda *args: out(run(args, False)))
        f.defvjp(run_fwd, run_bwd)
        return f

    def _post(self, li, x1, ev1):
        return self._cpp_post[li](x1, ev1) if self._cpp_post else self.m._post(li, x1, ev1)

    def _make_cpp_geometry(self, copies=1):
        """The short-range slots' (ce, rt, u, r) from the positions and box (zeros: free space),
        as a function of (R, L, nbr, cnt, rev) with its VJP the backward kernel (to R and L).
        copies > 1: (ce, rt, u) that many times (one for each layer), then r, so that each
        layer's cotangents arrive apart and the backward kernel adds them (with one copy, XLA's
        adds of [n, K] arrays sum them before the kernel)."""
        dt, sds = self.dtype, jax.ShapeDtypeStruct
        pdt = self.position_dtype
        W = self._geo_weights()
        kw = dict(zmax=np.int64(self.m.zmax))
        z = jax.dtypes.float0

        def run(R, L, nbr, cnt, rev):
            n, K = nbr.shape
            outs = (sds((n, K), dt), sds((n, K), dt), sds((n, K, 3), dt), sds((n, K), dt))
            ce, rt, u, rr = self._call("geo_fwd", outs, R, L, nbr, cnt, rev, *W, pdt=pdt, **kw)
            return (ce, rt, u) * copies + (rr,)

        def run_bwd(res, ct):
            R, L, nbr, cnt, rev = res
            outs = (sds(R.shape, dt), sds((3,), dt))
            if copies == 1:
                gR, gL = self._call("geo_bwd", outs, R, L, nbr, cnt, rev, *W, *ct, pdt=pdt, **kw)
            else:
                gR, gL = self._call("geox_bwd", outs, R, L, nbr, cnt, rev, *W, ct[-1], *ct[:-1], pdt=pdt, **kw)
            return (gR.astype(R.dtype), gL.astype(L.dtype)) + tuple(np.zeros(v.shape, z) for v in (nbr, cnt, rev))
        f = jax.custom_vjp(run)
        f.defvjp(lambda *a: (run(*a), a), run_bwd)
        return f

    def _make_cpp_geol0(self):
        """The short-range slots' geometry (_make_cpp_geometry's, a copy for each layer) and layer 0
        (_make_cpp_layer0's) as one C++ kernel forward (terms.cc's GeoL0Fwd: each block's slots
        written, then layer 0's sums over them from the thread's cache), a function of (R, L, nbr, cnt,
        rev) returning ((ce, rt, u) for each layer after the first, r, pe, mev). Its VJP layer 0's
        backward kernel, then the geometry's with layer 0's cotangents as the first copy's (where layer
        0's copy was: the same sums)."""
        dt, sds = self.dtype, jax.ShapeDtypeStruct
        pdt = self.position_dtype
        Wg = self._geo_weights()
        W0 = self._l0_weights()
        kw = dict(zmax=np.int64(self.m.zmax))
        n, T, ND, M = self.n, self.T, self.ND, self.M
        copies = self.statics["num_layers"] - 1
        z = jax.dtypes.float0

        def run(R, L, nbr, cnt, rev):
            K = nbr.shape[1]
            outs = (sds((n, K), dt), sds((n, K), dt), sds((n, K, 3), dt), sds((n, K), dt), sds((n, T, ND), dt),
                    sds((n, M), dt))
            return self._call("geol0_fwd", outs, R, L, nbr, cnt, rev, *Wg, *W0, pdt=pdt, **kw)

        def out(o):
            ce, rt, u, rr, pe, mev = o
            return (ce, rt, u) * copies + (rr, pe, mev)

        def run_fwd(R, L, nbr, cnt, rev):
            o = run(R, L, nbr, cnt, rev)
            return out(o), (R, L, nbr, cnt, rev, o[0], o[1], o[2])

        def run_bwd(res, ct):
            R, L, nbr, cnt, rev, ce, rt, u = res
            K = nbr.shape[1]
            g0 = self._call("l0_bwd", (sds((n, K), dt), sds((n, K), dt), sds((n, K, 3), dt)),
                            nbr, ce, rt, u, *W0, ct[-2].astype(dt), ct[-1].astype(dt))
            gR, gL = self._call("geox_bwd", (sds(R.shape, dt), sds((3,), dt)),
                                R, L, nbr, cnt, rev, *Wg, ct[-3], *g0, *ct[:-3], pdt=pdt, **kw)
            return (gR.astype(R.dtype), gL.astype(L.dtype)) + tuple(np.zeros(v.shape, z) for v in (nbr, cnt, rev))
        f = jax.custom_vjp(lambda *a: out(run(*a)))
        f.defvjp(run_fwd, run_bwd)
        return f

    def _call(self, name, outs, *args, pdt=None, **attrs):
        """The C++ kernel `name` through XLA's FFI on the traced team (self.workers): its build for
        the model's precision (F64, F32), or for float64 positions (pdt, the positions' dtype,
        where the kernel takes them) around a float32 model the mixed one (D32)."""
        sfx = "F64" if self.dtype == jnp.float64 else ("D32" if pdt == np.float64 else "F32")
        return jax.ffi.ffi_call(f"{self._prefix}_{name}_{sfx}", outs)(*args, threads=np.int64(self.workers), **attrs)

    def _geo_weights(self):
        """The geometry kernels' weights: the atoms' elements, the element pairs' descriptor
        floors, and (cutoff, the neighbour count's inverse, the floor's width)."""
        m, dt = self.m, self.dtype
        return [jnp.asarray(self.z, jnp.int32), jnp.asarray(m.rmin, dt),
                jnp.asarray([self.rc, float(self.inv_nc), PAIR_FLOOR_WIDTH], dt)]

    def _l0_weights(self):
        """Layer 0's kernels' weights: the elements (the engine's order), the element-pair tables
        (_layer0_tables: C, values, d/dr per channel), the degrees, the Ylm columns, the spacing."""
        dt = self.dtype
        (C1, P1v, P1d), (C2, P2v, P2d) = self._layer0[0]
        W = [jnp.asarray(self.elem, jnp.int32)] + [jnp.asarray(t, dt) for t in (C1, P1v, P1d, C2, P2v, P2d)]
        return W + [jnp.asarray(self.md, jnp.int32), jnp.asarray(self.yc, jnp.int32), jnp.asarray([self.spacing], dt)]

    def _post_edges(self, li):
        """Layer li's post block's edges as post.cc's PostX takes them (_make_cpp_postx): layer 0's
        input per element and v1 per element (layer 0; else empty), the next layer's x0 table
        times its x0 lambda and its residual lambda (the last layer: empty and 1), the elements."""
        m, dt = self.m, self.dtype
        none = jnp.zeros((0,), dt)
        if li == 0:
            tab0 = jnp.asarray(m._x_in(0, None, jnp.arange(self.T)), dt).reshape(-1)
            v1 = jnp.asarray(self._layer0[1], dt).reshape(-1)
        else:
            tab0 = v1 = none
        if li == self.statics["num_layers"] - 1:
            tabx, lr = none, jnp.ones((1,), dt)
        else:
            tabx = jnp.asarray(self.params["x0_lambdas"][li + 1] * m.x0_table, dt).reshape(-1)
            lr = jnp.asarray(self.params["resid_lambdas"][li + 1], dt).reshape(1)
        return tab0, v1, tabx, lr, jnp.asarray(self.elem, jnp.int32)

    def _make_cpp_layer0(self):
        """Layer 0's per-element score sums pe [n, T, heads] and ev messages [n, M] from the
        C++ kernels, as a function of (nbr, ce, rt, u)."""
        dt, sds = self.dtype, jax.ShapeDtypeStruct
        W = self._l0_weights()
        n, T, ND, M = self.n, self.T, self.ND, self.M

        def run(nbr, ce, rt, u):
            return self._call("l0_fwd", (sds((n, T, ND), dt), sds((n, M), dt)), nbr, ce, rt, u, *W)

        def run_bwd(res, ct):
            nbr = res[0]
            K = nbr.shape[1]
            g = self._call("l0_bwd", (sds((n, K), dt), sds((n, K), dt), sds((n, K, 3), dt)), *res, *W, *ct)
            return (np.zeros(nbr.shape, jax.dtypes.float0),) + tuple(g)
        f = jax.custom_vjp(run)
        f.defvjp(lambda *a: (run(*a), a), run_bwd)
        return f

    def _make_cpp_pairs(self):
        """The repulsion as a function of (nbr, r) (r zero on empty slots) and the long range
        of (R, eps, L, q, alpha, C6) (its pairs and geometry in the kernel: a cell list) from
        the C++ kernels, which give the energy and its gradient in one pass."""
        m, c, dt, sds = self.m, self.lr, self.dtype, jax.ShapeDtypeStruct
        n = self.n
        rep_w = [jnp.asarray(self.z, jnp.int32), jnp.asarray(m.rep_a, dt), jnp.asarray(m.rep_b, dt),
                 jnp.asarray([E.ASE_UNITS["ke"], self.rc], dt)]

        def rep_both(nbr, r):
            return self._call("rep", (sds((), dt), sds(r.shape, dt)), nbr, r, *rep_w, zmax=np.int64(m.zmax))
        rep = jax.custom_vjp(lambda nbr, r: rep_both(nbr, r)[0])

        def rep_fwd(nbr, r):
            e, gr = rep_both(nbr, r)
            return e, (nbr, gr)
        rep.defvjp(rep_fwd, lambda res, ct: (np.zeros(res[0].shape, jax.dtypes.float0), ct * res[1]))
        c6lr = (m.c6lr_v, m.c6lr_d) if m.pme_disp else (m.phi_v, m.phi_d)
        lr_w = [jnp.asarray(t, dt) for t in (m.phi_v, m.phi_d) + tuple(c6lr)]
        lr_w.append(jnp.asarray([self.rc_lr, c["phs"], c["ke"], c["dstart"], c["gsc"], c["fs"], c["hartree"], c["bohr"],
                                 c["r_tab"]], dt))
        flags = np.int64(int(bool(m.elec)) | int(bool(m.disp)) << 1 | int(bool(m.pme_disp)) << 2 | int(self.far) << 3)
        pdt = self.position_dtype

        # positions and box scaled by 1 + eps here; dE/d(eps) the kernel's strain derivative
        # (exact at eps = 0, where the engine takes it), so none flows through R (1 + eps)
        def lr_all(R, eps, L0, q, al, c6):
            box = L0 * (1 + eps) if self.periodic else jnp.zeros(3, R.dtype)
            outs = (sds((), dt), sds((n, 3), dt), sds((3,), dt)) + (sds((n,), dt),) * 3
            return self._call("lr", outs, R * (1 + eps), box, q, al, c6, *lr_w, pdt=pdt, flags=flags)
        lr = jax.custom_vjp(lambda *a: lr_all(*a)[0])

        def lr_fwd(*a):
            e, *g = lr_all(*a)
            return e, (tuple(g), a)

        def lr_bwd(res, ct):
            (gR, gW, gq, gal, gc6), (R, eps, L0, q, al, c6) = res
            return ((ct * gR).astype(R.dtype), (ct * gW).astype(eps.dtype), jnp.zeros_like(L0), ct * gq, ct * gal,
                    ct * gc6)
        lr.defvjp(lr_fwd, lr_bwd)
        return rep, lr

    def _make_cpp_attend(self, li):
        """Layer li's messages (mx [n, F], mev [n, M]) from the C++ kernels, as a function of
        (nbr, rev, pidx, ce, rt, u, q1, k1, v1, q2, k2, ev) with its VJP the backward kernel. pidx:
        the pair indices for the gather kernels (the forward's scores per slot kept for the
        backward, and its filters per pair unless attn.cc's so3lr_attn_keep says to build them
        again there), or the rows' pair schedule for the halo kernels (each pair
        once, in its atom range's thread; nothing kept for the backward, which computes the
        filters again) or the colour kernels; by $SO3LR_CPU_ATTN (below)."""
        m, dt = self.m, self.dtype
        p = self.params[f"layers_{li}"]["attention_block"]
        W = [p[f"spherical_filter{c}_layer_{k}"][w] for c in (1, 2) for k, w in ((1, "kernel"), (1, "bias"),
                                                                                (2, "kernel"), (2, "bias"))]
        W = [jnp.asarray(w, dt) for w in W + [jnp.stack(m.tables[li], axis=1)] + [m.cdeg]]   # tables [nodes, 4, F]
        W += [jnp.asarray(self.md, jnp.int32), jnp.asarray(self.yc, jnp.int32), jnp.asarray([self.spacing], dt)]
        W += [jnp.asarray(p[f"spherical_filter{c}_layer_2"]["kernel"], dt).T.copy() for c in (1, 2)]   # [F, SH]
        n, F, M = self.n, self.G * self.ND, self.M
        sds = jax.ShapeDtypeStruct
        z = jax.dtypes.float0

        # $SO3LR_CPU_ATTN: gather, halo or colour (forced), auto (default): attn.cc's
        # so3lr_attn_colour by the threads and atoms (2 gather, 1 halo).
        # _attn_colour: the kernels take a pair schedule (rows.cc builds the halo one, or with
        # SO3LR_CPU_ATTN=colour the colour one), not the gather path's pair indices
        mode = os.environ.get("SO3LR_CPU_ATTN", "auto")
        avail = int(self._lib.so3lr_attn_colour(int(self.workers), int(self.n)))
        self._attn_colour = colour = mode in ("colour", "halo") or (mode != "gather" and avail == 1)

        # the gather path's keep buffer, by attn.cc's so3lr_attn_keep for the teams the calls may run
        # on (_keep_plan): per pair the filters [pairs, 2F] or none ([1]: the backward builds them
        # again) where those agree, else [pairs 2F + 16]: kept or not by each call's run-time team
        # (so3lr_attn_keep_team; the forward records its choice for the backward)
        plan = self._keep_plan()
        pairs = [(int(t), int(w)) for t, w in (plan.items() if isinstance(plan, dict) else plan)]
        if self._tuning is not None:
            if len(pairs) < 2:                              # nothing to time
                self._tuning = None
            else:
                self._cands = pairs
        for t, w in pairs + pairs[:1]:                      # (the start's last: a team twice in pairs)
            self._lib.so3lr_attn_keep_team(t, int(w == 0))
        widths = {w for _, w in pairs}
        kw = widths.pop() if len(widths) == 1 else -1
        self._keep_mixed = kw == -1 and not colour          # made again once the teams are timed (_fix_keep)

        def kernel(nbr, rev, pidx, *a):
            K = nbr.shape[1]
            rows = n * K // 2 + 1
            wst = (rows, kw) if kw > 0 else ((1,) if kw == 0 else (rows * 2 * F + KEEP_SPARE,))
            keep = ((1,), (1,)) if colour else (wst, (n, K, 2 * self.ND))
            outs = (sds((n, F), dt), sds((n, M), dt)) + tuple(sds(k, dt) for k in keep)
            return self._call("attn_fwd", outs, nbr, rev, pidx, *a, *W)

        def run(*a):
            return kernel(*a)[:2]

        def run_fwd(*a):
            mx, mev, wst, S = kernel(*a)
            return (mx, mev), (a, wst, S)

        def run_bwd(res, ct):
            a, wst, S = res
            K = a[0].shape[1]
            outs = (sds((n, K), dt), sds((n, K), dt), sds((n, K, 3), dt)) + (sds((n, F), dt),) * 5 + (sds((n, M), dt),)
            scratch = ((sds((1,), dt),) * 2 if colour else
                       (sds((n, K, 2 * self.ND), dt), sds((n * K // 2 + 1, self.ND), dt)))   # per slot, per pair
            g = self._call("attn_bwd", outs + scratch, *a, *W, wst, S, *ct)
            return tuple(np.zeros(v.shape, z) for v in a[:3]) + tuple(g[:len(outs)])
        att = jax.custom_vjp(run)
        att.defvjp(run_fwd, run_bwd)
        return att

    def _keep_plan(self):
        """The (threads, keep width a pair: 2F, the filters, or 0, none) the calls may run with:
        while timed (_tune), the run-time team and the one timed against it with attn.cc's
        so3lr_attn_keep for each, the start first, and on the gather path a team that keeps none
        (so3lr_attn_keep: two sockets, or one from 16 threads at F = 128) also with the filters:
        which keeps faster there differs by model and by the cores' split (12k water on an uneven
        two-socket team: none ~4% faster for T-M, filters ~3% faster for T-S and ~8% for T-L); once
        timed, the choice."""
        n, wide = int(self.n), 2 * self.G * self.ND
        if self._tuning is None:
            w = self._keep_fixed if self._keep_fixed is not None else int(self._lib.so3lr_attn_keep(int(self.team), n))
            return [(int(self.team), int(w))]
        out = []
        for t in [self.team] + ([self._other] if self._other else []):
            w = int(self._lib.so3lr_attn_keep(int(t), n))
            out.append((int(t), w))
            if w == 0 and self._keep_timed and not self._attn_colour:
                out.append((int(t), wide))
        return out

    # ---- neighbour rows (host) ------------------------------------------------------
    def _tree(self, R, L):
        from scipy.spatial import cKDTree
        if L is None:
            return R, cKDTree(R)
        Rw = np.mod(R, L)
        Rw = np.where(Rw >= L, Rw - L, Rw)          # mod can round onto L
        return Rw, cKDTree(Rw, boxsize=L)

    def _rows(self, which, cut, R, L, tree_R):
        """Each atom's partners within cut as [n, K] indices and a validity mask, K widened
        (a new compile) when an atom has more than the rows hold."""
        Rq, tree = tree_R
        n = self.n
        K = self.K[which]
        if K is not None:
            k = min(K + 1, n)
            _, idx = tree.query(Rq, k=k, distance_upper_bound=cut, workers=self.workers)
            idx = idx.reshape(n, k)
            if k == n or (idx[:, -1] >= n).all():          # no row is full: none was cut short
                return self._pack(idx)
        most = int(tree.query_ball_point(Rq, cut, return_length=True, workers=self.workers).max()) - 1
        k = min(self._widen(which, most) + 1, n)
        _, idx = tree.query(Rq, k=k, distance_upper_bound=cut, workers=self.workers)
        return self._pack(idx.reshape(n, k))

    def _rows_cpp(self, which, cut, R, L):
        """The C++ builder's rows ([n, K] indices, sorted; counts), K widened (a new compile)
        when an atom has more partners than they hold."""
        n = self.n
        R = np.ascontiguousarray(R, np.float64)
        box = None if L is None else np.ascontiguousarray(L, np.float64)

        def build(K):
            nbr, cnt = np.empty((n, K), np.int32), np.empty(n, np.int32)
            most = self._host("so3lr_rows")(R.ctypes.data, n, None if box is None else box.ctypes.data, float(cut),
                                            K, int(self.team), nbr.ctypes.data, cnt.ctypes.data)
            return most, nbr, cnt
        K = self.K[which]
        if K is not None:
            most, nbr, cnt = build(K)
            if most <= K:
                return nbr, cnt
        else:
            most = build(1)[0]
        _, nbr, cnt = build(self._widen(which, most))
        return nbr, cnt

    def _widen(self, which, most):
        """Rows `which` ("sr", "lr") sized again for `most` partners: ROW_HEADROOM over, a multiple
        of ROW_MULTIPLE, at most n - 1 (a new compile). Returns the width."""
        K = int(np.ceil(max(most, 1) * ROW_HEADROOM / ROW_MULTIPLE) * ROW_MULTIPLE)
        self.K[which] = K = min(K, max(self.n - 1, 1))
        self.builds += 1
        return K

    def _host(self, name):
        """rows.cc's host-side builder `name` (ctypes, from Python's thread), on the library's own
        thread when the kernels run there (serial.cc: an OpenMP team started from another thread
        would make libgomp's threads sleep at once after every region, the server's team's too)."""
        return getattr(self._lib, name + ("_srv" if self.server else ""))

    def _attn_sched(self, K):
        """The length of the colour attention kernels' pair schedule for rows of K (rows.cc,
        sched.h), or None: the gather kernels, which take the pair indices [n, K] instead."""
        return int(self._lib.so3lr_sched_size(self.n, K)) if self._attn_colour else None

    def rows(self, R, L):
        """The short- and long-range rows at positions R in the box L (None: free space): the
        C++ builder's short-range rows for the C++ kernels ((indices, mask, reverse slots, pair
        schedule or pair indices (_attn_sched), counts); their long range finds its own pairs:
        None), else the k-d tree's ((indices, mask) each)."""
        if self.kernels == "cpp":
            nbr, cnt = self._rows_cpp("sr", self.rc, R, L)
            K = nbr.shape[1]
            S = self._attn_sched(K)
            rev, pidx = np.empty((self.n, K), np.int32), np.empty((self.n, K) if S is None else S, np.int32)
            self._host("so3lr_pairs")(nbr.ctypes.data, cnt.ctypes.data, self.n, K, int(self.team),
                                      rev.ctypes.data, pidx.ctypes.data if S is None else None)
            if S is not None:
                Rd = np.ascontiguousarray(R, np.float64)
                box = None if L is None else np.ascontiguousarray(L, np.float64)
                self._host("so3lr_sched")(Rd.ctypes.data, self.n, None if box is None else box.ctypes.data,
                                          float(self.rc), nbr.ctypes.data, cnt.ctypes.data, rev.ctypes.data, K,
                                          int(self.team), pidx.ctypes.data, S)
            valid = np.arange(K)[None, :] < cnt[:, None]
            return tuple(jnp.asarray(v) for v in (nbr, valid, rev, pidx, cnt)), None
        tree = self._tree(R, L)
        return self._rows("sr", self.rc, R, L, tree), self._rows("lr", self.rc_lr, R, L, tree)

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
            d = E._min_image(d, L)
        d = d.astype(self.dtype)
        r2 = (d * d).sum(-1)
        ok = valid & (r2 > 0)
        r = jnp.where(ok, jnp.sqrt(jnp.where(ok, r2, 1.0)), 2.0 * cut)
        return d, r, ok

    def _cut(self, r):
        x = r / self.rc
        return jnp.where(r < self.rc, 1 - 6 * x ** 5 + 15 * x ** 4 - 10 * x ** 3, 0.0)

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

    def _project(self, li, x_in):
        """q1 k1 v1 q2 k2 of layer li as the engine's _project, in one product with the five
        per-head projections as a block-diagonal [F, 5F] matrix (one GEMM, not five batched
        small ones: XLA's CPU backend runs the latter slowly)."""
        if self._cpp_proj and li in self._cpp_proj:
            return list(self._cpp_proj[li](x_in))
        if li not in self._proj:
            p = self.params[f"layers_{li}"]["attention_block"]
            ND, G = self.ND, self.G
            Wt = np.zeros((ND * G, 5 * ND * G))
            for c, w in enumerate(("Wq1", "Wk1", "Wv1", "Wq2", "Wk2")):
                Wh = np.asarray(p[w], np.float64)                    # [heads, out, in]
                for h in range(ND):
                    Wt[h * G:(h + 1) * G, c * ND * G + h * G:c * ND * G + (h + 1) * G] = Wh[h].T
            self._proj[li] = Wt
        out = jnp.split(x_in @ jnp.asarray(self._proj[li], x_in.dtype), 5, axis=-1)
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

    def _pme_kernel(self, shape, Lk, smearing, kind):
        """K(k^2) on the half spectrum of the mesh and dK/d(k^2): the box's (computed once per box)."""
        from functools import partial
        pot_fn, _ = E._pme_potential(kind)
        k2 = sum(self._k2_axes(shape, Lk))
        return jax.jvp(partial(pot_fn.lr, smearing), (k2,), (jnp.ones_like(k2),))

    def _k2_axes(self, shape, Lk):
        dt = self.dtype
        n0, n1, n2 = shape

        def freq(nn, lk, half=False):
            m_ = (np.fft.rfftfreq(nn) if half else np.fft.fftfreq(nn)) * nn
            return jnp.asarray(2.0 * np.pi * m_, dt) / jnp.asarray(lk, dt)
        kx, ky, kz = freq(n0, Lk[0]), freq(n1, Lk[1]), freq(n2, Lk[2], half=True)
        return kx[:, None, None] ** 2, ky[None, :, None] ** 2, kz[None, None, :] ** 2

    def _fft(self, x, inverse=False, shape=None):
        """rfftn (or irfftn with norm forward, to ``shape``) of a PME mesh: the C++ kernels'
        threaded FFT where its sides are powers of two (jaxpme's), else XLA's (one thread);
        $SO3LR_CPU_FFT=xla: XLA's."""
        shp = tuple(shape) if inverse else tuple(x.shape)
        pow2 = all(v > 1 and v & (v - 1) == 0 for v in shp)
        if os.environ.get("SO3LR_CPU_FFT", "cpp") == "xla" or not pow2:
            return jnp.fft.irfftn(x, s=shape, norm="forward") if inverse else jnp.fft.rfftn(x)
        cdt = jnp.complex128 if self.dtype == jnp.float64 else jnp.complex64
        if inverse:
            return self._call("irfft3", jax.ShapeDtypeStruct(shp, self.dtype), x.astype(cdt))
        out = jax.ShapeDtypeStruct(shp[:-1] + (shp[-1] // 2 + 1,), cdt)
        return self._call("rfft3", out, x.astype(self.dtype))

    def _pme_part_cpp(self, pos, w, L, shape, Lk, smearing, kind, sign, KdK):
        """engine._pme_part (with _pme_mesh) with the spread and gather as C++ kernels, the FFTs
        threaded (scipy) and the mesh's kernel given (KdK: _pme_kernel's, of this box). pos [n, 3]."""
        dt, sds = self.dtype, jax.ShapeDtypeStruct
        _, raw = E._pme_potential(kind)
        n0, n1, n2 = shape
        mesh = dict(n0=np.int64(n0), n1=np.int64(n1), n2=np.int64(n2))
        rho = self._call("pme_spread", sds((n0 * n1 * n2,), dt), pos, w, L, pdt=pos.dtype, **mesh)
        k2a = self._k2_axes(shape, Lk)
        rho_hat = self._fft(rho.reshape(shape))
        K, dK = KdK
        inv_v = (1.0 / (jnp.asarray(Lk[0]) * Lk[1] * Lk[2])).astype(dt)
        wz = jnp.asarray(np.where((np.arange(n2 // 2 + 1) == 0) | (np.arange(n2 // 2 + 1) * 2 == n2), 1.0, 2.0), dt)
        s2 = wz * (rho_hat.real ** 2 + rho_hat.imag ** 2)
        vir = (-2.0 * jnp.stack([(s2 * dK * ka2).sum() for ka2 in k2a]) - (s2 * K).sum()) * inv_v
        pot = self._fft(rho_hat * K, inverse=True, shape=shape).reshape(-1).astype(dt)
        n = w.shape[0]
        phi, gx, gy, gz = self._call("pme_gather", (sds((n,), dt),) * 4, pos, pot, L, inv_v.reshape(1), pdt=pos.dtype,
                                     **mesh)
        bg = raw.correction_background(smearing)
        W = w.sum()
        pot2 = phi - raw.correction_self(smearing) * w - 2.0 * bg * W * inv_v
        dstrain = 0.5 * sign * vir + sign * bg * W * W * inv_v
        return 0.5 * sign * w * pot2, sign * pot2, tuple(-sign * w * g for g in (gx, gy, gz)), dstrain

    def _mesh(self, R, L0, eps, q, c6, kerns=None, w_disp=None, strain=True):
        """PME's mesh parts, through their explicit gradients (positions, weights, strain).
        kerns: the meshes' kernels of the box (pme_kernels; the C++ path); w_disp: dispersion
        PME's weights sqrt(max(C6, 0)) (None: from c6, the C6 ratios); strain False: the C++
        meshes without the virial sums (eps is then not differentiated)."""
        m, c, dt = self.m, self.lr, self.dtype
        if self._cpp_pme and kerns is not None:
            acc = jnp.promote_types(R.dtype, dt)
            if m.pme_disp and w_disp is None:
                w_disp = jnp.sqrt(jnp.maximum(m.c6tab[self.z - 1] * c6, 0.0))
            e = jnp.zeros((), acc)
            meshes = self._cpp_pme if strain else self._cpp_pme_forces
            for k, w in ((0, q), (1, w_disp)):
                if k in meshes:
                    e2 = meshes[k](R, w, eps, L0, *kerns[k])
                    e = e + e2[0].astype(acc) + e2[1].astype(acc)
            return e

        def run(R, w, eps, L0, KdK, kind):
            L = L0 * (1 + eps)
            if self.kernels == "cpp":
                pos = R * (1 + eps)
                if kind == 0:
                    e, g, f, s = self._pme_part_cpp(pos, w, L, m.mesh_el, L, m.pme_el[0], "coulomb", c["ke"], KdK)
                else:
                    e, g, f, s = self._pme_part_cpp(pos, w, L, m.mesh_disp, L / c["bohr"], m.pme_disp[0] / c["bohr"],
                                                    "c6", -c["hartree"], KdK)
                return e.sum(), (g.astype(w.dtype), jnp.stack(f, -1).astype(R.dtype), s.astype(eps.dtype), L0, KdK)
            pos3 = tuple((R * (1 + eps))[:, a] for a in range(3))
            if kind == 0:
                e, g, f, s = E.pme_electrostatics(pos3, w, L, m.mesh_el, m.pme_el[0], c["ke"], dt)
            else:
                e, g, f, s = E.pme_dispersion(pos3, w, L, m.mesh_disp, m.pme_disp[0], c["bohr"], c["hartree"], dt)
            # dE/dR is minus the forces; dE/d(eps) the mesh's strain derivative, which already
            # holds the positions' share (so none flows through R * (1 + eps) here)
            return e.sum(), (g.astype(w.dtype), jnp.stack(f, -1).astype(R.dtype), s.astype(eps.dtype), L0, KdK)
        part = jax.custom_vjp(lambda R, w, eps, L0, KdK, kind: run(R, w, eps, L0, KdK, kind)[0], nondiff_argnums=(5,))
        part.defvjp(lambda R, w, eps, L0, KdK, kind: run(R, w, eps, L0, KdK, kind),
                    lambda kind, res, ct: (-res[1] * ct, res[0] * ct, res[2] * ct, jnp.zeros_like(res[3]),
                                           jax.tree_util.tree_map(jnp.zeros_like, res[4])))
        kerns = kerns or (None, None)
        e = jnp.zeros((), dt)
        if m.pme_el:
            e = e + part(R, q, eps, L0, kerns[0], 0)
        if m.pme_disp:
            if w_disp is None:
                w_disp = jnp.sqrt(jnp.maximum(m.c6tab[self.z - 1] * c6, 0.0))
            e = e + part(R, w_disp, eps, L0, kerns[1], 1)
        return e

    def pme_kernels(self, L):
        """The PME meshes' kernels (K, dK/dk^2) for the box L (computed once per box)."""
        m, c = self.m, self.lr
        if not (m.pme_el or m.pme_disp):
            return (None, None)
        key = tuple(np.asarray(L, np.float64).tolist())
        if self._kern_key != key:
            if self._kern_fn is None:
                def f(L):
                    el = self._pme_kernel(m.mesh_el, L, m.pme_el[0], "coulomb") if m.pme_el else None
                    disp = (self._pme_kernel(m.mesh_disp, L / c["bohr"], m.pme_disp[0] / c["bohr"], "c6")
                            if m.pme_disp else None)
                    return el, disp
                self._kern_fn = jax.jit(f)
            self._kern = self._kern_fn(jnp.asarray(L, self.position_dtype))
            self._kern_key = key
        return self._kern

    def _energy_cpp(self, R, L, eps, sr, kerns=None, strain=True):
        """_energy with the C++ kernels: the short-range geometry, layer 0, the attention layers,
        the repulsion and the long range; the per-atom network and the PME meshes in XLA.
        sr: the short-range rows (indices, reverse slots, pair schedule or pair indices, counts;
        the long range finds its own pairs). strain False: for calls that do not differentiate
        by eps (the PME meshes skip their virial sums)."""
        m, dt = self.m, self.dtype
        nbr, rev, pidx, cnt = sr
        Rs = R * (1 + eps)
        Ls = jnp.zeros(3, R.dtype) if L is None else L * (1 + eps)
        if self._cpp_geol0 is not None:
            o = self._cpp_geol0(Rs, Ls, nbr, cnt, rev)                       # the geometry and layer 0
            rr, pe, ev1 = o[-3:]
            slots = [None] + [o[3 * c:3 * c + 3] for c in range(self.statics["num_layers"] - 1)]
        else:
            geo = self._cpp_geo(Rs, Ls, nbr, cnt, rev)
            rr = geo[-1]
            slots = [geo[3 * c:3 * c + 3] for c in range(self._geo_copies)]      # each layer's (ce, rt, u)
            slots = slots * (self.statics["num_layers"] // len(slots))
            pe, ev1 = self._cpp_l0(nbr, *slots[0])
        pp = self._cpp_postproj
        if pp is not None:
            # the post blocks with the next layer's projections inside (_make_cpp_postproj), the last
            # without
            nl = self.statics["num_layers"]
            ph = self._cpp_postheads
            outs = pp[0](pe, ev1)
            for li in range(1, nl):
                x_res, ev, ev_res, q1, k1, v1, q2, k2 = outs
                mx, mev = self._cpp_layers[li](nbr, rev, pidx, *slots[li], q1, k1, v1, q2, k2, ev.astype(dt))
                last = (ph if ph is not None else self._cpp_postx[li]) if li == nl - 1 else pp[li]
                outs = last(x_res, mx, ev_res, mev)
            # the heads' outputs (_make_cpp_postheads), or x
            heads_out, x = (outs, None) if ph is not None else (None, outs[0])
        elif self._cpp_postx is not None:
            heads_out = None
            outs = self._cpp_postx[0](pe, ev1)
            for li in range(1, self.statics["num_layers"]):
                x_in, x_res, ev, ev_res = outs
                q1, k1, v1, q2, k2 = self._project(li, x_in)
                mx, mev = self._cpp_layers[li](nbr, rev, pidx, *slots[li],
                                               *(o.astype(dt) for o in (q1, k1, v1, q2, k2)), ev.astype(dt))
                outs = self._cpp_postx[li](x_res, mx, ev_res, mev)
            x = outs[0]
        else:
            heads_out = None
            x1 = m._x_in(0, None, self.elem) + jnp.einsum("neh,ehg->nhg", pe, self._layer0[1]).reshape(self.n, -1)
            x, ev = self._post(0, x1, ev1)
            for li in range(1, self.statics["num_layers"]):
                x_in = m._x_in(li, x, self.elem)
                q1, k1, v1, q2, k2 = self._project(li, x_in)
                mx, mev = self._cpp_layers[li](nbr, rev, pidx, *slots[li],
                                               *(o.astype(dt) for o in (q1, k1, v1, q2, k2)), ev.astype(dt))
                x, ev = self._post(li, x_in + mx, ev + mev)
        acc = jnp.promote_types(R.dtype, dt)
        if self._cpp_heads is not None:
            e2, q, al, c6s, *pme = heads_out if heads_out is not None else self._cpp_heads(x)
            e_loc = e2[0].astype(acc) + e2[1].astype(acc)
            q_mesh = pme.pop(0) if m.pme_el else None
            w_disp = pme.pop(0) if m.pme_disp else None
        else:
            e_heads, raw_q, a0, c6 = m._heads(x, self.z)
            e_loc = e_heads.astype(acc).sum()
            q = q_mesh = m._equilibrated(raw_q)
            al, c6s = (m.alphas[self.z - 1] * a0).astype(dt), (m.c6tab[self.z - 1] * c6).astype(dt)
            w_disp = jnp.sqrt(jnp.maximum(m.c6tab[self.z - 1] * c6, 0.0)) if m.pme_disp else None
        e_lr = self._cpp_lr(R, eps, jnp.zeros(3, R.dtype) if L is None else L, q.astype(dt), al, c6s)
        e = e_loc + self._cpp_rep(nbr, rr).astype(acc) + e_lr.astype(acc)
        if m.pme_el or m.pme_disp:
            e = e + self._mesh(R, L, eps, q_mesh, None, kerns, w_disp=w_disp, strain=strain).astype(acc)
        return e

    def _energy(self, R, L, eps, sr, lr):
        """The energy at positions R in the box L (None: free space) strained by eps per
        axis (positions and box scaled by 1 + eps; derivative at 0), the partners sr, lr."""
        m = self.m
        Ls = None if L is None else L * (1 + eps)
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
            e = e + self._mesh(R, L, eps, q, c6).astype(acc)
        return e

    # ---- calls ----------------------------------------------------------------------------
    def energy_forces_strain(self, R, box=None):
        """(energy, forces [n, 3], dE/d(strain) per axis [3]) at positions R (A) in the
        engine's box, or ``box`` (an orthorhombic box of the same PME mesh)."""
        return self._evaluate(R, box, True)

    def energy_forces(self, R, box=None):
        """(energy, forces [n, 3]) as energy_forces_strain, from a compiled call that does not
        differentiate by the strain (the C++ kernels; the jnp path's call is the same)."""
        e, f, _ = self._evaluate(R, box, False)
        return e, f

    def _box(self, box):
        """The box's lengths (the engine's when None), checked once per box."""
        if box is None:
            return self.box
        key = np.asarray(box, np.float64).tobytes()
        if key != self._box_key:
            why = box_problem(box, self.rc, self.rc_lr)
            if why or not self.periodic:
                raise ValueError(f"CPU engine: {why or 'a box for an engine built for free space'}")
            self._box_L = np.diag(np.asarray(box, np.float64).reshape(3, 3)).copy()
            self._box_key = key
        return self._box_L

    def _evaluate(self, R, box, strain):
        R = np.asarray(R, np.float64).reshape(self.n, 3)
        if self.perm is not None:
            R = np.take(R.reshape(-1), self._pidx3, mode="clip").reshape(self.n, 3)
        L = self._box(box)
        pd = self.position_dtype
        # the box and eps (zeros) as device arrays, made again only when the box changes
        lkey = None if L is None else L.tobytes()
        if self._dev is None or self._dev_key != lkey:
            self._dev = (None if L is None else jnp.asarray(L, pd), jnp.zeros(3, pd))
            self._dev_key = lkey
        Lj, eps = self._dev
        geps = None
        if self.kernels == "cpp":
            # the run-time team (serial.cc; the process's, for calls traced with self.workers:
            # set before every call, other engines may share the traced value)
            self._lib.so3lr_team_set(int(self.workers), int(self.team))
            # rows, energy and gradients in one program; rows cut short (more partners than K)
            # widen and the call runs again
            if self.K["sr"] is None:
                self._rows_cpp("sr", self.rc, R, L)
            new = (len(self._calls), self.builds)
            # the positions in as numpy and the outputs out by np.asarray: the jitted call's own (C++)
            # dispatch moves them, where jnp.asarray and jax.device_get took ~0.2 ms a call in Python
            # (a 40-atom molecule on one core ~10% faster a call, the same bits)
            Rn = np.ascontiguousarray(R, pd)
            t0 = time.perf_counter()
            while True:
                out = self._call_cpp(self.K["sr"], strain)(
                    Rn, Lj, eps, self.pme_kernels(L) if self.periodic else (None, None))
                e, gR, geps, most = (None if o is None else np.asarray(o) for o in out)
                if int(most) <= self.K["sr"]:
                    break
                self._widen("sr", int(most))
            if self._tuning is not None:
                self._tune(time.perf_counter() - t0, strain, new == (len(self._calls), self.builds))
        else:
            sr, lr = self.rows(R, L)
            e, (gR, geps) = self._vg(jnp.asarray(R, pd), Lj, eps, sr, lr)
        if self.perm is not None:          # the caller's order (np.take: R's), then negated in place
            F = np.take(np.asarray(gR, np.float64).reshape(-1), self._uidx3, mode="clip")
            F = np.negative(F, out=F).reshape(self.n, 3)
        else:
            F = -np.asarray(gR, np.float64)
        return float(e), F, None if geps is None else np.asarray(geps, np.float64)

    def _set_team(self, threads, release=True):
        """The calls from now on on `threads` threads (serial.cc's run-time team; the traced
        team, self.workers, is the program's): no timing of teams after. release: the heap's free
        pages given back first (cpp.release_memory: the next call faults them in where the new
        team's threads run)."""
        threads = max(1, int(threads))
        if threads != self.team and release:
            from . import cpp
            cpp.release_memory()
        self.team = threads
        self._tuning = None
        if self.kernels == "cpp":
            self._lib.so3lr_team_set(int(self.workers), threads)

    def _use(self, cand, release=True):
        """The calls from now on with cand = (threads, keep width): the run-time team (_set_team)
        and the gather path's keep for it (attn.cc's run-time table, so3lr_attn_keep_team), the
        timing (if any) going on."""
        tu = self._tuning
        self._set_team(cand[0], release=release)
        self._tuning = tu
        if self.kernels == "cpp":
            self._lib.so3lr_attn_keep_team(int(cand[0]), int(cand[1] == 0))

    def _tune(self, dt, strain, clean):
        """After each call while the candidates (_cands: (team, keep) pairs, _keep_plan) are timed:
        the call's time dt (s) kept for its candidate (clean: it compiled nothing and widened no
        rows; calls of the first timed kind, forces only or with the strain, only), then the next
        candidate. The first call (it compiles) and the first after a change (its pages fault in
        where the team runs, or the keep buffer's) are not timed. TUNE_CALLS calls on each
        candidate, the start first, after TUNE_WARM calls; the fastest is kept where its median call
        is TUNE_MARGIN faster than the start's, else the calls go back to the start; then the heap's
        free pages are given back (cpp.release_memory). A few calls never run on another
        candidate: the second runs from the eighth. The cost, over the steady state, of
        two teams: 12k water 0.2-0.3 s, 41k 0.3-0.4 s; its steady state matched an engine fixed on
        the chosen team (within ~3% at 12k)."""
        tu = self._tuning
        tu["calls"] += 1
        if tu["calls"] <= TUNE_WARM:                # compiled, warming up
            return
        if not clean or strain != tu.setdefault("kind", strain) or tu.pop("settle", False):
            return
        cands = self._cands
        times = tu["times"].setdefault(cands[tu["i"]], [])
        times.append(dt)
        if len(times) < TUNE_CALLS:
            return
        if tu["i"] + 1 < len(cands):                # on to the next candidate
            tu["i"] += 1
            self._use(cands[tu["i"]])
            tu["settle"] = True
            return
        med = {k: float(np.median(v)) for k, v in tu["times"].items()}
        first = cands[0]
        best = min(med, key=med.get)
        pick = best if med[best] < (1.0 - TUNE_MARGIN) * med[first] else first
        self._use(pick, release=False)
        self._tuning = None
        self._keep_fixed = pick[1]
        label = lambda c: f"{c[0]} threads, {'filters' if c[1] else 'none'} kept"
        self.team_times = {(t, "filters" if w else "none"): v for (t, w), v in med.items()}
        self._fix_keep()
        if self.kernels == "cpp":                   # the timing's pages given back: the chosen
            from . import cpp                       # program's fault in where its team runs
            cpp.release_memory()
        import logging
        logging.getLogger("SO3LR").info(
            "CPU engine: %d atoms, the calls on %s (median call %s)", self.n, label(pick),
            ", ".join(f"{label(k)} {1e3 * v:.1f} ms" for k, v in med.items()))

    def _fix_keep(self):
        """Once the teams are timed (_tune): layers made with the run-time keep buffer (the two
        teams differ in attn.cc's so3lr_attn_keep: [pairs 2F + 16], whichever the call's team
        keeps) made again with the chosen team's fixed buffer, the calls traced again (one compile,
        ~1 s at 12k atoms). With the run-time buffer the steps were ~4% slower at 12k and 6k water
        than with the fixed [1] one, the same two-socket team keeping none in every call
        (SO3LR_ATTN_KEEP=none)."""
        if self.kernels != "cpp" or not self._keep_mixed:
            return
        with jax.ensure_compile_time_eval():
            self._cpp_layers = {li: self._make_cpp_attend(li) for li in range(1, self.statics["num_layers"])}
        self._calls.clear()
        self.builds += 1

    def _call_cpp(self, K, strain=True):
        """The jitted (energy, dE/dR, dE/d(strain), most partners) with rows of K built in the
        program (rows.cc's FFI call); strain False: dE/d(strain) None, not computed (the
        energy's gradient by the positions only; the PME meshes without their virial sums)."""
        key = K if strain else (K, False)
        if key not in self._calls:
            sds = jax.ShapeDtypeStruct
            n = self.n
            sfx = "F64" if self.position_dtype == np.float64 else "F32"
            S = self._attn_sched(K)
            rows = jax.ffi.ffi_call(f"{self._prefix}_rows_{sfx}", (sds((n, K), jnp.int32), sds((n,), jnp.int32),
                                                                  sds((n, K), jnp.int32),
                                                                  sds((n, K) if S is None else (S,), jnp.int32),
                                                                  sds((1,), jnp.int32)))

            def call(R, L, eps, kerns):
                box = jnp.zeros(3, R.dtype) if L is None else L
                nbr, cnt, rev, pidx, most = rows(R, box, cut=np.float64(self.rc), threads=np.int64(self.workers))
                sr = (nbr, rev, pidx, cnt)
                if not strain:
                    e, gR = jax.value_and_grad(lambda R_: self._energy_cpp(R_, L, eps, sr, kerns, strain=False))(R)
                    return e, gR, None, most[0]
                e, (gR, geps) = jax.value_and_grad(self._energy_cpp, argnums=(0, 2))(R, L, eps, sr, kerns)
                return e, gR, geps, most[0]
            self._calls[key] = jax.jit(call)
        return self._calls[key]
