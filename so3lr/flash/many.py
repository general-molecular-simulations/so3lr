"""Many structures on the CPU engine at once: each one optimised (ASE) and then run in MD, spread
over the node's cores as pinned worker processes of one core each (k cores each for large ones).

    from so3lr.flash.many import run_many
    rows = run_many(structures, "out", opt=dict(fmax=0.05, steps=500),
                    md=dict(steps=1000, dt=0.5, temperature=300.0, friction=0.01))

    python -m so3lr.flash.many molecules.extxyz --out out [--model so3lr-tauri-m]
        [--cores-per-worker auto|k] [--workers N] [--fmax 0.05] [--opt-steps 500]
        [--md-steps 1000] [--dt 0.5] [--temperature 300] [--friction 0.01] [--precision mixed]
        [--lr-cutoff 100]
    so3lr many molecules.extxyz --out out [...]       # the same, from the so3lr command line

structures: ASE Atoms in free space (no cell, pbc False), their charge and multiplicity from
``atoms.info`` as for So3lrCalculator (default 0 and 1). Each one is optimised (LBFGS by default, to
fmax in eV/A) and then run in MD from the optimised structure (Langevin with friction in 1/fs, or
velocity Verlet with friction 0). Outputs: ``<out>/opt/<i>_<name>.extxyz`` (the optimised
structure, its energy and forces), ``<out>/md/<i>_<name>.extxyz`` (MD frames every traj_every steps
and the last one, with velocities), a line of ``<out>/results.jsonl`` per structure as it finishes
(energies, steps, timings), ``<out>/summary.json`` at the end (throughput: structures an hour, MD
steps a second) and ``<out>/logs/``, each worker's log. A structure that fails is reported in
results.jsonl and makes the command exit 1.

Workers: by default one per physical core, each pinned to its core and running one single-threaded
engine; the cores are dealt out round-robin over the sockets and their L3 caches. Why: a small
molecule's call takes ~2 ms on one core (SPICE molecules of 40-50 atoms, so3lr-tauri-m float32
with float64 positions) and the engine's own team (a thread per 16 atoms) makes it only ~1.5x
faster on 3 threads, so independent single-core engines give ~10x the throughput of one engine
taking the structures one after another on all the cores. The workers do slow each other
down (shared L3 and memory bandwidth): a call takes ~2x as long with every core busy as alone.
``cores_per_worker`` k > 1 gives each worker k cores (one engine with a k-thread team); "auto"
(default) takes one core a worker unless there are fewer structures than cores, then shares the
cores out (no more than the engine's team takes: a thread per 16 atoms of the largest structure). More cores a worker only pay where
there are fewer structures than cores: for large molecules (thousands of atoms) the MD steps a
second per core stay within ~10% from one core a worker to four, and fall beyond that. ``smt``: a
worker on each hardware thread (two a core; slower than one a core where measured).

Each worker is started once (a new Python, JAX and the model: a few seconds; much longer when
hundreds start at once from a networked file system) and asks the parent for one structure at a
time. Its CPUs are set before it starts (taskset where there is one, else at its first line, from
``$SO3LR_MANY_CPUS``: before numpy's or JAX's threads exist), and its environment holds
``SO3LR_CPU_THREADS``, ``OMP_NUM_THREADS``, ``OPENBLAS_NUM_THREADS`` and ``MKL_NUM_THREADS`` = its
cores, ``MALLOC_ARENA_MAX=1`` (cpp.single_arena: glibc reads it at exec), ``JAX_PLATFORMS=cpu``,
``SO3LR_CPU_COMPILE_CACHE`` (JAX's persistent compilation cache, default a node-local directory)
and, for one core, XLA's own thread pool off.

Fixed costs a structure (one core, so3lr-tauri-m float32, ~40 atoms): building an engine compiles
~63 small XLA programs for its number of distinct elements (~2 s; ~0.15 s where the process has
built an engine with as many elements before), and its first call compiles the energy and forces
(~0.35 s). So: an engine is kept and used again for the same atoms in the same order, charge and
multiplicity (conformers: nothing is built or compiled again; the last few engines are kept); a
worker is given structures of its last structure's composition first, then of its element count,
then the largest left of a composition no other worker is on (TaskQueue); the workers' programs
take the engine's arrays as arguments, not as constants (_worker_env: the first call ~0.1 s); and
the persistent compilation cache lets an element count or a first call another worker has compiled
load instead. Padding molecules to shared sizes would not be exact: the charge equilibration
spreads the total charge over all atoms and the charge and spin embedding weights each element by
its count, so ghost atoms change both.
"""
from __future__ import annotations

# no numpy, jax or so3lr.flash.cpu at module level: a worker sets its CPUs (_pin) before any
# library starts threads, and imports them after
import gc
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict, defaultdict, deque

OPT = dict(optimizer="LBFGS", fmax=0.05, steps=500)
MD = dict(steps=1000, dt=0.5, temperature=300.0, friction=0.01, traj_every=10, seed=0)
ENGINES_KEPT = 4            # engines a worker keeps for reuse (structures of fewer than LARGE_ATOMS atoms)
LARGE_ATOMS = 1000          # from here a worker keeps one engine only


# ---- cores ------------------------------------------------------------------------------
def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def physical_cores(cpus=None):
    """The physical cores among ``cpus`` (default: the CPUs this process may run on), as dicts
    {cpu: the core's first CPU of the set, cpus: its CPUs of the set, socket, core, l3: the set of
    CPUs sharing its last-level cache}, by socket then core. Where the topology is unknown (not
    Linux), each CPU a core of its own."""
    if cpus is None:
        try:
            cpus = sorted(os.sched_getaffinity(0))
        except AttributeError:                       # macOS
            cpus = list(range(os.cpu_count() or 1))
    cores = {}
    for c in sorted(cpus):
        base = f"/sys/devices/system/cpu/cpu{c}"
        pkg, core = _read(f"{base}/topology/physical_package_id"), _read(f"{base}/topology/core_id")
        if pkg is None or core is None:
            pkg, core = 0, c
        key = (int(pkg), int(core))
        if key not in cores:
            l3 = None
            for idx in ("index3", "index2"):
                v = _read(f"{base}/cache/{idx}/shared_cpu_list")
                if v is not None:
                    l3 = v
                    break
            cores[key] = dict(cpu=c, cpus=[c], socket=key[0], core=key[1], l3=l3 or f"s{key[0]}c{key[1]}")
        else:
            cores[key]["cpus"].append(c)
    return [cores[k] for k in sorted(cores)]


def worker_cpus(cores_per_worker=1, workers=None, smt=False, cores=None):
    """The CPU sets of the workers: groups of ``cores_per_worker`` physical cores (one CPU each,
    the core's first) within a last-level cache domain where they fit, else within a socket (a
    socket's leftover cores idle), or across the sockets where k is larger than any socket; the
    groups ordered round-robin over the sockets and their cache domains, so that fewer workers than
    groups spread over them. smt (one core a worker): a worker on each CPU of each core instead.
    workers: at most this many (default: all the groups)."""
    k = max(1, int(cores_per_worker))
    cores = physical_cores() if cores is None else cores
    if smt and k == 1:
        groups = [([c], core["socket"], core["l3"]) for core in cores for c in core["cpus"]]
    else:
        groups = []
        by_socket = defaultdict(lambda: defaultdict(list))
        for core in cores:
            by_socket[core["socket"]][core["l3"]].append(core["cpu"])
        spare = []
        for s, doms in sorted(by_socket.items()):
            rest = []
            for dom, cs in doms.items():
                full = len(cs) // k * k
                groups += [(cs[i:i + k], s, dom) for i in range(0, full, k)]
                rest += cs[full:]
            full = len(rest) // k * k
            groups += [(rest[i:i + k], s, "rest") for i in range(0, full, k)]
            spare += rest[full:]
        if not groups:              # k larger than any socket: across the sockets (one engine on all cores)
            groups = [(spare[i:i + k], -1, "rest") for i in range(0, len(spare) // k * k, k)]
    # round-robin: sockets in turn, within each its cache domains in turn
    lanes = defaultdict(lambda: defaultdict(deque))
    for g, s, dom in groups:
        lanes[s][dom].append(g)
    order = []
    socks = {s: deque(sorted(d)) for s, d in lanes.items()}
    while any(lanes[s][d] for s in lanes for d in lanes[s]):
        for s in sorted(lanes):
            doms = socks[s]
            for _ in range(len(doms)):
                d = doms[0]
                doms.rotate(-1)
                if lanes[s][d]:
                    order.append(lanes[s][d].popleft())
                    break
    if workers is not None:
        order = order[:max(0, int(workers))]
    return order


def auto_cores_per_worker(sizes, cores, workers=None):
    """Cores a worker for structures of these atom counts on this many cores: one, unless there
    are fewer structures than cores (then the cores shared out, one group a structure, but no more
    than the engine's team takes: a thread per ATOMS_PER_THREAD = 16 atoms of the largest)."""
    n = max(len(sizes), 1)
    if workers:
        n = min(n, int(workers))
    return max(1, min(cores // n, -(-max(sizes or [1]) // 16)))


# ---- scheduling -------------------------------------------------------------------------
def composition(numbers, charge=0.0, multiplicity=1):
    """The key an engine is kept under: the atoms in order, the charge and the multiplicity."""
    return (tuple(int(z) for z in numbers), float(charge), int(multiplicity))


def shape(numbers):
    """What building a new engine compiles for: its number of distinct elements (the element
    tables; ~63 small XLA programs, 1.4-2.7 s on one core). A process that has built an engine with
    as many elements builds the next in 0.15 s whatever its atoms (47 atoms after 42, five elements
    each). The first call compiles anew for every engine (0.33-0.38 s)."""
    return len(set(int(z) for z in numbers))


class TaskQueue:
    """The structures not yet given out, largest first; next(comp, shp, busy) prefers one of the
    asking worker's last composition (its engine is kept), then of its last element count (its
    build compiles nothing), then the largest left whose composition no other worker is on (busy:
    those compositions), then the largest left."""

    def __init__(self, items):
        """items: (index, composition key, shape key, atoms)."""
        items = sorted(items, key=lambda t: (-t[3], t[0]))
        self._order = [t[0] for t in items]
        self._key = {t[0]: t[1] for t in items}
        self._comp, self._shape = defaultdict(deque), defaultdict(deque)
        for i, c, s, _ in items:
            self._comp[c].append(i)
            self._shape[s].append(i)
        self._taken = set()
        self._pos = 0

    def __len__(self):
        return len(self._order) - len(self._taken)

    def _pop(self, dq, busy=()):
        for i in list(dq):
            if i in self._taken:
                dq.remove(i)
            elif self._key[i] not in busy:
                dq.remove(i)
                self._taken.add(i)
                return i
        return None

    def next(self, comp=None, shp=None, busy=()):
        """The next structure's index for a worker whose last was of composition comp and shape
        shp (None: no preference), other workers being on the compositions busy; None when all are
        given out."""
        dq = self._comp.get(comp)
        i = self._pop(dq) if dq else None
        if i is None and self._shape.get(shp):
            i = self._pop(self._shape[shp], busy)
        if i is not None:
            return i
        while self._pos < len(self._order) and self._order[self._pos] in self._taken:
            self._pos += 1
        for j in range(self._pos, len(self._order)):           # the largest left not on a busy composition
            i = self._order[j]
            if i not in self._taken and self._key[i] not in busy:
                self._taken.add(i)
                return i
        for j in range(self._pos, len(self._order)):           # else the largest left
            i = self._order[j]
            if i not in self._taken:
                self._taken.add(i)
                return i
        return None


# ---- one structure ----------------------------------------------------------------------
def _info(atoms):
    """atoms.info's plain values (numbers, strings, bools; numpy scalars as Python's: ASE's extxyz
    reader gives numpy ones, e.g. charge as numpy.int64), the charge as a float and the multiplicity
    as an int (So3lrCalculator's defaults 0 and 1)."""
    out = {}
    for k, v in atoms.info.items():
        if hasattr(v, "item") and getattr(v, "ndim", 1) == 0:
            v = v.item()
        if isinstance(v, (int, float, str, bool)):
            out[k] = v
    out["charge"] = float(atoms.info.get("charge", 0.0))
    out["multiplicity"] = int(atoms.info.get("multiplicity", 1))
    return out


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", str(name))[:80] or "structure"


_CALC = {}


def CpuCalculator(engine):
    """A thin ASE calculator (energy, forces) on a CpuSO3LR engine; its engine calls counted and
    timed (.calls, .seconds). (The class is made at the first call: no ASE import at module level.)"""
    if "cls" not in _CALC:
        from ase.calculators.calculator import Calculator, all_changes

        class _CpuCalculator(Calculator):
            implemented_properties = ["energy", "free_energy", "forces"]

            def __init__(self, eng):
                super().__init__()
                self.engine, self.calls, self.seconds = eng, 0, 0.0

            def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
                super().calculate(atoms, properties, system_changes)
                t = time.perf_counter()
                e, f = self.engine.energy_forces(self.atoms.positions)
                self.seconds += time.perf_counter() - t
                self.calls += 1
                self.results = dict(energy=e, free_energy=e, forces=f)
        _CALC["cls"] = _CpuCalculator
    return _CALC["cls"](engine)


def _optimizer(name):
    """ASE's optimizer class of this name. LBFGS by default: with its memory (100) it takes BFGS's
    steps (12 SPICE molecules of 40-48 atoms to fmax 0.05: the same 45-200 on 10, 3 more on 2)
    without BFGS's dense 3N x 3N eigh a step (ASE's overhead 0.7-1.0 ms a step against 1.3-1.8 ms, the
    engine's call 1.9-2.7 ms); FIRE took more steps on 7 of the 12 and stopped higher."""
    from ase import optimize
    return name, getattr(optimize, name)


def optimize(atoms, engine, *, optimizer="LBFGS", fmax=0.05, steps=500):
    """ASE's optimizer on atoms (changed in place) with the engine's forces, to fmax (eV/A) or
    steps; a dict of what it did."""
    import numpy as np
    calc = CpuCalculator(engine)
    atoms.calc = calc
    name, cls = _optimizer(optimizer or "LBFGS")
    t = time.perf_counter()
    e0 = atoms.get_potential_energy()
    opt = cls(atoms, logfile=None)
    if steps > 0:
        opt.run(fmax=fmax, steps=steps)
    wall = time.perf_counter() - t
    f = atoms.get_forces()
    fm = float(np.sqrt((f * f).sum(1)).max())
    return dict(optimizer=name, steps=int(opt.nsteps), converged=bool(fm < fmax), fmax=fm, energy_start=float(e0),
                energy=float(atoms.get_potential_energy()), time=wall, calls=calc.calls, call_time=calc.seconds)


def run_md(atoms, engine, *, steps=1000, dt=0.5, temperature=300.0, friction=0.01, traj_every=10, seed=0,
           path=None):
    """MD from atoms' positions: velocity Verlet (friction 0) or Langevin (BAOAB, friction in 1/fs),
    dt in fs, velocities drawn at temperature (K; no net momentum). Frames every traj_every steps
    and the last one appended to path (extxyz, with velocities). A dict of what it did, and the last
    frame (Atoms)."""
    import numpy as np
    from ase import Atoms, units
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    rng = np.random.default_rng(seed)
    m = atoms.get_masses()[:, None]
    n = len(atoms)
    x = np.array(atoms.positions, np.float64)
    kT = units.kB * temperature
    v = rng.standard_normal(x.shape) * np.sqrt(kT / m)
    v -= (m * v).sum(0) / m.sum()
    h = dt * units.fs
    gamma = friction / units.fs
    c1 = np.exp(-gamma * h)
    c2 = np.sqrt((1.0 - c1 * c1) * kT / m)
    dof = max(3 * n - 3, 1)
    fh = open(path, "w") if path else None

    def frame(step, e, f):
        ek = 0.5 * float((m * v * v).sum())
        a = Atoms(numbers=atoms.numbers, positions=x, info=dict(step=step, time_fs=step * dt, kinetic_energy=ek,
                                                                temperature=2 * ek / (dof * units.kB)))
        a.set_velocities(v)
        a.calc = SinglePointCalculator(a, energy=e, forces=f)
        if fh is not None:
            write(fh, a, format="extxyz")
            fh.flush()
        return a, ek

    t = time.perf_counter()
    calls = 0
    call_time = 0.0
    tc = time.perf_counter()
    e, f = engine.energy_forces(x)
    call_time += time.perf_counter() - tc
    calls += 1
    e_first = e
    first, ek = frame(0, e, f)
    etot0 = e + ek
    temps, last = [], first
    for step in range(1, steps + 1):
        v += (0.5 * h) * f / m
        if gamma > 0:
            x += (0.5 * h) * v
            v = c1 * v + c2 * rng.standard_normal(x.shape)
            x += (0.5 * h) * v
        else:
            x += h * v
        tc = time.perf_counter()
        e, f = engine.energy_forces(x)
        call_time += time.perf_counter() - tc
        calls += 1
        v += (0.5 * h) * f / m
        ek = 0.5 * float((m * v * v).sum())
        temps.append(2 * ek / (dof * units.kB))
        if step % max(int(traj_every), 1) == 0 or step == steps:
            last, ek = frame(step, e, f)
    wall = time.perf_counter() - t
    if fh is not None:
        fh.close()
    ek = 0.5 * float((m * v * v).sum())
    return dict(steps=int(steps), dt=dt, temperature=temperature, friction=friction, time=wall,
                step_time=wall / max(steps, 1), calls=calls, call_time=call_time, energy_first=float(e_first),
                energy_last=float(e), total_energy_drift=float(e + ek - etot0),
                temperature_mean=float(np.mean(temps)) if temps else None), last


class Engines:
    """CpuSO3LR engines of one process, by composition (the last ENGINES_KEPT kept; one from
    LARGE_ATOMS atoms), on one model's parameters (loaded once)."""

    def __init__(self, model=None, precision="mixed", lr_cutoff=100.0, dispersion_damping=2.0, kernels="cpp"):
        import jax
        if precision not in ("mixed", "float32", "float64"):
            raise ValueError(f"precision must be mixed, float32 or float64 (not {precision!r})")
        if precision != "float32":
            jax.config.update("jax_enable_x64", True)
        from so3lr.flash.loader import load_params
        from so3lr.mlff.nn.observable.dispersion_ref_data import supported_atomic_numbers_for_model
        self.params, self.statics = load_params(model, precision="float64" if precision == "float64" else "float32",
                                                lr_cutoff=lr_cutoff, dispersion_damping=dispersion_damping)
        # the model's elements: past them the engine's tables would be read out of bounds
        self.supported = supported_atomic_numbers_for_model(model)
        self.kernels = kernels
        self.kept = OrderedDict()

    def get(self, numbers, charge=0.0, multiplicity=1, positions=None):
        """(engine, built): the kept engine of this composition, else a new one (built True)."""
        from so3lr.flash.cpu import CpuSO3LR
        key = composition(numbers, charge, multiplicity)
        if key in self.kept:
            self.kept.move_to_end(key)
            return self.kept[key], False
        keep = 1 if len(numbers) >= LARGE_ATOMS else ENGINES_KEPT
        if len(self.kept) >= keep:
            while len(self.kept) >= keep:
                self.kept.popitem(last=False)
            gc.collect()        # a CpuSO3LR sits in reference cycles: its arrays freed before the next one's
        eng = CpuSO3LR(self.params, self.statics, list(numbers), None, total_charge=float(charge),
                       total_spin=float(multiplicity - 1), kernels=self.kernels, positions=positions)
        self.kept[key] = eng
        return eng, True


def run_structure(engines, atoms, index, out, opt=None, md=None):
    """One structure: its engine (kept or built), the optimisation, the MD from the optimised
    structure; files under out (opt/, md/); the result dict."""
    import numpy as np
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import write
    opt = {**OPT, **(opt or {})}
    md = {**MD, **(md or {})}
    name = _safe(atoms.info.get("name", atoms.get_chemical_formula()))
    charge = float(atoms.info.get("charge", 0.0))
    mult = int(atoms.info.get("multiplicity", 1))
    a = atoms.copy()
    a.calc = None
    from so3lr.mlff.nn.observable.dispersion_ref_data import check_atomic_numbers_supported
    check_atomic_numbers_supported(a.numbers, engines.supported)     # before a build and compile
    t = time.perf_counter()
    eng, built = engines.get(a.numbers, charge, mult, positions=a.positions)
    t_build = time.perf_counter() - t
    t = time.perf_counter()
    eng.energy_forces(a.positions)               # the first call (compiles where the engine is new)
    t_first = time.perf_counter() - t
    o = optimize(a, eng, **opt)
    stem = f"{index:05d}_{name}"
    os.makedirs(os.path.join(out, "opt"), exist_ok=True)
    os.makedirs(os.path.join(out, "md"), exist_ok=True)
    f = a.get_forces()
    final = a.copy()
    final.info.update(index=index, optimizer=o["optimizer"], opt_steps=o["steps"], converged=o["converged"])
    final.calc = SinglePointCalculator(final, energy=o["energy"], forces=f)
    write(os.path.join(out, "opt", stem + ".extxyz"), final, format="extxyz")
    m, last = run_md(a, eng, path=os.path.join(out, "md", stem + ".extxyz") if md["steps"] > 0 else None,
                     **{**md, "seed": int(md["seed"]) + index})
    return dict(index=index, name=name, n_atoms=len(a), formula=a.get_chemical_formula(), charge=charge,
                multiplicity=mult, built=built, build_time=t_build, first_call=t_first, K=eng.K["sr"],
                threads=int(eng.workers), opt=o, md=m, energy_opt=o["energy"],
                positions_opt_rms_shift=float(np.sqrt(((a.positions - atoms.positions) ** 2).sum(1).mean())))


# ---- workers ----------------------------------------------------------------------------
def _pin():
    cpus = os.environ.get("SO3LR_MANY_CPUS")
    if cpus and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, [int(c) for c in cpus.split(",")])


def _maxrss_mib():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0     # KiB on Linux
    except (ImportError, OSError):
        return None


def _worker(fd, wid):
    """A worker: its CPUs (before numpy or JAX start threads), the model, then structures from the
    parent until it says stop."""
    _pin()
    t0 = time.perf_counter()
    from multiprocessing.connection import Connection
    conn = Connection(int(fd))
    settings = conn.recv()
    import numpy as np
    from ase import Atoms
    engines = Engines(settings["model"], settings["precision"], settings["lr_cutoff"],
                      settings["dispersion_damping"], settings["kernels"])
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    conn.send(("ready", wid, dict(pid=os.getpid(), cpus=cpus, start=time.perf_counter() - t0)))
    while True:
        msg = conn.recv()
        if msg[0] == "stop":
            break
        _, index, s = msg
        atoms = Atoms(numbers=s["numbers"], positions=np.asarray(s["positions"], np.float64))
        atoms.info.update(s["info"])
        t = time.perf_counter()
        try:
            r = run_structure(engines, atoms, index, settings["out"], settings["opt"], settings["md"])
            r.update(worker=wid, cpus=cpus, wall=time.perf_counter() - t, maxrss_mib=_maxrss_mib())
            conn.send(("done", index, r))
        except Exception:
            import traceback
            conn.send(("fail", index, dict(index=index, worker=wid, error=traceback.format_exc()[-4000:])))
    conn.close()


def _share_dir():
    """A new directory on /dev/shm for the workers' shared read-only tables (cpp/shro.h:
    $SO3LR_SHARE_TABLES), removed at exit; None where there is no /dev/shm or
    $SO3LR_SHARE_TABLES=0. With every core busy, each worker's own radial tables (~8 MB a layer at
    T-M's width) evict the others' from a shared L3."""
    if os.environ.get("SO3LR_SHARE_TABLES", "") == "0" or not os.path.isdir("/dev/shm"):
        return None
    try:
        d = tempfile.mkdtemp(prefix=f"so3lr_tab_{os.getpid()}_", dir="/dev/shm")
    except OSError:
        return None
    import atexit
    atexit.register(shutil.rmtree, d, True)
    return d


def _worker_env(k, cpus, compile_cache, hoist_constants=True, env=None, share=None):
    """A worker's environment: its threads, malloc, JAX's platform, flags and caches; share: the
    directory of the read-only tables its kernels share with the other workers (_share_dir)."""
    e = dict(os.environ if env is None else env)
    if share:
        e["SO3LR_SHARE_TABLES"] = share
    else:
        e.pop("SO3LR_SHARE_TABLES", None)
    for v in ("SO3LR_CPU_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        e[v] = str(k)
    e["MALLOC_ARENA_MAX"] = "1"                 # read by glibc at exec (cpp.single_arena)
    e["JAX_PLATFORMS"] = "cpu"
    e["SO3LR_MANY_CPUS"] = ",".join(str(c) for c in cpus)
    if k == 1:
        flags = e.get("XLA_FLAGS", "")
        if "xla_cpu_multi_thread_eigen" not in flags:
            e["XLA_FLAGS"] = (flags + " --xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1").strip()
    if compile_cache:
        e["SO3LR_CPU_COMPILE_CACHE"] = compile_cache
    else:
        e.pop("SO3LR_CPU_COMPILE_CACHE", None)
    if hoist_constants:
        # the engine's arrays (the model's parameters, the molecule's tables) arguments of its
        # compiled programs instead of constants in them (JAX's simplified constants, every
        # non-scalar one): the first call compiles in 0.12 s instead of 0.34 (22 MB of constants
        # less to lower), the persistent cache's entries small (six molecules' 692 KB against 139 MB:
        # ~23 MB each first call) and shared by molecules of the same atoms, element count and rows;
        # the same bits, float32 and float64, a call ~1% slower (6 SPICE molecules on one core; float32
        # bits also on two proteins, one and 8 threads, and on the kernel server; float64 within 1e-14
        # eV/A). The 0.2 s it saves a structure is ~2k-10k calls' 1%:
        # for longer runs, hoist_constants=False. Our own processes: JAX's transition flag
        # (docs.jax.dev internals/constants) is not set anywhere else.
        e["JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS"] = "true"
        e["JAX_EMBEDDED_CONSTANTS_MAX_BYTES"] = "0"
    return e


def default_compile_cache():
    """A node-local directory for JAX's persistent compilation cache ($SO3LR_CPU_COMPILE_CACHE if set)."""
    return os.environ.get("SO3LR_CPU_COMPILE_CACHE") or os.path.join(
        tempfile.gettempdir(), f"so3lr_many_{os.getuid() if hasattr(os, 'getuid') else 0}", "jax_cache")


def run_many(structures, out, *, model=None, opt=None, md=None, cores_per_worker="auto", workers=None, smt=False,
             precision="mixed", lr_cutoff=100.0, dispersion_damping=2.0, kernels="cpp", compile_cache="auto",
             hoist_constants=True, wait_all=False, log=print):
    """Optimise and then run MD on each of ``structures`` (ASE Atoms, free space), spread over
    worker processes of ``cores_per_worker`` cores each (auto: auto_cores_per_worker, one unless
    there are fewer structures than cores; ``worker_cpus``: all of this process's cores by default;
    smt: two workers a core); results under ``out`` (module docstring). opt: optimizer (an
    ase.optimize name, default LBFGS: _optimizer), fmax (eV/A), steps; md: steps, dt (fs),
    temperature (K), friction (1/fs; 0: velocity Verlet), traj_every, seed (+ the structure's
    index). precision: mixed (float32 model, float64 positions
    and sums), float32 or float64; lr_cutoff: the long range's in A (100: so3lr's gas-phase
    default); compile_cache: JAX's persistent cache directory (auto: default_compile_cache(); None:
    off); hoist_constants: the workers' compiled programs take the engine's arrays as arguments
    (_worker_env); wait_all: no structure given out before every worker has started (for timings:
    all of them then run at once). Returns the result dicts in the structures' order (failed ones: {index,
    error})."""
    structures = list(structures)
    for i, a in enumerate(structures):
        if a.pbc.any():
            raise ValueError(f"run_many: structure {i} is periodic (free space only: atoms.pbc False)")
    _optimizer({**OPT, **(opt or {})}["optimizer"] or "LBFGS")     # an unknown optimizer fails before any worker starts
    if cores_per_worker == "auto":
        cores_per_worker = auto_cores_per_worker([len(a) for a in structures], len(physical_cores()), workers)
    groups = worker_cpus(cores_per_worker, workers, smt)
    if not groups:
        raise ValueError("run_many: no CPUs for the workers")
    k = max(1, int(cores_per_worker))
    groups = groups[:max(1, len(structures))]
    cache = default_compile_cache() if compile_cache == "auto" else compile_cache
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    settings = dict(model=model, precision=precision, lr_cutoff=float(lr_cutoff),
                    dispersion_damping=float(dispersion_damping), kernels=kernels, out=os.path.abspath(out),
                    opt={**OPT, **(opt or {})}, md={**MD, **(md or {})})
    items = [(i, composition(a.numbers, float(a.info.get("charge", 0.0)), int(a.info.get("multiplicity", 1))),
              shape(a.numbers), len(a)) for i, a in enumerate(structures)]
    queue = TaskQueue(items)
    taskset = shutil.which("taskset")
    share = _share_dir() if len(groups) > 1 else None
    from multiprocessing.connection import Connection, wait
    t0 = time.perf_counter()
    procs, conns, state = {}, {}, {}
    for wid, cpus in enumerate(groups):
        a, b = socket.socketpair()
        cmd = [sys.executable, "-m", "so3lr.flash.many", "--worker", str(b.fileno()), str(wid)]
        if taskset:
            cmd = [taskset, "-c", ",".join(str(c) for c in cpus)] + cmd
        logf = open(os.path.join(out, "logs", f"worker_{wid:03d}.log"), "w")
        procs[wid] = subprocess.Popen(cmd, env=_worker_env(k, cpus, cache, hoist_constants, share=share), stdout=logf,
                                      stderr=subprocess.STDOUT, pass_fds=(b.fileno(),), close_fds=True)
        logf.close()
        b.close()
        c = Connection(a.detach())
        c.send(settings)
        conns[c] = wid
        state[wid] = dict(cpus=cpus, task=None, comp=None, shape=None)
    results = {}
    jsonl = open(os.path.join(out, "results.jsonl"), "w")
    ready = {}

    def give(c):
        wid = conns[c]
        st = state[wid]
        busy = {state[w]["comp"] for w in state if w != wid and state[w]["task"] is not None}
        i = queue.next(st["comp"], st["shape"], busy)
        if i is None:
            c.send(("stop",))
            st["task"] = None
            return False
        a = structures[i]
        st.update(task=i, comp=items[i][1], shape=items[i][2], t=time.perf_counter() - t0)
        c.send(("task", i, dict(numbers=[int(z) for z in a.numbers], positions=a.positions.tolist(), info=_info(a))))
        return True

    live = set(conns)
    waiting = []
    while live:
        for c in wait(list(live), timeout=5.0):
            wid = conns[c]
            try:
                msg = c.recv()
            except (EOFError, OSError):
                live.discard(c)
                i = state[wid]["task"]
                code = procs[wid].wait()
                if i is not None:
                    results[i] = dict(index=i, worker=wid, error=f"worker {wid} exited ({code}): see logs/")
                    jsonl.write(json.dumps(results[i]) + "\n")
                    jsonl.flush()
                log(f"many: worker {wid} exited ({code})")
                ready.pop(wid, None)
                if waiting and len(ready) >= len(live):     # the others were waiting for this one
                    for w in waiting:
                        if not give(w):
                            live.discard(w)
                    waiting.clear()
                continue
            if msg[0] == "ready":
                ready[wid] = dict(msg[2], at=time.perf_counter() - t0)
                if wait_all:
                    waiting.append(c)
                    if len(ready) < len(live):
                        continue
                    for w in waiting[:-1]:            # all started: every worker its first structure
                        if not give(w):
                            live.discard(w)
                    waiting.clear()
            else:
                kind, i, r = msg
                r.update(t_given=state[wid]["t"], t_done=time.perf_counter() - t0)
                results[i] = r
                jsonl.write(json.dumps(r) + "\n")
                jsonl.flush()
                if kind == "fail":
                    log(f"many: structure {i} failed on worker {wid}:\n{r['error']}")
            if not give(c):
                live.discard(c)
        if not live:
            break
    for wid, p in procs.items():
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
    if share:
        shutil.rmtree(share, ignore_errors=True)
    jsonl.close()
    wall = time.perf_counter() - t0
    done = [r for r in results.values() if "error" not in r]
    md_steps = sum(r["md"]["steps"] for r in done)
    calls = sum(r["opt"]["calls"] + r["md"]["calls"] for r in done)
    # the work's window: from the first structure given out to the last result (the workers'
    # start-up, a new Python, JAX and the model each, before it)
    work = (max(r["t_done"] for r in done) - min(r["t_given"] for r in done)) if done else 0.0
    at = sorted(v["at"] for v in ready.values())
    summary = dict(structures=len(structures), done=len(done), failed=len(structures) - len(done),
                   workers=len(groups), cores_per_worker=k, smt=bool(smt), cpus=groups, wall=wall,
                   startup_median=at[len(at) // 2] if at else None, startup_max=at[-1] if at else None, work=work,
                   structures_per_hour=3600.0 * len(done) / work if work else None,
                   md_steps_per_s=md_steps / work if work else None, force_calls_per_s=calls / work if work else None,
                   converged=sum(r["opt"]["converged"] for r in done), compile_cache=cache,
                   hoist_constants=bool(hoist_constants), settings=settings)
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    log(f"many: {len(done)}/{len(structures)} structures in {wall:.1f} s ({work:.1f} s from the first given out) "
        f"on {len(groups)} workers x {k} cores: {summary['structures_per_hour'] or 0:.0f} an hour, "
        f"{summary['md_steps_per_s'] or 0:.0f} MD steps/s, {summary['converged']}/{len(done)} optimisations converged")
    return [results.get(i, dict(index=i, error="not run")) for i in range(len(structures))]


def run_files(paths, out, *, limit=None, **kwargs):
    """run_many (kwargs: its keywords) on every frame of the structure files paths (ASE-readable),
    the first limit of them only if given; exits 1 if any failed (shell chains, job dependencies).
    The script (main) and ``so3lr many`` run this."""
    from ase.io import read
    structures = [s for path in paths for s in read(path, ":")]
    if limit is not None:
        structures = structures[:limit]
    rows = run_many(structures, out, **kwargs)
    if any("error" in r for r in rows):
        sys.exit(1)
    return rows


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(prog="python -m so3lr.flash.many", description=__doc__.split("\n\n")[0])
    p.add_argument("inputs", nargs="+", help="structure files (ASE-readable, every frame)")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--cores-per-worker", default="auto", help="an integer, or auto (auto_cores_per_worker)")
    p.add_argument("--smt", action="store_true", help="a worker on each CPU (two a core)")
    p.add_argument("--optimizer", default=OPT["optimizer"])
    p.add_argument("--fmax", type=float, default=OPT["fmax"])
    p.add_argument("--opt-steps", type=int, default=OPT["steps"])
    p.add_argument("--md-steps", type=int, default=MD["steps"])
    p.add_argument("--dt", type=float, default=MD["dt"])
    p.add_argument("--temperature", type=float, default=MD["temperature"])
    p.add_argument("--friction", type=float, default=MD["friction"], help="1/fs; 0: velocity Verlet")
    p.add_argument("--traj-every", type=int, default=MD["traj_every"])
    p.add_argument("--seed", type=int, default=MD["seed"])
    p.add_argument("--precision", default="mixed", choices=["mixed", "float32", "float64"])
    p.add_argument("--lr-cutoff", type=float, default=100.0)
    p.add_argument("--compile-cache", default="auto", help="directory, auto (node-local) or none")
    p.add_argument("--limit", type=int, default=None, help="the first this many structures only")
    p.add_argument("--wait-all", action="store_true", help="start the work once every worker has started (timings)")
    p.add_argument("--no-hoist-constants", action="store_true", help="the engine's arrays as constants of its programs")
    a = p.parse_args(argv)
    k = a.cores_per_worker if a.cores_per_worker == "auto" else int(a.cores_per_worker)
    run_files(a.inputs, a.out, limit=a.limit, model=a.model, cores_per_worker=k, workers=a.workers, smt=a.smt,
              opt=dict(optimizer=a.optimizer, fmax=a.fmax, steps=a.opt_steps),
              md=dict(steps=a.md_steps, dt=a.dt, temperature=a.temperature, friction=a.friction,
                      traj_every=a.traj_every, seed=a.seed),
              precision=a.precision, lr_cutoff=a.lr_cutoff,
              compile_cache=None if a.compile_cache == "none" else a.compile_cache, wait_all=a.wait_all,
              hoist_constants=not a.no_hoist_constants)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _worker(sys.argv[2], int(sys.argv[3]))
    else:
        main()
