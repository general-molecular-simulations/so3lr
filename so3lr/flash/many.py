"""Many structures on the CPU engine at once: each one optimised (ASE) and then run in MD, spread
over the node's cores as pinned worker processes of one core each (k cores each for large ones).

    from so3lr.flash.many import run_many
    rows = run_many(structures, "out", opt=dict(fmax=0.05, steps=500),
                    md=dict(steps=1000, dt=0.5, temperature=300.0, friction=0.01))

    python -m so3lr.flash.many molecules.extxyz --out out [--model so3lr-tauri-m]
        [--cores-per-worker auto|k] [--workers N] [--fmax 0.05] [--opt-steps 500]
        [--md-steps 1000] [--dt 0.5] [--temperature 300] [--friction 0.01] [--precision mixed]
        [--lr-cutoff 100] [--overwrite]
    so3lr many molecules.extxyz --out out [...]       # the same, from the so3lr command line

structures: ASE Atoms in free space (no cell, pbc False), their charge and multiplicity from
``atoms.info`` as for So3lrCalculator (default 0 and 1). Each one is optimised (LBFGS by default, to
fmax in eV/A) and then run in MD from the optimised structure (Langevin with friction in 1/fs, or
velocity Verlet with friction 0). Outputs: ``<out>/opt/<i>_<name>.extxyz`` (the optimised
structure, its energy and forces), ``<out>/md/<i>_<name>.extxyz`` (MD frames every traj_every steps
and the last one, with velocities), a line of ``<out>/results.jsonl`` per structure as it finishes
(energies, steps, timings), ``<out>/summary.json`` at the end (throughput: structures an hour, MD
steps a second) and ``<out>/logs/``, each worker's log. An earlier run's results there are only
replaced with overwrite. A structure that fails (its MD diverged, its worker died: another takes the
rest) is reported in results.jsonl and makes the command exit 1; so is one with constraints (fixed
atoms) or masses of its own, which many does not run.

Workers: by default one per physical core, each pinned to its core and running one single-threaded
engine; the cores are dealt out round-robin over the sockets and their L3 caches. Why: a small
molecule's call takes ~2 ms on one core (SPICE molecules of 40-50 atoms, so3lr-tauri-m float32
with float64 positions) and a team of 3 threads makes it only ~1.5x faster, so independent
single-core engines give ~10x the throughput of one engine taking the structures one after
another on all the cores, although a call takes ~2x as long with every core busy as alone (shared
L3 and memory bandwidth). ``cores_per_worker`` k > 1 gives each worker k cores (one engine with a
k-thread team): it only pays where there are fewer structures than cores, which is when "auto"
(default) does it (auto_cores_per_worker). For large molecules (thousands of atoms) the MD steps a
second per core stay within ~10% from one core a worker to four, and fall beyond that. ``smt``: a
worker on each hardware thread (two a core; slower than one a core where measured).

Each worker is started once (a new Python, JAX and the model: a few seconds; much longer when
hundreds start at once from a networked file system) and asks the parent for one structure at a
time. Its CPUs are set before it starts (taskset where there is one, else at its first line, from
``$SO3LR_MANY_CPUS``: before numpy's or JAX's threads exist); its threads, malloc, JAX flags and
caches come from its environment (_worker_env).

Fixed costs a structure (one core, so3lr-tauri-m float32, ~40 atoms): building an engine ~2 s for
a number of distinct elements this process has not built for, else ~0.15 s (shape); its first call
~0.35 s of compiling (~0.1 s with hoist_constants: _worker_env). So an engine is kept and used
again for the same atoms in the same order, charge and multiplicity (conformers); TaskQueue gives a
worker the structures that need no new engine or build first; and the persistent compilation cache
lets a worker load what another has compiled. Padding molecules to shared sizes would not be exact:
the charge equilibration spreads the total charge over all atoms and the charge and spin embedding
weights each element by its count, so ghost atoms change both.
"""
from __future__ import annotations

# no numpy, jax or so3lr.flash.cpu at module level: a worker sets its CPUs (_pin) before any
# library starts threads, and imports them after
import contextlib
import gc
import glob
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict, defaultdict
from itertools import zip_longest

OPT = dict(optimizer="LBFGS", fmax=0.05, steps=500)
MD = dict(steps=1000, dt=0.5, temperature=300.0, friction=0.01, traj_every=10, seed=0)
ENGINES_KEPT = 4            # engines a worker keeps for reuse (structures of fewer than LARGE_ATOMS atoms)
LARGE_ATOMS = 1000          # from here each structure has an engine of its own, and a worker keeps one only
RUNAWAY = 2e4               # K: MD hotter than this (and than 30 times its temperature) has diverged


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
        if key in cores:
            cores[key]["cpus"].append(c)
        else:
            l3 = _read(f"{base}/cache/index3/shared_cpu_list") or _read(f"{base}/cache/index2/shared_cpu_list")
            cores[key] = dict(cpu=c, cpus=[c], socket=key[0], core=key[1], l3=l3 or f"s{key[0]}c{key[1]}")
    return [cores[k] for k in sorted(cores)]


def _chunks(cpus, k):
    """cpus in groups of k, and what is left over."""
    full = len(cpus) // k * k
    return [cpus[i:i + k] for i in range(0, full, k)], cpus[full:]


def _in_turn(lists):
    """One item of each list, then the next of each, ... (a list that runs out drops out)."""
    return [g for turn in zip_longest(*lists) for g in turn if g is not None]


def worker_cpus(cores_per_worker=1, workers=None, smt=False, cores=None):
    """The CPU sets of the workers: groups of ``cores_per_worker`` physical cores (one CPU each,
    the core's first) within a last-level cache domain where they fit, else within a socket (a
    socket's leftover cores idle), or across the sockets where k is larger than any socket; the
    groups ordered round-robin over the sockets and their cache domains, so that fewer workers than
    groups spread over them. smt (one core a worker): a worker on each CPU of each core instead.
    workers: at most this many (default: all the groups)."""
    k = max(1, int(cores_per_worker))
    cores = physical_cores() if cores is None else cores
    groups = defaultdict(lambda: defaultdict(list))         # [socket][cache domain]: its groups
    if smt and k == 1:
        for core in cores:
            groups[core["socket"]][core["l3"]] += [[c] for c in core["cpus"]]
    else:
        by_socket = defaultdict(lambda: defaultdict(list))
        for core in cores:
            by_socket[core["socket"]][core["l3"]].append(core["cpu"])
        spare = []
        for s, doms in sorted(by_socket.items()):
            rest = []
            for dom, cpus in doms.items():
                groups[s][dom], left = _chunks(cpus, k)
                rest += left
            groups[s]["rest"], left = _chunks(rest, k)
            spare += left
        if len(spare) == len(cores):        # k larger than any socket: across the sockets (one engine on all cores)
            groups[-1]["rest"], _ = _chunks(spare, k)
    order = _in_turn([_in_turn([doms[d] for d in sorted(doms)]) for _, doms in sorted(groups.items())])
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
    tables' ~63 small XLA programs, 1.4-2.7 s on one core; 0.15 s where this process has built an
    engine with as many elements, whatever its atoms)."""
    return len(set(int(z) for z in numbers))


class TaskQueue:
    """The structures not yet given out, largest first; next(comp, shp, busy) prefers one of the
    asking worker's last composition (its engine is kept), then of its last element count (its
    build compiles nothing), then the largest left whose composition no other worker is on (busy:
    those compositions), then the largest left."""

    def __init__(self, items):
        """items: (index, composition key, shape key, atoms)."""
        self._key, self._left = {}, {}                  # dicts as ordered sets: every one largest first
        self._comp, self._shape = defaultdict(dict), defaultdict(dict)
        for i, comp, shp, _ in sorted(items, key=lambda t: (-t[3], t[0])):
            self._key[i] = comp, shp
            self._left[i] = self._comp[comp][i] = self._shape[shp][i] = True

    def __len__(self):
        return len(self._left)

    def next(self, comp=None, shp=None, busy=()):
        """The next structure's index for a worker whose last was of composition comp and shape
        shp (None: no preference), other workers being on the compositions busy; None when all are
        given out."""
        for group, avoid in ((self._comp.get(comp, ()), ()), (self._shape.get(shp, ()), busy),
                             (self._left, busy), (self._left, ())):
            for i in group:
                c, s = self._key[i]
                if c not in avoid:
                    del self._left[i], self._comp[c][i], self._shape[s][i]
                    return i
        return None


# ---- one structure ----------------------------------------------------------------------
def _info(atoms):
    """atoms.info's plain values (numbers, strings, bools; numpy scalars as Python's: ASE's extxyz
    reader gives numpy ones, e.g. charge as numpy.int64), the charge as a float and the multiplicity
    as an int (structure_info's reading; default 0 and 1). ValueError for a structure many would run
    as another one: a charge or multiplicity that is no integer, what the workers are not given
    (constraints, masses of its own), positions that are not finite."""
    import numpy as np
    from ase.data import atomic_masses
    from so3lr.structure_info import recorded_charge_and_unpaired
    charge, unpaired = recorded_charge_and_unpaired(atoms)
    for key, value in (("charge", charge), ("multiplicity", unpaired)):
        if value is None and atoms.info.get(key) is not None:
            raise ValueError(f"its {key} ({atoms.info[key]!r}) is not one: an integer is needed")
    if atoms.constraints:
        raise ValueError("it has constraints (fixed atoms), and so3lr many moves every atom")
    if atoms.has("masses") and not np.allclose(atoms.get_masses(), atomic_masses[atoms.numbers], rtol=1e-3):
        raise ValueError("it has masses of its own, and so3lr many runs with the standard ones")
    if not np.isfinite(atoms.positions).all():
        raise ValueError("its positions are not all finite")
    out = {}
    for k, v in atoms.info.items():
        if hasattr(v, "item") and getattr(v, "ndim", 1) == 0:
            v = v.item()
        if isinstance(v, (int, float, str, bool)):
            out[k] = v
    out["charge"], out["multiplicity"] = float(charge or 0), (unpaired or 0) + 1
    return out


def _settings(opt, md, lr_cutoff):
    """opt and md with their defaults (OPT, MD); ValueError for values no run can use."""
    opt, md = {**OPT, **(opt or {})}, {**MD, **(md or {})}
    unknown = sorted((set(opt) - set(OPT)) | (set(md) - set(MD)))
    if unknown:
        raise ValueError(f"so3lr many: unknown opt or md settings {', '.join(unknown)}")
    for name, value in (("fmax", opt["fmax"]), ("dt", md["dt"]), ("lr_cutoff", lr_cutoff)):
        if not 0 < value < math.inf:
            raise ValueError(f"so3lr many: {name} must be positive and finite (received {value!r})")
    for name, value in (("opt steps", opt["steps"]), ("md steps", md["steps"]), ("temperature", md["temperature"]),
                        ("friction", md["friction"]), ("seed", md["seed"])):
        if not 0 <= value < math.inf:
            raise ValueError(f"so3lr many: {name} must be finite and not negative (received {value!r})")
    return opt, md


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", str(name))[:80] or "structure"


class _Counted:
    """An engine's energy_forces, the calls counted and timed; RuntimeError for positions (which the
    kernels would index their cells and tables with), an energy or forces that are not finite."""

    def __init__(self, engine):
        self.engine, self.calls, self.seconds = engine, 0, 0.0

    def energy_forces(self, x):
        import numpy as np
        if not np.isfinite(x).all():
            raise RuntimeError(f"the positions are not finite after {self.calls} force calls")
        t = time.perf_counter()
        e, f = self.engine.energy_forces(x)
        self.seconds += time.perf_counter() - t
        self.calls += 1
        if not (np.isfinite(e) and np.isfinite(f).all()):
            raise RuntimeError(f"the energy or forces are not finite at force call {self.calls}")
        return e, f


def CpuCalculator(engine):
    """A thin ASE calculator (energy, forces) on a CpuSO3LR engine. (The class is made here: no ASE
    import at module level.)"""
    from ase.calculators.calculator import Calculator, all_changes

    class _CpuCalculator(Calculator):
        implemented_properties = ["energy", "free_energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            e, f = engine.energy_forces(self.atoms.positions)
            self.results = dict(energy=e, free_energy=e, forces=f)
    return _CpuCalculator()


def _optimizer(name):
    """ASE's optimizer class of this name. LBFGS by default: with its memory (100) it takes BFGS's
    steps (12 SPICE molecules of 40-48 atoms to fmax 0.05: the same 45-200 on 10, 3 more on 2)
    without BFGS's dense 3N x 3N eigh a step (ASE's overhead 0.7-1.0 ms a step against 1.3-1.8 ms, the
    engine's call 1.9-2.7 ms); FIRE took more steps on 7 of the 12 and stopped higher."""
    from ase import optimize
    from ase.optimize.optimize import Optimizer
    names = [n for n in optimize.__all__ if issubclass(getattr(optimize, n), Optimizer)]
    if name not in names:           # ase.optimize also holds modules named like them (fire, lbfgs)
        raise ValueError(f"so3lr many: optimizer must be one of ASE's {', '.join(names)} (received {name!r})")
    return getattr(optimize, name)


def optimize(atoms, engine, *, optimizer="LBFGS", fmax=0.05, steps=500):
    """ASE's optimizer on atoms (changed in place) with the engine's forces, to fmax (eV/A) or
    steps; a dict of what it did."""
    import numpy as np
    engine = _Counted(engine)
    atoms.calc = CpuCalculator(engine)
    name = optimizer or OPT["optimizer"]
    t = time.perf_counter()
    e0 = atoms.get_potential_energy()
    opt = _optimizer(name)(atoms, logfile=None)
    if steps > 0:
        opt.run(fmax=fmax, steps=steps)
    wall = time.perf_counter() - t
    f = atoms.get_forces()
    fm = float(np.sqrt((f * f).sum(1)).max())
    return dict(optimizer=name, steps=int(opt.nsteps), converged=bool(fm < fmax), fmax=fm, energy_start=float(e0),
                energy=float(atoms.get_potential_energy()), time=wall, calls=engine.calls, call_time=engine.seconds)


def run_md(atoms, engine, *, steps=1000, dt=0.5, temperature=300.0, friction=0.01, traj_every=10, seed=0,
           path=None):
    """MD from atoms' positions: velocity Verlet (friction 0) or Langevin (BAOAB, friction in 1/fs),
    dt in fs, velocities drawn at temperature (K; no net momentum). Frames every traj_every steps
    and the last one appended to path (extxyz, with velocities and the charge and multiplicity of
    atoms.info). A dict of what it did, and the last frame (Atoms); RuntimeError where it diverges
    (RUNAWAY)."""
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
    dof = 3 * n if gamma > 0 else max(3 * n - 3, 1)     # Langevin thermalises the centre of mass too
    limit = max(RUNAWAY, 30 * temperature)
    state = {k: atoms.info[k] for k in ("charge", "multiplicity") if k in atoms.info}
    fh = open(path, "w") if path else None

    def kinetic():
        return 0.5 * float((m * v * v).sum())

    def kelvin(ek):
        return 2 * ek / (dof * units.kB)

    def frame(step):
        a = Atoms(numbers=atoms.numbers, positions=x, info=dict(state, step=step, time_fs=step * dt,
                                                                kinetic_energy=ek, temperature=kelvin(ek)))
        a.set_velocities(v)
        a.calc = SinglePointCalculator(a, energy=e, forces=f)
        if fh is not None:
            write(fh, a, format="extxyz")
            fh.flush()
        return a

    t = time.perf_counter()
    engine = _Counted(engine)
    e, f = engine.energy_forces(x)
    ek = kinetic()
    e_first, etot0 = e, e + ek
    last, temps = frame(0), []
    for step in range(1, steps + 1):
        v += (0.5 * h) * f / m
        if gamma > 0:
            x += (0.5 * h) * v
            v = c1 * v + c2 * rng.standard_normal(x.shape)
            x += (0.5 * h) * v
        else:
            x += h * v
        e, f = engine.energy_forces(x)
        v += (0.5 * h) * f / m
        ek = kinetic()
        temps.append(kelvin(ek))
        if not temps[-1] < limit:
            raise RuntimeError(f"the MD diverged: {temps[-1]:.3g} K at step {step} (target {temperature:g} K). "
                               f"Check the timestep ({dt:g} fs) and the starting structure")
        if step % max(int(traj_every), 1) == 0 or step == steps:
            last = frame(step)
    wall = time.perf_counter() - t
    if fh is not None:
        fh.close()
    return dict(steps=int(steps), dt=dt, temperature=temperature, friction=friction, time=wall,
                step_time=wall / max(steps, 1), calls=engine.calls, call_time=engine.seconds, energy_first=float(e_first),
                energy_last=float(e), total_energy_drift=float(e + ek - etot0),
                temperature_mean=float(np.mean(temps)) if temps else None), last


class Engines:
    """CpuSO3LR engines of one process, by composition (the last ENGINES_KEPT kept; from
    LARGE_ATOMS atoms none is used again), on one model's parameters (loaded once)."""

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
        """(engine, built): the kept engine of this composition, else a new one (built True). A
        structure's last bits must not depend on what the worker had before it, and an engine's atom
        order (positions=) changes them: so the space-filling order, which pays in large structures
        only, goes with an engine for that structure alone."""
        from so3lr.flash.cpu import CpuSO3LR
        key = composition(numbers, charge, multiplicity)
        large = len(numbers) >= LARGE_ATOMS
        if key in self.kept and not large:
            self.kept.move_to_end(key)
            return self.kept[key], False
        keep = 1 if large else ENGINES_KEPT
        if len(self.kept) >= keep:
            while len(self.kept) >= keep:
                self.kept.popitem(last=False)
            gc.collect()        # a CpuSO3LR sits in reference cycles: its arrays freed before the next one's
        eng = CpuSO3LR(self.params, self.statics, list(numbers), None, total_charge=float(charge),
                       total_spin=float(multiplicity - 1), kernels=self.kernels,
                       positions=positions if large else None)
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
    info = _info(atoms)
    charge, mult = info["charge"], info["multiplicity"]
    a = atoms.copy()
    a.info.update(info)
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
    $SO3LR_SHARE_TABLES), as a tempfile.TemporaryDirectory (removed at exit at the latest); None
    where there is no /dev/shm or $SO3LR_SHARE_TABLES=0. With every core busy, each worker's own
    radial tables (~8 MB a layer at T-M's width) evict the others' from a shared L3."""
    if os.environ.get("SO3LR_SHARE_TABLES", "") == "0" or not os.path.isdir("/dev/shm"):
        return None
    try:
        return tempfile.TemporaryDirectory(prefix=f"so3lr_tab_{os.getpid()}_", dir="/dev/shm",
                                           ignore_cleanup_errors=True)
    except OSError:
        return None


@contextlib.contextmanager
def _owned(procs, share):
    """The workers' shared tables' directory (None without share); at the end, also by an error, Ctrl-C
    or a scheduler's SIGTERM, it is removed and the workers in procs still running are stopped."""
    from so3lr.cli.terminal import termination_signals
    with termination_signals():
        tables = None
        try:
            tables = _share_dir() if share else None
            yield tables and tables.name
        finally:
            for p in procs.values():
                if p.poll() is None:
                    p.kill()
                p.wait()
            if tables:
                tables.cleanup()


def _clear(out, overwrite):
    """Removes an earlier run's files from out; FileExistsError where there is one and not overwrite."""
    rows = os.path.join(out, "results.jsonl")
    if not os.path.exists(rows):
        return
    if not overwrite:
        raise FileExistsError(f"Results already exist: {rows}. Refusing to overwrite. Pass --overwrite to replace "
                              f"them, or choose a different --out.")
    number = "[0-9]" * 5 + "*_*.extxyz"
    for name in ("results.jsonl", "summary.json", os.path.join("opt", number), os.path.join("md", number),
                 os.path.join("logs", "worker_*.log")):
        for path in glob.glob(os.path.join(glob.escape(out), name)):
            os.remove(path)


def _worker_env(k, cpus, compile_cache, hoist_constants=True, share=None):
    """A worker's environment: its threads, malloc, JAX's platform, flags and caches; share: the
    directory of the read-only tables its kernels share with the other workers (_share_dir)."""
    e = dict(os.environ)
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
            e["XLA_FLAGS"] = (flags + " --xla_cpu_multi_thread_eigen=false").strip()
    if compile_cache:
        e["SO3LR_CPU_COMPILE_CACHE"] = compile_cache
    else:
        e.pop("SO3LR_CPU_COMPILE_CACHE", None)
    if hoist_constants:
        # the engine's arrays (parameters, tables) as arguments of its compiled programs instead of
        # constants in them (JAX's simplified constants, every non-scalar one): the first call
        # compiles in 0.12 s instead of 0.34, and the persistent cache's entries are small (six
        # molecules' 692 KB against 139 MB) and shared by molecules of the same atoms, element count
        # and rows. The same bits, a call ~1% slower: the 0.2 s saved a structure is ~2k-10k calls'
        # 1%, so hoist_constants=False for longer runs. JAX's transition flag (docs.jax.dev
        # internals/constants), set for these processes only.
        e["JAX_USE_SIMPLIFIED_JAXPR_CONSTANTS"] = "true"
        e["JAX_EMBEDDED_CONSTANTS_MAX_BYTES"] = "0"
    return e


def default_compile_cache():
    """A node-local directory for JAX's persistent compilation cache ($SO3LR_CPU_COMPILE_CACHE if set)."""
    return os.environ.get("SO3LR_CPU_COMPILE_CACHE") or os.path.join(
        tempfile.gettempdir(), f"so3lr_many_{os.getuid()}", "jax_cache")


def run_many(structures, out, *, model=None, opt=None, md=None, cores_per_worker="auto", workers=None, smt=False,
             precision="mixed", lr_cutoff=100.0, dispersion_damping=2.0, kernels="cpp", compile_cache="auto",
             hoist_constants=True, wait_all=False, overwrite=False, log=print):
    """Optimise and then run MD on each of ``structures`` (ASE Atoms, free space), spread over
    worker processes of ``cores_per_worker`` cores each (auto: auto_cores_per_worker, one unless
    there are fewer structures than cores; ``worker_cpus``: all of this process's cores by default;
    smt: two workers a core); results under ``out`` (module docstring). opt: optimizer (an
    ase.optimize name, default LBFGS: _optimizer), fmax (eV/A), steps; md: steps, dt (fs),
    temperature (K), friction (1/fs; 0: velocity Verlet), traj_every, seed (+ the structure's
    index); values no run can use, a model the engine does not implement and, without overwrite, a
    folder out with an earlier run's results raise before any worker starts. precision: mixed
    (float32 model, float64 positions and sums), float32 or float64; lr_cutoff: the long range's in A
    (100: so3lr's gas-phase default); compile_cache: JAX's persistent cache directory (auto:
    default_compile_cache(); None: off); hoist_constants: the workers' compiled programs take the
    engine's arrays as arguments (_worker_env); wait_all: no structure given out before every worker
    has started (for timings: all of them then run at once). Returns the result dicts in the
    structures' order (failed ones: {index, error})."""
    structures = list(structures)
    for i, a in enumerate(structures):
        if a.pbc.any():
            raise ValueError(f"run_many: structure {i} is periodic (free space only: atoms.pbc False)")
    from so3lr.flash.check import model_problem
    from so3lr.md_settings_validation import canonical_precision
    opt, md = _settings(opt, md, lr_cutoff)
    _optimizer(opt["optimizer"] or OPT["optimizer"])
    precision = canonical_precision(precision)
    problem = model_problem(model)
    if problem:
        raise ValueError(f"so3lr many: the CPU engine cannot run this model: {problem}")
    if cores_per_worker == "auto":
        cores_per_worker = auto_cores_per_worker([len(a) for a in structures], len(physical_cores()), workers)
    groups = worker_cpus(cores_per_worker, workers, smt)
    if not groups:
        raise ValueError("run_many: no CPUs for the workers")
    k = max(1, int(cores_per_worker))
    cache = default_compile_cache() if compile_cache == "auto" else compile_cache
    _clear(out, overwrite)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    settings = dict(model=model, precision=precision, lr_cutoff=float(lr_cutoff),
                    dispersion_damping=float(dispersion_damping), kernels=kernels, out=os.path.abspath(out),
                    opt=opt, md=md)
    results, ready = {}, {}
    jsonl = open(os.path.join(out, "results.jsonl"), "w")

    def record(i, r):
        results[i] = r
        jsonl.write(json.dumps(r) + "\n")
        jsonl.flush()

    tasks = {}                              # per structure to run: its info, and the queue's keys
    for i, a in enumerate(structures):
        try:
            info = _info(a)
        except ValueError as exc:
            record(i, dict(index=i, error=f"structure {i} is not run: {exc}"))
            log(f"many: {results[i]['error']}")
            continue
        tasks[i] = info, composition(a.numbers, info["charge"], info["multiplicity"]), shape(a.numbers)
    queue = TaskQueue([(i, comp, shp, len(structures[i])) for i, (_, comp, shp) in tasks.items()])
    groups = groups[:len(tasks)]
    taskset = shutil.which("taskset")
    from multiprocessing.connection import Connection, wait
    t0 = time.perf_counter()
    procs, conns, state, live, waiting = {}, {}, {}, set(), []

    def send(c, msg):
        try:
            c.send(msg)
        except OSError:                     # the worker has died: wait(live) says so next
            pass

    def start(wid, share):
        """Worker wid on its CPUs (groups): the first one, or a new one after it has died."""
        a, b = socket.socketpair()
        cmd = [sys.executable, "-m", "so3lr.flash.many", "--worker", str(b.fileno()), str(wid)]
        if taskset:
            cmd = [taskset, "-c", ",".join(str(c) for c in groups[wid])] + cmd
        with open(os.path.join(out, "logs", f"worker_{wid:03d}.log"), "a" if wid in procs else "w") as logf:
            procs[wid] = subprocess.Popen(cmd, env=_worker_env(k, groups[wid], cache, hoist_constants, share),
                                          stdout=logf, stderr=subprocess.STDOUT, pass_fds=(b.fileno(),), close_fds=True)
        b.close()
        c = Connection(a.detach())
        conns[c] = wid
        state[wid] = dict(task=None, comp=None, shape=None, started=time.perf_counter())
        live.add(c)
        send(c, settings)

    def give(c):
        """The next structure to the worker at c, or its stop."""
        wid = conns[c]
        st = state[wid]
        busy = {other["comp"] for w, other in state.items() if w != wid and other["task"] is not None}
        i = queue.next(st["comp"], st["shape"], busy)
        if i is None:
            send(c, ("stop",))
            st["task"] = None
            live.discard(c)
            return
        a, (info, comp, shp) = structures[i], tasks[i]
        st.update(task=i, comp=comp, shape=shp, t=time.perf_counter() - t0)
        send(c, ("task", i, dict(numbers=[int(z) for z in a.numbers], positions=a.positions.tolist(), info=info)))

    with _owned(procs, share=len(groups) > 1) as share:
        for wid in range(len(groups)):
            start(wid, share)
        while live:
            for c in wait(live):
                wid = conns[c]
                try:
                    msg = c.recv()
                except (EOFError, OSError):
                    live.discard(c)
                    if c in waiting:
                        waiting.remove(c)
                    ready.pop(wid, None)
                    i = state[wid]["task"]
                    code = procs[wid].wait()
                    log(f"many: worker {wid} exited ({code})")
                    if i is not None:       # not tried again; the others go to a new worker
                        record(i, dict(index=i, worker=wid, error=f"worker {wid} exited ({code}): see logs/"))
                        if len(queue):
                            start(wid, share)
                else:
                    if msg[0] == "ready":
                        ready[wid] = dict(msg[2], at=time.perf_counter() - state[wid]["started"])
                        waiting.append(c)
                    else:
                        kind, i, r = msg
                        r.update(t_given=state[wid]["t"], t_done=time.perf_counter() - t0)
                        record(i, r)
                        if kind == "fail":
                            log(f"many: structure {i} failed on worker {wid}:\n{r['error']}")
                        give(c)
                if not wait_all or len(ready) >= len(live):     # wait_all: every worker alive has started
                    for w in waiting:
                        give(w)
                    waiting.clear()
        while (i := queue.next()) is not None:
            record(i, dict(index=i, error="not run: every worker exited at its start: see logs/"))
        for p in procs.values():
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(timeout=60)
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
    return [results[i] for i in range(len(structures))]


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
    p.add_argument("--overwrite", action="store_true", help="replace an earlier run's results in --out")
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
              hoist_constants=not a.no_hoist_constants, overwrite=a.overwrite)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _worker(sys.argv[2], int(sys.argv[3]))
    else:
        main()
