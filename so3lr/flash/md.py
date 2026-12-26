"""SO3LR-Flash in ``so3lr nve|nvt|nvt-langevin|npt`` and ``so3lr opt``: jax-md dynamics and
FIRE with the flash engine.

``so3lr_md.run`` runs the flash engine whenever it computes what the settings ask for
(``check.flash_problem`` is None: an NVIDIA GPU or an AMD MI355X, a periodic orthorhombic
box or none (the gas phase), nve / nvt / nvt-langevin / isotropic or semi-isotropic npt, no
k-space other than PME, so3lr-tauri-s, -m, -l or the legacy so3lr), else the neighbour-list
potential of ``perform_md``; ``perform_min`` (``so3lr opt``) likewise runs ``perform_min_flash``.
``--engine flash`` or ``--engine standard`` forces one. ``--engine cpu`` runs the same loops on
the CPU engine (``CpuEngine``: ``so3lr.flash.cpu``'s C++ kernels, a step at a time as the staged
modes run; ``check.cpu_problem`` says where it cannot), as ``SinglePoints`` runs
``So3lrEngine(engine="cpu")``.

Same settings, units, log lines, trajectory and restart files as ``perform_md``; the
forces come from ``FlashSO3LR`` instead of the neighbour-list potential. NVE and NVT
integrate Cartesian positions (restart files are converted on load either way); NPT
integrates fractional ones, as ``perform_md`` does. With no box the positions are free (never
wrapped, as ``perform_md``'s) and the engine computes them in a box with room for the atoms
and the cutoffs, laid out again if they outgrow it. With ``precision: mixed`` the MD state is
float64 around a float32 model; trajectories are written in the model's precision.

A step's new positions (and NPT box) depend only on the previous step's force (and
strain derivative), so a step can run in two calls: the jax-md step with zero force
gives the positions, the engine evaluates there, and the step runs again with the
result. The staged memory modes (``engine.MODES``), whose force cannot be traced into a
jax-md step, run every step this way; the jitted ones run all ``md_steps`` steps in one
jitted loop (``_run_jitted_pe``), carrying the last step's potential energy for the log
and sorting atoms once per cycle.
NPT evaluates in the box the step reaches (``set_box``) and passes force and dE/d(strain)
through an energy whose gradients they are (``_surrogate``). In jitted modes NPT likewise
runs all ``md_steps`` steps in one jitted loop, falling back to two-call steps if a table
overflows or the box moves outside the cell grid's margin, and syncs ``set_box`` at the
end of each cycle (every step runs in two calls when staged). Semi-isotropic NPT
(``npt_coupling: semi-isotropic``, jax-md's flexible cell with x and y coupled, z on its
own) takes the engine's per-axis dE/d(strain_aa) the same way.
"""
import gc
import logging
import os
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import jax_md
import numpy as np
from ase.io import read
from jax_md import units

from so3lr.md_settings_validation import _validate_md_output_write_policy, refuse_existing, relaxation_output
from so3lr.cli.so3lr_md import (
    MAX_OVERFLOW_RETRIES,
    RestartInNewEnsembleError,
    active_temperature_dof,
    atoms_to_jnp,
    cell_from_atoms_boundary_conditions,
    report_md_row,
    report_opt_step,
    handle_units,
    init_hdf5_store,
    load_atom_masks,
    load_state,
    nose_hoover_invariant,
    npt_nose_hoover_for,
    npt_start_motion,
    remove_kspace_net_force,
    remove_restart_com_momentum,
    remove_restart_com_motion,
    restart_removes_com_motion,
    run_dtypes,
    save_restart_checkpoints,
    setup_run,
    setup_logger,
    sync_thermostat_to_mobile,
    validate_and_log_input,
    validate_npt_restart_coupling,
    validate_orthorhombic_restart_box,
    warn_legacy_kspace,
    write_to_extxyz,
    write_to_hdf5,
)
from so3lr.cli.so3lr_pysages_interface import (
    check_enhanced_sampling, check_pysages_restart_ensemble, create_pysages_interface_fns, cv_log_size,
    discard_cv_rows, get_pysages_method, load_pysages_restart, reset_pysages_runner, run_pysages_cycle,
    update_so3lr_after_pysages, warn_restart_method_mismatch)
from so3lr.md_settings_validation import (
    normalize_mc_energy_kernels, normalize_npt_coupling, normalize_respa_lr, normalize_verlet_skin,
    validate_md_counts)
from so3lr.mlff.nn.observable.dispersion_ref_data import (
    check_atomic_numbers_supported, supported_atomic_numbers_for_model)
from so3lr.hydrogen_mass import set_run_masses, write_hdf5_masses
from so3lr.pbc import box_to_diag

from . import constraints as C
from . import respa as R_int
from .check import (CpuBoxLimitError, NPT_BOX_MARGIN, cpu_problem, cpu_structure_problem, flash_problem, in_vacuum,
                    model_cutoff, structure_problem, vacuum_box, vacuum_size)
from .engine import (
    MODES, FlashSO3LR, SkinLayoutError, lr_scratch_bytes, mode_kib, pick_mode, pme_bytes,
    resolve_kernel_precision, spatial_order)
from .loader import load_params
from so3lr.cli.presentation import get_reporter

logger = logging.getLogger("SO3LR")


def _pme(settings):
    """(smearing, spacing) for electrostatics (PME/P3M) and for dispersion (PME), None where off."""
    from so3lr.mlff.utils import kspace_utils as K
    s = settings

    def get(key, default):
        return float(s.get(key) if s.get(key) is not None else default)
    el = ((get("kspace_smearing", K.DEFAULT_KSPACE_SMEARING), get("kspace_spacing", K.DEFAULT_KSPACE_SPACING))
          if s.get("kspace_electrostatics") in ("pme", "p3m") else None)
    disp = ((get("kspace_dispersion_smearing", K.DEFAULT_KSPACE_DISPERSION_SMEARING),
             get("kspace_dispersion_spacing", K.DEFAULT_KSPACE_DISPERSION_SPACING))
            if s.get("kspace_dispersion") == "pme" else None)
    return el, disp


def _pme_bspline(settings):
    """True where settings select 4-node cardinal cubic B-spline P3M electrostatics."""
    return settings.get("kspace_electrostatics") == "p3m"


def _engine_inputs(settings, dtype):
    """What both engines (FlashSO3LR, CpuSO3LR) take from settings: (params, statics) of the model
    in dtype's precision, and their keywords total_charge (what the charge embedding sees),
    equilibration_charge (what the charges sum to; each the total charge unless the settings
    override it), total_spin (the unpaired electrons) and PME/P3M's (smearing, spacing) for
    electrostatics and dispersion (None where off)."""
    precision = "float64" if dtype == jnp.float64 else "float32"
    params, statics = load_params(settings.get("model_path"), precision=precision,
                                  lr_cutoff=settings.get("lr_cutoff", 12.0),
                                  dispersion_damping=settings.get("dispersion_damping", 2.0))
    total_charge = float(settings.get("total_charge") or 0)
    embed, equil = settings.get("charge_embed_total_charge"), settings.get("charge_equilibration_total_charge")
    pme_el, pme_disp = _pme(settings)
    return params, statics, dict(total_charge=total_charge if embed is None else float(embed),
                                 total_spin=float(settings.get("num_unpaired_electrons") or 0),
                                 equilibration_charge=total_charge if equil is None else float(equil),
                                 pme_electrostatics=pme_el, pme_dispersion=pme_disp,
                                 pme_bspline=_pme_bspline(settings))


def _log_pme(label, pme, meshes, statics, bspline=False):
    """The engines' log of their PME/P3M meshes, and the legacy model's warning for k-space."""
    for what, p, mesh, bs in zip(("electrostatics", "dispersion"), pme, meshes, (bspline, False)):
        if p:
            tag = "P3M" if bs else "PME"
            logger.info(f"{label}: {tag} {what}, smearing {p[0]} A, mesh {tuple(mesh)}")
    if statics["legacy"] and pme[0]:
        warn_legacy_kspace("p3m" if bspline else "pme")


def build_engine(atoms, settings, dtype, box_margin=None, positions=None, kernel_precision=None):
    """FlashSO3LR for ``atoms`` with the model, charges, PME and memory mode of
    ``settings``; the cell grid laid out for a box ``box_margin`` smaller (default: NPT's
    margin in NPT, else none). Atoms in free space (``check.in_vacuum``): the engine's box
    laid out for them at ``positions`` (default the atoms'). Mass-weighted net-force removal
    with PME as ``remove_kspace_net_force(settings)`` says (MD and opt; SinglePoints turns
    it off: single points keep the model's forces). With ``engine: cpu`` the CPU engine
    (``CpuEngine``, staged; no cell grid, so no box_margin). ``kernel_precision``: fast or strict
    whatever the ensemble's default and the environment say (the Monte Carlo barostat's energy
    engine); None: those decide."""
    if _cpu(settings):
        return CpuEngine(atoms, settings, dtype, run_dtypes(settings)[1], positions=positions), True
    if box_margin is None:
        box_margin = NPT_BOX_MARGIN if settings.get("ensemble") == "npt" else 0.0
    from so3lr.model_registry import display_name
    reporter = get_reporter()
    reporter.update_info(model=display_name(settings.get("model_path") or None),
                         precision=settings.get("precision", "mixed"), engine='flash', atoms=len(atoms))
    reporter.phase('Loading', 'Loading the Flash force field')
    params, statics, inputs = _engine_inputs(settings, dtype)
    n = len(atoms)
    L = [float(v) for v in np.diag(np.asarray(atoms.cell[:]))]
    pme_el, pme_disp = inputs["pme_electrostatics"], inputs["pme_dispersion"]
    vacuum = in_vacuum(atoms)
    size = vacuum_size(np.asarray(atoms.get_positions() if positions is None else positions, np.float64)) \
        if vacuum else None
    # what the modes' KiB per atom leave out: PME's meshes, and in free space where the reach
    # takes every pair, the long range's scratch (a row of every atom per program)
    reserve = pme_bytes(L, (pme_el, pme_disp), jnp.dtype(dtype).itemsize)
    if vacuum and vacuum_box(size, float(statics["cutoff"]), float(statics["long_range_cutoff"]))[1] > size:
        reserve += lr_scratch_bytes(n, n)
    devices = int(settings.get("flash_devices") or 1)
    # several GPUs run the jitted fast mode (validate_options refuses another)
    mode = "fast" if devices > 1 else (settings.get("flash_mode") or "auto")
    kernels = settings.get("flash_kernels") or "auto"
    # Thermostatted MD (NVT, Langevin, NPT) defaults to fast kernels; NVE, opt, eval,
    # FlashCalculator, verify and tune-ewald default to strict. NPT with the Monte Carlo barostat
    # runs its MD steps on these and its volume moves' energies on a strict engine of their own
    # (perform_md_flash; mc_energy_kernels), as the fast kernels' energy carries ~0.1-0.3 kT of
    # noise between nearby configurations.
    default_prec = "fast" if settings.get("ensemble") in ("nvt", "nvt-langevin", "npt") else "strict"
    cuda_prec, _ = resolve_kernel_precision(kernel_precision, dtype, default=default_prec)
    picked = None
    if mode == "auto":
        from .cuda import pick_mode as cuda_mode, serves as cuda_serves
        # the CUDA kernels' fastest mode that fits, else the Pallas kernels' (theirs go
        # further); the CUDA kernels need no long-range scratch, and PME's meshes are not
        # alive at their peak (2 GiB left for what the engine allocates before it plans)
        free = max(_free_bytes() - (2 << 30), 0)
        picked, why = cuda_mode(n, free, params, statics, precision=cuda_prec) if kernels != "pallas" else (None, None)
        mode = picked or pick_mode(n, _free_bytes() - reserve, statics)
        if not picked and kernels == "auto":
            kernels = "pallas"           # not the CUDA kernels in a mode of theirs auto does not pick
            # as attach says it for a mode given: why this run is on the Pallas kernels (no nvcc,
            # an older or AMD GPU, tiles that do not fit, too little free memory)
            logger.info("Flash: CUDA kernels not used (%s); Pallas kernels", why)
        elif not picked and kernels == "cuda" and not cuda_serves(mode):
            # asked for, the kernels serve the leaner modes in chunks, but not those of the
            # attention in passes (why: their memory, or what they do not serve at all)
            raise RuntimeError(f"Flash: flash_kernels cuda: the CUDA kernels do not serve this run ({why}), and "
                               f"the memory mode it fits in, {mode}, is the Pallas kernels' own "
                               f"(flash_kernels auto or pallas)")

    def make(kw, staged, kernels):
        # the sides only: structure_problem takes a cell with off-diagonals up to 1e-9 as orthorhombic
        return FlashSO3LR(params, statics, atoms.get_atomic_numbers(), None if vacuum else np.diag(L), **inputs,
                          box_margin=box_margin, devices=devices,
                          size=size, **kw,
                          kernels=kernels, kernel_precision=kernel_precision,
                          _default_precision=default_prec, staged=staged,
                          remove_net_force=remove_kspace_net_force(settings),
                          masses=atoms.get_masses())
    kw, staged = MODES[mode][:2]
    reporter.phase('Compiling', 'Preparing the Flash engine')
    eng = make(kw, staged, kernels)
    if picked and eng.cuda_kernels is None:
        # the CUDA kernels declined after all (not built, or less free than the pick saw): the
        # Pallas kernels' mode for the memory free now
        del eng
        gc.collect()                     # the engine's programs hold it in a cycle
        mode = pick_mode(n, _free_bytes() - reserve, statics)
        kw, staged = MODES[mode][:2]
        eng = make(kw, staged, "pallas")
    kib = eng.cuda_kernels.kib if eng.cuda_kernels is not None else mode_kib(mode, statics)
    reporter.update_info(device_count=eng.P, kernels='CUDA' if eng.cuda_kernels is not None else 'Pallas')
    logger.info(f"Flash: {n} atoms, memory mode {mode} ({'staged' if staged else 'jitted'}), "
                f"kernel precision {eng.kernel_precision}, ~{kib:.1f} KiB/atom at peak")
    if vacuum:
        logger.info(f"Flash: {_free_space(eng)}")
    if eng.P > 1:
        logger.info(f"Flash: {eng.P} GPUs, {eng.nl} atoms' rows each")
        # each GPU holds every atom's arrays of the fast mode (the CUDA kernels planned their
        # own: the per-pair data kept, or a chunk of rows at a time)
        alone = pick_mode(n, _free_bytes() - reserve, statics) if eng.cuda_kernels is None else "fast"
        if alone != "fast":
            logger.warning(f"Flash: {n} atoms may not fit the fast mode each of the {eng.P} GPUs runs "
                           f"(one GPU would run {alone})")
    _log_pme("Flash", (pme_el, pme_disp), (eng.mesh_el, eng.mesh_disp), statics, inputs["pme_bspline"])
    return eng, staged


class CpuEngine:
    """The CPU engine (``so3lr.flash.cpu.CpuSO3LR``: C++/OpenMP kernels on the host) behind the
    calls perform_md_flash, relax_flash, perform_min_flash and SinglePoints make of a staged flash
    engine (``engine: cpu``; ``build_engine`` builds it): every MD or FIRE step runs as two small
    jitted calls around one force call from Python, so the integrators, thermostats, barostats,
    logs, trajectories and restart files are flash's (and perform_md's). Its forces are the
    model's with mass-weighted net-force removal under PME where ``remove_kspace_net_force`` says so, as on the other
    engines. The box is an argument of every call; under NPT the engine keeps its PME meshes
    while each side stays within NPT_BOX_MARGIN of the box they were made for, and outside that
    switches PME meshes in place (reusing CpuSO3LR, compiling once per distinct mesh)."""
    device_mesh = None              # (one host: replicated() leaves the MD state as it is)

    def __init__(self, atoms, settings, dtype, position_dtype, positions=None):
        from so3lr.model_registry import display_name
        reporter = get_reporter()
        reporter.update_info(model=display_name(settings.get("model_path") or None),
                             precision=settings.get("precision", "mixed"), engine="cpu", atoms=len(atoms),
                             device_count=1, kernels="C++")
        reporter.phase("Loading", "Loading the CPU engine")
        if jax.default_backend() != "cpu":
            raise RuntimeError(f"the CPU engine runs on JAX's CPU backend, and this process's default is "
                               f"{jax.default_backend()} (set JAX_PLATFORMS=cpu)")
        self.params, self.statics, self._kw = _engine_inputs(settings, dtype)
        self.numbers = atoms.get_atomic_numbers()
        self.vacuum = in_vacuum(atoms)
        self.rc = float(self.statics["cutoff"])
        if self.vacuum:
            self._kw.update(pme_electrostatics=None, pme_dispersion=None, pme_bspline=False)
        self.pme = (self._kw["pme_electrostatics"], self._kw["pme_dispersion"])
        self.net_free = remove_kspace_net_force(settings) and any(self.pme)
        self._kw.update(position_dtype=np.dtype(position_dtype), kernels="cpp", remove_net_force=self.net_free,
                        masses=atoms.get_masses())
        R = np.asarray(atoms.get_positions() if positions is None else positions, np.float64)
        L = None if self.vacuum else np.diag(np.asarray(atoms.cell[:], np.float64)).copy()
        from .cpu import CpuSO3LR
        self.cpu = CpuSO3LR(self.params, self.statics, self.numbers, L, positions=R, **self._kw)
        self.L0 = self.box = L
        self._seen_meshes = {self.cpu.meshes}
        self._evictions = 0
        self.builds = 1
        cpu = self.cpu
        logger.info(cpu.describe())
        from so3lr.flash.cpp import numa_interleave_nodes
        if numa_interleave_nodes():
            logger.info(f"CPU engine: memory interleaved over NUMA nodes {numa_interleave_nodes()} "
                        "(SO3LR_CPU_INTERLEAVE=0: first touch)")
        if self.vacuum:
            logger.info(f"CPU engine: no box, long-range partners within {cpu.rc_lr:g} A")
        _log_pme("CPU engine", self.pme, cpu.meshes, self.statics, self._kw["pme_bspline"])

    def _meshes(self, L):
        return self.cpu.meshes_for(L)

    def set_box(self, L, exact_mesh=False):
        """The box of sides L for the next calls (an NPT step; exact_mesh: its own PME meshes, as
        SinglePoints asks for): switches PME mesh shapes in place without rebuilding CpuSO3LR."""
        L = np.asarray(L, np.float64).reshape(-1)[:3].copy()
        if exact_mesh or np.abs(L / self.L0 - 1.0).max() > NPT_BOX_MARGIN:
            meshes = self.cpu.meshes_for(L)
            if self.cpu._evictions != self._evictions:
                self._seen_meshes = {self.cpu.meshes}
                self._evictions = self.cpu._evictions
            if meshes != self.cpu.meshes:
                logger.info(f"CPU engine: box {np.round(L, 3).tolist()} A, PME meshes {meshes}")
                self.cpu.set_meshes(meshes)
                if meshes not in self._seen_meshes:
                    self._seen_meshes.add(meshes)
                    self.builds += 1
            self.L0 = L
        self.box = L

    def energy_forces_staged(self, R):
        """(energy in eV, forces in eV/A) at positions R (A) in the current box."""
        return self.cpu.energy_forces(R, self.box, as_arrays=True)

    def energy_forces_strain_staged(self, R, diag=False):
        """(energy, forces, dE/d(strain)): box and positions scaled together, per axis with diag
        (shape [3], semi-isotropic NPT), else their sum (isotropic)."""
        e, F, w = self.cpu.energy_forces_strain(R, self.box, as_arrays=True)
        return e, F, w if diag else w.sum()

    energy_forces, energy_forces_strain = energy_forces_staged, energy_forces_strain_staged


def _cpu(settings):
    return settings.get("engine") == "cpu"


def _label(settings):
    return "CPU engine" if _cpu(settings) else "Flash"


def _named(settings, problem):
    return problem and f"{'cpu engine' if _cpu(settings) else 'flash'}: {problem}"


def _problem(settings, atoms, task="md"):
    """Why the engine settings ask for (flash, or the CPU engine) cannot run task on atoms."""
    return _named(settings, (cpu_problem if _cpu(settings) else flash_problem)(settings, atoms, task=task))


def _structure_problem(settings, atoms, rc):
    """Why the engine settings ask for cannot take this structure (SinglePoints: each new one)."""
    return _named(settings, (cpu_structure_problem if _cpu(settings) else structure_problem)(settings, atoms, rc))


def replicated(eng, tree):
    """tree on every device of a several-GPU engine (each runs the MD step on all atoms;
    the force call splits the atoms), as is on one."""
    if eng.device_mesh is None:
        return tree
    from jax.sharding import NamedSharding, PartitionSpec
    return jax.device_put(tree, NamedSharding(eng.device_mesh, PartitionSpec()))


def _free_space(eng):
    """The box and long-range reach free space is computed in, for the log."""
    return f"no box: computed in a {eng.L[0]:.1f} A box, long-range partners within {eng.reach:.1f} A"


def _start_box(atoms, vacuum, dtype):
    """perform_md's box: the sides of atoms' cell (the atoms wrapped into it), or [0] with
    no box."""
    if vacuum:
        return jnp.zeros((1,), dtype)
    atoms.wrap()
    return jnp.asarray(np.diag(np.asarray(atoms.cell[:])), dtype)


def _free_bytes():
    try:
        st = jax.local_devices()[0].memory_stats()
        return st.get("bytes_limit", 0) - st.get("bytes_in_use", 0)
    except Exception:
        return 80 * 2 ** 30


def _force_fn(eng):
    """Forces for jax-md, in the positions' dtype: ``F`` if passed (a step run in two
    calls), else the jitted engine with NaN on an overflow (a table, or free space's box),
    which ``_run_jitted`` catches and runs again a step at a time."""
    def force_fn(R, F=None, **kwargs):
        if F is None:
            _, F, over, _ = eng._energy_forces(R)
            F = jnp.where(over > 0, jnp.nan, F)
        return F.astype(R.dtype)
    return force_fn


def _surrogate(R, box=None, perturbation=1.0, F=None, W=None, E=None, **kwargs):
    """An energy with given value E and gradients: -F with respect to the positions, W
    with respect to the strain (perturbation = 1 + strain). jax-md's NPT step takes its
    force and dE/d(strain) from it, so they can come from the flash engine."""
    e = jnp.zeros((), R.dtype) if E is None else jnp.asarray(E, R.dtype)
    if F is not None:
        e = e - jnp.sum(F.astype(R.dtype) * (R - jax.lax.stop_gradient(R)))
    if W is not None:
        p = jnp.asarray(perturbation, R.dtype)
        if p.ndim == 2:
            # the flexible cell (semi-isotropic): W per axis, dE/d(strain_aa), and
            # perturbation = 1 + strain with its diagonal only (no W for a shear)
            W = jnp.asarray(W, R.dtype)
            if W.shape != (3,):
                raise ValueError(f"the flexible cell takes dE/d(strain) per axis, shape (3,), not {W.shape}")
            e = e + jnp.sum(W * (jnp.diagonal(p) - 1.0))
        else:
            e = e + jnp.asarray(W, R.dtype) * (p - 1.0)
    return e


def _traced(step):
    """``step`` without jax-md's @jit, for PySAGES' loop on the engine's force (``perform_md_flash``):
    jit caches the trace by function, so the jitted step would keep the force of the tables
    before a widen(); unwrapped, each new PySAGES loop traces the force again."""
    return getattr(step, "__wrapped__", step)


def _finite(state):
    return bool(jnp.isfinite(state.force).all() & jnp.isfinite(state.position).all())


def _acc_over(acc, over, inputs_ok):
    """Preserve the first non-zero overflow code from finite inputs (ignore later NaN steps)."""
    return jnp.where((acc == 0) & inputs_ok, jnp.asarray(over, jnp.int32), acc)


def _fallback_steps(eng, state, k, step_fn):
    """Replay k steps a step at a time via ``step_fn(state) -> (state', pe, ok)`` after a
    jitted loop overflows, logging the widened table sizes."""
    pe = None
    for _ in range(k):
        state, pe, ok = step_fn(state)
        if not ok:
            raise RuntimeError("Flash: non-finite positions or forces: the dynamics diverged. Check the "
                               "timestep, temperature and structure.")
    logger.info(f"Flash: a step overflowed; cycle repeated a step at a time (neighbour rows {eng.K}, "
                f"scratch {eng.maxh}{'; ' + _free_space(eng) if eng.vacuum else ''})")
    return state, pe


def _run_jitted(eng, make, state, k, predict, finish=None):
    """k steps of make()'s integrator (jax-md's (init, apply) on the engine as it is, or a
    single-step callable ``s -> s'`` when ``finish`` is None) in one jitted loop. jax-md jits
    its steps (FIRE through its NVE step), and a jitted step keeps the engine's programs of
    its first trace, so the integrator is made again after the engine is rebuilt (which
    empties eng.loops). If a step overflowed (its force is NaN, and so are the positions of
    any step after it), the cycle runs again a step at a time: in two calls (predict, finish:
    _two_call_step), or via ``predict(state) -> (state', ok)`` when ``finish`` is None, where
    the engine widens its tables or lays out its box again (NPT / free space) at the step
    that needs it."""
    if (make, k) not in eng.loops:
        made = make()
        step = made[1] if isinstance(made, tuple) else made
        eng.loops[make, k] = jax.jit(lambda s: jax.lax.fori_loop(0, k, lambda i, x: step(x), s))
    new = eng.loops[make, k](state)
    if _finite(new):
        return new

    def step_one(st):
        if finish is None:
            st_next, ok = predict(st)
            return st_next, None, ok
        R = predict(st)
        F = eng.energy_forces(R)[1]
        ok = bool(jnp.isfinite(R).all()) and bool(jnp.isfinite(F).all())
        return (finish(st, F) if ok else st), None, ok

    return _fallback_steps(eng, state, k, step_one)[0]


def _run_jitted_carry(eng, key, make_step, carry, k, fallback, pos_box=None):
    """Run ``k`` iterations of ``make_step()`` over ``(state, pe, aux, over)`` in one jitted
    ``lax.fori_loop``. When ``aux`` is ``None`` and ``eng.sort_atoms`` is enabled without slab
    halos, ``aux`` is initialized once per cycle to ``spatial_order(R0, L0)``. If ``over != 0``
    or state/energy is non-finite, calls ``fallback(carry, over_code)``."""
    if (key, k) not in eng.loops:
        step = make_step()
        use_perm = (carry[2] is None) and getattr(eng, "sort_atoms", False) and not getattr(eng, "halo_H", 0)

        def loop_fn(c):
            if use_perm:
                R0, L0 = (c[0].position, eng.box) if pos_box is None else pos_box(c[0])
                c = (c[0], c[1], spatial_order(R0, L0.astype(R0.dtype)), c[3])
            return jax.lax.fori_loop(0, k, lambda _, x: step(x), c)
        eng.loops[key, k] = jax.jit(loop_fn)
    new_carry = eng.loops[key, k](carry)
    over_code = int(new_carry[3])
    if over_code == 0 and _finite(new_carry[0]) and bool(jnp.isfinite(new_carry[1])):
        return new_carry
    return fallback(carry, over_code)


def _run_jitted_pe(eng, make_pe, state, k, step_fallback, pos_box=None):
    """Run all k MD steps in one jitted lax.fori_loop carrying (state, pe) — eliminating the
    host-device round-trip on step k and re-sorting along a Morton curve only once per cycle
    instead of every step. Falls back to ``step_fallback(state) -> (state', pe, ok)`` on overflow."""
    def make_step():
        step_pe = make_pe()
        return lambda c: (*step_pe(c[0], c[2]), c[2], c[3])
    zero = jnp.zeros((), state.position.dtype)
    zero_ov = jnp.zeros((), jnp.int32)
    st, pe, _, _ = _run_jitted_carry(
        eng, make_pe, make_step, (state, zero, None, zero_ov), k,
        lambda c, _: (*_fallback_steps(eng, c[0], k, step_fallback), None, zero_ov),
        pos_box=pos_box)
    return st, pe


def _two_call_step(apply_fn):
    """(predict, finish): the positions a step reaches, and the step with given forces."""
    predict = jax.jit(lambda st: apply_fn(st, F=jnp.zeros_like(st.position)).position)
    finish = jax.jit(lambda st, F: apply_fn(st, F=F))
    return predict, finish


def relax_flash(eng, staged, position, shift, box, settings, atoms, start, opt_file):
    """FIRE as ``perform_min`` runs it (same settings and log, the trajectory to
    ``opt_file`` unless None) from ``position``, where (energy, forces) are ``start``;
    returns the relaxed positions."""
    s = settings
    reporter = get_reporter()
    reporter.phase('Relaxing', 'FIRE geometry optimization')
    overwrite = bool(s.get("overwrite", False))
    refuse_existing(opt_file, overwrite)
    def fire():
        """jax-md's FIRE on the engine as it is (made again after a rebuild: _run_jitted)."""
        return jax_md.minimize.fire_descent(
            _force_fn(eng), shift, dt_start=s.get("min_start_dt", 0.05), dt_max=s.get("min_max_dt", 0.1),
            n_min=s.get("min_n_min", 2))
    init, apply = fire()
    min_cycles, min_steps, fconv = s.get("min_cycles", 10), s.get("min_steps", 10), s.get("force_convergence")
    ef = eng.energy_forces_staged if staged else eng.energy_forces
    predict, finish = _two_call_step(apply)
    e, F = start
    state = replicated(eng, jax.jit(lambda R, F: init(R, F=F))(position, F))
    f_max = float(jnp.abs(F).max())
    logger.info(f"Starting minimization ({'CPU' if _cpu(s) else 'flash'} engine)...")
    logger.info("Step\tE [eV]\tF_max [eV/Å]")
    report_opt_step(reporter, 0, e, f_max, total_steps=min_cycles * min_steps,
                    force_target=fconv)
    frames = [np.asarray(position)]
    for c in range(1, min_cycles + 1):
        if staged:
            for _ in range(min_steps):
                state = finish(state, ef(predict(state))[1])
        else:
            state = _run_jitted(eng, fire, state, min_steps, predict, finish)
        e, F = ef(state.position)
        f_max = float(jnp.abs(F).max())
        report_opt_step(reporter, c * min_steps, e, f_max)
        frames.append(np.asarray(state.position))
        if fconv is not None and f_max <= fconv:
            logger.info(f"Convergence criterion met at step {c * min_steps}: Fmax = {f_max:.3f} eV/Å")
            break
    else:
        if fconv is not None:
            logger.warning(f"FIRE minimization hit the min_cycles ceiling ({min_cycles} cycles * {min_steps} "
                           f"steps) without reaching force_convergence={fconv:.3g} eV/Å (last Fmax = "
                           f"{f_max:.3f} eV/Å). Increase --min-cycles or relax --force-conv if tighter "
                           f"convergence is required.")
    if opt_file is not None:
        reporter.phase('Saving', 'Writing the relaxed structure')
        write_to_extxyz(opt_file, atoms, boxes=np.asarray(box), momenta=None, positions=frames,
                        fractional_coordinates=False, append=False, overwrite=overwrite)
        reporter.update_info(optimization_output_file=str(opt_file))
        logger.info(f"Optimization trajectory with {len(frames)} frames saved to {opt_file}")
    return state.position


class FlashUnavailable(RuntimeError):
    """The flash engine could not be built or evaluated at the start (before anything is
    written): ``--engine auto`` runs the neighbour-list potential instead."""


def perform_min_flash(all_settings, atoms):
    """``perform_min`` with the flash engine: FIRE from ``atoms`` (the input structure, read
    and logged by perform_min), the trajectory to ``output_file``; returns the relaxed
    positions in A. Raises ``FlashUnavailable`` if the engine fails before the run starts."""
    s = all_settings
    check_atomic_numbers_supported(atoms.numbers, supported_atomic_numbers_for_model(s.get("model_path")))
    problem = _problem(s, atoms, task="opt")
    if problem:
        raise ValueError(problem)
    # perform_min's cell checks (None: no box)
    vacuum = cell_from_atoms_boundary_conditions(atoms, s.get("lr_cutoff", 12.0), s.get("kspace_electrostatics"),
                                                 s.get("kspace_smearing")) is None
    atoms = atoms.copy()
    dtype, sdt = run_dtypes(s)
    resolve_kernel_precision(None, dtype)
    box = _start_box(atoms, vacuum, sdt)
    position = jnp.asarray(atoms.get_positions(), sdt)
    try:
        eng, staged = build_engine(atoms, dict(s, ensemble=None), dtype)
        position, box = replicated(eng, (position, box))
        start = (eng.energy_forces_staged if staged else eng.energy_forces)(position)
    except Exception as exc:
        raise FlashUnavailable(f"{type(exc).__name__}: {exc}") from exc
    logger.info(f"{_label(s)} precision: {s.get('precision', 'mixed')} (model {jnp.dtype(dtype).name}, "
                f"positions {jnp.dtype(sdt).name})")
    _, shift = jax_md.space.free() if vacuum else jax_md.space.periodic(box)
    # as perform_min: a trajectory only for an extxyz (or hdf5, renamed .xyz) output
    out = s.get("output_file")
    opt_file = Path(out) if out and s.get("output_format") in ("extxyz", "hdf5") else None
    return relax_flash(eng, staged, position, shift, box, s, atoms, start=start, opt_file=opt_file)


class SinglePoints:
    """Energy and forces of one structure after another (so3lr eval, the ASE calculator,
    So3lrEngine), on flash or, with ``engine: cpu``, the CPU engine. The
    engine is built for the atoms, charge and spin of the structure and kept while they stay
    the same; a new box is laid out again only outside the cell grid's margin or for another
    PME mesh (so each box gets the mesh a single point of it builds). The settings, model and
    device are checked here, a structure when its atoms or box are new. box_margin: as for
    build_engine (the cell grid for a box that much smaller, so boxes within it compile
    nothing; none for a box that stays the same, which keeps every cell)."""

    def __init__(self, settings, task, matmul_precision="highest", box_margin=0.0):
        problem = _problem(settings, [], task=task)
        if problem:
            raise ValueError(problem)
        self.settings, self.matmul_precision, self.box_margin = settings, matmul_precision, box_margin
        self.dtype, self.position_dtype = run_dtypes(settings)
        resolve_kernel_precision(None, self.dtype)
        self.supported = supported_atomic_numbers_for_model(settings.get("model_path"))
        self.rc = model_cutoff(settings.get("model_path"))
        self.engine = self._ef = self._key = self._box = None
        self._builds = 0

    def __call__(self, atoms, charge=0.0, spin=0.0):
        """(energy, forces, compiled): compiled if the call built or laid out the engine again."""
        vacuum = in_vacuum(atoms)
        # free space: an engine of its own, which lays out its box again as the atoms need
        key = (atoms.numbers.tobytes(), float(charge), float(spin), vacuum)
        cell = np.asarray(atoms.cell[:])
        box = (cell.tobytes(), tuple(bool(p) for p in atoms.pbc))
        if key != self._key or box != self._box:
            problem = _structure_problem(self.settings, atoms, self.rc)
            if problem:
                raise ValueError(problem)
        with jax.default_matmul_precision(self.matmul_precision):
            if key != self._key:
                check_atomic_numbers_supported(atoms.numbers, self.supported)
                self.engine = self._ef = self._key = None    # until the new engine exists
                gc.collect()                 # the last engine's arrays, before the next one's
                self.engine, staged = build_engine(
                    atoms, dict(self.settings, ensemble=None, total_charge=key[1], num_unpaired_electrons=key[2],
                                kspace_remove_net_force=False), self.dtype,     # the model's forces, as So3lrCalculator's
                    box_margin=self.box_margin)
                self._ef = self.engine.energy_forces_staged if staged else self.engine.energy_forces
                self._key, self._builds = key, 0
            elif box != self._box and not vacuum:
                self.engine.set_box(np.diag(cell), exact_mesh=True)
            self._box = box
            R = jnp.asarray(atoms.positions if vacuum else np.mod(atoms.positions, np.diag(cell)),
                            self.position_dtype)
            e, F = self._ef(replicated(self.engine, R))
        compiled, self._builds = self.engine.builds != self._builds, self.engine.builds
        return float(e), np.asarray(F, np.float64), compiled


# a cycle ending above this many times the run's temperature (its target, its start, 300 K at
# least) stops the run: the dynamics diverged
BLOWUP_FACTOR = 10.0


def _langevin_com_free(settings):
    """Constrained Langevin removes the total momentum after the noise (langevin_removecmmotion)."""
    val = settings.get("langevin_removecmmotion")
    return True if val is None else bool(val)


def _mc_interval(settings, md_steps, respa_lr=1):
    """Steps between Monte Carlo volume moves: mc_barostat_interval (default 25), or the divisor of
    md_steps nearest to it (and a multiple of respa_lr when r-RESPA is active) when it neither
    divides md_steps nor is a multiple of it (one compiled loop of steps between moves)."""
    n = int(settings.get("mc_barostat_interval") or 25)
    if n < 1:
        raise ValueError(f"mc_barostat_interval must be a positive number of steps (received {n})")
    if n % respa_lr == 0 and (md_steps % n == 0 or n % md_steps == 0):
        return n
    cands = [d for d in range(respa_lr, md_steps + 1, respa_lr) if md_steps % d == 0]
    if not cands:
        raise ValueError(f"md_steps ({md_steps}) must be a multiple of respa_lr ({respa_lr})")
    m = min(cands, key=lambda d: (abs(d - n), -d))
    suffix = f" and multiple of respa_lr {respa_lr}" if respa_lr > 1 else ""
    logger.warning(f"mc_barostat_interval {n} neither divides md_steps {md_steps} nor is a multiple of it"
                   f"{suffix}: a volume move every {m} steps")
    return m


def _setup_constraints(s, cmode, mc, atoms, geo, position, state, bx, strain, efw, sdt):
    """The run's constraints (and molecules for the Monte Carlo barostat): the topology at the
    starting positions (after the relaxation, or the restart's), the positions put on the
    constraints (energy, forces and dE/d(strain) there, which the start uses), and a restarted
    state's momenta projected and its thermostat set to the constrained degrees of freedom.
    Returns (constraints, molecules, positions, state, (e, F, W))."""
    R_now = position if state is None else state.position
    box_now = bx if state is None or not mc else state.box
    m_now = np.asarray(geo["masses"] if state is None else state.mass, np.float64).reshape(-1)
    topo = C.Topology(atoms.get_atomic_numbers(), np.asarray(R_now, np.float64),
                      None if box_now is None else np.asarray(box_now, np.float64))
    cons = C.Constraints(cmode, topo, np.asarray(R_now, np.float64), m_now, model=s.get("model_path"), dtype=sdt)
    if cmode != "none":
        logger.info(cons.describe())
    mols = C.Molecules(topo, m_now, sdt) if mc else None
    if not cons.groups:
        if state is not None and hasattr(state, "chain"):
            state = C.with_dof(state, cons.dof())
        return cons, mols, position, state, efw
    mass = jnp.asarray(m_now, sdt).reshape(-1, 1)
    R_p, err = jax.jit(cons.project_positions)(R_now, mass, box_now)
    R_p = R_p if box_now is None else jnp.mod(R_p, box_now)
    move = float(jnp.max(jnp.abs(C._mi(R_p - R_now, box_now))))
    logger.info(f"Constraints: starting positions put on the constraints (largest move {move:.3g} A, "
                f"relative error left {float(err):.1e})")
    max_start_err = max(10.0 * cons.tol, 1e-6)
    if not float(err) <= max_start_err:
        raise RuntimeError(f"Constraints: the starting positions could not be put on the constraints "
                           f"(relative error {float(err):.2e}): check the structure (hydrogens within "
                           f"{C.H_BOND_CUTOFF} A of their heavy atom)")
    if move > 1e-9:
        efw = strain(R_p)
        if state is None:
            position = R_p
        else:
            state = state.set(position=R_p, force=jnp.asarray(efw[1], sdt))
            if mc:
                state = state.set(energy=jnp.asarray(efw[0], sdt))
    if state is not None:
        P_p = jax.jit(cons.project_momenta)(state.position, state.momentum, state.mass, box_now)
        changed = (float(jnp.max(jnp.abs(P_p - state.momentum)))
                   > 1e-12 * (float(jnp.max(jnp.abs(state.momentum))) + 1e-300))
        if changed:
            state = state.set(momentum=P_p)
        if hasattr(state, "chain"):
            state = C.with_dof(state, cons.dof(), refresh_ke=changed)
    return cons, mols, position, state, efw


def _shake_checked(predict):
    """predict, raising a constraint error where a step's positions are NaN from finite ones (SETTLE
    or M-SHAKE could not restore bond lengths, or the step diverged)."""
    def checked(st):
        R = predict(st)
        if not bool(jnp.isfinite(R).all()) and bool(jnp.isfinite(st.position).all()):
            raise RuntimeError(f"Constraints: a step's bond lengths could not be restored (SETTLE/M-SHAKE left a "
                               f"relative error above {C.FAIL_TOLERANCE:g}) or the step diverged. Check the "
                               f"timestep, temperature and structure.")
        return R
    return checked


def _log_constraints(cons, worst, mc_state):
    """The largest constraint errors since the last write (then reset), and the MC barostat's moves."""
    if cons is not None and cons.groups:
        logger.info(f"Constraints: largest relative bond-length error {worst[0]:.1e}, velocity error "
                    f"{worst[1]:.1e} (since the last write)")
        worst[0] = worst[1] = 0.0
    if mc_state is not None:
        tries, accepted = (int(v) for v in np.asarray(mc_state.mc_total))
        logger.info(f"Monte Carlo barostat: {accepted}/{tries} volume moves accepted "
                    f"({100.0 * accepted / max(tries, 1):.0f} %), largest relative volume change "
                    f"{float(mc_state.mc_scale):.2e}, volume {float(np.prod(np.asarray(mc_state.box))):.1f} A^3")


def perform_md_flash(all_settings, restart=False, atoms=None):
    """``perform_md`` with the flash engine (``atoms``: the input structure, if read).
    Raises ``FlashUnavailable`` if the engine fails before the run starts."""
    setup_logger(all_settings.get("log_file"))  # first: setup_run may warn of a deprecated setting
    s = setup_run(dict(all_settings))
    reporter = get_reporter()
    reporter.phase('Loading', 'Preparing the MD state')
    validate_md_counts(s)
    atoms = read(s["input_file"]) if atoms is None else atoms
    input_atoms = atoms     # the input structure (atoms is replaced by a copy in the run's box)
    # process_model's element check: past the trained elements the tables are gathered
    # out of bounds under jit
    check_atomic_numbers_supported(atoms.numbers, supported_atomic_numbers_for_model(s.get("model_path")))
    problem = _problem(s, atoms)
    if problem:
        raise ValueError(problem)
    ensemble = s.get("ensemble")
    npt = ensemble == "npt"
    coupling = s.get("npt_coupling") or "isotropic"
    semi = npt and normalize_npt_coupling(coupling) == "semi-isotropic"
    # constraints (constraints.py: SETTLE/RATTLE in flash's own integrators) and the Monte Carlo
    # barostat (the only NPT with constraints); jax-md's NPT integrates fractional positions,
    # these integrate Cartesian ones
    cmode = C.normalize_mode(s.get("constraints"))
    mc = npt and C.barostat_for(s) == "mc"
    frac = npt and not mc
    verlet_skin = normalize_verlet_skin(s.get("verlet_skin"))
    respa_lr = normalize_respa_lr(s.get("respa_lr"))
    if cmode != "none" or mc:
        what = f"constraints {cmode}" if cmode != "none" else "npt_barostat mc"
        if int(s.get("flash_devices") or 1) > 1:
            raise ValueError(f"flash: {what} runs on one GPU (flash_devices 1)")
        if s.get("do_enhanced_sampling"):
            raise ValueError(f"flash: {what} does not run with enhanced sampling")
        if s.get("fixed_atom_indices"):
            raise ValueError(f"flash: {what} does not run with fixed atoms")
        if semi:
            raise ValueError(f"flash: {what} runs isotropic NPT (the Monte Carlo barostat), not {coupling}")
    if respa_lr > 1 and npt and not mc:
        raise ValueError("flash: respa_lr in NPT requires npt_barostat mc (MTK needs the full virial every step)")
    # PySAGES: perform_md's checks, and its interface around the jitted step (check.py
    # admits nvt and nve in the fast mode)
    pysages_set_dict, restart_pysages = check_enhanced_sampling(s, ensemble, restart)
    pysages_save_path = s.get("restart_pysages_save_path") if pysages_set_dict is not None else None
    pysages_result = None

    output_file, output_format = s.get("output_file"), s.get("output_format")
    overwrite = bool(s.get("overwrite", False))
    restart_load_path, restart_save_path = s.get("restart_load_path"), s.get("restart_save_path")
    append_extxyz = _validate_md_output_write_policy(
        output_file=output_file, output_format=output_format, overwrite=overwrite,
        restart_load_path=restart_load_path if restart else None)

    validate_and_log_input(atoms, s["input_file"], total_charge=s.get("total_charge"),
                           num_unpaired_electrons=s.get("num_unpaired_electrons", 0), verbose=False)
    # perform_md's cell checks (e.g. a long-range cutoff below 10 A needs k-space; None: no box)
    vacuum = cell_from_atoms_boundary_conditions(atoms, s.get("lr_cutoff", 12.0), s.get("kspace_electrostatics"),
                                                 s.get("kspace_smearing")) is None
    dtype, sdt = run_dtypes(s)
    resolve_kernel_precision(None, dtype)
    box = _start_box(atoms, vacuum, sdt)              # [0] in the trajectory and restart files
    geo = atoms_to_jnp(atoms, precision=sdt)
    position = geo["positions"]

    current_cycle, state, saved_respa_mf = 0, None, None
    # a restarted PySAGES state keeps its snapshot's momenta; held atoms keep zero momenta
    # range-checked as perform_md does (check.py declines the mask file and mobile_atom_indices)
    held = load_atom_masks(None, len(atoms), fixed_atom_indices=s.get("fixed_atom_indices"))[1]
    held = np.zeros(0, np.int64) if held is None else held.astype(np.int64)
    com_free_restart = restart_removes_com_motion(s, restart_pysages, held.size > 0)
    if restart:
        reporter.phase('Loading', 'Restoring the checkpoint')
        logger.info(f"Loading state from {restart_load_path}.")
        try:
            state, rbox, current_cycle = load_state(
                path_to_load=restart_load_path, ensemble=ensemble,
                restart_reset=s.get("restart_reset", False),
                fractional_coordinates=frac, precision=sdt,
                fix_center_of_mass=(
                    bool(s.get("langevin_removecmmotion")) if ensemble == "nvt-langevin" else None
                ),
                npt_barostat="mc" if mc else "mtk",
            )
            if respa_lr > 1 and not s.get("restart_reset", False):
                with np.load(restart_load_path, allow_pickle=False) as _ckpt:
                    if "respa_mf" in _ckpt.files:
                        saved_respa_mf = np.asarray(_ckpt["respa_mf"])
            if frac:
                validate_npt_restart_coupling(state, rbox, coupling)
            if com_free_restart:
                state = remove_restart_com_motion(state)
            if not vacuum:                   # (structure_problem: a restart in free space has no box)
                box = jnp.asarray(box_to_diag(rbox), sdt)
        except RestartInNewEnsembleError as e:
            check_pysages_restart_ensemble(e, restart_pysages, ensemble)
            logger.warning(e)
            loaded = e.loaded_state
            if loaded.get("box") is not None and np.any(np.asarray(loaded["box"]) != 0):
                validate_orthorhombic_restart_box(loaded["box"])
                box = jnp.asarray(box_to_diag(jnp.asarray(loaded["box"])), sdt)
            position = jnp.asarray(loaded["position"], sdt)
            if bool(loaded.get("fractional_coordinates", True)) and not vacuum:
                position = position * box
            geo["masses"] = jnp.asarray(loaded["mass"], sdt)
            geo["momenta"] = jnp.asarray(loaded["momentum"], sdt)
            if com_free_restart:
                geo["momenta"] = remove_restart_com_momentum(geo["momenta"], geo["masses"])
        atoms = atoms.copy()
        if not vacuum:
            atoms.set_cell(np.diag(np.asarray(box, np.float64)))      # the engine starts in this box
        ckpt_mass = np.asarray(geo["masses"] if state is None else state.mass, np.float64).reshape(-1)
        if ckpt_mass.shape == (len(atoms),):
            atoms.set_masses(ckpt_mass)
        if restart_pysages:
            logger.info("Restarting from previous PySAGES run.")
            pysages_result = load_pysages_restart(s["restart_pysages_load_path"], sdt)

    # hydrogen mass repartitioning (before build_engine: mass-weighted k-space net-force removal)
    start = position if state is None else (state.position * box if frac else state.position)
    state, atoms = set_run_masses(s, atoms, input_atoms.get_masses(), geo, state, np.asarray(start),
                                  None if vacuum else np.asarray(box, np.float64), restart)

    # the engine and its first evaluation, where the run starts: a failure up to here (a
    # kernel that does not compile on this GPU, too little memory) has written nothing
    try:
        eng, staged = build_engine(atoms, s, dtype, positions=np.asarray(start))
        if pysages_set_dict is not None and staged:
            raise ValueError("enhanced sampling runs the jitted fast mode, and this system needs a staged one")
        # several GPUs: the MD state on all of them
        position, box, geo, state, start = replicated(eng, (position, box, geo, state, start))
        # dE/d(strain) for the barostat: one number, or per axis for the flexible cell
        ef = eng.energy_forces_staged if staged else eng.energy_forces
        strain = partial(eng.energy_forces_strain_staged if staged else eng.energy_forces_strain, diag=semi)
        if npt and not mc:
            e0, F0, W0 = strain(start)
        else:
            e0, F0 = ef(start)
            W0 = None
        # the Monte Carlo barostat's volume moves compare energies: from strict kernels (the fast
        # kernels' energy carries ~0.1-0.3 kT of noise between nearby boxes), an engine of their
        # own where the MD steps run fast ones (mc_energy_kernels strict, the default)
        eng_mc = staged_mc = None
        if (mc and normalize_mc_energy_kernels(s.get("mc_energy_kernels")) == "strict"
                and getattr(eng, "kernel_precision", None) == "fast"):
            eng_mc, staged_mc = build_engine(atoms, s, dtype, positions=np.asarray(start), kernel_precision="strict")
            if getattr(eng_mc, "kernel_precision", "strict") != "strict":
                raise RuntimeError(f"the Monte Carlo barostat's energy engine runs {eng_mc.kernel_precision} "
                                   f"kernels, not strict")
    except Exception as exc:
        raise FlashUnavailable(f"{type(exc).__name__}: {exc}") from exc
    del start
    active_skin = [verlet_skin]
    if respa_lr > 1:
        if staged:
            raise ValueError("flash: respa_lr requires jitted fast mode (this run needed a staged mode)")
        if hasattr(eng, "_check_respa_supported"):
            eng._check_respa_supported()
    if active_skin[0] is not None:
        if staged:
            raise ValueError("flash: verlet_skin requires jitted fast mode (this run needed a staged mode)")
        try:
            eng._skin_layout(active_skin[0])
        except SkinLayoutError as exc:
            ck = getattr(eng, "cuda_kernels", None)
            if (s.get("flash_kernels") or "auto") == "auto" and (ck is None or ck.chunk is not None):
                logger.warning(f"Flash: disabling verlet_skin ({exc}); continuing without skin")
                active_skin[0] = None
            else:
                raise
    kprec = getattr(eng, "kernel_precision", None)
    kprec_str = f", kernels {kprec}" if kprec is not None else ""
    logger.info(
        f"{_label(s)} precision: {s['precision']} (model {jnp.dtype(dtype).name}, "
        f"MD state {jnp.dtype(sdt).name}{kprec_str})"
    )
    if active_skin[0] is not None:
        logger.info(f"Flash: exact Verlet neighbor-list skin {active_skin[0]:g} A")
    if respa_lr > 1:
        logger.info(f"Flash: single-VJP symplectic r-RESPA (long-range + PME every {respa_lr} steps)")
    active_env = "SO3LR_CUDA_PRECISION" if getattr(eng, "cuda_kernels", None) is not None else "SO3LR_PALLAS_PRECISION"
    if (not _cpu(s) and ensemble == "nve" and dtype == jnp.float32 and kprec == "strict"
            and not (os.environ.get(active_env) or os.environ.get("SO3LR_FLASH_PRECISION"))):
        logger.info("Flash NVE: using strict kernel precision for energy conservation "
                    "(set SO3LR_FLASH_PRECISION=fast for faster kernels)")
    if mc and eng_mc is not None:
        logger.info("Flash Monte Carlo barostat: MD steps on fast kernels; the volume moves compare energies from "
                    "a second engine on strict kernels (mc_energy_kernels strict)")
    elif mc and kprec == "fast":
        logger.warning("Flash Monte Carlo barostat: the volume moves compare fast-kernel energies (mc_energy_kernels "
                       "md), which carry ~0.1-0.3 kT of noise between nearby boxes")
    elif mc and kprec is not None:
        logger.info(f"Flash Monte Carlo barostat: MD steps and volume moves on {kprec} kernels")
    _, shift = jax_md.space.free() if vacuum else jax_md.space.periodic(box)
    if not restart and s.get("relax_before_run", True):
        out = Path(s["output_file"])
        position = relax_flash(eng, staged, position, shift, box, s, atoms, start=(e0, F0),
                               opt_file=relaxation_output(out))
        if npt and not mc:
            e0, F0, W0 = strain(position)
        else:
            e0, F0 = ef(position)
            W0 = None
        if pysages_set_dict is not None:
            # the CVs' reference structure (neutral H counts) is the relaxed one, as in
            # perform_md (its initial_geometry takes the relaxed positions)
            input_atoms = input_atoms.copy()
            input_atoms.set_positions(np.asarray(position, np.float64))

    cons = mols = None
    bx = None if vacuum else box                     # the box constraints.py takes (None: free space)
    if cmode != "none" or mc:
        eval_start = strain if (npt and not mc) else (lambda R: (*ef(R), None))
        cons, mols, position, state, (e0, F0, W0) = _setup_constraints(
            s, cmode, mc, atoms, geo, position, state, bx, eval_start, (e0, F0, W0), sdt)
    elif state is not None and ensemble == "nvt" and int(np.asarray(state.chain.degrees_of_freedom)) != 3 * len(atoms):
        state = C.with_dof(state, 3 * len(atoms))          # a restart of a constrained run, now flexible

    reporter.phase('Compiling', 'Preparing the MD integrator')
    md_dt_ps = s.get("md_dt")
    md_T = s.get("md_T")
    if ensemble == "nve" and s.get("init_T") is not None:
        md_T = s.get("init_T")
    unit = handle_units(units.metal_unit_system, md_dt_ps, md_T)
    md_dt, kT = sdt(unit["dt"]), sdt(unit["T"])
    md_cycles, md_steps = s.get("md_cycles"), s.get("md_steps")
    save_buffer = min(md_cycles, s.get("save_buffer"))
    thermo = s.get("langevin_thermo")
    if ensemble == "nvt-langevin" and (thermo is None or thermo <= 0):
        raise ValueError(f"--langevin-thermo must be > 0 (received {thermo})")

    R_held = (position if state is None else state.position)[held]
    n_mobile = len(atoms) - int(held.size)
    mobile_dof = 3 * n_mobile if (held.size and n_mobile > 0) else None

    def in_place(st):
        """fixed_atom_indices: at their start positions with zero momentum and force (as
        perform_md's apply_atom_constraints_to_state), so a step does not kick them (e.g. a
        solute whose mean solvation force is sampled); Nose-Hoover's kinetic energy, DOF,
        and chain mass without them. check.py declines NPT and the relaxation before MD,
        which would move them."""
        if not held.size:
            return st
        st = st.set(position=st.position.at[held].set(R_held.astype(st.position.dtype)),
                    momentum=st.momentum.at[held].set(0.0), force=st.force.at[held].set(0.0))
        return sync_thermostat_to_mobile(st, mobile_dof, chain_names=("chain",))

    def hold(free_apply):
        """free_apply with the fixed atoms in place before (PySAGES adds its bias to the force
        between steps) and after every step."""
        if not held.size:
            return free_apply

        def apply(st, **kwargs):
            return in_place(free_apply(in_place(st), **kwargs))
        if hasattr(free_apply, "__wrapped__"):     # PySAGES' loop unwraps jax-md's jit (_traced)
            apply.__wrapped__ = hold(free_apply.__wrapped__)
        return apply

    def integrator():
        """jax-md's (init_fn, apply_fn) on the engine as it is (made again after a rebuild:
        _run_jitted), holding the fixed atoms; with constraints constraints.py's (SETTLE/RATTLE)."""
        force_fn = _force_fn(eng)
        if cons is not None:
            if ensemble == "nve":
                init, apply = C.nve(force_fn, cons, md_dt, bx)
            elif ensemble == "nvt":
                init, apply = C.nvt_nose_hoover(
                    force_fn, cons, md_dt, kT, bx, chain_length=s.get("nhc_chain_length"),
                    chain_steps=s.get("nhc_steps"), sy_steps=s.get("nhc_sy_steps"), tau=md_dt * s.get("nhc_thermo"))
            else:
                init, apply = C.nvt_langevin(
                    force_fn, cons, md_dt, kT, bx, gamma=1.0 / (md_dt * thermo),
                    remove_com=_langevin_com_free(s))
            return init, hold(apply)
        if held.size:
            _base_force_fn = force_fn

            def force_fn(R, F=None, **kwargs):
                R_eff = R.at[held].set(R_held.astype(R.dtype))
                return _base_force_fn(R_eff, F=F, **kwargs).at[held].set(0.0)
        if ensemble == "nve":
            init, apply = jax_md.simulate.nve(force_fn, shift, md_dt)
        elif ensemble == "nvt":
            with R_int.unrolled_chains():
                init, apply = jax_md.simulate.nvt_nose_hoover(
                    force_fn, shift, md_dt, kT, chain_length=s.get("nhc_chain_length"),
                    chain_steps=s.get("nhc_steps"), sy_steps=s.get("nhc_sy_steps"),
                    tau=md_dt * s.get("nhc_thermo"))
        else:
            init, apply = jax_md.simulate.nvt_langevin(
                force_fn, shift, md_dt, kT, gamma=1.0 / (md_dt * thermo),
                fix_center_of_mass=bool(s.get("langevin_removecmmotion")))
        return init, hold(apply)
    # NPT: jax-md's isotropic barostat, or its flexible cell with x and y coupled (semi-isotropic),
    # as perform_md runs them; or the Monte Carlo barostat when constrained / requested
    npt_fn, npt_box, npt_invariant = npt_nose_hoover_for(coupling) if frac else (None, None, None)
    P = (sdt(handle_units(units.metal_unit_system, md_dt_ps, md_T, s.get("md_P"))["P"])
         if npt and s.get("md_P") is not None else None)
    if mc and P is None:
        raise ValueError("npt needs a pressure (md_P / --pressure)")
    if not npt:
        init_fn, apply_fn = integrator()
    elif mc:
        pass                                 # below: constrained Nose-Hoover steps and MC volume moves
    else:
        # as perform_md: fractional positions, the box a vector of its sides
        if P is None:
            raise ValueError("npt needs a pressure (md_P / --pressure)")
        _, shift = jax_md.space.periodic_general(box, fractional_coordinates=True)
        thermostat = dict(chain_length=s.get("nhc_chain_length"), chain_steps=s.get("nhc_steps"),
                          sy_steps=s.get("nhc_sy_steps"), tau=md_dt * s.get("nhc_thermo"))
        barostat = dict(thermostat, tau=md_dt * s.get("nhc_baro"))
        with R_int.unrolled_chains():
            init_fn, apply_fn = npt_fn(_surrogate, shift, md_dt, pressure=P, kT=kT, barostat_kwargs=barostat,
                                       thermostat_kwargs=thermostat)

    def cartesian(st):
        """Positions in A and the box sides of a state."""
        if mc:
            return st.position, st.box
        if npt:
            L1 = box_to_diag(npt_box(st))
            return st.position * L1, L1
        return st.position, box

    key = jax.random.PRNGKey(s.get("seed", 0))
    zero_ov = jnp.zeros((), jnp.int32)
    vl_cache = [None, -1]       # [vl_state, eng.builds] for exact Verlet neighbor-list skin
    respa_mf = [None]           # [mean_field_tuple] for single-VJP symplectic r-RESPA

    def recover_overflow(R_cur, over_code):
        """Recover from an exact overflow bitmask returned by a jitted loop or single call.
        When called from a jitted-loop fallback, R_cur is the cycle-start position: if bit 2
        (free-space outgrown) fired mid-cycle while R_cur still fits, leave re-layout to the
        step-at-a-time replay that reaches the outgrown geometry instead of refitting R_cur."""
        if (over_code & 2) and hasattr(eng, "_outgrown") and not bool(eng._outgrown(R_cur)):
            over_code &= ~2
        if over_code:
            if hasattr(eng, "_recover"):
                eng._recover(R_cur, over_code)
            elif hasattr(eng, "widen"):
                eng.widen()
            vl_cache[0] = None

    def ensure_vl(R_cur, L_cur):
        skin = active_skin[0]
        if skin is None:
            return None
        if vl_cache[0] is None or vl_cache[1] != eng.builds:
            try:
                vl_cache[0] = eng.verlet_init(R_cur, None if vacuum else L_cur, skin=skin)
                vl_cache[1] = eng.builds
            except SkinLayoutError as exc:
                logger.warning(f"Flash: disabling verlet_skin mid-run ({exc}); continuing without skin")
                active_skin[0] = None
                vl_cache[0], vl_cache[1] = None, -1
                eng.loops.pop(("respa_fns", skin), None)
                return None
        return vl_cache[0]

    def get_respa_fns():
        skin = active_skin[0]
        key_r = ("respa_fns", skin)
        if key_r not in eng.loops:
            if skin is not None:
                eng.loops[key_r] = eng.respa_verlet_fns(n_respa=respa_lr, skin=skin, move_self_bg=True)
            else:
                eng.loops[key_r] = eng.respa_fns(n_respa=respa_lr, move_self_bg=True)
        return eng.loops[key_r]

    def eval_comb_now(R_cur, L_cur, update_vl=True):
        """Evaluate exact (E_total, F_comb, vl_out) at (R_cur, L_cur) with exact overflow recovery."""
        if not vacuum and mc:
            eng.set_box(L_cur)
        L_arg = eng.box if vacuum else jnp.asarray(L_cur, eng.box.dtype)
        for _ in range(MAX_OVERFLOW_RETRIES + 1):
            vl_in = ensure_vl(R_cur, L_cur)
            _, ec = get_respa_fns()
            if active_skin[0] is not None:
                e_c, F_c, over_c, _, vl_out = ec(R_cur, L_arg, respa_mf[0], vl_in)
            else:
                e_c, F_c, over_c, _ = ec(R_cur, L_arg, respa_mf[0])
                vl_out = None
            if int(over_c) == 0:
                if update_vl and active_skin[0] is not None:
                    vl_cache[0], vl_cache[1] = vl_out, eng.builds
                return e_c, F_c, vl_out
            recover_overflow(R_cur, int(over_c))
        raise RuntimeError(f"Flash: overflowed again after {MAX_OVERFLOW_RETRIES} rebuilds in r-RESPA")

    def physical_state(st):
        """State with true physical total forces (for checkpoints; inside r-RESPA st.force holds F_comb)."""
        if respa_lr == 1:
            return st
        R_s, L_s = cartesian(st)
        if mc and not vacuum:
            eng.set_box(L_s)
        F_phys = ef(R_s)[1]
        return st.set(force=jnp.asarray(F_phys, sdt))

    if mc:
        interval = _mc_interval(s, md_steps, respa_lr=respa_lr)
        nhc = dict(chain_length=s.get("nhc_chain_length"), chain_steps=s.get("nhc_steps"),
                   sy_steps=s.get("nhc_sy_steps"), tau=md_dt * s.get("nhc_thermo"))
        mc_init, mc_apply, mc_trial, mc_decide = C.mc_npt(None, cons, mols, md_dt, kT, P, interval, **nhc)
        logger.info(f"Monte Carlo barostat: a volume move every {interval} steps, {mols.n_molecules} molecules "
                    f"scaled about their centres of mass, {s.get('md_P')} bar")
        mc_predict = jax.jit(lambda st: mc_apply(st, F=jnp.zeros_like(st.position), E=jnp.zeros((), sdt)).position)
        if cons is not None and cons.groups:
            mc_predict = _shake_checked(mc_predict)
        mc_finish = jax.jit(lambda st, F, E: mc_apply(st, F=F, E=E))
        mc_trial_j, mc_decide_j = jax.jit(mc_trial), jax.jit(mc_decide)

        def _make_mc_step(use_vl):
            L_lo = jnp.asarray(eng.L_lo, sdt)
            L_hi = jnp.asarray([(1.0 + eng.box_margin) * b for b in eng.L], sdt)
            eval_vl = eng.verlet_fn(skin=active_skin[0]) if use_vl else None

            def eval_comb_box(R_in, L_in, car):
                aux, over_acc = car
                if use_vl:
                    e1, F1, over, _, aux_next = eval_vl(R_in, L_in, aux)
                else:
                    e1, F1, over, _ = eng._energy_forces(R_in, L_in, perm=aux)
                    aux_next = aux
                over_acc = _acc_over(over_acc, over, jnp.all(jnp.isfinite(R_in)) & jnp.all(jnp.isfinite(L_in)))
                ok = (over == 0) & jnp.all((L_in >= L_lo) & (L_in <= L_hi))
                return (jnp.where(ok, e1, jnp.nan).astype(sdt),
                        jnp.where(ok, F1, jnp.nan).astype(sdt),
                        (aux_next, over_acc))

            macro = C.respa_mc_npt(None, eval_comb_box, cons, md_dt, 1, kT, **nhc)

            def step(carry):
                st1, (aux1, ov1) = macro(carry[0], (carry[2], carry[3]))
                return st1, st1.energy, aux1, ov1
            return step

        def _make_mc_respa_step(use_vl):
            L_lo = jnp.asarray(eng.L_lo, sdt)
            L_hi = jnp.asarray([(1.0 + eng.box_margin) * b for b in eng.L], sdt)
            ef_r, ec_r = get_respa_fns()
            mf = respa_mf[0]

            def eval_fast_box(R_in, L_in, car):
                aux, over_acc = car
                if use_vl:
                    _, F_f, over, _, aux_next = ef_r(R_in, L_in, mf, aux)
                else:
                    _, F_f, over, _ = ef_r(R_in, L_in, mf, aux)
                    aux_next = aux
                over_acc = _acc_over(over_acc, over, jnp.all(jnp.isfinite(R_in)) & jnp.all(jnp.isfinite(L_in)))
                ok = (over == 0) & jnp.all((L_in >= L_lo) & (L_in <= L_hi))
                return jnp.where(ok, F_f, jnp.nan).astype(sdt), (aux_next, over_acc)

            def eval_comb_box(R_in, L_in, car):
                aux, over_acc = car
                if use_vl:
                    e_c, F_c, over, _, aux_next = ec_r(R_in, L_in, mf, aux)
                else:
                    e_c, F_c, over, _ = ec_r(R_in, L_in, mf, aux)
                    aux_next = aux
                over_acc = _acc_over(over_acc, over, jnp.all(jnp.isfinite(R_in)) & jnp.all(jnp.isfinite(L_in)))
                ok = (over == 0) & jnp.all((L_in >= L_lo) & (L_in <= L_hi))
                return (jnp.where(ok, e_c, jnp.nan).astype(sdt),
                        jnp.where(ok, F_c, jnp.nan).astype(sdt),
                        (aux_next, over_acc))

            macro = C.respa_mc_npt(eval_fast_box, eval_comb_box, cons, md_dt, respa_lr, kT, **nhc)

            def step(carry):
                st1, (aux1, ov1) = macro(carry[0], (carry[2], carry[3]))
                return st1, st1.energy, aux1, ov1
            return step

        def mc_two_call_pe(st_cur):
            R1 = mc_predict(st_cur)
            if not bool(jnp.isfinite(R1).all()):
                return st_cur, jnp.asarray(jnp.nan, sdt), False
            eng.set_box(st_cur.box)
            e, F = ef(R1)
            ok = bool(jnp.isfinite(F).all()) and bool(jnp.isfinite(e))
            e_s = jnp.asarray(e, sdt)
            return (mc_finish(st_cur, jnp.asarray(F, sdt), e_s) if ok else st_cur), e_s, ok

        ef_mc = None if eng_mc is None else (eng_mc.energy_forces_staged if staged_mc else eng_mc.energy_forces)
        mc_debug = os.environ.get("SO3LR_MC_DEBUG", "").strip() not in ("", "0")

        def mc_move(st):
            st, box1, R1, dV, logu = mc_trial_j(st)
            if ef_mc is None:
                eng.set_box(box1)
                if respa_lr > 1:
                    e1, F1, vl_trial = eval_comb_now(R1, box1, update_vl=False)
                else:
                    e1, F1 = ef(R1)
                    vl_trial = None
                st, accepted = mc_decide_j(st, box1, R1, dV, logu, jnp.asarray(e1, sdt), jnp.asarray(F1, sdt))
                if bool(accepted):
                    if respa_lr > 1 and active_skin[0] is not None:
                        vl_cache[0], vl_cache[1] = vl_trial, eng.builds
                else:
                    eng.set_box(st.box)
                return st
            # both energies of the acceptance from the strict engine (the state's is the fast MD
            # step's); the MD engine moves to the new box only where the move is accepted
            eng_mc.set_box(st.box)
            e_old = jnp.asarray(ef_mc(st.position)[0], sdt)
            eng_mc.set_box(box1)
            e1, F1 = ef_mc(R1)
            if not bool(jnp.isfinite(e_old)):
                raise RuntimeError("Flash Monte Carlo barostat: non-finite strict energy at the current positions")
            e_md = st.energy
            new, accepted = mc_decide_j(st.set(energy=e_old), box1, R1, dV, logu, jnp.asarray(e1, sdt),
                                        jnp.asarray(F1, sdt))
            accepted = bool(accepted)
            if mc_debug:
                eng.set_box(box1)
                e1_md = ef(R1)[0]
                if not accepted:
                    eng.set_box(st.box)
                V = float(jnp.prod(st.box))
                ln = mols.n_molecules * float(kT) * np.log((V + float(dV)) / V)
                x_s = -(float(e1) - float(e_old) + float(P) * float(dV) - ln) / float(kT)
                x_f = -(float(e1_md) - float(e_md) + float(P) * float(dV) - ln) / float(kT)
                logger.info(f"MC debug: step {int(st.step)} dV {float(dV):+.4f} A^3 log_u {float(logu):.4f} "
                            f"-dH/kT strict {x_s:+.4f} fast {x_f:+.4f} dU strict {float(e1) - float(e_old):+.6f} "
                            f"fast {float(e1_md) - float(e_md):+.6f} eV E(fast) - E(strict) {float(e_md) - float(e_old):+.6f}"
                            f" eV accepted {accepted} fast would {bool(float(logu) < x_f)}")
            if accepted:
                eng.set_box(box1)
                if respa_lr > 1:
                    e1_md, F1_md, _ = eval_comb_now(R1, box1, update_vl=True)
                else:
                    e1_md, F1_md = ef(R1)        # the MD engine's energy and forces where the steps go on
                return new.set(energy=jnp.asarray(e1_md, sdt), force=jnp.asarray(F1_md, sdt))
            return new.set(energy=e_md)

        def advance(st, k):
            """k steps, a volume move after every interval-th; the energy at the last positions."""
            done = 0
            while done < k:
                n = min(k - done, interval - int(st.step) % interval)
                if staged:
                    for _ in range(n):
                        st, _, ok = mc_two_call_pe(st)
                        if not ok:
                            raise RuntimeError("Flash: non-finite positions or forces: the dynamics diverged. "
                                               "Check the timestep, temperature and structure.")
                elif respa_lr > 1:
                    if n % respa_lr != 0:
                        rem = n % respa_lr
                        eng.set_box(st.box)
                        st = st.set(force=jnp.asarray(ef(st.position)[1], sdt))
                        for _ in range(rem):
                            st, _, ok = mc_two_call_pe(st)
                            if not ok:
                                raise RuntimeError("Flash: non-finite positions or forces: the dynamics diverged. "
                                                   "Check the timestep, temperature and structure.")
                        e_c, F_c, _ = eval_comb_now(st.position, st.box, update_vl=True)
                        st = st.set(energy=jnp.asarray(e_c, sdt), force=jnp.asarray(F_c, sdt))
                        done += rem
                        n -= rem
                    if n > 0:
                        vl0 = ensure_vl(st.position, st.box) if active_skin[0] is not None else None
                        use_vl = vl0 is not None

                        def mc_respa_fb(carry, over_code, n_steps=n):
                            recover_overflow(carry[0].position, over_code)
                            st_fb = carry[0]
                            eng.set_box(st_fb.box)
                            st_fb = st_fb.set(force=jnp.asarray(ef(st_fb.position)[1], sdt))
                            st_fb, _ = _fallback_steps(eng, st_fb, n_steps, mc_two_call_pe)
                            vl_cache[0] = None
                            e_c, F_c, vl_new = eval_comb_now(st_fb.position, st_fb.box, update_vl=True)
                            st_fb = st_fb.set(energy=jnp.asarray(e_c, sdt), force=jnp.asarray(F_c, sdt))
                            return st_fb, st_fb.energy, vl_new, zero_ov

                        st, _, vl1, _ = _run_jitted_carry(
                            eng, ("mc_respa", use_vl), lambda: _make_mc_respa_step(use_vl),
                            (st, st.energy, vl0, zero_ov), n // respa_lr,
                            mc_respa_fb, pos_box=cartesian)
                        if active_skin[0] is not None and vl1 is not None:
                            vl_cache[0], vl_cache[1] = vl1, eng.builds
                else:
                    vl0 = ensure_vl(st.position, st.box) if active_skin[0] is not None else None
                    use_vl = vl0 is not None

                    def mc_fb(carry, over_code, n_steps=n):
                        recover_overflow(carry[0].position, over_code)
                        st_fb, e_fb = _fallback_steps(eng, carry[0], n_steps, mc_two_call_pe)
                        vl_cache[0] = None
                        vl_new = ensure_vl(st_fb.position, st_fb.box) if active_skin[0] is not None else None
                        return st_fb, jnp.asarray(e_fb, sdt), vl_new, zero_ov

                    st, _, vl1, _ = _run_jitted_carry(
                        eng, ("mc", use_vl), lambda: _make_mc_step(use_vl),
                        (st, st.energy, vl0, zero_ov), n,
                        mc_fb, pos_box=cartesian)
                    if active_skin[0] is not None and vl1 is not None:
                        vl_cache[0], vl_cache[1] = vl1, eng.builds
                done += n
                if int(st.step) % interval == 0:
                    st = mc_move(st)
            return st, st.energy
        if state is None:
            state = jax.jit(lambda R, L, m, E, F, p: mc_init(key, R, L, m, E, F, p))(
                position, box, geo["masses"], jnp.asarray(e0, sdt), jnp.asarray(F0, sdt), geo.get("momenta"))
    elif npt:
        zero = jnp.zeros((), sdt)
        zero_w = jnp.zeros(jnp.shape(W0), sdt)          # one number, or per axis (semi-isotropic)
        predict = jax.jit(lambda st: cartesian(apply_fn(st, F=jnp.zeros_like(st.position), W=zero_w, E=zero)))
        finish = jax.jit(lambda st, F, W, E: apply_fn(st, F=F, W=W, E=E))

        def _make_npt_step(use_vl):
            L_lo = jnp.asarray(eng.L_lo, sdt)
            L_hi = jnp.asarray([(1.0 + eng.box_margin) * b for b in eng.L], sdt)
            eval_vl = eng.verlet_fn(skin=active_skin[0]) if use_vl else None

            def step(carry):
                st_cur, _pe, aux, over_acc = carry
                R1, L1 = cartesian(apply_fn(st_cur, F=jnp.zeros_like(st_cur.position), W=zero_w, E=zero))
                if use_vl:
                    e1, F1, over, w3, aux_next = eval_vl(R1, L1, aux)
                else:
                    e1, F1, over, w3 = eng._energy_forces(R1, L1, perm=aux)
                    aux_next = aux
                over_acc = _acc_over(over_acc, over, jnp.all(jnp.isfinite(R1)) & jnp.all(jnp.isfinite(L1)))
                ok = (over == 0) & jnp.all((L1 >= L_lo) & (L1 <= L_hi))
                W1 = w3 if semi else w3.sum()
                e_ok = jnp.where(ok, e1, jnp.nan).astype(sdt)
                st_next = apply_fn(
                    st_cur,
                    F=jnp.where(ok, F1, jnp.nan).astype(sdt),
                    W=jnp.where(ok, W1, jnp.nan).astype(sdt),
                    E=e_ok,
                )
                return st_next, e_ok, aux_next, over_acc
            return step

        def npt_two_call_pe(st_cur):
            R1, L1 = predict(st_cur)
            if not (bool(jnp.isfinite(R1).all()) and bool(jnp.isfinite(L1).all())):
                return st_cur, jnp.asarray(jnp.nan, sdt), False
            eng.set_box(L1)
            e, F, W = strain(R1)
            ok = bool(jnp.isfinite(F).all()) and bool(jnp.isfinite(W).all()) and bool(jnp.isfinite(e).all())
            e_s = jnp.asarray(e, sdt)
            return (finish(st_cur, F, jnp.asarray(W, sdt), e_s) if ok else st_cur), e_s, ok

        def advance(st, k):
            """k steps; the energy at the last positions too."""
            if not staged:
                use_vl = active_skin[0] is not None
                vl0 = ensure_vl(*cartesian(st)) if use_vl else None
                use_vl = vl0 is not None

                def npt_fb(carry, over_code):
                    recover_overflow(cartesian(carry[0])[0], over_code)
                    st_fb, e_fb = _fallback_steps(eng, carry[0], k, npt_two_call_pe)
                    vl_cache[0] = None
                    vl_new = ensure_vl(*cartesian(st_fb)) if active_skin[0] is not None else None
                    return st_fb, jnp.asarray(e_fb, sdt), vl_new, zero_ov

                st, e, vl1, _ = _run_jitted_carry(
                    eng, ("npt", use_vl), lambda: _make_npt_step(use_vl), (st, zero, vl0, zero_ov), k,
                    npt_fb, pos_box=cartesian)
                if active_skin[0] is not None and vl1 is not None:
                    vl_cache[0], vl_cache[1] = vl1, eng.builds
                eng.set_box(cartesian(st)[1])
                return st, e
            for _ in range(k):
                R1, L1 = predict(st)
                eng.set_box(L1)
                e, F, W = strain(R1)
                st = finish(st, F, jnp.asarray(W, sdt), jnp.asarray(e, sdt))
            return st, e
        if state is None:
            state = init_fn(key, position / box, box, mass=geo["masses"], kT=kT, F=F0, W=jnp.asarray(W0, sdt),
                            E=jnp.asarray(e0, sdt), **npt_start_motion(geo.get("momenta"), geo["masses"], coupling))
    else:
        predict, finish = _two_call_step(apply_fn)
        if cons is not None and cons.groups:
            predict = _shake_checked(predict)
        zero_pe = jnp.zeros((), sdt)

        def _make_nv_step(use_vl):
            eval_vl = eng.verlet_fn(skin=active_skin[0]) if use_vl else None
            L_box = (eng.box if vacuum else box) if use_vl else None
            if cons is not None and cons.groups and not held.size:
                def eval_comb(R_in, car):
                    aux, over_acc = car
                    if use_vl:
                        e1, F1, over, _, aux_next = eval_vl(R_in, L_box, aux)
                    else:
                        e1, F1, over, _ = eng._energy_forces(R_in, perm=aux)
                        aux_next = aux
                    over_acc = _acc_over(over_acc, over, jnp.all(jnp.isfinite(R_in)))
                    ok = over == 0
                    return (jnp.where(ok, e1, jnp.nan).astype(sdt),
                            jnp.where(ok, F1, jnp.nan).astype(sdt),
                            (aux_next, over_acc))

                if ensemble == "nve":
                    macro = R_int.respa_nve(None, eval_comb, md_dt, 1, bx, cons=cons)
                elif ensemble == "nvt":
                    macro = R_int.respa_nvt_nose_hoover(
                        None, eval_comb, md_dt, 1, kT, bx,
                        chain_length=s.get("nhc_chain_length"), chain_steps=s.get("nhc_steps"),
                        sy_steps=s.get("nhc_sy_steps"), tau=md_dt * s.get("nhc_thermo"), cons=cons)
                else:
                    macro = R_int.respa_nvt_langevin(
                        None, eval_comb, md_dt, 1, kT, bx,
                        gamma=1.0 / (md_dt * thermo), remove_com=_langevin_com_free(s), cons=cons)

                def step_cons(carry):
                    st1, e1, (aux1, ov1) = macro(carry[0], (carry[2], carry[3]))
                    return st1, e1, aux1, ov1
                return step_cons

            _, step_apply = integrator()

            def step(carry):
                st_cur, _pe, aux, over_acc = carry
                R1 = step_apply(st_cur, F=jnp.zeros_like(st_cur.position)).position
                if use_vl:
                    e1, F1, over, _, aux_next = eval_vl(R1, L_box, aux)
                else:
                    e1, F1, over, _ = eng._energy_forces(R1, perm=aux)
                    aux_next = aux
                over_acc = _acc_over(over_acc, over, jnp.all(jnp.isfinite(R1)))
                ok = over == 0
                F1 = jnp.where(ok, F1, jnp.nan).astype(sdt)
                e1 = jnp.where(ok, e1, jnp.nan).astype(sdt)
                return step_apply(st_cur, F=F1), e1, aux_next, over_acc
            return step

        def make_respa_step(use_vl):
            ef_r, ec_r = get_respa_fns()
            mf = respa_mf[0]
            L_box = eng.box if vacuum else box

            def eval_fast(R_in, car):
                aux, over_acc = car
                if use_vl:
                    _, F_f, over, _, aux = ef_r(R_in, L_box, mf, aux)
                else:
                    _, F_f, over, _ = ef_r(R_in, L_box, mf, aux)
                over_acc = _acc_over(over_acc, over, jnp.all(jnp.isfinite(R_in)))
                return jnp.where(over == 0, F_f, jnp.nan).astype(sdt), (aux, over_acc)

            def eval_comb(R_in, car):
                aux, over_acc = car
                if use_vl:
                    e_c, F_c, over, _, aux = ec_r(R_in, L_box, mf, aux)
                else:
                    e_c, F_c, over, _ = ec_r(R_in, L_box, mf, aux)
                over_acc = _acc_over(over_acc, over, jnp.all(jnp.isfinite(R_in)))
                ok = over == 0
                return (jnp.where(ok, e_c, jnp.nan).astype(sdt),
                        jnp.where(ok, F_c, jnp.nan).astype(sdt), (aux, over_acc))

            if ensemble == "nve":
                macro = R_int.respa_nve(eval_fast, eval_comb, md_dt, respa_lr, bx, cons=cons)
            elif ensemble == "nvt":
                macro = R_int.respa_nvt_nose_hoover(
                    eval_fast, eval_comb, md_dt, respa_lr, kT, bx,
                    chain_length=s.get("nhc_chain_length"), chain_steps=s.get("nhc_steps"),
                    sy_steps=s.get("nhc_sy_steps"), tau=md_dt * s.get("nhc_thermo"), cons=cons)
            else:
                rem_com = bool(s.get("langevin_removecmmotion")) if cons is None else _langevin_com_free(s)
                macro = R_int.respa_nvt_langevin(
                    eval_fast, eval_comb, md_dt, respa_lr, kT, bx,
                    gamma=1.0 / (md_dt * thermo), remove_com=rem_com, cons=cons)

            def step(carry):
                st1, e1, (aux1, ov1) = macro(carry[0], (carry[2], carry[3]))
                return st1, e1, aux1, ov1
            return step

        def two_call_pe(st_cur):
            R1 = predict(st_cur)
            e, F = ef(R1)
            ok = bool(jnp.isfinite(R1).all()) and bool(jnp.isfinite(F).all()) and bool(jnp.isfinite(e).all())
            return (finish(st_cur, F) if ok else st_cur), jnp.asarray(e, sdt), ok

        def advance(st, k):
            """k steps; the energy at the last positions too."""
            if not staged and respa_lr > 1:
                n_macro = k // respa_lr

                def respa_vv_fb(carry, over_code):
                    recover_overflow(carry[0].position, over_code)
                    st_in = carry[0].set(force=jnp.asarray(ef(carry[0].position)[1], sdt))
                    st_fb, _ = _fallback_steps(eng, st_in, k, two_call_pe)
                    vl_cache[0] = None
                    e_c, F_c, vl_new = eval_comb_now(st_fb.position, box, update_vl=True)
                    return st_fb.set(force=jnp.asarray(F_c, sdt)), jnp.asarray(e_c, sdt), vl_new, zero_ov

                for attempt in range(MAX_OVERFLOW_RETRIES + 1):
                    vl0 = ensure_vl(st.position, box)
                    use_vl = vl0 is not None
                    codes = []
                    res = _run_jitted_carry(
                        eng, ("respa", use_vl), partial(make_respa_step, use_vl),
                        (st, zero_pe, vl0, zero_ov), n_macro,
                        lambda carry, code: codes.append(code) or carry)
                    if not codes:
                        st, e, vl1, _ = res
                        if attempt:
                            logger.info(
                                f"Flash: a step overflowed; r-RESPA cycle repeated after rebuild "
                                f"(neighbour rows {eng.K}, scratch {eng.maxh}"
                                f"{'; ' + _free_space(eng) if eng.vacuum else ''})")
                        break
                    builds = eng.builds
                    if codes[0] and attempt < MAX_OVERFLOW_RETRIES:
                        recover_overflow(st.position, codes[0])
                        if eng.builds != builds:
                            continue
                    st, e, vl1, _ = respa_vv_fb((st, zero_pe, vl0, zero_ov), codes[0])
                    break
                if active_skin[0] is not None and vl1 is not None:
                    vl_cache[0], vl_cache[1] = vl1, eng.builds
                return st, e
            if not staged:
                vl0 = ensure_vl(st.position, box)
                use_vl = vl0 is not None

                def nv_fb(carry, over_code):
                    recover_overflow(carry[0].position, over_code)
                    st_fb, e_fb = _fallback_steps(eng, carry[0], k, two_call_pe)
                    vl_cache[0] = None
                    vl_new = ensure_vl(st_fb.position, box) if active_skin[0] is not None else None
                    return st_fb, jnp.asarray(e_fb, sdt), vl_new, zero_ov

                st, e, vl1, _ = _run_jitted_carry(
                    eng, ("nv", use_vl), lambda: _make_nv_step(use_vl), (st, zero_pe, vl0, zero_ov), k, nv_fb)
                if active_skin[0] is not None and vl1 is not None:
                    vl_cache[0], vl_cache[1] = vl1, eng.builds
                return st, e
            for _ in range(k):
                e, F = ef(predict(st))
                st = finish(st, F)
            return st, e
        if state is None:
            state = jax.jit(lambda R, F, m, p: init_fn(key, R, kT=kT, mass=m, momenta=p, F=F))(
                position, F0, geo["masses"], geo.get("momenta"))
    state = replicated(eng, in_place(state))
    if respa_lr > 1:
        R_init, L_init = cartesian(state)
        if mc and not vacuum:
            eng.set_box(L_init)
        if saved_respa_mf is not None:
            respa_mf[0] = replicated(eng, tuple(jnp.asarray(row) for row in saved_respa_mf))
        else:
            respa_mf[0] = eng.respa_mean_field(R_init, None if vacuum else L_init, move_self_bg=True)
        _, F_comb0, _ = eval_comb_now(R_init, L_init, update_vl=True)
        state = state.set(force=jnp.asarray(F_comb0, sdt))
    elif active_skin[0] is not None:
        R_init, L_init = cartesian(state)
        ensure_vl(R_init, L_init)
    if pysages_set_dict is not None:
        # the CVs as perform_md builds them: coordinationnumber counts the edges of a
        # short-range list like perform_md's, the others read only its starting positions
        if any(cv["type"].lower() == "coordinationnumber" for cv in pysages_set_dict["cv"]):
            displacement, _ = jax_md.space.periodic_general(box=box, fractional_coordinates=False)
            cv_nbrs = jax_md.partition.neighbor_list(
                displacement, box, r_cutoff=eng.rc, dr_threshold=0.,
                capacity_multiplier=s.get("buffer_size_multiplier_sr", 1.25),
                minimum_cell_size_multiplier=s.get("minimum_cell_size_multiplier", 1.0),
                fractional_coordinates=False, format=jax_md.partition.NeighborListFormat.Sparse,
                disable_cell_list=True).allocate(state.position, box=box)
        else:
            cv_nbrs = SimpleNamespace(reference_position=state.position)
        method = get_pysages_method(pysages_set_dict, nbrs=cv_nbrs, species=geo["species"], box=box,
                                    input_atoms=input_atoms)
        if pysages_result is not None:
            warn_restart_method_mismatch(method, pysages_result.method)

        def step_md_fn(i, carry):
            """perform_md's step over its carry; flash keeps no neighbour lists or k-grids."""
            return (_traced(apply_fn)(carry[0]),) + tuple(carry[1:])

        diverged = ("the dynamics diverged. Check the timestep, temperature, structure and the "
                    "bias (CV gradients).")

        def advance(st, k):
            """k steps under PySAGES, repeated from the last accepted result with wider tables
            if a step overflowed (the discarded attempt's CV rows moved to the discarded-cycles
            log); the energy at the last positions too."""
            nonlocal pysages_result
            for attempt in range(MAX_OVERFLOW_RETRIES + 1):
                if "pysages" not in eng.loops:          # a rebuild dropped PySAGES' compiled loop
                    reset_pysages_runner()
                    eng.loops["pysages"] = True
                context = create_pysages_interface_fns(st, box, step_md_fn, md_dt, None, ensemble=ensemble)
                cv_log_start = cv_log_size()
                result = run_pysages_cycle(method, pysages_result, context, k)
                last = result.snapshots[-1]
                if bool(jnp.isfinite(last.forces).all() & jnp.isfinite(last.positions).all()):
                    break
                discard_cv_rows(cv_log_start, f"{k} steps from step {current_cycle * md_steps}, "
                                f"attempt {attempt + 1}: discarded (non-finite forces)")
                if attempt == MAX_OVERFLOW_RETRIES:
                    raise RuntimeError(f"Flash: non-finite forces after {MAX_OVERFLOW_RETRIES} repeats of "
                                       f"the cycle with wider tables: {diverged}")
                recover = getattr(eng, "recover_unknown_overflow", eng.widen)
                if bool(jnp.isfinite(last.positions).all()):
                    # finite positions with non-finite forces: the engine's own call there
                    # widens its tables if they overflowed (and drops PySAGES' loop); still
                    # non-finite with wide enough tables, the dynamics diverged
                    if not bool(jnp.isfinite(ef(last.positions)[1]).all()):
                        raise RuntimeError(f"Flash: non-finite forces where the tables hold: {diverged}")
                    if "pysages" in eng.loops:      # the engine did not rebuild there
                        recover()
                else:
                    recover()  # an earlier step overflowed (or diverged)
                logger.info(f"Flash: tables widened (row {eng.K}, scratch {eng.maxh}); cycle repeated")
            pysages_result = result
            st = in_place(update_so3lr_after_pysages(result, init_fn, key, kT, md_dt, None, None,
                                                     ensemble=ensemble)[0])
            return st, ef(st.position)[0]
    del position, F0, W0

    unit_sys = units.metal_unit_system()
    # constraints: the temperature over 3N - N_c - 3 degrees of freedom (also the thermostat's)
    cons_dof = None if cons is None else cons.dof(remove_com=ensemble != "nvt-langevin" or _langevin_com_free(s))
    violation = None if cons is None or not cons.groups else jax.jit(cons.violation)
    worst = [0.0, 0.0]

    @jax.jit
    def _quantities_jit(st):
        ke = jax_md.quantity.kinetic_energy(momentum=st.momentum, mass=st.mass)
        if mc:
            h_no_pe = C.mc_invariant(st.set(energy=jnp.zeros((), sdt)), kT, P)
            return jnp.stack([ke, h_no_pe])
        if ensemble == "nvt":
            h_no_pe = nose_hoover_invariant(
                jax_md.simulate.nvt_nose_hoover_invariant, lambda R, **k: jnp.zeros((), sdt), st, kT
            )
            return jnp.stack([ke, h_no_pe])
        if npt:
            h_no_pe = nose_hoover_invariant(
                npt_invariant, _surrogate, st, kT, pressure=P, E=jnp.zeros((), sdt)
            )
            return jnp.stack([ke, h_no_pe])
        return jnp.stack([ke])

    def quantities(st, pe):
        pe_f = float(pe)
        vals = np.asarray(_quantities_jit(st), np.float64)
        ke_f = float(vals[0])
        dof = cons_dof if cons_dof is not None else active_temperature_dof(st, ensemble, mobile_dof=mobile_dof)
        temp_f = (2.0 * ke_f / dof) / unit_sys["temperature"]
        if violation is not None:
            dr, dv = violation(st.position, st.momentum, st.mass, st.box if mc else bx)
            worst[0], worst[1] = max(worst[0], float(dr)), max(worst[1], float(dv))
        h_f = float(vals[1]) + pe_f if len(vals) == 2 else ke_f + pe_f
        return ke_f, pe_f, h_f, temp_f

    def report(step, ke, pe, h, temp, per_step, *, timing_valid, sides=None):
        """Use the shared MD row and observer values, with this engine's physical cell."""
        if npt and sides is None:
            sides = cartesian(state)[1]
        report_md_row(reporter, step, ke, pe, h, temp, per_step, ensemble=ensemble,
                      npt_state=state if npt else None,
                      box=sides if npt else (None if vacuum else box),
                      timing_valid=timing_valid)

    # trajectory positions as perform_md writes them: fractional unless asked otherwise (or
    # with no box, or with PySAGES, which perform_md integrates in Cartesian coordinates)
    frac_out = not (vacuum or s.get("output_cartesian_positions") or s.get("enforce_cartesian_coordinates")
                    or pysages_set_dict is not None)
    odt = np.dtype(dtype)                       # in the model's precision, as perform_md writes them
    out_idx = s.get("output_atom_indices")
    hdf5_store = None
    if output_format == "hdf5":
        from so3lr import __version__
        numbers = np.asarray(atoms.get_atomic_numbers(), np.int32)
        hdf5_store = init_hdf5_store(
            save_to=output_file, batch_size=save_buffer,
            num_atoms=len(atoms) if out_idx is None else len(out_idx),
            num_box_entries=tuple(box.shape), exist_ok=overwrite, observables=[], num_features=None,
            so3lr_version=__version__, ensemble=ensemble, md_dt_fs=md_dt_ps * 1000.0, md_steps=md_steps,
            atomic_numbers=numbers if out_idx is None else numbers[out_idx],
            cell_a0=(np.zeros((3, 3)) if vacuum else np.diag(np.asarray(box))).astype(odt),
            input_file=s.get("input_file"),
            model_path=s.get("model_path"), dtype=odt, fractional_coordinates=frac_out)
        write_hdf5_masses(hdf5_store.datapath, atoms, out_idx)

    # perform_md's watchdog on the drift rate of the conserved quantity (meV/atom/ps),
    # measured from drift_warmup_ps on over at least drift_warmup_ps; warns once
    drift_threshold = float(s.get("energy_drift_threshold", 0.1))
    drift_warmup = float(s.get("drift_warmup_ps", 5.0))
    drift_ref, drift_warned = None, False

    logger.info(f"Starting MD simulation ({'CPU' if _cpu(s) else 'flash'} engine)...")
    if ensemble == 'nvt-langevin':
        logger.info('For NVT-Langevin, H is the total energy E, not a conserved quantity.')
    logger.info("Step\tE [eV]\tKE\tPE\tH\tTemp [K]" + ("\tP [bar] (xx,yy,zz)" if semi else "")
                + ("\tBox [A]" if npt else "") + "\ttime/step [s]")
    initial_ke, initial_pe, initial_h, initial_temp = quantities(state, e0)
    # constrained / MC runs abort if a cycle ends above BLOWUP_FACTOR times the run's temperature
    # (unconstrained runs keep perform_md's NaN/Inf-only check so both drivers match)
    blowup_T = (BLOWUP_FACTOR * max(float(s.get("md_T") or 0.0), float(s.get("init_T") or 0.0),
                                    float(initial_temp) if np.isfinite(initial_temp) else 0.0, 300.0)
                if (cmode != "none" or mc) else None)
    reporter.start_md(current_cycle * md_steps, md_cycles * md_steps, md_dt_ps * 1000.0)
    report(current_cycle * md_steps, initial_ke, initial_pe, initial_h, initial_temp, 0.0,
           timing_valid=False)
    positions, momenta, boxes, obs = [], [], [], {}
    total_time, timed = 0.0, 0
    last_checkpoint = None
    checkpointing = restart_save_path is not None or pysages_save_path is not None
    reporter.phase('Compiling', 'Warming up the first MD cycle')
    for cycle in range(md_cycles):
        t0 = time.time()
        try:
            state, pe = advance(state, md_steps)
        except CpuBoxLimitError as exc:
            if positions:
                if output_format == "hdf5":
                    positions, momenta, boxes, obs = write_to_hdf5(hdf5_store, momenta, positions, boxes, obs, out_idx)
                elif output_format == "extxyz":
                    positions, momenta, boxes, obs = write_to_extxyz(
                        output_file, atoms, boxes, momenta, positions, obs, out_idx,
                        fractional_coordinates=frac_out, append=append_extxyz, overwrite=overwrite)
                    append_extxyz = True
            if checkpointing and last_checkpoint != current_cycle:
                checkpoint_path = save_restart_checkpoints(
                    physical_state(state), cartesian(state)[1], current_cycle, ensemble=ensemble,
                    fractional_coordinates=frac, restart_save_path=restart_save_path,
                    pysages_result=pysages_result, restart_pysages_save_path=pysages_save_path,
                    respa_mf=respa_mf[0])
                last_checkpoint = current_cycle
                reporter.checkpoint(current_cycle * md_steps, checkpoint_path)
                logger.error(f"NPT stopped cleanly at step {current_cycle * md_steps} (restart saved to "
                             f"{checkpoint_path}): {exc}")
            else:
                logger.error(f"NPT stopped cleanly at step {current_cycle * md_steps}: {exc}")
            raise
        jax.block_until_ready(state.position)
        per_step = (time.time() - t0) / md_steps
        if cycle > 0:
            total_time, timed = total_time + per_step, timed + 1
        current_cycle += 1
        ke, pe, h, temp = quantities(state, pe)
        if not np.all(np.isfinite([ke, pe, temp])):
            raise RuntimeError("MD simulation diverged: NaN/Inf detected in energy or temperature.")
        reporter.phase('Running')
        R, L1 = cartesian(state)
        # advance returns only an accepted cycle, including any overflow retries.
        report(current_cycle * md_steps, ke, pe, h, temp, per_step, timing_valid=cycle > 0, sides=L1)
        if blowup_T is not None and temp > blowup_T:
            raise RuntimeError(f"MD simulation diverged: temperature {temp:.4g} K at step {current_cycle * md_steps} is "
                               f"above {blowup_T:.4g} K ({BLOWUP_FACTOR:g}x the run's temperature). Check the "
                               f"timestep, temperature and structure.")
        if ensemble != "nvt-langevin" and not mc and not drift_warned and np.isfinite(h) and h != 0.0:
            t_ps = current_cycle * md_steps * md_dt_ps
            if drift_ref is None:
                if t_ps >= drift_warmup:
                    drift_ref = (h, t_ps)
            elif t_ps - drift_ref[1] >= drift_warmup:
                window = t_ps - drift_ref[1]
                rate = (h - drift_ref[0]) / len(atoms) / window * 1000.0
                if abs(rate) > drift_threshold:
                    logger.warning(
                        f"Conserved-quantity drift {rate:+.3f} meV/atom/ps exceeds {drift_threshold:.3f} "
                        f"meV/atom/ps at step {current_cycle * md_steps} (measured over {window:.1f} ps after a "
                        f"{drift_warmup:.1f} ps warmup). This usually means the integration is unstable; "
                        f"consider a smaller timestep or float64 precision. (Set energy_drift_threshold "
                        f"[meV/atom/ps] to tune, or drift_warmup_ps to change the equilibration window; some "
                        f"drift early in the run is normal.)")
                    drift_warned = True
        positions.append(np.asarray(R / L1 if frac_out else R, odt))
        momenta.append(np.asarray(state.momentum, odt))
        boxes.append(np.asarray(L1, odt))            # orthorhombic: the box is its sides ([0]: none)
        if len(positions) >= save_buffer or cycle == md_cycles - 1:
            _log_constraints(cons, worst, state if mc else None)
            reporter.phase('Saving', 'Writing output files')
            if output_format == "hdf5":
                positions, momenta, boxes, obs = write_to_hdf5(hdf5_store, momenta, positions, boxes, obs, out_idx)
            elif output_format == "extxyz":
                positions, momenta, boxes, obs = write_to_extxyz(
                    output_file, atoms, boxes, momenta, positions, obs, out_idx,
                    fractional_coordinates=frac_out, append=append_extxyz, overwrite=overwrite)
                append_extxyz = True
            if checkpointing:
                checkpoint_path = save_restart_checkpoints(
                    physical_state(state), L1, current_cycle, ensemble=ensemble,
                    fractional_coordinates=frac, restart_save_path=restart_save_path,
                    pysages_result=pysages_result, restart_pysages_save_path=pysages_save_path,
                    respa_mf=respa_mf[0])
                last_checkpoint = current_cycle
                reporter.checkpoint(current_cycle * md_steps, checkpoint_path)
            reporter.phase('Running')
    if checkpointing and last_checkpoint != current_cycle:
        reporter.phase('Saving', 'Writing the final checkpoint')
        checkpoint_path = save_restart_checkpoints(
            physical_state(state), cartesian(state)[1], current_cycle, ensemble=ensemble,
            fractional_coordinates=frac, restart_save_path=restart_save_path,
            pysages_result=pysages_result, restart_pysages_save_path=pysages_save_path,
            respa_mf=respa_mf[0])
        reporter.checkpoint(current_cycle * md_steps, checkpoint_path)
    logger.info("Results saved to: " + str(Path(output_file)))
    if timed:
        logger.info(f"Average time per step: {total_time / timed:.2e} seconds")
        logger.info(f"Average time per atom per step: {total_time / timed / len(atoms):.2e} seconds")
