"""Whether the flash engine can run a task: settings, model, box (or none), device.

Imports no kernels, so ``so3lr_md.run_on_flash`` can decide cheaply and fall back without
touching Pallas. Every check fails closed: a setting or a model hyperparameter flash
does not know makes it decline (with the reason), rather than run something it might
not compute.

The tasks (``TASKS``): ``md`` (``so3lr nve|nvt|nvt-langevin|npt``), ``opt`` (``so3lr opt``),
``eval`` (``so3lr eval``: energies and forces only), ``ase`` (``calculator.FlashCalculator``) and
``tune`` (``so3lr tune-ewald``: PME or 4-node P3M electrostatics only).

``engine: cpu`` runs ``md`` and ``opt`` on the CPU engine instead (``so3lr.flash.cpu``: C++/OpenMP
kernels on the host, driven by the same MD and FIRE loops in ``so3lr.flash.md``), and ``ase``
(``So3lrEngine(engine="cpu")``, through ``md.SinglePoints``); ``cpu_problem`` says where it cannot.
"""
import dataclasses
import functools
import math
import os

import numpy as np

from so3lr.flash.cell import is_orthorhombic, numbers_of, spans_xy, widths
from so3lr.md_settings_validation import (
    normalize_constraints, normalize_npt_barostat, normalize_npt_coupling,
    normalize_respa_lr, normalize_verlet_skin)

# NPT: the cell grid is laid out for a box this much smaller, so the box moves without
# a compile (and is laid out again if it leaves the margin)
NPT_BOX_MARGIN = 0.03
# free space (no box): the least room (A) the atoms' size may grow by before the engine's box
# and long-range reach are laid out again; a quarter of the size where that is more
# (``vacuum_box``), so atoms that keep growing are laid out again a few times only
VACUUM_PAD = 10.0
# cells of the engine's grid, at most (its cell_start: 1 GiB): rc-wide cells fill a box up to
# 645 rc wide (2900 A at 4.5 A), the box free space lays out around atoms that span about
# 1500 A (1000 A long range) to 2300 A (12 A)
MAX_CELLS = 1 << 28
# a periodic box narrower than twice a cutoff: that range sums over the periodic images it
# reaches (``image_grid``), walking at most this many cells each way (a long-range cutoff far
# beyond the box, such as 1000 A, is left to the neighbour-list engine)
MAX_IMAGE_CELLS = 16
ENGINES = ("auto", "flash", "standard", "cpu")
# what engine cpu runs (so3lr md's ensembles and so3lr opt, on the flash engine's MD and FIRE loops;
# ase: So3lrEngine(engine="cpu"), through md.SinglePoints)
CPU_TASKS = ("md", "opt", "ase")
# the AMD GPUs (gfx targets) flash is tested on: the MI355X
ROCM_TARGETS = ("gfx950",)
FLASH_MODES = ("auto", "fast", "default", "lean", "leanest", "minimal")     # engine.MODES and auto
KERNELS = ("auto", "pallas", "cuda")      # flash_kernels: the CUDA kernels where they apply, Pallas, CUDA only
TASKS = ("md", "opt", "eval", "ase", "tune")
# what so3lr eval can take from the engine
EVAL_TARGETS = ("energy", "forces")
# so3lr eval builds (and compiles) an engine per set of atoms: auto takes this many at most
# (the neighbour-list model compiles once for the whole dataset); engine flash any number
EVAL_AUTO_ENGINES = 16

# settings flash honours (aliases included)
HANDLED = {
    "fixed_atom_indices",  # md.py holds them (rules: settings_problem)
    "input_file", "output_file", "log_file", "output_format", "overwrite", "output_atom_indices",
    "output_cartesian_positions", "enforce_cartesian_coordinates", "model", "model_path", "precision",
    "matmul_precision", "lr_cutoff", "dispersion_damping", "total_charge", "num_unpaired_electrons", "spin",
    "charge_embed_total_charge", "charge_equilibration_total_charge", "seed", "save_buffer", "md_dt", "dt",
    "md_T", "temperature", "init_T", "md_P", "pressure", "md_cycles", "md_steps", "ensemble",
    "nhc_chain_length", "nhc_chain", "nhc_steps", "nhc_thermo", "nhc_baro", "nhc_sy_steps", "npt_coupling",
    "langevin_removecmmotion", "langevin_thermo", "relax_before_run", "min_cycles", "min_steps",
    "min_start_dt", "min_max_dt", "min_n_min", "force_convergence", "force_conv", "kspace_electrostatics",
    "kspace_smearing", "kspace_spacing", "kspace_interp_nodes", "kspace_dispersion",
    "kspace_dispersion_smearing", "kspace_dispersion_spacing", "kspace_dispersion_interp_nodes",
    "kspace_remove_net_force", "restart_load_path", "restart_save_path", "restart_reset", "energy_drift_threshold", "drift_warmup_ps",
    "engine", "flash_mode", "flash_mixed", "flash_devices", "flash_kernels", "md_precision",
    "do_enhanced_sampling", "pysages_input", "restart_pysages_load_path", "restart_pysages_save_path",
    "buffer_size_multiplier_sr", "buffer_sr",       # the coordinationnumber CV's neighbour list
    "hydrogen_mass",       # md.py repartitions the masses (so3lr.hydrogen_mass)
    "hydrogen_mass_scope",  # all H, or all but water's (so3lr.hydrogen_mass)
    "constraints", "npt_barostat", "mc_barostat_interval",     # constraints.py (rules: settings_problem)
    "mc_energy_kernels",   # the MC barostat's energies on strict kernels or the MD steps' (md.py)
    "verlet_skin",         # exact Verlet neighbor-list skin on CUDA flash kernels (md.py / engine.py)
    "respa_lr",            # single-VJP symplectic r-RESPA long-range/PME splitting (md.py / engine.py)
}
# settings that only concern the neighbour-list engine, other commands sharing a settings
# file (eval, tune-ewald), or act only together with a declined setting below (the
# cylinder parameters with cylinder_restraint_enabled); the fixed atoms' constraint mode acts
# only in NPT, which flash declines with fixed atoms (settings_problem validates its spelling)
IRRELEVANT = {
    "buffer_size_multiplier_lr", "buffer_lr", "minimum_cell_size_multiplier", "jit_compile", "datafile",
    "save_to", "targets", "batch_size", "accuracy", "cutoff_lo", "cutoff_hi", "cutoff_it",
    "dispersion_damping_lo", "dispersion_damping_hi", "dispersion_damping_it", "mesh_lo", "mesh_hi",
    "nodes_lo", "nodes_hi", "ns_lo", "ns_hi", "smear_lo", "smear_hi", "smear_it", "help",
    "fixed_atom_constraint",
    "cylinder_restraint_atom_indices", "cylinder_restraint_axis", "cylinder_restraint_axis_origin",
    "cylinder_restraint_radius", "cylinder_restraint_force_constant", "cylinder_restraint_axial_min",
    "cylinder_restraint_axial_max", "cylinder_restraint_axial_force_constant",
}
# settings flash does not implement: it declines when one is active
UNSUPPORTED = {
    "cylinder_restraint_enabled": "cylindrical restraint",
    "observables": "observables", "observable": "observables",
    "atom_mask_path": "fixed atoms from a mask file (give fixed_atom_indices)",
    "mobile_atom_indices": "mobile_atom_indices (give fixed_atom_indices)",
    "dispersion_tail_correction": "the dispersion tail correction",
    "kspace_npt_cycles": "re-tuning the PME mesh every so many cycles (kspace_npt_cycles)",
}

# the model hyperparameters the kernels are written for (so3lr-tauri-s/m/l 2602 and 2606); the
# sizes below may vary; any other key, or any other value, makes flash decline (a key a model
# leaves out counts as the model builder's default, UNSET, or as missing)
ARCHITECTURE = {
    "legacy_so3lr_bool": False,
    "activation_fn": "silu", "energy_activation_fn": "silu", "cutoff_fn": "phys",
    "radial_basis_fn": "bernstein", "num_features_head": 32,
    "qk_non_linearity": "identity", "qk_norm": True, "layer_normalization_1": True,
    "layer_normalization_2": False, "residual_mlp_1": True, "residual_mlp_2": False,
    "message_normalization": "avg_num_neighbors", "use_charge_embed": True, "use_spin_embed": True,
    "use_final_bias_bool": False, "use_residual_scalars": True, "use_rms_norm": True,
    "zbl_repulsion_bool": True, "input_convention": "positions", "energy_learn_atomic_type_scales": True,
    "energy_learn_atomic_type_shifts": True, "electrostatic_energy_kspace_do_ewald_bool": False,
    "electrostatic_energy_kspace_interp_nodes": None,
}
# the legacy so3lr (legacy_so3lr_bool): the same attention; LayerNorm after the attention and
# the exchange, no q/k norm or residual scalars, a bias on the energy head (ZBL repulsion
# and one ratio head for both dispersion ratios come with the flag)
LEGACY_ARCHITECTURE = dict(
    {k: v for k, v in ARCHITECTURE.items() if not k.startswith("electrostatic_energy_kspace")},
    legacy_so3lr_bool=True, qk_norm=False, use_rms_norm=False, use_residual_scalars=False,
    layer_normalization_2=True, use_final_bias_bool=True)
# what so3lr's model builder takes for these when a model does not set them
UNSET = {"legacy_so3lr_bool": False, "qk_norm": False, "use_rms_norm": False, "use_residual_scalars": False}
# the free-atom dispersion tables (loader.load_params passes them to the kernels as arrays)
DISPERSION_REFS = (None, "vv", "ts")
# (degrees, heads, features) checked against the neighbour-list potential: one head per
# degree entry, 32 features each (so3lr-tauri-s/m, and so3lr-tauri-l with each degree twice)
SHAPES = {((1, 2, 3, 4), 4, 128), ((1, 1, 2, 2, 3, 3, 4, 4), 8, 256)}
SIZES = {
    "cutoff", "num_layers", "num_radial_basis_fn", "energy_regression_dim", "electrostatic_energy_bool",
    "electrostatic_energy_scale", "dispersion_energy_bool", "dispersion_energy_scale", "cutoff_lr",
    "cutoff_lr_damping", "dispersion_energy_cutoff_lr_damping",
    # initialisation only
    "layers_behave_like_identity_fn_at_init", "output_is_zero_at_init",
}


def _off(value):
    return value is None or value is False or (hasattr(value, "__len__") and len(value) == 0)


def validate_options(settings):
    """Raise on an engine, flash_mode, flash_kernels or flash_devices value flash does not take
    (a settings file bypasses the CLI's choices)."""
    for key, allowed in (("engine", ENGINES), ("flash_mode", FLASH_MODES), ("flash_kernels", KERNELS)):
        if settings.get(key) is not None and settings[key] not in allowed:
            raise ValueError(f"{key} must be one of {', '.join(allowed)} (received {settings[key]!r})")
    n = settings.get("flash_devices")
    if n is not None and (isinstance(n, bool) or not isinstance(n, int) or n < 1):
        raise ValueError(f"flash_devices must be a positive integer (received {n!r})")
    if (n or 1) > 1 and (settings.get("engine") or "auto") in ("auto", "flash"):
        # several GPUs run the jitted fast mode (the staged modes are for one GPU's most atoms)
        if (settings.get("flash_mode") or "auto") not in ("auto", "fast"):
            raise ValueError(f"flash_devices {n} runs flash_mode fast, not {settings['flash_mode']}")
        # asked for: an error here, not a fall back to the neighbour-list engine on one
        import jax
        if n > len(jax.local_devices()):
            raise ValueError(f"flash_devices {n}: only {len(jax.local_devices())} visible")


def reserve_gpu(settings, task="md"):
    """Let XLA take 97% of the GPU (unless set) when flash may run these settings and this
    model: its largest systems need nearly all of it. Called before JAX starts, so before
    the structure is read: a run that falls back for its structure still reserves it."""
    if ((settings.get("engine") or "auto") in ("auto", "flash") and settings_problem(settings, task) is None
            and model_problem(settings.get("model_path")) is None):
        # several GPUs: room outside XLA's pool for NCCL's buffers
        n = settings.get("flash_devices")
        several = isinstance(n, int) and n > 1          # validate_options rejects other values
        os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90" if several else "0.97")


def prepare_cpu_engine(settings):
    """For ``engine: cpu``, before JAX starts (the CLI calls it before the command's display,
    whose logger imports jax_md): JAX on its CPU backend (``JAX_PLATFORMS=cpu`` and JAX's
    jax_platforms unless JAX_PLATFORMS is set: the kernels are registered for the CPU only, and
    the MD state then stays on the host), one glibc malloc arena
    (``so3lr.flash.cpp.single_arena``: without it each call's scratch is mmapped and munmapped
    again, ~40% of an MD step), the process's pages interleaved over its NUMA nodes where
    there are several (``so3lr.flash.cpp.numa_interleave``, by the input's atoms) and JAX's
    persistent compilation cache where ``$SO3LR_CPU_COMPILE_CACHE`` asks for it. Other engines:
    nothing."""
    if settings.get("engine") != "cpu":
        return
    platform = "JAX_PLATFORMS" not in os.environ
    if platform:
        os.environ["JAX_PLATFORMS"] = "cpu"
    from so3lr.flash.cpp import compile_cache, jax_started, numa_interleave, single_arena
    single_arena()
    path = settings.get("input_file")
    numa_interleave(None if not path else lambda: _structure_atoms(path))   # lazy: skipped when gates exit early
    if platform:            # JAX reads $JAX_PLATFORMS when it is imported: also where it already was
        import jax
        if not jax_started():
            jax.config.update("jax_platforms", "cpu")
    compile_cache()


def _structure_atoms(path):
    """The atom count of the structure in path, or None, before JAX starts: an xyz file's first
    line, else ASE's read of the last frame for a file under 8 MiB (a larger one is no small system)."""
    try:
        if not path or not os.path.isfile(path):
            return None
        if str(path).lower().endswith((".xyz", ".extxyz")):
            with open(path) as f:
                return int(f.readline().split()[0])
        if os.path.getsize(path) < 8 << 20:
            from ase.io import read
            return len(read(path, index=-1))
    except Exception:           # unreadable here: the run reports it where it reads the file
        return None
    return None


class CpuBoxLimitError(ValueError):
    """The box does not satisfy the CPU engine's minimum-image limits."""


def cpu_box_problem(box, cutoff, lr_cutoff):
    """Why the CPU engine cannot take this box (3x3 lattice vectors as rows, or 3 orthorhombic
    side lengths; None: free space), or None: it takes boxes of any shape at least twice the
    larger cutoff across, between every pair of opposite faces (its rows keep one image of each
    partner, the minimum image)."""
    if box is None:
        return None
    arr = np.asarray(box, np.float64)
    if not np.all(np.isfinite(arr)):
        return "the box has non-finite entries"
    if arr.shape != (3,) and not is_orthorhombic(arr):
        arr = arr.reshape(3, 3)
        if np.linalg.matrix_rank(arr) < 3:
            return "the box's lattice vectors span less than three dimensions"
        try:
            L = np.array(widths(numbers_of(arr)))
        except ValueError as exc:                    # a side that is not positive
            return str(exc)
        size = f"the box ({', '.join(f'{v:g}' for v in L)} A between its faces)"
    else:
        L = arr if arr.shape == (3,) else np.diag(arr.reshape(3, 3))
        size = f"the box ({', '.join(f'{v:g}' for v in L)} A)"
        if L.min() <= 0.0:
            return f"{size} has non-positive side lengths"
    reach = max(float(cutoff), float(lr_cutoff))
    if L.min() < 2.0 * reach:
        return f"{size} is under twice the long-range cutoff ({reach:g} A) across (the minimum image)"
    return None


_TASK_NAMES = {"eval": "so3lr eval", "tune": "so3lr tune-ewald"}


def cpu_problem(settings, atoms, task="md"):
    """Why the CPU engine (``engine: cpu``) cannot run task (one of TASKS) on atoms, a structure
    or a list of them (None if it can). It runs ``so3lr md`` and ``so3lr opt`` (CPU_TASKS) through
    the flash engine's MD and FIRE loops, and So3lrEngine's single points (``ase``,
    ``md.SinglePoints``), so the settings, model and NPT checks are flash's
    (``settings_problem``, ``model_problem``); then its own limits: no enhanced sampling (PySAGES
    runs inside flash's jitted loop, and the CPU engine is called from Python a step at a time),
    one node's CPUs, boxes at least twice the larger cutoff across (in NPT with NPT_BOX_MARGIN to
    spare; tilted ones as ``tilted_problem`` says) or no box, and a C++ compiler for its kernels."""
    if task not in CPU_TASKS:
        return (f"it runs so3lr md (nve, nvt, nvt-langevin, npt) and so3lr opt, not {_TASK_NAMES.get(task, task)} "
                f"(from Python: So3lrEngine(numbers, engine='cpu'))")
    problem = settings_problem(settings, task)
    if problem:
        return problem
    if not _off(settings.get("do_enhanced_sampling")):
        return "it has no enhanced sampling (PySAGES runs inside the flash engine's jitted loop)"
    if int(settings.get("flash_devices") or 1) > 1:
        return "it runs on the CPUs of one node (flash_devices is the flash engine's)"
    if task == "md" and normalize_verlet_skin(settings.get("verlet_skin")) is not None:
        return "verlet_skin requires CUDA flash kernels, not the CPU engine"
    if task == "md" and normalize_respa_lr(settings.get("respa_lr")) > 1:
        return "respa_lr requires the GPU flash engine, not the CPU engine"
    if task == "ase":
        import jax
        if jax.default_backend() != "cpu":
            return (f"it runs on JAX's CPU backend, and this process's default is "
                    f"{jax.default_backend()} (set JAX_PLATFORMS=cpu)")
    problem = model_problem(settings.get("model_path"))
    if problem:
        return problem
    frames = atoms if isinstance(atoms, (list, tuple)) else [atoms]
    problem = frames_problem(settings, frames, cpu_structure_problem)
    if problem:
        return problem
    from so3lr.flash import cpp
    return cpp.problem()


def cpu_structure_problem(settings, atoms, rc):
    """Why the CPU engine cannot take this structure, or the restart's box (None if it can); rc:
    the model's cutoff. Free space as for flash (``vacuum_problem``), a box as ``cpu_box_problem``
    takes it (one that is not orthorhombic for what flash runs in it: ``tilted_problem``)."""
    if in_vacuum(atoms):
        return vacuum_problem(settings) or (None if len(atoms) else "it has no atoms")
    problem = _periodic_problem(atoms)
    if problem:
        return problem
    cell = _run_box(settings, atoms.cell[:])
    return ((None if is_orthorhombic(cell) else tilted_problem(settings, cell))
            or cpu_box_problem(cell, rc, float(settings.get("lr_cutoff") or 12.0)))


def settings_problem(settings, task="md"):
    """Why flash cannot run these settings for task (one of TASKS; None if it can)."""
    if task not in TASKS:
        raise ValueError(f"task must be one of {', '.join(TASKS)} (received {task!r})")
    s = settings
    ens = s.get("ensemble")
    if task == "md" and ens not in ("nve", "nvt", "nvt-langevin", "npt"):
        return f"it runs nve, nvt, nvt-langevin and npt, not {ens}"
    if task == "tune":
        if s.get("kspace_electrostatics") not in ("pme", "p3m"):
            return f"it tunes PME/P3M, not {s.get('kspace_electrostatics') or 'cutoff dispersion'}"
        if int(s.get("nodes_lo") or 4) != 4 or int(s.get("nodes_hi") or 4) != 4:
            return f"its {s['kspace_electrostatics'].upper()} tunes with 4 nodes"
    if task == "eval":
        other = [t for t in _targets(s.get("targets")) if t not in EVAL_TARGETS]
        if other:
            return f"it evaluates {' and '.join(EVAL_TARGETS)}, not {', '.join(other)}"
    if s.get("lr_cutoff", 12.0) is None:
        return "it needs a long-range cutoff"
    kspace = s.get("kspace_electrostatics") or s.get("kspace_dispersion")
    for key, value in s.items():
        if key in UNSUPPORTED:
            # the tail correction and the mesh re-tuning act only in NPT (the re-tuning
            # only with k-space); perform_md re-tunes every 100 cycles when the key is
            # absent, flash whenever the box leaves its margin
            npt_only = key in ("dispersion_tail_correction", "kspace_npt_cycles")
            idle = (npt_only and ens != "npt") or (key == "kspace_npt_cycles" and not kspace)
            if not _off(value) and not idle:
                return f"it has no {UNSUPPORTED[key]}"
        elif key not in HANDLED and key not in IRRELEVANT and not _off(value):
            return f"it does not know the setting {key!r}"
    mode = s.get("fixed_atom_constraint")
    if mode is not None and str(mode).strip().lower().replace("-", "_") not in ("cartesian_anchor", "fractional"):
        return f"it does not know fixed_atom_constraint {mode!r}"   # perform_md raises
    if not _off(s.get("fixed_atom_indices")):
        # md.py puts held atoms back after every step of nve / nvt / nvt-langevin; the NPT box moves
        # them, and flash's minimiser (so3lr opt, the relaxation before MD) does not hold them
        if task != "md":
            return f"it holds atoms fixed only in MD, not in {task}"
        if ens == "npt":
            return "it holds atoms fixed only in nve, nvt and nvt-langevin (the NPT box moves them)"
        if s.get("relax_before_run", True) and not s.get("restart_load_path"):
            return "it holds fixed atoms only without the relaxation before MD (relax_before_run: false)"
    if not _off(s.get("do_enhanced_sampling")):
        # enhanced sampling is an MD setting: opt, eval and ase decline it as they did
        # before flash ran PySAGES, so their engine choice does not change
        if task != "md":
            return "it has no enhanced sampling"
        # PySAGES runs the MD step inside its own jitted loop: the jitted fast mode on one
        # GPU, in nvt or nve (flash's NPT runs each step from Python); and in a periodic box
        # (vacuum_problem)
        if ens not in ("nvt", "nve"):
            return f"its enhanced sampling runs nvt and nve, not {ens}"
        if (s.get("flash_mode") or "auto") not in ("auto", "fast"):
            return f"its enhanced sampling runs flash_mode fast, not {s.get('flash_mode')}"
        if int(s.get("flash_devices") or 1) > 1:
            return "its enhanced sampling runs on one GPU"
    if ens == "npt":
        try:
            normalize_npt_coupling(s.get("npt_coupling") or "isotropic")    # isotropic or semi-isotropic
        except ValueError:
            return f"its NPT is isotropic or semi-isotropic, not {s.get('npt_coupling')}"
    # constraints and the Monte Carlo barostat (md.py with constraints.py; the neighbour-list
    # engine refuses them, so these are errors rather than a fall back): one GPU, no enhanced
    # sampling or fixed atoms, an isotropic barostat
    cmode = normalize_constraints(s.get("constraints")) if task == "md" else "none"
    mc_baro = (task == "md" and ens == "npt" and normalize_npt_barostat(s) == "mc")
    cons_or_mc = f"constraints {cmode}" if cmode != "none" else ("npt_barostat mc" if mc_baro else None)
    if cons_or_mc:
        if not _off(s.get("do_enhanced_sampling")):
            return f"its {cons_or_mc} does not run with enhanced sampling"
        if int(s.get("flash_devices") or 1) > 1:
            return f"its {cons_or_mc} runs on one GPU (flash_devices 1)"
        if not _off(s.get("fixed_atom_indices")):
            return f"its {cons_or_mc} does not run with fixed atoms"
        if ens == "npt" and normalize_npt_coupling(s.get("npt_coupling") or "isotropic") != "isotropic":
            return f"its {cons_or_mc} runs isotropic NPT (the Monte Carlo barostat), not {s.get('npt_coupling')}"
    # exact Verlet neighbor-list skin (CUDA flash kernels, jitted fast mode, single or multi-GPU)
    skin = normalize_verlet_skin(s.get("verlet_skin")) if task == "md" else None
    if skin is not None:
        if not _off(s.get("do_enhanced_sampling")):
            return "its verlet_skin does not run with enhanced sampling"
        if (s.get("flash_kernels") or "auto") == "pallas":
            return "its verlet_skin requires CUDA kernels (flash_kernels auto or cuda)"
        if (s.get("flash_mode") or "auto") not in ("auto", "fast"):
            return f"its verlet_skin runs flash_mode fast, not {s.get('flash_mode')}"
    # single-VJP symplectic r-RESPA long-range/PME splitting (jitted fast mode, single or multi-GPU)
    respa = normalize_respa_lr(s.get("respa_lr")) if task == "md" else 1
    if respa > 1:
        if not _off(s.get("do_enhanced_sampling")):
            return "its respa_lr does not run with enhanced sampling"
        if int(s.get("flash_devices") or 1) > 1 and (s.get("flash_kernels") or "auto") == "pallas":
            return "its multi-GPU respa_lr requires CUDA kernels (flash_kernels auto or cuda)"
        if not _off(s.get("fixed_atom_indices")):
            return "its respa_lr does not run with fixed atoms"
        if (s.get("flash_mode") or "auto") not in ("auto", "fast"):
            return f"its respa_lr runs flash_mode fast, not {s.get('flash_mode')}"
        if ens == "npt" and not mc_baro:
            return "its respa_lr in NPT requires npt_barostat mc (MTK needs the full virial every step)"
    for key, nodes, allowed in (("kspace_electrostatics", "kspace_interp_nodes", ("pme", "p3m")),
                                ("kspace_dispersion", "kspace_dispersion_interp_nodes", ("pme",))):
        method = s.get(key)
        if method is not None and method not in allowed:
            supported = " and ".join(m.upper() for m in allowed)
            return f"it supports {supported}, not {method} ({key})"
        if method and int(s.get(nodes) or 4) != 4:
            return f"its {method.upper()} interpolates with 4 nodes, not {s.get(nodes)}"
    if ens == "npt" and not _jax_md_keeps_dudv():
        return "its NPT needs a jax-md whose NPT state carries dUdV from the previous step"
    return None


def _targets(targets):
    """so3lr eval's targets, a comma-separated string or a sequence, as a list."""
    if isinstance(targets, str):
        targets = targets.split(",")
    return [t.strip() for t in targets or () if t.strip()]


def _jax_md_keeps_dudv():
    """Flash's NPT finds each step's box and positions by running the jax-md step with
    zero force and strain derivative, which holds only if the step's first half uses
    the previous step's dUdV from the state (the jax-md pinned by so3lr does)."""
    import jax_md
    return "dUdV" in {f.name for f in dataclasses.fields(jax_md.simulate.NPTNoseHooverState)}


def model_problem(model_path):
    """Why flash cannot evaluate this model (None if it can)."""
    from so3lr.model_registry import resolve_model
    spec = resolve_model(model_path)
    from so3lr.model_config import load_model_config
    model = load_model_config(spec.dir)["model"]
    arch = LEGACY_ARCHITECTURE if model.get("legacy_so3lr_bool") is True else ARCHITECTURE
    shape = (tuple(model.get("degrees") or ()), model.get("num_heads"), model.get("num_features"))
    if shape not in SHAPES:
        return (f"its kernels are written for degrees, heads and features {sorted(SHAPES)} "
                f"({spec.dir.name} has {shape})")
    for key, value in model.items():
        if key in ("degrees", "num_heads", "num_features"):
            continue
        if key in arch:
            if value != arch[key]:
                return f"its kernels are written for {key} = {arch[key]!r} ({spec.dir.name} has {value!r})"
        elif key == "dispersion_ref":
            if value not in DISPERSION_REFS:
                return f"it does not know the table dispersion_ref = {value!r} ({spec.dir.name})"
        elif key not in SIZES:
            return f"it does not know the model hyperparameter {key!r} ({spec.dir.name})"
    missing = [k for k in arch if k not in model and (k not in UNSET or UNSET[k] != arch[k])]
    if missing:
        return f"{spec.dir.name} does not set {missing[0]!r}"
    return None


def cell_grid(L, rc, rc_lr):
    """The finest cell grid for a box L (its three sides, or a tilted cell's six numbers,
    ``cell.py``), as (cells per side, kc), or None: cells at least rc wide, between their
    faces (the short-range search looks one cell out), and
    2 kc + 1 cells per side, kc the cells the long range reaches each way (so its walk
    visits no cell twice). Where rc-wide cells leave too few per side, wider ones that
    need a shorter reach are taken."""
    L = widths(L)
    for k in range(max(int(math.ceil(rc_lr / rc)), 1), 0, -1):
        nc = [int(math.floor(v / max(rc, rc_lr / k))) for v in L]
        if min(nc) < 3:
            continue
        kc = max(int(math.ceil(rc_lr / (v / n))) for v, n in zip(L, nc))
        if min(nc) >= 2 * kc + 1:
            return nc, kc
    return None


def image_grid(L, rc, rc_lr):
    """The cell grid of a box the minimum image cannot take (where ``cell_grid`` has
    none), as (cells per side, kc, ks), or None: cells at least rc wide (one where the side
    is narrower), the long range walking kc cells each way through every periodic image it
    reaches, and the short range ks (0 where every side is at least 2 rc: the minimum
    image with two cells a side); None where kc or ks would be more than MAX_IMAGE_CELLS.
    A tilted cell's widths (``cell.widths``) stand for its sides."""
    L = widths(L)
    nc = [max(int(math.floor(v / rc)), 1) for v in L]
    kc = max(int(math.ceil(rc_lr / (v / n))) for v, n in zip(L, nc))
    ks = 0 if min(L) >= 2.0 * rc else max(int(math.ceil(rc / (v / n))) for v, n in zip(L, nc))
    return (nc, kc, ks) if max(kc, ks) <= MAX_IMAGE_CELLS else None


def layout(L, rc, rc_lr, images=True):
    """(cells per side, kc, images, ks) for a box L, or None: the
    minimum image's grid (``cell_grid``, images False, ks 0) where it exists, else (images
    allowed) the periodic images' (``image_grid``, images True)."""
    grid = cell_grid(L, rc, rc_lr)
    if grid is not None:
        return (*grid, False, 0)
    grid = image_grid(L, rc, rc_lr) if images else None
    return None if grid is None else (*grid[:2], True, grid[2])


def grid_problem(L, rc, rc_lr, images=True, n=0):
    """Why the engine cannot lay out a box L for n atoms (None if it
    can): ``box_problem``, then its cell grid (``layout``) must have fewer than MAX_CELLS
    cells, and with the short range over the periodic images each neighbour entry (an atom
    and its image, n (2 ks + 1)^3 of them) must fit an int32. The engine raises it when it
    lays out a box (``_layout``)."""
    problem = box_problem(L, rc, rc_lr, images)
    if problem:
        return problem
    grid = layout(L, rc, rc_lr, images)
    if grid is not None and math.prod(grid[0]) >= MAX_CELLS:
        return (f"box {_shown(L, 0)} too large for the cell grid "
                f"({' x '.join(map(str, grid[0]))} cells, 2^{MAX_CELLS.bit_length() - 1} or more)")
    if grid is not None and n * (2 * grid[3] + 1) ** 3 >= 2 ** 31:
        return (f"box {_shown(L)}: {n} atoms and their periodic images overflow the "
                f"neighbour rows' int32 entries (a larger box)")
    return None


def _shown(L, digits=2):
    """A box as the messages name it: its sides, and the widths of a tilted one."""
    def nums(v):
        return [(round(x, digits) if digits else round(x)) if math.isfinite(x) else x for x in v]
    return f"{nums(L)} A" if len(L) == 3 else f"with {nums(widths(L))} A between its faces"


def box_problem(L, rc, rc_lr, images=True):
    """Why the engine cannot take a box L (None if it can). Where every side (a tilted
    cell's widths, ``cell.widths``) is at least 2 rc_lr and the cell grid (``cell_grid``)
    exists, both ranges take the minimum image; otherwise (images) they sum over the periodic images
    (``image_grid``). Free space's box (images False) is always the minimum image's."""
    if not all(math.isfinite(v) for v in L) or min(L[:3]) <= 0.0:
        shown = [round(v, 2) if math.isfinite(v) else v for v in L]
        return f"box {shown} A must have finite positive sides"
    if not images:
        if min(widths(L)) < 2.0 * max(rc, rc_lr):
            return f"box {_shown(L)} narrower than twice the cutoff {max(rc, rc_lr)} A"
        if cell_grid(L, rc, rc_lr) is None:
            return f"box {_shown(L)} too small for the cell grid"
        return None
    if layout(L, rc, rc_lr) is None:
        return (f"box {_shown(L)} too small for its cutoffs {rc}, {rc_lr} A (the "
                f"periodic images' walk takes at most {MAX_IMAGE_CELLS} cells each way)")
    return None


def in_vacuum(atoms):
    """Whether atoms are in free space, as perform_md takes them: not periodic, or periodic
    with no cell."""
    return not atoms.pbc.any() or (atoms.pbc.all() and not np.any(atoms.cell[:]))


def vacuum_size(R, xp=np):
    """Twice the largest distance of positions R from their centroid: no two atoms are
    farther apart, and it stays the same as they move together (xp: numpy or jax.numpy)."""
    d = R - R.mean(0)
    return 2.0 * xp.sqrt(xp.max(xp.sum(d * d, -1)))


def vacuum_box(size, rc, rc_lr):
    """(cube side, long-range reach) the engine takes free space in, for atoms of
    ``vacuum_size`` size with room to grow by (``VACUUM_PAD``): the reach takes every pair
    within rc_lr (every pair, when the atoms are smaller than that), and the periodic box
    is so wide that no atom is within the reach of another's image (``vacuum_fits``), and
    wide enough for the cell grid."""
    pad = max(VACUUM_PAD, 0.25 * size)
    reach = min(rc_lr, size + pad)
    L = size + pad + max(rc, reach)
    while box_problem([L] * 3, rc, reach, images=False):
        L += 0.25 * rc
    return L, reach


def vacuum_fits(size, L, rc, rc_lr, reach):
    """Whether atoms of size (``vacuum_size``) compute as in free space in the box L with
    the long-range reach (``vacuum_box``): every image is farther than both cutoffs (rc,
    the reach), and the reach takes every pair within rc_lr."""
    ok = size <= L - max(rc, reach)
    return ok if reach >= rc_lr else ok & (size <= reach)


def vacuum_problem(settings):
    """Why flash cannot run these settings in free space (None if it can)."""
    if not _off(settings.get("do_enhanced_sampling")):
        # PySAGES runs a whole cycle inside its own loop, where perform_md_flash widens the
        # engine's tables but cannot lay out free space's box again when the atoms outgrow
        # it, and the coordinationnumber CV's neighbour list needs a periodic box: the
        # neighbour-list engine runs these, as it did before flash took free space
        return "its enhanced sampling needs a box"
    if settings.get("ensemble") == "npt":
        return "its NPT needs a box"
    for key in ("kspace_electrostatics", "kspace_dispersion"):
        if settings.get(key):
            return f"its k-space ({key}) needs a box"
    if _restart_box(settings) is not None:
        return "the restart has a box and the structure none"
    return None


def _restart_box(settings):
    """The box a restart starts in (its checkpoint's), None with no restart or no box."""
    if not settings.get("restart_load_path"):
        return None
    with np.load(settings["restart_load_path"]) as saved:
        box = np.asarray(saved["box"]) if "box" in saved.files else None
    return box if box is not None and np.any(box) else None


def _periodic_problem(atoms):
    """Why a structure with a box is not one the engines take (None if it is): periodic in all
    three directions."""
    if not atoms.pbc.all():
        return "it needs a box periodic in all three directions, or no box"
    cell = np.asarray(atoms.cell[:], np.float64)
    if not np.isfinite(cell).all():
        return "the box has non-finite entries"
    if atoms.cell.rank < 3:
        return "it needs a box periodic in all three directions, or no box"
    return None


def _run_box(settings, cell):
    """The box (lattice vectors as rows) the engine must take for a run from a structure of this
    cell: the cell, or the restart's own box (a restart starts in it), NPT_BOX_MARGIN smaller in
    NPT (the box may shrink by that before the engine is laid out again)."""
    box = _restart_box(settings)
    if box is not None:                          # its sides, or jax-md's matrix (vectors as columns)
        cell = box.T if box.ndim == 2 else np.diag(np.broadcast_to(box.reshape(-1), (3,)))
    return np.asarray(cell, np.float64) * (1.0 - (NPT_BOX_MARGIN if settings.get("ensemble") == "npt" else 0.0))


def _span(atoms):
    """The ``vacuum_size`` of atoms, NaN with none (or with a position not finite)."""
    R = np.asarray(atoms.get_positions(), np.float64)
    return float(vacuum_size(R)) if len(R) else math.nan


def structure_problem(settings, atoms, rc):
    """Why flash cannot take this structure, or the restart's box (None if it can); rc: the
    model's cutoff (``model_cutoff``). A structure in free space (``in_vacuum``) runs in a
    box the engine lays out around it (``vacuum_box``), whose cell grid one atom far from
    the rest (a dimer translated apart) makes too large."""
    rc_lr = float(settings.get("lr_cutoff") or 12.0)
    if in_vacuum(atoms):
        problem = vacuum_problem(settings)
        if problem:
            return problem
        if not len(atoms):
            return "it has no atoms"
        size = _span(atoms)
        if not math.isfinite(size):
            return "its positions are not all finite"
        L, reach = vacuum_box(size, rc, rc_lr)
        problem = grid_problem([L] * 3, rc, reach, images=False)
        if problem:
            return f"its atoms span {size:.0f} A (one far from the rest?), a free-space {problem}"
        return None
    problem = _periodic_problem(atoms)
    if problem:
        return problem
    cell = _run_box(settings, np.asarray(atoms.cell[:]))
    if not is_orthorhombic(cell):
        problem = tilted_problem(settings, cell)
        if problem:
            return problem
    try:
        run_L = numbers_of(cell)
    except ValueError as exc:                    # a side that is not positive
        return str(exc)
    problem = grid_problem(run_L, rc, rc_lr, n=len(atoms))
    if problem:
        return problem
    skin = normalize_verlet_skin(settings.get("verlet_skin"))
    if skin is not None and settings.get("ensemble") is not None and min(widths(run_L)) < 3.0 * (rc + skin):
        return (f"verlet_skin {skin:g} A needs box widths of at least 3 * (rc + skin) = "
                f"{3.0 * (rc + skin):.2f} A (smallest with NPT margin: {min(widths(run_L)):.2f} A)")
    return None


def tilted_problem(settings, cell):
    """Why flash and the CPU engine cannot run these settings in a box (lattice vectors as rows) that
    is not orthorhombic with its sides along x, y and z (None if they can): single points,
    relaxation and MD, on one GPU or the CPU."""
    needs = "needs an orthorhombic box, its sides along x, y and z"
    cmode = normalize_constraints(settings.get("constraints"))
    if cmode != "none":
        return f"constraints {cmode} {needs}"
    if settings.get("ensemble") == "npt" and normalize_npt_barostat(settings) == "mc":
        return f"npt_barostat mc {needs}"
    if (settings.get("ensemble") == "npt" and not spans_xy(cell)
            and normalize_npt_coupling(settings.get("npt_coupling") or "isotropic") == "semi-isotropic"):
        return "its semi-isotropic NPT scales x and y together: the box's a and b must lie in the xy plane"
    if int(settings.get("flash_devices") or 1) > 1:
        return f"running on several GPUs (flash_devices) {needs}"
    if settings.get("ensemble") is not None and not _off(settings.get("do_enhanced_sampling")):
        return f"its enhanced sampling {needs}"
    return None


@functools.cache
def is_rocm():
    """Whether JAX runs on AMD's ROCm (HIP) here."""
    import jax
    try:
        version = str(jax.devices()[0].client.platform_version).lower()
    except Exception:
        return False
    return "rocm" in version or "hip" in version


def device_problem():
    """Why this process has no GPU the kernels (Pallas-Triton) run on, or None."""
    import jax
    try:
        dev = jax.devices()[0]
    except Exception as exc:                     # no backend at all
        return f"no JAX device ({exc})"
    if dev.platform != "gpu":
        return f"its kernels run on NVIDIA and AMD GPUs, and this process has {dev.platform}"
    cc = getattr(dev, "compute_capability", None)
    if is_rocm():
        # as measured on the MI355X: XLA's command buffers off (HIP graph capture fails)
        if str(cc).split(":")[0] not in ROCM_TARGETS:
            return f"on AMD its kernels are tested on {', '.join(ROCM_TARGETS)} (MI355X), and this GPU is {cc}"
        if "--xla_gpu_enable_command_buffer=" not in os.environ.get("XLA_FLAGS", ""):
            return 'on AMD it needs XLA_FLAGS="--xla_gpu_enable_command_buffer=" (set before JAX starts)'
        return None
    try:
        if cc is not None and float(cc) < 8.0:
            return f"its kernels are tested on compute capability 8.0 and newer (A100, H100), and this GPU is {cc}"
    except ValueError:
        return f"it does not know this GPU (compute capability {cc!r})"
    return None


def model_cutoff(model_path):
    """The model's short-range cutoff in A."""
    from so3lr.model_config import load_model_config
    from so3lr.model_registry import resolve_model
    return float(load_model_config(resolve_model(model_path).dir)["model"]["cutoff"])


def frames_problem(settings, frames, structure=None):
    """Why flash (or ``structure``'s engine: ``cpu_structure_problem``) cannot take one of these
    structures (None if it can take them all): each distinct box checked once, and in free space
    each structure that spans more than those before it (the box laid out around the atoms grows
    with their span)."""
    structure = structure or structure_problem
    rc, seen, widest = model_cutoff(settings.get("model_path")), set(), -1.0
    for i, atoms in enumerate(frames):
        if in_vacuum(atoms):
            span = _span(atoms)
            if span <= widest:                           # NaN is checked (and declined)
                continue
            widest = span
        else:
            key = (tuple(bool(p) for p in atoms.pbc), np.asarray(atoms.cell[:]).tobytes())
            if key in seen:
                continue
            seen.add(key)
        problem = structure(settings, atoms, rc)
        if problem:
            return problem if len(frames) == 1 else f"structure {i}: {problem}"
    return None


def flash_problem(settings, atoms, task="md"):
    """Why the flash engine cannot run task (one of TASKS) on atoms, a structure or a list of
    them (None if it can): the settings, the model and the structures first (no device
    needed), then the device."""
    frames = atoms if isinstance(atoms, (list, tuple)) else [atoms]
    return (settings_problem(settings, task) or model_problem(settings.get("model_path"))
            or frames_problem(settings, frames) or _tune_problem(frames, task)
            or _engines_problem(settings, frames, task) or device_problem())


def _tune_problem(frames, task):
    """Why so3lr tune-ewald does not run on flash for these structures: its error estimates are
    for the sides of an orthorhombic box."""
    if task == "tune" and any(not in_vacuum(atoms) and not is_orthorhombic(atoms.cell[:]) for atoms in frames):
        return "tune-ewald needs an orthorhombic box, its sides along x, y and z"
    return None


def _engines_problem(settings, frames, task):
    """Why auto does not run so3lr eval on flash for these structures: too many engines."""
    if task != "eval" or (settings.get("engine") or "auto") != "auto":
        return None
    n = len({atoms.numbers.tobytes() for atoms in frames})
    if n > EVAL_AUTO_ENGINES:
        return (f"the structures have more than {EVAL_AUTO_ENGINES} different sets of atoms, an engine "
                f"to build and compile for each (auto takes up to {EVAL_AUTO_ENGINES}; --engine flash "
                f"runs any number)")
    return None
