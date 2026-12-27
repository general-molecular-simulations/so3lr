"""Command line interfaces for SO3LR."""
import os
import sys
import time
import yaml
import click
from so3lr import kspace_defaults as _KS
import difflib
import logging
import warnings
import platform

from contextlib import chdir, contextmanager
from pathlib import Path
from typing import Dict, Optional, Any, Callable

from .. import __version__
# Import-cheap by design (no JAX): `so3lr --help` builds the --strategy
# choices from this table at import time, and run_fine_tuning resolves the
# same table into parameter keys, so the two cannot drift apart.
from ..finetuning_strategies import FINETUNING_STRATEGY_NAMES, REMOVED_FINETUNING_STRATEGIES
from ..md_observables import MD_OBSERVABLES
from ..md_settings_validation import (
    DEFAULT_PRECISION, DEFAULT_PRESSURE, PRECISIONS, load_settings_yaml, normalize_respa_lr,
    normalize_verlet_skin, resolve_ensemble, validate_md_counts)
from ..flash.check import ENGINES, FLASH_MODES, KERNELS, prepare_cpu_engine, reserve_gpu
from ..flash.many import MD as MANY_MD, OPT as MANY_OPT     # so3lr many's defaults (it imports the stdlib only)
# Import-cheap (standard library only); the --model help is built from it so the
# listed names and the default cannot go stale when a release lands.
from ..model_registry import DEFAULT_MODEL, available_models
from .help import GroupedCommand, NVT_EXAMPLE, format_overview
from .setup_physics import AUTO_KSPACE_METHOD, PME_LR_CUTOFF, PME_SMEARING, PME_SPACING, REAL_SPACE_LR_CUTOFF
from . import presentation
from .formatting import show_command as show_argument

MODEL_HELP = (f"Model to use: a bundled name ({', '.join(available_models())}) "
              f"or a path to a custom MLFF model directory. [default: {DEFAULT_MODEL}]")

# NOTE: heavy imports (jax, and the so3lr_eval/finetune/train/md/tune_ewald
# submodules, which pull in jax/flax/jax-md/glp/orbax) are deferred so that
# `so3lr --help` / `so3lr <cmd> --help` stay fast and do not trigger JAX
# initialization. The thin wrappers below import the real implementation lazily
# on first call, keeping every call site unchanged.
def setup_logger(*args, **kwargs):
    from .so3lr_md import setup_logger as _f
    return _f(*args, **kwargs)


def run(*args, **kwargs):
    from .so3lr_md import run as _f
    return _f(*args, **kwargs)


def perform_min(*args, **kwargs):
    from .so3lr_md import perform_min as _f
    return _f(*args, **kwargs)


def evaluate_so3lr_on(*args, **kwargs):
    from .so3lr_eval import evaluate_so3lr_on as _f
    return _f(*args, **kwargs)


def finetune_so3lr(*args, **kwargs):
    from .so3lr_finetune import finetune_so3lr as _f
    return _f(*args, **kwargs)


def train_so3lr(*args, **kwargs):
    from .so3lr_train import train_so3lr as _f
    return _f(*args, **kwargs)


def tune(*args, **kwargs):
    from .tune_ewald import tune as _f
    return _f(*args, **kwargs)

# Get logger
logger = logging.getLogger("SO3LR")

# ASCII art banner
SO3LR_ASCII = """
  ███████╗ ██████╗ ██████╗ ██╗     ██████╗ 
  ██╔════╝██╔═══██╗╚════██╗██║     ██╔══██╗
  ███████╗██║   ██║ █████╔╝██║     ██████╔╝
  ╚════██║██║   ██║ ╚═══██╗██║     ██╔══██╗
  ███████║╚██████╔╝██████╔╝███████╗██║  ██║
  ╚══════╝ ╚═════╝ ╚═════╝ ╚══════╝╚═╝  ╚═╝
"""



@contextmanager
def _command_display(settings, *, failure, log_file, record=False, **info):
    """Every command's live display, the log file with its banner, and the traceback kept in
    the log when the command fails. MD, opt and training record a run journal for so3lr show
    (record=True); eval and tuning have no graphs to follow."""
    with presentation.run_display(settings, record=record) as reporter:
        logger_ready = False
        try:
            if info:
                reporter.update_info(**info)
            setup_logger(log_file)
            logger_ready = True
            logger.info(log_banner())
            if record and reporter.journal.active:
                logger.info(f'Run journal: {reporter.journal.path}')
                logger.info(f'Watch live: so3lr show {show_argument(reporter.journal.path)}')
            yield reporter
        except Exception as exc:
            _record_run_failure(exc, failure, log_file if logger_ready else None)
            raise


def log_banner():
    """The log file's header: the block logo, then which version wrote the log and when."""
    from datetime import datetime
    return f"{SO3LR_ASCII}  ◆ SO3LR TAURI · v{__version__} · {datetime.now():%Y-%m-%d %H:%M}\n"


# Ignore FutureWarnings or warnings that do not affect the model's performance
warnings.filterwarnings("ignore", message="scatter inputs have incompatible types")
warnings.filterwarnings("ignore", message="Explicitly requested dtype.*truncated")
warnings.filterwarnings("ignore", category=SyntaxWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)


def get_hardware_info():
    """Detect and print information about the computing hardware being used.

    Checks if JAX is using GPU or CPU and prints relevant device properties.
    """
    import jax
    try:
        backend = jax.default_backend()
        devices = jax.local_devices(backend=backend)
    except RuntimeError as exc:
        logger.warning(f"Unable to query JAX hardware details: {exc}")
        logger.info("JAX default backend:       unavailable")
        logger.info("Number of devices:         unavailable")
        logger.info("Proceeding without device diagnostics.")
        logger.info("=" * 60)
        return

    logger.info(f"JAX default backend:       {backend}")
    logger.info(f"Number of devices:         {len(devices)}")
    presentation.get_reporter().update_info(
        devices=[getattr(device, 'device_kind', str(device)) for device in devices])

    if backend == "cpu":
        # Get CPU info
        logger.info(f"Processor:                 {platform.processor()}")
        logger.info(f"CPU cores:                 {os.cpu_count()}")

        # XLA CPU devices
        for i, device in enumerate(devices):
            logger.info(f"Device {i}:                    {device}")

    elif backend in ["gpu", "cuda", "rocm"]:
        # Running on GPU
        # Check all devices
        for i, device in enumerate(devices):
            # Get device memory
            try:
                mem_info = device.memory_stats()
                mem_available = mem_info.get('bytes_available', 'unknown')
                mem_total = mem_info.get('bytes_total', 'unknown')

                if mem_total != 'unknown' and mem_available != 'unknown':
                    mem_used = mem_total - mem_available
                    mem_used_gb = mem_used / (1024**3)
                    mem_total_gb = mem_total / (1024**3)
                    mem_str = f"{mem_used_gb:.2f}GB / {mem_total_gb:.2f}GB"
                else:
                    mem_str = "unknown"

                logger.info(f"Device {i}:                  {device}")
                logger.info(f"Memory usage:              {mem_str}")
            except Exception:  # a bare except would swallow the run display's TerminationSignal
                logger.info(f"Device {i}:                {device}")
                logger.info(
                    "Memory usage:               Unable to retrieve memory info")

    else:
        # Other backends like TPU
        logger.info(f"Running on {backend} devices:")
        for i, device in enumerate(devices):
            logger.info(f"Device {i}:                {device}")
    logger.info("=" * 60)


# Default settings
DEFAULT_LR_CUTOFF = REAL_SPACE_LR_CUTOFF  # Angstrom
DEFAULT_SEED = 52
DEFAULT_TOTAL_CHARGE = 0
DEFAULT_SPIN = 0  # number of unpaired electrons (multiplicity - 1)
DEFAULT_DISPERSION_DAMPING = 2.0  # Angstrom
DEFAULT_BUFFER_MULTIPLIER = 1.25
DEFAULT_SAVE_BUFFER = 50
DEFAULT_TIMESTEP = 0.5  # femtoseconds
DEFAULT_TEMPERATURE = 300  # Kelvin

# Nose-Hoover chain parameters
DEFAULT_MD_CYCLES = 100
DEFAULT_MD_STEPS_PER_CYCLE = 100
DEFAULT_NHC_CHAIN_LENGTH = 3
DEFAULT_NHC_INTEGRATION_STEPS = 2
DEFAULT_NHC_THERMO = 100.0  # thermostat damping parameter multiplier, i.e. Tdamp = dt * DEFAULT_NHC_THERMO
DEFAULT_NHC_BARO = 1000.0  # barostat damping parameter multiplier, i.e. Pdamp = dt * DEFAULT_NHC_BARO

# Langevin thermostat parameters
DEFAULT_LANGEVIN_REMOVECMMOTION = True
DEFAULT_LANGEVIN_THERMO = 1.0

# Geometry optimization parameters with FIRE
# More details here: https://jax-md.readthedocs.io/en/main/jax_md.minimize.html#jax_md.minimize.fire_descent
DEFAULT_MIN_CYCLES = 10
DEFAULT_MIN_STEPS = 10
DEFAULT_MIN_START_DT = 0.05
DEFAULT_MIN_MAX_DT = 0.1
DEFAULT_MIN_N_MIN = 2
DEFAULT_SUZUKI_YOSHIDA_STEPS = 3

# K-space electrostatics parameters
DEFAULT_KSPACE_SMEARING = _KS.DEFAULT_KSPACE_SMEARING
DEFAULT_KSPACE_SPACING = _KS.DEFAULT_KSPACE_SPACING
DEFAULT_KSPACE_INTERP_NODES = _KS.DEFAULT_KSPACE_INTERP_NODES

# Additional parameters
DEFAULT_OBSERVABLES = ()

def infer_output_format(output_file):
    """Determine output format based on file extension. Returns 'extxyz' for
    None/empty input (caller is expected to supply an actual filename later)."""
    if not output_file:
        return 'extxyz'
    if output_file.endswith('.hdf5') or output_file.endswith('.h5'):
        return 'hdf5'
    elif output_file.endswith('.xyz') or output_file.endswith('.extxyz'):
        return 'extxyz'
    else:
        logger.warning(f"Unknown output extension for {output_file}, defaulting to extxyz format")
        return 'extxyz'


def _format_runtime(seconds: float) -> str:
    """Adaptive runtime formatter for the end-of-run 'Total runtime' line.

    The legacy 'X.XX seconds (Y.YY hours)' format made the hours figure useless
    for typical minute-scale MD runs (and the seconds figure useless for
    multi-hour training jobs). Pick a unit pair appropriate to the magnitude:
    s+ms below 1 min, m+s below 1 h, h+m at or above 1 h.
    """
    if seconds < 60.0:
        total_ms = int(round(seconds * 1000))
        s, ms = divmod(total_ms, 1000)
        return f"{s} s {ms} ms"
    if seconds < 3600.0:
        total_s = int(round(seconds))
        m, s = divmod(total_s, 60)
        return f"{m} m {s} s"
    total_s = int(round(seconds))
    h, rem = divmod(total_s, 3600)
    m = rem // 60
    return f"{h} h {m} m"


# ============================================================================
# Decorator factories for common CLI options
# ============================================================================

def _validate_model_choice(ctx, param, value):
    """Click callback: resolve ``--model`` at parse time so typos fail fast.

    A typo like ``--model so3lr-x`` used to fail 20-40 s into JAX / orbax
    initialisation. By calling :func:`so3lr.model_registry.resolve_model` here we
    surface unknown-name / missing-path errors before any heavy import, and add
    a ``difflib`` did-you-mean over the bundled-model list.

    Returns ``value`` unchanged on success (including ``None``, which downstream
    code interprets as the default model). Re-raises any resolution failure as
    :class:`click.BadParameter` so Click prints a clean, traceback-free error
    alongside the offending option.
    """
    if value is None:
        return value
    # model_registry is intentionally JAX-free (stdlib imports only), so this
    # import is safe to do during Click parsing without forcing a slow init.
    from ..model_registry import available_models, resolve_model
    try:
        resolve_model(value)
    except FileNotFoundError:
        names = available_models()
        suggestions = difflib.get_close_matches(str(value), names, n=3, cutoff=0.5)
        msg = (
            f"Model '{value}' is not a bundled name and no such directory exists. "
            f"Bundled names: {', '.join(names)}."
        )
        if suggestions:
            msg += f" Did you mean: {', '.join(suggestions)}?"
        raise click.BadParameter(msg, ctx=ctx, param=param)
    return value


def common_io_options(*,
                      output_help='Save the trajectory as .xyz, .extxyz, .h5 or .hdf5. '
                                  '[default: <input stem>_<ensemble>.xyz]',
                      log_help='Write a run log. [default: <output stem>.log, next to the trajectory]',
                      overwrite_help='Replace existing output files. [default: refuse]') -> Callable:
    """Share file flags while describing what each command writes."""
    def decorate(f):
        f = click.option('--input', '--input_file', 'input_file', type=click.Path(exists=True, dir_okay=False),
                         help='Read the starting structure (any ASE-readable format).')(f)
        f = click.option('--output', '--output_file', 'output_file', type=click.Path(), help=output_help)(f)
        f = click.option('--log-file', default=None, type=click.Path(), help=log_help)(f)
        return click.option('--overwrite/--no-overwrite', 'overwrite', default=False, help=overwrite_help)(f)
    return decorate


PRECISION_HELP = ('float32 or float64 throughout, or mixed: a float32 model around a float64 MD state '
                  '(positions, momenta, box, energy sums), whose displacements are formed in float64. '
                  f'[default: {DEFAULT_PRECISION}]')


def common_model_options(f: Callable) -> Callable:
    """Common model options for all commands."""
    f = click.option('--model', '--model_path', '--model-path', 'model_path', type=str, default=None,
                     callback=_validate_model_choice, help=MODEL_HELP)(f)
    f = click.option('--precision', default=DEFAULT_PRECISION, type=click.Choice(PRECISIONS), help=PRECISION_HELP)(f)
    f = click.option('--lr-cutoff', default=DEFAULT_LR_CUTOFF, type=float,
                     help=f'Long-range (real-space) cutoff distance in Å. With k-space electrostatics and '
                          f'dispersion (the default for periodic structures) it defaults to {PME_LR_CUTOFF:g} Å '
                          f'with a {PME_SMEARING:g} Å smearing and {PME_SPACING:g} Å mesh, or to a cutoff and '
                          f'mesh that fit a smaller cell; for gas-phase / non-periodic systems use '
                          f'--lr-cutoff 100 so the long-range electrostatics and dispersion are not '
                          f'artificially truncated. [default: {PME_LR_CUTOFF:g} with k-space, '
                          f'{DEFAULT_LR_CUTOFF:g} otherwise, and for the original so3lr model, which keeps '
                          f'real space on periodic structures]')(f)
    f = click.option('--dispersion-damping', 'dispersion_damping', default=DEFAULT_DISPERSION_DAMPING, type=float,
                     help=f'Dispersion interactions start to switch off at (lr_cutoff - dispersion_damping) Å. [default: {DEFAULT_DISPERSION_DAMPING}]')(f)
    f = click.option('--buffer-sr', default=DEFAULT_BUFFER_MULTIPLIER, type=float,
                     help=f'Buffer size multiplier for short-range interactions. [default: {DEFAULT_BUFFER_MULTIPLIER}]')(f)
    f = click.option('--buffer-lr', default=DEFAULT_BUFFER_MULTIPLIER, type=float,
                     help=f'Buffer size multiplier for long-range interactions. [default: {DEFAULT_BUFFER_MULTIPLIER}]')(f)
    f = click.option('--total-charge', default=DEFAULT_TOTAL_CHARGE, type=int,
                     help=f'Total charge of the system. [default: {DEFAULT_TOTAL_CHARGE}]')(f)
    f = click.option('--charge-embed-total-charge', 'charge_embed_total_charge',
                     default=None, type=float,
                     help='Total charge seen by the charge EMBEDDING. Unset '
                          '(default) follows --total-charge; 0 embeds a neutral '
                          'system. [default: follow --total-charge]')(f)
    f = click.option('--charge-equilibration-total-charge',
                     'charge_equilibration_total_charge',
                     default=None, type=float,
                     help='Total charge that charge EQUILIBRATION conserves to. '
                          'Unset (default) follows --total-charge; 0 conserves to '
                          'neutral. Independent of --charge-embed-total-charge. '
                          '[default: follow --total-charge]')(f)
    f = click.option('--spin', 'num_unpaired_electrons', default=DEFAULT_SPIN, type=int,
                     help=f'Spin: number of unpaired electrons (multiplicity - 1; equivalently, multiplicity = spin + 1). [default: {DEFAULT_SPIN}]')(f)
    return f


def common_md_options(f: Callable) -> Callable:
    """Common MD options shared by all ensemble commands."""
    f = click.option('--save-buffer', default=DEFAULT_SAVE_BUFFER, type=click.IntRange(min=1),
                     help=f'Number of frames to buffer before writing. [default: {DEFAULT_SAVE_BUFFER}]')(f)
    f = click.option('--temperature', default=DEFAULT_TEMPERATURE, type=float,
                     help=f'Simulation temperature in Kelvin. [default: {DEFAULT_TEMPERATURE}]')(f)
    f = click.option('--dt', default=DEFAULT_TIMESTEP, type=click.FloatRange(min=0, min_open=True),
                     help=f'Time per step in fs. [default: {DEFAULT_TIMESTEP}]')(f)
    f = click.option('--md-cycles', default=DEFAULT_MD_CYCLES, type=click.IntRange(min=1),
                     help=f'Number of cycles to run. Save one frame per completed cycle. [default: {DEFAULT_MD_CYCLES}]')(f)
    f = click.option('--md-steps', default=DEFAULT_MD_STEPS_PER_CYCLE, type=click.IntRange(min=1),
                     help=f'Steps per cycle. Frame interval in fs = --dt × --md-steps. [default: {DEFAULT_MD_STEPS_PER_CYCLE}]')(f)
    f = click.option('--restart-save', type=click.Path(), default=None,
                     help='Path to save restart data.')(f)
    f = click.option('--restart-load', type=click.Path(exists=True, dir_okay=False), default=None,
                     help='Path to load restart data from a previous run.')(f)
    f = click.option('--relax/--no-relax', default=True,
                     help='Perform geometry relaxation before MD. [default: enabled]')(f)
    f = click.option('--force-conv', default=None, type=float,
                     help='Force convergence criterion in eV/Å for initial relaxation. [default: None]')(f)
    f = click.option('--seed', default=DEFAULT_SEED, type=int,
                     help=f'Random seed for MD. [default: {DEFAULT_SEED}]')(f)
    f = click.option('--observable', default=DEFAULT_OBSERVABLES, multiple=True,
                     type=click.Choice(list(MD_OBSERVABLES)), metavar='NAME',
                     help='Compute and save an observable during MD. Repeat to save several. '
                          f'Choose from {", ".join(MD_OBSERVABLES)}. '
                          'The names zbl_repulsion (legacy so3lr) and nlh_repulsion '
                          '(so3lr-tauri-s/m/l) are the same quantity under the two '
                          'model generations\' output keys. [default: none]')(f)
    f = click.option('--verlet-skin', 'verlet_skin', default=None, type=click.FloatRange(min=0.0),
                     help='Exact Verlet neighbor-list skin in Å (flash CUDA kernels, single GPU; e.g. 0.8): '
                          'caches sorted short-range skin lists and rebuilds automatically on displacement or '
                          'box drift (exact neighbor set; forces match a fresh build up to float rounding). '
                          '0 or omitted: off. [default: off]')(f)
    f = click.option('--respa-lr', 'respa_lr', default=None, type=click.IntRange(min=1),
                     help='Single-VJP symplectic r-RESPA interval for long-range + PME forces (flash GPU engine, '
                          'single GPU; e.g. 2, 3, 4; requires --md-steps divisible by --respa-lr; NVE/NVT/Langevin). '
                          '1 or omitted: off. [default: 1]')(f)
    f = click.option('--help', '-h', is_flag=True, help='Show command help.')(f)
    return f


def thermostat_options(f: Callable) -> Callable:
    """Nose-Hoover thermostat options for NVT/NPT ensembles."""
    f = click.option('--nhc-chain', default=DEFAULT_NHC_CHAIN_LENGTH, type=int,
                     help=f'Length of the Nose-Hoover thermostat chain. [default: {DEFAULT_NHC_CHAIN_LENGTH}]')(f)
    f = click.option('--nhc-steps', default=DEFAULT_NHC_INTEGRATION_STEPS, type=int,
                     help=f'Number of integration steps per MD step. [default: {DEFAULT_NHC_INTEGRATION_STEPS}]')(f)
    f = click.option('--nhc-thermo', default=DEFAULT_NHC_THERMO, type=float,
                     help=f'Thermostat damping factor (tau = dt * nhc_thermo). [default: {DEFAULT_NHC_THERMO}]')(f)
    f = click.option('--nhc-sy-steps', default=DEFAULT_SUZUKI_YOSHIDA_STEPS, type=int,
                     help=f'Number of Suzuki-Yoshida integration steps. [default: {DEFAULT_SUZUKI_YOSHIDA_STEPS}]')(f)
    return f


def barostat_options(f: Callable) -> Callable:
    """Nose-Hoover barostat options for NPT ensemble."""
    f = click.option('--pressure', default=DEFAULT_PRESSURE, type=float,
                     help=f'Simulation pressure in bar. [default: {DEFAULT_PRESSURE}]')(f)
    f = click.option('--nhc-baro', default=DEFAULT_NHC_BARO, type=float,
                     help=f'Barostat damping factor (tau = dt * nhc_baro). [default: {DEFAULT_NHC_BARO}]')(f)
    return f


def langevin_options(f: Callable) -> Callable:
    """Langevin thermostat options for NVT-Langevin ensemble.
    Note: The friction coefficient gamma is computed as gamma = 1.0 / (md_dt * langevin_thermo).
    langevin_thermo is a dimensionless timescale parameter, not gamma itself."""
    f = click.option('--langevin-removecmmotion', default=DEFAULT_LANGEVIN_REMOVECMMOTION, type=bool,
                     help=f'Remove center of mass motion. [default: {DEFAULT_LANGEVIN_REMOVECMMOTION}]')(f)
    f = click.option('--langevin-thermo', default=DEFAULT_LANGEVIN_THERMO, type=float,
                     help=f'Langevin timescale parameter (gamma = 1.0 / (md_dt * langevin_thermo)). [default: {DEFAULT_LANGEVIN_THERMO}]')(f)
    return f


def flash_options(f: Optional[Callable] = None, *, allow_cpu: bool = True) -> Callable:
    """The engine: SO3LR-Flash (millions of atoms) or the neighbour-list potential."""
    def decorator(fn: Callable) -> Callable:
        choices = list(ENGINES) if allow_cpu else [e for e in ENGINES if e != 'cpu']
        fn = click.option('--engine', 'engine', default='auto', type=click.Choice(choices),
                          help='auto: the flash engine (GPU kernels with their own cell grid and '
                               'no per-edge arrays: 2.5x faster, and tens of millions of atoms on one '
                               'GPU) whenever it computes what the other options ask for -- an NVIDIA '
                               'GPU or an AMD MI355X, a periodic orthorhombic box or none (gas phase), '
                               'real-space long range or PME/P3M, '
                               'so3lr-tauri-s/m/l or the legacy so3lr; for MD nve/nvt/nvt-langevin/isotropic or '
                               'semi-isotropic npt, for eval the targets energy and forces -- else the neighbour-list potential; the '
                               'log says which and why. flash or standard forces one.'
                               + (' cpu (md and opt): the CPU engine, '
                                  'C++/OpenMP kernels on the host (orthorhombic boxes at least twice the cutoff across or none, '
                                  'real space or PME/P3M; built with the system C++ compiler on first use, GCC 11 or newer), '
                                  'usually much faster than the neighbour-list potential on CPU-only nodes.' if allow_cpu else '')
                               + ' [default: auto]')(fn)
        fn = click.option('--flash-mode', 'flash_mode', default='auto',
                          type=click.Choice(list(FLASH_MODES)),
                          help='SO3LR-Flash memory mode, fastest first; auto picks the fastest that fits. '
                               '[default: auto]')(fn)
        fn = click.option('--flash-mixed/--no-flash-mixed', 'flash_mixed', default=None,
                          help='Deprecated: --precision mixed (on) or float32 (off).')(fn)
        fn = click.option('--flash-kernels', 'flash_kernels', default='auto',
                          type=click.Choice(list(KERNELS)),
                          help='SO3LR-Flash kernels: cuda (so3lr-tauri-s/m/l and so3lr, fast mode, a GPU of compute '
                               'capability 8.0 or newer with nvcc: tensor-core attention, 3x faster, built on first '
                               'use) or pallas (Triton, any GPU); auto takes cuda where it applies, else pallas, and '
                               'says which. [default: auto]')(fn)
        fn = click.option('--flash-devices', 'flash_devices', default=1, type=click.IntRange(min=1),
                          help='SO3LR-Flash on this many GPUs of the node: each computes an equal share '
                               'of the atoms, for systems that fit on one GPU but should run faster. '
                               '[default: 1]')(fn)
        return fn
    return decorator(f) if f is not None else decorator


def _kspace_auto_help(key):
    """Help for the 'auto' default of the k-space option for key (AUTO_KSPACE_METHOD)."""
    return (f'auto: {AUTO_KSPACE_METHOD[key].upper()} for a periodic structure (none for the original '
            'so3lr model), none (real space only) otherwise; none turns it off. [default: auto]')


def _kspace_electrostatics(automatic: bool) -> Callable:
    """Reciprocal-space electrostatics options (MD, opt, eval). automatic: the 'auto' default
    (P3M for periodic structures) and 'none'; tune-ewald keeps an explicit method, where
    unset means tuning the cutoff."""
    choices, default, suffix = ((['auto', 'none'], 'auto', '; ' + _kspace_auto_help('kspace_electrostatics'))
                                if automatic
                                else ([], None, '. [default: None]'))

    def decorate(f):
        f = click.option('--kspace-electrostatics', 'kspace_electrostatics', default=default,
                         type=click.Choice(choices + ['ewald', 'pme', 'p3m'], case_sensitive=False),
                         help='K-space method for long-range electrostatics: "ewald", "pme" or "p3m"' + suffix)(f)
        f = click.option('--kspace-smearing', 'kspace_smearing', default=DEFAULT_KSPACE_SMEARING, type=float,
                         help='Smearing width for k-space summation in Å. ' + (
                             f'[default: {PME_SMEARING:g}]' if automatic else f'[default: {DEFAULT_KSPACE_SMEARING}]'))(f)
        f = click.option('--kspace-spacing', 'kspace_spacing', default=DEFAULT_KSPACE_SPACING, type=float,
                         help='Grid spacing for k-space summation in Å. ' + (
                             f'[default: {PME_SPACING:g}, 1 for cutoffs below {_KS.MIN_DIRECT_LR_CUTOFF:g} Å; '
                             f'{PME_SPACING / PME_SMEARING:g} × a given smearing]' if automatic
                             else f'[default: {DEFAULT_KSPACE_SPACING}]'))(f)
        f = click.option('--kspace-interp-nodes', 'kspace_interp_nodes', default=DEFAULT_KSPACE_INTERP_NODES, type=int,
                         help=f'Number of interpolation nodes for PME/P3M. [default: {DEFAULT_KSPACE_INTERP_NODES}]')(f)
        return f
    return decorate


def _kspace(automatic: bool) -> Callable:
    """K-space electrostatics options for MD: the shared set plus NPT re-tuning."""
    def decorate(f):
        f = _kspace_electrostatics(automatic)(f)
        return click.option('--kspace-npt-cycles', 'kspace_npt_cycles', default=None, type=click.IntRange(min=1),
                            help='Frequency (in MD cycles) to re-tune k-space grid in NPT. [default: None]')(f)
    return decorate


kspace_electrostatics_options = _kspace_electrostatics(automatic=True)
kspace_options = _kspace(automatic=True)


def kspace_dispersion_options(f: Callable) -> Callable:
    """Reciprocal-space dispersion for periodic systems."""
    f = click.option('--kspace-dispersion', 'kspace_dispersion', default='auto',
                     type=click.Choice(['auto', 'none', 'ewald', 'pme'], case_sensitive=False),
                     help='K-space method for long-range dispersion: "ewald" or "pme"; '
                          + _kspace_auto_help('kspace_dispersion'))(f)
    f = click.option('--kspace-dispersion-smearing', 'kspace_dispersion_smearing',
                     default=_KS.DEFAULT_KSPACE_DISPERSION_SMEARING, type=float,
                     help=f'Smearing width for k-space dispersion in Å. [default: {_KS.DEFAULT_KSPACE_DISPERSION_SMEARING}]')(f)
    f = click.option('--kspace-dispersion-spacing', 'kspace_dispersion_spacing',
                     default=_KS.DEFAULT_KSPACE_DISPERSION_SPACING, type=float,
                     help=f'Grid spacing for k-space dispersion in Å. [default: {_KS.DEFAULT_KSPACE_DISPERSION_SPACING}]')(f)
    f = click.option('--kspace-dispersion-interp-nodes', 'kspace_dispersion_interp_nodes',
                     default=_KS.DEFAULT_KSPACE_DISPERSION_INTERP_NODES, type=int,
                     help=f'Interpolation nodes for PME dispersion. [default: {_KS.DEFAULT_KSPACE_DISPERSION_INTERP_NODES}]')(f)
    return f


# Top-level display options that may also follow the subcommand (`so3lr nvt --input x.xyz -q`);
# no subcommand defines an option of these names.
_HOISTED_OPTIONS = ('display', 'verbose', 'quiet', 'no_color')


def _hoist_display_options(group, args):
    """Move the group's display options written after the subcommand in front of it."""
    options = [param for param in group.params if isinstance(param, click.Option)]
    takes_value = {name for param in options if not param.is_flag for name in param.opts}
    hoisted = {name for param in options if param.name in _HOISTED_OPTIONS for name in param.opts}
    index = 0
    while index < len(args) and args[index] not in group.commands:
        if args[index] == '--':
            return args
        index += 2 if args[index] in takes_value else 1
    if index >= len(args):
        return args
    moved, rest = [], []
    tail = iter(args[index + 1:])
    for arg in tail:
        name = arg.partition('=')[0]
        if arg == '--':
            rest += [arg, *tail]
        elif name in hoisted or (arg[:1] == '-' and arg[1:2] != '-' and len(arg) > 2
                                 and all(f'-{flag}' in hoisted for flag in arg[1:])):   # -qv
            moved += [arg, next(tail, '')] if arg in takes_value else [arg]
        else:
            rest.append(arg)
    return [*args[:index], *moved, args[index], *rest]


class CustomCommandClass(click.Group):
    """Generated help, with shared option grouping for every subcommand."""

    command_class = GroupedCommand

    def format_help(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        format_overview(self, ctx, formatter, __version__)

    def parse_args(self, ctx: click.Context, args):
        return super().parse_args(ctx, _hoist_display_options(self, list(args)))


def _help_or_require_input(help_requested, **required_options):
    """Keep bare-command help, but do not silently accept incomplete launchers."""
    missing = [option for option, value in required_options.items() if not value]
    if not help_requested and not missing:
        return False
    ctx = click.get_current_context()
    supplied = any(ctx.get_parameter_source(name) == click.core.ParameterSource.COMMANDLINE
                   for name in ctx.params)
    if help_requested or not supplied:
        click.echo(ctx.get_help())
        return True
    label = 'option' if len(missing) == 1 else 'options'
    raise click.UsageError(f"Missing required {label}: {', '.join(missing)}.", ctx=ctx)


def _given(names):
    """The running command's parameters among names that the user set, not their defaults."""
    ctx = click.get_current_context(silent=True)
    if ctx is None:
        return set(names)
    defaults = (click.core.ParameterSource.DEFAULT, click.core.ParameterSource.DEFAULT_MAP, None)
    return {name for name in names if ctx.get_parameter_source(name) not in defaults}


def _resolve_long_range(settings, structure_path, explicit=None, **options):
    """K-space for periodic structures and a cutoff that fits small cells, unless the user set
    them (explicit: the setting names given, by default the running command's options).
    Returns the note for the log."""
    from .setup_physics import LONG_RANGE_KEYS, resolve_long_range
    explicit = _given(LONG_RANGE_KEYS) if explicit is None else explicit
    try:
        return resolve_long_range(settings, explicit, structure_path, **options)
    except ValueError as exc:  # a slab or wire: mixed periodicity, said before anything starts
        raise click.UsageError(str(exc)) from exc


def _refuse_existing_outputs(settings, task='md'):
    """Fail before the run's journal opens, so a refused start leaves no record behind."""
    from ..md_settings_validation import check_outputs
    try:
        check_outputs(settings, task)
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from None


def _log_long_range(s, note=''):
    """The k-space part of a run's settings in the log, the same for MD, opt and eval."""
    if s.get('kspace_electrostatics'):
        logger.info(f"K-space method:            {s['kspace_electrostatics']}")
        for key, label in (('kspace_smearing', 'K-space smearing:          '),
                           ('kspace_spacing', 'K-space spacing:           '),
                           ('kspace_interp_nodes', 'K-space interp nodes:      '),
                           ('kspace_npt_cycles', 'K-space NPT cycles:        ')):
            if s.get(key):
                logger.info(f"{label}{s[key]}")
    if s.get('kspace_dispersion'):
        logger.info(f"K-space dispersion:        {s['kspace_dispersion']} "
                    f"(smearing {s.get('kspace_dispersion_smearing')}, spacing {s.get('kspace_dispersion_spacing')})")
    if note:
        logger.info(f'Long range: {note}')


# Default values applied to the settings dict when using the YAML pathway.
# These mirror the CLI option defaults so that omitting a key from the YAML
# produces the same result as not passing the corresponding CLI flag.
YAML_DEFAULTS: Dict[str, Any] = {
    'precision':                  DEFAULT_PRECISION,
    'lr_cutoff':                  DEFAULT_LR_CUTOFF,
    'dispersion_damping':         DEFAULT_DISPERSION_DAMPING,
    'buffer_size_multiplier_sr':  DEFAULT_BUFFER_MULTIPLIER,
    'buffer_size_multiplier_lr':  DEFAULT_BUFFER_MULTIPLIER,
    'total_charge':               DEFAULT_TOTAL_CHARGE,
    'num_unpaired_electrons':     DEFAULT_SPIN,
    'seed':                       DEFAULT_SEED,
    'save_buffer':                DEFAULT_SAVE_BUFFER,
    'md_dt':                      DEFAULT_TIMESTEP / 1000,  # stored in ps
    'md_T':                       DEFAULT_TEMPERATURE,
    'md_cycles':                  DEFAULT_MD_CYCLES,
    'md_steps':                   DEFAULT_MD_STEPS_PER_CYCLE,
    'nhc_chain_length':           DEFAULT_NHC_CHAIN_LENGTH,
    'nhc_steps':                  DEFAULT_NHC_INTEGRATION_STEPS,
    'nhc_thermo':                 DEFAULT_NHC_THERMO,
    'nhc_baro':                   DEFAULT_NHC_BARO,
    'nhc_sy_steps':               DEFAULT_SUZUKI_YOSHIDA_STEPS,
    'npt_coupling':               'isotropic',
    'langevin_removecmmotion':    DEFAULT_LANGEVIN_REMOVECMMOTION,
    'langevin_thermo':            DEFAULT_LANGEVIN_THERMO,
    'relax_before_run':           True,
    'min_cycles':                 DEFAULT_MIN_CYCLES,
    'min_steps':                  DEFAULT_MIN_STEPS,
    'min_start_dt':               DEFAULT_MIN_START_DT,
    'min_max_dt':                 DEFAULT_MIN_MAX_DT,
    'min_n_min':                  DEFAULT_MIN_N_MIN,
    'observables':                list(DEFAULT_OBSERVABLES),
}


# Keys that are NOT in YAML_DEFAULTS but are legitimately read by perform_md /
# the YAML loader / advanced subsystems. Listing them here lets the unknown-key
# validator distinguish a real configurable knob from a user typo.
KNOWN_YAML_KEYS_EXTRA: set = {
    # Required / standard I/O (CLI defaults are None, not present in YAML_DEFAULTS)
    'input_file', 'output_file', 'log_file', 'model_path', 'model',
    'output_atom_indices', 'ensemble',
    # Restart
    'restart_load_path', 'restart_save_path', 'restart_reset',
    # Atom constraints
    'atom_mask_path', 'fixed_atom_indices', 'mobile_atom_indices',
    'fixed_atom_constraint', 'output_cartesian_positions',
    # Cylindrical / funnel restraint
    'cylinder_restraint_enabled', 'cylinder_restraint_atom_indices',
    'cylinder_restraint_axis', 'cylinder_restraint_axis_origin',
    'cylinder_restraint_radius', 'cylinder_restraint_force_constant',
    'cylinder_restraint_axial_min', 'cylinder_restraint_axial_max',
    'cylinder_restraint_axial_force_constant',
    # K-space electrostatics
    'kspace_electrostatics', 'kspace_smearing', 'kspace_spacing',
    'kspace_interp_nodes', 'kspace_npt_cycles',
    # Charge overrides (default None -> follow total_charge)
    'charge_embed_total_charge', 'charge_equilibration_total_charge',
    # K-space dispersion
    'kspace_dispersion', 'kspace_dispersion_smearing',
    'kspace_dispersion_spacing', 'kspace_dispersion_interp_nodes',
    # K-space forces summing to zero (default true; so3lr_md.remove_kspace_net_force)
    'kspace_remove_net_force',
    # Numerical / safety knobs
    'matmul_precision', 'minimum_cell_size_multiplier',
    'energy_drift_threshold', 'drift_warmup_ps', 'dispersion_tail_correction',
    # Ensemble-specific
    'md_T', 'md_P', 'init_T', 'npt_coupling', 'num_unpaired_electrons',
    # Enhanced sampling (PySAGES)
    'do_enhanced_sampling', 'enforce_cartesian_coordinates', 'pysages_input',
    'restart_pysages_save_path', 'restart_pysages_load_path',
    # Minimization (overrides cycles/steps if set)
    'force_convergence',
    # flash engine
    'engine', 'flash_mode', 'flash_mixed', 'flash_devices', 'flash_kernels',
    'verlet_skin', 'respa_lr',
    # retired: a value raises with what replaced it (md_settings_validation.resolve_precision)
    'md_precision',
    # Eval keys (allowed in the same YAML even though `so3lr eval` does not use
    # --settings yet, since users often share a single YAML across runs)
    'datafile', 'save_to', 'targets', 'batch_size', 'jit_compile',
    # Derived (re-appears if a user copies the merged-settings log dump back in)
    'output_format',
    # Trajectory-overwrite policy: refuse pre-existing output by default;
    # set true (CLI flag --overwrite) to permit truncation.
    'overwrite',
    # `so3lr tune-ewald --settings` search ranges (read by cli/tune_ewald.py).
    # These are honoured but were absent here, so the did-you-mean validator
    # reported every legitimate tuning knob as an unknown key -- training users
    # to ignore the typo warnings entirely.
    'accuracy',
    'cutoff_lo', 'cutoff_it', 'cutoff_hi',
    'smear_lo', 'smear_hi', 'smear_it',
    'ns_lo', 'ns_hi',
    'nodes_lo', 'nodes_hi',
    'mesh_lo', 'mesh_hi',
    'dispersion_damping_lo', 'dispersion_damping_hi', 'dispersion_damping_it',
}


# YAML keys that mirror the CLI flag spelling for the same setting. The YAML
# loader canonicalises these to the internal name before any other processing,
# so a user can write `temperature: 300` in the YAML and have it land as `md_T`.
# Keep in sync with the CLI option names in run_md_simulation / nvt/npt/nve.
YAML_KEY_ALIASES: Dict[str, str] = {
    # Identity / model
    'model':                'model_path',
    # MD ensemble shorthand
    'temperature':          'md_T',
    'pressure':             'md_P',
    'dt':                   'md_dt',
    # Neighbor-list buffers (the CLI flags are --buffer-sr / --buffer-lr)
    'buffer_sr':            'buffer_size_multiplier_sr',
    'buffer_lr':            'buffer_size_multiplier_lr',
    # NHC / thermostat shorthand
    'nhc_chain':            'nhc_chain_length',
    # Other CLI ↔ YAML mismatches users hit
    'spin':                 'num_unpaired_electrons',
    'observable':           'observables',
    'force_conv':           'force_convergence',
}


def apply_yaml_key_aliases(settings_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Translate CLI-flag-style YAML keys to their internal names.

    Modifies and returns the dict in place. If both the alias and the canonical
    key are present, the canonical wins and a warning is logged.
    """
    for alias, canonical in YAML_KEY_ALIASES.items():
        if alias in settings_dict:
            if canonical in settings_dict:
                logger.warning(
                    f"YAML has both '{alias}' (alias) and '{canonical}'; "
                    f"using '{canonical}' and ignoring '{alias}'."
                )
                del settings_dict[alias]
            else:
                settings_dict[canonical] = settings_dict.pop(alias)
    return settings_dict


def known_yaml_keys() -> set:
    """Union of every key the MD/YAML pipeline knows how to consume."""
    return set(YAML_DEFAULTS.keys()) | KNOWN_YAML_KEYS_EXTRA | set(YAML_KEY_ALIASES.keys())


def validate_yaml_keys(settings_dict: Dict[str, Any], settings_path: Optional[Path] = None) -> None:
    """Warn on unknown keys in a settings YAML, with did-you-mean suggestions.

    A typo in a settings file used to be silent — the loader simply dropped the
    unknown key on the floor and ran with defaults. This catches typos like
    `md_t: 350` (real: md_T), `tempreature: 300`, or `hdf5_buffer_size: 50`
    (real: save_buffer) and surfaces them before the simulation starts. Warns
    rather than errors so that a YAML with a single typo does not silently
    abort a multi-hour job; the warning is loud and lists candidate spellings.
    """
    known = known_yaml_keys()
    unknown = sorted(set(settings_dict.keys()) - known)
    if not unknown:
        return
    src = f" in {settings_path.name}" if settings_path else ""
    for k in unknown:
        suggestions = difflib.get_close_matches(k, sorted(known), n=3, cutoff=0.6)
        msg = f"Unknown setting '{k}'{src}; ignoring."
        if suggestions:
            msg += f" Did you mean: {', '.join(suggestions)}?"
        logger.warning(msg)


@click.group(cls=CustomCommandClass, invoke_without_command=True,
             help='Run molecular simulations with machine-learned force fields.',
             context_settings={"help_option_names": []})
@click.option('--settings', type=click.Path(exists=True, dir_okay=False), default=None,
              help='Run a simulation from a YAML settings file. Use without a subcommand.')
@click.option('--help-full', is_flag=True,
              help='Show the command overview with additional examples.')
@click.option('--help', '-h', is_flag=True,
              help='Show commands and how to start.')
@click.version_option(version=__version__, prog_name='SO3LR', message='%(prog)s v%(version)s')
@click.option('--display', type=click.Choice(['auto', 'rich', 'plain']), default='auto',
              show_default=True, help='Terminal output format. Auto uses rich output in a terminal.')
@click.option('--verbose', '-v', is_flag=True, help='Also show detailed MD diagnostics in the terminal.')
@click.option('--quiet', '-q', is_flag=True, help='Only show warnings and errors.')
@click.option('--no-color', is_flag=True, help='Disable terminal colors (also honors NO_COLOR).')
@click.pass_context
def cli(ctx: click.Context, settings: Optional[str], help_full: bool, help: bool,
        display: str, verbose: bool, quiet: bool, no_color: bool) -> None:
    if verbose and quiet:
        raise click.UsageError('--verbose and --quiet cannot be combined.')
    presentation.configure(display=display, verbose=verbose, quiet=quiet, no_color=no_color)
    ctx.call_on_close(presentation.reset)
    if no_color or 'NO_COLOR' in os.environ:
        ctx.color = False

    if settings is not None and ctx.invoked_subcommand is not None:
        raise click.UsageError(
            '--settings cannot be combined with a subcommand. '
            'Use `so3lr --settings FILE`, or pass options directly to the subcommand.')

    if help or help_full:
        click.echo(ctx.get_help(), color=ctx.color)
        return

    if ctx.invoked_subcommand is not None:
        return

    if not settings:
        from .setup import should_launch
        if should_launch():
            _interactive_setup()
        else:
            click.echo(ctx.get_help(), color=ctx.color)
        return

    _run_settings_file(settings)


def _run_settings_file(settings, resume=False, or_start=False):
    """Use the same YAML path for scripts and explicitly launched setup runs; resume
    continues the run from its checkpoint (so3lr resume [--or-start])."""
    settings_path, raw_settings = _read_settings_file(settings, cli_errors=True)
    if not isinstance(raw_settings, dict) or any(not isinstance(key, str) for key in raw_settings):
        raise click.UsageError(f'{settings_path.name} must contain a YAML mapping with string setting names.')
    if resume:
        raw_settings = _resume_settings(raw_settings, settings_path, or_start)
        if raw_settings is None:
            return
    try:
        settings_dict, explicit = _load_md_settings(settings_path, raw_settings)
    except (ValueError, TypeError, OverflowError) as exc:
        # Only loading/normalization errors are usage errors. Numerical execution
        # below must retain its original exceptions for library callers and logs.
        raise click.UsageError(f'Invalid settings in {settings_path.name}: {exc}') from exc
    _refuse_existing_outputs(settings_dict)
    note = _resolve_long_range(settings_dict, settings_dict['input_file'], explicit)
    _execute_md(settings_dict, settings_source=settings, long_range_note=note)


def _resume_settings(raw, settings_path, or_start=False):
    """The settings that continue this run from its checkpoint for the rest of its
    md_cycles; None (after saying so) when the checkpoint is already at the end.
    or_start: a run with no checkpoint yet starts from the beginning instead."""
    from ..md_settings_validation import checkpoint_file
    name = settings_path.name
    if raw.get('restart_load_path'):
        raise click.UsageError(f'{name} already continues another run (restart_load_path), so its '
                               'original length is unknown. Set restart_load_path and md_cycles by hand.')
    if not raw.get('restart_save_path'):
        if or_start:
            return raw
        raise click.UsageError(f'{name} saves no checkpoint (restart_save_path), so the run cannot be resumed.')
    checkpoint = checkpoint_file(raw['restart_save_path'])
    if not checkpoint.is_file():
        if or_start:
            # An earlier attempt that stopped before its first checkpoint (a preempted or
            # timed-out job) left outputs nothing can continue: start again over them.
            click.echo(f'No checkpoint at {checkpoint} yet: starting from the beginning, replacing the '
                       f'outputs of any earlier attempt.', err=True)
            return dict(raw, overwrite=True)
        raise click.UsageError(f'No checkpoint at {checkpoint} yet. Start the run with so3lr --settings {name}, '
                               f'or with so3lr resume --or-start.')
    import numpy as np
    with np.load(checkpoint) as data:
        cycle = int(data['step'])   # save_state stores the cycle the checkpoint was taken at
    total = int(raw.get('md_cycles', YAML_DEFAULTS['md_cycles']))
    if cycle >= total:
        click.echo(f'Already complete: the checkpoint is at cycle {cycle:,} of {total:,}.')
        return None
    # A restart runs md_cycles more cycles. EXTXYZ appends (overwrite would truncate the
    # trajectory written so far); HDF5 needs a new file, a fresh name per attempt.
    resumed = dict(raw, restart_load_path=str(checkpoint), md_cycles=total - cycle, overwrite=False)
    if raw.get('do_enhanced_sampling') and raw.get('restart_pysages_save_path'):
        bias = Path(raw['restart_pysages_save_path'])
        if not bias.is_file():
            raise click.UsageError(f'No PySAGES state at {bias}: the enhanced-sampling bias cannot be continued.')
        resumed['restart_pysages_load_path'] = str(bias)  # the bias continues with the dynamics
    output = raw.get('output_file')
    if output and infer_output_format(output) == 'hdf5':
        output, attempt = Path(output), 1
        while (fresh := output.with_name(f'{output.stem}.from_cycle_{cycle}'
                                         f'{f"-{attempt}" if attempt > 1 else ""}{output.suffix}')).exists():
            attempt += 1
        resumed['output_file'] = str(fresh)
    click.echo(f'Resuming from cycle {cycle:,} of {total:,} ({checkpoint}): {total - cycle:,} cycles to go.',
               err=True)
    return resumed


def _read_settings_file(settings, *, cli_errors=False):
    try:
        settings_path = Path(settings).expanduser().resolve()
        settings_dict = load_settings_yaml(settings_path)
    except (OSError, UnicodeError, yaml.YAMLError) as e:
        if cli_errors:
            raise click.UsageError(f'Error loading settings file: {e}') from e
        if not isinstance(e, (FileNotFoundError, yaml.YAMLError)):
            raise
        logger.error(f"Error loading settings file: {str(e)}")
        sys.exit(1)
    return settings_path, settings_dict


def load_md_settings(settings, *, loaded_settings=None):
    """Read and normalize user-facing YAML units without loading a model, with the
    long-range settings the file leaves unset chosen for its structure."""
    settings_path = Path(settings)
    if loaded_settings is None:
        settings_path, loaded_settings = _read_settings_file(settings)
    settings_dict, explicit = _load_md_settings(settings_path, loaded_settings)
    _resolve_long_range(settings_dict, settings_dict['input_file'], explicit)
    return settings_dict


def _load_md_settings(settings_path, settings_dict):
    """Normalized settings, and the names the file set (before defaults are applied)."""

    # Translate CLI-flag-style aliases (e.g. temperature -> md_T,
    # pressure -> md_P, dt -> md_dt, model -> model_path) before any other
    # processing. See YAML_KEY_ALIASES for the full mapping.
    apply_yaml_key_aliases(settings_dict)

    # Surface typos early. Unknown keys (e.g. `md_t` for `md_T`,
    # `tempreature` for `md_T`) would otherwise be silently ignored and the
    # default value used, wasting GPU time on the wrong physics. They are then
    # dropped, as the warning says: kept, they would make the flash engine
    # decline a setting it does not know and change the engine.
    validate_yaml_keys(settings_dict, settings_path)
    for key in set(settings_dict) - known_yaml_keys():
        del settings_dict[key]
    explicit = set(settings_dict)

    # Unit boundary: md_dt is in fs in the YAML / CLI (documented in
    # md_settings.yaml and the CLI --dt help), but every internal consumer
    # past this point — settings dict, perform_md, handle_units — expects
    # picoseconds. Convert here once so the rest of the code only sees ps.
    # NB: the 'md_dt' key stays the same; only its unit changes.
    if 'md_dt' in settings_dict:
        settings_dict['md_dt'] = settings_dict['md_dt'] / 1000

    # Apply defaults for any keys not present in the YAML
    for key, default in YAML_DEFAULTS.items():
        settings_dict.setdefault(key, default)

    settings_dict = resolve_ensemble(settings_dict)
    validate_md_counts(settings_dict)

    # Fast-fail on missing required keys before setup_logger / banner /
    # get_hardware_info (which triggers a slow JAX init). `input_file` is the
    # only truly-required YAML key with no YAML_DEFAULTS entry; without it,
    # downstream perform_md / run would crash with an opaque TypeError on
    # Path(None) / ase.read(None).
    if not settings_dict.get('input_file'):
        raise ValueError(
            f"Missing required key 'input_file' in {settings_path.name}: "
            f"path to the initial geometry file (any ASE-readable format, "
            f"e.g. .xyz / .extxyz / .pdb). Add a line like\n"
            f"  input_file: path/to/structure.xyz\n"
            f"to the YAML, or pass it on the CLI via a subcommand "
            f"(e.g. `so3lr nvt --input ...`)."
        )

    # Default output filename uses ensemble-specific suffix, mirroring the CLI
    # subcommand pathway (see e.g. the nvt/npt/nve subcommands). Previously the
    # YAML branch left output_file=None and immediately crashed in
    # infer_output_format. We compute the same `<input>_<ensemble>.xyz` here.
    if not settings_dict.get('output_file') and settings_dict.get('input_file'):
        settings_dict['output_file'] = (
            f"{Path(settings_dict['input_file']).stem}_{settings_dict['ensemble'].replace('-', '_')}.xyz")

    settings_dict['output_format'] = infer_output_format(settings_dict.get('output_file', ''))

    # Default the log file to the settings YAML name with a .log extension
    # (e.g. `npt.yaml` -> `npt.log`), unless the YAML specifies `log_file`.
    if not settings_dict.get('log_file'):
        settings_dict['log_file'] = str(settings_path.with_suffix('.log'))

    return settings_dict, explicit


def _interactive_setup():
    from .setup import launch_setup
    from .setup_tasks import Action
    settings_path = launch_setup()
    if isinstance(settings_path, Action):
        # Run the command itself, as typed (its usage errors stay one line): show
        # from here, a saved optimization or evaluation from its folder, as its run.sh does.
        name, args = (('show', list(settings_path.argv)) if settings_path.kind == 'show'
                      else (settings_path.argv[0], list(settings_path.argv[1:])))
        with chdir(settings_path.directory or Path.cwd()):
            command = cli.commands[name]
            with command.make_context(name, args, parent=click.get_current_context(silent=True)) as context:
                command.invoke(context)
        return
    if settings_path is not None:
        # A generated bundle uses relative paths, just like its run.sh. Restore
        # the caller's cwd even when initialization or the simulation fails.
        with chdir(settings_path.parent):
            _run_settings_file(settings_path)


_POSITIVE = click.FloatRange(min=0, min_open=True)
DEFAULT_FRAME_INTERVAL_PS = DEFAULT_TIMESTEP * DEFAULT_MD_STEPS_PER_CYCLE / 1000
DEFAULT_DURATION_PS = DEFAULT_FRAME_INTERVAL_PS * DEFAULT_MD_CYCLES


@cli.command(name='start', short_help='Open guided setup or save MD settings',
             context_settings={'help_option_names': ['--help', '-h']})
@click.option('--input', 'input_file', type=click.Path(exists=True, dir_okay=False), default=None,
              help='Use a structure (.xyz or .extxyz) to prepare an MD run without prompts.')
@click.option('--frame', type=click.IntRange(min=1), default=None,
              help='Frame of a multi-frame structure file to copy (1-based).')
@click.option('--ensemble', type=click.Choice(['nvt', 'nvt-langevin', 'nve', 'npt']), default='nvt',
              show_default=True)
@click.option('--model', 'model', type=str, default=DEFAULT_MODEL, callback=_validate_model_choice, help=MODEL_HELP)
@click.option('--temperature', type=_POSITIVE, default=DEFAULT_TEMPERATURE, show_default=True,
              help='Temperature in K (NVE: initial temperature).')
@click.option('--pressure', type=_POSITIVE, default=DEFAULT_PRESSURE, show_default=True, help='Pressure in bar (NPT).')
@click.option('--duration', type=_POSITIVE, default=DEFAULT_DURATION_PS,
              show_default=True, help='Length in ps, rounded up to whole frames.')
@click.option('--frame-interval', type=_POSITIVE, default=DEFAULT_FRAME_INTERVAL_PS,
              show_default=True, help='ps between saved frames (a whole number of timesteps).')
@click.option('--dt', type=_POSITIVE, default=DEFAULT_TIMESTEP, show_default=True, help='Timestep in fs.')
@click.option('--total-charge', 'charge', type=int, default=None,
              help='Total charge. [default: the structure file\'s charge, or 0]')
@click.option('--spin', type=click.IntRange(min=0), default=None,
              help='Unpaired electrons. [default: from the file\'s multiplicity, else 0]')
@click.option('--seed', type=click.IntRange(min=0), default=DEFAULT_SEED, show_default=True)
@click.option('--relax/--no-relax', default=True, show_default=True, help='Relax the geometry before MD.')
@click.option('--lr-cutoff', 'cutoff', type=_POSITIVE, default=None,
              help='Long-range cutoff in Å. [default: 10 for a periodic structure (fitted to a small cell; 12 without '
                   'k-space for the original so3lr model), 100 for an isolated one]')
@click.option('--keep-velocities', is_flag=True, help='Keep the velocities stored in the structure file.')
@click.option('--output-dir', 'directory', type=click.Path(file_okay=False), default=None,
              help='New run folder. [default: so3lr-run, or so3lr-run-2, ...]')
@click.option('--print', 'print_only', is_flag=True, help='Print the settings YAML instead of writing a run folder.')
def start_command(input_file, **options):
    """Open guided setup for molecular dynamics, relaxation or dataset evaluation.

    With --input, prepare an MD run without prompts. Use --print to see the
    YAML or --output-dir to choose where the run files go.

    \b
    so3lr start
    so3lr start --input molecule.xyz --duration 1 --print
    """
    if input_file is None:
        if _given(options):
            raise click.UsageError('Options other than --input need --input: they describe the MD setup '
                                   'written without prompts.')
        _interactive_setup()
        return
    from .setup import noninteractive_md_setup
    from .formatting import home_path
    try:
        directory = noninteractive_md_setup(input_file, **options)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    if directory is not None:
        click.echo(f'Saved run: {home_path(directory)}')
        click.echo(f'Start it with: sh {home_path(directory / "run.sh")}  (or sbatch run.sh in that folder)')


@cli.command(name='resume', short_help='Continue a simulation from its last checkpoint',
             context_settings={'help_option_names': ['--help', '-h']})
@click.argument('path', type=click.Path(exists=True, path_type=Path), default='.')
@click.option('--or-start', is_flag=True,
              help='Start the run from the beginning when it has no checkpoint yet (what run.sh does).')
def resume_command(path, or_start):
    """Continue a settings-file simulation from its last checkpoint.

    PATH is a run folder or a YAML settings file. A run folder uses paths
    relative to that folder. A settings file uses paths relative to the current
    directory, as with so3lr --settings. Omit PATH to use the current folder.

    \b
    so3lr resume so3lr-run
    """
    if path.is_dir():
        with chdir(path):
            if not Path('settings.yaml').is_file():
                raise click.UsageError(f'No settings.yaml in {path}. Pass the run folder or its settings file.')
            _run_settings_file('settings.yaml', resume=True, or_start=or_start)
    else:
        _run_settings_file(path, resume=True, or_start=or_start)


@cli.command(name='init', hidden=True,
             help='Compatibility alias for so3lr start; prepare settings.yaml plus run.sh.',
             context_settings={'help_option_names': ['--help', '-h']})
def init_command():
    _interactive_setup()


@cli.command(name='show', short_help='Inspect progress and plots for a run',
             context_settings={'help_option_names': ['--help', '-h']})
@click.argument('path', type=click.Path(exists=True, path_type=Path), default='.')
@click.option('--once', is_flag=True, help='Print one snapshot and exit (automatic when output is redirected).')
@click.option('--interval', type=click.FloatRange(min=0.1), default=1.0, show_default=True,
              help='Seconds between journal reads.')
@click.option('--json', 'as_json', is_flag=True,
              help='Print one machine-readable snapshot (state, progress, last sample, checkpoint per run) '
                   'and exit.')
@click.pass_context
def show_command(ctx, path, once, interval, as_json):
    """Inspect a live or completed run. Pass a run folder or an .events.jsonl
    journal file. Use --json to read the latest state from a script.

    \b
    so3lr show so3lr-run
    so3lr show so3lr-run --json
    """
    from .monitor import JournalPathError, show
    try:
        show(path, once=once, interval=interval, as_json=as_json,
             no_color=ctx.find_root().params.get('no_color', False))
    except JournalPathError as exc:
        raise click.BadParameter(str(exc), param_hint='PATH') from exc


def _record_run_failure(exc, message, log_file):
    """Shorten console errors only after verifying this traceback in the new log bytes.

    Logger setup or file writes can fail too. An unprovable write deliberately
    falls back to Python's full terminal traceback, without reading an old run's
    log or letting a logging error replace the original exception.
    """
    try:
        exc._so3lr_traceback_preserved = False
        exc._so3lr_traceback_path = None
        if not log_file:
            return
        path = Path(log_file).resolve()
        handler = next((handler for handler in logger.handlers
                        if isinstance(handler, logging.FileHandler)
                        and Path(handler.baseFilename).resolve() == path), None)
        if handler is None or handler.stream is None:
            return
        before = path.stat()
        import traceback
        expected = ''.join(traceback.format_exception(exc)).rstrip().encode(handler.stream.encoding)
        logger.exception(message, extra={'file_only': True})
        handler.flush()
        after = path.stat()
        # RotatingFileHandler may replace the file during this write. Verify
        # the new current file from its beginning in that case; an unchanged
        # file must still prove preservation in newly appended bytes only.
        rotated = (after.st_dev, after.st_ino) != (before.st_dev, before.st_ino)
        offset = 0 if rotated else before.st_size
        size = after.st_size - offset
        if not 0 < size <= 1024 * 1024:
            return
        with path.open('rb') as stream:
            current = os.fstat(stream.fileno())
            if (current.st_dev, current.st_ino) != (after.st_dev, after.st_ino):
                return
            stream.seek(offset)
            if expected in stream.read(size):
                exc._so3lr_traceback_path = str(path)
                exc._so3lr_traceback_preserved = True
    except Exception:
        # No saved-traceback claim when the file is unavailable, the formatter
        # fails, or an unusual exception cannot hold the marker.
        return


def _execute_md(settings: Dict[str, Any], settings_source=None, long_range_note='') -> None:
    """Share presentation lifetime between YAML and flag-based MD invocations."""
    # The display starts before the lazy MD import initializes JAX.
    # engine cpu: before the display, whose logger imports so3lr_md (jax_md starts JAX's CPU client)
    prep_err = None
    try:
        prepare_cpu_engine(settings)
        reserve_gpu(settings)       # before the display too: JAX reads the pool size when it starts
    except Exception as exc:
        prep_err = exc
    with _command_display(settings, failure='Simulation failed', log_file=settings.get('log_file'), record=True):
        if prep_err is not None:
            raise prep_err
        if settings_source is not None:
            logger.info(f'Loading settings from {settings_source}')
        log_simulation_settings(settings, long_range_note)
        get_hardware_info()
        time_start = time.time()
        run(settings)
        logger.info('Simulation completed successfully!')
        logger.info(f'Total runtime: {_format_runtime(time.time() - time_start)}')




# ============================================================================
# Settings logging
# ============================================================================

def _to_yaml_plain(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {_to_yaml_plain(k): _to_yaml_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_yaml_plain(v) for v in value]
    if hasattr(value, 'tolist') and not isinstance(value, (str, bytes)):
        return value.tolist()
    return value


def _format_yaml_value(value: Any) -> str:
    """Format a setting value as single-line YAML parseable by ``load_settings_yaml``."""
    plain = _to_yaml_plain(value)
    try:
        dumped = yaml.safe_dump(plain, default_flow_style=True, sort_keys=True, width=10**9).strip()
    except yaml.representer.RepresenterError:
        dumped = yaml.safe_dump(str(value), default_flow_style=True, width=10**9).strip()
    if dumped.endswith('\n...'):
        dumped = dumped[:-4].strip()
    return dumped


def log_simulation_settings(s: Dict[str, Any], long_range_note: str = '') -> None:
    """Log all simulation settings from the internal settings dict."""
    ensemble = s.get('ensemble', 'nvt')
    _label = {'nvt': 'NVT', 'nvt-langevin': 'NVT (Langevin)', 'npt': 'NPT', 'nve': 'NVE'}
    dt_ps = s.get('md_dt', DEFAULT_TIMESTEP / 1000)  # md_dt is stored internally in ps
    dt_fs = dt_ps * 1000  # for display in fs
    total_steps = s.get('md_cycles', DEFAULT_MD_CYCLES) * s.get('md_steps', DEFAULT_MD_STEPS_PER_CYCLE)
    simulation_time = total_steps * s.get('md_dt', DEFAULT_TIMESTEP / 1000)  # ps

    logger.info("=" * 60)
    logger.info(f"SO3LR {_label.get(ensemble, ensemble)} Molecular Dynamics Simulation (v{__version__})")
    logger.info("=" * 60)
    logger.info(f"Initial geometry:          {s.get('input_file')}")
    logger.info(f"Output file:               {s.get('output_file')}")
    logger.info(f"Log file:                  {s.get('log_file')}")
    from so3lr.model_registry import DEFAULT_MODEL, available_models
    _model = s.get('model_path') or DEFAULT_MODEL
    _kind = 'bundled' if _model in available_models() else 'custom path'
    logger.info(f"Force field:               {_model} ({_kind})")
    logger.info(f"Precision:                 {s.get('precision', DEFAULT_PRECISION)}")
    logger.info(f"Long-range cutoff:         {s.get('lr_cutoff', DEFAULT_LR_CUTOFF)} Å")
    logger.info(f"Dispersion damping:        {s.get('dispersion_damping', DEFAULT_DISPERSION_DAMPING)} Å")
    logger.info(f"Short-range buffer:        {s.get('buffer_size_multiplier_sr', DEFAULT_BUFFER_MULTIPLIER)}")
    logger.info(f"Long-range buffer:         {s.get('buffer_size_multiplier_lr', DEFAULT_BUFFER_MULTIPLIER)}")
    logger.info(f"Total charge:              {s.get('total_charge', DEFAULT_TOTAL_CHARGE)}")
    logger.info(f"Spin (unpaired e-):        {s.get('num_unpaired_electrons', DEFAULT_SPIN)}")
    logger.info(f"Temperature:               {s.get('md_T', s.get('init_T', DEFAULT_TEMPERATURE))} K")
    if ensemble == 'npt':
        logger.info(f"Pressure:                  {s.get('md_P')} bar")
    logger.info(f"Ensemble:                  {_label.get(ensemble, ensemble)}")
    logger.info(f"Simulation length:         {total_steps} steps ({simulation_time:.2f} ps)")
    logger.info(f"MD cycles:                 {s.get('md_cycles', DEFAULT_MD_CYCLES)}")
    logger.info(f"Steps per cycle:           {s.get('md_steps', DEFAULT_MD_STEPS_PER_CYCLE)}")
    logger.info(f"Timestep:                  {dt_fs:.4g} fs")
    logger.info(f"Saving buffer size:        {s.get('save_buffer', DEFAULT_SAVE_BUFFER)}")
    if ensemble in ('nvt', 'npt'):
        logger.info(f"NHC chain length:          {s.get('nhc_chain_length', DEFAULT_NHC_CHAIN_LENGTH)}")
        logger.info(f"Nose-Hoover steps:         {s.get('nhc_steps', DEFAULT_NHC_INTEGRATION_STEPS)}")
        logger.info(f"Nose-Hoover Tdamp:         {s.get('nhc_thermo', DEFAULT_NHC_THERMO) * dt_fs:.4g} fs")
    if ensemble == 'npt':
        logger.info(f"Nose-Hoover Pdamp:         {s.get('nhc_baro', DEFAULT_NHC_BARO) * dt_fs:.4g} fs")
    if ensemble == 'nvt-langevin':
        logger.info(f"Center of Mass Motion Removal: {s.get('langevin_removecmmotion', DEFAULT_LANGEVIN_REMOVECMMOTION)}")
        _gamma = 1.0 / (dt_ps * s.get('langevin_thermo', DEFAULT_LANGEVIN_THERMO))
        logger.info(f"Langevin friction (gamma): {_gamma:.4g} 1/ps")
    verlet_skin = normalize_verlet_skin(s.get('verlet_skin'))
    if verlet_skin is not None:
        logger.info(f"Verlet skin:               {verlet_skin:g} Å (exact CUDA skin cache)")
    respa_lr = normalize_respa_lr(s.get('respa_lr'))
    if respa_lr > 1:
        logger.info(f"r-RESPA long-range:        every {respa_lr} steps "
                    f"(outer dt = {respa_lr * dt_fs:.4g} fs)")
    logger.info(f"Random seed:               {s.get('seed', DEFAULT_SEED)}")
    logger.info(f"Observables:               {s.get('observables', DEFAULT_OBSERVABLES)}")
    if s.get('restart_load_path'):
        logger.info(f"Restart from:              {s['restart_load_path']}")
    if s.get('restart_save_path'):
        logger.info(f"Save restart to:           {s['restart_save_path']}")
    if s.get('relax_before_run'):
        logger.info(f"Geometry relaxation:       Enabled")
        if s.get('force_convergence'):
            logger.info(f"Force convergence:         {s['force_convergence']} eV/Å")
    else:
        logger.info(f"Geometry relaxation:       Disabled")
    _log_long_range(s, long_range_note)
    if s.get('output_atom_indices') is not None:
        logger.info(f"Output atom indices:       {s['output_atom_indices']}")
    if s.get('restart_reset'):
        logger.info(f"Restart reset:             {s['restart_reset']}")
    logger.info("=" * 60)

    # Dump the full merged settings dict (after YAML_DEFAULTS applied, CLI->settings
    # converted) so the log file alone is enough to reproduce the run. md_dt is
    # internally stored in ps; convert back to fs here so the dump matches the
    # YAML/CLI convention and the file is copy-pasteable into a settings YAML.
    logger.info("Full merged settings (md_dt in fs, matches YAML/CLI input):")
    for _k in sorted(s.keys()):
        # Skip derived keys that are recomputed at load time; printing them
        # would mislead a user copying the dump back into a YAML.
        if _k == 'output_format':
            continue
        _v = s[_k]
        if _k == 'md_dt':
            _v = _v * 1000  # ps -> fs for display, matches YAML/CLI convention
        elif _k == 'model_path' and _v is None:
            # CLI default is None; the real model resolved is _model (see above).
            _v = _model
        logger.info(f"    {_k}: {_format_yaml_value(_v)}")
    logger.info("=" * 60)

# ============================================================================
# Shared MD simulation runner
# ============================================================================

def run_md_simulation(
    ensemble: str,
    input_file: Optional[str],
    output_file: Optional[str],
    log_file: Optional[str],
    model_path: Optional[str],
    precision: str,
    lr_cutoff: float,
    dispersion_damping: float,
    buffer_sr: float,
    buffer_lr: float,
    total_charge: int,
    num_unpaired_electrons: int,
    save_buffer: int,
    temperature: float,
    dt: float,
    md_cycles: int,
    md_steps: int,
    restart_save: Optional[str],
    restart_load: Optional[str],
    relax: bool,
    force_conv: Optional[float],
    seed: int,
    observable: Optional[tuple],
    help: bool,
    overwrite: bool = False,
    # Nose-Hoover thermostat (NVT/NPT)
    nhc_chain: Optional[int] = None,
    nhc_steps: Optional[int] = None,
    nhc_thermo: Optional[float] = None,
    nhc_sy_steps: Optional[int] = None,
    # Barostat (NPT)
    pressure: Optional[float] = None,
    nhc_baro: Optional[float] = None,
    # Langevin thermostat (NVT-Langevin)
    langevin_removecmmotion: Optional[bool] = None,
    langevin_thermo: Optional[float] = None,
    # K-space electrostatics
    kspace_electrostatics: Optional[str] = 'auto',
    kspace_smearing: float = DEFAULT_KSPACE_SMEARING,
    kspace_spacing: float = DEFAULT_KSPACE_SPACING,
    kspace_interp_nodes: int = DEFAULT_KSPACE_INTERP_NODES,
    kspace_npt_cycles: Optional[int] = None,
    # K-space dispersion
    kspace_dispersion: Optional[str] = 'auto',
    kspace_dispersion_smearing: float = _KS.DEFAULT_KSPACE_DISPERSION_SMEARING,
    kspace_dispersion_spacing: float = _KS.DEFAULT_KSPACE_DISPERSION_SPACING,
    kspace_dispersion_interp_nodes: int = _KS.DEFAULT_KSPACE_DISPERSION_INTERP_NODES,
    # Charge embedding: overrides only what the embedding sees, never
    # equilibration. Must be declared here -- nvt_md(**kwargs) forwards every
    # common_model_options flag straight into this explicit signature.
    charge_embed_total_charge: Optional[float] = None,
    charge_equilibration_total_charge: Optional[float] = None,
    # the engine (SO3LR-Flash for nve / nvt / nvt-langevin / npt)
    engine: str = 'auto',
    flash_mode: str = 'auto',
    flash_mixed: Optional[bool] = None,
    flash_devices: int = 1,
    flash_kernels: str = 'auto',
    # flash exact Verlet skin and symplectic r-RESPA long-range splitting
    verlet_skin: Optional[float] = None,
    respa_lr: Optional[int] = None,
) -> None:
    """Shared runner for NVT, NVT-Langevin, NPT, and NVE MD simulations."""
    if _help_or_require_input(help, **{'--input': input_file}):
        return

    # Default output filename: <input stem>_<ensemble with '_'>.xyz
    if output_file is None:
        output_file = f"{Path(input_file).stem}_{ensemble.replace('-', '_')}.xyz"

    if log_file is None:
        # Use with_suffix so the log file lands next to --output, not in CWD.
        log_file = str(Path(output_file).with_suffix('.log'))

    settings = {
        'input_file': input_file,
        'output_file': output_file,
        'log_file': log_file,
        'model_path': model_path,
        'precision': precision,
        'md_dt': dt / 1000,
        'md_cycles': md_cycles,
        'md_steps': md_steps,
        'lr_cutoff': lr_cutoff,
        'dispersion_damping': dispersion_damping,
        'buffer_size_multiplier_sr': buffer_sr,
        'buffer_size_multiplier_lr': buffer_lr,
        'save_buffer': save_buffer,
        'total_charge': total_charge,
        'num_unpaired_electrons': num_unpaired_electrons,
        'seed': seed,
        'restart_load_path': restart_load,
        'restart_save_path': restart_save,
        'relax_before_run': relax,
        'force_convergence': force_conv,
        'min_n_min': DEFAULT_MIN_N_MIN,
        'min_start_dt': DEFAULT_MIN_START_DT,
        'min_max_dt': DEFAULT_MIN_MAX_DT,
        'min_cycles': DEFAULT_MIN_CYCLES,
        'min_steps': DEFAULT_MIN_STEPS,
        'ensemble': ensemble,
        'observables': observable,
        'output_format': infer_output_format(output_file),
        'overwrite': overwrite,
        'kspace_electrostatics': kspace_electrostatics,
        'kspace_smearing': kspace_smearing,
        'kspace_spacing': kspace_spacing,
        'kspace_interp_nodes': kspace_interp_nodes,
        'kspace_dispersion': kspace_dispersion,
        'kspace_dispersion_smearing': kspace_dispersion_smearing,
        'kspace_dispersion_spacing': kspace_dispersion_spacing,
        'kspace_dispersion_interp_nodes': kspace_dispersion_interp_nodes,
        'charge_embed_total_charge': charge_embed_total_charge,
        'charge_equilibration_total_charge': charge_equilibration_total_charge,
        'engine': engine,
        'flash_mode': flash_mode,
        'flash_mixed': flash_mixed,
        'flash_devices': flash_devices,
        'flash_kernels': flash_kernels,
    }

    # Only insert kspace_npt_cycles when the user explicitly passed
    # --kspace-npt-cycles on the command line. The Click default is None,
    # which would otherwise override the documented 100-cycle fallback that
    # perform_md applies via all_settings.get('kspace_npt_cycles', 100) and
    # silently disable NPT k-space re-tuning for any CLI user who omits the
    # flag. The YAML path already gets the 100 default by omission; this
    # mirrors that behaviour for the CLI path. Uses the public Click API
    # (same pattern as the tune-ewald subcommand below).
    _ctx = click.get_current_context(silent=True)
    if _ctx is not None and _ctx.get_parameter_source('kspace_npt_cycles') == click.core.ParameterSource.COMMANDLINE:
        settings['kspace_npt_cycles'] = kspace_npt_cycles

    settings['md_T'] = temperature
    if ensemble == 'nve':
        settings['init_T'] = temperature

    if ensemble in ('nvt', 'npt'):
        settings.update({
            'nhc_chain_length': nhc_chain,
            'nhc_steps': nhc_steps,
            'nhc_thermo': nhc_thermo,
            'nhc_sy_steps': nhc_sy_steps,
        })

    if ensemble == 'npt':
        settings['md_P'] = pressure
        settings['nhc_baro'] = nhc_baro

    if ensemble == 'nvt-langevin':
        settings['langevin_removecmmotion'] = langevin_removecmmotion
        settings['langevin_thermo'] = langevin_thermo

    if verlet_skin is not None and verlet_skin > 0:
        settings['verlet_skin'] = verlet_skin
    if respa_lr is not None and respa_lr > 1:
        settings['respa_lr'] = respa_lr

    _refuse_existing_outputs(settings)
    _execute_md(settings, long_range_note=_resolve_long_range(settings, settings['input_file']))


# Define the 'opt' subcommand
@cli.command(name='opt', short_help='Relax a molecular structure')
@common_io_options(output_help='Save relaxation frames as .xyz or .extxyz. [default: <input stem>_opt.xyz]')
@common_model_options
@kspace_options
@kspace_dispersion_options
# Optimization settings
@click.option('--min-cycles', '--min_cycles', 'min_cycles', default=DEFAULT_MIN_CYCLES, type=int,
              help=f'Number of minimization cycles to perform. [default: {DEFAULT_MIN_CYCLES}]')
@click.option('--min-steps', '--min_steps', 'min_steps', default=DEFAULT_MIN_STEPS, type=int,
              help=f'Number of steps per minimization cycle. [default: {DEFAULT_MIN_STEPS}]')
@click.option('--min-start-dt', '--dt-start', 'min_start_dt', default=DEFAULT_MIN_START_DT, type=float,
              help='The minimum step size during minimization. [default: 0.05]')
@click.option('--min-max-dt', '--dt-max', 'min_max_dt', default=DEFAULT_MIN_MAX_DT, type=float,
              help='The maximum step size during minimization. [default: 0.1]')
@click.option('--min-n-min', 'min_n_min', default=DEFAULT_MIN_N_MIN, type=int,
              help='Minimum number of steps moving in the correct direction before dt is updated. [default: 2]')
@click.option('--force-conv', default=None, type=float,
              help='Force convergence criterion in eV/Å, overrides --min-cycles and --min-steps. [default: None]')
@flash_options
@click.option('--help', '-h', is_flag=True, help='Show command help.')
def fire_optimization(
    input_file: Optional[str],
    output_file: Optional[str],
    log_file: Optional[str],
    model_path: Optional[str],
    precision: str,
    lr_cutoff: float,
    dispersion_damping: float,
    buffer_sr: float,
    buffer_lr: float,
    total_charge: int,
    num_unpaired_electrons: int,
    min_cycles: int,
    min_steps: int,
    min_start_dt: float,
    min_max_dt: float,
    min_n_min: int,
    force_conv: Optional[float],
    kspace_electrostatics: Optional[str],
    kspace_smearing: float,
    kspace_spacing: float,
    kspace_interp_nodes: int,
    kspace_npt_cycles: Optional[int],
    kspace_dispersion: Optional[str],
    kspace_dispersion_smearing: float,
    kspace_dispersion_spacing: float,
    kspace_dispersion_interp_nodes: int,
    charge_embed_total_charge: Optional[float],
    charge_equilibration_total_charge: Optional[float],
    help: bool,
    overwrite: bool = False,
    engine: str = 'auto',
    flash_mode: str = 'auto',
    flash_mixed: Optional[bool] = None,
    flash_devices: int = 1,
    flash_kernels: str = 'auto',
) -> None:
    """Relax the starting structure with the FIRE algorithm. The last frame in
    the output contains the final geometry.

    \b
    so3lr opt --input molecule.xyz --output relaxed.xyz \\
        --lr-cutoff 100
    """
    # Print help
    if _help_or_require_input(help, **{'--input': input_file}):
        return

    # HDF5 output is not supported for `opt` (the writer falls back to xyz
    # silently otherwise, leaving the file in a different location than the
    # banner advertises). Error out early so the user picks an .xyz/.extxyz path.
    if output_file is not None and Path(output_file).suffix.lower() in ('.hdf5', '.h5'):
        raise click.UsageError(
            f"--output '{output_file}': HDF5 output is not supported for `so3lr opt`. "
            f"Use an .xyz or .extxyz extension instead."
        )

    # Generate default output file name if not provided
    if input_file is not None and output_file is None:
        input_path = Path(input_file)
        output_file = f"{input_path.stem}_opt.xyz"

    # Generate default log file name based on output file if not explicitly provided
    if log_file is None:
        # Use with_suffix so the log file lands next to --output, not in CWD.
        log_file = str(Path(output_file).with_suffix('.log'))

    # Create settings dictionary
    settings = {
        'input_file': input_file,
        'output_file': output_file,
        'model_path': model_path,
        'min_cycles': min_cycles,
        'min_steps': min_steps,
        'min_start_dt': min_start_dt,
        'min_max_dt': min_max_dt,
        'min_n_min': min_n_min,
        'force_convergence': force_conv,
        'precision': precision,
        'lr_cutoff': lr_cutoff,
        'dispersion_damping': dispersion_damping,
        'buffer_size_multiplier_sr': buffer_sr,
        'buffer_size_multiplier_lr': buffer_lr,
        'total_charge': total_charge,
        'num_unpaired_electrons': num_unpaired_electrons,
        'kspace_electrostatics': kspace_electrostatics,
        'kspace_smearing': kspace_smearing,
        'kspace_spacing': kspace_spacing,
        'kspace_interp_nodes': kspace_interp_nodes,
        'kspace_dispersion': kspace_dispersion,
        'kspace_dispersion_smearing': kspace_dispersion_smearing,
        'kspace_dispersion_spacing': kspace_dispersion_spacing,
        'kspace_dispersion_interp_nodes': kspace_dispersion_interp_nodes,
        'charge_embed_total_charge': charge_embed_total_charge,
        'charge_equilibration_total_charge': charge_equilibration_total_charge,
        'overwrite': overwrite,
        'engine': engine,
        'flash_mode': flash_mode,
        'flash_mixed': flash_mixed,
        'flash_devices': flash_devices,
        'flash_kernels': flash_kernels,
    }
    settings['log_file'] = log_file
    settings['output_format'] = infer_output_format(output_file)
    _refuse_existing_outputs(settings, task='opt')
    long_range_note = _resolve_long_range(settings, input_file)

    prep_err = None
    try:
        prepare_cpu_engine(settings)    # engine cpu: before the display starts JAX (see _execute_md)
        reserve_gpu(settings, task='opt')
    except Exception as exc:
        prep_err = exc
    with _command_display(settings, failure='Optimization failed', log_file=log_file, record=True,
                          operation='optimization'):
        if prep_err is not None:
            raise prep_err
        logger.info("=" * 60)
        logger.info(f"SO3LR Geometry Optimization (v{__version__})")
        logger.info("=" * 60)
        logger.info(f"Initial geometry:          {input_file}")
        logger.info(f"Output geometry:           {output_file}")
        logger.info(f"Log file:                  {log_file}")
        logger.info(f"Total charge:              {total_charge}")
        logger.info(f"Spin (unpaired e-):        {num_unpaired_electrons}")
        # Mirror the MD / eval banner: log the resolved short name even when the
        # user did not pass --model (otherwise the user has no record of which
        # bundled checkpoint was loaded by default, e.g. so3lr-tauri-m vs. legacy v1).
        from so3lr.model_registry import DEFAULT_MODEL, available_models
        _model = model_path or DEFAULT_MODEL
        _kind = 'bundled' if _model in available_models() else 'custom path'
        logger.info(f"Force field:               {_model} ({_kind})")
        logger.info(f"Long-range cutoff:         {settings['lr_cutoff']} Å")
        _log_long_range(settings, long_range_note)

        if force_conv is not None:
            logger.info(f"Force convergence:         {force_conv} eV/Å")

        else:
            logger.info(f"Minimization cycles:       {min_cycles} cycles, each {min_steps} steps")

        logger.info(f"Initial step size:         {min_start_dt} Å")
        logger.info(f"Maximum step size:         {min_max_dt} Å")
        logger.info(f"Min steps between updates: {min_n_min}")
        logger.info(f"Precision:                 {precision}")
        logger.info(f"Dispersion damping:        {dispersion_damping} Å")
        logger.info(f"Short-range buffer:        {buffer_sr}")
        logger.info(f"Long-range buffer:         {buffer_lr}")
        logger.info("=" * 60)
        get_hardware_info()
        # Run optimization
        time_start = time.time()
        perform_min(settings)
        time_end = time.time()
        logger.info("=" * 60)
        logger.info('Optimization execution finished.')
        logger.info(f'Total runtime: {_format_runtime(time_end - time_start)}')

# Define the 'nvt' subcommand
@cli.command(name='nvt', short_help='NVT dynamics with a Nose–Hoover thermostat',
             help='Run molecular dynamics at constant temperature and volume (NVT) with a Nose–Hoover thermostat. '
                  'This example runs for 1 ps at 300 K and saves a frame every 10 fs.\n\n'
                  f'\b\n{NVT_EXAMPLE}')
@common_io_options()
@common_model_options
@kspace_options
@kspace_dispersion_options
@common_md_options
@thermostat_options
@flash_options
def nvt_md(**kwargs) -> None:
    run_md_simulation(ensemble='nvt', **kwargs)


# Define the 'nvt-langevin' subcommand
@cli.command(name='nvt-langevin', short_help='NVT dynamics with a Langevin thermostat')
@common_io_options()
@common_model_options
@kspace_options
@kspace_dispersion_options
@common_md_options
@langevin_options
@flash_options
def nvt_langevin_md(**kwargs) -> None:
    """Run molecular dynamics at constant temperature and volume (NVT) with a
    Langevin thermostat.

    \b
    so3lr nvt-langevin --input molecule.xyz \\
        --temperature 300 --dt 0.5 \\
        --md-cycles 100 --md-steps 20
    """
    run_md_simulation(ensemble='nvt-langevin', **kwargs)


# Define the 'npt' subcommand
@cli.command(name='npt', short_help='NPT dynamics at constant temperature and pressure')
@common_io_options()
@common_model_options
@kspace_options
@kspace_dispersion_options
@common_md_options
@thermostat_options
@barostat_options
@flash_options
def npt_md(**kwargs) -> None:
    """Run molecular dynamics at constant temperature and pressure (NPT).
    The input structure must include a periodic cell.

    The box scales equally in all directions by default. Set
    `npt_coupling: semi-isotropic` in settings YAML to use experimental
    semi-isotropic coupling.

    \b
    so3lr npt --input box.xyz --temperature 300 --pressure 1 \\
        --dt 0.5 --md-cycles 100 --md-steps 20
    """
    run_md_simulation(ensemble='npt', **kwargs)


# Define the 'nve' subcommand
@cli.command(name='nve', short_help='NVE dynamics at constant volume and energy')
@common_io_options()
@common_model_options
@kspace_options
@kspace_dispersion_options
@common_md_options
@flash_options
def nve_md(**kwargs) -> None:
    """Run molecular dynamics at constant volume and energy (NVE).
    Use --temperature to set the temperature for sampling initial velocities.
    The kinetic temperature evolves freely during the run.

    \b
    so3lr nve --input molecule.xyz --temperature 300 \\
        --dt 0.5 --md-cycles 100 --md-steps 20
    """
    run_md_simulation(ensemble='nve', **kwargs)


# Define the 'many' subcommand: so3lr.flash.many's script (python -m so3lr.flash.many) under the CLI,
# with its defaults (many.OPT, many.MD)
@cli.command(name='many', short_help='Optimize and run MD on many molecules, one CPU core each')
@click.argument('inputs', nargs=-1, type=click.Path(exists=True, dir_okay=False))
@click.option('--out', 'out', type=click.Path(file_okay=False), default=None,
              help='Directory for the results: opt/ and md/ trajectories, results.jsonl, summary.json, logs/.')
@click.option('--model', '--model_path', '--model-path', 'model_path', type=str, default=None,
              callback=_validate_model_choice, help=MODEL_HELP)
@click.option('--precision', default='mixed', type=click.Choice(['mixed', 'float32', 'float64']),
              help='mixed: float32 model, float64 positions and sums. [default: mixed]')
@click.option('--lr-cutoff', default=100.0, type=float,
              help='Long-range cutoff in Å (free space). [default: 100]')
@click.option('--cores-per-worker', default='auto',
              help='Cores a worker process: an integer, or auto (one each, more where there are fewer '
                   'molecules than cores). [default: auto]')
@click.option('--workers', type=click.IntRange(min=1), default=None,
              help='At most this many worker processes. [default: every core, or group of cores]')
@click.option('--smt', is_flag=True, help='A worker on each hardware thread (two a core) instead of one a core.')
@click.option('--optimizer', default=MANY_OPT['optimizer'],
              help=f"ASE optimizer (LBFGS, BFGS, FIRE, ...). [default: {MANY_OPT['optimizer']}]")
@click.option('--fmax', default=MANY_OPT['fmax'], type=float,
              help=f"Force convergence of the optimization in eV/Å. [default: {MANY_OPT['fmax']:g}]")
@click.option('--opt-steps', default=MANY_OPT['steps'], type=click.IntRange(min=0),
              help=f"Optimization steps at most (0: none). [default: {MANY_OPT['steps']}]")
@click.option('--md-steps', default=MANY_MD['steps'], type=click.IntRange(min=0),
              help=f"MD steps (0: none). [default: {MANY_MD['steps']}]")
@click.option('--opt-only', is_flag=True, help='Optimize only (--md-steps 0).')
@click.option('--dt', default=MANY_MD['dt'], type=float, help=f"MD timestep in fs. [default: {MANY_MD['dt']:g}]")
@click.option('--temperature', default=MANY_MD['temperature'], type=float,
              help=f"MD temperature in K. [default: {MANY_MD['temperature']:g}]")
@click.option('--friction', default=MANY_MD['friction'], type=float,
              help=f"Langevin friction in 1/fs; 0: velocity Verlet (NVE). [default: {MANY_MD['friction']:g}]")
@click.option('--traj-every', default=MANY_MD['traj_every'], type=click.IntRange(min=1),
              help=f"MD frames every this many steps. [default: {MANY_MD['traj_every']}]")
@click.option('--seed', default=MANY_MD['seed'], type=int,
              help=f"Velocity and noise seed (plus each molecule's index). [default: {MANY_MD['seed']}]")
@click.option('--compile-cache', default='auto',
              help='JAX compilation cache shared by the workers: a directory, auto (node-local) or none. [default: auto]')
@click.option('--limit', type=click.IntRange(min=1), default=None, help='The first this many molecules only.')
@click.option('--overwrite/--no-overwrite', 'overwrite', default=False,
              help="Replace an earlier run's results in --out. [default: refuse]")
@click.option('--help', '-h', is_flag=True, help='Show command help.')
def many_command(inputs, out, model_path, precision, lr_cutoff, cores_per_worker, workers, smt, optimizer, fmax,
                 opt_steps, md_steps, opt_only, dt, temperature, friction, traj_every, seed, compile_cache, limit,
                 overwrite, help) -> None:
    """Optimize and then run MD on each of many molecules on the CPU engine, spread over worker
    processes pinned to one core each (more for large molecules), every frame of every input
    file. Molecules in free space only, without fixed atoms; charge and multiplicity from each
    structure's info (as for So3lrCalculator). Exits 1 if any molecule failed (results.jsonl says why).

    \b
    so3lr many mols.extxyz --out results
    so3lr many mols.extxyz --out results --opt-only
    """
    if _help_or_require_input(help, **{'INPUTS': inputs, '--out': out}):
        return
    if cores_per_worker != 'auto' and not str(cores_per_worker).isdigit():
        raise click.BadParameter("an integer, or auto", param_hint="'--cores-per-worker'")
    from ..flash import many
    try:
        many.run_files(inputs, out, limit=limit, model=model_path,
                       cores_per_worker=cores_per_worker if cores_per_worker == 'auto' else int(cores_per_worker),
                       workers=workers, smt=smt, opt=dict(optimizer=optimizer, fmax=fmax, steps=opt_steps),
                       md=dict(steps=0 if opt_only else md_steps, dt=dt, temperature=temperature, friction=friction,
                               traj_every=traj_every, seed=seed),
                       precision=precision, lr_cutoff=lr_cutoff,
                       compile_cache=None if compile_cache == 'none' else compile_cache, overwrite=overwrite)
    except (OSError, ValueError) as exc:        # refused before any worker started: one line, no traceback
        raise click.ClickException(str(exc)) from exc


# Define the 'eval' subcommand
@cli.command(name='eval', short_help='Evaluate a model on a dataset',
             help='Predict energies, forces or other values for a dataset. Compare with reference values '
                  'when they are present. Use --save-to to keep the predictions in an extended XYZ file.\n\n'
                  '\b\nso3lr eval --datafile dataset.extxyz \\\n'
                  '    --save-to predictions.extxyz')
# Input/Output group
@click.option('--datafile', '--data-file', '--datafile_path', 'datafile',
              type=click.Path(exists=True, dir_okay=False), required=False,
              help='Path to dataset file containing structures to evaluate '
                   '(extxyz or any ASE-readable format, e.g. xyz, pdb, cif).')
@click.option('--save-to', type=click.Path(), default=None,
              help='Save the predictions to an .extxyz file.')
@click.option('--log-file', default=None, type=click.Path(),
              help='File to write logs to [default: None].')
@click.option('--overwrite/--no-overwrite', 'overwrite', default=False,
              help='If the --save-to output already exists, overwrite it. '
                   'Default is to refuse (rename your previous run, or pass --overwrite).')
# Model settings group
@click.option('--model', '--model_path', 'model_path', type=str, default=None,
              callback=_validate_model_choice, help=MODEL_HELP)
@click.option('--precision', default=DEFAULT_PRECISION, type=click.Choice(PRECISIONS), help=PRECISION_HELP)
@click.option('--lr-cutoff', default=DEFAULT_LR_CUTOFF, type=float,
              help=f'Long-range cutoff distance in Å. [default: {PME_LR_CUTOFF:g} when every structure is '
                   f'periodic (k-space), {DEFAULT_LR_CUTOFF:g} otherwise and for the original so3lr model, '
                   f'which keeps real space]')
@click.option('--dispersion-damping', 'dispersion_damping', default=DEFAULT_DISPERSION_DAMPING, type=float,
              help=f'Dispersion interactions start to switch off at (lr_cutoff - dispersion_damping) Å. [default: {DEFAULT_DISPERSION_DAMPING}].')
@click.option('--total-charge', 'total_charge', default=None, type=int,
              help='Override total charge for every structure in the dataset. '
                   'If omitted, the per-structure `charge=` field in extxyz info{} is used '
                   '(defaulting to 0 when absent).')
@click.option('--spin', 'num_unpaired_electrons', default=None, type=int,
              help='Override spin (number of unpaired electrons = multiplicity - 1) for every '
                   'structure. If omitted, the per-structure `multiplicity=` field in extxyz '
                   'info{} is used (defaulting to 1 when absent, i.e. singlet).')
# Evaluation settings
@click.option('--batch-size', default=1, type=int,
              help='Number of molecules per batch. '
                   '[default: 1; consider 16-64 on GPU for throughput on large datasets]')
@click.option('--targets', default='forces,dipole_vec,hirshfeld_ratios', type=str,
              help='Comma-separated list of targets to evaluate. '
                   'Standard targets: forces, energy, dipole_vec, hirshfeld_ratios '
                   '(canonical; aliases hirsh_ratios and a0_ratios are accepted, '
                   'and the new so3lr-tauri-s/m/l models report ratios as a0_ratios). '
                   'Observables (saved to output, metrics only if ground truth exists): '
                   'nn_energy, partial_charges (alias: charges), electrostatic_energy, dispersion_energy, '
                   'nlh_repulsion (canonical for so3lr-tauri-s/m/l; legacy models use zbl_repulsion), '
                   'electrostatic_energy_undamped, dispersion_energy_undamped. '
                   'Embeddings: x (final-layer per-atom features, saved to <output>_x.npz). '
                   '[default: forces,dipole_vec,hirshfeld_ratios]')
@click.option('--jit-compile/--no-jit-compile', 'jit_compile', default=True,
              help='Use JIT compilation for speed. [default: enabled]')
@click.option('--charge-embed-total-charge', 'charge_embed_total_charge', default=None, type=float,
              help='Total charge seen by the charge EMBEDDING only. Unset (default) '
                   'follows --total-charge; 0 embeds a neutral system. Independent '
                   'of --charge-equilibration-total-charge.')
@click.option('--charge-equilibration-total-charge', 'charge_equilibration_total_charge', default=None, type=float,
              help='Total charge that charge EQUILIBRATION conserves to. Unset (default) '
                   'follows --total-charge; 0 conserves to neutral. Independent of '
                   '--charge-embed-total-charge.')
@kspace_electrostatics_options
@kspace_dispersion_options
@flash_options(allow_cpu=False)
# Help option
@click.option('--help', '-h', is_flag=True, help='Show command help.')
def eval_model(
    # Input/Output group
    datafile: str,
    save_to: Optional[str],
    log_file: Optional[str],
    # Model settings group
    model_path: Optional[str],
    precision: str,
    lr_cutoff: float,
    dispersion_damping: float,
    total_charge: Optional[int],
    num_unpaired_electrons: Optional[int],
    charge_embed_total_charge: Optional[float],
    charge_equilibration_total_charge: Optional[float],
    # Evaluation settings
    batch_size: int,
    targets: str,
    jit_compile: bool,
    # K-space settings
    kspace_electrostatics: Optional[str],
    kspace_smearing: float,
    kspace_spacing: float,
    kspace_interp_nodes: int,
    kspace_dispersion: Optional[str],
    kspace_dispersion_smearing: float,
    kspace_dispersion_spacing: float,
    kspace_dispersion_interp_nodes: int,
    # Output policy
    overwrite: bool,
    # Help option
    help: bool,
    # the engine (SO3LR-Flash for energies and forces of periodic structures and ones with no box)
    engine: str = 'auto',
    flash_mode: str = 'auto',
    flash_mixed: Optional[bool] = None,
    flash_devices: int = 1,
    flash_kernels: str = 'auto',
) -> None:
    """
    Evaluate SO3LR model on a dataset.

    This command evaluates the SO3LR model on a dataset of molecular structures.
    It calculates metrics for the specified targets and can optionally save the
    predictions to a file in the extxyz format.

    Example:
        so3lr eval --datafile dataset.extxyz --save-to predictions.extxyz
    """
    # Print help if needed
    if _help_or_require_input(help, **{'--datafile': datafile}):
        return

    # Set default output file name if needed
    output_file = save_to if save_to else f"{Path(datafile).stem}_eval.extxyz"

    # Generate default log file name based on output file if not explicitly provided.
    # Only auto-derive when predictions are actually being saved: without --save-to
    # we have no real output basename to anchor the log to, and creating a
    # `<datafile>_eval.log` next to an extxyz that is never written is misleading.
    # The documented default for --log-file is None (console-only) — honor that.
    if log_file is None and save_to is not None:
        # Use with_suffix so the log file lands next to --output, not in CWD.
        log_file = str(Path(output_file).with_suffix('.log'))

    # Checked before the display opens: a usage problem is one line, not a stopped run
    # (click already checked that --datafile exists). Honors --overwrite so eval, opt, MD and finetune all use the same opt-in
    # policy (refuse by default; pass --overwrite to truncate). The downstream
    # evaluate_so3lr_on() repeats this check for callers that bypass the CLI.
    if save_to and Path(save_to).exists() and not overwrite:
        raise click.ClickException(
            f"Output file already exists: {save_to}. Refusing to overwrite. "
            f"Pass --overwrite to overwrite, or choose a different --save-to.")

    settings = dict(
        datafile=datafile, batch_size=batch_size, lr_cutoff=lr_cutoff, dispersion_damping=dispersion_damping,
        jit_compile=jit_compile, save_to=save_to, model_path=model_path, precision=precision, targets=targets,
        log_file=log_file, total_charge=total_charge, num_unpaired_electrons=num_unpaired_electrons,
        overwrite=overwrite, charge_embed_total_charge=charge_embed_total_charge,
        charge_equilibration_total_charge=charge_equilibration_total_charge,
        kspace_electrostatics=kspace_electrostatics, kspace_smearing=kspace_smearing,
        kspace_spacing=kspace_spacing, kspace_interp_nodes=kspace_interp_nodes,
        kspace_dispersion=kspace_dispersion, kspace_dispersion_smearing=kspace_dispersion_smearing,
        kspace_dispersion_spacing=kspace_dispersion_spacing,
        kspace_dispersion_interp_nodes=kspace_dispersion_interp_nodes,
        engine=engine, flash_mode=flash_mode, flash_mixed=flash_mixed, flash_devices=flash_devices, flash_kernels=flash_kernels)
    # K-space for a dataset of periodic structures only (a mixed one keeps real space) unless set otherwise
    long_range_note = _resolve_long_range(settings, datafile, fit_cell=False, index=None)
    from so3lr.model_registry import DEFAULT_MODEL, available_models
    _model = model_path or DEFAULT_MODEL
    _kind = 'bundled' if _model in available_models() else 'custom path'
    # Evaluation shows the live display like MD, but keeps no run journal.
    display_settings = dict(settings, input_file=datafile, output_file=save_to)
    prep_err = None
    try:
        reserve_gpu(settings, task='eval')  # before the display, whose logger starts JAX (see _execute_md)
    except Exception as exc:
        prep_err = exc
    with _command_display(display_settings, failure='Evaluation failed', log_file=log_file,
                          operation='evaluation', model=_model):
        if prep_err is not None:
            raise prep_err
        if save_to:
            Path(save_to).parent.mkdir(parents=True, exist_ok=True)
        # Log all settings
        logger.info("=" * 60)
        logger.info(f"SO3LR Model Evaluation (v{__version__})")
        logger.info("=" * 60)
        logger.info(f"Dataset file:              {datafile}")
        logger.info(f"Output file:               {output_file if save_to else 'Not saving'}")
        logger.info(f"Log file:                  {log_file}")
        logger.info(f"Batch size:                {batch_size}")
        # Mirror the MD-side banner: show the resolved short name (so the user knows
        # which bundled checkpoint actually loaded — so3lr-tauri-s/m/l/so3lr — instead of
        # the generic 'SO3LR' label) and tag it as bundled vs. a custom-path model.
        logger.info(f"Force field:               {_model} ({_kind})")
        logger.info(f"Precision:                 {precision}")
        logger.info(f"Long-range cutoff:         {settings['lr_cutoff']} Å")
        logger.info(f"Dispersion damping:        {dispersion_damping} Å")
        logger.info(f"Total charge:              {'(from info{} or 0)' if total_charge is None else total_charge}")
        logger.info(f"Spin (unpaired e-):        {'(from info{} or 0)' if num_unpaired_electrons is None else num_unpaired_electrons}")
        logger.info(f"JIT compilation:           {'Enabled' if jit_compile else 'Disabled'}")
        if save_to:
            logger.info(f"Saving to:                 {save_to}")
            logger.info(f"Overwrite if exists:       {'Yes' if overwrite else 'No (default)'}")
        logger.info(f"Targets:                   {targets}")
        _log_long_range(settings, long_range_note)
        logger.info("=" * 60)

        # Log hardware info
        get_hardware_info()

        # Call the evaluate_so3lr_on function from so3lr_eval.py
        evaluate_so3lr_on(**settings)
        logger.info("=" * 60)
        logger.info("Evaluation completed successfully!")

        if save_to:
            logger.info(f"Predictions saved to: {save_to}")


# Define the 'finetune' subcommand
class _StrategyChoice(click.Choice):
    """--strategy choices; a removed strategy says what replaces it instead of listing the choices."""

    def convert(self, value, param, ctx):
        if value in REMOVED_FINETUNING_STRATEGIES:
            self.fail(f'{value} was removed: {REMOVED_FINETUNING_STRATEGIES[value]}', param, ctx)
        return super().convert(value, param, ctx)


@cli.command(name='finetune', short_help='Fine-tune a model on your data',
             help='Adapt an existing model to your dataset. Checkpoints go into --workdir.\n\n'
                  '\b\nso3lr finetune --datafile dataset.extxyz \\\n'
                  '    --workdir finetuned --num-train 50 --num-valid 10')
# Input/Output group
@click.option('--workdir', '--work-dir', '--workdir_path', 'workdir',
              type=click.Path(), help='Working directory for fine-tuned model checkpoints and logs.')
@click.option('--datafile', '--data-file', '--datafile_path', 'datafile',
              type=click.Path(), help='Required. Path to an ASE-readable dataset file (e.g. extxyz) or .npz used '
                   'for finetuning. If --config lists TFDS shards under data.datasets, those are '
                   'used instead and this path is not read.')
@click.option('--log-file', default=None, type=click.Path(),
              help='File to write logs to [default: None].')
# Finetuning settings.
@click.option('--strategy', type=_StrategyChoice(list(FINETUNING_STRATEGY_NAMES)), metavar='NAME',
              default='full', help=f'Choose a fine-tuning strategy from {", ".join(FINETUNING_STRATEGY_NAMES)}. '
                                   '[default: full]')
@click.option('--config', '--config_path', 'config_path', type=click.Path(exists=False), default=None,
              help='Path to the finetuning config (YAML only; unlike `so3lr train --config`, JSON is not supported here). '
                   'If not provided, defaults to so3lr/config/finetune.yaml shipped with the package. [default: None]')
@click.option('--model', '--model_path', 'model_path', type=click.Path(exists=False), default=None,
              callback=_validate_model_choice,
              help='Path to MLFF model directory. If not provided, SO3LR is used. [default: None]')
# Training settings
@click.option('--num-train', '--num_train', default=None, type=int, help='Number of data points used for gradient calculations.')
@click.option('--num-valid', '--num_valid', default=None, type=int, help='Number of data points used for validation.')
# Help option
@click.option('--help', '-h', is_flag=True, help='Show command help.')
def finetune_model(
    # Input/Output group
    workdir: str,
    datafile: str,
    log_file: Optional[str],
    # Finetuning settings.
    strategy: str,
    model_path: Optional[str],
    config_path: Optional[str],
    # Training settings
    num_train: Optional[int],
    num_valid: Optional[int],
    # Help option
    help: bool
) -> None:
    """
    Finetune SO3LR or MLFF model on a dataset.

    This command finetunes the SO3LR model or another MLFF model on a dataset of molecular structures.

    Example:
        so3lr finetune --datafile dataset.extxyz --workdir finetune_so3lr --num-train 50 --num-valid 10
    """
    # Print help if needed (and reject the trivial `--workdir foo` invocation
    # that previously crashed with TypeError because `datafile` was None).
    if _help_or_require_input(help, **{'--datafile': datafile, '--workdir': workdir}):
        return

    # Generate default log file name based on output file if not explicitly provided
    if log_file is None:
        log_file = Path(workdir).resolve() / "finetuning.log"

    # Checked before the display opens: a usage problem is one line, not a stopped run.
    if not Path(datafile).exists():
        raise click.ClickException(f"Dataset file not found: {datafile}")

    from so3lr.model_registry import DEFAULT_MODEL
    # Fine-tuning shows the live display like MD, with a run journal next to the log.
    display_settings = dict(input_file=datafile, output_file=workdir, log_file=str(log_file))
    with _command_display(display_settings, failure='Fine-tuning failed', log_file=log_file, record=True,
                          operation='training', model=model_path or DEFAULT_MODEL,
                          plan=f'fine-tune · {strategy} strategy'):
        # Log all settings
        logger.info("=" * 60)
        logger.info(f"SO3LR Model Finetuning (v{__version__})")
        logger.info("=" * 60)
        logger.info(f"Dataset file:              {datafile}")
        logger.info(f"Workdir:                   {workdir}")
        logger.info(f"Finetuning strategy:       {strategy}")
        logger.info(f"Force field:               {'Custom MLFF' if model_path else 'SO3LR'}")
        if model_path is not None:
            logger.info(f"Model path:                {model_path}")
        logger.info(f"Config:                    {'Custom' if config_path else 'Default'}")
        if config_path is not None:
            logger.info(f"Config path:               {config_path}")
        logger.info(f"Number training points:    {num_train}")
        logger.info(f"Number validation points:  {num_valid}")
        logger.info("=" * 60)

        # Log hardware info
        get_hardware_info()

        time_start = time.time()
        finetune_so3lr(
            datafile=datafile,
            workdir=workdir,
            strategy=strategy,
            num_train=num_train,
            num_valid=num_valid,
            model_path=model_path,
            config_path=config_path,
            log_file=log_file
        )
        logger.info("=" * 60)
        logger.info("Fine-tuning completed successfully!")
        logger.info(f"Total runtime: {_format_runtime(time.time() - time_start)}")


def _config_workdir(config_path):
    """The model directory a training config names, for the display; None if unreadable."""
    try:
        with open(config_path) as stream:
            workdir = (yaml.safe_load(stream) or {}).get('workdir')  # JSON is YAML too
    except (OSError, yaml.YAMLError, AttributeError):
        return None
    return str(workdir) if workdir else None


@cli.command(name='train', short_help='Train a model from a configuration file')
@click.option('--config', 'config_path', type=click.Path(exists=True, dir_okay=False), default=None,
              help='Path to the training config file (YAML or JSON).')
@click.option('--log-file', default=None, type=click.Path(),
              help='Write a training log. [default: <config stem>.log, next to the config]')
@click.option('--help', '-h', is_flag=True, help='Show command help.')
def train_model(
    config_path: Optional[str],
    log_file: Optional[str],
    help: bool
) -> None:
    """Train a SO3krates model from a configuration file. The file specifies
    the dataset, model and training settings.

    \b
    so3lr train --config config.yaml
    """
    if _help_or_require_input(help, **{'--config': config_path}):
        return

    # Setup logging: default the log file to the config name with a .log
    # extension (e.g. `config.yaml` -> `config.log`).
    if log_file is None:
        log_file = str(Path(config_path).with_suffix('.log'))

    # Training shows the live display like MD, with a run journal next to the log.
    display_settings = dict(input_file=config_path, output_file=_config_workdir(config_path), log_file=log_file)
    with _command_display(display_settings, failure='Training failed', log_file=log_file, record=True,
                          operation='training', plan='train from the config file'):
        # Log all settings
        logger.info("=" * 60)
        logger.info(f"SO3LR Model Training (v{__version__})")
        logger.info("=" * 60)
        logger.info(f"Config file:               {config_path}")
        logger.info(f"Log file:                  {log_file}")
        logger.info("=" * 60)

        # Log hardware info
        get_hardware_info()

        # Run training
        time_start = time.time()
        train_so3lr(config_path=config_path, log_file=log_file)
        time_end = time.time()
        logger.info("=" * 60)
        logger.info("Training completed successfully!")
        logger.info(f"Total runtime: {_format_runtime(time_end - time_start)}")


# Define the 'tune-ewald' subcommand
@cli.command(name='tune-ewald', short_help='Tune Ewald, PME or P3M parameters')
@click.option('--settings', type=click.Path(exists=True, dir_okay=False), default=None,
              help='Read the structure path and tuning settings from YAML.')
@common_io_options(output_help='Accepted for compatibility. Recommendations go in the log.',
                   log_help='Write the recommended parameters and error estimates. '
                            '[default: <settings stem>.log or <input stem>_tune-kspace.log]',
                   overwrite_help='Accepted for compatibility.')
@common_model_options
@_kspace(automatic=False)
@click.option('--jit-compile/--no-jit-compile', 'jit_compile', default=True,
              help='Use JIT compilation for speed. [default: enabled]')
@click.option('--engine', 'engine', default='auto', type=click.Choice([e for e in ENGINES if e != 'cpu']),
              help='auto: tune PME or 4-node P3M on the flash engine (its charges, and timings of its force calls, '
                   'with no per-edge arrays: tens of thousands of atoms fit a GPU) whenever flash takes the '
                   'structure, else on the neighbour-list potential; the log says which and why. standard '
                   'forces the neighbour lists, flash forces flash (an error where it cannot run, e.g. for '
                   'Ewald or cutoff tuning, which auto runs on the neighbour lists). [default: auto]')
@click.option('--help', '-h', is_flag=True, help='Show command help.')
@click.pass_context
def tune_ewald(
    ctx: click.Context,
    settings: Optional[str],
    # Input/Output group
    input_file: str,
    output_file: Optional[str],
    log_file: Optional[str],
    overwrite: bool,
    # Model settings group
    model_path: Optional[str],
    precision: str,
    lr_cutoff: float,
    dispersion_damping: float,
    buffer_sr: float,
    buffer_lr: float,
    total_charge: int,
    num_unpaired_electrons: int,
    jit_compile: bool,
    engine: str,
    kspace_electrostatics: str,
    kspace_smearing: float,
    kspace_spacing: float,
    kspace_interp_nodes: int,
    kspace_npt_cycles: Optional[int],
    # Accepted because common_model_options supplies it; k-space tuning does
    # not apply it, since what is being tuned is grid convergence.
    charge_embed_total_charge: Optional[float],
    charge_equilibration_total_charge: Optional[float],
    # Help option
    help: bool
) -> None:
    """Find long-range settings for a periodic structure. The log includes
    recommended settings you can copy into an MD command or YAML file.

    \b
    so3lr tune-ewald --input box.xyz \\
        --kspace-electrostatics pme
    """
     # Print help if needed (and handle the no-args invocation that
     # previously fell through and crashed when input_file was None).
    if _help_or_require_input(help, **{'--input or --settings': input_file or settings}):
        return

    # Load settings from file if provided
    settings_dict: Dict[str, Any] = {}
    if settings is not None:
        try:
            settings_path = Path(settings).expanduser().resolve()
            if not settings_path.exists():
                raise FileNotFoundError(f'Settings file not found: {settings}')

            settings_dict = load_settings_yaml(settings_path)

            logger.info(f"Loading settings from {settings}")
        except (FileNotFoundError, yaml.YAMLError) as e:
            logger.error(f"Error loading settings file: {str(e)}")
            sys.exit(1)

        # Same alias + unknown-key validation as the top-level --settings path.
        apply_yaml_key_aliases(settings_dict)
        validate_yaml_keys(settings_dict, settings_path)

    # CLI params with internal names; buffer_sr/buffer_lr map to longer internal names
    _cli_params = {
        'input_file':                input_file,
        'output_file':               output_file,
        'log_file':                  log_file,
        'model_path':                model_path,
        'precision':                 precision,
        'lr_cutoff':                 lr_cutoff,
        'dispersion_damping':        dispersion_damping,
        'buffer_size_multiplier_sr': buffer_sr,
        'buffer_size_multiplier_lr': buffer_lr,
        'total_charge':              total_charge,
        'num_unpaired_electrons':    num_unpaired_electrons,
        'jit_compile':               jit_compile,
        'engine':                    engine,
        'kspace_electrostatics':     kspace_electrostatics,
    }
    # CLI param names that differ from their internal key
    _cli_key_for = {'buffer_size_multiplier_sr': 'buffer_sr', 'buffer_size_multiplier_lr': 'buffer_lr'}
    for internal_key, val in _cli_params.items():
        cli_key = _cli_key_for.get(internal_key, internal_key)
        # Use the public Click API rather than the private `_parameter_source`
        # mapping; both behave identically on Click 8.x but the public method
        # is the documented forward-compatible accessor.
        if ctx.get_parameter_source(cli_key) == click.core.ParameterSource.COMMANDLINE:
            settings_dict[internal_key] = val
        else:
            settings_dict.setdefault(internal_key, val)
    # A settings file written for MD (the shipped template) may say auto: tune-ewald takes
    # periodic structures only, where auto means AUTO_KSPACE_METHOD's electrostatics.
    if str(settings_dict.get('kspace_electrostatics')).strip().lower() == 'auto':
        settings_dict['kspace_electrostatics'] = AUTO_KSPACE_METHOD['kspace_electrostatics']

    # Default the log file to the settings YAML name with a .log extension when
    # a settings file is given (e.g. `tune.yaml` -> `tune.log`); otherwise fall
    # back to the input-geometry name.
    if settings_dict.get('log_file') is None:
        if settings is not None:
            settings_dict['log_file'] = str(Path(settings).with_suffix('.log'))
        else:
            settings_dict['log_file'] = f"{Path(input_file).stem}_tune-kspace.log"

    # tune-ewald shows the live display like MD, without a run journal; it writes no output file.
    display_settings = dict(settings_dict, output_file=None)
    method = settings_dict.get('kspace_electrostatics') or settings_dict.get('kspace_dispersion')
    from so3lr.model_registry import DEFAULT_MODEL
    prep_err = None
    try:
        reserve_gpu(settings_dict, task='tune')  # before the display, whose logger starts JAX (see _execute_md)
    except Exception as exc:
        prep_err = exc
    with _command_display(display_settings, failure='Tuning failed', log_file=settings_dict.get('log_file'),
                          operation='tuning', model=settings_dict.get('model_path') or DEFAULT_MODEL,
                          plan=f'tune {str(method).upper()} long-range settings'):
        if prep_err is not None:
            raise prep_err
        model_path = settings_dict.get('model_path')
        logger.info("=" * 60)
        logger.info(f"Tuner for k-space electrostatics for SO3LR (v{__version__})")
        logger.info("=" * 60)
        logger.info(f"Initial geometry:          {settings_dict.get('input_file')}")
        logger.info(f"Log file:                  {settings_dict.get('log_file')}")
        logger.info(f"Force field:               {'Custom MLFF' if model_path else 'SO3LR'}")
        if model_path is not None:
            logger.info(f"Model path:                {model_path}")
        logger.info(f"Precision:                 {settings_dict.get('precision')}")
        logger.info(f"Long-range cutoff:         {settings_dict.get('lr_cutoff')} Å")
        logger.info(f"Total charge:              {settings_dict.get('total_charge')}")
        logger.info(f"Spin (unpaired e-):        {settings_dict.get('num_unpaired_electrons')}")
        logger.info(f"JIT compilation:           {'Enabled' if settings_dict.get('jit_compile') else 'Disabled'}")

        # Log hardware info
        get_hardware_info()

        # Run tuning
        time_start = time.time()
        tune(settings_dict)
        time_end = time.time()
        logger.info("=" * 60)
        logger.info('Tuning completed successfully!')
        logger.info(f'Total runtime: {_format_runtime(time_end - time_start)}')


def main() -> None:
    """Entry point for the command line interface."""
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2') # Suppress TF logging

    from . import updates
    # The update check never delays a command: a background thread refreshes a
    # daily cache, and a newer release is announced when a command succeeds.
    check_updates = updates.allowed(quiet=bool({'-q', '--quiet'} & set(sys.argv[1:])))
    if check_updates:
        updates.start_refresh()
    try:
        _run_cli()
    except SystemExit as exit_:
        if check_updates and exit_.code in (None, 0):
            message = updates.notice(__version__)
            if message:
                click.secho(message, err=True, dim=True)
        raise


def _run_cli() -> None:
    # Standalone mode: click prints a usage error (missing file, bad choice,
    # unknown flag) as one line and exits 2, instead of raising a traceback.
    try:
        cli()
    except Exception as exc:
        # Only display-owned simulations have already preserved a traceback
        # in their log. Other commands and programmatic callers must retain
        # the original exception and its diagnostic traceback.
        if not getattr(exc, '_so3lr_traceback_preserved', False):
            raise
        if not getattr(exc, '_so3lr_reported', False):
            # The whole message (several lines for some errors); the traceback stays in the log.
            message = presentation.exception_message(exc)
            click.ClickException(presentation.terminal_text(message, allow_newlines=True)).show()
            details = presentation.failure_details(exc)
            if details:
                click.echo(details, err=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
