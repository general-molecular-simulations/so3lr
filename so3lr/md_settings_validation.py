"""Import-light settings helpers shared by the CLI and ``so3lr_md``: loading a
settings YAML, resolving the ensemble and the run's precision, checking the MD counts
and which output files a run would refuse to replace."""

import difflib
import logging
import math
import re
import stat
from numbers import Integral, Real
from pathlib import Path
from typing import Optional, Union

import yaml

ENSEMBLES = ('nve', 'nvt', 'nvt-langevin', 'npt')
PRECISIONS = ('float32', 'float64', 'mixed')
DEFAULT_PRECISION = 'mixed'
DEFAULT_PRESSURE = 1.0  # bar


def expand_indices(spec):
    """Expand a YAML index specification into a flat list of ints.

    Supported forms:
      - int:                       5             -> [5]
      - list / tuple (any mix):    [0, 1, 2]     -> [0, 1, 2]
                                   [0, "3-5"]    -> [0, 3, 4, 5]
      - inclusive range string:    "0-19"        -> [0, 1, ..., 19]
      - multi-token string:        "0-2, 5, 8-9" -> [0, 1, 2, 5, 8, 9]
        (tokens separated by commas and/or whitespace; each token is a single
        index or an inclusive "a-b" range with a <= b)
      - a NumPy array or integer of the above.

    Ranges "a-b" include BOTH endpoints. Negative indices are not supported.
    """
    def expand_token(tok):
        if isinstance(tok, bool):
            raise ValueError(f"Invalid index: {tok!r}")
        if isinstance(tok, Integral):
            return [int(tok)]
        if isinstance(tok, str):
            out = []
            for piece in tok.replace(',', ' ').split():
                if '-' in piece:
                    a, b = piece.split('-')
                    a, b = int(a), int(b)
                    if b < a:
                        raise ValueError(
                            f"Invalid index range '{piece}': end < start."
                        )
                    out.extend(range(a, b + 1))
                else:
                    out.append(int(piece))
            return out
        raise ValueError(f"Unsupported index token: {tok!r}")

    if hasattr(spec, 'tolist') and not isinstance(spec, str):   # NumPy array or scalar
        spec = spec.tolist()
    if isinstance(spec, (list, tuple)):
        result = []
        for item in spec:
            result.extend(expand_token(item))
        return result
    return expand_token(spec)


def canonical_ensemble(name) -> str:
    """The ensemble name perform_md expects. Case and '_' vs '-' do not matter
    (nvt_langevin is nvt-langevin); anything else raises with a did-you-mean."""
    canonical = str(name).strip().lower().replace('_', '-')
    if canonical not in ENSEMBLES:
        hint = difflib.get_close_matches(canonical, ENSEMBLES, n=1)
        raise ValueError(
            f"Unknown ensemble {name!r}; expected one of {', '.join(ENSEMBLES)}"
            + (f" (did you mean {hint[0]!r}?)" if hint else "") + ".")
    return canonical


def normalize_npt_coupling(npt_coupling: str) -> str:
    """Return 'isotropic' or 'semi-isotropic' (spaces/underscores/hyphens accepted).

    Semi-isotropic coupling is experimental. Fully anisotropic coupling is
    rejected: the integrator would evolve shear, but the neighbour-list,
    reciprocal-space and dispersion-tail paths assume an orthorhombic cell.
    """
    coupling = '-'.join(str(npt_coupling).strip().lower().replace('_', ' ').replace('-', ' ').split())
    if coupling == 'anisotropic':
        raise ValueError(
            "npt_coupling='anisotropic' is experimental and not supported by SO3LR MD: "
            "the cell would shear, but the neighbour-list, reciprocal-space and "
            "dispersion-tail paths assume an orthorhombic cell. Use 'isotropic' or "
            "the experimental 'semi-isotropic' (coupled x/y, independent z)."
        )
    if coupling not in ('isotropic', 'semi-isotropic'):
        raise ValueError(
            f"Unknown npt_coupling={npt_coupling!r}. Supported values: isotropic, semi-isotropic."
        )
    return coupling


CONSTRAINT_MODES = ('none', 'h_bonds', 'water', 'h_bonds_water')
NPT_BAROSTATS = ('auto', 'mtk', 'mc')
MC_ENERGY_KERNELS = ('strict', 'md')


def normalize_constraints(value) -> str:
    """The constraints setting as one of CONSTRAINT_MODES: none (unset, false), h_bonds (every
    X-H bond length), water (rigid waters) or h_bonds_water (both). Flash MD only."""
    if value is None or value is False:
        return 'none'
    mode = str(value).strip().lower().replace('-', '_').replace('+', '_')
    mode = {'hbonds': 'h_bonds', 'rigid_water': 'water', 'off': 'none'}.get(mode, mode)
    if mode not in CONSTRAINT_MODES:
        raise ValueError(f"constraints must be one of {', '.join(CONSTRAINT_MODES)} (received {value!r})")
    return mode


def normalize_npt_barostat(settings) -> str:
    """The NPT barostat of settings: 'mtk' (jax-md's Nose-Hoover MTK, the default without
    constraints) or 'mc' (flash's Monte Carlo barostat, the only one with constraints)."""
    kind = str(settings.get('npt_barostat') or 'auto').strip().lower()
    if kind not in NPT_BAROSTATS:
        raise ValueError(f"npt_barostat must be one of {', '.join(NPT_BAROSTATS)} (received {kind!r})")
    constrained = normalize_constraints(settings.get('constraints')) != 'none'
    if kind == 'auto':
        return 'mc' if constrained else 'mtk'
    if kind == 'mtk' and constrained:
        raise ValueError("npt_barostat mtk does not take constraints (its box scaling would break them and its "
                         "pressure lacks the constraint virial): npt_barostat mc (or auto)")
    return kind


def normalize_mc_energy_kernels(value) -> str:
    """mc_energy_kernels as one of MC_ENERGY_KERNELS: strict (unset: the Monte Carlo barostat's
    volume moves compare energies from strict flash kernels, whatever kernels the MD steps run)
    or md (the MD steps' kernels)."""
    kind = 'strict' if value is None else str(value).strip().lower()
    if kind not in MC_ENERGY_KERNELS:
        raise ValueError(f"mc_energy_kernels must be one of {', '.join(MC_ENERGY_KERNELS)} (received {value!r})")
    return kind


HYDROGEN_MASS_SCOPES = ('all', 'solute')
# hydrogen_mass below this (amu) is refused: lighter H would only shorten the stable timestep
MIN_HYDROGEN_MASS = 1.0


def normalize_hydrogen_mass_scope(value) -> str:
    """hydrogen_mass_scope as one of HYDROGEN_MASS_SCOPES: all (unset: every H, water H included)
    or solute (every H but water's, which keep the element mass)."""
    scope = 'all' if value is None else str(value).strip().lower()
    if scope not in HYDROGEN_MASS_SCOPES:
        raise ValueError(f"hydrogen_mass_scope must be one of {', '.join(HYDROGEN_MASS_SCOPES)} (received {value!r})")
    return scope


def validate_hydrogen_mass(value) -> None:
    """hydrogen_mass: None (off) or a finite mass in amu of at least MIN_HYDROGEN_MASS."""
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < MIN_HYDROGEN_MASS:
        raise ValueError(f"hydrogen_mass must be a finite mass in amu of at least {MIN_HYDROGEN_MASS} "
                         f"(e.g. 3.024), or null for no repartitioning (received {value!r}).")


def canonical_precision(precision) -> str:
    """A run's precision (mixed if unset): float32 or float64 throughout, or mixed, a float32
    model around a float64 MD state (float32 coordinates of a 500 A box round to 6e-5 A).
    Anything but PRECISIONS raises."""
    p = DEFAULT_PRECISION if precision is None else str(precision).strip().lower()
    if p not in PRECISIONS:
        raise ValueError(f"precision must be float32, float64 or mixed (received {precision!r})")
    return p


def model_precision(precision) -> str:
    """The model's precision in a run of ``precision``."""
    return 'float64' if canonical_precision(precision) == 'float64' else 'float32'


def state_precision(precision) -> str:
    """The MD state's precision (positions, momenta, box, energy sums; displacements are formed
    in it before the model) in a run of ``precision``, on both engines."""
    return 'float32' if canonical_precision(precision) == 'float32' else 'float64'


def resolve_precision(settings) -> str:
    """The run precision of ``settings``, with the retired forms: ``flash_mixed`` (deprecated)
    makes a float32 model's run mixed (true) or float32 (false), as it did before precision
    took mixed; md_precision raises."""
    if settings.get('md_precision') is not None:
        raise ValueError("md_precision was replaced by precision: mixed (a float64 MD state around "
                         "a float32 model, the default) or float32 (float32 throughout)")
    precision, flash_mixed = canonical_precision(settings.get('precision')), settings.get('flash_mixed')
    if flash_mixed is None:
        return precision
    if not isinstance(flash_mixed, bool):
        raise ValueError(f"flash_mixed must be true or false (received {flash_mixed!r})")
    if precision != 'float64':
        precision = 'mixed' if flash_mixed else 'float32'
    logging.getLogger("SO3LR").warning(
        f"flash_mixed is deprecated: this run is precision {precision}; set that instead.")
    return precision


def available_precision(settings) -> str:
    """resolve_precision for a library caller, which may run without x64 (the CLI turns it on):
    there an unset precision is float32, and a mixed or float64 one raises."""
    import jax
    from so3lr.mlff.calculators.potential import require_x64
    precision = resolve_precision(settings)  # validates also what an unset precision ignores
    if (not jax.config.jax_enable_x64 and settings.get('precision') is None
            and settings.get('flash_mixed') is None):
        return 'float32'
    require_x64(state_precision(precision))
    return precision


def resolve_ensemble(settings: dict) -> dict:
    """A copy of the settings with a canonical 'ensemble' and a pressure only for NPT.

    Without 'ensemble' a pressure (md_P) selects NPT, else NVT. NPT without md_P
    gets DEFAULT_PRESSURE; another ensemble drops md_P (perform_md reads a
    pressure as NPT), with a warning when the ensemble was set explicitly.
    """
    settings = dict(settings)
    explicit = settings.get('ensemble')
    ensemble = canonical_ensemble(explicit if explicit is not None
                                  else 'npt' if settings.get('md_P') is not None else 'nvt')
    settings['ensemble'] = ensemble
    if ensemble == 'npt':
        if settings.get('md_P') is None:
            settings['md_P'] = DEFAULT_PRESSURE
    else:
        if settings.get('md_P') is not None:
            logging.getLogger("SO3LR").warning(
                f"md_P={settings['md_P']} is ignored: the ensemble is {ensemble}, not npt.")
        settings['md_P'] = None
    return settings


def normalize_verlet_skin(value) -> Optional[float]:
    """verlet_skin in Angstroms: None (off, including False or 0) or a positive finite float."""
    if value is None or value is False:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
        raise ValueError(f"verlet_skin must be a non-negative finite distance in Angstrom (e.g. 0.8), "
                         f"or null/0 for off (received {value!r}).")
    val = float(value)
    return None if val == 0.0 else val


def normalize_respa_lr(value) -> int:
    """respa_lr: integer >= 1 (1 or None: off; n >= 2: evaluate long-range + PME every n steps
    via single-VJP symplectic r-RESPA)."""
    if value is None:
        return 1
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
        raise ValueError(f"respa_lr must be a positive integer >= 1 (received {value!r}).")
    return int(value)


def flash_only_md(settings):
    """What of the MD settings only the flash engine runs (constraints, the Monte Carlo
    barostat, Verlet neighbor-list skin, or r-RESPA long-range splitting), or None: the
    neighbour-list engine refuses them rather than run without."""
    mode = normalize_constraints(settings.get('constraints'))
    if mode != 'none':
        return f"constraints {mode}"
    if str(settings.get('ensemble')) == 'npt' and normalize_npt_barostat(settings) == 'mc':
        return "npt_barostat mc"
    respa = normalize_respa_lr(settings.get('respa_lr'))
    if respa > 1:
        return f"respa_lr {respa}"
    skin = normalize_verlet_skin(settings.get('verlet_skin'))
    if skin is not None:
        return f"verlet_skin {skin:g}"
    return None


def validate_md_counts(settings) -> None:
    """Require positive integer MD counts and a positive timestep (Click checks CLI
    flags; YAML/Python land here)."""
    for name in ('md_cycles', 'md_steps', 'save_buffer', 'kspace_npt_cycles'):
        value = settings.get(name)
        if value is not None and (isinstance(value, bool) or not isinstance(value, Integral) or value < 1):
            raise ValueError(f"{name} must be a positive integer (received {value!r}).")
    dt = settings.get('md_dt')
    if dt is not None and (isinstance(dt, bool) or not isinstance(dt, Real) or not math.isfinite(dt) or dt <= 0):
        raise ValueError(f"md_dt must be a positive, finite timestep (received {dt!r}).")
    validate_hydrogen_mass(settings.get('hydrogen_mass'))
    if settings.get('hydrogen_mass') is not None and settings.get('do_enhanced_sampling'):
        # PySAGES rebuilds the state from its snapshots' masses; not yet validated with HMR
        raise ValueError("hydrogen_mass (hydrogen mass repartitioning) is not supported with enhanced "
                         "sampling (do_enhanced_sampling) yet")
    normalize_hydrogen_mass_scope(settings.get('hydrogen_mass_scope'))
    normalize_constraints(settings.get('constraints'))
    normalize_mc_energy_kernels(settings.get('mc_energy_kernels'))
    normalize_verlet_skin(settings.get('verlet_skin'))
    respa = normalize_respa_lr(settings.get('respa_lr'))
    md_steps = settings.get('md_steps')
    if respa > 1 and md_steps is not None and int(md_steps) % respa != 0:
        raise ValueError(f"md_steps ({int(md_steps)}) must be a multiple of respa_lr ({respa}).")


class _SettingsLoader(yaml.SafeLoader):
    """safe_load that reads 1e-3 as a float. PyYAML follows YAML 1.1, where a
    float needs a dot ('1.0e-3'), so '1e-3' arrived as the string '1e-3'."""


_SettingsLoader.add_implicit_resolver(
    'tag:yaml.org,2002:float',
    re.compile(r'^[-+]?[0-9][0-9_]*(?:\.[0-9_]*)?[eE][-+]?[0-9]+$'),
    list('-+0123456789'))


def load_settings_yaml(path) -> dict:
    """A settings YAML as a dict (empty for an empty file)."""
    with open(path) as f:
        return yaml.load(f, Loader=_SettingsLoader) or {}


def _existing_regular_output_mode(path: Path) -> Optional[int]:
    """Return an existing output file's mode (symlinks are followed)."""
    try:
        metadata = path.stat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError(f'Output must be a regular file: {path}')
    return stat.S_IMODE(metadata.st_mode)


def _validate_md_output_write_policy(
    *,
    output_file: Optional[Union[str, Path]],
    output_format: Optional[str],
    overwrite: bool,
    restart_load_path: Optional[Union[str, Path]],
) -> bool:
    """Reject an existing trajectory that the selected writer would truncate.

    EXTXYZ is intentionally appendable when continuing from a restart. HDF5 is
    opened in ``mode='w'`` and therefore needs a fresh output path unless the
    caller explicitly opts in to replacement with ``--overwrite``. Return
    whether the first EXTXYZ batch should append to an existing restart output.
    """
    append = (
        restart_load_path is not None and output_format == 'extxyz'
        and not overwrite
    )
    if output_file is None:
        return append

    output_path = Path(output_file)
    output_mode = _existing_regular_output_mode(output_path)
    if output_mode is None or overwrite:
        return append
    if append:
        return True

    if restart_load_path is not None and output_format == 'hdf5':
        raise RuntimeError(
            f"HDF5 output file already exists: {output_file}. Refusing to "
            "truncate it during restart. Choose a new --output path for the "
            "continued trajectory, or pass --overwrite to replace it."
        )

    raise RuntimeError(
        f"Output file already exists: {output_file}. Refusing to overwrite. "
        "Pass --overwrite to replace it, or choose a different --output."
    )



def relaxation_output(output_file) -> Path:
    """The trajectory of the relaxation before MD: <output stem>_opt.xyz beside the output."""
    path = Path(output_file)
    return path.with_name(f'{path.stem}_opt.xyz')


def checkpoint_file(path) -> Path:
    """The file save_state writes for restart_save_path: NumPy's .npz suffix added when missing."""
    return Path(path) if str(path).endswith('.npz') else Path(f'{path}.npz')


def refuse_existing(path, overwrite: bool) -> None:
    """Raise when path exists and overwrite is off (the writers and the CLI's preflight)."""
    if path and not overwrite and _existing_regular_output_mode(Path(path)) is not None:
        raise RuntimeError(f"Output file already exists: {path}. Refusing to overwrite. "
                           f"Pass --overwrite to replace it, or choose a different --output.")


def check_outputs(settings, task='md') -> None:
    """Raise RuntimeError when a run would refuse to write its outputs (one exists, no overwrite).

    The CLI asks before it opens the run's journal, so a refused start leaves no
    record behind; the writers keep their own checks."""
    output_file = settings.get('output_file')
    overwrite = bool(settings.get('overwrite', False))
    if task == 'opt':
        refuse_existing(output_file, overwrite)
        return
    restart = settings.get('restart_load_path')
    _validate_md_output_write_policy(output_file=output_file, output_format=settings.get('output_format'),
                                     overwrite=overwrite, restart_load_path=restart)
    if output_file and settings.get('relax_before_run', True) and restart is None:
        refuse_existing(relaxation_output(output_file), overwrite)
