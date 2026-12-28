"""Guided, offline MD setup. No model or JAX imports occur while drafting a run."""
from dataclasses import dataclass, replace
from decimal import Decimal, InvalidOperation
import hashlib
import math
import os
from pathlib import Path
import shlex
import shutil
import sys

import click
import yaml

from . import theme

from so3lr.md_settings_validation import DEFAULT_PRECISION, DEFAULT_PRESSURE, relaxation_output, validate_md_counts
from so3lr.model_registry import DEFAULT_MODEL, canonical_models, model_aliases
from so3lr.structure_info import electron_count_problem, recorded_charge_and_unpaired, spin_key_note

from .prompts import Back


from .terminal import SCHEDULER_VARIABLES as _SCHEDULER_VARIABLES, interactive
_ENSEMBLES = ('nvt', 'nvt-langevin', 'nve', 'npt')
_PRESETS = (('Example · Ala4 peptide · 42 atoms · gas phase', 'ala4.xyz'),
            ('Example · DHA · 56 atoms', 'dha.xyz'),
            ('Example · water box · 192 atoms · periodic', 'water_64.xyz'))
REVIEW_ACTIONS = ('Save setup and start MD now', 'Save setup for later', 'Edit settings…', 'Cancel')
# A settings bundle starts, or continues from its checkpoint when it has one.
MD_COMMAND = 'exec so3lr resume --or-start .'
NPT_CELL = 'NPT requires a fully periodic cell.'
START_LATER = 'Start later with sh run.sh (or sbatch run.sh) in an environment with SO3LR installed.'
SAVE_FOR_LATER = 'Save for later writes {files} only. Start later with sh run.sh, or submit it with sbatch run.sh.'


def launcher_script(directory, command):
    """run.sh for a bundle: runs command from the bundle, with sh or sbatch.

    The script runs from its own folder, so a copied or moved bundle runs itself.
    sbatch runs a copy from its spool directory (no run.sh there): then the
    bundle's absolute path, written in, is used.
    """
    return f'''#!/bin/sh
# Run with: sh run.sh, or submit with: sbatch run.sh (add #SBATCH lines here).
set -eu
run_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
[ -f "$run_dir/run.sh" ] || run_dir={shlex.quote(str(directory))}
cd "$run_dir"
{command}
'''


def _interactive(stdin=None, stdout=None, environ=None):
    return interactive(sys.stdin if stdin is None else stdin, sys.stdout if stdout is None else stdout,
                       environ=environ)


def should_launch(stdin=None, stdout=None, environ=None):
    """Whether a bare ``so3lr`` may prompt; explicit start can use an allocation."""
    environ = os.environ if environ is None else environ
    return (_interactive(stdin, stdout, environ)
            and not any(environ.get(name) for name in _SCHEDULER_VARIABLES))


@dataclass(frozen=True)
class Structure:
    path: Path
    atoms: int
    formula: str
    periodic: bool
    digest: str
    frame_index: int = 0
    frame_count: int = 1
    cell_lengths: tuple = ()
    minimum_cell_height: float | None = None
    orthorhombic: bool = True   # (or no cell)
    has_momenta: bool = False
    input_temperature: float | None = None
    keep_input_momenta: bool = True
    electrons: int = 0
    input_charge: int | None = None
    input_unpaired: int | None = None
    spin_reading: str = ''      # how a spin= value was read (spin_key_note)


def _digest(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def inspect_structure(path, frame_index=None):
    """Inspect a single structure or an explicitly chosen zero-based frame."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f'Structure file does not exist: {path}')
    if path.suffix.lower() not in ('.xyz', '.extxyz'):
        raise ValueError('Choose an .xyz or .extxyz structure for guided setup.')
    # ASE is needed only after the user chooses a structure. Importing the
    # wizard or displaying command help must not initialize a numerical model.
    import numpy as np
    from ase.io import iread
    from so3lr.flash.cell import standard_cell
    from so3lr.pbc import is_fully_periodic, minimum_cell_height

    frames = iread(str(path), format='extxyz', index=':')
    first, count = None, 0
    try:
        for index, atoms in enumerate(frames):
            count += 1
            if frame_index is None and index:
                raise ValueError('The file contains multiple frames. Choose a single frame first.')
            if index == (frame_index or 0):
                first = atoms
        if first is None or len(first) == 0:
            raise ValueError('The chosen frame does not exist or contains no atoms.')
    except KeyError as exc:
        raise ValueError(f'Unrecognized element or property in the XYZ structure: {exc}') from exc
    except (IndexError, AssertionError) as exc:
        raise ValueError('The structure is not a readable single-frame XYZ file.') from exc
    finally:
        frames.close()
    if not np.isfinite(first.positions).all():
        raise ValueError('Atomic positions must contain only finite numbers.')
    cell = np.asarray(first.cell)
    if not np.isfinite(cell).all():
        raise ValueError('Cell vectors must contain only finite numbers.')
    periodic = is_fully_periodic(first.pbc, context='SO3LR MD setup')
    if periodic and abs(np.linalg.det(cell)) < 1e-6:
        raise ValueError('Periodic MD requires a cell with three independent vectors.')
    if periodic:
        standard_cell(cell)     # raises for a box with a negative side, which no engine takes
    # The neighbour-list engine's MD requires a positive, axis-aligned orthorhombic cell. Match
    # check_cell's exact off-diagonal check; accepting tiny tilts here would still fail after saving
    # and launching.
    orthorhombic = not periodic or not (np.any(np.diag(cell) <= 0) or np.any(cell != np.diag(np.diag(cell))))
    height = minimum_cell_height(cell) if periodic else None
    has_momenta = first.has('momenta') and bool(np.any(first.get_momenta()))
    charge, unpaired = recorded_charge_and_unpaired(first.info)  # as so3lr eval reads them
    return Structure(path, len(first), first.get_chemical_formula(),
                     periodic, _digest(path), frame_index or 0, count,
                     tuple(float(length) for length in first.cell.lengths()), height, orthorhombic,
                     has_momenta, float(first.get_temperature()) if has_momenta else None,
                     electrons=int(first.numbers.sum()), input_charge=charge, input_unpaired=unpaired,
                     spin_reading=spin_key_note(first.info))


def _decimal(value, label):
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f'{label} must be a finite positive number.') from None
    if not number.is_finite() or number <= 0:
        raise ValueError(f'{label} must be a finite positive number.')
    return number


TASK_REVIEW_ACTIONS = ('Save setup and start now', 'Save setup for later', 'Cancel')


def ask_new_directory(console, default):
    """A path that does not exist yet, in an existing parent directory."""
    while True:
        answer = _prompt('New output directory', default=default, type=str)
        try:
            destination = _entered_path(answer).absolute()
            if destination.exists() or destination.is_symlink():
                raise ValueError('That path already exists. Choose a new output directory.')
            if not destination.parent.is_dir():
                raise ValueError('The parent directory must already exist.')
            return destination.resolve()
        except (OSError, ValueError, RuntimeError) as exc:
            _say(console, exc, theme.DANGER)


_SETTINGS_HEADER = '# Generated by so3lr start. Timestep md_dt is in femtoseconds.\n'


def export_run(directory, structure=None, settings=None, command=None):
    """Write one new bundle after review; refuse every existing destination.

    MD bundles hold the structure, settings.yaml and a run.sh that runs it (or continues
    it from its checkpoint); with command (a shell command line) there is no settings
    file and run.sh runs that command instead, with the structure copied when given.
    Returns the settings path, or the directory for a command bundle."""
    directory = Path(directory).expanduser()
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(f'The output path already exists: {directory}')
    directory = directory.resolve()
    if not directory.parent.is_dir():
        raise ValueError('The parent output directory must already exist.')
    # The same bytes as reviewed: a changed or replaced input cannot silently
    # introduce several frames after the user reviewed a single-frame structure.
    if structure is not None and _digest(structure.path) != structure.digest:
        raise ValueError('The structure changed during setup. Go back and review it again.')
    directory.mkdir()  # exclusive: never replace a prior run or symlink
    written = []
    try:
        if structure is not None:
            _copy_structure(structure, directory / 'structure.extxyz', written)
        settings_path = directory / 'settings.yaml'
        if command is None:
            with settings_path.open('x') as handle:
                written.append(settings_path)
                handle.write(_SETTINGS_HEADER)
                yaml.safe_dump(settings, handle, sort_keys=False)
        launcher = directory / 'run.sh'
        with launcher.open('x') as handle:
            written.append(launcher)
            handle.write(launcher_script(directory, 'exec ' + command if command else MD_COMMAND))
        launcher.chmod(0o755)
    except BaseException:
        # Remove only files this export owns; never recursively remove content
        # another process might have placed in the new directory.
        for path in reversed(written):
            path.unlink(missing_ok=True)
        try:
            directory.rmdir()
        except OSError:
            pass
        raise
    return settings_path if command is None else directory


def _copy_structure(structure, input_path, written):
    """The reviewed frame as input_path, created exclusively (written records it for cleanup)."""
    if structure.frame_count == 1 and structure.keep_input_momenta:
        # Another process may have populated the new directory after mkdir.
        # Reserve each file exclusively and claim cleanup ownership only
        # after creation succeeds, including when ASE rewrites a frame.
        with input_path.open('xb') as handle:
            written.append(input_path)
            with structure.path.open('rb') as source:
                shutil.copyfileobj(source, handle)
        copied_digest = _digest(input_path)
    else:
        from ase.io import read, write
        atoms = read(structure.path, index=structure.frame_index, format='extxyz')
        if not structure.keep_input_momenta:
            atoms.set_momenta(None)
        with input_path.open('x', encoding='utf-8') as handle:
            written.append(input_path)
            write(handle, atoms, format='extxyz')
        copied_digest = _digest(structure.path)
    if copied_digest != structure.digest:
        raise ValueError('The structure changed while saving. Go back and review it again.')


def _prompt(label, **kwargs):
    # Indent answers under their section rule.
    return click.prompt('  ' + label, **kwargs)


def _confirm(label, **kwargs):
    return click.confirm('  ' + label, **kwargs)


def _say(console, text, style=''):
    from rich.text import Text
    from .prompts import terminal_text
    console.print(Text(terminal_text(text), style=style))


def _stage_rule(number, title):
    from rich.rule import Rule
    from rich.text import Text
    from . import theme
    from .prompts import terminal_text
    return Rule(Text(terminal_text(f'{number}/3 · {title}'), style=theme.ACCENT_BOLD),
                align='left', style=theme.FAINT)


def _stage(console, number, title):
    console.print()
    console.print(_stage_rule(number, title))


def _choose(console, title, choices, default=1):
    from .prompts import choose
    return choose(console, title, choices, default=default - 1)


def _select_model(console, previous=DEFAULT_MODEL):
    """Keep current models prominent and every canonical release reachable."""
    aliases = model_aliases()
    names = canonical_models()
    current = [(aliases[f'so3lr-tauri-{size}'], label) for size, label in
               (('m', 'M'), ('s', 'S (faster)'), ('l', 'L (recommended for reactions)'))
               if aliases.get(f'so3lr-tauri-{size}') in names]
    current_names = [name for name, _ in current]
    legacy = [name for name in names if name not in current_names]
    choices = [f'{label}{" (default)" if name == DEFAULT_MODEL else ""} · {name}'
               for name, label in current]
    if legacy:
        choices.append('Legacy models…')
    default = current_names.index(previous) + 1 if previous in current_names else len(choices)
    while True:
        selected = _choose(console, 'Model (canonical release)', choices, default)
        if selected < len(current):
            return current[selected][0]
        legacy_default = legacy.index(previous) + 1 if previous in legacy else 1
        try:
            selected = _choose(console, 'Legacy models', legacy + ['← Back to current models'], legacy_default)
        except Back:
            selected = len(legacy)
        if selected < len(legacy):
            return legacy[selected]
        default = len(choices)


def available_presets():
    """Small example structures shipped with the package, never read from cwd."""
    data = Path(__file__).resolve().parent / 'examples'
    return [(label, data / filename) for label, filename in _PRESETS if (data / filename).is_file()]


def _entered_path(value):
    value = value.strip()
    if not value or '\x00' in value:
        raise ValueError('Enter a nonempty path without null characters.')
    # Terminal drag-and-drop commonly surrounds a path containing spaces with
    # quotes. Remove a matching pair only when it is not itself a real filename.
    if not Path(value).expanduser().exists() and len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1]
    return Path(value).expanduser()


def _path_prompt(default=None, *, allow_directory=False):
    from .prompts import terminal_text
    while True:
        answer = _prompt('Structure path (.xyz or .extxyz)', default=default, type=str)
        try:
            path = _entered_path(answer)
            if allow_directory and path.is_dir():
                return path
            if not path.is_file():
                raise ValueError(f'Choose an existing structure file: {path}')
            if path.suffix.lower() not in ('.xyz', '.extxyz'):
                raise ValueError('Choose an .xyz or .extxyz structure file.')
            return path
        except (OSError, ValueError, RuntimeError) as exc:
            click.echo('Error: ' + terminal_text(exc))


def browse_structure(console, start=None):
    """Navigate directories; return a file or None to revisit source choices."""
    directory = Path(start or Path.cwd()).expanduser().resolve()
    while True:
        try:
            children = list(directory.iterdir())
            folders = sorted((path for path in children if path.is_dir()), key=lambda path: path.name.casefold())
            files = sorted((path for path in children if path.is_file()
                            and path.suffix.lower() in ('.xyz', '.extxyz')), key=lambda path: path.name.casefold())
        except OSError as exc:
            _say(console, f'Cannot list this directory: {exc}', theme.DANGER)
            folders, files = [], []
        choices = ['↑ Up one directory', '← Back to structure sources', 'Enter or paste a path']
        choices += [f'{path.name}/' for path in folders] + [path.name for path in files]
        try:
            selected = _choose(console, f'Browse · {directory}', choices)
        except Back:
            return None
        if selected == 0:
            directory = directory.parent
        elif selected == 1:
            return None
        elif selected == 2:
            path = _path_prompt(allow_directory=True)
            if path.is_dir():
                directory = path.resolve()
            else:
                return path
        elif selected < 3 + len(folders):
            directory = folders[selected - 3].resolve()
        else:
            return files[selected - 3 - len(folders)]


def _pick_frame(console, path, old):
    from ase.io import iread
    path = Path(path).expanduser().resolve()
    if not path.is_file() or path.suffix.lower() not in ('.xyz', '.extxyz'):
        return inspect_structure(path)  # standard, actionable path errors
    frames = iread(str(path), format='extxyz', index=':')
    count = 0
    try:
        for _ in frames:
            count += 1
    except KeyError as exc:
        raise ValueError(f'Unrecognized element or property in the XYZ structure: {exc}') from exc
    finally:
        frames.close()
    if count <= 1:
        return inspect_structure(path)
    default = old.get('frame_index', 0) + 1 if old.get('source') == str(path) else 1
    selected = _choose(console, f'{path.name} · {count} frames · choose the frame to copy',
                       [f'Frame {index + 1} of {count}' for index in range(count)], min(default, count))
    return inspect_structure(path, frame_index=selected)


def _select_structure(console, old):
    presets = available_presets()
    while True:
        choices = [label for label, _ in presets] + ['Browse files', 'Enter or paste a path', 'Cancel']
        if old.get('source'):
            choices.insert(0, f'Keep previous · {Path(old["source"]).name}')
        selection = _choose(console, 'Choose a structure', choices)
        if old.get('source'):
            if selection == 0:
                source = old['source']
            else:
                selection -= 1
                source = None
        else:
            source = None
        if source is None:
            if selection < len(presets):
                source = presets[selection][1]
            elif selection == len(presets):
                source = browse_structure(console, Path(old['source']).parent if old.get('source') else None)
                if source is None:
                    continue
            elif selection == len(presets) + 1:
                source = _path_prompt(old.get('source'))
            else:
                raise click.Abort()
        try:
            # A bundled example is a demo input: copy its first frame without a frame menu.
            preset = any(source == path for _, path in presets)
            try:
                structure = (inspect_structure(source, frame_index=0) if preset
                             else _pick_frame(console, source, old))
            except Back:
                continue
        except (ValueError, OSError, IndexError, AssertionError) as exc:
            _say(console, exc, theme.DANGER)
            continue
        _say(console, f'{structure.formula} · {structure.atoms} atoms · '
             f'{"PBC: all three axes" if structure.periodic else "PBC: off (gas phase)"}')
        if structure.periodic:
            _say(console, 'Cell lengths: ' + ', '.join(f'{length:.6g}' for length in structure.cell_lengths) + ' Å')
        if not structure.orthorhombic:
            _say(console, 'This cell is not orthorhombic along x, y and z: MD needs a GPU or --engine cpu.')
        if structure.frame_count > 1:
            _say(console, f'Copying frame {structure.frame_index + 1} of {structure.frame_count}; source stays unchanged.')
        return structure


def _unused_directory(name):
    """Suggest ``name``, or ``name-2``, ``name-3``, ... when it already exists."""
    base = Path(name).expanduser()
    candidate, number = base, 2
    while candidate.exists() or candidate.is_symlink():
        candidate = base.with_name(f'{base.name}-{number}')
        number += 1
    return name if candidate == base else str(Path(name).with_name(candidate.name))


def _plain_number(value):
    """'5.00' -> '5', '0.050' -> '0.05', without scientific notation."""
    try:
        number = Decimal(str(value)).normalize()
    except (InvalidOperation, ValueError):
        return str(value)
    return format(number, 'f')


def _positive(console, label, default):
    while True:
        answer = _prompt(label, default=_plain_number(default), type=str)
        try:
            value = _decimal(answer, label)
            if not float(value) > 0 or not math.isfinite(float(value)):
                raise ValueError(f'{label} is outside the supported numeric range.')
            return value
        except (ValueError, OverflowError) as exc:
            _say(console, exc, theme.DANGER)


def frame_plan(duration_ps, frame_ps, dt_fs):
    """Whole frames covering at least ``duration_ps``; frames are whole timesteps.

    Returns ``(frames, steps_per_frame)``. The duration is rounded up to a
    whole number of frames, and the caller shows the exact result.
    """
    duration = _decimal(duration_ps, 'Duration')
    frame = _decimal(frame_ps, 'Frame interval')
    dt = _decimal(dt_fs, 'Timestep')
    steps = frame * 1000 / dt
    if steps != steps.to_integral_value():
        raise ValueError(f'The frame interval must be a whole number of {dt:g} fs timesteps '
                         f'(for example {dt * 100 / 1000:g} ps).')
    frames = int((duration / frame).to_integral_value(rounding='ROUND_CEILING'))
    return max(1, frames), int(steps)


_EDITS = (('Structure, dynamics and model (start over)', 'start_over'),
          ('Temperature and pressure', 'ask_conditions'),
          ('Duration and frame interval', 'ask_length'),
          ('Timestep', 'ask_timestep'),
          ('Charge and multiplicity', 'ask_chemistry'),
          ('Seed and initial relaxation', 'ask_seed_and_relaxation'),
          ('Long-range cutoff', 'ask_cutoff'),
          ('Output directory', 'ask_directory'),
          ('← Back to review', None))
EDIT_CHOICES = tuple(label for label, _ in _EDITS)


def run_steps(*steps):
    """Run setup steps in order; a Back from step k re-asks step k-1.

    Back from the first step propagates to the caller (the previous menu).
    """
    index = 0
    while index < len(steps):
        try:
            steps[index]()
            index += 1
        except Back:
            if index == 0:
                raise
            index -= 1


class _Draft:
    """Answers of one guided setup; each group can be asked again from the review."""

    def __init__(self, console, old):
        from .so3lr_cli import (DEFAULT_DURATION_PS, DEFAULT_FRAME_INTERVAL_PS,
                                DEFAULT_SEED, DEFAULT_TEMPERATURE, DEFAULT_TIMESTEP)
        self.console, self.old = console, old
        self.default_seed, self.default_temperature = DEFAULT_SEED, DEFAULT_TEMPERATURE
        self.default_dt = Decimal(str(DEFAULT_TIMESTEP))
        self.default_frame = Decimal(str(DEFAULT_FRAME_INTERVAL_PS))
        self.default_duration = Decimal(str(DEFAULT_DURATION_PS))

    # -- groups ---------------------------------------------------------
    def ask_structure(self):
        _stage(self.console, 1, 'Structure')
        self.structure = _select_structure(self.console, self.old)

    def ask_ensemble(self):
        _stage(self.console, 2, 'Dynamics')
        default = getattr(self, 'ensemble', self.old.get('ensemble', 'nvt'))
        while True:
            self.ensemble = _ENSEMBLES[_choose(self.console, 'Dynamics',
                ('NVT · Nosé–Hoover', 'NVT · Langevin', 'NVE', 'NPT'), _ENSEMBLES.index(default) + 1)]
            if self.ensemble != 'npt' or self.structure.periodic:
                return
            _say(self.console, NPT_CELL, theme.DANGER)

    def ask_model(self):
        from .setup_physics import long_range_settings
        self.model = _select_model(self.console, getattr(self, 'model', self.old.get('model', DEFAULT_MODEL)))
        try:
            self.proposal = long_range_settings(self.structure.periodic, self.structure.minimum_cell_height,
                                                self.model, ensemble=self.ensemble)
        except ValueError as exc:
            _say(self.console, exc, theme.DANGER)
            _say(self.console, 'Choose another structure or model to continue.')
            raise Back() from None

    def ask_details(self):
        self.use_advanced_defaults()
        self.ask_conditions()
        self.ask_length()
        self.ask_chemistry()
        self._announce_pme()
        _say(self.console, f'Defaults: {float(self.dt):g} fs timestep · seed {self.seed} · relaxation '
             f'{"on" if self.relax else "off"} · {float(self.cutoff):g} Å cutoff. '
             'Change them with Edit settings in the review.', theme.MUTED)
        self.ask_directory()

    def ask_conditions(self):
        console, old = self.console, self.old
        self.temperature = _positive(console, 'Initial temperature (K)' if self.ensemble == 'nve' else 'Temperature (K)',
                                     getattr(self, 'temperature', old.get('temperature', self.default_temperature)))
        if self.structure.has_momenta:
            keep = _choose(console, 'The input contains velocities',
                           (f'Initialize velocities at {self.temperature:g} K',
                            f'Retain input velocities ({self.structure.input_temperature:.1f} K '
                            'before center-of-mass removal)'),
                           2 if getattr(self, 'kept_momenta', old.get('keep_input_momenta')) else 1) == 1
            self.structure = replace(self.structure, keep_input_momenta=keep)
            self.kept_momenta = keep
        previous = getattr(self, 'pressure', None) or old.get('pressure') or DEFAULT_PRESSURE
        self.pressure = None
        if self.ensemble == 'npt':
            self.pressure = _positive(console, 'Pressure (bar)', previous)

    def ask_length(self):
        console, old = self.console, self.old
        while True:
            self.duration = _positive(console, 'Duration (ps)',
                                      getattr(self, 'duration', old.get('duration', self.default_duration)))
            self.frame = _positive(console, 'Save a trajectory frame every (ps)',
                                   getattr(self, 'frame', old.get('frame', self.default_frame)))
            try:
                self._plan()
                return
            except ValueError as exc:
                _say(console, exc, theme.DANGER)

    def ask_timestep(self):
        self.dt = _positive(self.console, 'Timestep (fs)', self.dt)
        try:
            self._plan()
        except ValueError as exc:  # the frame interval no longer fits the timestep
            _say(self.console, exc, theme.DANGER)
            self.ask_length()

    def ask_chemistry(self):
        console, old, structure = self.console, self.old, self.structure
        same_source = old.get('source') == str(structure.path)
        file_charge, file_spin = default_charge_and_spin(structure)
        charge_default = getattr(self, 'charge', old['charge'] if same_source and 'charge' in old else file_charge)
        spin_default = getattr(self, 'spin', old['spin'] if same_source and 'spin' in old else file_spin)
        recorded = [label for value, label in ((structure.input_charge, 'total charge'),
                                               (structure.input_unpaired, 'multiplicity')) if value is not None]
        if recorded and not same_source and not hasattr(self, 'charge'):
            reading = f' ({structure.spin_reading})' if structure.spin_reading else ''
            _say(console, f'Default {" and ".join(recorded)} read from the structure file{reading}.', theme.MUTED)
        self.charge, self.spin = ask_charge_and_spin(console, structure, charge_default, spin_default)

    def ask_seed_and_relaxation(self):
        self.seed = _prompt('Random seed', default=self.seed, type=click.IntRange(min=0))
        self.relax = _confirm('Relax the geometry before MD?', default=self.relax)

    def ask_cutoff(self):
        from .setup_physics import long_range_settings
        self._announce_pme()
        while True:
            cutoff = _positive(self.console, 'Long-range cutoff (Å)', self.cutoff)
            try:
                long_range_settings(self.structure.periodic, self.structure.minimum_cell_height, self.model,
                                    cutoff=float(cutoff), ensemble=self.ensemble)
                self.cutoff = cutoff
                return
            except ValueError as exc:
                _say(self.console, exc, theme.DANGER)

    def ask_directory(self):
        default = getattr(self, 'directory', None)
        default = str(default) if default is not None else _unused_directory(self.old.get('directory', 'so3lr-run'))
        self.directory = ask_new_directory(self.console, default)

    def use_advanced_defaults(self):
        old, structure = self.old, self.structure
        self.dt = Decimal(str(old.get('dt', self.default_dt)))
        self.seed = old.get('seed', self.default_seed)
        self.relax = old.get('relax', True)
        same_input = old.get('source') == str(structure.path) and old.get('model') == self.model
        self.cutoff = Decimal(str(old['cutoff'])) if same_input and 'cutoff' in old else \
            Decimal(str(self.proposal['lr_cutoff']))

    def _announce_pme(self):
        proposal = self.proposal
        el = proposal.get('kspace_electrostatics')
        if el in ('pme', 'p3m'):
            _say(self.console, f'Proposed for this cell: {proposal["lr_cutoff"]:g} Å real-space cutoff, '
                 f'{el.upper()} electrostatics and PME dispersion. '
                 f'Electrostatics: {proposal["kspace_smearing"]:g} Å smearing, '
                 f'{proposal["kspace_spacing"]:g} Å mesh spacing; '
                 f'dispersion: {proposal["kspace_dispersion_smearing"]:g} Å smearing, '
                 f'{proposal["kspace_dispersion_spacing"]:g} Å mesh spacing. '
                 'These are starting settings; convergence depends on the system.')

    def _plan(self):
        frames, steps = frame_plan(self.duration, self.frame, getattr(self, 'dt', self.default_dt))
        self.frames, self.steps_per_frame = frames, steps
        exact = Decimal(frames) * self.frame
        if exact != self.duration:
            _say(self.console, f'Duration rounded up to {exact:g} ps ({frames:,} whole frames).', theme.MUTED)

    # -- the full first pass ------------------------------------------------
    def collect(self):
        """Ask each step in turn; Esc/Backspace in a step's menu returns to the step before."""
        run_steps(self.ask_structure, self.ask_ensemble, self.ask_model, self.ask_details)
        return self

    def edit(self, choice):
        """Ask one group again; return False when the whole setup restarts."""
        method = _EDITS[choice][1]
        if method == 'start_over':
            return False
        if method is not None:
            getattr(self, method)()
        return True

    # -- results ------------------------------------------------------------
    def result(self):
        settings = md_settings(self.structure, model=self.model, ensemble=self.ensemble,
                               temperature=self.temperature, pressure=self.pressure, dt=self.dt,
                               frames=self.frames, steps_per_frame=self.steps_per_frame,
                               charge=self.charge, spin=self.spin, seed=self.seed, relax=self.relax,
                               cutoff=self.cutoff)
        return self.structure, self.directory, settings

    def memory(self):
        """Answers to prefill a fresh setup after 'start over'."""
        structure = self.structure
        return dict(source=str(structure.path), frame_index=structure.frame_index,
                    keep_input_momenta=structure.keep_input_momenta,
                    ensemble=self.ensemble, model=self.model, temperature=str(self.temperature),
                    pressure=str(self.pressure) if self.pressure is not None else None,
                    dt=str(self.dt), duration=str(self.duration), frame=str(self.frame),
                    charge=self.charge, spin=self.spin, seed=self.seed, relax=self.relax,
                    cutoff=str(self.cutoff), directory=str(self.directory))


def ask_charge_and_spin(console, structure, charge, spin):
    """Ask for the total charge and unpaired electrons, starting from these defaults, until the
    electron count is consistent or the user keeps the values anyway."""
    while True:
        charge = _prompt('Total charge (e)', default=charge, type=int)
        spin = _prompt('Unpaired electrons (multiplicity minus one)', default=spin, type=click.IntRange(min=0))
        problem = electron_count_problem(structure.electrons, charge, spin)
        if not problem:
            return charge, spin
        _say(console, problem, theme.DANGER)
        if _confirm('Keep these values anyway?', default=False):
            return charge, spin


def default_charge_and_spin(structure):
    """Total charge and unpaired electrons recorded in the structure file, else 0."""
    return structure.input_charge or 0, structure.input_unpaired or 0


def md_settings(structure, *, model, ensemble, temperature, pressure, dt, frames, steps_per_frame,
                charge=None, spin=None, seed, relax, cutoff=None):
    """The settings.yaml of an MD bundle, from the guided setup or `so3lr start --input`.
    charge/spin None take the file's values; cutoff None takes the proposal for the
    structure (setup_physics.long_range_settings)."""
    from .setup_physics import long_range_settings
    from .so3lr_cli import DEFAULT_SAVE_BUFFER
    if ensemble == 'npt' and not structure.periodic:
        raise ValueError(NPT_CELL)
    file_charge, file_spin = default_charge_and_spin(structure)
    charge = file_charge if charge is None else charge
    spin = file_spin if spin is None else spin
    long_range = long_range_settings(structure.periodic, structure.minimum_cell_height, model,
                                     cutoff=None if cutoff is None else float(cutoff), ensemble=ensemble)
    settings = dict(input_file='structure.extxyz', output_file='trajectory.extxyz', log_file='run.log',
                    restart_save_path='restart.npz', overwrite=False, model=model,
                    engine='auto', precision=DEFAULT_PRECISION, ensemble=ensemble,
                    md_T=float(temperature), md_dt=float(dt), md_cycles=frames,
                    md_steps=steps_per_frame, save_buffer=min(DEFAULT_SAVE_BUFFER, frames),
                    total_charge=charge, num_unpaired_electrons=spin, seed=seed,
                    relax_before_run=relax)
    settings.update(long_range)
    if ensemble == 'nve':
        settings['init_T'] = float(temperature)
    if pressure is not None:
        settings['md_P'] = float(pressure)
    validate_md_counts(settings)
    return settings


def noninteractive_md_setup(input_file, *, frame=None, ensemble, model, temperature, pressure, dt,
                            duration, frame_interval, charge, spin, seed, relax, cutoff,
                            keep_velocities, directory, print_only):
    """`so3lr start --input`: the guided MD setup's proposal without prompts, for scripts and
    agents. Writes the run folder (or prints its settings.yaml); returns the folder or None."""
    structure = inspect_structure(input_file, frame_index=None if frame is None else frame - 1)
    structure = replace(structure, keep_input_momenta=bool(keep_velocities and structure.has_momenta))
    frames, steps = frame_plan(duration, frame_interval, dt)
    settings = md_settings(structure, model=model, ensemble=ensemble,
                           temperature=temperature, pressure=pressure if ensemble == 'npt' else None,
                           dt=dt, frames=frames, steps_per_frame=steps, charge=charge, spin=spin,
                           seed=seed, relax=relax, cutoff=cutoff)
    problem = electron_count_problem(structure.electrons, settings['total_charge'], settings['num_unpaired_electrons'])
    if problem:
        click.echo(f'Warning: {problem}', err=True)
    if print_only:
        click.echo(_SETTINGS_HEADER + yaml.safe_dump(settings, sort_keys=False), nl=False)
        return None
    directory = Path(directory if directory is not None else _unused_directory('so3lr-run'))
    export_run(directory, structure, settings)
    return directory.resolve()


def _collect(console, previous):
    return _Draft(console, previous or {}).collect()


def review_view(structure, destination, settings):
    """Render the actual review without reading, writing or starting a run."""
    from rich.console import Group
    from rich.table import Table
    from rich.text import Text
    from .formatting import home_path, precision_label
    from .prompts import terminal_text
    precision = precision_label(settings['precision'])
    steps = settings['md_cycles'] * settings['md_steps']
    system = [('Structure', f'{home_path(structure.path)} ({structure.atoms} atoms; {structure.formula})'),
              ('Boundary', 'Periodic' if structure.periodic else 'Gas phase'),
              *([('Cell lengths', ', '.join(f'{length:.6g}' for length in structure.cell_lengths) + ' Å')]
                if structure.periodic else []),
              ('Source frame', f'{structure.frame_index + 1} of {structure.frame_count}'),
              ('Charge / unpaired electrons', f"{settings['total_charge']} / {settings['num_unpaired_electrons']}")]
    dynamics = [('Model', settings['model']), ('Dynamics', settings['ensemble'].upper()),
                ('Initial temperature' if settings['ensemble'] == 'nve' else 'Target temperature',
                 f"{settings['md_T']:g} K")]
    if 'md_P' in settings:
        dynamics.append(('Target pressure', f"{settings['md_P']:g} bar"))
    if structure.has_momenta:
        dynamics.append(('Initial velocities',
                         f'Retain input ({structure.input_temperature:.1f} K before center-of-mass removal)'
                         if structure.keep_input_momenta else f"Initialize at {settings['md_T']:g} K"))
    dynamics += [('Run length', f"{steps:,} steps · {settings['md_dt']:g} fs · "
                  f"{steps * settings['md_dt'] / 1000:g} ps"),
                 ('Trajectory frames', f"Every {settings['md_steps'] * settings['md_dt'] / 1000:g} ps "
                  f"({settings['md_steps']:,} steps) · {settings['md_cycles']:,} frames"),
                 ('Checkpoint cadence', f"Every {settings['save_buffer']} cycles · "
                  f"{settings['save_buffer'] * settings['md_steps']:,} steps · "
                  f"{settings['save_buffer'] * settings['md_steps'] * settings['md_dt'] / 1000:g} ps; also at completion"),
                 ('Seed / initial relaxation', f"{settings['seed']} / {'yes' if settings['relax_before_run'] else 'no'}"),
                 ('Long-range cutoff', f"{settings['lr_cutoff']:g} Å")]
    if settings.get('kspace_electrostatics') in ('pme', 'p3m'):
        dynamics.append(('Electrostatics', f"{settings['kspace_electrostatics'].upper()} · "
                         f"{settings['kspace_smearing']:g} Å smearing · "
                         f"{settings['kspace_spacing']:g} Å mesh spacing"))
    if settings.get('kspace_dispersion') == 'pme':
        dynamics.append(('Dispersion', f"PME · {settings['kspace_dispersion_smearing']:g} Å smearing · "
                         f"{settings['kspace_dispersion_spacing']:g} Å mesh spacing"))
    dynamics.append(('Engine / precision', f'auto (checked at launch) / {precision}'))
    produced = [settings['output_file'], settings['log_file'], settings['restart_save_path']]
    if settings.get('relax_before_run'):
        produced.insert(1, relaxation_output(settings['output_file']).name)
    output = [('Output directory', home_path(destination)),
              ('Files', 'structure.extxyz, settings.yaml, run.sh; the run adds ' + ', '.join(produced))]
    # No border: paths and values must stay copyable as plain text.
    table = Table.grid(padding=(0, 2))
    table.add_column(style=theme.MUTED, no_wrap=True)
    table.add_column(overflow='fold')
    for index, (heading, rows) in enumerate((('System', system), ('Dynamics', dynamics), ('Output', output))):
        table.add_row(Text(heading, style=theme.ACCENT_BOLD), '')
        for label, value in rows:
            table.add_row(Text(label), Text(terminal_text(value)))
    return Group(Text(''), _stage_rule(3, 'Review and start'), table,
                 Text('Start now saves structure.extxyz, settings.yaml and run.sh, then runs MD in this terminal.'),
                 Text(SAVE_FOR_LATER.format(files='those files'),
                      style=theme.MUTED))


def _review(console, structure, destination, settings):
    console.print(review_view(structure, destination, settings))


def launch_setup():
    """Run the guided setup; return what the CLI should run now, or None.

    MD and optimization return their bundle's absolute settings path; the caller
    runs the normal settings pathway with the bundle as working directory.
    Evaluation and watching return a setup_tasks.Action. Save-only, cancelled
    and informational choices return None.
    """
    if not _interactive():
        raise click.ClickException('Guided setup needs an interactive input and output terminal. '
                                   'Without one, use so3lr start --input STRUCTURE (same proposal, no '
                                   'prompts; see so3lr start --help) or so3lr --settings settings.yaml.')
    from rich.console import Console
    from rich.text import Text
    context = click.get_current_context(silent=True)
    console = Console(file=sys.stdout, markup=False, highlight=False,
                      no_color='NO_COLOR' in os.environ or (context is not None and context.color is False))
    from .prompts import terminal_text
    from .formatting import ascii_only_console
    ascii_only = ascii_only_console(console)
    title = Text(terminal_text(f'{theme.BRAND} SO3LR TAURI', ascii_only), style=theme.ACCENT_BOLD)
    title.append(terminal_text(' · New run', ascii_only), style=theme.STRONG)
    console.print(title)
    _say(console, 'Choose a task, set it up, then review and start or save.', theme.MUTED)
    console.print(theme.controls('↑/↓: move · Enter: select · Esc/Backspace: back · Ctrl+C: cancel',
                                 ascii_only))
    try:
        from . import setup_tasks
        flows = {'md': _md_setup, 'opt': setup_tasks.optimization_setup, 'eval': setup_tasks.eval_setup,
                 'show': setup_tasks.show_setup, 'other': setup_tasks.other_tasks}
        while True:
            try:
                task = setup_tasks.TASKS[_choose(console, 'What would you like to do?', setup_tasks.TASK_CHOICES)][1]
            except Back:
                raise click.Abort() from None  # Esc at the first menu closes setup
            try:
                return flows[task](console)
            except Back:
                continue  # back to the task menu
    except (click.Abort, KeyboardInterrupt, EOFError):
        _say(console, 'Setup cancelled. No files written.')
        return None


def _md_setup(console):
    """MD: draft, review, export. Back from the first step returns to the task menu."""
    draft = _collect(console, None)
    while True:
        structure, destination, settings = draft.result()
        _review(console, structure, destination, settings)
        try:
            action = _choose(console, 'Next action · Enter starts MD now', REVIEW_ACTIONS)
        except Back:
            action = 2  # going back from the review means changing something
        if action == 2:
            try:
                if not draft.edit(_choose(console, 'Edit settings', EDIT_CHOICES)):
                    draft = _collect(console, draft.memory())
            except Back:
                pass  # back to the review
            continue
        if action == 3:
            _say(console, 'Setup cancelled. No files written.')
            return None
        try:
            settings_path = export_run(destination, structure, settings)
        except (OSError, ValueError) as exc:
            _say(console, f'Could not save the run: {exc}', theme.DANGER)
            continue
        from .formatting import home_path
        _say(console, f'{theme.status_glyph("completed")} Saved run: {home_path(destination)}', theme.SUCCESS)
        if action == 0:
            _say(console, 'Starting MD now in this terminal.')
            return settings_path
        _say(console, START_LATER)
        return None
