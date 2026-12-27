"""General tests for the SO3LR command-line interface."""
import re
import subprocess
import sys
import pathlib
from unittest import mock

import pytest
from click.testing import CliRunner

from so3lr.cli.so3lr_cli import cli, main, known_yaml_keys, YAML_DEFAULTS
from so3lr.md_settings_validation import DEFAULT_PRESSURE, load_settings_yaml, resolve_ensemble


PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
MD_SETTINGS_PATH = PROJECT_ROOT / "so3lr" / "cli" / "md_settings.yaml"

SUBCOMMANDS = ["opt", "nvt", "nvt-langevin", "npt", "nve", "many", "eval", "finetune", "train", "tune-ewald"]
# All visible command groups; the legacy init alias intentionally stays hidden.
HELP_LISTED_COMMANDS = ["start", "show", "resume", "opt", "nvt", "nvt-langevin", "npt", "nve", "many", "eval", "finetune", "train", "tune-ewald"]


# ---------------------------------------------------------------------------
# Top-level CLI
# ---------------------------------------------------------------------------

class TestTopLevelCLI:
    """Tests for the top-level `so3lr` command."""

    def test_help_exits_zero(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["--help"])
        assert result.exit_code == 0

    def test_help_lists_main_subcommands(self):
        """Registered main subcommands should appear in generated help."""
        result = CliRunner().invoke(cli, ['--help'])
        for cmd in HELP_LISTED_COMMANDS:
            assert re.search(rf'^\s+{re.escape(cmd)}\s+', result.output, re.MULTILINE)

    def test_no_args_shows_help(self):
        runner = CliRunner()
        result = runner.invoke(cli, [])
        assert result.exit_code == 0
        assert "so3lr" in result.output.lower()


# ---------------------------------------------------------------------------
# Subcommand help
# ---------------------------------------------------------------------------

class TestSubcommandHelp:
    """Each subcommand should render --help without errors."""

    @pytest.mark.parametrize("cmd", SUBCOMMANDS)
    def test_subcommand_help(self, cmd):
        runner = CliRunner()
        result = runner.invoke(cli, [cmd, "--help"])
        assert result.exit_code == 0, (
            f"`so3lr {cmd} --help` failed (exit {result.exit_code}):\n{result.output}"
        )


@pytest.mark.parametrize('command', SUBCOMMANDS)
def test_bare_subcommand_keeps_help_success(command):
    result = CliRunner().invoke(cli, [command])
    assert result.exit_code == 0, result.output
    assert 'Usage:' in result.output


@pytest.mark.parametrize('command, required', [
    *[(command, '--input') for command in ('opt', 'nvt', 'nvt-langevin', 'npt', 'nve')],
    ('eval', '--datafile'), ('finetune', '--datafile, --workdir'),
    ('train', '--config'), ('tune-ewald', '--input or --settings'),
])
def test_options_without_required_input_are_usage_errors(tmp_path, monkeypatch, command, required):
    from so3lr.cli import so3lr_cli as app
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app, 'get_hardware_info', lambda: pytest.fail('Initialized hardware for missing input'))
    result = CliRunner().invoke(cli, [command, '--log-file', 'run.log'])
    assert result.exit_code == 2, result.output
    assert 'Missing required option' in result.output and required in result.output
    assert 'Traceback' not in result.output
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('option, missing', [('--datafile', '--workdir'), ('--workdir', '--datafile')])
def test_finetune_names_only_the_missing_launch_option(tmp_path, option, missing):
    source = tmp_path / 'input.xyz'
    source.write_text('1\n\nH 0 0 0\n')
    result = CliRunner().invoke(cli, ['finetune', option, str(source if option == '--datafile' else tmp_path)])
    assert result.exit_code == 2, result.output
    assert f'Missing required option: {missing}.' in result.output


@pytest.mark.parametrize('command', ['nvt', 'start'])  # checked in the group callback, before any dispatch
def test_root_settings_cannot_be_silently_ignored_with_a_subcommand(tmp_path, monkeypatch, command):
    from so3lr.cli import so3lr_cli as app
    settings = tmp_path / 'run.yaml'
    settings.write_text('input_file: input.xyz\n')
    monkeypatch.setattr(app, 'load_settings_yaml', lambda *args: pytest.fail('Read ignored global settings'))
    result = CliRunner().invoke(cli, ['--settings', str(settings), command])
    assert result.exit_code == 2
    assert '--settings cannot be combined with a subcommand' in result.output


@pytest.mark.parametrize('contents, message', [
    ('input_file: [\n', 'Error loading settings file'),
    ('- input.xyz\n', 'YAML mapping'),
    ('1: input.xyz\n', 'string setting names'),
    ('input_file: input.xyz\nensemble: typo\n', 'Unknown ensemble'),
    ('input_file: input.xyz\ndt: not-a-number\n', 'Invalid settings'),
])  # missing input_file and zero counts: test_cli_errors.py
def test_md_yaml_configuration_errors_exit_two_before_execution(tmp_path, monkeypatch, contents, message):
    from so3lr.cli import so3lr_cli as app
    settings = tmp_path / 'invalid.yaml'
    settings.write_text(contents)
    monkeypatch.setattr(app, '_execute_md', lambda *args, **kwargs: pytest.fail('Started invalid MD'))
    result = CliRunner().invoke(cli, ['--settings', str(settings)])
    assert result.exit_code == 2, result.output
    assert message in result.output and 'Traceback' not in result.output


def test_md_yaml_usage_failure_is_clean_in_real_entry_point_and_import_cheap(tmp_path):
    settings = tmp_path / 'invalid.yaml'
    settings.write_text('input_file: input.xyz\nmd_cycles: -1\n')
    code = '''
import sys
from so3lr.cli.so3lr_cli import main
sys.argv = ['so3lr', '--settings', sys.argv[1]]
try:
    main()
finally:
    assert not {'jax', 'jax_md', 'flax'}.intersection(sys.modules)
'''
    result = subprocess.run([sys.executable, '-c', code, str(settings)], capture_output=True, text=True)
    assert result.returncode == 2, result.stderr
    assert 'md_cycles must be a positive integer' in result.stderr
    assert 'Traceback' not in result.stderr


def test_md_yaml_does_not_reclassify_runtime_exceptions(tmp_path, monkeypatch):
    from so3lr.cli import so3lr_cli as app
    error = ValueError('runtime shape failure')  # the type a settings error would also raise
    settings = tmp_path / 'run.yaml'
    settings.write_text('input_file: input.xyz\n')
    def run(*args, **kwargs):
        raise error
    monkeypatch.setattr(app, '_execute_md', run)
    result = CliRunner().invoke(cli, ['--settings', str(settings)])
    assert result.exit_code == 1
    assert result.exception is error


def test_programmatic_md_settings_validation_keeps_value_error(tmp_path):
    from so3lr.cli.so3lr_cli import load_md_settings
    settings = tmp_path / 'invalid.yaml'
    settings.write_text('input_file: input.xyz\nmd_steps: 0\n')
    with pytest.raises(ValueError, match='md_steps must be a positive integer'):
        load_md_settings(settings)


def test_show_rejects_nonjournal_files_as_usage_errors(tmp_path):
    path = tmp_path / 'run.log'
    path.write_text('Not a metrics journal.\n')
    result = CliRunner().invoke(cli, ['show', str(path), '--once'])
    assert result.exit_code == 2, result.output
    assert 'PATH' in result.output and '.events.jsonl' in result.output
    assert 'Traceback' not in result.output


# ---------------------------------------------------------------------------
# md_settings.yaml
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ensemble", ["nve", "nvt", "npt"])
def test_help_names_each_ensemble_correctly(ensemble):
    """Each `so3lr <ensemble>` line of the help names its own ensemble and no other
    (`so3lr nve` was once described as NVT)."""
    output = CliRunner().invoke(cli, ['--help']).output
    line = next((ln for ln in output.splitlines()
                 if ln.strip().startswith(f"{ensemble} ")), None)
    assert line is not None, f"'so3lr {ensemble}' line not found in BASIC_HELP_STRING"
    for other in ("NVE", "NVT", "NPT"):
        assert (other in line) == (other == ensemble.upper()), line


def test_md_settings_template_matches_the_yaml_defaults():
    """md_settings.yaml is the documented template users copy: every key in it must be
    one the settings validator knows (else every copy warns of a typo), it must list
    every key that has a YAML default, and the values it shows must be those defaults.
    The long-range keys chosen for the structure (lr_cutoff: 10 Å with PME on a periodic
    one) are left unset, as a copy that set them would opt out of that choice.
    md_dt is in fs in the file and in ps in YAML_DEFAULTS; convert as `so3lr --settings` does."""
    from so3lr.cli.setup_physics import LONG_RANGE_KEYS
    template = load_settings_yaml(MD_SETTINGS_PATH)
    assert sorted(set(template) - known_yaml_keys()) == []
    assert sorted(set(YAML_DEFAULTS) - set(template) - set(LONG_RANGE_KEYS)) == []
    assert {key: template[key] for key in set(template) & set(LONG_RANGE_KEYS)} == {
        'kspace_electrostatics': 'auto', 'kspace_dispersion': 'auto'}
    template['md_dt'] = template['md_dt'] / 1000
    assert {k: (template[k], v) for k, v in YAML_DEFAULTS.items() if k in template and template[k] != v} == {}


@pytest.fixture
def stubbed_run(monkeypatch):
    """The settings perform_md receives from an in-process CLI run, with perform_md stubbed
    (no model is built) and no JAX, GPU or log-file setup."""
    from so3lr.cli import so3lr_cli, so3lr_md

    captured = {}
    monkeypatch.setattr(so3lr_md, 'setup_jax_globals', lambda **kwargs: None)
    monkeypatch.setattr(so3lr_md, 'perform_md', lambda settings, *args, **kwargs: captured.update(settings))
    monkeypatch.setattr(so3lr_cli, 'reserve_gpu', lambda *args, **kwargs: None)
    # setup_logger would swap the console handlers and could open a log file.
    monkeypatch.setattr(so3lr_md, 'setup_logger', lambda *args, **kwargs: None)
    return captured


def test_unknown_settings_key_warns_and_the_run_goes_on(tmp_path, stubbed_run):
    """A misspelt settings key (md_t for md_T) is a warning naming the likely key,
    not an error: one typo must not abort a queued multi-hour job (AGENTS.md)."""
    from so3lr.cli import so3lr_cli

    captured, warnings = stubbed_run, []

    yaml_path = tmp_path / 'typo.yaml'
    yaml_path.write_text(
        f"input_file: {PROJECT_ROOT / 'tests' / 'test_data' / 'acetone.xyz'}\n"
        f"output_file: {tmp_path / 'out.hdf5'}\n"
        # standard engine: no flash or device checks before perform_md
        "engine: standard\nrelax_before_run: false\n"
        "md_t: 350.0\n"
    )
    # mock.patch.object, not monkeypatch: on exit it deletes the instance attribute
    # instead of leaving a bound method shadowing Logger.warning on the shared logger.
    with mock.patch.object(so3lr_cli.logger, 'warning',
                           side_effect=lambda msg, *args, **kwargs: warnings.append(msg)):
        result = CliRunner().invoke(cli, ['--settings', str(yaml_path)])

    assert result.exit_code == 0, result.output
    assert captured, "perform_md was never called: the typo aborted the run"
    unknown = [w for w in warnings if w.startswith('Unknown setting')]
    assert len(unknown) == 1, warnings
    assert re.search(r"'md_t'.*Did you mean: .*\bmd_T\b", unknown[0]), unknown[0]
    # ignored, not applied: md_T keeps its default
    assert captured['md_T'] == YAML_DEFAULTS['md_T']


@pytest.mark.parametrize("args, precision", [
    ([], 'mixed'), (['--precision', 'float32'], 'float32'), (['--precision', 'float64'], 'float64'),
    (['--no-flash-mixed'], 'float32'), (['--precision', 'float32', '--flash-mixed'], 'mixed')])
def test_the_run_gets_the_precision(tmp_path, stubbed_run, args, precision):
    """--precision is the run's (default mixed); the deprecated --flash-mixed/--no-flash-mixed
    still makes a float32 model's run mixed/float32."""
    result = CliRunner().invoke(cli, [
        'nvt', '--input', str(PROJECT_ROOT / 'tests' / 'test_data' / 'acetone.xyz'),
        '--output', str(tmp_path / 'out.hdf5'), '--no-relax', '--engine', 'standard', *args])
    assert result.exit_code == 0, result.output
    assert stubbed_run['precision'] == precision and stubbed_run['flash_mixed'] is None


@pytest.mark.parametrize('args', [['--help'], ['start', '--help'], ['init', '--help']])
def test_cli_import_does_not_load_jax(args):
    """`so3lr --help` must not pay for JAX/Flax start-up (see AGENTS.md); a fresh
    interpreter, since this one has imported JAX already."""
    code = ("import sys; from click.testing import CliRunner; "
            "from so3lr.cli.so3lr_cli import cli; "
            f"assert CliRunner().invoke(cli, {args!r}).exit_code == 0; "
            "heavy = sorted(m for m in ('jax', 'flax', 'jax_md', 'glp') if m in sys.modules); "
            "print(heavy); sys.exit(1 if heavy else 0)")
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, f"importing the CLI loaded {result.stdout.strip()}"


def test_usage_error_is_one_line_not_a_traceback(tmp_path, monkeypatch, capsys):
    """main() reports a click usage error as one line and exits 2."""
    monkeypatch.setattr(sys, 'argv', ['so3lr', 'nvt', '--input', str(tmp_path / 'missing.xyz')])
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 2
    assert 'does not exist' in capsys.readouterr().err


@pytest.mark.parametrize('given,ensemble,md_P', [
    ({}, 'nvt', None),
    ({'md_P': 1.0}, 'npt', 1.0),
    ({'ensemble': 'NVT'}, 'nvt', None),
    ({'ensemble': 'nvt_langevin'}, 'nvt-langevin', None),
    ({'ensemble': 'npt'}, 'npt', DEFAULT_PRESSURE),     # jax-md used to get pressure=None
    ({'ensemble': 'npt', 'md_P': 5.0}, 'npt', 5.0),
    ({'ensemble': 'nvt', 'md_P': 5.0}, 'nvt', None),    # perform_md reads a pressure as NPT
])
def test_resolve_ensemble(given, ensemble, md_P):
    before = dict(given)
    settings = resolve_ensemble(given)
    assert (settings['ensemble'], settings['md_P']) == (ensemble, md_P)
    assert given == before  # it returns a copy


def test_resolve_ensemble_rejects_unknown_names_before_the_run():
    """A typo used to fall into perform_md's NPT branch and crash after relaxation."""
    with pytest.raises(ValueError, match="did you mean 'nvt-langevin'"):
        resolve_ensemble({'ensemble': 'nvt-langevn'})


def test_resolve_ensemble_warns_when_a_pressure_is_dropped(caplog):
    with caplog.at_level('WARNING', logger='SO3LR'):
        resolve_ensemble({'ensemble': 'nvt', 'md_P': 1.0})
    assert 'md_P=1.0 is ignored' in caplog.text


def test_settings_yaml_reads_exponent_floats(tmp_path):
    """PyYAML's YAML 1.1 rules load 1e-3 as the string '1e-3'."""
    path = tmp_path / 'settings.yaml'
    path.write_text("accuracy: 1e-3\nforce_convergence: 5E-2\nmd_steps: 10\nname: '1e-3'\n")
    assert load_settings_yaml(path) == {'accuracy': 1e-3, 'force_convergence': 5e-2,
                                        'md_steps': 10, 'name': '1e-3'}


# ---------------------------------------------------------------------------
# Resume, helper utilities, train/finetune wrappers, and help grouping
# ---------------------------------------------------------------------------

def test_resume_hdf5_renaming_collision_numbering_and_direct_yaml(tmp_path, monkeypatch):
    import numpy as np
    from so3lr.cli import so3lr_cli as app

    ckpt = tmp_path / 'restart.npz'
    np.savez(ckpt, step=np.array(20))
    traj = tmp_path / 'traj.hdf5'
    traj.write_bytes(b'existing trajectory')

    raw = {
        'input_file': str(PROJECT_ROOT / 'tests' / 'test_data' / 'acetone.xyz'),
        'output_file': str(traj),
        'restart_save_path': str(tmp_path / 'restart'),  # .npz suffix inferred by checkpoint_file
        'md_cycles': 100,
    }
    settings_path = tmp_path / 'custom_run.yaml'

    # First resume -> traj.from_cycle_20.hdf5
    resumed1 = app._resume_settings(dict(raw), settings_path)
    expected1 = tmp_path / 'traj.from_cycle_20.hdf5'
    assert resumed1['output_file'] == str(expected1)
    assert resumed1['md_cycles'] == 80
    assert resumed1['restart_load_path'] == str(ckpt)
    assert resumed1['overwrite'] is False

    # Collision -> traj.from_cycle_20-2.hdf5, then -3
    expected1.write_bytes(b'attempt 1')
    resumed2 = app._resume_settings(dict(raw), settings_path)
    expected2 = tmp_path / 'traj.from_cycle_20-2.hdf5'
    assert resumed2['output_file'] == str(expected2)

    expected2.write_bytes(b'attempt 2')
    resumed3 = app._resume_settings(dict(raw), settings_path)
    assert resumed3['output_file'] == str(tmp_path / 'traj.from_cycle_20-3.hdf5')

    # Passing a .yaml file directly to `so3lr resume` invokes _execute_md with resumed settings
    settings_path.write_text(
        f"input_file: {PROJECT_ROOT / 'tests' / 'test_data' / 'acetone.xyz'}\n"
        f"output_file: {traj}\n"
        f"restart_save_path: {tmp_path / 'restart'}\n"
        "md_cycles: 100\n"
        "engine: standard\n"
        "relax_before_run: false\n"
    )
    captured = {}
    monkeypatch.setattr(app, '_execute_md', lambda s, **k: captured.update(s))
    result = CliRunner().invoke(cli, ['resume', str(settings_path)])
    assert result.exit_code == 0, result.output
    assert captured['md_cycles'] == 80
    assert captured['output_file'] == str(tmp_path / 'traj.from_cycle_20-3.hdf5')
    assert captured['restart_load_path'] == str(ckpt)


def test_resume_error_guards_and_or_start(tmp_path):
    import click
    import numpy as np
    from so3lr.cli import so3lr_cli as app

    settings_path = tmp_path / 'settings.yaml'

    # restart_load_path already set
    with pytest.raises(click.UsageError, match='already continues another run'):
        app._resume_settings({'restart_load_path': 'old.npz', 'restart_save_path': 'new.npz'}, settings_path)

    # Missing restart_save_path: refuses without --or-start, passes raw through with --or-start
    no_ckpt_cfg = {'input_file': 'in.xyz', 'md_cycles': 10}
    with pytest.raises(click.UsageError, match='saves no checkpoint'):
        app._resume_settings(no_ckpt_cfg, settings_path, or_start=False)
    assert app._resume_settings(no_ckpt_cfg, settings_path, or_start=True) == no_ckpt_cfg

    # Checkpoint file not written yet: refuses without --or-start, starts fresh with overwrite=True with --or-start
    pending_cfg = {'input_file': 'in.xyz', 'restart_save_path': str(tmp_path / 'missing_ckpt'), 'md_cycles': 10}
    with pytest.raises(click.UsageError, match='No checkpoint at'):
        app._resume_settings(pending_cfg, settings_path, or_start=False)
    started = app._resume_settings(pending_cfg, settings_path, or_start=True)
    assert started['overwrite'] is True

    # Already complete checkpoint returns None
    done_ckpt = tmp_path / 'done.npz'
    np.savez(done_ckpt, step=np.array(10))
    assert app._resume_settings(
        {'input_file': 'in.xyz', 'restart_save_path': str(done_ckpt), 'md_cycles': 10},
        settings_path,
    ) is None

    # Passing a folder without settings.yaml fails with UsageError
    empty_dir = tmp_path / 'empty_run'
    empty_dir.mkdir()
    result = CliRunner().invoke(cli, ['resume', str(empty_dir)])
    assert result.exit_code == 2
    assert 'No settings.yaml' in result.output


def test_apply_yaml_key_aliases_conflict_warning_and_translation():
    from so3lr.cli import so3lr_cli as app

    # Alias-only translation
    d = {'temperature': 350.0, 'dt': 1.0, 'model': 'so3lr'}
    out = app.apply_yaml_key_aliases(d)
    assert out is d
    assert d == {'md_T': 350.0, 'md_dt': 1.0, 'model_path': 'so3lr'}

    # Both alias and canonical present: canonical wins and logs a warning
    conflict = {'temperature': 250.0, 'md_T': 300.0}
    warnings = []
    with mock.patch.object(app.logger, 'warning', side_effect=lambda msg, *a, **k: warnings.append(msg)):
        app.apply_yaml_key_aliases(conflict)
    assert conflict == {'md_T': 300.0}
    assert any("YAML has both 'temperature' (alias) and 'md_T'" in w for w in warnings)


def test_infer_output_format_extensions_and_unknown_warning():
    from so3lr.cli import so3lr_cli as app

    assert app.infer_output_format(None) == 'extxyz'
    assert app.infer_output_format('') == 'extxyz'
    assert app.infer_output_format('traj.hdf5') == 'hdf5'
    assert app.infer_output_format('traj.h5') == 'hdf5'
    assert app.infer_output_format('traj.xyz') == 'extxyz'
    assert app.infer_output_format('traj.extxyz') == 'extxyz'

    warnings = []
    with mock.patch.object(app.logger, 'warning', side_effect=lambda msg, *a, **k: warnings.append(msg)):
        assert app.infer_output_format('traj.dcd') == 'extxyz'
    assert any('Unknown output extension for traj.dcd' in w for w in warnings)


@pytest.mark.parametrize(
    'seconds, expected',
    [
        (0.0, '0 s 0 ms'),
        (0.25, '0 s 250 ms'),
        (59.4, '59 s 400 ms'),
        (60.0, '1 m 0 s'),
        (125.4, '2 m 5 s'),
        (3599.0, '59 m 59 s'),
        (3600.0, '1 h 0 m'),
        (7385.0, '2 h 3 m'),
    ],
)
def test_format_runtime_magnitudes(seconds, expected):
    from so3lr.cli.so3lr_cli import _format_runtime
    assert _format_runtime(seconds) == expected


def test_so3lr_train_json_config_loading_and_invalid_extension(tmp_path, monkeypatch):
    import json
    from so3lr.cli import so3lr_train

    seen = {}
    monkeypatch.setattr(so3lr_train, 'setup_logger', lambda lf: seen.setdefault('log_file', lf))
    monkeypatch.setattr(so3lr_train.from_config, 'check_config', lambda cfg: seen.setdefault('checked', cfg))
    monkeypatch.setattr(so3lr_train.from_config, 'run_training', lambda cfg: seen.setdefault('trained', cfg))

    cfg_json = tmp_path / 'train_cfg.json'
    cfg_json.write_text(json.dumps({'workdir': str(tmp_path / 'wd'), 'training': {'num_epochs': 3}}))
    so3lr_train.train_so3lr(str(cfg_json))
    assert seen['log_file'] == str(cfg_json.with_suffix('.log'))
    assert seen['checked'].training.num_epochs == 3
    assert seen['trained'].workdir == str(tmp_path / 'wd')

    bad_cfg = tmp_path / 'train_cfg.toml'
    bad_cfg.write_text('workdir = "wd"\n')
    with pytest.raises(ValueError, match=r'Config file must be \.json or \.yaml, got: \.toml'):
        so3lr_train.train_so3lr(str(bad_cfg))


def test_so3lr_finetune_default_config_and_missing_counts(tmp_path, monkeypatch):
    from so3lr.cli import so3lr_finetune

    calls = {}
    monkeypatch.setattr(so3lr_finetune, 'setup_logger', lambda *a, **k: None)
    monkeypatch.setattr(so3lr_finetune.from_config, 'check_config', lambda cfg: calls.setdefault('checked', cfg))
    monkeypatch.setattr(
        so3lr_finetune.from_config,
        'run_fine_tuning',
        lambda cfg, *, start_from_workdir, strategy: calls.update(
            cfg=cfg, start_from_workdir=start_from_workdir, strategy=strategy
        ),
    )

    datafile = str(tmp_path / 'data.extxyz')
    workdir = str(tmp_path / 'ft_run')

    # Default config_path=None loads bundled finetune.yaml and injects CLI args
    so3lr_finetune.finetune_so3lr(
        workdir=workdir, datafile=datafile, num_train=12, num_valid=4, config_path=None, strategy='readout_only'
    )
    assert calls['cfg'].workdir == workdir
    assert calls['cfg'].data.filepath == datafile
    assert calls['cfg'].training.num_train == 12
    assert calls['cfg'].training.num_valid == 4
    assert calls['strategy'] == 'readout_only'
    assert calls['start_from_workdir'].is_dir()

    # Default config leaves num_train / num_valid as null -> must raise ValueError if omitted
    with pytest.raises(ValueError, match='num_train must not be `None`'):
        so3lr_finetune.finetune_so3lr(
            workdir=workdir, datafile=datafile, num_train=None, num_valid=4, config_path=None
        )
    with pytest.raises(ValueError, match='num_valid must not be `None`'):
        so3lr_finetune.finetune_so3lr(
            workdir=workdir, datafile=datafile, num_train=12, num_valid=None, config_path=None
        )


def test_help_no_shipped_cli_option_lands_in_other_options():
    """Every shipped CLI option on every subcommand must belong to an explicit OPTION_GROUPS bucket."""
    runner = CliRunner()
    for name, command in cli.commands.items():
        if command.hidden:
            continue
        result = runner.invoke(cli, [name, '--help'])
        assert result.exit_code == 0, f"`so3lr {name} --help` failed:\n{result.output}"
        assert 'Other options:' not in result.output, (
            f"Command `{name}` has ungrouped option(s) under 'Other options':\n{result.output}"
        )
