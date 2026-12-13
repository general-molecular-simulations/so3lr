"""Public help and CLI display options, without numerical model execution."""
from click.testing import CliRunner
import pytest

from so3lr import __version__
from so3lr.cli.so3lr_cli import cli
from so3lr.cli import presentation


def test_help_discovers_yaml_workflow_and_keeps_extra_examples_for_full_help():
    brief = CliRunner().invoke(cli, ['--help'], prog_name='so3lr')
    full = CliRunner().invoke(cli, ['--help-full'], prog_name='so3lr')
    assert brief.exit_code == full.exit_code == 0
    assert brief.output.splitlines()[:2] == [
        f'SO3LR v{__version__}',
        'Run molecular simulations with machine-learned force fields.',
    ]
    assert 'Usage: so3lr ' in brief.output
    example = 'so3lr nvt --input molecule.xyz --output trajectory.xyz'
    assert brief.output.index(example) < brief.output.index('Set up and run:')
    assert 'Run 1 ps of NVT dynamics at 300 K.' in brief.output
    assert 'Use so3lr start for guided setup.' in brief.output
    assert 'Use so3lr --settings run.yaml to run a saved setup.' in brief.output
    assert '--display' in brief.output
    assert 'More examples' not in brief.output
    assert 'More examples' in full.output
    assert '--duration 1 --print' in full.output


def test_overview_emphasizes_commands_only_when_color_enabled():
    runner = CliRunner()
    styled = runner.invoke(cli, ['--help'], color=True, env={'NO_COLOR': None})
    plain = runner.invoke(cli, ['--no-color', '--help'], color=True)
    assert styled.exit_code == plain.exit_code == 0
    for command in ('so3lr start', 'so3lr --settings run.yaml'):
        assert f'\x1b[1m{command}\x1b[0m' in styled.output
        assert command in plain.output
    assert '\x1b' not in plain.output


@pytest.mark.parametrize('args', [
    ['--help'], ['-h'], ['--help-full'],
    *([name, flag] for name in cli.commands for flag in ('--help', '-h')),
])
def test_help_ends_with_documentation_link(args):
    width = 60
    result = CliRunner().invoke(cli, args, prog_name='so3lr', terminal_width=width)
    assert result.exit_code == 0, result.output
    footer = 'Documentation: https://so3lr.github.io/'
    assert result.output.count(footer) == 1
    lines = result.output.splitlines()
    assert lines[-1] == footer
    assert all(len(line) <= width for line in lines)


def test_version_is_available_without_model_initialization():
    result = CliRunner().invoke(cli, ['--version'])
    assert result.exit_code == 0
    assert result.output.strip() == f'SO3LR v{__version__}'


@pytest.mark.parametrize('command', ['nvt', 'nvt-langevin', 'npt', 'nve'])
def test_md_help_examples_run_for_one_ps(command):
    result = CliRunner().invoke(cli, [command, '--help'])
    assert result.exit_code == 0, result.output
    example = result.output.split('Input and output:', 1)[0]
    assert f'so3lr {command} --input' in example
    assert '--dt 0.5' in example and '--md-cycles 100 --md-steps 20' in example
    assert '--lr-cutoff' not in example


def test_grouped_help_exposes_common_and_advanced_options():
    result = CliRunner().invoke(cli, ['nvt', '--help'])
    assert result.exit_code == 0
    headings = ('Input and output:', 'Dynamics:', 'Checkpoints:', 'Long-range interactions:', 'Engine and performance:')
    positions = [result.output.index(heading) for heading in headings]
    assert positions == sorted(positions)
    assert result.output.index('so3lr nvt --input') < positions[0]
    assert positions[0] < result.output.index('--input,') < result.output.index('--output,') < positions[1]
    assert '--flash-kernels' in result.output and '--kspace-electrostatics' in result.output
    assert '--help' in result.output


@pytest.mark.parametrize(('command', 'output_default'), [
    ('nvt', '<input stem>_<ensemble>.xyz'), ('opt', '<input stem>_opt.xyz'),
])
def test_output_help_matches_the_command(command, output_default):
    result = CliRunner().invoke(cli, [command, '--help'])
    assert result.exit_code == 0, result.output
    assert output_default in result.output
    if command == 'opt':
        assert '.hdf5' not in result.output


@pytest.mark.parametrize(('command', 'choice'), [
    ('nvt', 'electrostatic_energy_undamped'), ('finetune', 'freeze_all_but_final_mlp'),
])
def test_help_keeps_choices_readable_in_a_narrow_terminal(command, choice):
    width = 60
    result = CliRunner().invoke(cli, [command, '--help'], prog_name='so3lr', terminal_width=width)
    assert result.exit_code == 0, result.output
    assert choice in result.output
    assert all(len(line) <= width for line in result.output.splitlines())


def test_display_configuration_does_not_leak_between_invocations():
    result = CliRunner().invoke(cli, ['--display', 'rich', '--quiet', '--help'])
    assert result.exit_code == 0
    assert presentation._configuration.display == 'auto'
    assert not presentation._configuration.quiet


def test_conflicting_verbosity_is_a_usage_error():
    result = CliRunner().invoke(cli, ['--verbose', '--quiet'])
    assert result.exit_code == 2
    assert 'cannot be combined' in result.output


def test_new_commands_are_discoverable_and_help_never_launches(monkeypatch):
    from so3lr.cli import setup
    monkeypatch.setattr(setup, 'should_launch', lambda: True)
    monkeypatch.setattr(setup, 'launch_setup', lambda: (_ for _ in ()).throw(AssertionError('prompted')))
    for args in (['--help'], ['show', '--help'], ['start', '--help'], ['start', '-h'], ['init', '--help']):
        result = CliRunner().invoke(cli, args)
        assert result.exit_code == 0, result.output
    overview = CliRunner().invoke(cli, ['--help']).output
    assert 'so3lr start' in overview
    assert 'so3lr init' not in overview
    assert cli.commands['init'].hidden and not cli.commands['start'].hidden
    assert 'Monitor and continue:' in overview
    assert 'so3lr show so3lr-run --json' in CliRunner().invoke(cli, ['show', '--help']).output


def test_bare_interactive_cli_dispatches_setup(monkeypatch):
    from so3lr.cli import setup
    called = []
    monkeypatch.setattr(setup, 'should_launch', lambda: True)
    monkeypatch.setattr(setup, 'launch_setup', lambda: called.append(True))
    assert CliRunner().invoke(cli).exit_code == 0
    assert called == [True]


def test_show_accepts_existing_folder_and_prints_saved_graphs(tmp_path):
    import json
    events = [
        ('run_started', {'settings': {'ensemble': 'nvt', 'md_T': 300}}),
        ('md_started', {'start_step': 0, 'total_steps': 100, 'dt_fs': 0.5}),
        ('sample', {'step': 100, 'time_ps': 0.05, 'temperature_K': 301, 'energy_eV': -10}),
        ('run_completed', {'message': 'Completed'}),
    ]
    (tmp_path / 'run.events.jsonl').write_text(''.join(json.dumps({
        'schema': 1, 'run_id': 'test-run', 'seq': seq, 'type': kind,
        'timestamp': '2026-01-01T00:00:00Z', 'data': data,
    }) + '\n' for seq, (kind, data) in enumerate(events)))
    result = CliRunner().invoke(cli, ['show', str(tmp_path), '--once'])
    assert result.exit_code == 0, result.output
    assert 'Completed' in result.output and 'Temperature [K]' in result.output
    assert '301.0' in result.output and '\x1b' not in result.output


@pytest.mark.parametrize('fails', [False, True])
def test_opt_owns_display_and_journal_before_initialization(tmp_path, monkeypatch, fails):
    import json
    from so3lr.cli import so3lr_cli
    source = tmp_path / 'input.xyz'
    source.write_text('1\n\nH 0 0 0\n')
    output = tmp_path / 'optimized.xyz'
    calls, captured = [], {}
    def record(name):
        reporter = presentation.get_reporter()
        assert reporter.journal.active
        calls.append(name)
    def reserve(settings, task):
        assert task == 'opt'
        calls.append('reserve')     # before the display, whose logger starts JAX and fixes its GPU pool
    def perform(settings):
        record('perform')
        captured.update(settings)
        if fails:
            raise RuntimeError('deliberate optimization failure')
    monkeypatch.setattr(so3lr_cli, 'setup_logger', lambda path: record('log'))
    monkeypatch.setattr(so3lr_cli, 'reserve_gpu', reserve)
    monkeypatch.setattr(so3lr_cli, 'get_hardware_info', lambda: record('hardware'))
    monkeypatch.setattr(so3lr_cli, 'perform_min', perform)
    result = CliRunner().invoke(cli, ['--display', 'plain', 'opt', '--input', str(source),
                                    '--output', str(output), '--min-cycles', '2', '--min-steps', '3'])
    assert result.exit_code == (1 if fails else 0), result.output
    assert calls == ['reserve', 'log', 'hardware', 'perform']
    assert captured['min_cycles'] == 2 and captured['min_steps'] == 3
    assert captured['log_file'] == str(output.with_suffix('.log'))
    journal, = tmp_path.glob('optimized.*.events.jsonl')
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    assert events[0]['data']['settings']['log_file'] == captured['log_file']
    assert events[0]['data']['settings']['output_format'] == captured['output_format']
    assert events[1]['type'] == 'info' and events[1]['data']['operation'] == 'optimization'
    assert events[-1]['type'] == ('run_failed' if fails else 'run_completed')
    assert presentation.get_reporter() is presentation._null


def test_unmarked_md_yaml_keeps_units_defaults_and_single_read(tmp_path, monkeypatch):
    import yaml
    from so3lr.cli import so3lr_cli
    settings = tmp_path / 'md.yaml'
    settings.write_text(yaml.safe_dump(dict(input_file='input.xyz', dt=0.5)))
    original = so3lr_cli.load_settings_yaml
    reads, calls = [], []
    def load(path):
        reads.append(path)
        return original(path)
    monkeypatch.setattr(so3lr_cli, 'load_settings_yaml', load)
    monkeypatch.setattr(so3lr_cli, '_execute_md', lambda values, **kwargs: calls.append(values))
    result = CliRunner().invoke(cli, ['--settings', str(settings)])
    assert result.exit_code == 0, result.output
    assert reads == [settings] and len(calls) == 1
    assert calls[0]['md_dt'] == 0.0005 and calls[0]['ensemble'] == 'nvt'


@pytest.mark.parametrize('in_display', [False, True])
def test_main_preserves_unexpected_exceptions_without_a_proven_saved_trace(tmp_path, monkeypatch, in_display):
    # A plain display owning the run does not by itself prove a traceback was saved.
    from so3lr.cli import so3lr_cli
    error = KeyError('forces')
    presentation.configure(display='plain')
    def fail():
        if not in_display:
            raise error
        with presentation.run_display({'log_file': tmp_path / 'run.log'}):
            raise error
    monkeypatch.setattr(so3lr_cli, 'cli', fail)
    try:
        with pytest.raises(KeyError) as caught:
            so3lr_cli.main()
    finally:
        presentation.reset()
    assert caught.value is error
    assert caught.traceback[-1].name == 'fail'


def test_main_unexpected_command_failure_keeps_terminal_traceback(tmp_path):
    import subprocess
    import sys
    result = subprocess.run([sys.executable, '-c',
        'from so3lr.cli import so3lr_cli as app; '
        'app.cli = lambda: 1 / 0; app.main()'], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode != 0
    assert 'Traceback (most recent call last)' in result.stderr
    assert 'ZeroDivisionError: division by zero' in result.stderr


@pytest.fixture
def failure_cli(tmp_path, monkeypatch):
    """Exercise the real command wrappers while intercepting numerical execution."""
    import logging
    from so3lr.cli import so3lr_cli as app
    monkeypatch.setattr(app.logger, 'handlers', [])
    monkeypatch.setattr(app.logger, 'propagate', False)
    old_level = app.logger.level
    app.logger.setLevel(logging.INFO)
    log_path = tmp_path / 'run.log'
    source = tmp_path / 'input.xyz'
    source.write_text('1\n\nH 0 0 0\n')
    presentation.configure(display='plain')

    def setup(path):
        app.logger.addHandler(presentation.make_console_handler())
        app.logger.addHandler(logging.FileHandler(path))
        presentation.get_reporter().logger_ready(path)

    def runtime(settings):
        raise AssertionError('runtime failure')

    monkeypatch.setattr(app, 'setup_logger', setup)
    monkeypatch.setattr(app, 'get_hardware_info', lambda: None)
    monkeypatch.setattr(app, 'reserve_gpu', lambda *args, **kwargs: None)
    monkeypatch.setattr(app, 'log_simulation_settings', lambda *args: None)
    monkeypatch.setattr(app, 'run', runtime)
    monkeypatch.setattr(app, 'perform_min', runtime)

    def invoke(operation):
        if operation == 'md':
            command = lambda: app._execute_md({'log_file': str(log_path)})
        else:
            command = lambda: app.fire_optimization.main(
                ['--input', str(source), '--output', str(tmp_path / 'opt.xyz'),
                 '--log-file', str(log_path)], standalone_mode=False)
        monkeypatch.setattr(app, 'cli', command)
        return app.main()

    yield app, log_path, invoke
    presentation.reset()
    for handler in app.logger.handlers[:]:
        app.logger.removeHandler(handler)
        handler.close()
    app.logger.setLevel(old_level)


@pytest.mark.parametrize(('operation', 'stage', 'preserved'), [
    ('md', 'setup', False), ('opt', 'setup', False),
    ('md', 'banner', True), ('opt', 'banner', True), ('opt', 'metadata', False),
])
def test_preamble_failure_retains_traceback_or_proves_it_was_saved(failure_cli, monkeypatch, capsys,
                                                                operation, stage, preserved):
    app, log_path, invoke = failure_cli
    failure = RuntimeError(f'{stage} preamble failed')
    if stage == 'setup':
        def fail_setup(*args, **kwargs):
            raise failure
        monkeypatch.setattr(app, 'setup_logger', fail_setup)
    elif stage == 'banner':
        original = app.logger.info
        def fail_banner(message, *args, **kwargs):
            if str(message).startswith(app.SO3LR_ASCII):
                raise failure
            return original(message, *args, **kwargs)
        monkeypatch.setattr(app.logger, 'info', fail_banner)
    else:
        original = presentation._RunReporter.update_info
        def fail_metadata(self, **kwargs):
            if kwargs.get('operation') == 'optimization':
                raise failure
            return original(self, **kwargs)
        monkeypatch.setattr(presentation._RunReporter, 'update_info', fail_metadata)
    with pytest.raises(SystemExit if preserved else RuntimeError) as caught:
        invoke(operation)
    if preserved:
        assert caught.value.code == 1
        durable = log_path.read_text()
        assert 'Traceback (most recent call last)' in durable
        assert f'RuntimeError: {stage} preamble failed' in durable
        err = capsys.readouterr().err
        assert f'Error: RuntimeError: {stage} preamble failed' in err
        assert 'Traceback (most recent call last)' not in err
    else:
        assert caught.value is failure
        assert not getattr(failure, '_so3lr_traceback_preserved', False)
        assert caught.traceback[-1].name == ('fail_setup' if stage == 'setup' else 'fail_metadata')


@pytest.mark.parametrize('operation', ['md', 'opt'])
def test_multiline_saved_failure_prints_the_whole_message_and_one_log_pointer(failure_cli, monkeypatch, capsys, operation):
    app, log_path, invoke = failure_cli
    def runtime(settings):
        raise RuntimeError('first line\nsecond line')
    monkeypatch.setattr(app, 'run', runtime)
    monkeypatch.setattr(app, 'perform_min', runtime)
    with pytest.raises(SystemExit) as caught:
        invoke(operation)
    assert caught.value.code == 1
    err = capsys.readouterr().err
    assert err.count('Error: RuntimeError: first line\nsecond line') == 1  # every line of the message
    assert err.count(f'Full traceback: {log_path.resolve()}') == 1
    assert 'Traceback (most recent call last)' not in err
    assert 'RuntimeError: first line\nsecond line' in log_path.read_text()


def test_optimization_step_budget_completion_remains_a_successful_command(failure_cli, monkeypatch):
    app, log_path, invoke = failure_cli
    def finish_budget(settings):
        presentation.get_reporter().update_info(
            operation='optimization', opt_step=10, opt_total_steps=10,
            opt_force_max_eVA=0.5, opt_force_target_eVA=0.01)
    monkeypatch.setattr(app, 'perform_min', finish_budget)
    assert invoke('opt') is None  # command completion remains success, not convergence


@pytest.mark.parametrize('operation,lost', [('md', 'full disk'), ('opt', 'full disk'), ('md', 'filtered')])
def test_unwritten_traceback_keeps_original_exception_and_claims_no_file(
        failure_cli, monkeypatch, capsys, operation, lost):
    import logging
    app, log_path, invoke = failure_cli
    monkeypatch.setattr(logging, 'raiseExceptions', False)

    class FullDiskHandler(logging.FileHandler):
        def emit(self, record):
            if record.exc_info:
                try:
                    raise OSError('No space left on device')
                except OSError:
                    self.handleError(record)  # logging normally swallows failed writes
                return
            return super().emit(record)

    def setup(path):
        if lost == 'full disk':
            handler = FullDiskHandler(path)
        else:
            handler = logging.FileHandler(path)
            handler.addFilter(lambda record: not record.exc_info)
        app.logger.addHandler(presentation.make_console_handler())
        app.logger.addHandler(handler)
        presentation.get_reporter().logger_ready(path)
    monkeypatch.setattr(app, 'setup_logger', setup)
    with pytest.raises(AssertionError, match='runtime failure') as caught:
        invoke(operation)
    assert not getattr(caught.value, '_so3lr_traceback_preserved', False)
    assert 'Traceback (most recent call last)' not in log_path.read_text()
    assert 'Full traceback:' not in capsys.readouterr().err
    assert not getattr(caught.value, '_so3lr_traceback_path', None)


@pytest.mark.parametrize('operation', ['md', 'opt'])
def test_traceback_rollover_still_produces_one_compact_terminal_error(
        failure_cli, monkeypatch, capsys, operation):
    from logging.handlers import RotatingFileHandler
    app, log_path, invoke = failure_cli
    handler = RotatingFileHandler(log_path, maxBytes=8192, backupCount=1)

    def setup(path):
        app.logger.addHandler(presentation.make_console_handler())
        app.logger.addHandler(handler)
        presentation.get_reporter().logger_ready(path)

    def runtime(settings):
        # Force the next logging record (the traceback) to roll the file.
        handler.stream.write('previous log entry ' * 500 + '\n')
        handler.flush()
        raise AssertionError('runtime failure')

    monkeypatch.setattr(app, 'setup_logger', setup)
    monkeypatch.setattr(app, 'run', runtime)
    monkeypatch.setattr(app, 'perform_min', runtime)
    with pytest.raises(SystemExit) as caught:
        invoke(operation)
    assert caught.value.code == 1
    assert log_path.with_suffix(log_path.suffix + '.1').exists()
    assert 'AssertionError: runtime failure' in log_path.read_text()
    err = capsys.readouterr().err
    assert 'Error: AssertionError: runtime failure' in err
    assert 'Traceback (most recent call last)' not in err


@pytest.mark.parametrize('failure', [KeyboardInterrupt(), presentation._TerminationSignal(15)])
def test_hardware_inspection_does_not_swallow_control_flow(monkeypatch, failure):
    import sys
    from types import SimpleNamespace
    from so3lr.cli import so3lr_cli as app

    def memory_stats():
        raise failure

    device = SimpleNamespace(device_kind='test GPU', memory_stats=memory_stats)
    monkeypatch.setitem(sys.modules, 'jax', SimpleNamespace(
        default_backend=lambda: 'gpu', local_devices=lambda **kwargs: [device]))
    with pytest.raises(type(failure)) as caught:
        app.get_hardware_info()
    assert caught.value is failure


def test_log_simulation_settings_emits_valid_yaml_round_trip(tmp_path, caplog):
    """The full merged settings block logged by log_simulation_settings parses back
    cleanly through load_settings_yaml, and _format_yaml_value handles nested Paths,
    numpy values, and unrepresentable objects without failing."""
    import logging
    from pathlib import Path
    import numpy as np
    import yaml
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS, _format_yaml_value, log_simulation_settings
    from so3lr.md_settings_validation import load_settings_yaml

    settings = dict(YAML_DEFAULTS)
    settings.update({
        'input_file': Path('water.xyz'),
        'output_file': 'traj.hdf5',
        'log_file': 'run.log',
        'ensemble': 'nvt',
        'model_path': None,
        'md_dt': 0.0005,  # ps
        'restart_load_path': None,
        'restart_save_path': None,
        'flash_mixed': None,
        'relax_before_run': False,
        'langevin_removecmmotion': True,
        'observables': ('partial_charges', 'dipole_vec'),
        'fixed_atom_indices': [np.int64(0), np.int64(1), np.int64(2)],
    })

    with caplog.at_level(logging.INFO, logger='SO3LR'):
        log_simulation_settings(settings)

    lines = [rec.getMessage() for rec in caplog.records]
    start = next(i for i, line in enumerate(lines) if 'Full merged settings' in line) + 1
    yaml_lines = []
    for line in lines[start:]:
        if line.startswith('===='):
            break
        yaml_lines.append(line.lstrip())

    yaml_path = tmp_path / 'dumped.yaml'
    yaml_path.write_text('\n'.join(yaml_lines) + '\n')

    parsed = load_settings_yaml(str(yaml_path))
    assert parsed['input_file'] == 'water.xyz'
    assert parsed['restart_load_path'] is None
    assert parsed['flash_mixed'] is None
    assert parsed['relax_before_run'] is False
    assert parsed['langevin_removecmmotion'] is True
    assert parsed['observables'] == ['partial_charges', 'dipole_vec']
    assert parsed['fixed_atom_indices'] == [0, 1, 2]
    assert parsed['md_dt'] == pytest.approx(0.5)

    nested = {'path': Path('a/b.xyz'), 'vals': (np.float64(1.5), np.array([1, 2]))}
    assert yaml.safe_load(_format_yaml_value(nested)) == {'path': 'a/b.xyz', 'vals': [1.5, [1, 2]]}

    class _Opaque:
        def __repr__(self):
            return 'opaque-setting'

    opaque = {'custom': _Opaque()}
    assert yaml.safe_load(_format_yaml_value(opaque)) == str(opaque)


@pytest.mark.parametrize('cmd,task,runner_attr', [
    (['nvt', '--md-cycles', '1', '--md-steps', '1'], 'md', 'run'),
    (['eval', '--datafile'], 'eval', 'evaluate_so3lr_on'),
    (['tune-ewald'], 'tune', 'tune'),
])
def test_reserve_gpu_runs_before_display_in_md_eval_and_tune(tmp_path, monkeypatch, cmd, task, runner_attr):
    from so3lr.cli import so3lr_cli
    source = tmp_path / 'box.xyz'
    source.write_text('1\nLattice="25 0 0 0 25 0 0 0 25" Properties=species:S:1:pos:R:3\nH 0 0 0\n')
    calls = []
    def reserve(settings, task='md'):
        calls.append(('reserve', task))
    monkeypatch.setattr(so3lr_cli, 'reserve_gpu', reserve)
    monkeypatch.setattr(so3lr_cli, 'setup_logger', lambda path: calls.append(('log', None)))
    monkeypatch.setattr(so3lr_cli, 'get_hardware_info', lambda: calls.append(('hardware', None)))
    monkeypatch.setattr(so3lr_cli, runner_attr, lambda *a, **kw: calls.append(('run', None)))
    if task == 'eval':
        args = ['--display', 'plain', 'eval', '--datafile', str(source), '--log-file', str(tmp_path / 'eval.log')]
    elif task == 'tune':
        args = ['--display', 'plain', 'tune-ewald', '--input', str(source), '--log-file', str(tmp_path / 'tune.log')]
    else:
        args = ['--display', 'plain'] + cmd + ['--input', str(source), '--output', str(tmp_path / 'out.h5'),
                                               '--log-file', str(tmp_path / 'md.log')]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert calls[:2] == [('reserve', task), ('log', None)]
    assert calls[-2:] == [('hardware', None), ('run', None)]

