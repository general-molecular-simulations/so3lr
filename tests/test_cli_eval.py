import math
import re
import subprocess
import pathlib

import pytest
from ase.io import read

from subprocess_env import so3lr_subprocess_env


def _parse_metric_table_rmse(log_content, target):
    """Return the RMSE for ``target`` from the eval metrics table.

    The eval CLI logs a per-target table whose rows are
    ``<target>  <MAE>  <RMSE>  <N>  <unit>`` (embedded in a timestamped log
    line). We key on the target name and read the second numeric column.
    """
    m = re.search(
        rf"\b{re.escape(target)}\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+(\d+)\b",
        log_content,
    )
    assert m is not None, (
        f"No metrics-table row for target '{target}'.\nLog content:\n{log_content}"
    )
    return float(m.group(2))  # group(1)=MAE, group(2)=RMSE


PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _slice_extxyz(src: pathlib.Path, dst: pathlib.Path, n_frames: int) -> pathlib.Path:
    """Copy the first ``n_frames`` frames verbatim so all label columns stay intact."""
    lines = src.read_text().splitlines(keepends=True)
    out, i, count = [], 0, 0
    while i < len(lines) and count < n_frames:
        n_atoms = int(lines[i].strip())
        out.extend(lines[i:i + n_atoms + 2])
        i += n_atoms + 2
        count += 1
    assert count == n_frames, f"Expected {n_frames} frames in {src}, found {count}"
    dst.write_text(''.join(out))
    return dst


@pytest.fixture(scope='module')
def ac_subset(tmp_path_factory):
    """First 4 frames of ac.xyz with all label columns preserved."""
    src = PROJECT_ROOT / 'tests' / 'test_data' / 'ac.xyz'
    dst = tmp_path_factory.mktemp('eval_inputs') / 'ac_4.xyz'
    return _slice_extxyz(src, dst, 4)


@pytest.fixture(scope='module')
def sapt_subset(tmp_path_factory):
    """First 2 dimers (4 frames) of sapt10k_10_dimers.xyz."""
    src = PROJECT_ROOT / 'so3lr' / 'cli' / 'examples' / 'sapt10k_10_dimers.xyz'
    dst = tmp_path_factory.mktemp('eval_inputs') / 'sapt_2_dimers.xyz'
    return _slice_extxyz(src, dst, 4)


@pytest.fixture
def eval_dir(tmp_path):
    """Provide an isolated temporary directory for eval output files."""
    return tmp_path


def test_cli_eval(eval_dir, ac_subset):
    """Run `so3lr eval` on a 4-frame ac.xyz subset and verify output files and RMSE metrics."""
    eval_xyz = eval_dir / 'ac_eval.xyz'
    eval_log = eval_dir / 'ac_eval.log'

    result = subprocess.run(
        [
            'so3lr', 'eval',
            # The legacy (v1) model, whose ratio head is 'hirshfeld_ratios'; the
            # no-arg default is so3lr-tauri-m-2606 (see test_cli_eval_default_model_with_intermediates_and_embeddings).
            '--model', 'so3lr',
            '--datafile', str(ac_subset),
            '--lr-cutoff', '100.0',
            '--save-to', str(eval_xyz),
            '--log-file', str(eval_log),
        ],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=eval_dir,
        env=so3lr_subprocess_env(),
    )

    assert result.returncode == 0, (
        f"so3lr eval failed with return code {result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )

    assert eval_xyz.exists(), f"{eval_xyz} was not created"
    assert eval_log.exists(), f"{eval_log} was not created"

    log_content = eval_log.read_text()

    # Legacy 'so3lr' model: the ratio head is reported as 'hirshfeld_ratios'.
    for target in ('forces', 'dipole_vec', 'hirshfeld_ratios'):
        rmse = _parse_metric_table_rmse(log_content, target)
        assert math.isfinite(rmse) and rmse > 0.0, (
            f"{target} RMSE = {rmse} is not a finite positive float.\n"
            f"Log content:\n{log_content}"
        )


def test_cli_eval_without_labels(eval_dir):
    """Prediction-only eval: a structure with no labels (acetone.xyz has positions
    only) must be predicted and saved without metrics, and the NaN labels the
    dataloader fills in must not be written next to the predictions."""
    import numpy as np

    datafile = PROJECT_ROOT / 'tests' / 'test_data' / 'acetone.xyz'
    eval_xyz = eval_dir / 'acetone_eval.xyz'

    result = subprocess.run(
        ['so3lr', 'eval', '--datafile', str(datafile), '--save-to', str(eval_xyz)],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=eval_dir,
        env=so3lr_subprocess_env(),
    )
    assert result.returncode == 0, (
        f"so3lr eval failed with return code {result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )

    atoms = read(eval_xyz)
    assert np.isfinite(atoms.info['energy_so3lr'])
    assert atoms.arrays['forces_so3lr'].shape == (len(atoms), 3)
    assert np.isfinite(atoms.arrays['forces_so3lr']).all()
    # Checked in the file: ASE's reader moves an 'energy' key off atoms.info.
    assert 'energy=nan' not in eval_xyz.read_text().lower(), (
        "a NaN energy label was written next to the predictions"
    )


def test_cli_eval_default_model_with_intermediates_and_embeddings(eval_dir, ac_subset):
    """Run `so3lr eval` with no --model (default so3lr-tauri-m-2606), metrics,
    observables, and atom embeddings `x`: observables land in extxyz arrays,
    embeddings only in <save-to stem>_x.npz, and v2 target RMSEs are logged."""
    import numpy as np
    eval_xyz = eval_dir / 'ac_eval_intermediates.xyz'
    eval_log = eval_dir / 'ac_eval_intermediates.log'
    eval_npz = eval_dir / 'ac_eval_intermediates_x.npz'

    targets = 'forces,dipole_vec,a0_ratios,nn_energy,partial_charges,dispersion_energy,x'

    result = subprocess.run(
        [
            'so3lr', 'eval',  # no --model -> default so3lr-tauri-m-2606
            '--datafile', str(ac_subset),
            '--lr-cutoff', '100.0',
            '--save-to', str(eval_xyz),
            '--log-file', str(eval_log),
            '--targets', targets,
        ],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=eval_dir,
        env=so3lr_subprocess_env(),
    )

    assert result.returncode == 0, (
        f"so3lr eval with intermediates and embeddings failed (return code {result.returncode})\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )

    assert eval_xyz.exists(), f"{eval_xyz} was not created"
    assert eval_log.exists(), f"{eval_log} was not created"
    assert eval_npz.exists(), f"{eval_npz} was not created"

    n_structures = len(read(str(ac_subset), index=':'))
    atoms_list = read(str(eval_xyz), index=':')
    assert len(atoms_list) == n_structures

    expected_arrays = ['nn_energy_so3lr', 'partial_charges_so3lr', 'dispersion_energy_so3lr']
    for key in expected_arrays:
        assert key in atoms_list[0].arrays, (
            f"Expected intermediate quantity '{key}' not found in atoms.arrays. "
            f"Available keys: {list(atoms_list[0].arrays.keys())}"
        )
    for atoms in atoms_list:
        assert 'x_so3lr' not in atoms.arrays, (
            "'x_so3lr' should not appear in extxyz arrays (embeddings go to NPZ only)"
        )

    data = np.load(eval_npz)
    assert 'embeddings' in data, f"'embeddings' key missing from NPZ. Keys: {list(data.keys())}"
    assert 'n_atoms' in data, f"'n_atoms' key missing from NPZ. Keys: {list(data.keys())}"

    embeddings = data['embeddings']
    n_atoms = data['n_atoms']

    assert embeddings.ndim == 2, f"Expected 2D embeddings array, got shape {embeddings.shape}"
    assert embeddings.shape[1] > 0, "Feature dimension must be non-zero"
    assert n_atoms.shape == (n_structures,), (
        f"Expected n_atoms shape ({n_structures},), got {n_atoms.shape}"
    )
    assert n_atoms.sum() == embeddings.shape[0], (
        f"n_atoms.sum()={n_atoms.sum()} != embeddings.shape[0]={embeddings.shape[0]}"
    )

    log_content = eval_log.read_text()
    assert 'Observable targets' in log_content, (
        f"Expected 'Observable targets' message not found in log.\n"
        f"Log content:\n{log_content}"
    )
    assert 'Embeddings saved to' in log_content, (
        f"Expected 'Embeddings saved to' in log.\nLog content:\n{log_content}"
    )

    # The default is a v2 model: the ratio head is reported as 'a0_ratios'.
    for target in ('dipole_vec', 'forces', 'a0_ratios'):
        rmse = _parse_metric_table_rmse(log_content, target)
        assert math.isfinite(rmse) and rmse > 0.0, (
            f"{target} RMSE = {rmse} is not a finite positive float.\n"
            f"Log content:\n{log_content}"
        )


def test_cli_eval_reports_binding_energies_without_saving(eval_dir, sapt_subset):
    """A prepare_dimer_xyz file reports binding energies even without --save-to:
    the predictions are kept in memory for them, and nothing is written."""
    result = subprocess.run(
        ['so3lr', 'eval', '--datafile', str(sapt_subset), '--lr-cutoff', '100', '--targets', 'energy'],
        capture_output=True, text=True, timeout=600, cwd=eval_dir, env=so3lr_subprocess_env(),
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    assert 'Binding energies (dimer - separated) for 2 dimers' in output
    mae = float(re.search(r'MAE ([0-9.]+) kcal/mol', output).group(1))
    assert 0 < mae < 3, output
    assert list(eval_dir.iterdir()) == []


def test_dimer_labels_are_read_from_the_comment_lines(tmp_path, caplog):
    from so3lr.cli.so3lr_eval import _dimer_pairs
    frame = '1\nstructure_type={kind} benchmark_Eint={e} Properties=species:S:1:pos:R:3\nH 0 0 0\n'
    path = tmp_path / 'dimers.xyz'
    path.write_text(frame.format(kind='dimer', e=-1.5) + frame.format(kind='dimer_translated', e=0))
    assert _dimer_pairs(path) == [-1.5]
    path.write_text(frame.format(kind='dimer', e=-1.5))  # unpaired: said, not silently dropped
    assert _dimer_pairs(path) is None and 'Binding energies skipped' in caplog.text
    (tmp_path / 'plain.xyz').write_text('1\nProperties=species:S:1:pos:R:3\nH 0 0 0\n')
    assert _dimer_pairs(tmp_path / 'plain.xyz') is None


def test_evaluators_ignore_nonfinite_ground_truth_labels(monkeypatch):
    """Unlabeled NaN frames do not poison energy/forces metrics in either
    so3lr_eval.calculate_metrics or flash.evaluate.evaluate_flash."""
    import numpy as np
    from ase.build import molecule
    from ase.calculators.singlepoint import SinglePointCalculator
    from so3lr.cli.so3lr_eval import calculate_metrics
    import so3lr.flash.evaluate as flash_eval

    inputs = {
        'graph_mask': np.array([True, True, True, False]),
        'node_mask': np.array([True, True, True, True, False]),
        'energy': np.array([1.0, np.nan, 3.0, 999.0]),
        'forces': np.array([
            [1.0, 0.0, 0.0],
            [np.nan, np.nan, np.nan],
            [0.0, 2.0, 0.0],
            [0.0, 0.0, 3.0],
            [9.0, 9.0, 9.0],
        ]),
    }
    preds = {
        'energy': np.array([1.5, 50.0, 2.0, 0.0]),
        'forces': np.array([
            [1.5, 0.0, 0.0],
            [10.0, 10.0, 10.0],
            [0.0, 3.0, 0.0],
            [0.0, 0.0, 3.0],
            [0.0, 0.0, 0.0],
        ]),
    }
    m = calculate_metrics(preds, inputs, ['energy', 'forces'])
    assert m['energy_count'] == 2
    assert m['energy_abs_sum'] == pytest.approx(0.5 + 1.0)
    assert m['energy_sq_sum'] == pytest.approx(0.25 + 1.0)
    assert m['forces_count'] == 9
    assert m['forces_abs_sum'] == pytest.approx(0.5 + 1.0)
    assert m['forces_sq_sum'] == pytest.approx(0.25 + 1.0)

    inputs_all_nan = dict(inputs, energy=np.array([np.nan, np.nan, np.nan, np.nan]))
    m_nan = calculate_metrics(preds, inputs_all_nan, ['energy'])
    assert m_nan['energy_count'] == 0
    assert m_nan['energy_abs_sum'] == 0.0
    assert m_nan['energy_sq_sum'] == 0.0

    f1 = molecule('H2O')
    f1.calc = SinglePointCalculator(f1, energy=-10.0, forces=np.zeros((3, 3)))
    f2 = molecule('H2O')
    f2.calc = SinglePointCalculator(f2, energy=float('nan'), forces=np.full((3, 3), np.nan))
    f3 = molecule('H2O')
    f3.calc = SinglePointCalculator(f3, energy=-12.0, forces=np.ones((3, 3)))

    pred_iter = iter([
        (-9.5, np.full((3, 3), 0.5)),
        (-99.0, np.full((3, 3), 50.0)),
        (-13.0, np.ones((3, 3))),
    ])

    class _FakeSP:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, atoms, charge, spin):
            e, F = next(pred_iter)
            return e, F, False

    monkeypatch.setattr(flash_eval, 'SinglePoints', _FakeSP)

    (tot_abs, tot_sq, tot_n), _ = flash_eval.evaluate_flash(
        frames=[f1, f2, f3],
        settings={'model_path': 'so3lr-tauri-s-2606'},
        targets=['energy', 'forces'],
        keep_predictions=False,
    )
    assert tot_n['energy'] == 2
    assert tot_abs['energy'] == pytest.approx(0.5 + 1.0)
    assert tot_sq['energy'] == pytest.approx(0.25 + 1.0)
    assert tot_n['forces'] == 18
    assert tot_abs['forces'] == pytest.approx(9 * 0.5)
    assert tot_sq['forces'] == pytest.approx(9 * 0.25)
