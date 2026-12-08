"""Small-file overwrite safeguards, without a multi-file publication system."""
from unittest import mock

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from so3lr.cli import so3lr_eval as evaluation
from so3lr.cli import so3lr_md


def test_predictions_replace_instead_of_append(tmp_path, monkeypatch):
    destination = tmp_path / 'predictions.xyz'
    write(destination, Atoms('He', positions=[[0, 0, 0]]))
    monkeypatch.setattr(evaluation, 'jraph_to_ase_atoms', lambda atoms: atoms)
    frames = [Atoms('H', positions=[[0, 0, 0]]), Atoms('Li', positions=[[1, 0, 0]])]
    evaluation.save_to_file(frames, destination, len(frames), overwrite=True)
    assert [frame.get_chemical_formula() for frame in read(destination, ':')] == ['H', 'Li']


@pytest.mark.parametrize('failure', [OSError, KeyboardInterrupt])
@pytest.mark.parametrize('fail_after', [0, 1])
def test_failed_serialization_preserves_existing_predictions(tmp_path, monkeypatch, failure, fail_after):
    destination = tmp_path / 'predictions.xyz'
    destination.write_text('previous results')
    converted = []
    def broken_conversion(_):
        if len(converted) == fail_after:
            raise failure('interrupted serialization')
        converted.append(True)
        return Atoms('H', positions=[[0, 0, 0]])
    monkeypatch.setattr(evaluation, 'jraph_to_ase_atoms', broken_conversion)
    with pytest.raises(failure):
        evaluation.save_to_file([object(), object()], destination, 2, overwrite=True)
    assert destination.read_text() == 'previous results'
    assert sorted(path.name for path in tmp_path.iterdir()) == ['predictions.xyz']


def test_empty_predictions_do_not_replace_existing_file(tmp_path):
    destination = tmp_path / 'predictions.xyz'
    destination.write_text('previous results')
    with pytest.raises(ValueError, match='empty'):
        evaluation.save_to_file([], destination, 0)
    assert destination.read_text() == 'previous results'


def test_directory_destination_is_rejected(tmp_path):
    destination = tmp_path / 'predictions.xyz'
    destination.mkdir()
    with pytest.raises(RuntimeError, match='not a regular file'):
        evaluation._check_output_destination(destination, overwrite=True)


@pytest.mark.parametrize('dangling', [False, True])
def test_symlinked_destination_writes_through_the_link(tmp_path, dangling):
    target = tmp_path / 'scratch' / 'predictions.xyz'
    target.parent.mkdir()
    if not dangling:
        target.write_text('previous results')
    destination = tmp_path / 'predictions.xyz'
    destination.symlink_to(target)
    with evaluation._staged_output(destination, overwrite=True) as temporary:
        temporary.write_text('our results')
    assert destination.is_symlink()
    assert target.read_text() == 'our results'


def test_no_overwrite_is_rechecked_before_publishing(tmp_path):
    destination = tmp_path / 'predictions.xyz'
    with pytest.raises(RuntimeError, match='already exists'):
        with evaluation._staged_output(destination, overwrite=False) as temporary:
            temporary.write_text('our results')
            destination.write_text('another job')
    assert destination.read_text() == 'another job'


def test_embedding_archive_retains_mode_and_is_pickle_free(tmp_path):
    destination = tmp_path / 'predictions_x.npz'
    destination.write_bytes(b'previous')
    destination.chmod(0o640)
    with evaluation._staged_output(destination, overwrite=True) as temporary:
        np.savez_compressed(temporary, embeddings=np.ones((2, 3)), n_atoms=np.array([2]))
    assert destination.stat().st_mode & 0o777 == 0o640
    with np.load(destination, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['n_atoms'], [2])
        assert archive['embeddings'].shape == (2, 3)


@pytest.mark.parametrize('save_predictions', [False, True])
def test_existing_embeddings_rejected_before_model_load(tmp_path, save_predictions):
    datafile = tmp_path / 'input.xyz'
    datafile.write_text('input is not read before output validation')
    save_to = tmp_path / 'predictions.xyz' if save_predictions else None
    base = save_to if save_to is not None else datafile
    embedding = base.with_name(base.stem + '_x.npz')
    embedding.write_bytes(b'previous embeddings')
    with pytest.raises(RuntimeError, match='already exists'):
        evaluation.evaluate_so3lr_on(datafile=str(datafile), save_to=save_to, targets='x')
    assert embedding.read_bytes() == b'previous embeddings'


def test_assign_mask_covers_a0_ratios_c6_ratios_and_observables():
    node_mask = np.array([True, True, False])
    graph_mask = np.array([True, False])
    inputs = {'node_mask': node_mask, 'graph_mask': graph_mask}

    for target in ('forces', 'hirshfeld_ratios', 'a0_ratios', 'c6_ratios',
                   'partial_charges', 'nn_energy', 'nlh_repulsion'):
        assert evaluation.assign_mask(target, inputs) is node_mask

    for target in ('energy', 'dipole_vec'):
        assert evaluation.assign_mask(target, inputs) is graph_mask

    with pytest.raises(ValueError, match="Evaluation not implemented for target='unknown_qty'"):
        evaluation.assign_mask('unknown_qty', inputs)


def test_calculate_metrics_supports_a0_ratios_and_c6_ratios_labels():
    node_mask = np.array([True, True, True, False])
    graph_mask = np.array([True, False])
    inputs = {
        'node_mask': node_mask,
        'graph_mask': graph_mask,
        'a0_ratios': np.array([1.0, np.nan, 2.0, 99.0]),
        'c6_ratios': np.array([0.5, 1.5, np.nan, -50.0]),
    }
    preds = {
        'a0_ratios': np.array([1.25, 10.0, 1.5, 0.0]),
        'hirshfeld_ratios': np.array([1.25, 10.0, 1.5, 0.0]),
        'c6_ratios': np.array([0.75, 1.0, 5.0, 0.0]),
    }

    # Dataset stores reference labels under 'a0_ratios' and 'c6_ratios'
    metrics = evaluation.calculate_metrics(preds, inputs, ['a0_ratios', 'c6_ratios'])
    assert metrics['a0_ratios_count'] == 2
    assert metrics['a0_ratios_abs_sum'] == pytest.approx(0.25 + 0.5)
    assert metrics['a0_ratios_sq_sum'] == pytest.approx(0.25**2 + 0.5**2)
    assert metrics['c6_ratios_count'] == 2
    assert metrics['c6_ratios_abs_sum'] == pytest.approx(0.25 + 0.5)
    assert metrics['c6_ratios_sq_sum'] == pytest.approx(0.25**2 + 0.5**2)

    # Legacy target 'hirshfeld_ratios' also matches dataset labels stored under 'a0_ratios'
    legacy_metrics = evaluation.calculate_metrics(preds, inputs, ['hirshfeld_ratios'])
    assert legacy_metrics['hirshfeld_ratios_count'] == 2
    assert legacy_metrics['hirshfeld_ratios_abs_sum'] == pytest.approx(0.25 + 0.5)
    assert legacy_metrics['hirshfeld_ratios_sq_sum'] == pytest.approx(0.25**2 + 0.5**2)


def test_target_alias_normalization_and_unknown_target_suggestions(tmp_path, monkeypatch):
    monkeypatch.setattr(so3lr_md, 'setup_jax_globals', lambda **_: None)
    monkeypatch.setattr(evaluation, 'setup_logger', lambda *_: None)

    missing = tmp_path / 'does_not_exist.xyz'
    warnings = []
    with mock.patch.object(
        evaluation.logger, 'warning', side_effect=lambda msg, *a, **k: warnings.append(msg)
    ):
        # Aliases normalize before the known-target check, so validation advances to FileNotFoundError
        with pytest.raises(FileNotFoundError, match='Data file not found'):
            evaluation.evaluate_so3lr_on(
                datafile=str(missing),
                targets='charges, hirsh_ratios',
                precision='float32',
            )
    assert any("Target alias 'charges' -> 'partial_charges'" in w for w in warnings)
    assert any("Target alias 'hirsh_ratios' -> 'hirshfeld_ratios'" in w for w in warnings)

    with pytest.raises(ValueError, match=r"Unknown --targets entries[\s\S]*did you mean:.*forces"):
        evaluation.evaluate_so3lr_on(
            datafile=str(missing),
            targets='forcess',
            precision='float32',
        )

    with pytest.raises(ValueError, match="Unknown --targets entries") as exc_info:
        evaluation.evaluate_so3lr_on(
            datafile=str(missing),
            targets='zzz_not_a_target',
            precision='float32',
        )
    assert 'did you mean' not in str(exc_info.value)


def test_missing_datafile_and_invalid_save_to_extension_fail_fast(tmp_path, monkeypatch):
    monkeypatch.setattr(so3lr_md, 'setup_jax_globals', lambda **_: None)
    monkeypatch.setattr(evaluation, 'setup_logger', lambda *_: None)
    monkeypatch.setattr(
        evaluation, 'make_so3lr',
        lambda *a, **k: (_ for _ in ()).throw(AssertionError('should not load model')),
    )

    with pytest.raises(FileNotFoundError, match='Data file not found'):
        evaluation.evaluate_so3lr_on(
            datafile=str(tmp_path / 'missing.xyz'),
            targets='energy',
            precision='float32',
        )

    datafile = tmp_path / 'input.xyz'
    write(datafile, Atoms('H2', positions=[[0, 0, 0], [0, 0, 0.74]]))
    with pytest.raises(ValueError, match=r'Output file must have suffix `.xyz` or `.extxyz`'):
        evaluation.evaluate_so3lr_on(
            datafile=str(datafile),
            save_to=str(tmp_path / 'predictions.pdb'),
            targets='energy',
            precision='float32',
        )


@pytest.mark.parametrize(
    'atoms, kspace_kwargs, match',
    [
        (
            Atoms('OH2', positions=[(0, 0, 0), (0.96, 0, 0), (-0.24, 0.93, 0)]),
            {'kspace_electrostatics': 'pme'},
            'require periodic structures',
        ),
        (
            Atoms(
                'OH2',
                positions=[(0, 0, 0), (0.96, 0, 0), (-0.24, 0.93, 0)],
                cell=[10.0, 10.0, 10.0],
                pbc=[False, False, False],
            ),
            {'kspace_dispersion': 'pme'},
            'require periodic structures',
        ),
        (
            Atoms(
                'OH2',
                positions=[(0, 0, 0), (0.96, 0, 0), (-0.24, 0.93, 0)],
                cell=[10.0, 10.0, 10.0],
                pbc=[True, True, False],
            ),
            {'kspace_electrostatics': 'pme'},
            'mixed-axis periodic boundary conditions',
        ),
    ],
)
def test_kspace_rejects_invalid_pbc_or_cell_before_loading_model(
    tmp_path, monkeypatch, atoms, kspace_kwargs, match
):
    monkeypatch.setattr(so3lr_md, 'setup_jax_globals', lambda **_: None)
    monkeypatch.setattr(evaluation, 'setup_logger', lambda *_: None)

    def _fail_make_so3lr(*args, **kwargs):
        raise AssertionError('should not load model')

    monkeypatch.setattr(evaluation, 'make_so3lr', _fail_make_so3lr)

    datafile = tmp_path / 'invalid_kspace.extxyz'
    write(datafile, atoms)

    with pytest.raises(ValueError, match=match):
        evaluation.evaluate_so3lr_on(
            datafile=str(datafile),
            lr_cutoff=5.0,
            precision='float32',
            targets='energy',
            engine='standard',
            **kspace_kwargs,
        )
