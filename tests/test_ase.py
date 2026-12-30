import copy
import functools
import jax
import numpy as np
import numpy.testing as npt
import pathlib
import pytest
from ase.io import read
from so3lr.mlff.calculators.ase_calculator import AseCalculatorSparse
from so3lr.model_registry import resolve_model

from model_references import TOLERANCES, V2_MODELS, reference_path

# float64 calculators need x64 (they raise without it)
pytestmark = pytest.mark.usefixtures('x64')

# Original/legacy SO3LR model, resolved via the registry so the test is
# decoupled from the on-disk layout (the model now lives under models/so3lr).
MODEL_DIR = resolve_model('so3lr').dir


@functools.cache
def _cached_calc(model: str, lr_cutoff: float = 12.0, calculate_stress: bool = False):
    from so3lr import So3lrCalculator
    return So3lrCalculator(
        model=model,
        lr_cutoff=lr_cutoff,
        dtype=np.float64,
        calculate_stress=calculate_stress,
    )


def _get_calc(model: str, lr_cutoff: float = 12.0, calculate_stress: bool = False):
    calc = _cached_calc(model, lr_cutoff, calculate_stress)
    calc.reset()
    return calc


def test_bounding_cell_does_not_change_free_molecule():
    """A pbc=False molecule with a tight bounding cell is still free."""
    package_dir = pathlib.Path(__file__).parent.parent.resolve()
    atoms = read(package_dir / 'tests/test_data/dha.xyz')
    atoms.cell = None
    atoms.pbc = False
    atoms.calc = _get_calc('so3lr')
    energy, forces = atoms.get_potential_energy(), atoms.get_forces()

    boxed = atoms.copy()
    boxed.center(vacuum=1.0)
    boxed.pbc = False
    boxed.calc = atoms.calc

    # The minimum-image error this guards against is ~1e-2 eV and ~1e-2 eV/A.
    npt.assert_allclose(boxed.get_potential_energy(), energy, atol=1e-4)
    npt.assert_allclose(boxed.get_forces(), forces, atol=1e-3)


def test_water():
    """Periodic water box against saved references, and its energy decomposition.

    The components are read from the same evaluation (requesting observables
    does not change the energy, see test_observables.py), so the 1536-atom box
    is evaluated once for both checks.
    """
    package_dir = pathlib.Path(__file__).parent.parent.resolve()

    target_predictions = np.load(package_dir / f'tests/test_data/water_ase.npz')

    atoms = read(
        package_dir / f'tests/test_data/water_64.xyz'
    ) * [2, 2, 2]

    calc = AseCalculatorSparse.create_from_workdir(
        workdir=MODEL_DIR,
        lr_cutoff=12.,
        dispersion_energy_cutoff_lr_damping=2.,
        from_file=True,
        dtype=np.float64,
        has_aux=True,
        observables=['zbl_repulsion', 'nn_energy', 'electrostatic_energy', 'dispersion_energy']
    )

    atoms.calc = calc

    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()

    # The reference is float64.
    npt.assert_allclose(
        target_predictions['energy'],
        energy,
        rtol=5e-6,
    )

    npt.assert_allclose(
        target_predictions['forces'],
        forces,
        atol=5e-4
    )

    with npt.assert_raises(AssertionError):
        npt.assert_allclose(target_predictions['energy'], np.zeros_like(energy))

    with npt.assert_raises(AssertionError):
        npt.assert_allclose(target_predictions['forces'], np.zeros_like(forces))

    # The energy components sum to the total for the periodic box too.
    results = calc.results['aux']
    sum_components = sum(
        np.sum(results[key])
        for key in ('nn_energy', 'electrostatic_energy', 'dispersion_energy', 'zbl_repulsion')
    )
    npt.assert_allclose(
        sum_components,
        energy,
        rtol=1e-4,
        atol=1e-5,
        err_msg="Energy components don't sum to total for water box"
    )


@pytest.mark.parametrize('name', ['dha'])
def test_so3lr_ase_calculator(name: str):
    package_dir = pathlib.Path(__file__).parent.parent.resolve()

    target_predictions = np.load(package_dir / f'tests/test_data/{name}_ase.npz')

    atoms = read(package_dir / f'tests/test_data/{name}.xyz')

    # Reference predictions were generated with the legacy (v1) model, so pin to
    # it explicitly; the no-arg default is so3lr-tauri-m-2606 (see
    # tests/test_model_registry.py::test_defaults).
    calc = _get_calc("so3lr")

    atoms.calc = calc

    # for ASE we remove the cell
    atoms.cell = None
    atoms.pbc = False

    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()

    npt.assert_allclose(
        target_predictions['energy'],
        energy,
        atol=2e-5,
        rtol=1e-6
    )

    npt.assert_allclose(
        target_predictions['forces'],
        forces,
        atol=1e-4
    )

    with npt.assert_raises(AssertionError):
        npt.assert_allclose(
            target_predictions['energy'],
            np.zeros_like(energy)
        )

    with npt.assert_raises(AssertionError):
        npt.assert_allclose(
            target_predictions['forces'],
            np.zeros_like(forces)
        )


@pytest.mark.parametrize('calculate_stress', [True, False])
def test_so3lr_ase_calculator_stress(calculate_stress: bool):
    """Stress only when asked for. A contract test using a small periodic water cell
    with minimum-image cutoff (stress values are checked against finite differences in
    test_ase_small_cell.py)."""
    package_dir = pathlib.Path(__file__).parent.parent.resolve()

    atoms = read(
        package_dir / 'tests/test_data/water_64.xyz'
    )[:24].copy()

    calc = _get_calc(
        model="so3lr-tauri-s-2606",
        lr_cutoff=6.0,
        calculate_stress=calculate_stress,
    )

    atoms.calc = calc

    if calculate_stress is True:
        stress = atoms.get_stress()

        # Stress is in Voigt notation.
        npt.assert_equal(
            actual=stress.shape,
            desired=(6, )
        )
    else:
        with npt.assert_raises(NotImplementedError):
            atoms.get_stress()


def test_so3lr_s_water():
    """Regression check for so3lr-tauri-s-2602 on a periodic water box.

    Pins the exact release the saved references were generated from -- a
    floating alias here would break whenever a new release is registered.
    """
    from so3lr import So3lrCalculator

    package_dir = pathlib.Path(__file__).parent.parent.resolve()

    target_predictions = np.load(package_dir / f'tests/test_data/water_so3lr_s_ase.npz')

    atoms = read(
        package_dir / f'tests/test_data/water_64.xyz'
    ) * [2, 2, 2]

    calc = So3lrCalculator(
        model="so3lr-tauri-s-2602",
        dtype=np.float64
    )

    atoms.calc = calc

    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()

    npt.assert_allclose(
        target_predictions['energy'],
        energy,
        rtol=1e-6,
    )

    npt.assert_allclose(
        target_predictions['forces'],
        forces,
        atol=5e-4
    )

    with npt.assert_raises(AssertionError):
        npt.assert_allclose(target_predictions['energy'], np.zeros_like(energy))

    with npt.assert_raises(AssertionError):
        npt.assert_allclose(target_predictions['forces'], np.zeros_like(forces))


def test_shipped_default_has_a_reference():
    """Changing DEFAULT_MODEL must come with a saved reference for the new default."""
    from so3lr.model_registry import DEFAULT_MODEL
    assert DEFAULT_MODEL in V2_MODELS


@pytest.mark.parametrize('model', V2_MODELS)
def test_v2_ase_calculator(model: str):
    """Regression check for bundled v2 models against saved references
    (tests/model_references.py); the tight bounds hold in float64 only."""
    from so3lr import So3lrCalculator

    package_dir = pathlib.Path(__file__).parent.parent.resolve()
    target = np.load(reference_path(model))

    atoms = read(package_dir / 'tests/test_data/dha.xyz')
    atoms.cell = None
    atoms.pbc = False
    # Energy, forces and c6_ratios from one evaluation (requesting observables
    # does not change energy or forces, see test_observables.py).
    atoms.calc = So3lrCalculator(model=model, dtype=np.float64, has_aux=True,
                                 observables=['c6_ratios'])
    energy = atoms.get_potential_energy()
    forces = atoms.get_forces()
    c6_ratios = np.asarray(atoms.calc.results['aux']['c6_ratios'])

    for key, value in (('energy', energy), ('forces', forces), ('c6_ratios', c6_ratios)):
        npt.assert_allclose(value, target[key], rtol=0, atol=TOLERANCES[key],
                            err_msg=f'{model} {key}')
    # The references are not degenerate.
    assert abs(target['energy']) > 1.0 and np.abs(target['forces']).max() > 0.1
    assert np.abs(target['c6_ratios']).max() > 0.1


def test_calculate_hessian_is_forwarded_by_make_ase_calculator():
    """make_ase_calculator accepted calculate_hessian but never forwarded it, so
    the public So3lrCalculator(calculate_hessian=True) silently produced no
    hessian. The existing hessian tests call AseCalculatorSparse.create_from_workdir
    directly, which is why this path was never covered.
    """
    from ase import Atoms
    from so3lr.ase_utils import make_ase_calculator

    water = Atoms('OHH',
                  positions=[[0., 0., 0.], [0.96, 0., 0.], [-0.24, 0.93, 0.]],
                  pbc=False)
    water.calc = make_ase_calculator(model='so3lr-tauri-s-2606', calculate_hessian=True, dtype=np.float64)
    _ = water.get_potential_energy()

    assert 'hessian' in water.calc.results, (
        'calculate_hessian=True produced no hessian'
    )
    assert water.calc.results['hessian'].shape == (3, 3, 3, 3)


def test_ase_calculator_metadata_cache_invalidation_spin_and_free_energy(caplog):
    """So3lrCalculator invalidates its cache on atoms.info metadata changes, reads
    OMol25 spin as 2S+1 while ignoring invalid spin<=0 / multiplicity<=0 instead of
    passing negative unpaired counts, handles charge=None, and populates free_energy."""
    import logging
    from ase.build import molecule

    calc = _get_calc('so3lr-tauri-s-2606')

    o2 = molecule('O2')
    o2.calc = calc
    o2.info = {'charge': 0, 'multiplicity': 1}
    e_singlet = o2.get_potential_energy()
    assert o2.get_potential_energy(force_consistent=True) == pytest.approx(e_singlet, rel=1e-12, abs=1e-12)

    # Mutating charge/multiplicity in place at fixed geometry invalidates the cache.
    o2.info['charge'] = 1
    o2.info['multiplicity'] = 2
    e_cation = o2.get_potential_energy()
    assert abs(e_cation - e_singlet) > 1.0

    # OMol25 spin=3 matches multiplicity=3 and logs the convention note.
    o2.info = {'charge': 0, 'multiplicity': 3}
    e_triplet_mult = o2.get_potential_energy()
    assert abs(e_triplet_mult - e_singlet) > 0.05
    with caplog.at_level(logging.INFO, logger='SO3LR'):
        o2.info = {'charge': 0, 'spin': 3}
        e_triplet_spin = o2.get_potential_energy()
    assert e_triplet_spin == pytest.approx(e_triplet_mult, rel=1e-12, abs=1e-12)
    assert 'spin=3 in the file is read as 2S+1' in caplog.text

    # spin=0 and multiplicity=0 must not produce -1 unpaired electrons; they fall back to singlet.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger='SO3LR'):
        o2.info = {'charge': 0, 'spin': 0}
        e_spin_zero = o2.get_potential_energy()
        o2.info = {'charge': 0, 'multiplicity': 0}
        e_mult_zero = o2.get_potential_energy()
    assert e_spin_zero == pytest.approx(e_singlet, rel=1e-12, abs=1e-12)
    assert e_mult_zero == pytest.approx(e_singlet, rel=1e-12, abs=1e-12)
    assert 'read as 2S+1' not in caplog.text

    # charge=None defaults to neutral without crashing.
    o2.info = {'charge': None, 'spin': 1}
    assert o2.get_potential_energy() == pytest.approx(e_singlet, rel=1e-12, abs=1e-12)

    # Array-valued k_grid/k_smearing in atoms.info compare cleanly in check_state.
    a = o2.copy()
    a.info = {'k_grid': np.zeros((4, 4, 4)), 'k_smearing': np.array([2.0])}
    b = o2.copy()
    b.info = {'k_grid': np.ones((4, 4, 4)), 'k_smearing': np.array([2.0])}
    calc.atoms = a
    changes = calc.check_state(b)
    assert 'k_grid' in changes
    assert 'k_smearing' not in changes


def test_ase_calculator_reused_across_varying_atom_counts():
    """Reusing one calculator across structures with different atom counts reallocates
    its neighbour list cleanly instead of failing with a shape mismatch."""
    from ase.build import molecule

    calc = _get_calc('so3lr-tauri-s-2606')
    h2o = molecule('H2O')
    ch4 = molecule('CH4')

    h2o.calc = calc
    e_h2o_first = h2o.get_potential_energy()
    ch4.calc = calc
    e_ch4 = ch4.get_potential_energy()
    h2o.calc = calc
    e_h2o_second = h2o.get_potential_energy()

    assert np.isfinite(e_ch4)
    assert e_h2o_second == pytest.approx(e_h2o_first, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize('neighbor_backend', ['glp', 'exact'])
def test_float32_products_are_full_float32(neighbor_backend):
    """Outside this test session JAX may run float32 products in TF32 on GPU, which put periodic
    distances off by up to 0.03 A. On CPU the forces cannot show it, so the precision the model
    ran under is checked too."""
    from so3lr import So3lrCalculator
    atoms = read(pathlib.Path(__file__).parent / 'test_data' / 'water_64.xyz')
    kwargs = dict(model='so3lr-tauri-s-2606', lr_cutoff=6.0, neighbor_backend=neighbor_backend)
    reference = atoms.copy()
    reference.calc = So3lrCalculator(precision='mixed', **kwargs)

    calc = So3lrCalculator(precision='float32', **kwargs)
    ran_under, calculate_fn = [], calc.calculate_fn

    def recorded(system, neighbors):
        ran_under.append(jax.config.jax_default_matmul_precision)
        return calculate_fn(system, neighbors)
    calc.calculate_fn = recorded
    atoms.calc = calc
    with jax.default_matmul_precision(None):      # JAX's own default, not conftest's 'highest'
        forces = atoms.get_forces()
    assert ran_under == ['highest']
    npt.assert_allclose(forces, reference.get_forces(), rtol=0, atol=2e-3)


def test_ase_calculator_reused_across_structures_matches_a_fresh_one():
    """Nothing kept between calls (neighbour lists, the k-space grid) leaks into the next
    structure: free space, boxes with their own meshes, a skewed cell, another charge and spin."""
    from ase import Atoms
    from ase.build import molecule
    from so3lr import So3lrCalculator

    unused = So3lrCalculator(model='so3lr-tauri-s-2606', precision='float64', lr_cutoff=4.6,
                             kspace_electrostatics='pme', kspace_smearing=1.5, kspace_spacing=1.5)
    free = molecule('CH3OH')
    ion = free.copy()
    ion.info.update(charge=1, multiplicity=2)
    boxes = []
    for cell in (np.eye(3) * 12.0, np.eye(3) * 30.0, [[12.0, 0, 0], [3.0, 12.0, 0], [0, 2.0, 13.0]]):
        box = free.copy()
        box.set_cell(cell)
        box.set_pbc(True)
        boxes.append(box)
    override = boxes[0].copy()
    override.info.update(k_grid=np.ones((24, 24, 24)), k_smearing=np.array([1.5]))
    pair = boxes[0] + Atoms('He', positions=[[6.0, 6.0, 6.0]])

    def results(atoms, calc):
        atoms = atoms.copy()
        atoms.calc = calc
        return atoms.get_potential_energy(), atoms.get_forces()

    structures = [free, boxes[0], boxes[1], ion, boxes[2], override, pair]
    fresh = [results(atoms, copy.copy(unused)) for atoms in structures]
    reused = copy.copy(unused)
    for i in (0, 1, 2, 3, 4, 5, 6, 1, 0):
        e, f = results(structures[i], reused)
        e_fresh, f_fresh = fresh[i]
        assert e == pytest.approx(e_fresh, rel=1e-12, abs=1e-10)
        npt.assert_allclose(f, f_fresh, rtol=0, atol=1e-9)


@pytest.mark.parametrize('n_bad', [1, 3])
def test_positions_that_are_not_finite_raise(n_bad):
    """Such atoms were left out of the energy without a word, and the next structure of the same
    size got their incomplete neighbour list. The search for the exact list in such a cell never ended."""
    from ase.build import molecule
    from so3lr import So3lrCalculator
    water = molecule('H2O')
    bad = water.copy()
    bad.positions[:n_bad] = np.nan
    box = water.copy()
    box.set_cell([30.0, 30.0, np.nan])
    box.pbc = True
    # 'glp' refuses such a cell without the check too, instead of hanging
    calc = So3lrCalculator(model='so3lr-tauri-s-2606', dtype=np.float64, neighbor_backend='glp')
    bad.calc = box.calc = water.calc = calc
    with pytest.raises(ValueError, match=f'{n_bad} of 3 atoms have positions that are not finite'):
        bad.get_potential_energy()
    with pytest.raises(ValueError, match='the cell is not finite'):
        box.get_potential_energy()
    energy = water.get_potential_energy()
    water.calc = _get_calc('so3lr-tauri-s-2606')
    npt.assert_allclose(energy, water.get_potential_energy(), rtol=1e-10)


def test_changed_kspace_settings_are_used():
    """In an unchanged cell, for which the grid and the smearing are kept."""
    from so3lr import So3lrCalculator
    atoms = read(pathlib.Path(__file__).parent / 'test_data' / 'water_64.xyz')
    calc = So3lrCalculator(model='so3lr-tauri-s-2606', precision='float64', lr_cutoff=4.6,
                           kspace_electrostatics='pme', kspace_smearing=1.5, kspace_spacing=1.5)
    cell = np.array(atoms.get_cell()).T
    before = calc._k_grid(cell)
    assert calc._k_grid(cell) is before
    calc.kspace_smearing, calc.kspace_spacing = 1.0, 0.7
    after = calc._k_grid(cell)
    assert after['k_smearing'].tolist() == [1.0]
    assert after['k_grid'].shape > before['k_grid'].shape


def test_ase_calculator_rejects_stress_on_non_periodic_atoms():
    """Requesting calculate_stress=True on a non-periodic structure raises ValueError."""
    from ase.build import molecule

    atoms = molecule('H2O')
    atoms.set_pbc(False)
    atoms.calc = _get_calc('so3lr-tauri-s-2606', lr_cutoff=6.0, calculate_stress=True)
    with pytest.raises(ValueError, match='non-periodic'):
        atoms.get_potential_energy()


def test_ase_calculator_zero_sum_periodic_cell():
    """A valid periodic cell whose entries sum to zero keeps system.cell populated."""
    from ase.build import molecule
    from so3lr import So3lrCalculator

    cell = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [-15.0, -15.0, 10.0]])
    assert np.isclose(cell.sum(), 0.0)
    assert np.isclose(abs(np.linalg.det(cell)), 1000.0)

    atoms = molecule('H2O')
    atoms.set_cell(cell)
    atoms.set_pbc(True)
    atoms.calc = So3lrCalculator(model='so3lr-tauri-s-2606', precision='float64', lr_cutoff=10.0)
    assert np.isfinite(atoms.get_potential_energy())
    assert np.all(np.isfinite(atoms.get_forces()))
