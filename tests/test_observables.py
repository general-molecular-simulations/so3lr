"""
Test extraction of different observables.

This test file validates that individual observables
(nn_energy, electrostatic_energy, dispersion_energy, partial_charges, etc.)
can be extracted from the SO3LR model and that the energy components
sum to the total energy. The same decomposition for a periodic water box is
checked in test_ase.py::test_water, alongside that box's reference values.

One molecule (dha) is enough: these are properties of the observable
plumbing, not of a particular molecule.
"""

import jax
import jraph
import numpy as np
import numpy.testing as npt
import pathlib
import pytest
from ase.build import molecule
from ase.io import read
from so3lr.mlff.calculators.ase_calculator import AseCalculatorSparse
from so3lr.mlff.data.dataloader_sparse_ase import ASE_to_jraph
from so3lr.mlff.nn.observable.observable_sparse import PartialChargesSparse
from so3lr.mlff.utils.jraph_utils import dynamically_batch_with_lr, graph_to_batch_fn
from so3lr.model_registry import resolve_model
from so3lr.prepare_dimer_xyz import add_dimer_properties, create_translated_dimer

# float64 calculators need x64 (they raise without it)
pytestmark = pytest.mark.usefixtures('x64')

# Original/legacy SO3LR model, resolved via the registry so the test is
# decoupled from the on-disk layout (the model now lives under models/so3lr).
MODEL_DIR = resolve_model('so3lr').dir


# List of available observables
OBSERVABLES = [
    'zbl_repulsion',
    'nn_energy',
    'electrostatic_energy',
    'dispersion_energy',
    'partial_charges',
    'hirshfeld_ratios',
]

# Additional observables that may be available depending on model configuration
OPTIONAL_OBSERVABLES = [
    'electrostatic_energy_kspace',
    'electrostatic_energy_undamped',
    'dispersion_energy_undamped',
]


def get_package_dir():
    """Return the package directory path."""
    return pathlib.Path(__file__).parent.parent.resolve()


@pytest.fixture
def package_dir():
    """Fixture providing the package directory path."""
    return get_package_dir()


class TestObservablesExtraction:
    """Test class for observable extraction."""

    @pytest.mark.parametrize('name', ['dha'])
    def test_energy_components_sum_to_total_molecules(self, name: str, package_dir):
        """
        Test that extracted energy components sum approximately to total energy
        for molecular systems (non-periodic), and that the per-atom observables
        from the same evaluation have their basic properties: neutral partial
        charges, non-negative Hirshfeld ratios, attractive dispersion (damped and
        undamped), undamped electrostatics of the damped sign, and one embedding
        row per atom.
        """
        atoms = read(package_dir / f'tests/test_data/{name}.xyz')

        # Create calculator with observables output
        calc = AseCalculatorSparse.create_from_workdir(
            workdir=MODEL_DIR,
            lr_cutoff=12.,
            dispersion_energy_cutoff_lr_damping=2.,
            from_file=True,
            dtype=np.float64,
            has_aux=True,
            observables=['zbl_repulsion', 'nn_energy', 'electrostatic_energy', 'dispersion_energy',
                         'dispersion_energy_undamped', 'electrostatic_energy_undamped',
                         'partial_charges', 'hirshfeld_ratios', 'x']
        )

        atoms.calc = calc
        atoms.cell = None
        atoms.pbc = False

        # Get total energy
        total_energy = atoms.get_potential_energy()

        # Access the auxiliary outputs containing energy components
        results = calc.results.get('aux', {})

        # Check that energy components were extracted
        assert 'nn_energy' in results, "nn_energy not found in observables"
        assert 'electrostatic_energy' in results, "electrostatic_energy not found in observables"
        assert 'dispersion_energy' in results, "dispersion_energy not found in observables"
        assert 'zbl_repulsion' in results, "zbl_repulsion not found in observables"

        # Get individual energy components (these are per-atom, so sum them)
        nn_energy = np.sum(results['nn_energy'])
        electrostatic_energy = np.sum(results['electrostatic_energy'])
        dispersion_energy = np.sum(results['dispersion_energy'])
        zbl_repulsion = np.sum(results['zbl_repulsion'])
        # Sum of components
        sum_components = nn_energy + electrostatic_energy + dispersion_energy + zbl_repulsion

        # The sum of components should approximate the total energy
        # Note: There might be small numerical differences due to different
        # computational paths
        print(f"\nMolecule: {name}")
        print(f"Total energy: {total_energy:.6f} eV")
        print(f"NN energy: {nn_energy:.6f} eV")
        print(f"Electrostatic energy: {electrostatic_energy:.6f} eV")
        print(f"Dispersion energy: {dispersion_energy:.6f} eV")
        print(f"ZBL repulsion energy: {zbl_repulsion:.6f} eV")
        print(f"Sum of components: {sum_components:.6f} eV")

        # Allow for some numerical tolerance
        npt.assert_allclose(
            sum_components,
            total_energy,
            rtol=1e-4,
            atol=1e-5,
            err_msg=f"Energy components don't sum to total for {name}"
        )

        # For neutral molecules, total charge should be close to 0
        npt.assert_allclose(
            np.sum(results['partial_charges']),
            0.0,
            atol=1e-5,
            err_msg=f"Partial charges don't sum to zero for neutral molecule {name}"
        )

        # Hirshfeld ratios are volume ratios: one per atom, non-negative
        hirshfeld_ratios = results['hirshfeld_ratios']
        assert hirshfeld_ratios.shape[0] == len(atoms), \
            f"Expected {len(atoms)} Hirshfeld ratios, got {hirshfeld_ratios.shape[0]}"
        assert np.all(hirshfeld_ratios >= 0), "Hirshfeld ratios should be non-negative"

        # Dispersion is attractive, damped or not
        dispersion_energy_undamped = np.sum(results['dispersion_energy_undamped'])
        assert dispersion_energy <= 0, \
            f"Dispersion energy should be negative (attractive), got {dispersion_energy}"
        assert dispersion_energy_undamped <= 0, \
            f"Undamped dispersion energy should be negative (attractive), got {dispersion_energy_undamped}"

        # Damping changes the magnitude of the electrostatic energy, not its sign
        electrostatic_energy_undamped = np.sum(results['electrostatic_energy_undamped'])
        assert np.sign(electrostatic_energy) == np.sign(electrostatic_energy_undamped) or \
               np.isclose(electrostatic_energy, 0, atol=1e-10), \
            "Damped and undamped electrostatic energies should have the same sign"

        # Atom embeddings: one feature row per atom
        x = results['x']
        assert x.ndim == 2, f"Expected 2D embeddings, got shape {x.shape}"
        assert x.shape[0] == len(atoms), (
            f"Expected {len(atoms)} atom embeddings, got {x.shape[0]}"
        )
        assert x.shape[1] > 0, "Feature dimension must be non-zero"


class TestConsistencyBetweenCalculators:
    """Test consistency between different calculator configurations."""

    @pytest.mark.parametrize('name', ['dha'])
    def test_energy_and_forces_same_with_and_without_observables(self, name: str, package_dir):
        """
        Test that requesting observables, the atom embeddings 'x' included, changes
        neither the total energy nor the forces.
        """
        atoms = read(package_dir / f'tests/test_data/{name}.xyz')

        # Calculator without observables
        calc_no_obs = AseCalculatorSparse.create_from_workdir(
            workdir=MODEL_DIR,
            lr_cutoff=12.,
            dispersion_energy_cutoff_lr_damping=2.,
            from_file=True,
            dtype=np.float64
        )

        # Calculator with observables
        calc_with_obs = AseCalculatorSparse.create_from_workdir(
            workdir=MODEL_DIR,
            lr_cutoff=12.,
            dispersion_energy_cutoff_lr_damping=2.,
            from_file=True,
            dtype=np.float64,
            has_aux=True,
            observables=['nn_energy', 'electrostatic_energy', 'dispersion_energy', 'x']
        )

        atoms_no_obs = atoms.copy()
        atoms_no_obs.calc = calc_no_obs
        atoms_no_obs.cell = None
        atoms_no_obs.pbc = False

        atoms_with_obs = atoms.copy()
        atoms_with_obs.calc = calc_with_obs
        atoms_with_obs.cell = None
        atoms_with_obs.pbc = False

        energy_no_obs = atoms_no_obs.get_potential_energy()
        energy_with_obs = atoms_with_obs.get_potential_energy()
        forces_no_obs = atoms_no_obs.get_forces()
        forces_with_obs = atoms_with_obs.get_forces()

        print(f"\nMolecule: {name}")
        print(f"Energy without observables: {energy_no_obs:.6f} eV")
        print(f"Energy with observables: {energy_with_obs:.6f} eV")
        print(f"Max force difference: {np.max(np.abs(forces_no_obs - forces_with_obs)):.2e}")

        npt.assert_allclose(
            energy_no_obs,
            energy_with_obs,
            rtol=1e-10,
            err_msg=f"Energy differs with observables extraction for {name}"
        )

        npt.assert_allclose(
            forces_no_obs,
            forces_with_obs,
            atol=1e-8,
            err_msg=f"Forces differ with observables extraction for {name}"
        )


# --- Per-residue charge conservation (residue_charge / residue_segments) ---------

def _residue_charges(inputs, **module_kwargs):
    """PartialChargesSparse charges for random features; inputs as the model receives them."""
    n = len(inputs['atomic_numbers'])
    inp = dict(inputs, x=np.random.default_rng(0).normal(size=(n, 8)))
    mod = PartialChargesSparse(prop_keys={}, output_is_zero_at_init=False, **module_kwargs)
    return np.asarray(mod.apply(mod.init(jax.random.PRNGKey(0), inp), inp)['partial_charges'])


@pytest.mark.parametrize('segments, residue_charge, total_charge, override, expected', [
    pytest.param([0, 0, 0, 1, 1, 1, 1], [1., -1.], 0., None, [1., -1.], id='two-residues'),
    pytest.param([0, 0, 2, 2, 2, 1, 1], [1., -1., 1.], 1., None, [1., -1., 1.], id='three-residues'),
    # residue charges take precedence over a total-charge override
    pytest.param([0] * 7, [1., 0.], 1., -2., [1., 0.], id='override-does-not-apply'),
])
def test_residue_charges_single_structure(segments, residue_charge, total_charge, override, expected):
    """The unbatched path (PotentialSparse, base_calculator): one structure, (R,) residue charges."""
    n = len(segments)
    q = _residue_charges(dict(
        atomic_numbers=np.full(n, 6),
        batch_segments=np.zeros(n, np.int32), node_mask=np.ones(n, bool),
        graph_mask=np.array([True]), total_charge=np.array([total_charge]),
        residue_segments=np.array(segments), residue_charge=np.array(residue_charge)),
        total_charge_override=override)
    npt.assert_allclose(np.bincount(segments, weights=q, minlength=len(expected)), expected, atol=1e-5)


def test_residue_segments_follow_the_selections():
    """Monomer A need not come first in the file."""
    d = molecule('NH3') + molecule('H2O')          # atoms 1-4: NH3 (monomer B), 5-7: H2O (A)
    d.info.update(structure_type='dimer_translated', charge=1, charge_a=0, charge_b=1,
                  selection_a='5-7', selection_b='1-4')
    graph, _ = ASE_to_jraph(d, cutoff=5.0, calculate_neighbors_lr=False)
    npt.assert_array_equal(graph.nodes['residue_segments'], [1, 1, 1, 1, 0, 0, 0])
    npt.assert_array_equal(graph.globals['residue_charge'], [[0, 1]])


def test_residue_charges_batched_through_the_loader():
    """A prepare_dimer_xyz file (each dimer, then its translated copy) through ASE_to_jraph,
    jraph batching with padding graphs and graph_to_batch_fn: a dimer keeps its total charge, each
    monomer of a translated dimer its own, and the batch still unbatches (as so3lr eval does)."""
    structures, groups, targets = [], [], []
    for a, b, qa, qb in [('H2O', 'NH3', 0, 1), ('CH4', 'H2O', -1, 0)]:
        d = molecule(a) + molecule(b)
        ia, ib = list(range(len(molecule(a)))), list(range(len(molecule(a)), len(d)))
        d.positions[ib] += [3.0, 0.0, 0.0]
        structures += [add_dimer_properties(d.copy(), ia, ib, qa, qb, 'dimer_original'),
                       add_dimer_properties(create_translated_dimer(d, ia, ib, 4.0), ia, ib, qa, qb,
                                            'dimer_translated')]
        groups += [len(d), len(ia), len(ib)]
        targets += [qa + qb, qa, qb]

    items = [ASE_to_jraph(s, cutoff=5.0, calculate_neighbors_lr=False) for s in structures]
    graph, lr = next(dynamically_batch_with_lr(iter(items), n_node=40, n_edge=1000, n_graph=6, n_pairs=0))
    q = _residue_charges(graph_to_batch_fn(graph, lr))
    group_ids = np.repeat(np.arange(len(groups)), groups)
    npt.assert_allclose(np.bincount(group_ids, weights=q[:len(group_ids)]), targets, atol=1e-5)
    assert len(jraph.unbatch_np(graph)) == 6      # 4 structures + 2 padding graphs


def test_energy_sparse_gates_dispersion_kspace_when_disabled():
    """init_so3krates_sparse leaves dispersion k-space disabled by default, and
    EnergySparse does not double-count dispersion when k_smearing_disp is supplied."""
    import jax.numpy as jnp
    from so3lr.mlff.nn.representation.so3krates_sparse import init_so3krates_sparse
    from so3lr.mlff.utils.kspace_utils import setup_kspace_grid

    net = init_so3krates_sparse(
        num_layers=1,
        num_features=16,
        num_heads=2,
        num_features_head=8,
        num_radial_basis_fn=8,
        degrees=[1],
        cutoff=4.5,
        cutoff_lr=10.0,
        dispersion_energy_bool=True,
        dispersion_energy_cutoff_lr_damping=2.0,
    )
    assert net.observables[0].dispersion_energy.do_dispersion_kspace is False

    water = molecule('H2O')
    cell = jnp.eye(3, dtype=jnp.float64) * 20.0
    pos = jnp.asarray(water.positions, dtype=jnp.float64)
    idx_i = jnp.array([0, 0, 1, 1, 2, 2], dtype=jnp.int32)
    idx_j = jnp.array([1, 2, 0, 2, 0, 1], dtype=jnp.int32)
    base_inputs = dict(
        positions=pos,
        atomic_numbers=jnp.asarray(water.numbers, dtype=jnp.int32),
        idx_i=idx_i,
        idx_j=idx_j,
        idx_i_lr=idx_i,
        idx_j_lr=idx_j,
        cell=cell,
        cell_offset=jnp.zeros((len(idx_i), 3), dtype=jnp.float64),
        cell_offset_lr=jnp.zeros((len(idx_i), 3), dtype=jnp.float64),
        batch_segments=jnp.zeros(3, dtype=jnp.int32),
        node_mask=jnp.ones(3, dtype=jnp.bool_),
        graph_mask=jnp.ones(1, dtype=jnp.bool_),
        total_charge=jnp.zeros(1, dtype=jnp.float64),
        num_unpaired_electrons=jnp.zeros(1, dtype=jnp.float64),
        theory_mask=jnp.eye(16, dtype=jnp.float64)[5].reshape(1, -1),
    )

    params = net.init(jax.random.PRNGKey(0), base_inputs)
    e_without = net.apply(params, base_inputs)['energy']

    k_grid_disp, k_smearing_disp = setup_kspace_grid('pme', 2.0, 2.0, cell)
    e_with = net.apply(
        params,
        dict(base_inputs, k_grid_disp=k_grid_disp, k_smearing_disp=k_smearing_disp),
    )['energy']
    npt.assert_allclose(np.asarray(e_with), np.asarray(e_without), rtol=0.0, atol=1e-12)


def test_partial_charges_and_kspace_respect_node_and_graph_masks():
    """PartialChargesSparse counts only unmasked nodes, zeros padded nodes, and gates
    total_charge_override on graph_mask; ElectrostaticEnergyKspace zeros masked charges."""
    import jax.numpy as jnp
    from so3lr.mlff.nn.observable.observable_sparse import ElectrostaticEnergyKspace
    from so3lr.mlff.utils.kspace_utils import setup_kspace_grid

    mod = PartialChargesSparse(prop_keys=None, output_is_zero_at_init=False, regression_dim=8)
    inputs_same_graph = dict(
        x=jnp.ones((4, 8), dtype=jnp.float64),
        atomic_numbers=jnp.array([8, 1, 1, 1], dtype=jnp.int32),
        batch_segments=jnp.array([0, 0, 0, 0], dtype=jnp.int32),
        node_mask=jnp.array([True, True, True, False]),
        graph_mask=jnp.array([True]),
        total_charge=jnp.array([1.0], dtype=jnp.float64),
    )
    params = mod.init(jax.random.PRNGKey(0), inputs_same_graph)
    q = mod.apply(params, inputs_same_graph)['partial_charges']
    assert float(q[3]) == 0.0
    assert float(jnp.sum(q[:3])) == pytest.approx(1.0, abs=1e-12)

    mod_override = PartialChargesSparse(
        prop_keys=None, output_is_zero_at_init=False, regression_dim=8, total_charge_override=2.0,
    )
    inputs_padded_graph = dict(
        x=jnp.ones((4, 8), dtype=jnp.float64),
        atomic_numbers=jnp.array([8, 1, 1, 1], dtype=jnp.int32),
        batch_segments=jnp.array([0, 0, 0, 1], dtype=jnp.int32),
        node_mask=jnp.array([True, True, True, False]),
        graph_mask=jnp.array([True, False]),
        total_charge=jnp.array([0.0, 0.0], dtype=jnp.float64),
    )
    params_ov = mod_override.init(jax.random.PRNGKey(1), inputs_padded_graph)
    q_ov = mod_override.apply(params_ov, inputs_padded_graph)['partial_charges']
    assert float(q_ov[3]) == 0.0
    assert float(jnp.sum(q_ov[:3])) == pytest.approx(2.0, abs=1e-12)

    cell = jnp.eye(3, dtype=jnp.float64) * 15.0
    k_grid, k_smearing = setup_kspace_grid('pme', 2.0, 1.5, cell)
    kspace_mod = ElectrostaticEnergyKspace(prop_keys=None, partial_charges=None, kspace_method='pme')
    pos = jnp.array([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [5.0, 5.0, 5.0]], dtype=jnp.float64)
    node_mask = jnp.array([True, True, True, False])
    in_clean = dict(
        positions=pos, cell=cell, k_grid=k_grid, k_smearing=k_smearing,
        node_mask=node_mask, partial_charges=jnp.array([0.5, -0.25, -0.25, 0.0], dtype=jnp.float64),
    )
    in_dirty = dict(in_clean, partial_charges=jnp.array([0.5, -0.25, -0.25, 9.9], dtype=jnp.float64))
    k_params = kspace_mod.init(jax.random.PRNGKey(2), in_clean)
    e_clean = kspace_mod.apply(k_params, in_clean)['electrostatic_energy_kspace']
    e_dirty = kspace_mod.apply(k_params, in_dirty)['electrostatic_energy_kspace']
    npt.assert_allclose(np.asarray(e_dirty), np.asarray(e_clean), rtol=0.0, atol=1e-12)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
