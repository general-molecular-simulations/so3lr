import json
import pickle
from types import SimpleNamespace

import jax.numpy as jnp
import jraph
import numpy as np
import pytest
from ase import Atoms

try:
    from jax.experimental import enable_x64 as _enable_x64
except ImportError:
    from jax import enable_x64 as _enable_x64

from so3lr.mlff.calculators import exact_neighbors
from so3lr.mlff.calculators.ase_calculator import AseCalculatorSparse, matrix_to_voigt
from so3lr.mlff.calculators.potential import build_long_range_kwargs, load_model_from_workdir
from so3lr.mlff.data.dataloader_sparse_ase import ASE_to_jraph
from so3lr.mlff.data.dataloader_sparse_npz import entry_to_jraph
from so3lr.mlff.utils.jraph_utils import graph_to_batch_fn
from so3lr.mlff.utils.kspace_utils import kspace_grid_shape, setup_kspace_grid
from so3lr.model_config import is_legacy_model
from so3lr.model_registry import DEFAULT_MODEL, display_name, model_aliases
from so3lr.pbc import (
    box_to_diag,
    cell_heights,
    is_fully_periodic,
    lattice_rows,
    minimum_image_problem,
)


@pytest.mark.parametrize(
    ("pbc", "expected"),
    [
        ([False, False, False], False),
        ([True, True, True], True),
        (np.zeros((1, 3), dtype=bool), False),
        (np.ones((1, 3), dtype=bool), True),
    ],
)
def test_is_fully_periodic_accepts_supported_modes(pbc, expected):
    assert is_fully_periodic(pbc, context="test structure") is expected


@pytest.mark.parametrize("pbc", [[True, False, False], [True, True, False]])
def test_is_fully_periodic_rejects_mixed_axes(pbc):
    with pytest.raises(ValueError, match="mixed-axis"):
        is_fully_periodic(pbc, context="test structure")


def test_is_fully_periodic_rejects_malformed_flags():
    with pytest.raises(ValueError, match="three PBC flags"):
        is_fully_periodic([True, False], context="test structure")


def test_ase_loader_preserves_axis_specific_pbc():
    atoms = Atoms(
        "H2",
        positions=[[0.0, 0.0, 0.0], [0.75, 0.0, 0.0]],
        cell=np.diag([6.0, 7.0, 8.0]),
        pbc=[True, False, True],
    )
    graph, _ = ASE_to_jraph(atoms, cutoff=2.0, calculate_neighbors_lr=False)

    np.testing.assert_array_equal(graph.globals["pbc"], [[True, False, True]])


def test_npz_loader_records_pbc_flags():
    entry = {
        "atomic_numbers": [1, 1],
        "positions": np.array([[0.0, 0.0, 0.0], [0.75, 0.0, 0.0]]),
        "cell": np.diag([6.0, 7.0, 8.0]),
        "pbc": [True, False, True],
        "energy": np.array(0.0),
    }
    graph = entry_to_jraph(entry, cutoff=2.0)
    graph = graph[0] if isinstance(graph, tuple) else graph

    np.testing.assert_array_equal(graph.globals["pbc"], [[True, False, True]])


def test_batch_conversion_preserves_pbc_metadata():
    graph = jraph.GraphsTuple(
        nodes={
            "positions": jnp.zeros((1, 3)),
            "atomic_numbers": jnp.ones((1,), dtype=jnp.int32),
            "forces": jnp.zeros((1, 3)),
            "hirshfeld_ratios": jnp.ones((1,)),
            "c6_ratios": jnp.ones((1,)),
        },
        edges={"cell_offset": jnp.zeros((0, 3), dtype=jnp.int32)},
        senders=jnp.zeros((0,), dtype=jnp.int32),
        receivers=jnp.zeros((0,), dtype=jnp.int32),
        globals={
            "energy": jnp.zeros((1,)),
            "stress": jnp.zeros((1, 6)),
            "dipole_vec": jnp.zeros((1, 3)),
            "total_charge": jnp.zeros((1,)),
            "num_unpaired_electrons": jnp.zeros((1,)),
            "theory_level": jnp.zeros((1,), dtype=jnp.int32),
            "theory_mask": jnp.zeros((1, 16)),
            "cell": jnp.eye(3).reshape(1, 3, 3),
            "pbc": jnp.array([[True, True, True]]),
        },
        n_node=jnp.array([1]),
        n_edge=jnp.array([0]),
    )
    graph = jraph.pad_with_graphs(graph, n_node=2, n_edge=1, n_graph=2)
    lr_batch = {
        "idx_i_lr": jnp.zeros((0,), dtype=jnp.int32),
        "idx_j_lr": jnp.zeros((0,), dtype=jnp.int32),
        "cell_offsets_lr": jnp.zeros((0, 3), dtype=jnp.int32),
    }

    batch = graph_to_batch_fn(graph, lr_batch)

    np.testing.assert_array_equal(batch["pbc"][0], [True, True, True])


@pytest.mark.parametrize(
    "cell",
    [
        np.zeros((3, 3)),
        np.diag([30.0, 30.0, 0.0]),
        np.array([[30.0, 0.0, 0.0], [0.0, 30.0, 0.0], [30.0, 30.0, 0.0]]),
        np.diag([np.nan, 30.0, 30.0]),
        np.diag([np.inf, 30.0, 30.0]),
    ],
)
def test_degenerate_and_nonfinite_cells_report_zero_heights(cell):
    """Rank-deficient and non-finite cells report zero heights, fail minimum_image_problem,
    and route to exact neighbors."""
    from so3lr.mlff.calculators.exact_neighbors import needs_exact
    from so3lr.pbc import cell_heights, minimum_cell_height, minimum_image_problem

    np.testing.assert_array_equal(cell_heights(cell), np.zeros(3))
    assert minimum_cell_height(cell) == 0.0
    assert minimum_image_problem(cell, cutoff=4.5) is not None
    assert needs_exact(cell, cutoff=4.5, lr_cutoff=12.0) is True


@pytest.mark.parametrize('long_range, longest', [(4.0, 5.0), (12.0, 12.0), (None, 5.0)])
def test_box_check_uses_the_longest_cutoff(long_range, longest):
    """so3lr md takes a box at least twice this wide. It was the long-range cutoff also where the
    model's own is longer, so short-range pairs went missing in a box between the two."""
    from so3lr.jaxmd_utils import nbrs_cutoff
    assert nbrs_cutoff(SimpleNamespace(cutoff=5.0, long_range_cutoff=long_range)) == longest


def test_pbc_lattice_rows_box_to_diag_skewed_heights_and_exact_boundary():
    """lattice_rows, box_to_diag, skewed-cell heights (< side length), and height == 2*cutoff."""
    assert lattice_rows(None) is None
    vec = jnp.array([5.0, 6.0, 7.0])
    assert lattice_rows(vec) is vec
    mat = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 10.0]])
    np.testing.assert_array_equal(lattice_rows(mat), mat.T)
    batched = jnp.stack([mat, 2.0 * mat])
    np.testing.assert_array_equal(lattice_rows(batched), jnp.swapaxes(batched, -1, -2))

    assert box_to_diag(None) is None
    assert box_to_diag(vec) is vec
    np.testing.assert_array_equal(box_to_diag(jnp.diag(vec)), vec)

    # Sheared cell with 45-deg angle between a=(10,0,0) and b=(10,10,0):
    # side lengths are [10, 10*sqrt(2), 10], perpendicular heights are [10/sqrt(2), 10, 10].
    skewed = np.array([[10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
    heights = cell_heights(skewed)
    side_lengths = np.linalg.norm(skewed, axis=1)
    np.testing.assert_allclose(heights, [10.0 / np.sqrt(2.0), 10.0, 10.0], rtol=1e-12)
    assert heights[0] < side_lengths[0]
    assert heights[1] < side_lengths[1]

    # Exact height == 2 * cutoff boundary: minimum_image_problem accepts >= 2*cutoff,
    # rejects strictly < 2*cutoff; needs_exact uses <= 2*cutoff so boundary routes to exact.
    cutoff = 4.5
    at_boundary = np.diag([2.0 * cutoff, 2.0 * cutoff, 2.0 * cutoff])
    below_boundary = np.diag([2.0 * cutoff - 1e-4, 2.0 * cutoff, 2.0 * cutoff])
    assert minimum_image_problem(at_boundary, cutoff=cutoff) is None
    assert minimum_image_problem(below_boundary, cutoff=cutoff) is not None
    assert exact_neighbors.needs_exact(at_boundary, cutoff=cutoff, lr_cutoff=None) is True


def test_kspace_grid_shape_and_setup_kspace_grid():
    """kspace_grid_shape and setup_kspace_grid handle box shapes, reuse/rebuild, None, and x64->f32 cast."""
    box_mat = jnp.diag(jnp.array([10.0, 12.0, 14.0], dtype=jnp.float32))
    assert kspace_grid_shape(None, 2.0, box_mat) is None

    for method in ('pme', 'ewald'):
        shape = kspace_grid_shape(method, 2.0, box_mat)
        assert isinstance(shape, tuple) and len(shape) == 3 and all(s > 0 for s in shape)

        # box.shape == (3,) matches diagonal (3, 3) box.
        g_mat, s_mat = setup_kspace_grid(method, 4.0, 2.0, box_mat)
        g_vec, s_vec = setup_kspace_grid(method, 4.0, 2.0, jnp.array([10.0, 12.0, 14.0]))
        assert g_mat.shape == shape and g_vec.shape == shape
        np.testing.assert_allclose(s_mat, s_vec)

        # box.shape == (1,) builds cubic cell.
        g_cubic, _ = setup_kspace_grid(method, 4.0, 2.0, jnp.array([10.0]))
        assert g_cubic.shape == kspace_grid_shape(method, 2.0, jnp.eye(3) * 10.0)

        # Existing k_grid of matching shape is reused; mismatched shape triggers rebuild.
        sentinel = jnp.full(shape, 42.0, dtype=g_mat.dtype)
        g_reused, _ = setup_kspace_grid(method, 4.0, 2.0, box_mat, k_grid=sentinel)
        assert g_reused is sentinel

        wrong_grid = jnp.ones((1, 1, 1), dtype=g_mat.dtype)
        g_rebuilt, _ = setup_kspace_grid(method, 4.0, 2.0, box_mat, k_grid=wrong_grid)
        assert g_rebuilt is not wrong_grid and g_rebuilt.shape == shape

    # Invalid box shape raises ValueError.
    with pytest.raises(ValueError, match='Invalid box shape'):
        setup_kspace_grid('pme', 4.0, 2.0, jnp.ones((2, 2)))

    # kspace_electrostatics=None returns (None, None).
    assert setup_kspace_grid(None, 4.0, 2.0, box_mat) == (None, None)
    assert setup_kspace_grid(None, 4.0, 2.0, box_mat, dtype=jnp.float32) == (None, None)

    # Under x64=True, dtype=jnp.float32 downcasts both k_grid and k_smearing from float64.
    with _enable_x64(True):
        _, s_default = setup_kspace_grid('pme', 4.0, 2.0, box_mat)
        assert s_default.dtype == jnp.float64
        g_f32, s_f32 = setup_kspace_grid('pme', 4.0, 2.0, box_mat, dtype=jnp.float32)
        assert g_f32.dtype == jnp.float32
        assert s_f32.dtype == jnp.float32


def test_matrix_to_voigt_and_ase_calculator_validation_guards():
    """matrix_to_voigt averages asymmetric off-diagonals; AseCalculatorSparse rejects invalid flag combos."""
    asym = jnp.array([
        [1.0, 2.0, 3.0],
        [4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0],
    ], dtype=jnp.float32)
    np.testing.assert_allclose(
        matrix_to_voigt(asym),
        [1.0, 5.0, 9.0, 7.0, 5.0, 3.0],
        atol=1e-6,
    )
    with pytest.raises(ValueError, match='3x3'):
        matrix_to_voigt(jnp.zeros((2, 2)))

    dummy_pot = SimpleNamespace(cutoff=4.5, long_range_bool=False, long_range_cutoff=None)
    common = dict(
        potential=dummy_pot,
        capacity_multiplier=1.25,
        buffer_size_multiplier=1.25,
        skin=0.0,
        dtype=np.float32,
        has_aux=False,
    )

    with pytest.raises(ValueError, match='neighbor_backend'):
        AseCalculatorSparse(
            calculate_stress=False, calculate_hessian=False, neighbor_backend='invalid', **common
        )

    with pytest.raises(ValueError, match='output_atom_indices'):
        AseCalculatorSparse(
            calculate_stress=False,
            calculate_hessian=False,
            observables=['energy_grad'],
            output_atom_indices=None,
            **common,
        )

    with pytest.raises(AssertionError, match='stress and hessian'):
        AseCalculatorSparse(calculate_stress=True, calculate_hessian=True, **common)

    with pytest.raises(AssertionError, match='stress and observables gradients'):
        AseCalculatorSparse(
            calculate_stress=True,
            calculate_hessian=False,
            observables=['energy_grad'],
            output_atom_indices=[0],
            **common,
        )

    with pytest.raises(AssertionError, match='hessian and observables gradients'):
        AseCalculatorSparse(
            calculate_stress=False,
            calculate_hessian=True,
            observables=['energy_grad'],
            output_atom_indices=[0],
            **common,
        )


def test_potential_build_long_range_kwargs_and_load_validation(tmp_path):
    """build_long_range_kwargs maps kspace keys; load_model_from_workdir validates LR & model args."""
    base = build_long_range_kwargs(12.0, 2.0, 'sparse')
    assert base == dict(
        cutoff_lr=12.0,
        dispersion_energy_cutoff_lr_damping=2.0,
        neighborlist_format_lr='sparse',
    )
    with_kspace = build_long_range_kwargs(
        12.0,
        2.0,
        'sparse',
        kspace_electrostatics='ewald',
        kspace_interp_nodes=6,
        kspace_dispersion='ewald',
        kspace_dispersion_interp_nodes=5,
    )
    assert with_kspace['coulomb_kspace_method'] == 'ewald'
    assert with_kspace['coulomb_kspace_interp_nodes'] == 6
    assert with_kspace['dispersion_kspace_do_ewald'] is True
    assert with_kspace['dispersion_kspace_interp_nodes'] == 5

    with_pme_disp = build_long_range_kwargs(12.0, 2.0, 'sparse', kspace_dispersion='pme')
    assert with_pme_disp['dispersion_kspace_do_ewald'] is False

    # Minimal workdir with explicit flags so _load doesn't inspect checkpoint structure.
    workdir = tmp_path / 'model_dir'
    workdir.mkdir()
    cfg = {
        'model': {
            'dispersion_energy_bool': True,
            'electrostatic_energy_bool': False,
            'legacy_so3lr_bool': False,
            'use_final_bias_bool': False,
        }
    }
    (workdir / 'hyperparameters.json').write_text(json.dumps(cfg))
    with open(workdir / 'params.pkl', 'wb') as f:
        pickle.dump({'params': {}}, f)

    with pytest.raises(ValueError, match='long_range_kwargs'):
        load_model_from_workdir(str(workdir), long_range_kwargs=None)

    with pytest.raises(ValueError, match='greater than zero'):
        load_model_from_workdir(
            str(workdir),
            long_range_kwargs=build_long_range_kwargs(0.0, 1.0, 'sparse'),
        )

    with pytest.raises(ValueError, match='must not be None'):
        load_model_from_workdir(
            str(workdir),
            long_range_kwargs=build_long_range_kwargs(10.0, None, 'sparse'),
        )

    with pytest.raises(ValueError, match='0 < dispersion_energy_cutoff_lr_damping <= cutoff_lr'):
        load_model_from_workdir(
            str(workdir),
            long_range_kwargs=build_long_range_kwargs(10.0, 12.0, 'sparse'),
        )

    with pytest.raises(ValueError, match='must be None'):
        load_model_from_workdir(
            str(workdir),
            long_range_kwargs=build_long_range_kwargs(None, 2.0, 'sparse'),
        )

    with pytest.raises(ValueError, match='not a valid model'):
        load_model_from_workdir(
            str(workdir),
            model='not_a_model',
            long_range_kwargs=build_long_range_kwargs(10.0, 2.0, 'sparse'),
            from_file=True,
        )


def test_exact_neighbors_build_capacity_and_skin():
    """exact_neighbors.build supports lr_cutoff=None, capacity reuse/growth, and needs_exact skin."""
    atoms = Atoms(
        'H2',
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        cell=np.diag([4.0, 4.0, 4.0]),
        pbc=[True, True, True],
    )

    # lr_cutoff=None: long-range lists mirror short-range lists identically.
    nb_local = exact_neighbors.build(atoms, cutoff=2.5, lr_cutoff=None)
    np.testing.assert_array_equal(nb_local.idx_i_lr, nb_local.centers)
    np.testing.assert_array_equal(nb_local.idx_j_lr, nb_local.others)
    np.testing.assert_array_equal(nb_local.shifts_lr, nb_local.shifts)

    # Capacity growth when cell compresses, and capacity reuse when pair count later shrinks
    # (prev=nb_dense retains nb_dense's larger capacity, whereas a fresh build allocates smaller buffers).
    nb1 = exact_neighbors.build(atoms, cutoff=2.5, lr_cutoff=4.0, multiplier=1.5)
    atoms_dense = Atoms(
        'H2',
        positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        cell=np.diag([2.2, 2.2, 2.2]),
        pbc=[True, True, True],
    )
    nb_dense = exact_neighbors.build(atoms_dense, cutoff=2.5, lr_cutoff=4.0, prev=nb1, multiplier=1.5)
    assert len(nb_dense.centers) > len(nb1.centers)
    assert len(nb_dense.idx_i_lr) > len(nb1.idx_i_lr)
    # Padded slots point to index N with zero shifts.
    pad_mask = nb_dense.centers == len(atoms_dense)
    assert np.any(pad_mask)
    np.testing.assert_array_equal(nb_dense.shifts[pad_mask], 0)

    # Rebuilding the sparser structure with prev=nb_dense keeps the larger capacity for both lists.
    nb_reused = exact_neighbors.build(atoms, cutoff=2.5, lr_cutoff=4.0, prev=nb_dense, multiplier=1.5)
    assert len(nb_reused.centers) == len(nb_dense.centers) > len(nb1.centers)
    assert len(nb_reused.idx_i_lr) == len(nb_dense.idx_i_lr) > len(nb1.idx_i_lr)

    # needs_exact accounts for skin: cell height 10.5 is OK for rc=4.5 (2*4.5=9 < 10.5 < 13.5),
    # but skin=0.8 raises effective rc to 5.3 (2*5.3=10.6 >= 10.5) -> True.
    cell = np.diag([10.5, 10.5, 10.5])
    assert exact_neighbors.needs_exact(cell, cutoff=4.5, lr_cutoff=None, skin=0.0) is False
    assert exact_neighbors.needs_exact(cell, cutoff=4.5, lr_cutoff=None, skin=0.8) is True


def test_is_legacy_model_and_display_name(tmp_path):
    """is_legacy_model reads config or returns False on missing dir; display_name resolves aliases."""
    legacy_dir = tmp_path / 'legacy_m'
    legacy_dir.mkdir()
    (legacy_dir / 'hyperparameters.json').write_text(
        json.dumps({'model': {'legacy_so3lr_bool': True, 'use_final_bias_bool': True}})
    )
    v2_dir = tmp_path / 'v2_m'
    v2_dir.mkdir()
    (v2_dir / 'hyperparameters.json').write_text(
        json.dumps({'model': {'legacy_so3lr_bool': False, 'use_final_bias_bool': False}})
    )

    assert is_legacy_model(legacy_dir) is True
    assert is_legacy_model(v2_dir) is False
    assert is_legacy_model(tmp_path / 'nonexistent_model_dir') is False
    assert is_legacy_model('not-a-registered-model-name') is False

    assert display_name(None) == DEFAULT_MODEL
    assert display_name('so3lr') == 'so3lr'
    for alias, canonical in model_aliases().items():
        assert display_name(alias) == canonical
    assert display_name('/custom/path/to/model') == '/custom/path/to/model'
