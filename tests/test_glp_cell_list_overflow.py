"""The ASE calculator must not compute on an incomplete minimum-image neighbour list (glp_neighbors).

The default (glp) backend uses a cell list whose per-cell capacity is fixed at allocation. If atoms
later crowd into one cell beyond that capacity (relaxations, MD near ions), the list must flag it and
the calculator must reallocate; otherwise pairs are silently dropped. No model is needed: the
calculator's neighbour list is compared with ASE's after squeezing waters together.
"""
import jax
import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator
from ase.geometry import cellpar_to_cell
from ase.neighborlist import neighbor_list as ase_neighbor_list

from so3lr.mlff.calculators import ase_calculator
from so3lr.mlff.calculators.ase_calculator import AseCalculatorSparse, cell_list_is_complete
from so3lr.mlff.calculators.glp_neighbors import System

CUTOFF, LR_CUTOFF = 2.0, 2.5     # short cutoffs give a 4x4x4 cell list on the 10 A box


def _water_box():
    """Ten water molecules (30 atoms) spaced across a 10 A periodic box."""
    mol = np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]])
    origins = np.array([
        [1.0, 1.0, 1.0], [5.5, 1.0, 1.0], [1.0, 5.5, 1.0], [5.5, 5.5, 1.0],
        [1.0, 1.0, 5.5], [5.5, 1.0, 5.5], [1.0, 5.5, 5.5], [5.5, 5.5, 5.5],
        [3.2, 3.2, 3.2], [7.8, 7.8, 7.8],
    ])
    positions = np.concatenate([origin + mol for origin in origins])
    atoms = Atoms('OH2' * len(origins), positions=positions, cell=np.eye(3) * 10.0, pbc=True)
    atoms.wrap()
    return atoms


@pytest.fixture(autouse=True)
def _on_cpu():
    """The list is allocated eagerly from hundreds of small ops. On a GPU each one compiles
    separately, which can take hours, so run this neighbour-list logic on the CPU."""
    with jax.default_device(jax.devices('cpu')[0]):
        yield


@pytest.fixture
def always_cell_list(monkeypatch):
    """The cell list wherever it is complete, also where comparing all pairs is cheaper: boxes
    small enough for a test mostly are."""
    monkeypatch.setattr(ase_calculator, 'ALL_PAIRS_ATOMS', 0)


def squeeze(atoms, n_waters, fraction=0.75):
    """Pull the n_waters molecules nearest to water 0 towards it (molecules kept whole)."""
    b = atoms.copy()
    O = np.where(b.numbers == 8)[0]                # atoms are ordered O, H, H per water
    near = O[np.argsort(b.get_distances(O[0], O, mic=True))[1:n_waters + 1]]
    for o in near:
        b.positions[o:o + 3] -= fraction * b.get_distance(O[0], o, mic=True, vector=True)
    return b


def atoms_to_system(atoms):
    """What the neighbour list reads of the System that calculate builds."""
    cell = np.array(atoms.cell, np.float32).T if atoms.pbc.all() else None
    return System(atoms.positions.astype(np.float32), atoms.numbers, cell, *[None] * 5)


def glp_calculator():
    """Just the state _glp_neighbors needs. The pair buffer gets ample headroom so that only the
    cell list can overflow (pair-buffer overflow was already handled before the fix)."""
    calc = object.__new__(AseCalculatorSparse)
    Calculator.__init__(calc)
    calc.neighbors = calc.spatial_partitioning = None
    calc.cutoff, calc.lr_cutoff, calc.skin = CUTOFF, LR_CUTOFF, 0.0
    calc.capacity_multiplier, calc.buffer_size_multiplier = 3.0, 1.25
    return calc


def glp_pairs(calc, atoms):
    """Short- and long-range (i, j) pairs of the calculator's glp list, repeats kept, padding removed."""
    nb = calc._glp_neighbors(atoms_to_system(atoms))
    n = len(atoms)

    def pairs(i, j):
        return sorted(p for p in zip(np.asarray(i).tolist(), np.asarray(j).tolist()) if p[0] != n)
    return pairs(nb.centers, nb.others), pairs(nb.idx_i_lr, nb.idx_j_lr)


def exact_pairs(atoms, cutoff):
    return sorted(zip(*ase_neighbor_list('ij', atoms, cutoff)))


@pytest.mark.parametrize('side, new_side', [(10.0, 10.8), (10.8, 10.0), (7.0, 6.4), (6.4, 7.0)])
def test_new_cell_around_unmoved_atoms_updates_the_list(always_cell_list, side, new_side):
    """With a cell list (over 7.5 A) and without: the pairs across the boundary change although no
    atom moves, and an update looks at the atoms' movement alone."""
    atoms = Atoms('H120', positions=np.random.default_rng(0).random((120, 3)) * min(side, new_side),
                  cell=[side] * 3, pbc=True)
    calc = glp_calculator()
    glp_pairs(calc, atoms)
    atoms.set_cell([new_side] * 3, scale_atoms=False)
    sr, lr = glp_pairs(calc, atoms)
    assert sr == exact_pairs(atoms, CUTOFF)
    assert lr == exact_pairs(atoms, LR_CUTOFF)


def test_failed_allocation_is_not_reused():
    """A second call after the error, as when a notebook cell is run again, must not get the
    incomplete list. The box is less than two cutoffs wide."""
    atoms = Atoms('H20', positions=np.random.default_rng(0).random((20, 3)) * 4.0,
                  cell=[4.0] * 3, pbc=True)
    calc = glp_calculator()
    for _ in range(2):
        with pytest.raises(RuntimeError, match="neighbor_backend='exact'"):
            glp_pairs(calc, atoms)


def test_overfilled_cell_is_reallocated(always_cell_list):
    box = _water_box()
    calc = glp_calculator()
    glp_pairs(calc, box)                           # allocated on the original box
    allocated = calc.spatial_partitioning

    squeezed = squeeze(box, 6)                     # one cell now exceeds its allocated capacity
    system = atoms_to_system(squeezed)
    update = calc.spatial_partitioning.update_fn(system.R, calc.neighbors, new_cell=system.cell)
    assert update.cell_list.reallocate, 'the over-full cell list was not flagged'
    sr, lr = glp_pairs(calc, squeezed)
    assert calc.spatial_partitioning is not allocated, 'the over-full cell list was not reallocated'
    assert sr == exact_pairs(squeezed, CUTOFF)
    assert lr == exact_pairs(squeezed, LR_CUTOFF)


@pytest.mark.parametrize('sides', [(10.0, 10.0, 10.0), (7.0, 7.0, 10.0), None])
def test_more_long_range_pairs_than_allocated(always_cell_list, sides):
    """Two clusters come within the long-range cutoff but not the short one: only the long-range
    list has no room for the new pairs."""
    cluster = np.random.default_rng(0).random((10, 3)) * 0.3
    positions = np.concatenate([cluster + 1.0, cluster + [1.0, 1.0, 6.0]])
    atoms = Atoms('H20', positions=positions, cell=sides, pbc=sides is not None)
    calc = glp_calculator()
    calc.capacity_multiplier = 1.25
    assert glp_pairs(calc, atoms)[1] == exact_pairs(atoms, LR_CUTOFF)
    atoms.positions[10:, 2] -= 2.65
    sr, lr = glp_pairs(calc, atoms)
    assert sr == exact_pairs(atoms, CUTOFF)
    assert lr == exact_pairs(atoms, LR_CUTOFF)


@pytest.mark.parametrize('sides', [(10.0, 10.0, 10.0), (5.5, 5.5, 10.0), None])
def test_long_range_cutoff_below_the_local_one(always_cell_list, sides):
    """Each list ends at its own cutoff; the short-range one used to end at the shorter of the two."""
    rng = np.random.default_rng(0)
    atoms = Atoms('H120', positions=rng.random((120, 3)) * (sides or 7.0), cell=sides, pbc=sides is not None)
    calc = glp_calculator()
    calc.lr_cutoff = 1.5
    for _ in range(2):
        sr, lr = glp_pairs(calc, atoms)
        assert (calc.neighbors.cell_list is not None) is (sides == (10.0, 10.0, 10.0))
        assert sr == exact_pairs(atoms, CUTOFF)
        assert lr == exact_pairs(atoms, 1.5)
        atoms.positions += rng.normal(0, 0.1, atoms.positions.shape)


@pytest.mark.parametrize('sides', [(10.0, 10.0, 10.0), (7.0, 7.0, 10.0), None])
def test_list_is_complete_for_as_long_as_it_is_kept(always_cell_list, sides):
    """Until an atom has moved by half the skin. It used to end at the cutoffs, so the pairs that
    came within them in the meantime were missing."""
    skin = 0.6
    rng = np.random.default_rng(0)
    start = Atoms('H120', positions=rng.random((120, 3)) * (sides or 7.0), cell=sides, pbc=sides is not None)
    step = rng.normal(size=(120, 3))
    step /= np.linalg.norm(step, axis=1, keepdims=True)
    calc = glp_calculator()
    calc.skin = skin
    glp_pairs(calc, start)
    for moved, kept in ((0.49 * skin, True), (0.51 * skin, False)):
        atoms = start.copy()
        atoms.positions += moved * step
        for listed, cutoff in zip(glp_pairs(calc, atoms), (CUTOFF, LR_CUTOFF)):
            assert set(exact_pairs(atoms, cutoff)) <= set(listed)
            assert listed == exact_pairs(start if kept else atoms, cutoff + skin)
    assert (calc.neighbors.cell_list is not None) is (sides == (10.0, 10.0, 10.0))


@pytest.mark.parametrize('sides', [(10.0, 10.0, 10.0), (7.6, 10.0, 12.6)])
@pytest.mark.parametrize('n', [120, 5])
def test_atoms_in_other_images_and_boxes_of_more_cells_than_atoms(always_cell_list, sides, n):
    """An unwrapped trajectory, and a molecule in a large box."""
    rng = np.random.default_rng(0)
    atoms = Atoms(f'H{n}', positions=(rng.random((n, 3)) + rng.integers(-2, 3, (n, 3))) * sides,
                  cell=np.diag(sides), pbc=True)
    calc = glp_calculator()
    sr, lr = glp_pairs(calc, atoms)
    assert calc.neighbors.cell_list is not None
    assert sr == exact_pairs(atoms, CUTOFF)
    assert lr == exact_pairs(atoms, LR_CUTOFF)


# A cluster in the middle of 3 x 3 x 3 or 3 x 3 x 4 cells of 3 A: the room it needs has to be counted in
# these cells, since the border between two along x, as rounding can make them, cuts it in half.
@pytest.mark.parametrize('sides', [(9.875, 9.875, 9.875), (9.875, 10.625, 13.375)])
@pytest.mark.parametrize('cell_list', [True, False])
def test_cluster_in_a_large_box(monkeypatch, sides, cell_list):
    """On allocation, and on the re-allocation when a gas in the box has collapsed."""
    if cell_list:
        monkeypatch.setattr(ase_calculator, 'ALL_PAIRS_ATOMS', 0)
    rng = np.random.default_rng(0)
    gas = Atoms('H120', positions=rng.random((120, 3)) * sides, cell=sides, pbc=True)
    cluster = Atoms('H120', positions=(rng.random((120, 3)) - 0.5) * 2.5 + np.array(sides) / 2, cell=sides, pbc=True)
    calc = glp_calculator()
    calc.lr_cutoff = 3.0
    for atoms in (cluster, gas, cluster):
        sr, lr = glp_pairs(calc, atoms)
        assert (calc.neighbors.cell_list is not None) is cell_list
        assert sr == exact_pairs(atoms, CUTOFF)
        assert lr == exact_pairs(atoms, 3.0)


def test_cell_list_only_where_it_checks_fewer_pairs():
    """In 5 x 5 x 5 cells evenly filled, but neither in 3 x 3 x 4 nor with the atoms in one corner."""
    rng = np.random.default_rng(0)
    for sides, filled, expected in (((12.6,) * 3, 1.0, True), ((7.6, 7.6, 10.0), 1.0, False), ((12.6,) * 3, 0.2, False)):
        atoms = Atoms('H600', positions=rng.random((600, 3)) * sides * np.array(filled), cell=sides, pbc=True)
        calc = glp_calculator()
        glp_pairs(calc, atoms)
        assert (calc.neighbors.cell_list is not None) is expected


def test_cell_list_beyond_int32(always_cell_list):
    """A dense cluster in a larger box: each of the 3 x 5 x 5 cells has room for all of it, and the
    table of neighbours, 75 x 27 x 1,125^2 places, cannot be indexed. Every neighbour became atom 0."""
    sides = np.array([9.2, 12.6, 12.6])
    rng = np.random.default_rng(0)
    atoms = Atoms('H900', positions=rng.random((900, 3)) + sides / 2 - 0.5, cell=sides, pbc=True)
    calc = glp_calculator()
    calc.neighbor_backend, calc._large_box_reported = 'auto', False
    assert calc._use_exact(atoms)
    assert glp_pairs(calc, atoms)[1] == exact_pairs(atoms, LR_CUTOFF)


@pytest.mark.parametrize('c', [8.3, 12.6])
def test_skewed_cells(always_cell_list, c):
    """neighbor_backend='glp' in hexagonal cells: the cell list would lose pairs across the 120
    degrees (also when an orthorhombic box with a cell list shears into a skewed one), and in one
    narrower than two cutoffs the list only notices when the diagonal is too."""
    rng = np.random.default_rng(0)
    ortho = Atoms('H400', cell=[10.0, 10.0, c], pbc=True)
    ortho.set_scaled_positions(rng.random((400, 3)))
    calc = glp_calculator()
    glp_pairs(calc, ortho)
    assert calc.neighbors.cell_list is not None

    atoms = ortho.copy()
    atoms.set_cell(cellpar_to_cell([10.0, 10.0, c, 90, 90, 120]), scale_atoms=True)
    for c_use in (calc, glp_calculator()):
        sr, lr = glp_pairs(c_use, atoms)
        assert c_use.neighbors.cell_list is None
        assert sr == exact_pairs(atoms, CUTOFF)
        assert lr == exact_pairs(atoms, LR_CUTOFF)
    atoms.set_cell(cellpar_to_cell([5.5, 5.8, c, 90, 90, 120]), scale_atoms=True)
    with pytest.raises(RuntimeError, match="neighbor_backend='exact'"):
        glp_pairs(glp_calculator(), atoms)


@pytest.mark.parametrize('sides, complete', [
    ((10.0, 10.0, 10.0), True),      # 4 x 4 x 4 cells
    ((10.0, 12.6, 10.0), True),      # 4 x 5 x 4
    ((7.6, 7.6, 10.0), True),        # 3 x 3 x 4: numbering the cells x-fastest would lose pairs
    ((12.6, 10.0, 7.6), True),       # 5 x 4 x 3
    ((7.0, 10.0, 7.0), False),       # 2 x 4 x 2: every pair would be found twice
    ((10.0, 10.0, 7.5 + 1e-7), False),   # three cutoffs: whether these are 3 cells or 2 is up to rounding
])
def test_every_pair_is_listed_whatever_the_box_shape(always_cell_list, sides, complete):
    """On allocation and after an update; with two cells along an axis a cell list has pairs twice."""
    rng = np.random.default_rng(0)
    atoms = Atoms('H120', positions=rng.random((120, 3)) * sides, cell=np.diag(sides), pbc=True)
    assert cell_list_is_complete(np.diag(sides), CUTOFF, LR_CUTOFF) is complete
    calc = glp_calculator()
    for step in range(2):
        sr, lr = glp_pairs(calc, atoms)
        assert (calc.neighbors.cell_list is not None) is complete
        assert sr == exact_pairs(atoms, CUTOFF), f'step {step}'
        assert lr == exact_pairs(atoms, LR_CUTOFF), f'step {step}'
        atoms.positions += rng.normal(0, 0.1, atoms.positions.shape)


def test_large_boxes_do_not_compare_all_pairs(monkeypatch, caplog):
    """'auto' takes the exact list above ALL_PAIRS_ATOMS, unless the cell list is complete:
    then it is used, also where all pairs would be fewer."""
    calc = glp_calculator()
    calc.neighbor_backend, calc._large_box_reported = 'auto', False
    rng = np.random.default_rng(0)
    narrow, wide = (Atoms('H500', positions=rng.random((500, 3)) * s, cell=np.diag(s), pbc=True)
                    for s in ((7.0, 7.0, 10.0), (10.0, 10.0, 7.6)))
    assert not calc._use_exact(narrow)
    monkeypatch.setattr(ase_calculator, 'ALL_PAIRS_ATOMS', 499)
    assert not calc._use_exact(wide)
    assert glp_pairs(calc, wide)[1] == exact_pairs(wide, LR_CUTOFF)
    assert calc.neighbors.cell_list is not None
    with monkeypatch.context() as m:
        m.setattr(ase_calculator, 'cell_list_is_better',
                  lambda *a: (_ for _ in ()).throw(AssertionError('re-estimated on steady-state step')))
        assert not calc._use_exact(wide)
    with caplog.at_level('INFO', logger=ase_calculator.logger.name):
        assert calc._use_exact(narrow) and calc._use_exact(narrow)
    assert len(caplog.records) == 1

    monkeypatch.setattr(ase_calculator, 'MAX_ALL_PAIRS_ATOMS', 499)
    with pytest.raises(ValueError, match="neighbor_backend='exact'"):
        glp_pairs(glp_calculator(), narrow)
