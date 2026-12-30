"""The ASE calculator's minimum-image neighbour list, from glp.

Condensed from glp (https://github.com/sirmarcel/glp), Copyright (c) 2023 Marcel Langer, MIT
License (licenses/LICENSE.GLP-MIT), in the version of https://github.com/fbruenig/glp at
2294f4f. Its cell list comes from JAX MD (https://github.com/jax-md/jax-md), Copyright 2019
Google LLC, Apache License 2.0 (licenses/LICENSE.ROBUST-LOSS-APACHE-2.0 has its text).

A list keeps one image per pair of atoms, so it is complete only in boxes at least two cutoffs
high along every axis; ``exact_neighbors`` lists every image instead. ``allocate`` runs eagerly
and fixes the array sizes; ``update`` can be jitted and sets ``overflow`` when the list no longer
fits them, or the cell has become too small. Unused places hold N, the number of atoms. Cells hold the lattice vectors as columns.
"""
from collections import namedtuple
from functools import partial
import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np

System = namedtuple("System", ("R", "Z", "cell", "total_charge", "num_unpaired_electrons", "k_grid", "k_smearing",
                               "theory_mask"))

Neighbors = namedtuple("Neighbors", ("centers", "others", "idx_i_lr", "idx_j_lr", "overflow", "reference_positions",
                                     "cell_list"))

# id: the atoms in each cell, (cells along x, y, z, capacity); reallocate: a cell holds more atoms
# than it has room for, or has become narrower than the cutoff
CellList = namedtuple("CellList", ("id", "reallocate"))


def strain_system(system, strain):
    """The system with positions and cell deformed by 1 + strain."""
    return system._replace(R=system.R + jnp.einsum("ab,ib->ia", strain, system.R),
                           cell=system.cell + jnp.einsum("ab,bA->aA", strain, system.cell))


def _displacement(cell, Ra, Rb):
    R = Rb - Ra
    if cell is None:
        return R
    X = jnp.einsum("Aa,a->A", jnp.linalg.inv(cell), R)
    return jnp.einsum("aA,A->a", cell, jnp.mod(X + 0.5, 1.0) - 0.5)


def displacements(cell, Ra, Rb):
    """Rb - Ra for arrays of pairs, to the nearest image when there is a cell."""
    return jax.vmap(partial(_displacement, cell))(Ra, Rb)


def _squared_distances(cell, Ra, Rb):
    return jnp.sum(displacements(cell, Ra, Rb) ** 2, axis=-1)


# --------------------------------------------------------------------------- the cell list
# For orthorhombic cells only: heights are read off the diagonal.

def _inv33(m):
    """The inverse of a 3 x 3 matrix, written out (https://github.com/jax-ml/jax/issues/11321)."""
    (m1, m2, m3), (m4, m5, m6), (m7, m8, m9) = m
    det = m1 * (m5 * m9 - m6 * m8) + m4 * (m8 * m3 - m2 * m9) + m7 * (m2 * m6 - m3 * m5)
    return jnp.array([
        [m5 * m9 - m6 * m8, m3 * m8 - m2 * m9, m2 * m6 - m3 * m5],
        [m6 * m7 - m4 * m9, m1 * m9 - m3 * m7, m3 * m4 - m1 * m6],
        [m4 * m8 - m5 * m7, m2 * m7 - m1 * m8, m1 * m5 - m2 * m4],
    ]) * (1.0 / det)


def cells_per_side(cell, cutoff):
    """How many cells at least a cutoff wide fit along each side."""
    return tuple(int(n) for n in jnp.floor(jnp.diag(cell) / jnp.float32(cutoff)))


def _cell_numbers(positions, cell, n_cells):
    """Each atom's cell, numbered z-fastest as in CellList.id."""
    _, n_y, n_z = n_cells
    n_cells = jnp.array(n_cells, dtype=jnp.int32)
    index = jnp.floor(jnp.dot(positions, _inv33(cell / n_cells).T)).astype(jnp.int32) % n_cells
    return index @ jnp.array([n_y * n_z, n_z, 1], dtype=jnp.int32)


def cell_capacity(positions, cell, n_cells, buffer_size_multiplier):
    """Room in each cell: for the atoms of the fullest, and a margin."""
    atoms_in_cell = np.unique(np.asarray(_cell_numbers(positions, cell, n_cells)), return_counts=True)[1]
    return int(atoms_in_cell.max() * buffer_size_multiplier)


def _fill_cells(positions, cell, shape):
    """CellList.id of the given shape, and whether a cell holds more atoms than it has room for
    (these overwrite each other)."""
    *n_cells, capacity = shape
    n = len(positions)
    numbers = _cell_numbers(positions, cell, n_cells)
    order = jnp.argsort(numbers)
    # atoms of one cell are consecutive in this order, so i % capacity gives each its own place
    places = numbers[order] * capacity + jnp.arange(n, dtype=jnp.int32) % capacity
    ids = jnp.full(math.prod(shape), n, dtype=jnp.int32).at[places].set(order.astype(jnp.int32))
    atoms_in_cell = jax.ops.segment_sum(jnp.ones_like(numbers), numbers, math.prod(n_cells))
    return ids.reshape(shape), jnp.max(atoms_in_cell) > capacity


def _cell_list_candidates(ids, n):
    """(centers, others): every atom with all places of the 27 cells around it."""
    around = jnp.concatenate(
        [jnp.roll(ids, shift, axis=(0, 1, 2)) for shift in itertools.product((-1, 0, 1), repeat=3)], axis=-1)
    width = around.shape[-1]
    rows = jnp.broadcast_to(around[..., None, :], (*ids.shape, width)).reshape(-1, width)
    others = jnp.zeros((n + 1, width), jnp.int32).at[ids.reshape(-1)].set(rows)[:-1]
    return jnp.repeat(jnp.arange(n), width), others.reshape(-1)


# --------------------------------------------------------------------------- the neighbour list
def _candidates(ids, n):
    """(centers, others) from the cell list, or all pairs without one (ids None)."""
    if ids is not None:
        return _cell_list_candidates(ids, n)
    square = jnp.broadcast_to(jnp.arange(n)[None, :], (n, n))
    return square.T.reshape(-1), square.reshape(-1)


@partial(jax.jit, static_argnums=(2, 3))
def _compress(pairs, mask, size, n):
    """The pairs where mask is set, in arrays of the given size filled up with n, and whether they
    did not fit. The last place always stays free: pairs that are not listed are written there."""
    count = jnp.cumsum(mask)
    places = jnp.where(mask, count - 1, size - 1)
    out = tuple(jnp.full(size, n, x.dtype).at[places].set(jnp.where(mask, x, n)) for x in pairs)
    return out, count[-1] + 1 > size


def quadratic_neighbor_list(cell, cutoff, skin, lr_cutoff, capacity_multiplier=1.25, use_cell_list=False,
                            buffer_size_multiplier=1.25):
    """(allocate, update) of the pairs within cutoff + skin and within lr_cutoff + skin, from a cell
    list or from all pairs. A cell list needs an orthorhombic cell with at least three cells along
    every side."""
    assert capacity_multiplier >= 1.0
    skin = jnp.float32(skin)
    lr_cutoff = jnp.float32(lr_cutoff)
    cutoff = jnp.float32(cutoff)
    if lr_cutoff > 0:
        cutoff = jnp.minimum(cutoff, lr_cutoff)
    list_cutoff = jnp.maximum(cutoff, lr_cutoff) + skin
    # A list is kept until an atom has moved by half the skin: two atoms can have come closer by all of it.
    allowed_movement = (skin * 0.5) ** 2
    sq_cutoff, sq_lr_cutoff = (cutoff + skin) ** 2, (lr_cutoff + skin) ** 2

    def too_small(new_cell):
        return new_cell is not None and 2 * list_cutoff > jnp.min(jnp.diag(new_cell))

    def find(positions, new_cell, cell_list):
        """The candidate pairs and which of them belong in either list."""
        n = len(positions)
        centers, others = _candidates(None if cell_list is None else cell_list.id, n)
        sq_distances = _squared_distances(new_cell, positions[centers], positions[others])
        real = (centers != others) & (others < n)
        return (centers, others), real & (sq_distances <= sq_cutoff), real & (sq_distances <= sq_lr_cutoff)

    def collect(positions, new_cell, cell_list, pairs, mask, mask_lr, size, size_lr):
        n = len(positions)
        (centers, others), overflow = _compress(pairs, mask, size, n)
        (idx_i_lr, idx_j_lr), overflow_lr = _compress(pairs, mask_lr, size_lr, n)
        overflow = overflow | overflow_lr | too_small(new_cell)
        if cell_list is not None:
            overflow = overflow | cell_list.reallocate
        return Neighbors(centers, others, idx_i_lr, idx_j_lr, overflow, positions, cell_list)

    def allocate(positions):
        cell_list = None
        if use_cell_list:
            n_cells = cells_per_side(cell, list_cutoff)
            shape = (*n_cells, cell_capacity(positions, cell, n_cells, buffer_size_multiplier))
            cell_list = CellList(*_fill_cells(positions, cell, shape))
        pairs, mask, mask_lr = find(positions, cell, cell_list)
        size, size_lr = (int(jnp.sum(m).item() * capacity_multiplier + 1) for m in (mask, mask_lr))
        return collect(positions, cell, cell_list, pairs, mask, mask_lr, size, size_lr)

    def update(positions, neighbors, new_cell, force_update=False):
        """The list for these positions: the same one, unless force_update is set, an atom has moved
        by half the skin or the cell has become too small."""
        def renew():
            cell_list = neighbors.cell_list
            if cell_list is not None:
                ids, over_full = _fill_cells(positions, new_cell, cell_list.id.shape)
                # the 27 cells around an atom hold all its neighbours only while a cell is a cutoff wide
                narrow = jnp.any(jnp.diag(new_cell) / jnp.array(ids.shape[:3]) < list_cutoff)
                cell_list = CellList(ids, cell_list.reallocate | over_full | narrow)
            return collect(positions, new_cell, cell_list, *find(positions, new_cell, cell_list),
                           len(neighbors.centers), len(neighbors.idx_i_lr))

        moved = jnp.max(_squared_distances(new_cell, neighbors.reference_positions, positions)) > allowed_movement
        needed = force_update | (moved & ~neighbors.overflow) | too_small(new_cell)
        return jax.lax.cond(needed, renew, lambda: neighbors)

    return allocate, update
