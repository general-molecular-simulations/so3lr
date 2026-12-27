"""Covalent bonds found from a structure (SO3LR itself needs none): each H's heavy atom, the
heavy-atom bonds and the waters. Used once at the start of a run, by ``so3lr.hydrogen_mass`` and
``so3lr.flash.constraints``."""
import itertools

import numpy as np

from so3lr.pbc import cell_heights

# an H is bonded to a heavy atom within the sum of their covalent radii plus this (A): 1.37 A
# for O-H, 1.42 N-H, 1.47 C-H, 1.76 S-H
H_BOND_SLACK = 0.4
# heavy atoms are bonded within this times the sum of their covalent radii, and MAX_HEAVY_BOND (A)
COVALENT_MULT = 1.15
MAX_HEAVY_BOND = 3.5
# a water is an O with exactly two H, both closer than this (A), and no heavy neighbour
WATER_H_CUTOFF = 1.3
# alkali and alkaline-earth ions bond to nothing
IONS = (3, 11, 19, 37, 55, 4, 12, 20, 38, 56)


def _pairs(R, a, b, cell, cutoff):
    """(i, j, distance, vector from i to j) of every atom i of ``a`` and atom j of ``b`` closer than
    cutoff, over the periodic images of j (``cell``: lattice rows; None: free space). A KD-tree of b and the images of
    it that lie within cutoff of the cell: any cell shape, and no cost for empty space (ASE's
    neighbour list bins it: a molecule in a 1000 A box takes tens of GB)."""
    from scipy.spatial import cKDTree
    X, owner = R[b], b
    if cell is not None:
        f = np.linalg.solve(cell.T, R.T).T % 1.0
        R = f @ cell
        margin = cutoff / cell_heights(cell)
        images, owner = [], []
        for shift in itertools.product(*(range(-k, k + 1) for k in np.ceil(margin).astype(int))):
            g = f[b] + shift
            near = np.all((g >= -margin) & (g <= 1 + margin), axis=1)
            images.append(g[near] @ cell)
            owner.append(b[near])
        X, owner = np.concatenate(images), np.concatenate(owner)
    p = cKDTree(R[a]).sparse_distance_matrix(cKDTree(X), cutoff, output_type="ndarray")
    return a[p["i"]], owner[p["j"]], p["v"], X[p["j"]] - R[a[p["i"]]]


class Bonds:
    """The bonds of ``numbers`` at ``positions`` (A), minimum image in ``box``: None or zeros for
    free space, 3 box sides, or the 3x3 lattice rows of any periodic cell.

    ``h_parent``: per atom, the heavy atom an H is bonded to (the nearest one), -1 for an H with
    none and for heavy atoms. ``heavy_bonds``: index pairs (i < j) without ions; ``image_bonds``:
    the same bonds over every periodic image, (i, j, vectors from i to j), an atom's to its own
    images too. ``degree``: per atom, its number of heavy_bonds. ``waters``: (O, H, H) index rows."""

    def __init__(self, numbers, positions, box=None):
        from ase.data import covalent_radii
        numbers = np.asarray(numbers)
        n = len(numbers)
        R = np.asarray(positions, np.float64).reshape(n, 3)
        cell = None if box is None else np.asarray(box, np.float64)
        if cell is not None:
            cell = None if not cell.any() else np.diag(cell) if cell.ndim == 1 else cell
        r, is_h = covalent_radii[numbers], numbers == 1
        hydrogens, others = np.flatnonzero(is_h), np.flatnonzero(~is_h)
        heavy = others[~np.isin(numbers[others], IONS)]
        self.h_parent = np.full(n, -1, np.int64)
        self.heavy_bonds = np.zeros((0, 2), np.int64)
        self.image_bonds = np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros((0, 3))
        h = x = np.zeros(0, np.int64)
        dist = np.zeros(0)
        if len(hydrogens) and len(others):
            h, x, dist, _ = _pairs(R, hydrogens, others, cell, covalent_radii[1] + r[others].max() + H_BOND_SLACK)
            bonded = dist <= r[h] + r[x] + H_BOND_SLACK
            order = np.lexsort((dist[bonded], h[bonded]))
            h, x, dist = (v[bonded][order] for v in (h, x, dist))
            h, nearest = np.unique(h, return_index=True)
            x, dist = x[nearest], dist[nearest]
            self.h_parent[h] = x
        if len(heavy):
            i, j, d, v = _pairs(R, heavy, heavy, cell, min(2 * COVALENT_MULT * r[heavy].max(), MAX_HEAVY_BOND))
            bonded = (i <= j) & (d > 0.1) & (d < COVALENT_MULT * (r[i] + r[j]))     # (0.1: not itself)
            i, j = i[bonded], j[bonded]
            self.image_bonds = i, j, v[bonded]
            self.heavy_bonds = np.unique(np.stack([i, j], 1)[i < j], axis=0)
        self.degree = np.bincount(self.heavy_bonds.reshape(-1), minlength=n)

        near = np.bincount(x[dist < WATER_H_CUTOFF], minlength=n)
        water = (numbers == 8) & (self.degree == 0) & (near == 2) & (np.bincount(x, minlength=n) == 2)
        h, x = h[water[x]], x[water[x]]
        order = np.argsort(x, kind="stable")
        self.waters = np.column_stack([x[order][::2], h[order].reshape(-1, 2)])
