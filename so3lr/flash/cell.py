"""Cells of any shape on the flash and CPU engines (numpy; what a traced program does with them is
``engine._min_images`` and its neighbours, the CPU kernels ``cpp/cells.h``).

The engines take the lattice vectors (rows) in standard form,

    a = (Lx, 0, 0),  b = (xy, Ly, 0),  c = (xz, yz, Lz),   Lx, Ly, Lz > 0,

which every cell has after a rotation (``standard_cell``; ASE, LAMMPS and most file formats
write cells this way already). An orthorhombic box is passed on as its three sides, any
other as six numbers (Lx, Ly, Lz, xy, xz, yz), the volume the product of the first three in
both. The tilts are reduced first (``reduced``): b + m a and c + m a + n b span the same
lattice, and the least tilted cell is the widest between its faces. How many grid cells fit
and whether the minimum image holds follow from those widths (``widths``), not the sides.
"""
import numpy as np

# off-diagonal elements up to this (A) count as zero, as the engine's box check always did
TILT_TOL = 1e-9


def _along_axes(cell):
    return np.abs(cell - np.diag(np.diag(cell))).max() <= TILT_TOL


def is_orthorhombic(cell):
    """Whether a cell (lattice vectors as rows) is a box with its sides along x, y and z."""
    cell = np.asarray(cell, np.float64).reshape(3, 3)
    return bool(_along_axes(cell) and np.diag(cell).min() > 0.0)


def standard_cell(cell):
    """(H, Q): the cell (lattice vectors as rows) in standard form, and the rotation that takes
    the structure there: positions r (rows) become r @ Q, and what the engine returns for them,
    forces f, are f @ Q.T for the structure as given. Q is None where the cell is in standard form
    already. A left-handed cell is taken with its three vectors reversed (the same lattice), so
    that Q is a proper rotation. Raises for a box along x, y and z with a side that is not positive:
    a mistake rather than a lattice."""
    cell = np.asarray(cell, np.float64).reshape(3, 3)
    positive = np.diag(cell).min() > 0.0
    if _along_axes(cell) and not positive:
        raise ValueError("the box's sides must be positive")
    if positive and np.abs(np.triu(cell, 1)).max() <= TILT_TOL:
        return np.tril(cell), None
    if np.linalg.det(cell) < 0.0:
        cell = -cell
    Q, R = np.linalg.qr(cell.T)               # cell = R.T @ Q.T, R.T lower triangular
    sign = np.where(np.diag(R) < 0.0, -1.0, 1.0)
    return np.tril(R.T * sign), Q * sign


def spans_xy(cell):
    """Whether a and b lie in the xy plane, the one semi-isotropic NPT scales as a whole."""
    return bool(np.abs(np.asarray(cell, np.float64).reshape(3, 3)[:2, 2]).max() <= 1e-6)


def reduced(H):
    """A standard cell with its tilts reduced: |xy|, |xz| <= Lx / 2 and |yz| <= Ly / 2 (a tilt of
    a half, as hexagonal cells have, stays as it is given)."""
    H = np.array(H, np.float64)

    def times(tilt, side):
        return 0.0 if abs(tilt) <= (0.5 + 1e-6) * side else np.round(tilt / side)
    H[1] -= times(H[1, 0], H[0, 0]) * H[0]
    H[2] -= times(H[2, 1], H[1, 1]) * H[1]
    H[2] -= times(H[2, 0], H[0, 0]) * H[0]
    return H


def box_numbers(H):
    """The engine's numbers for a cell in standard form, its tilts reduced: three sides, or six
    where one is tilted."""
    H = reduced(H)
    tilts = [float(H[1, 0]), float(H[2, 0]), float(H[2, 1])]
    return [float(v) for v in np.diag(H)] + (tilts if max(map(abs, tilts)) > TILT_TOL else [])


def numbers_of(cell):
    """The engine's numbers for a cell (rows) of any shape and orientation."""
    return box_numbers(standard_cell(cell)[0])


def wrapped(positions, cell):
    """Positions (rows, A) moved into the cell (rows)."""
    if is_orthorhombic(cell):
        return np.mod(positions, np.diag(cell))
    frac = np.linalg.solve(np.asarray(cell, np.float64).T, np.asarray(positions, np.float64).T).T
    return positions - np.floor(frac) @ cell


def box_matrix(L):
    """The lattice vectors (rows) of the engine's three or six numbers."""
    L = np.asarray(L, np.float64).reshape(-1)
    H = np.diag(L[:3])
    if L.size == 6:
        H[1, 0], H[2, 0], H[2, 1] = L[3:]
    return H


def widths(L):
    """The distances between opposite faces of the box of the engine's three or six numbers (traced
    ones too): the sides of an orthorhombic one."""
    if len(L) == 3:
        return tuple(L)
    Lx, Ly, Lz, xy, xz, yz = L
    b, c = yz / (Ly * Lz), (xy * yz - xz * Ly) / (Lx * Ly * Lz)
    return (1.0 / Lx ** 2 + (xy / (Lx * Ly)) ** 2 + c * c) ** -0.5, (1.0 / Ly ** 2 + b * b) ** -0.5, Lz
