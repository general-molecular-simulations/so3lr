"""Holonomic constraints for SO3LR-Flash MD: rigid water (SETTLE) and X-H bond lengths (RATTLE).

``constraints: none | h_bonds | water | h_bonds_water`` (default ``none``: flexible, jax-md's
integrators unchanged). With constraints the flash engine runs velocity-Verlet / g-BAOAB /
r-RESPA integrators with analytical Miyamoto-Kollman SETTLE for rigid waters and unrolled
cluster M-SHAKE / RATTLE (Andersen 1983; Krautler et al. 2001) for X-H clusters: positions are
corrected along the bond vectors at the start of the step, the half-step momenta with them,
and the momenta at the end of the step are projected in one direct linear solve per cluster so
that every constrained bond length stays constant. Neither position nor velocity projections
use a dynamic ``while_loop``, so XLA fuses each projection without device-host synchronization.

Topology. SO3LR has none, so it is found once at the start: each hydrogen is bonded to its
nearest heavy atom within ``H_BOND_CUTOFF``; a water is an oxygen with exactly two such
hydrogens and no other covalent neighbour. ``h_bonds`` constrains every X-H bond (water O-H
too, its angle stays flexible), ``water`` makes the waters rigid (O-H, O-H and H-H) and leaves
everything else flexible, ``h_bonds_water`` does both. The constraints of one heavy atom and its
hydrogens (or of one water) form a cluster that shares no atom with any other, so every cluster
is solved on its own: symmetric rigid waters analytically in closed form via zero-trig SETTLE
(Miyamoto & Kollman 1992), other clusters by unrolled Newton M-SHAKE (quadratic convergence to
machine precision in 5-8 steps), and momenta by one direct solve of the linear velocity
constraints. Bond vectors take the minimum image in an orthorhombic periodic box.

Lengths. The constrained lengths are SO3LR's own thermal averages (``LENGTHS``), not those of
the structure: the mean O-H and H-H of flexible water, and the mean X-H of a solvated peptide in
unconstrained MD with the model named there, by the heavy atom's element and number of bonded
neighbours (e.g. C4 sp3, C3 aromatic, N4 ammonium), the element's mean for other neighbour
counts. An element missing from the table (e.g. S) takes the mean of the starting structure,
with a warning.

Degrees of freedom. 3N - N_constraints - 3 (the total momentum is zero and stays so): the
Nose-Hoover chain, the reported temperature and the initial velocities use it.

NPT. jax-md's MTK step has no place for the constraint forces (their virial) or for keeping
bond lengths when the box scales, so constrained NPT uses a Monte Carlo barostat (Chow &
Ferguson 1995; Aqvist et al. 2004, as OpenMM's MonteCarloBarostat) on top of the constrained
Nose-Hoover step: every ``mc_barostat_interval`` steps a random volume change scales the box and
every molecule's centre of mass (molecules translate rigidly, so constraints are kept), and is
accepted with min(1, exp(-(dU + P dV - N_mol kT ln(V'/V)) / kT)). The largest volume change
adapts to keep the acceptance between 25 and 75 %.

Proton transfer is impossible with X-H constraints (the bond cannot break).

References:
  - RATTLE: Andersen, J. Comput. Phys. 52, 24 (1983),
    https://doi.org/10.1016/0021-9991(83)90014-1
  - SETTLE: Miyamoto & Kollman, J. Comput. Chem. 13, 952 (1992),
    https://doi.org/10.1002/jcc.540130805
  - M-SHAKE: Kräutler, van Gunsteren & Hünenberger, J. Comput. Chem. 22, 501 (2001),
    https://doi.org/10.1002/1096-987X%2820010415%2922:5%3C501::AID-JCC1021%3E3.0.CO;2-V
  - Constrained Langevin (g-BAOAB): Leimkuhler & Matthews, Proc. R. Soc. A 472, 20160138 (2016),
    https://doi.org/10.1098/rspa.2016.0138
  - Monte Carlo barostat: Chow & Ferguson, Comput. Phys. Commun. 91, 283 (1995),
    https://doi.org/10.1016/0010-4655(95)00059-O;
    Åqvist, Wennerström, Nervall, Bjelic & Brandsdal, Chem. Phys. Lett. 384, 288 (2004),
    https://doi.org/10.1016/j.cplett.2003.12.039
"""
import dataclasses
import logging
import math

import jax.numpy as jnp
import jax_md
import numpy as np
from jax import lax, random
from jax_md import dataclasses as jdc

from so3lr.md_settings_validation import CONSTRAINT_MODES as MODES  # noqa: F401
from so3lr.md_settings_validation import normalize_constraints as normalize_mode
from so3lr.md_settings_validation import normalize_npt_barostat as barostat_for  # noqa: F401

from .respa import (
    nose_hoover_chain as nose_hoover_fns,
    respa_nve as _respa_nve,
    respa_nvt_langevin as _respa_nvt_langevin,
    respa_nvt_nose_hoover as _respa_nvt_nose_hoover,
    respa_vv as _respa_vv,
)

logger = logging.getLogger("SO3LR")

# a hydrogen is bonded to its nearest heavy atom closer than this (A)
H_BOND_CUTOFF = 1.3
# heavy atoms are bonded (for water detection and molecules) closer than this times the sum of
# their covalent radii; alkali and alkaline-earth ions bond to nothing
COVALENT_MULT = 1.15
IONS = {3, 11, 19, 37, 55, 4, 12, 20, 38, 56}
# relative tolerance on |r|^2 - d^2, unrolled M-SHAKE iteration counts (quadratic convergence),
# and the error past which a step counts as failed (positions NaN: the dynamics diverged)
TOLERANCE = {np.dtype(np.float64): 1e-10, np.dtype(np.float32): 1e-6}
MSHAKE_ITERATIONS = {np.dtype(np.float64): 8, np.dtype(np.float32): 5}
PROJECT_ITERATIONS = 12
MAX_ITERATIONS = 50              # kept for error-message compatibility
FAIL_TOLERANCE = 1e-4
MC_INITIAL_SCALE = 0.01          # largest relative volume change of the first MC moves
MC_ADAPT_EVERY = 10              # MC moves between adaptations of the largest volume change

# Constrained lengths (A): thermal averages of the model in unconstrained (flexible) MD.
# water: <r(O-H)> = 0.9766 and <HOH> = 106.01 deg -> H-H of the mean geometry,
# 2 <r(O-H)> sin(<HOH>/2) = 1.5601 (<r(H-H)> itself is 1.5586), from 512 flexible waters, NVT
# 300 K, 0.5 fs, 18 ps (after 2 ps). X-H: <r(X-H)> of the CLN025 peptide (YYDPETGTWY, 166 atoms)
# in 2,025 waters + ions, NPT (MTK) 322 K, 0.5 fs, 35 ps (after 5 ps), keyed by the heavy atom's
# element and its number of bonded neighbours (C4: sp3, 39 bonds; C3: aromatic, 17; N3: amide and
# indole, 9; N4: the ammonium N-terminus, 3; O2: Tyr/Thr hydroxyl, 5), with the element's mean
# over all of them as the fallback (C 56, N 12, O 5 bonds). Statistical errors are below 0.001 A;
# an NVE run from the same state agrees to 0.001 A. Measured 2026-12-04 with so3lr-tauri-m-2606;
# the other models use these values (logged) unless an entry of their own is added. No S-H was
# measured: an S-H bond takes the starting structure's mean length, with a warning.
REFERENCE_MODEL = "so3lr-tauri-m-2606"
LENGTHS = {
    "so3lr-tauri-m-2606": {
        "water": (0.9766, 1.5601),
        "C": 1.0929, "C4": 1.0954, "C3": 1.0872,
        "N": 1.0239, "N3": 1.0183, "N4": 1.0406,
        "O": 0.9840, "O2": 0.9840,
    },
}


def table_for(model):
    """(the length table for model, the model it was measured with)."""
    name = str(model or REFERENCE_MODEL)
    for key in LENGTHS:
        if name == key or name.startswith(key):
            return LENGTHS[key], key
    return LENGTHS[REFERENCE_MODEL], REFERENCE_MODEL


# ---- topology (numpy, once) ------------------------------------------------------------

def _wrapped(R, box):
    R = np.mod(R, box)
    return np.where(R >= box, 0.0, R)


def _tree(R, box):
    from scipy.spatial import cKDTree
    return cKDTree(_wrapped(R, box), boxsize=box) if box is not None else cKDTree(R)


def _min_image(d, box):
    return d if box is None else d - box * np.round(d / box)


def _heavy_bonds(numbers, R, box):
    """Covalent bonds between heavy atoms (no ions): index pairs (i < j)."""
    from ase.data import covalent_radii
    heavy = np.where(numbers != 1)[0]
    if len(heavy) < 2:
        return np.zeros((0, 2), np.int64)
    rc = covalent_radii[numbers]
    reach = min(2 * COVALENT_MULT * float(rc[heavy].max()), 3.5)
    pairs = _tree(R[heavy], box).query_pairs(r=reach, output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros((0, 2), np.int64)
    i, j = heavy[pairs[:, 0]], heavy[pairs[:, 1]]
    d = np.linalg.norm(_min_image(R[i] - R[j], box), axis=1)
    ions = np.isin(numbers[i], list(IONS)) | np.isin(numbers[j], list(IONS))
    keep = (d < COVALENT_MULT * (rc[i] + rc[j])) & ~ions
    return np.stack([i[keep], j[keep]], 1)


class Topology:
    """Bonds of a structure as far as constraints and the MC barostat need them: each hydrogen's
    heavy atom, the waters, the heavy-atom bonds and the molecules (connected components)."""

    def __init__(self, numbers, positions, box=None):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import breadth_first_order, connected_components
        numbers = np.asarray(numbers)
        R = np.asarray(positions, np.float64)
        box = None if box is None else np.asarray(box, np.float64).reshape(-1)[:3]
        self.n, self.numbers, self.box = len(numbers), numbers, box
        H = np.where(numbers == 1)[0]
        heavy = np.where(numbers != 1)[0]
        self.h_parent = np.full(self.n, -1, np.int64)
        if len(H) and len(heavy):
            dist, j = _tree(R[heavy], box).query(_wrapped(R[H], box) if box is not None else R[H], k=1,
                                                 distance_upper_bound=H_BOND_CUTOFF)
            ok = np.isfinite(dist)
            self.h_parent[H[ok]] = heavy[j[ok]]
        self.loose_h = H[self.h_parent[H] < 0]
        self.heavy_bonds = _heavy_bonds(numbers, R, box)
        degree = np.bincount(self.heavy_bonds.reshape(-1), minlength=self.n)
        hs = {}
        for h in H[self.h_parent[H] >= 0]:
            hs.setdefault(int(self.h_parent[h]), []).append(int(h))
        self.hydrogens = {x: sorted(v) for x, v in sorted(hs.items())}
        # neighbours of each atom (heavy-atom bonds and hydrogens): the length table's key
        self.neighbours = degree + np.bincount(self.h_parent[self.h_parent >= 0], minlength=self.n)
        self.waters = np.array([[x] + v for x, v in self.hydrogens.items()
                                if numbers[x] == 8 and len(v) == 2 and degree[x] == 0], np.int64).reshape(-1, 3)
        # molecules: connected components of all bonds, each with a BFS tree (parent of each atom,
        # the root its own) for unwrapping across the box (MC barostat)
        xh = np.stack([self.h_parent[H[self.h_parent[H] >= 0]], H[self.h_parent[H] >= 0]], 1) \
            if len(H) else np.zeros((0, 2), np.int64)
        edges = np.concatenate([self.heavy_bonds, xh.astype(np.int64)], 0)
        adj = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(self.n, self.n)).tocsr()
        self.n_molecules, self.molecule = connected_components(adj, directed=False)
        self.parent = np.arange(self.n)
        self.depth = 0
        roots = np.unique(self.molecule, return_index=True)[1]
        for r in roots:
            order, pred = breadth_first_order(adj, int(r), directed=False, return_predecessors=True)
            if len(order) > 1:
                self.parent[order[1:]] = pred[order[1:]]
                level = np.zeros(self.n, np.int64)
                for a in order[1:]:
                    level[a] = level[pred[a]] + 1
                self.depth = max(self.depth, int(level[order].max()))


class _Group:
    """Clusters of one shape (atoms per cluster, constraint pairs), solved together."""

    def __init__(self, name, atoms, pairs, lengths, masses, dtype):
        atoms = np.asarray(atoms, np.int64)
        A, C = atoms.shape[1], len(pairs)
        inc = np.zeros((A, C))
        for l, (a, b) in enumerate(pairs):
            inc[a, l], inc[b, l] = 1.0, -1.0
        m_cl = np.asarray(masses, np.float64)[atoms]
        inv_m = 1.0 / m_cl
        B = np.einsum("ak,al,ga->gkl", inc, inc, inv_m)
        self.name, self.count, self.C = name, len(atoms), C
        self.lengths = np.asarray(lengths, np.float64)
        self.idx = jnp.asarray(atoms, jnp.int32)
        self.ia = jnp.asarray(atoms[:, [p[0] for p in pairs]], jnp.int32)
        self.ib = jnp.asarray(atoms[:, [p[1] for p in pairs]], jnp.int32)
        self.inc = jnp.asarray(inc, dtype)
        self.B = jnp.asarray(B, dtype)
        self.d = jnp.asarray(self.lengths, dtype)
        self.d2 = jnp.asarray(self.lengths ** 2, dtype)
        # Closed-form Miyamoto-Kollman SETTLE applies whenever every water triangle in the group
        # has symmetric O-H lengths and symmetric H masses (m_H1 == m_H2).
        self.settle = None
        if (name == "water" and A == 3 and C == 3
                and np.allclose(self.lengths[:, 0], self.lengths[:, 1], rtol=0, atol=1e-12)
                and np.allclose(m_cl[:, 1], m_cl[:, 2], rtol=0, atol=1e-9)):
            m_a = m_cl[:, 0]
            m_b = 0.5 * (m_cl[:, 1] + m_cl[:, 2])
            m_tot = m_a + 2.0 * m_b
            r_c = 0.5 * self.lengths[:, 2]
            h = np.sqrt(np.maximum(self.lengths[:, 0] ** 2 - r_c ** 2, 1e-12))
            self.settle = (
                jnp.asarray(m_a, dtype),
                jnp.asarray(m_b, dtype),
                jnp.asarray(m_a / m_tot, dtype),
                jnp.asarray(m_b / m_tot, dtype),
                jnp.asarray(2.0 * (m_b / m_tot) * h, dtype),
                jnp.asarray((m_a / m_tot) * h, dtype),
                jnp.asarray(r_c, dtype),
            )


def _solve(A, b):
    """x with A x = b for a batch of small systems (A [..., C, C], b [..., C]): Gaussian
    elimination unrolled over C, elementwise in the batch (no pivoting: the matrices are close
    to the symmetric positive definite constraint metric)."""
    C = A.shape[-1]
    a = [[A[..., i, j] for j in range(C)] for i in range(C)]
    y = [b[..., i] for i in range(C)]
    for k in range(C):
        for i in range(k + 1, C):
            f = a[i][k] / a[k][k]
            for j in range(k + 1, C):
                a[i][j] = a[i][j] - f * a[k][j]
            y[i] = y[i] - f * y[k]
    x = [None] * C
    for i in reversed(range(C)):
        s = y[i]
        for j in range(i + 1, C):
            s = s - a[i][j] * x[j]
        x[i] = s / a[i][i]
    return jnp.stack(x, -1)


def _mi(d, box):
    return d if box is None else d - box * jnp.round(d / box)


def _settle_group(g, R_ref, R_new, box, dtype):
    """Closed-form zero-trig Miyamoto-Kollman (1992) SETTLE impulse ``G_w`` ``[M, 3, 3]`` and
    worst relative squared-bond error ``err`` for symmetric rigid waters ``g.idx`` ``[M, 3]``.
    ``R_ref`` lies on the water triangle; ``R_new + G / mass`` places ``R_new`` onto the exact
    constrained geometry with zero COM shift and zero constraint torque along ``R_ref``'s bonds."""
    m_a, m_b, w_a, w_b, r_a, r_b, r_c = g.settle
    zero = jnp.asarray(0.0, dtype)
    one = jnp.asarray(1.0, dtype)
    two = jnp.asarray(2.0, dtype)
    eps_n = jnp.asarray(1e-24 if dtype == jnp.float64 else 1e-12, dtype)
    eps_c = jnp.asarray(1e-15 if dtype == jnp.float64 else 1e-7, dtype)

    X0 = R_ref[g.idx]                                       # [M, 3, 3]: [O, H1, H2]
    Xn = R_new[g.idx]
    ab0 = _mi(X0[:, 1] - X0[:, 0], box)                     # H1 - O at t
    ac0 = _mi(X0[:, 2] - X0[:, 0], box)                     # H2 - O at t
    d0 = w_b[:, None] * (ab0 + ac0)                         # COM - O at t
    a0, b0, c0 = -d0, ab0 - d0, ac0 - d0

    ab1 = _mi(Xn[:, 1] - Xn[:, 0], box)                     # unconstrained H1 - O at t + dt
    ac1 = _mi(Xn[:, 2] - Xn[:, 0], box)                     # unconstrained H2 - O at t + dt
    d1 = w_b[:, None] * (ab1 + ac1)                         # unconstrained COM - O
    a1, b1, c1 = -d1, ab1 - d1, ac1 - d1

    # Orthonormal frame (ex, ey, ez) with old water plane = (z' = 0) and a1 . ex = 0, a1 . ey >= 0
    nz = jnp.cross(ab0, ac0)
    nz2 = jnp.sum(nz * nz, axis=-1, keepdims=True)
    ez = nz * lax.rsqrt(jnp.maximum(nz2, eps_n))

    nx = jnp.cross(a1, ez)
    nx2 = jnp.sum(nx * nx, axis=-1, keepdims=True)
    nx_fb = jnp.cross(a0, ez)
    nx_use = jnp.where(nx2 > eps_n, nx, nx_fb)
    ex = nx_use * lax.rsqrt(jnp.maximum(jnp.sum(nx_use * nx_use, axis=-1, keepdims=True), eps_n))
    ey = jnp.cross(ez, ex)

    xa0, ya0 = jnp.sum(a0 * ex, -1), jnp.sum(a0 * ey, -1)
    xb0, yb0 = jnp.sum(b0 * ex, -1), jnp.sum(b0 * ey, -1)
    xc0, yc0 = jnp.sum(c0 * ex, -1), jnp.sum(c0 * ey, -1)

    ya1, za1 = jnp.sum(a1 * ey, -1), jnp.sum(a1 * ez, -1)
    xb1, yb1, zb1 = jnp.sum(b1 * ex, -1), jnp.sum(b1 * ey, -1), jnp.sum(b1 * ez, -1)
    xc1, yc1, zc1 = jnp.sum(c1 * ex, -1), jnp.sum(c1 * ey, -1), jnp.sum(c1 * ez, -1)

    raw_sphi = za1 / r_a
    ok_phi = jnp.abs(raw_sphi) < one
    sin_phi = jnp.clip(raw_sphi, -one + eps_c, one - eps_c)
    cos_phi = jnp.sqrt(jnp.maximum(one - sin_phi * sin_phi, eps_c))

    raw_spsi = (zb1 - zc1) / (two * r_c * cos_phi)
    ok_psi = jnp.abs(raw_spsi) < one
    sin_psi = jnp.clip(raw_spsi, -one + eps_c, one - eps_c)
    cos_psi = jnp.sqrt(jnp.maximum(one - sin_psi * sin_psi, eps_c))

    ya2 = r_a * cos_phi
    xb2 = -r_c * cos_psi
    yb2 = -r_b * cos_phi - r_c * sin_psi * sin_phi
    xc2 = r_c * cos_psi
    yc2 = -r_b * cos_phi + r_c * sin_psi * sin_phi

    # Zero Z' torque along old bond vectors: alpha * sin(theta) + beta * cos(theta) = gamma
    alpha = w_a * (ya0 * ya2) + w_b * (xb0 * xb2 + yb0 * yb2 + xc0 * xc2 + yc0 * yc2)
    beta = w_a * (xa0 * ya2) + w_b * (xb0 * yb2 - yb0 * xb2 + xc0 * yc2 - yc0 * xc2)
    gamma = w_a * (xa0 * ya1) + w_b * (xb0 * yb1 - yb0 * xb1 + xc0 * yc1 - yc0 * xc1)
    r2 = jnp.maximum(alpha * alpha + beta * beta, eps_n)
    ok_th = (gamma * gamma <= r2 * (one + eps_c)) & (nx2[:, 0] > eps_n) & (nz2[:, 0] > eps_n)
    s_rem = jnp.sqrt(jnp.maximum(r2 - gamma * gamma, zero))
    inv_r2 = one / r2
    sin_th = (alpha * gamma - beta * s_rem) * inv_r2
    cos_th = (alpha * s_rem + beta * gamma) * inv_r2

    xa3, ya3 = -ya2 * sin_th, ya2 * cos_th
    xb3, yb3 = xb2 * cos_th - yb2 * sin_th, xb2 * sin_th + yb2 * cos_th
    xc3, yc3 = xc2 * cos_th - yc2 * sin_th, xc2 * sin_th + yc2 * cos_th

    a3 = xa3[:, None] * ex + ya3[:, None] * ey + za1[:, None] * ez
    b3 = xb3[:, None] * ex + yb3[:, None] * ey + zb1[:, None] * ez
    c3 = xc3[:, None] * ex + yc3[:, None] * ey + zc1[:, None] * ez

    G_o = m_a[:, None] * (a3 - a1)
    G_h1 = m_b[:, None] * (b3 - b1)
    G_h2 = m_b[:, None] * (c3 - c1)
    G_w = jnp.stack([G_o, G_h1, G_h2], axis=1)

    q_oh1 = a3 - b3
    q_oh2 = a3 - c3
    q_hh = b3 - c3
    q2 = jnp.stack([jnp.sum(q_oh1 * q_oh1, -1), jnp.sum(q_oh2 * q_oh2, -1), jnp.sum(q_hh * q_hh, -1)], axis=-1)
    rel_err = jnp.abs(q2 - g.d2) / g.d2
    feasible = jnp.all(ok_phi & ok_psi & ok_th & jnp.all(jnp.isfinite(G_w), axis=(1, 2)))
    err = jnp.where(feasible, jnp.max(rel_err), jnp.asarray(jnp.inf, dtype))
    return G_w, err


class Constraints:
    """The constraints of a run: clusters grouped by shape, and the functions on them (all in the
    MD state's dtype, jit-able; box None in free space)."""

    def __init__(self, mode, topology, positions, masses, model=None, dtype=jnp.float64):
        self.mode = normalize_mode(mode)
        self.topology = topology
        self.dtype = jnp.dtype(dtype)
        self.tol = TOLERANCE.get(np.dtype(self.dtype), 1e-6)
        self.n_mshake = MSHAKE_ITERATIONS.get(np.dtype(self.dtype), 6)
        R = np.asarray(positions, np.float64)
        masses = np.asarray(masses, np.float64).reshape(-1)
        numbers, box = topology.numbers, topology.box
        table, self.table_model = table_for(model)
        self.model = model or REFERENCE_MODEL
        rigid = self.mode in ("water", "h_bonds_water")
        bonds = self.mode in ("h_bonds", "h_bonds_water")
        groups, fallback, self.lengths_used = [], {}, {}
        water_O = set(topology.waters[:, 0].tolist()) if len(topology.waters) else set()
        if rigid and len(topology.waters):
            d_oh, d_hh = table["water"]
            groups.append(_Group("water", topology.waters, [(0, 1), (0, 2), (1, 2)],
                                 np.tile([d_oh, d_oh, d_hh], (len(topology.waters), 1)), masses, self.dtype))
            self.lengths_used["water O-H"], self.lengths_used["water H-H"] = d_oh, d_hh
        if bonds:
            from ase.data import chemical_symbols
            by_n = {}
            for x, hs in topology.hydrogens.items():
                if rigid and x in water_O:
                    continue
                if len(hs) > 4:
                    raise ValueError(f"constraints: atom {x} ({chemical_symbols[numbers[x]]}) has {len(hs)} "
                                     f"hydrogens within {H_BOND_CUTOFF} A; at most 4 are supported")
                by_n.setdefault(len(hs), []).append([x] + hs)
            for n_h, clusters in sorted(by_n.items()):
                clusters = np.asarray(clusters, np.int64)
                lengths = np.zeros((len(clusters), n_h))
                for c, row in enumerate(clusters):
                    x = int(row[0])
                    sym = chemical_symbols[numbers[x]]
                    nb = int(topology.neighbours[x])
                    if x in water_O:
                        key, value = "water O-H", table["water"][0]
                    elif f"{sym}{nb}" in table:
                        key, value = f"{sym}{nb}-H", table[f"{sym}{nb}"]
                    elif sym in table:
                        key, value = f"{sym}-H", table[sym]
                    else:
                        key = f"{sym}-H"
                        if key not in fallback:
                            sel = [(int(r[0]), int(h)) for r in clusters for h in r[1:]
                                   if numbers[r[0]] == numbers[x]]
                            fallback[key] = float(np.mean([np.linalg.norm(_min_image(R[a] - R[b], box))
                                                           for a, b in sel]))
                        value = fallback[key]
                    lengths[c] = value
                    self.lengths_used[key] = value
                groups.append(_Group(f"XH{n_h}", clusters, [(0, k) for k in range(1, n_h + 1)],
                                     lengths, masses, self.dtype))
        if fallback:
            logger.warning("Constraints: no table length for " + ", ".join(
                f"{k} (the starting structure's mean, {v:.4f} A)" for k, v in fallback.items())
                + f"; the table ({self.table_model}) has water, " + ", ".join(
                f"{k}-H" for k in table if k != "water"))
        self.groups = groups
        self.n_constraints = int(sum(g.count * g.C for g in groups))
        self.n_atoms = len(numbers)

    # ---- counts and log -------------------------------------------------------------
    def dof(self, remove_com=True):
        return 3 * self.n_atoms - self.n_constraints - (3 if remove_com else 0)

    def describe(self):
        parts = [f"{g.count} {'rigid waters' if g.name == 'water' else g.name + ' clusters'} "
                 f"({g.count * g.C} constraints)" for g in self.groups]
        lengths = ", ".join(f"{k} {v:.4f}" for k, v in self.lengths_used.items())
        note = "" if self.table_model == self.model else f"; table measured with {self.table_model}"
        loose = len(self.topology.loose_h)
        return (f"Constraints: {self.mode}: {self.n_constraints} constraints in "
                f"{'; '.join(parts) or 'no clusters'}; lengths (A) {lengths or '-'}{note}; "
                f"degrees of freedom {self.dof()} (3N - {self.n_constraints} - 3)"
                + (f"; {loose} hydrogens with no heavy atom within {H_BOND_CUTOFF} A left free" if loose else ""))

    # ---- geometry -------------------------------------------------------------------
    def vectors(self, R, box):
        """Each group's bond vectors r_a - r_b, [clusters, constraints, 3], minimum image."""
        return [_mi(R[g.ia] - R[g.ib], box) for g in self.groups]

    def _scatter(self, n, parts):
        """Per-atom sum of each group's per-cluster-atom vectors [clusters, atoms, 3]."""
        out = jnp.zeros((n, 3), self.dtype)
        for g, p in zip(self.groups, parts):
            out = out.at[g.idx].add(p)
        return out

    def _mshake(self, R_ref, R_new, box, n_iter=None, groups=None):
        """Unrolled cluster Newton M-SHAKE (Kräutler et al. 2001) across ``groups`` (default
        ``self.groups``): returns list of per-group impulses ``[clusters, atoms, 3]`` and largest
        relative squared-bond error."""
        groups = self.groups if groups is None else groups
        if not groups:
            return [], jnp.zeros((), self.dtype)
        n_it = self.n_mshake if n_iter is None else int(n_iter)
        parts, err = [], jnp.zeros((), self.dtype)
        for g in groups:
            sg = _mi(R_ref[g.ia] - R_ref[g.ib], box)
            qg = _mi(R_new[g.ia] - R_new[g.ib], box)
            lam = jnp.zeros((g.count, g.C), self.dtype)
            for _ in range(n_it):
                q = qg + jnp.einsum("gkl,gl,glx->gkx", g.B, lam, sg)
                sig = jnp.sum(q * q, -1) - g.d2
                J = 2.0 * g.B * jnp.einsum("gkx,glx->gkl", q, sg)
                lam = lam + _solve(J, -sig)
            q = qg + jnp.einsum("gkl,gl,glx->gkx", g.B, lam, sg)
            sig = jnp.sum(q * q, -1) - g.d2
            ok = jnp.all(jnp.isfinite(lam)) & jnp.all(jnp.isfinite(sig))
            g_err = jnp.where(ok, jnp.max(jnp.abs(sig) / g.d2), jnp.asarray(jnp.inf, self.dtype))
            err = jnp.maximum(err, g_err)
            parts.append(jnp.einsum("al,gl,glx->gax", g.inc, lam, sg))
        return parts, err

    def shake(self, R_ref, R_new, box, *, use_settle=True):
        """Position constraint impulse ``G`` ``[N, 3]`` with ``R_new + G / m`` on the constraints
        (``G`` along the bonds of ``R_ref``; the momenta change by ``G / dt``), and the largest
        relative squared-bond error left. Symmetric rigid waters use analytical closed-form SETTLE
        (when ``use_settle=True``); X-H clusters use unrolled Newton M-SHAKE."""
        n = R_new.shape[0]
        if not self.groups:
            return jnp.zeros_like(R_new), jnp.zeros((), self.dtype)
        parts, err = [], jnp.zeros((), self.dtype)
        mshake_groups = []
        for g in self.groups:
            if use_settle and g.settle is not None:
                G_w, w_err = _settle_group(g, R_ref, R_new, box, self.dtype)
                parts.append((g, G_w))
                err = jnp.maximum(err, w_err)
            else:
                mshake_groups.append(g)
        if mshake_groups:
            ms_parts, ms_err = self._mshake(R_ref, R_new, box, groups=mshake_groups)
            for g, p in zip(mshake_groups, ms_parts):
                parts.append((g, p))
            err = jnp.maximum(err, ms_err)
        out = jnp.zeros((n, 3), self.dtype)
        for g, p in parts:
            out = out.at[g.idx].add(p)
        return out, err

    def project_positions(self, R, mass, box):
        """R moved onto the constraints (mass-weighted, along R's own bonds), not wrapped.
        Uses unrolled M-SHAKE so arbitrary off-manifold starting structures (e.g. flexible water
        before step 0) converge onto the target lengths."""
        if not self.groups:
            return R, jnp.zeros((), self.dtype)
        parts, err = self._mshake(R, R, box, n_iter=PROJECT_ITERATIONS)
        return R + self._scatter(R.shape[0], parts) / mass, err

    def project_momenta(self, R, P, mass, box):
        """P with every constrained bond's length constant (RATTLE's velocity step): the
        smallest change in kinetic-energy metric, one direct solve per cluster."""
        if not self.groups:
            return P
        v = P / mass
        parts = []
        for g, q in zip(self.groups, self.vectors(R, box)):
            w = v[g.ia] - v[g.ib]
            A = g.B * jnp.einsum("gkx,glx->gkl", q, q)
            mu = _solve(A, -jnp.sum(q * w, -1))
            parts.append(jnp.einsum("al,gl,glx->gax", g.inc, mu, q))
        return P + self._scatter(P.shape[0], parts)

    def violation(self, R, P, mass, box):
        """(largest |r - d| / d, largest |r_hat . (v_a - v_b)| / rms |v_a - v_b|): the position
        and velocity constraints' errors."""
        if not self.groups:
            return jnp.zeros((), self.dtype), jnp.zeros((), self.dtype)
        v = P / mass
        dr, dv, ww = [], [], []
        for g, q in zip(self.groups, self.vectors(R, box)):
            r = jnp.linalg.norm(q, axis=-1)
            w = v[g.ia] - v[g.ib]
            dr.append(jnp.max(jnp.abs(r - g.d) / g.d))
            dv.append(jnp.max(jnp.abs(jnp.sum(q * w, -1)) / r))
            ww.append(jnp.mean(jnp.sum(w * w, -1)))
        rms = jnp.sqrt(jnp.mean(jnp.stack(ww))) + 1e-30
        return jnp.max(jnp.stack(dr)), jnp.max(jnp.stack(dv)) / rms

    def lengths_now(self, R, box):
        """Mean and largest deviation of the constrained lengths at R, per group (numpy, for logs)."""
        out = {}
        for g, q in zip(self.groups, self.vectors(jnp.asarray(R, self.dtype), box)):
            r = np.asarray(jnp.linalg.norm(q, axis=-1))
            out[g.name] = (float(np.max(np.abs(r - g.lengths))), r.mean(0).tolist())
        return out


# ---- the integrators -----------------------------------------------------------------

def _wrap(R, box):
    return R if box is None else jnp.mod(R, box)


def _momenta(key, R, mass, kT, momenta):
    """Momenta as jax-md draws them (Maxwell-Boltzmann at kT, the mean removed) unless given."""
    if momenta is None:
        p = jnp.sqrt(mass * kT) * random.normal(key, R.shape, dtype=R.dtype)
        return p - jnp.mean(p, axis=0, keepdims=True)
    return jnp.asarray(momenta, R.dtype)


def _no_com(P, mass):
    return P - mass * (jnp.sum(P, 0) / jnp.sum(mass * jnp.ones_like(P[:, :1])))


def _mass(mass, R):
    m = jnp.asarray(mass, R.dtype)
    return m.reshape(-1, 1) if m.ndim == 1 else m


def _langevin_extra(remove_com):
    if any(f.name == "fix_center_of_mass" for f in dataclasses.fields(jax_md.simulate.NVTLangevinState)):
        return {"fix_center_of_mass": bool(remove_com)}
    return {}


def rattle_vv(cons, force, dt, R, P, F, mass, box):
    """One velocity-Verlet step with SETTLE/RATTLE: (R', P', force(R') output, extra). force(R')
    returns (F', extra)."""
    P = P + 0.5 * dt * F
    Ru = R + dt * P / mass
    G, err = cons.shake(R, Ru, box)
    R1 = _wrap(Ru + G / mass, box)
    R1 = jnp.where(err <= FAIL_TOLERANCE, R1, jnp.nan)      # NaN (also for NaN err): diverged
    P = P + G / dt
    F1, extra = force(R1)
    P = P + 0.5 * dt * F1
    return R1, cons.project_momenta(R1, P, mass, box), F1, extra


def _given_or(force_fn, kwargs):
    """force(R) -> (F, None) from force_fn, or the F passed (a step run in two calls)."""
    def force(R):
        return force_fn(R, **kwargs), None
    return force


def nve(force_fn, cons, dt, box):
    """Constrained NVE (velocity Verlet + SETTLE/RATTLE): (init_fn, apply_fn) on jax-md's NVEState."""
    dt = jnp.asarray(dt, cons.dtype)

    def init_fn(key, R, kT, mass, momenta=None, **kwargs):
        mass = _mass(mass, R)
        P = _no_com(_momenta(key, R, mass, kT, momenta), mass)
        P = cons.project_momenta(R, P, mass, box)
        F = kwargs.pop("F", None)
        F = force_fn(R, **kwargs) if F is None else jnp.asarray(F, R.dtype)
        return jax_md.simulate.NVEState(R, P, F, mass)

    def apply_fn(state, **kwargs):
        R, P, F, _ = rattle_vv(cons, _given_or(force_fn, kwargs), dt, state.position, state.momentum,
                               state.force, state.mass, box)
        return state.set(position=R, momentum=P, force=F)
    return init_fn, apply_fn


def _kinetic(P, mass):
    return jax_md.quantity.kinetic_energy(momentum=P, mass=mass)


def nvt_nose_hoover(force_fn, cons, dt, kT, box, chain_length=3, chain_steps=2, sy_steps=3, tau=None):
    """Constrained NVT with Nose-Hoover chain on 3N - N_c - 3 degrees of freedom:
    (init_fn, apply_fn) on jax-md's NVTNoseHooverState (restart files unchanged)."""
    dt = jnp.asarray(dt, cons.dtype)
    tau = dt * 100 if tau is None else tau
    chain = nose_hoover_fns(dt, chain_length, chain_steps, sy_steps, tau)
    dof = cons.dof()

    def init_fn(key, R, kT=kT, mass=1.0, momenta=None, **kwargs):
        mass = _mass(mass, R)
        P = _no_com(_momenta(key, R, mass, kT, momenta), mass)
        P = cons.project_momenta(R, P, mass, box)
        F = kwargs.pop("F", None)
        F = force_fn(R, **kwargs) if F is None else jnp.asarray(F, R.dtype)
        return jax_md.simulate.NVTNoseHooverState(R, P, F, mass,
                                                  chain.initialize(dof, _kinetic(P, mass), kT))

    def apply_fn(state, **kwargs):
        _kT = kwargs.pop("kT", kT)
        c = chain.update_mass(state.chain, _kT)
        P, c = chain.half_step(state.momentum, c, _kT)
        R, P, F, _ = rattle_vv(cons, _given_or(force_fn, kwargs), dt, state.position, P, state.force,
                               state.mass, box)
        c = c.set(kinetic_energy=_kinetic(P, state.mass))
        P, c = chain.half_step(P, c, _kT)
        return state.set(position=R, momentum=P, force=F, chain=c)
    return init_fn, apply_fn


def with_dof(state, dof, refresh_ke=False):
    """A Nose-Hoover state whose chain counts dof degrees of freedom (a restart written by a run
    with another count, e.g. without constraints), caching the current kinetic energy where the
    count or (refresh_ke) the momenta changed; else the state as it is."""
    c = state.chain
    old = int(np.asarray(c.degrees_of_freedom))
    if old == dof and not refresh_ke and isinstance(c.degrees_of_freedom, int):
        return state
    if old != dof:
        logger.info(f"Thermostat degrees of freedom {old} -> {dof}")
    ke = _kinetic(state.momentum, state.mass)
    c = jax_md.simulate.NoseHooverChain(c.position, c.momentum, c.mass, c.tau, ke, int(dof))
    return state.set(chain=c)


def nvt_langevin(force_fn, cons, dt, kT, box, gamma, remove_com=True):
    """Constrained Langevin (g-BAOAB, Leimkuhler & Matthews 2016, one SETTLE/SHAKE per drift):
    the momenta are projected after each kick, drift and the friction-noise step; with remove_com
    the total momentum is removed after the noise. jax-md's NVTLangevinState."""
    dt = jnp.asarray(dt, cons.dtype)
    h = 0.5 * dt
    extra_kw = _langevin_extra(remove_com)

    def drift(R, P, mass):
        Ru = R + h * P / mass
        G, err = cons.shake(R, Ru, box)
        R1 = jnp.where(err <= FAIL_TOLERANCE, _wrap(Ru + G / mass, box), jnp.nan)
        return R1, cons.project_momenta(R1, P + G / h, mass, box)

    def init_fn(key, R, kT=kT, mass=1.0, momenta=None, **kwargs):
        mass = _mass(mass, R)
        key, split = random.split(key)
        P = _momenta(split, R, mass, kT, momenta)
        P = _no_com(P, mass) if remove_com else P
        P = cons.project_momenta(R, P, mass, box)
        F = kwargs.pop("F", None)
        F = force_fn(R, **kwargs) if F is None else jnp.asarray(F, R.dtype)
        return jax_md.simulate.NVTLangevinState(R, P, F, mass, key, **extra_kw)

    def apply_fn(state, **kwargs):
        _kT = kwargs.pop("kT", kT)
        R, mass = state.position, state.mass
        P = cons.project_momenta(R, state.momentum + h * state.force, mass, box)
        R, P = drift(R, P, mass)
        c1 = jnp.exp(-gamma * dt)
        c2 = jnp.sqrt(_kT * (1 - c1 ** 2))
        key, split = random.split(state.rng)
        P = c1 * P + c2 * jnp.sqrt(mass) * random.normal(split, P.shape, dtype=P.dtype)
        P = _no_com(P, mass) if remove_com else P
        P = cons.project_momenta(R, P, mass, box)
        R, P = drift(R, P, mass)
        F = force_fn(R, **kwargs)
        P = cons.project_momenta(R, P + h * F, mass, box)
        return state.set(position=R, momentum=P, force=F, rng=key)
    return init_fn, apply_fn


# ---- Monte Carlo barostat ------------------------------------------------------------

@jdc.dataclass
class MCNPTState:
    """Constrained Nose-Hoover dynamics in a box that Monte Carlo moves change: Cartesian
    positions (wrapped), the box sides, the energy at the positions (for the MC acceptance),
    the barostat's random key, its largest relative volume change and move counters (the window
    since the last adaptation, and the run's total), and the step count (MC moves every
    interval steps)."""
    position: jnp.ndarray
    momentum: jnp.ndarray
    force: jnp.ndarray
    mass: jnp.ndarray
    chain: jax_md.simulate.NoseHooverChain
    box: jnp.ndarray
    energy: jnp.ndarray
    rng: jnp.ndarray
    mc_scale: jnp.ndarray
    mc_window: jnp.ndarray          # [tries, accepted] since the last adaptation
    mc_total: jnp.ndarray           # [tries, accepted] in total
    step: jnp.ndarray

    def set(self, **kwargs):
        return jdc.replace(self, **kwargs)


class Molecules:
    """Rigid translation of every molecule (MC volume moves): each atom unwrapped across the box
    along its molecule's bond tree (pointer jumping), molecule centres of mass scaled with the
    box."""

    def __init__(self, topology, masses, dtype):
        self.n_molecules = int(topology.n_molecules)
        self.mol = jnp.asarray(topology.molecule, jnp.int32)
        self.parent = jnp.asarray(topology.parent, jnp.int32)
        self.jumps = max(1, int(math.ceil(math.log2(topology.depth + 1))) + 1)
        m = np.asarray(masses, np.float64).reshape(-1)
        self.m = jnp.asarray(m, dtype)[:, None]
        self.M = jnp.asarray(np.bincount(topology.molecule, weights=m, minlength=self.n_molecules), dtype)[:, None]

    def unwrapped(self, R, box):
        acc = _mi(R - R[self.parent], box)          # from the parent (the root: zero)
        anc = self.parent
        for _ in range(self.jumps):
            acc = acc + acc[anc]
            anc = anc[anc]
        return R[anc] + acc

    def scaled(self, R, box, new_box):
        U = self.unwrapped(R, box)
        com = jnp.zeros((self.n_molecules, 3), R.dtype).at[self.mol].add(self.m * U) / self.M
        return jnp.mod(U - com[self.mol] + com[self.mol] * (new_box / box), new_box)


def mc_npt(energy_fn, cons, mols, dt, kT, pressure, interval,
           chain_length=3, chain_steps=2, sy_steps=3, tau=None):
    """Constrained NPT with the Monte Carlo barostat (Chow & Ferguson 1995; Åqvist et al. 2004):
    ``(init_fn, apply_fn, trial_fn, decide_fn)``. ``apply_fn(st)`` runs one Nose-Hoover +
    SETTLE/RATTLE step in ``st.box`` (with ``F, E`` when given, for two-call steps; else
    ``energy_fn(R, box) -> (e, F, ok)``). Every ``interval`` steps the caller proposes a volume
    move with ``trial_fn(st) -> (st, box1, R1, dV, logu)``, evaluates ``(E1, F1)`` at
    ``(R1, box1)``, and calls ``decide_fn(st, box1, R1, dV, logu, E1, F1)``, which accepts or
    rejects the move and adapts the move size."""
    dt = jnp.asarray(dt, cons.dtype)
    tau = dt * 100 if tau is None else tau
    chain = nose_hoover_fns(dt, chain_length, chain_steps, sy_steps, tau)
    dof = cons.dof()

    def init_fn(key, R, box, mass, E, F, momenta=None):
        mass = _mass(mass, R)
        key, split = random.split(key)
        P = _no_com(_momenta(split, R, mass, kT, momenta), mass)
        P = cons.project_momenta(R, P, mass, box)
        z = jnp.zeros((2,), jnp.int32)
        return MCNPTState(R, P, F, mass, chain.initialize(dof, _kinetic(P, mass), kT), jnp.asarray(box, R.dtype),
                          jnp.asarray(E, R.dtype), key, jnp.asarray(MC_INITIAL_SCALE, R.dtype), z, z,
                          jnp.zeros((), jnp.int32))

    def apply_fn(st, F=None, E=None):
        box = st.box

        def force(R):
            if F is not None:
                return F.astype(R.dtype), jnp.asarray(E, R.dtype)
            e, f, ok = energy_fn(R, box)
            return jnp.where(ok, f, jnp.nan).astype(R.dtype), jnp.where(ok, e, jnp.nan).astype(R.dtype)
        c = chain.update_mass(st.chain, kT)
        P, c = chain.half_step(st.momentum, c, kT)
        R, P, F1, E1 = rattle_vv(cons, force, dt, st.position, P, st.force, st.mass, box)
        c = c.set(kinetic_energy=_kinetic(P, st.mass))
        P, c = chain.half_step(P, c, kT)
        return st.set(position=R, momentum=P, force=F1, chain=c, energy=E1, step=st.step + 1)

    def trial_fn(st):
        key, k1, k2 = random.split(st.rng, 3)
        V = jnp.prod(st.box)
        dV = st.mc_scale * V * random.uniform(k1, (), st.box.dtype, -1.0, 1.0)
        box1 = st.box * ((V + dV) / V) ** (1.0 / 3.0)
        R1 = mols.scaled(st.position, st.box, box1)
        logu = jnp.log(random.uniform(k2, (), st.box.dtype))
        return st.set(rng=key), box1, R1, dV, logu

    def decide_fn(st, box1, R1, dV, logu, E1, F1):
        V = jnp.prod(st.box)
        dH = (E1 - st.energy) + pressure * dV - mols.n_molecules * kT * jnp.log((V + dV) / V)
        ok = jnp.isfinite(E1) & jnp.all(jnp.isfinite(F1))
        accept = ok & (logu < -dH / kT)
        st = st.set(position=jnp.where(accept, R1, st.position), force=jnp.where(accept, F1, st.force),
                    box=jnp.where(accept, box1, st.box), energy=jnp.where(accept, E1, st.energy))
        a = accept.astype(jnp.int32)
        win = st.mc_window + jnp.stack([jnp.ones((), jnp.int32), a])
        tot = st.mc_total + jnp.stack([jnp.ones((), jnp.int32), a])
        adapt = win[0] >= MC_ADAPT_EVERY
        frac = win[1] / jnp.maximum(win[0], 1)
        scale = jnp.where(adapt & (frac < 0.25), st.mc_scale / 1.1,
                          jnp.where(adapt & (frac > 0.75), jnp.minimum(st.mc_scale * 1.1, 0.3), st.mc_scale))
        win = jnp.where(adapt, jnp.zeros_like(win), win)
        return st.set(mc_scale=scale, mc_window=win, mc_total=tot), accept
    return init_fn, apply_fn, trial_fn, decide_fn


def mc_invariant(st, kT, pressure):
    """The Nose-Hoover chain's extended energy plus P V (conserved between MC moves only)."""
    ke = _kinetic(st.momentum, st.mass)
    c = st.chain
    h = st.energy + ke + c.momentum[0] ** 2 / (2 * c.mass[0]) + c.degrees_of_freedom * kT * c.position[0]
    h = h + jnp.sum(c.momentum[1:] ** 2 / (2 * c.mass[1:]) + kT * c.position[1:])
    return h + pressure * jnp.prod(st.box)


# ---- symplectic single-VJP r-RESPA (flexible and SETTLE/RATTLE-constrained) ----------

def respa_vv(cons, eval_fast, eval_comb, dt, n_respa, R, P, F_comb, mass, box, carry,
             fail_tolerance=FAIL_TOLERANCE):
    return _respa_vv(eval_fast, eval_comb, dt, n_respa, R, P, F_comb, mass, box, carry,
                     cons=cons, fail_tolerance=fail_tolerance)


def respa_nve(eval_fast, eval_comb, cons, dt, n_respa, box, fail_tolerance=FAIL_TOLERANCE):
    return _respa_nve(eval_fast, eval_comb, dt, n_respa, box, cons=cons, fail_tolerance=fail_tolerance)


def respa_nvt_nose_hoover(eval_fast, eval_comb, cons, dt, n_respa, kT, box,
                          chain_length=3, chain_steps=2, sy_steps=3, tau=None,
                          fail_tolerance=FAIL_TOLERANCE):
    return _respa_nvt_nose_hoover(eval_fast, eval_comb, dt, n_respa, kT, box,
                                  chain_length=chain_length, chain_steps=chain_steps,
                                  sy_steps=sy_steps, tau=tau,
                                  cons=cons, fail_tolerance=fail_tolerance)


def respa_nvt_langevin(eval_fast, eval_comb, cons, dt, n_respa, kT, box, gamma, remove_com=True,
                       fail_tolerance=FAIL_TOLERANCE):
    return _respa_nvt_langevin(eval_fast, eval_comb, dt, n_respa, kT, box, gamma,
                               remove_com=remove_com, cons=cons, fail_tolerance=fail_tolerance)


def respa_mc_npt(eval_fast_box, eval_comb_box, cons, dt, n_respa, kT,
                 chain_length=3, chain_steps=2, sy_steps=3, tau=None):
    """One r-RESPA-n MC-NPT dynamics macrostep ``(state, carry) -> (state', carry')`` on
    ``MCNPTState`` (between Monte Carlo volume moves). ``eval_fast_box(R, box, carry)`` and
    ``eval_comb_box(R, box, carry)`` evaluate at the state's current box."""
    outer_dt = n_respa * dt
    tau = dt * 100 if tau is None else tau
    chain = nose_hoover_fns(outer_dt, chain_length, chain_steps, sy_steps, tau)

    def macro_step(st, carry):
        dt_s = jnp.asarray(dt, st.position.dtype)
        box = st.box
        c = chain.update_mass(st.chain, kT)
        P, c = chain.half_step(st.momentum, c, kT)
        R, P, E1, F_comb1, carry = _respa_vv(
            lambda R_in, car: eval_fast_box(R_in, box, car),
            lambda R_in, car: eval_comb_box(R_in, box, car),
            dt_s, n_respa, st.position, P, st.force, st.mass, box, carry,
            cons=cons, fail_tolerance=FAIL_TOLERANCE)
        c = c.set(kinetic_energy=_kinetic(P, st.mass))
        P, c = chain.half_step(P, c, kT)
        return st.set(position=R, momentum=P, force=F1_or(F_comb1), chain=c, energy=E1,
                      step=st.step + n_respa), carry

    def F1_or(F_c):
        return F_c
    return macro_step
