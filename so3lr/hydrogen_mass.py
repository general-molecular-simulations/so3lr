"""Hydrogen mass repartitioning (HMR) for MD: ``hydrogen_mass`` (amu, off by default).

Every H atom gets ``hydrogen_mass``; the difference to its mass is taken from the heavy atom it
is bonded to (its nearest non-H atom in the starting geometry, under minimum-image periodic
boundary conditions), so the total mass is unchanged. Masses do not enter the potential energy,
so equilibrium (configurational) averages are unchanged; the dynamics are slowed somewhat. The
X-H stretch, the fastest motion, slows by the square root of its reduced mass ratio: 1.6x for
H at 3.024 amu (O-H in water), which allows a longer timestep (1.5-2.0 fs without bond
constraints, or 3.0-3.5 fs when combined with X-H and rigid-water constraints). With velocity
Verlet / Nose-Hoover, the longer timestep's own discretization error slightly raises the mean
potential energy at 2 fs relative to 0.5-1 fs (1.5 fs matches 1 fs with normal masses).

It applies to the masses the run starts from: the input structure's, or a restart's. An H
already at ``hydrogen_mass`` is left as it is (a restart written by an HMR run, a resumed run),
so applying it again changes nothing; ``hydrogen_mass: 1.008`` gives the mass back to the heavy
atoms. Where masses change and the run starts from given momenta (the input file's, a
restart's), each atom's momentum is scaled by sqrt(m_new / m_old), which keeps its kinetic
energy (the temperature is unchanged, and a thermal sample stays thermal for the new masses),
and the total momentum is then put back to what it was.

``hydrogen_mass_scope``: ``all`` (default: every H, water H included) or ``solute`` (water H keep
the element mass, 1.008 amu; a water is an O with exactly two H within 1.3 A and no other
covalent neighbour). Rigid water needs no heavy H for its bonds, and heavy water H slow its
rotation and diffusion. Each H's target mass is set by the scope, so an ``all`` restart
continued with ``solute`` gives the water H (and their O) their element masses back, and
continuing with the same scope changes nothing.

References:
  - Feenstra, Hess & Berendsen, J. Comput. Chem. 20, 786 (1999),
    https://doi.org/10.1002/%28SICI%291096-987X%28199906%2920:8%3C786::AID-JCC5%3E3.0.CO;2-B
  - Hopkins, Le Grand, Walker & Roitberg, J. Chem. Theory Comput. 11, 1864 (2015),
    https://doi.org/10.1021/ct5010406
"""
import logging

import numpy as np

from so3lr.md_settings_validation import HYDROGEN_MASS_SCOPES as SCOPES  # noqa: F401
from so3lr.md_settings_validation import normalize_hydrogen_mass_scope as normalize_scope
from so3lr.pbc import minimum_cell_height

logger = logging.getLogger("SO3LR")

# an H is bonded to a heavy atom within the sum of their covalent radii plus this (A): 1.37 A
# for O-H, 1.42 N-H, 1.47 C-H, 1.76 S-H
BOND_SLACK = 0.4
# water topology constants (shared definition with so3lr.flash.constraints.Topology): an O with
# two H closer than WATER_H_CUTOFF and no heavy covalent neighbour within COVALENT_MULT * sum(r_cov)
WATER_H_CUTOFF = 1.3
COVALENT_MULT = 1.15
IONS = {3, 11, 19, 37, 55, 4, 12, 20, 38, 56}
# masses that differ by less than this (amu) are the same
MASS_TOL = 1e-6


def _parse_box(box):
    """Classify ``box`` as free space ``(None, None)``, orthorhombic sides ``(L, None)``, or a
    general triclinic lattice matrix ``(None, cell)`` with lattice vectors as rows."""
    if box is None:
        return None, None
    arr = np.asarray(box, np.float64)
    if arr.size == 0 or not np.any(arr != 0):
        return None, None
    if arr.ndim == 1 and arr.size == 3:
        return (arr, None) if np.all(arr > 0) else (None, None)
    if arr.shape == (3, 3):
        diag = np.diag(arr)
        if np.abs(arr - np.diag(diag)).max() <= 1e-9:
            return (diag, None) if np.all(diag > 0) else (None, None)
        if abs(float(np.linalg.det(arr))) > 1e-12:
            return None, arr
    return None, None


def _wrap_ortho(R, L):
    R = np.mod(R, L)
    return np.where(R >= L, R - L, R)


def _wrap_cell(R, cell):
    f = np.mod(R @ np.linalg.inv(cell), 1.0)
    f = np.where(f >= 1.0, f - 1.0, f)
    return f @ cell


def _image_shifts(cell, reach):
    h = max(minimum_cell_height(cell), 1e-3)
    k = min(4, max(1, int(np.ceil(reach / h))))
    rng = np.arange(-k, k + 1, dtype=np.float64)
    grid = np.stack(np.meshgrid(rng, rng, rng, indexing="ij"), axis=-1).reshape(-1, 3)
    return grid @ cell


def _nearest_heavy(R, heavy_idx, L, cell, reach, query_idx, distance_upper_bound=np.inf):
    """(dist, heavy_partner_idx) for ``R[query_idx]`` to the nearest atom in ``heavy_idx``."""
    from scipy.spatial import cKDTree
    if L is not None:
        Rw = _wrap_ortho(R, L)
        d, j = cKDTree(Rw[heavy_idx], boxsize=L).query(
            Rw[query_idx], k=1, distance_upper_bound=distance_upper_bound)
        ok = np.isfinite(d) & (j < len(heavy_idx))
        partner = np.where(ok, heavy_idx[np.minimum(j, len(heavy_idx) - 1)], -1)
        return d, partner
    if cell is not None:
        Rw = _wrap_cell(R, cell)
        shifts = _image_shifts(cell, reach)
        tiled = (Rw[heavy_idx][None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        d, j = cKDTree(tiled).query(
            Rw[query_idx], k=1, distance_upper_bound=distance_upper_bound)
        n_hv = len(heavy_idx)
        ok = np.isfinite(d) & (j < len(tiled))
        partner = np.where(ok, heavy_idx[np.minimum(j, len(tiled) - 1) % n_hv], -1)
        return d, partner
    d, j = cKDTree(R[heavy_idx]).query(
        R[query_idx], k=1, distance_upper_bound=distance_upper_bound)
    ok = np.isfinite(d) & (j < len(heavy_idx))
    partner = np.where(ok, heavy_idx[np.minimum(j, len(heavy_idx) - 1)], -1)
    return d, partner


def _heavy_degree(numbers, R, L, cell):
    """Number of heavy-atom covalent neighbours of each atom (alkali/alkaline-earth ions excluded)."""
    from ase.data import covalent_radii
    from scipy.spatial import cKDTree
    n = len(numbers)
    deg = np.zeros(n, np.int64)
    heavy = np.flatnonzero((numbers != 1) & ~np.isin(numbers, list(IONS)))
    if len(heavy) < 2:
        return deg
    rc = covalent_radii[numbers]
    reach = min(2.0 * COVALENT_MULT * float(rc[heavy].max()), 3.5)
    if L is not None:
        Rw = _wrap_ortho(R, L)
        pairs = cKDTree(Rw[heavy], boxsize=L).query_pairs(r=reach, output_type="ndarray")
        if len(pairs) == 0:
            return deg
        i, j = heavy[pairs[:, 0]], heavy[pairs[:, 1]]
        diff = Rw[i] - Rw[j]
        diff -= L * np.round(diff / L)
        d = np.linalg.norm(diff, axis=1)
        keep = d < COVALENT_MULT * (rc[i] + rc[j])
        if np.any(keep):
            np.add.at(deg, i[keep], 1)
            np.add.at(deg, j[keep], 1)
        return deg
    if cell is not None:
        Rw = _wrap_cell(R, cell)
        shifts = _image_shifts(cell, reach)
        n_hv = len(heavy)
        tiled = (Rw[heavy][None, :, :] + shifts[:, None, :]).reshape(-1, 3)
        tree = cKDTree(tiled)
        hits = tree.query_ball_point(Rw[heavy], r=reach)
        seen = set()
        for a_loc, js in enumerate(hits):
            ia = int(heavy[a_loc])
            for idx_t in js:
                b_loc = idx_t % n_hv
                ib = int(heavy[b_loc])
                if ia >= ib:
                    continue
                d = float(np.linalg.norm(Rw[ia] - tiled[idx_t]))
                if d < COVALENT_MULT * (rc[ia] + rc[ib]) and (ia, ib) not in seen:
                    seen.add((ia, ib))
                    deg[ia] += 1
                    deg[ib] += 1
        return deg
    pairs = cKDTree(R[heavy]).query_pairs(r=reach, output_type="ndarray")
    if len(pairs) == 0:
        return deg
    i, j = heavy[pairs[:, 0]], heavy[pairs[:, 1]]
    d = np.linalg.norm(R[i] - R[j], axis=1)
    keep = d < COVALENT_MULT * (rc[i] + rc[j])
    if np.any(keep):
        np.add.at(deg, i[keep], 1)
        np.add.at(deg, j[keep], 1)
    return deg


def water_hydrogens(numbers, positions, box=None):
    """Indices of the H atoms of water molecules: an O with exactly two H (each H bonded to its
    nearest heavy atom within 1.3 A) and no other covalent neighbour (minimum image in an
    orthorhombic or triclinic periodic box)."""
    numbers = np.asarray(numbers)
    R = np.asarray(positions, np.float64).reshape(len(numbers), 3)
    H = np.flatnonzero(numbers == 1)
    heavy = np.flatnonzero(numbers != 1)
    if len(H) == 0 or len(heavy) == 0:
        return np.zeros(0, np.int64)
    L, cell = _parse_box(box)
    _, partner = _nearest_heavy(R, heavy, L, cell, WATER_H_CUTOFF + 0.5, H,
                                distance_upper_bound=WATER_H_CUTOFF)
    deg = _heavy_degree(numbers, R, L, cell)
    hs_by_parent = {}
    for h, p in zip(H, partner):
        if p >= 0:
            hs_by_parent.setdefault(int(p), []).append(int(h))
    water_h = [h for x, hs in hs_by_parent.items()
               if numbers[x] == 8 and len(hs) == 2 and deg[x] == 0 for h in hs]
    return np.sort(np.asarray(water_h, np.int64)) if water_h else np.zeros(0, np.int64)


def bonded_heavy_atoms(numbers, positions, box=None, hydrogens=None):
    """For each H in ``hydrogens`` (default all H), the index of its bonded heavy atom: the
    nearest non-H atom under minimum-image PBC (``box``: None/zeros for free space, 3 box sides,
    or 3x3 lattice rows). Raises ValueError for an H with no heavy atom within bonding distance."""
    from ase.data import chemical_symbols, covalent_radii
    numbers = np.asarray(numbers)
    R = np.asarray(positions, np.float64).reshape(len(numbers), 3)
    if hydrogens is None:
        hydrogens = np.flatnonzero(numbers == 1)
    hydrogens = np.asarray(hydrogens, np.int64)
    heavy = np.flatnonzero(numbers != 1)
    if len(hydrogens) == 0:
        return np.zeros(0, np.int64)
    if len(heavy) == 0:
        raise ValueError("hydrogen_mass: the structure has no heavy atoms to take mass from")
    L, cell = _parse_box(box)
    reach = float(covalent_radii[1] + covalent_radii[numbers[heavy]].max() + BOND_SLACK + 0.5)
    d, partner = _nearest_heavy(R, heavy, L, cell, reach, hydrogens)
    bond = covalent_radii[1] + covalent_radii[numbers[partner]] + BOND_SLACK
    far = np.flatnonzero(d > bond)
    if far.size:
        k = far[0]
        raise ValueError(
            f"hydrogen_mass: {far.size} H atom(s) have no heavy atom within bonding distance, e.g. atom "
            f"{hydrogens[k]} (nearest heavy atom {partner[k]}, {chemical_symbols[numbers[partner[k]]]}, at "
            f"{d[k]:.2f} A > {bond[k]:.2f} A). Hydrogen mass repartitioning needs every H bonded to a heavy "
            f"atom (no H2, free H or H+); leave hydrogen_mass unset for this structure.")
    return partner


def repartition(numbers, masses, positions, box, hydrogen_mass, scope="all"):
    """(new masses, report): every H at ``hydrogen_mass`` (scope ``solute``: every H but water's,
    which go to the element mass), the difference taken from its bonded heavy atom
    (``bonded_heavy_atoms``; searched only for H whose mass changes). masses: (N,) or (N, 1),
    returned as float64 (N,). Raises ValueError if a heavy atom would be left with no mass."""
    from ase.data import atomic_masses, chemical_symbols
    numbers = np.asarray(numbers)
    m = np.asarray(masses, np.float64).reshape(-1)
    hm = float(hydrogen_mass)
    scope = normalize_scope(scope)
    H = np.flatnonzero(numbers == 1)
    target = np.full(H.size, hm)
    in_water = np.zeros(H.size, bool)
    if scope == "solute" and H.size:
        in_water = np.isin(H, water_hydrogens(numbers, positions, box))
        target[in_water] = float(atomic_masses[1])
    delta = target - m[H]
    change = np.abs(delta) > MASS_TOL
    report = dict(hydrogen_mass=hm, scope=scope, n_h=int(H.size), n_changed=int(change.sum()),
                  n_water_h=int(in_water.sum()), h_before=sorted({round(float(v), 4) for v in m[H]})[:4],
                  total=float(m.sum()))
    new = m.copy()
    if change.any():
        partner = bonded_heavy_atoms(numbers, positions, box, H[change])
        new[H[change]] = target[change]
        np.subtract.at(new, partner, delta[change])
        heavy = numbers != 1
        bad = np.flatnonzero(heavy & (new <= 0.0))
        if bad.size:
            k = bad[0]
            n_bonded = int(np.sum(partner == k))
            raise ValueError(
                f"hydrogen_mass {hm}: heavy atom {k} ({chemical_symbols[numbers[k]]}, {m[k]:.3f} amu) would be "
                f"left with {new[k]:.3f} amu after giving mass to its {n_bonded} H atoms (e.g. a CH4 or NH4+ "
                f"carbon or nitrogen). Use a smaller hydrogen_mass (3.024 is the usual choice).")
        report["n_donors"] = int(np.unique(partner).size)
    heavy = np.flatnonzero(numbers != 1)
    if heavy.size:
        k_min, k_max = heavy[np.argmin(new[heavy])], heavy[np.argmax(new[heavy])]
        report.update(heavy_min=float(new[k_min]), heavy_min_symbol=chemical_symbols[numbers[k_min]],
                      heavy_max=float(new[k_max]), heavy_max_symbol=chemical_symbols[numbers[k_max]],
                      n_heavy_below_h=int(np.sum(new[heavy] < hm - MASS_TOL)))
    report["total_after"] = float(new.sum())
    return new, report


def rescale_momenta(momenta, old_masses, new_masses):
    """Momenta for new masses that keep each atom's kinetic energy (p sqrt(m_new / m_old)), with
    the total momentum put back to that of ``momenta`` (each atom takes its share m_i / M of the
    change). Same array type and dtype as ``momenta`` (numpy or jax)."""
    import jax.numpy as jnp
    p = jnp.asarray(momenta)
    old = jnp.reshape(jnp.asarray(old_masses, jnp.float64), (-1, 1))
    new = jnp.reshape(jnp.asarray(new_masses, jnp.float64), (-1, 1))
    q = p.astype(jnp.float64) * jnp.sqrt(new / old)
    dP = jnp.sum(q, axis=0) - jnp.sum(p.astype(jnp.float64), axis=0)
    q = q - new / jnp.sum(new) * dP
    return q.astype(p.dtype)


def log_report(report, source):
    """The repartition in the log: how many H, from where, the heavy atoms' masses after."""
    hm = report["hydrogen_mass"]
    if report["n_h"] == 0:
        logger.warning(f"hydrogen_mass {hm} amu: the structure has no H atoms; masses unchanged")
        return
    nw = report.get("n_water_h", 0)
    water = (f" (hydrogen_mass_scope solute: the {nw} water H at the element mass, 1.008 amu)"
             if report.get("scope") == "solute" else "")
    if report["n_changed"] == 0:
        logger.info(f"Hydrogen mass repartitioning: the {source}'s {report['n_h'] - nw} H atoms are already at {hm:g} "
                    f"amu{water}; masses unchanged (heavy atoms {report['heavy_min']:.3f} "
                    f"({report['heavy_min_symbol']}) to {report['heavy_max']:.3f} amu ({report['heavy_max_symbol']}))")
        return
    before = ", ".join(f"{v:g}" for v in report["h_before"])
    logger.info(f"Hydrogen mass repartitioning: {report['n_changed']} of {report['n_h']} H atoms set from {before} to "
                f"{hm:g} amu{water} ({source}'s masses), the difference taken from {report['n_donors']} bonded heavy "
                f"atoms; heavy atoms now {report['heavy_min']:.3f} ({report['heavy_min_symbol']}) to "
                f"{report['heavy_max']:.3f} amu ({report['heavy_max_symbol']}); total mass "
                f"{report['total']:.3f} -> {report['total_after']:.3f} amu")
    if report.get("scope") == "solute" and nw == 0:
        logger.warning("hydrogen_mass_scope solute: no water found (an O with exactly two H and no other "
                       "neighbour); every H is repartitioned")
    if report.get("n_heavy_below_h"):
        logger.warning(f"Hydrogen mass repartitioning: {report['n_heavy_below_h']} heavy atom(s) are now lighter "
                       f"than their H atoms (lightest {report['heavy_min']:.3f} amu, {report['heavy_min_symbol']}: "
                       f"e.g. a methyl carbon or an NH3+ nitrogen). hydrogen_mass 3.024 keeps every heavy "
                       f"atom heavier than H.")


def apply_to_masses(hydrogen_mass, numbers, masses, momenta, positions, box, source="input", scope="all"):
    """(masses, momenta) for the run: ``masses`` and ``momenta`` (None: drawn later at the
    temperature) repartitioned for ``hydrogen_mass`` (None: unchanged) and ``scope`` (all or
    solute), in their own shapes and dtypes. positions: Cartesian (A); box: periodic box sides
    or 3x3 lattice rows, or None."""
    import jax.numpy as jnp
    if hydrogen_mass is None:
        return masses, momenta
    new, report = repartition(numbers, masses, positions, box, hydrogen_mass, scope=scope)
    log_report(report, source)
    if report["n_changed"] == 0:
        return masses, momenta
    m = jnp.asarray(masses)
    new_m = jnp.reshape(jnp.asarray(new, m.dtype), m.shape)
    if momenta is not None:
        momenta = rescale_momenta(momenta, masses, new)
        logger.info("Hydrogen mass repartitioning: momenta scaled by sqrt(m_new / m_old) (each atom keeps its "
                    "kinetic energy; the total momentum is unchanged)")
    return new_m, momenta


def apply_to_state(state, hydrogen_mass, numbers, positions, box, scope="all"):
    """A restarted jax-md state (or flash's MCNPTState) with its masses repartitioned for
    ``hydrogen_mass`` (None: as it is) and ``scope``, and momenta to match (``apply_to_masses``),
    the thermostats' cached kinetic energy refreshed. positions: Cartesian (A)."""
    import jax.numpy as jnp
    import jax_md
    if hydrogen_mass is None:
        return state
    mass, momentum = apply_to_masses(hydrogen_mass, numbers, state.mass, state.momentum, positions, box,
                                     source="restart", scope=scope)
    if mass is state.mass:
        return state
    if isinstance(state, jax_md.simulate.NPTNoseHooverFlexState):
        # stores velocity; its momentum is a read-only property
        m = jnp.reshape(jnp.asarray(mass, momentum.dtype), (-1, 1))
        state = state.set(mass=mass, velocity=(momentum / m).astype(state.velocity.dtype))
    else:
        state = state.set(mass=mass, momentum=momentum)
    kinetic = jax_md.quantity.kinetic_energy(momentum=state.momentum, mass=state.mass)
    for name in ("chain", "thermostat"):
        if getattr(state, name, None) is not None:
            state = state.set(**{name: getattr(state, name).set(kinetic_energy=kinetic)})
    return state


def log_kept_masses(masses, input_masses, numbers, source="restart"):
    """With hydrogen_mass unset: say so when the masses a run starts from (a restart's) are not
    the input structure's, e.g. repartitioned by an earlier HMR run (they are kept)."""
    m = np.asarray(masses, np.float64).reshape(-1)
    ref = np.asarray(input_masses, np.float64).reshape(-1)
    if m.shape != ref.shape or np.allclose(m, ref, rtol=0, atol=MASS_TOL):
        return
    H = np.asarray(numbers) == 1
    hs = sorted({round(float(v), 4) for v in m[H]})[:4]
    logger.info(f"The {source}'s masses differ from the input structure's (H at {', '.join(f'{v:g}' for v in hs)} "
                f"amu: repartitioned by an earlier run?); kept. Set hydrogen_mass to change them "
                f"(1.008 gives the heavy atoms their mass back).")


def write_hdf5_masses(path, masses):
    """Store non-standard (HMR) masses on an HDF5 trajectory: root attribute when <= 60 KiB,
    else a root dataset (HDF5 attributes cap at 64 KiB, ~8k float64 atoms)."""
    import h5py
    m = np.asarray(masses, np.float64)
    with h5py.File(path, "a") as h5f:
        if m.nbytes <= 60_000:
            h5f.attrs["masses"] = m
        else:
            if "masses" in h5f:
                del h5f["masses"]
            h5f.create_dataset("masses", data=m)
