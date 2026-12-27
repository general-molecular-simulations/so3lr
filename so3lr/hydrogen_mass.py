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

from so3lr.bonds import Bonds, H_BOND_SLACK
from so3lr.md_settings_validation import normalize_hydrogen_mass_scope

logger = logging.getLogger("SO3LR")

# masses that differ by less than this (amu) are the same
MASS_TOL = 1e-6
# no heavy atom may give mass away and end below this (amu): lighter than a normal H, it would
# move faster than the bonds that repartitioning is there to slow
MIN_HEAVY_MASS = 1.0


def _heavy_partners(bonds, hydrogens):
    """The heavy atom each of ``hydrogens`` is bonded to; ValueError for an H with none."""
    partner = bonds.h_parent[hydrogens]
    loose = hydrogens[partner < 0]
    if loose.size:
        raise ValueError(
            f"hydrogen_mass: {loose.size} H atom(s) have no heavy atom within bonding distance (the sum of the "
            f"covalent radii + {H_BOND_SLACK} A), e.g. atom {loose[0]}. Hydrogen mass repartitioning needs every H "
            f"bonded to a heavy atom (no H2, free H or H+); leave hydrogen_mass unset for this structure.")
    return partner


def repartition(numbers, masses, positions, box, hydrogen_mass, scope="all"):
    """(new masses, report): every H at ``hydrogen_mass`` (scope ``solute``: every H but water's,
    which go to the element mass), the difference taken from its bonded heavy atom
    (``so3lr.bonds``; needed only for H whose mass changes). masses: (N,) or (N, 1),
    returned as float64 (N,). Raises ValueError if a heavy atom would be left below MIN_HEAVY_MASS."""
    from ase.data import atomic_masses, chemical_symbols
    numbers = np.asarray(numbers)
    m = np.asarray(masses, np.float64).reshape(-1)
    hm = float(hydrogen_mass)
    scope = normalize_hydrogen_mass_scope(scope)
    H = np.flatnonzero(numbers == 1)
    target = np.full(H.size, hm)
    in_water = np.zeros(H.size, bool)
    bonds = None
    if scope == "solute" and H.size:
        bonds = Bonds(numbers, positions, box)
        in_water = np.isin(H, bonds.waters[:, 1:])
        target[in_water] = float(atomic_masses[1])
    delta = target - m[H]
    change = np.abs(delta) > MASS_TOL
    report = dict(hydrogen_mass=hm, scope=scope, n_h=int(H.size), n_changed=int(change.sum()),
                  n_water_h=int(in_water.sum()), h_before=sorted({round(float(v), 4) for v in m[H]})[:4],
                  total=float(m.sum()))
    new = m.copy()
    if change.any():
        partner = _heavy_partners(bonds or Bonds(numbers, positions, box), H[change])
        new[H[change]] = target[change]
        np.subtract.at(new, partner, delta[change])
        bad = np.flatnonzero((numbers != 1) & (new < m) & (new < MIN_HEAVY_MASS))
        if bad.size:
            k = bad[0]
            n_bonded = int(np.sum(partner == k))
            raise ValueError(
                f"hydrogen_mass {hm}: heavy atom {k} ({chemical_symbols[numbers[k]]}, {m[k]:.3f} amu) would be "
                f"left with {new[k]:.3f} amu (at least {MIN_HEAVY_MASS:g} is needed) after giving mass to its "
                f"{n_bonded} H atoms (e.g. a CH4 or NH4+ carbon or nitrogen). Use a smaller hydrogen_mass (3.024 "
                f"is the usual choice).")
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
    change). In ``momenta``'s dtype."""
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


def log_kept_masses(masses, input_masses, numbers):
    """With hydrogen_mass unset: say so when the masses a run starts from (a restart's) are not
    the input structure's, e.g. repartitioned by an earlier HMR run (they are kept)."""
    m = np.asarray(masses, np.float64).reshape(-1)
    ref = np.asarray(input_masses, np.float64).reshape(-1)
    if m.shape != ref.shape or np.allclose(m, ref, rtol=0, atol=MASS_TOL):
        return
    H = np.asarray(numbers) == 1
    hs = sorted({round(float(v), 4) for v in m[H]})[:4]
    logger.info(f"The restart's masses differ from the input structure's (H at {', '.join(f'{v:g}' for v in hs)} "
                f"amu: repartitioned by an earlier run?); kept. Set hydrogen_mass to change them "
                f"(1.008 gives the heavy atoms their mass back).")


def set_run_masses(settings, atoms, input_masses, geometry, state, positions, box, restarted):
    """Both MD drivers' hydrogen mass step, on the masses the run starts from: the restarted
    ``state``'s, or with state None ``geometry["masses"]`` and ``["momenta"]`` (the input's or a
    restart's into a new integrator; replaced in place). Before anything that takes masses (k-space
    net force, restraints, trajectories). Returns (state, atoms), atoms with the run's masses."""
    hm, scope = settings.get("hydrogen_mass"), settings.get("hydrogen_mass_scope")
    numbers = atoms.get_atomic_numbers()
    if restarted and hm is None:
        log_kept_masses(geometry["masses"] if state is None else state.mass, input_masses, numbers)
    if state is None:
        geometry["masses"], geometry["momenta"] = apply_to_masses(
            hm, numbers, geometry["masses"], geometry.get("momenta"), positions, box,
            source="restart" if restarted else "input", scope=scope)
        masses = geometry["masses"]
    else:
        state = apply_to_state(state, hm, numbers, positions, box, scope=scope)
        masses = state.mass
    masses = np.asarray(masses, np.float64).reshape(-1)
    if not np.allclose(masses, atoms.get_masses(), rtol=0, atol=MASS_TOL):
        atoms = atoms.copy()
        atoms.set_masses(masses)
    return state, atoms


def write_hdf5_masses(path, atoms, atom_indices=None):
    """The run's masses (``atoms``'), of ``atom_indices`` if given, on an HDF5 trajectory where they
    are not the elements' standard ones, which a reader would assume: a root attribute when
    <= 60 KiB, else a root dataset (HDF5 attributes cap at 64 KiB, ~8k float64 atoms)."""
    import h5py
    from ase.data import atomic_masses
    m = atoms.get_masses()
    if np.allclose(m, atomic_masses[atoms.numbers], rtol=0, atol=MASS_TOL):
        return
    m = m if atom_indices is None else m[np.asarray(atom_indices)]
    with h5py.File(path, "a") as h5f:
        if m.nbytes <= 60_000:
            h5f.attrs["masses"] = m
        else:
            h5f.create_dataset("masses", data=m)
