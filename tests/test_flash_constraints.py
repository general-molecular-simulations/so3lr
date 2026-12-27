"""Holonomic constraints for flash MD (so3lr/flash/constraints.py) on the CPU.

A toy flexible force field (harmonic bonds and 1-3 springs at the structure's lengths,
shifted-force Lennard-Jones between the rest) stands in for SO3LR: the integrators and the MD
driver (perform_md_flash with a stand-in engine) run without a GPU. Covered: topology and
degrees of freedom, analytical Miyamoto-Kollman SETTLE vs unrolled M-SHAKE exact equivalence,
positions and momenta on the constraints after many steps, second-order energy conservation,
the step without constraints against jax-md's, equipartition of rigid water's translation and
rotation under the constrained thermostat, the Monte Carlo barostat's volume distribution
(ideal gas of molecules), restart round trips, the overflow repeat, and the settings that
refuse constraints (the neighbour-list engine, several GPUs, ...).
"""
from pathlib import Path

import jax
import jax.numpy as jnp
import jax_md
import numpy as np
import pytest
from ase.io import read
from jax_md import units

jax.config.update("jax_enable_x64", True)

from so3lr.flash import constraints as C  # noqa: E402
from so3lr.flash.respa import FAIL_TOLERANCE
from so3lr.hydrogen_mass import apply_to_masses, apply_to_state  # noqa: E402

DATA = Path(__file__).parent / "test_data"
UNIT = units.metal_unit_system()


def _dt(fs):
    return fs * 1e-3 * UNIT["time"]


def _kT(T):
    return T * UNIT["temperature"]


def _water64():
    return read(DATA / "water_64.xyz")


def _benzoic():
    """Benzoic acid (its 25 A box) with the waters of water_64 whose oxygen lies in [1.5, 8] A,
    whole, far from the acid: heavy-atom bonds, C-H and O-H clusters, and rigid waters."""
    from ase import Atoms
    acid, w = read(DATA / "benzoic_acid_aq_1.xyz"), _water64()
    R, Lw = w.get_positions(), np.diag(w.cell[:])
    O = np.where(w.numbers == 8)[0]
    keep = [o for o in O if np.all((R[o] > 1.5) & (R[o] < 8.0))]
    rows = []
    for o in keep:
        rows.append(R[o])
        for h in (o + 1, o + 2):
            d = R[h] - R[o]
            rows.append(R[o] + d - Lw * np.round(d / Lw))
    water = Atoms("OHH" * len(keep), positions=np.array(rows))
    out = acid + water
    out.set_cell(acid.cell)
    out.pbc = True
    assert len(keep) >= 3
    return out


class Toy:
    """A flexible force field on atoms' bonds (Topology): harmonic X-H and heavy-atom bonds
    (30 eV/A^2) and 1-3 springs (5 eV/A^2) at the structure's lengths, shifted-force LJ (5 A)
    between all other pairs; minimum image in a box L."""

    def __init__(self, atoms):
        numbers, R0 = atoms.numbers, atoms.get_positions()
        L0 = np.diag(atoms.cell[:]) if atoms.pbc.all() else None
        topo = C.Topology(numbers, R0, L0)
        H = np.where(topo.h_parent >= 0)[0]
        bonds = np.concatenate([topo.heavy_bonds, np.stack([topo.h_parent[H], H], 1)]).astype(int)
        n = len(numbers)
        nbr = [set() for _ in range(n)]
        for a, b in bonds:
            nbr[a].add(b)
            nbr[b].add(a)
        angles = sorted({(min(a, c), max(a, c)) for b in range(n) for a in nbr[b] for c in nbr[b] if a != c})
        angles = np.array(angles, int).reshape(-1, 2)
        excl = {tuple(sorted(p)) for p in bonds.tolist()} | {tuple(p) for p in angles.tolist()}
        pairs = np.array([(i, j) for i in range(n) for j in range(i + 1, n) if (i, j) not in excl], int)

        def mi(d, L):
            return d if L is None else d - L * np.round(d / L)
        self.b, self.a, self.p = bonds, angles, pairs
        self.rb = np.linalg.norm(mi(R0[bonds[:, 0]] - R0[bonds[:, 1]], L0), axis=1)
        self.ra = np.linalg.norm(mi(R0[angles[:, 0]] - R0[angles[:, 1]], L0), axis=1)
        sig = np.where(numbers == 1, 1.0, 3.1)
        self.sp = 0.5 * (sig[pairs[:, 0]] + sig[pairs[:, 1]])
        self.L0 = L0

    def energy(self, R, L=None):
        L = self.L0 if L is None else L

        def dist(i, j):
            d = R[i] - R[j]
            if L is not None:
                d = d - L * jnp.round(d / L)
            return jnp.sqrt(jnp.sum(d * d, -1))
        e = 15.0 * jnp.sum((dist(self.b[:, 0], self.b[:, 1]) - self.rb) ** 2)
        if len(self.a):
            e = e + 2.5 * jnp.sum((dist(self.a[:, 0], self.a[:, 1]) - self.ra) ** 2)
        r, s, rc, eps = dist(self.p[:, 0], self.p[:, 1]), self.sp, 5.0, 0.01

        def lj(r):
            x = (s / r) ** 6
            return 4 * eps * (x * x - x)
        x_c = (s / rc) ** 6
        dlj_c = 4 * eps * (-12 * x_c * x_c + 6 * x_c) / rc
        v = jnp.where(r < rc, lj(jnp.minimum(r, rc)) - lj(rc) - (r - rc) * dlj_c, 0.0)
        return e + jnp.sum(v)

    def force(self, R, L=None):
        return -jax.grad(self.energy)(R, L)


def _constraints(atoms, mode, dtype=jnp.float64):
    L = np.diag(atoms.cell[:]) if atoms.pbc.all() else None
    topo = C.Topology(atoms.numbers, atoms.get_positions(), L)
    return C.Constraints(mode, topo, atoms.get_positions(), atoms.get_masses(), dtype=dtype), topo


def _on_constraints(atoms, cons):
    L = jnp.asarray(np.diag(atoms.cell[:]))
    m = jnp.asarray(atoms.get_masses())[:, None]
    R, err = cons.project_positions(jnp.asarray(atoms.get_positions()), m, L)
    assert float(err) < 1e-10
    return jnp.mod(R, L), m, L


# ---- topology and counts ----------------------------------------------------------

def test_topology_and_degrees_of_freedom():
    """benzoic acid + n waters: the waters found, five C-H and one O-H, n + 1 molecules; the
    constraint counts and 3N - N_c - 3 for each mode; water_64: 64 rigid waters."""
    atoms = _benzoic()
    n = (len(atoms) - 15) // 3
    counts = {}
    for mode in ("water", "h_bonds", "h_bonds_water"):
        cons, topo = _constraints(atoms, mode)
        counts[mode] = cons.n_constraints
        assert cons.dof() == 3 * len(atoms) - cons.n_constraints - 3
    assert len(topo.waters) == n and topo.n_molecules == n + 1
    # the acid's nine heavy-atom bonds (ring, ring-carboxyl, C=O, C-O); ring C-H carbons have 3 neighbours
    assert len(topo.heavy_bonds) == 9
    assert sorted(int(topo.neighbours[x]) for x, hs in topo.hydrogens.items() if atoms.numbers[x] == 6) == [3] * 5
    assert counts == {"water": 3 * n, "h_bonds": 6 + 2 * n, "h_bonds_water": 6 + 3 * n}
    cons, topo = _constraints(atoms, "h_bonds_water")
    assert sorted(g.name for g in cons.groups) == ["XH1", "water"]
    # aromatic C-H and the acid's O-H take the table's lengths for their neighbour counts
    assert {"C3-H", "O2-H", "water O-H", "water H-H"} == set(cons.lengths_used)
    table = C.LENGTHS[C.REFERENCE_MODEL]
    assert cons.lengths_used["C3-H"] == table["C3"] and cons.lengths_used["O2-H"] == table["O2"]
    cons, topo = _constraints(_water64(), "water")
    assert cons.n_constraints == 192 and cons.dof() == 576 - 192 - 3 and topo.n_molecules == 64
    none, _ = _constraints(_water64(), "none")
    assert none.n_constraints == 0 and not none.groups and none.dof() == 573


def test_s_h_bonds_are_constrained(caplog):
    """An S-H bond (1.34 A) is found and held at the starting structure's length, with a warning."""
    import ase
    from ase.build import molecule
    atoms = molecule("CH3SH")
    atoms = ase.Atoms(atoms.numbers, atoms.positions + 6.0, cell=[12.0] * 3, pbc=True)
    s, = np.flatnonzero(atoms.numbers == 16)
    with caplog.at_level("WARNING", logger="SO3LR"):
        cons, topo = _constraints(atoms, "h_bonds")
    h, = topo.hydrogens[s]
    assert cons.n_constraints == 4 and topo.n_molecules == 1 and not len(topo.loose_h)
    assert cons.lengths_used["S-H"] == pytest.approx(atoms.get_distance(s, h)) and atoms.get_distance(s, h) > 1.3
    assert "no table length for S-H" in caplog.text and "left free" not in cons.describe()


def _chain(units, turns=1):
    """A zigzag of carbons 1.33 A apart along x, ``units`` pairs per box length, that closes on its
    own periodic image after ``turns`` box lengths (2: a helix, its two strands 6 A apart)."""
    import ase
    k = np.arange(2 * units * turns)
    angle = 2 * np.pi * k / len(k)
    yz = 10.0 + np.stack([0.2 * (-1.0) ** k, 0.0 * k], 1)
    if turns > 1:
        yz += 3.0 * np.stack([np.cos(angle), np.sin(angle)], 1)
    dx = np.sqrt(1.33 ** 2 - ((np.roll(yz, -1, axis=0) - yz) ** 2).sum(1))      # equal steps
    x, Lx = np.cumsum(dx) - dx, dx.sum() / turns
    return ase.Atoms("C" * len(k), positions=np.column_stack([x % Lx, yz]), cell=[Lx, 30.0, 30.0], pbc=True)


def test_frameworks_are_found_and_refused_by_the_mc_barostat():
    """Molecules bonded to their own periodic image: a volume move of rigid molecules would stretch
    their bonds across the box, so the Monte Carlo barostat refuses them."""
    from ase.build import bulk
    diamond = bulk("C", "diamond", a=3.567, cubic=True)
    # down to a cell whose atoms bond to several images of one another, and a chain that crosses
    # the box twice before it closes
    for atoms in (diamond.repeat(3), diamond, _chain(6), _chain(1), _chain(12, turns=2)):
        topo = C.Topology(atoms.numbers, atoms.positions, np.diag(atoms.cell[:]))
        assert topo.n_molecules == 1 and topo.frameworks.tolist() == [0], atoms
        with pytest.raises(ValueError, match="bonded to their own periodic image"):
            C.Molecules(topo, atoms.get_masses(), jnp.float64)
    assert len(topo.heavy_bonds) == len(atoms)          # (the strands of the last one do not touch)
    # molecules across the boundary, and a chain that ends, are not
    benzoic = _benzoic()
    benzoic.positions += 12.0
    benzoic.wrap()
    cut = _chain(6)
    del cut[[3, 4]]
    for atoms in (benzoic, _water64(), cut):
        topo = C.Topology(atoms.numbers, atoms.positions, np.diag(atoms.cell[:]))
        assert not len(topo.frameworks)


def test_settings_normalisation():
    from so3lr.md_settings_validation import flash_only_md, normalize_constraints, normalize_npt_barostat
    assert normalize_constraints(None) == normalize_constraints("none") == normalize_constraints(False) == "none"
    assert normalize_constraints("h-bonds") == "h_bonds" and normalize_constraints("H_BONDS_WATER") == "h_bonds_water"
    with pytest.raises(ValueError, match="constraints must be one of"):
        normalize_constraints("all_bonds")
    assert normalize_npt_barostat({}) == "mtk"
    assert normalize_npt_barostat({"constraints": "water"}) == "mc"
    assert normalize_npt_barostat({"npt_barostat": "mc"}) == "mc"
    with pytest.raises(ValueError, match="mtk does not take constraints"):
        normalize_npt_barostat({"constraints": "water", "npt_barostat": "mtk"})
    assert flash_only_md({"ensemble": "nvt"}) is None
    assert flash_only_md({"ensemble": "nvt", "constraints": "water"}) == "constraints water"
    assert flash_only_md({"ensemble": "npt", "npt_barostat": "mc"}) == "npt_barostat mc"
    assert flash_only_md({"ensemble": "nvt", "npt_barostat": "mc"}) is None


@pytest.mark.parametrize("change,reason", [
    (dict(constraints="h_bonds_water"), None),
    (dict(constraints="water", ensemble="npt"), None),
    (dict(npt_barostat="mc", ensemble="npt"), None),
    (dict(constraints="water", flash_devices=2), "one GPU"),
    (dict(constraints="water", fixed_atom_indices=[0], relax_before_run=False), "fixed atoms"),
    (dict(constraints="water", ensemble="npt", npt_coupling="semi-isotropic"), "isotropic NPT"),
])
def test_flash_settings_with_constraints(change, reason):
    from so3lr.flash.check import settings_problem
    s = dict(ensemble="nvt", model_path=None, lr_cutoff=12.0)
    s.update(change)
    problem = settings_problem(s, "md")
    assert (problem is None) if reason is None else (reason in problem), problem


def test_neighbour_list_engine_refuses_constraints(tmp_path, monkeypatch):
    """perform_md (and run_on_flash's fall back) refuse constraints and the MC barostat rather
    than run flexible or with the MTK barostat."""
    from so3lr.cli import so3lr_md
    with pytest.raises(ValueError, match="flash engine only"):
        so3lr_md.perform_md(dict(ensemble="nvt", constraints="water", input_file="x.xyz"))
    with pytest.raises(ValueError, match="flash engine only"):
        so3lr_md.perform_md(dict(ensemble="npt", md_P=1.0, npt_barostat="mc", input_file="x.xyz"))
    s = dict(ensemble="nvt", constraints="water", engine="standard")
    with pytest.raises(ValueError, match="flash engine only"):
        so3lr_md.run_on_flash(s, _water64(), "md", lambda m: None)
    from so3lr.flash import check
    monkeypatch.setattr(check, "flash_problem", lambda settings, atoms, task="md": "no GPU here")
    with pytest.raises(ValueError, match="flash cannot run this: no GPU here"):
        so3lr_md.run_on_flash(dict(ensemble="nvt", constraints="water"), _water64(), "md", lambda m: None)


# ---- analytical Miyamoto-Kollman SETTLE & projections -----------------------------

@pytest.mark.parametrize("hmr", [None, 4.032])
def test_settle_matches_mshake_to_machine_precision(hmr):
    """Analytical zero-trig Miyamoto-Kollman SETTLE matches unrolled M-SHAKE to < 1e-13 on both
    element-mass and HMR (4.032 amu) periodic water_64 (including boundary-straddling waters),
    preserves total impulse identically zero per water, and flags infeasible blown-up steps."""
    atoms = _water64()
    atoms.positions += np.array([6.2, 6.2, 6.2])
    atoms.wrap()
    L_np = np.diag(atoms.cell[:])
    masses, _ = apply_to_masses(hmr, atoms.numbers, atoms.get_masses(), None, atoms.get_positions(), L_np)
    atoms.set_masses(np.asarray(masses, np.float64))
    cons, topo = _constraints(atoms, "water")
    assert cons.groups[0].settle is not None
    R0, m, L = _on_constraints(atoms, cons)
    rng = np.random.default_rng(42)
    v = jnp.asarray(rng.normal(scale=0.05, size=R0.shape), jnp.float64) / jnp.sqrt(m)
    Ru = R0 + v
    G_settle, err_settle = jax.jit(lambda a, b: cons.shake(a, b, L, use_settle=True))(R0, Ru)
    G_mshake, err_mshake = jax.jit(lambda a, b: cons.shake(a, b, L, use_settle=False))(R0, Ru)
    assert float(err_settle) < 1e-14 and float(err_mshake) < 1e-14
    np.testing.assert_allclose(np.asarray(G_settle), np.asarray(G_mshake), rtol=0, atol=1e-12)
    # Zero net constraint impulse on every water molecule -> exact COM conservation
    G_waters = np.asarray(G_settle)[topo.waters].sum(axis=1)
    np.testing.assert_allclose(G_waters, 0.0, atol=1e-13)
    # Infeasible out-of-plane displacement (> r_a) must report non-finite / > FAIL_TOLERANCE error
    Ru_bad = R0.at[topo.waters[0, 0]].add(jnp.array([4.0, -3.5, 4.5]))
    _, err_bad = cons.shake(R0, Ru_bad, L, use_settle=True)
    assert not (float(err_bad) <= FAIL_TOLERANCE)


def test_an_mc_barostat_state_gets_the_masses_and_momenta():
    """apply_to_state handles MCNPTState (which carries a Nose-Hoover chain with kinetic_energy)."""
    atoms = _water64()
    cons, topo = _constraints(atoms, "water")
    R, m, L = _on_constraints(atoms, cons)
    mols = C.Molecules(topo, atoms.get_masses(), jnp.float64)
    init, _, _, _ = C.mc_npt(cons, mols, _dt(1.0), _kT(300.0), 0.0)
    st0 = init(jax.random.PRNGKey(9), R, L, m, 0.0, jnp.zeros_like(R))
    ke0 = float(jax_md.quantity.kinetic_energy(momentum=st0.momentum, mass=st0.mass))
    p0 = np.asarray(st0.momentum.sum(0))
    st1 = apply_to_state(st0, 3.024, atoms.numbers, np.asarray(st0.position), np.asarray(L))
    ke1 = float(jax_md.quantity.kinetic_energy(momentum=st1.momentum, mass=st1.mass))
    assert ke1 == pytest.approx(ke0, rel=0.02)
    assert float(st1.chain.kinetic_energy) == pytest.approx(ke1, rel=1e-12)
    np.testing.assert_allclose(np.asarray(st1.momentum.sum(0)), p0, atol=1e-12)


@pytest.mark.parametrize("mode,atoms", [("water", _water64), ("h_bonds_water", _benzoic), ("h_bonds", _benzoic)])
def test_projections(mode, atoms):
    """Positions moved onto the constraints (from the input's lengths), momenta projected
    (no velocity along any constrained bond), both idempotent; total momentum unchanged."""
    atoms = atoms()
    cons, _ = _constraints(atoms, mode)
    R, m, L = _on_constraints(atoms, cons)
    for g, q in zip(cons.groups, cons.vectors(R, L)):
        np.testing.assert_allclose(np.linalg.norm(np.asarray(q), axis=-1), g.lengths, rtol=1e-10)
    P = jnp.asarray(np.random.default_rng(0).normal(size=R.shape)) * jnp.sqrt(m)
    P1 = cons.project_momenta(R, P, m, L)
    dr, dv = cons.violation(R, P1, m, L)
    assert float(dr) < 1e-10 and float(dv) < 1e-12
    np.testing.assert_allclose(np.asarray(P1.sum(0)), np.asarray(P.sum(0)), atol=1e-10)
    np.testing.assert_allclose(np.asarray(cons.project_momenta(R, P1, m, L)), np.asarray(P1), atol=1e-12)
    R2, _ = cons.project_positions(R, m, L)
    assert float(jnp.max(jnp.abs(C._mi(R2 - R, L)))) < 1e-10


# ---- integrators ------------------------------------------------------------------

def _run(apply, state, n):
    return jax.jit(lambda s: jax.lax.fori_loop(0, n, lambda i, x: apply(x), s))(state)


def test_no_constraints_is_jax_md():
    """Without constraints flash's velocity Verlet and Nose-Hoover steps are jax-md's (a time
    step exact in float32, as jax-md rounds it)."""
    from so3lr.flash import respa as R_int
    atoms = _water64()
    toy = Toy(atoms)
    cons, _ = _constraints(atoms, "none")
    L = jnp.asarray(np.diag(atoms.cell[:]))
    R = jnp.asarray(atoms.get_positions())
    m = jnp.asarray(atoms.get_masses())
    dt, kT = 2.0 ** -4, _kT(300.0)
    _, shift = jax_md.space.periodic(L)
    force = jax.jit(lambda R, **kw: toy.force(R))
    init_j, apply_j = jax_md.simulate.nve(force, shift, dt)
    init_c, apply_c = C.nve(force, cons, dt, L)
    s = init_j(jax.random.PRNGKey(0), R, kT, mass=m)
    a, b = _run(apply_j, s, 50), _run(apply_c, s, 50)
    np.testing.assert_allclose(np.asarray(b.position), np.asarray(a.position), atol=1e-10)
    np.testing.assert_allclose(np.asarray(b.momentum), np.asarray(a.momentum), atol=1e-10)
    with R_int.unrolled_chains():
        init_j, apply_j = jax_md.simulate.nvt_nose_hoover(force, shift, dt, kT, chain_length=3, tau=100 * dt)
    init_c, apply_c = C.nvt_nose_hoover(force, cons, dt, kT, L, chain_length=3, tau=100 * dt)
    s = init_j(jax.random.PRNGKey(1), R, mass=m)
    a, b = _run(apply_j, s, 50), _run(apply_c, s, 50)
    np.testing.assert_allclose(np.asarray(b.position), np.asarray(a.position), atol=1e-10)
    np.testing.assert_allclose(np.asarray(b.momentum), np.asarray(a.momentum), atol=1e-10)
    np.testing.assert_allclose(np.asarray(b.chain.momentum), np.asarray(a.chain.momentum), atol=1e-10)


def _nve_energies(atoms, cons, fs, steps, seed=0):
    toy = Toy(atoms)
    R, m, L = _on_constraints(atoms, cons)
    force = jax.jit(lambda R, **kw: toy.force(R, L))
    init, apply = C.nve(force, cons, _dt(fs), L)
    s = jax.jit(lambda R: init(jax.random.PRNGKey(seed), R, _kT(300.0), m))(R)
    energy = jax.jit(lambda s: toy.energy(s.position, L)
                     + jax_md.quantity.kinetic_energy(momentum=s.momentum, mass=s.mass))
    viol = jax.jit(lambda s: cons.violation(s.position, s.momentum, s.mass, L))
    E, worst = [], 0.0
    stride = max(1, steps // 50)
    for _ in range(steps // stride):
        s = _run(apply, s, stride)
        E.append(float(energy(s)))
        worst = max(worst, *(float(v) for v in viol(s)))
    return np.asarray(E), worst, s


@pytest.mark.parametrize("mode,atoms", [("water", _water64), ("h_bonds_water", _benzoic)])
def test_rattle_nve_keeps_constraints_and_is_second_order(mode, atoms):
    """Constrained NVE: bond lengths and bond velocities hold to round-off over 400 steps, and
    the total energy's fluctuation falls about 4x when the step halves (second order)."""
    atoms = atoms()
    cons, _ = _constraints(atoms, mode)
    e1, w1, _ = _nve_energies(atoms, cons, 1.0, 400)
    e2, w2, _ = _nve_energies(atoms, cons, 0.5, 800)
    assert w1 < 1e-9 and w2 < 1e-9, (w1, w2)
    f1, f2 = np.ptp(e1), np.ptp(e2)
    assert 2.5 < f1 / f2 < 6.0, (f1, f2)


def _rigid_water_temperatures(s, waters, L):
    """Translational and rotational temperatures (K) of rigid waters (atom indices [n, 3])."""
    m = np.asarray(s.mass).reshape(-1)[waters]
    p = np.asarray(s.momentum)[waters]
    R = np.asarray(s.position)[waters]
    R = R[:, :1] + (R - R[:, :1] - L * np.round((R - R[:, :1]) / L))
    M, P = m.sum(1), p.sum(1)
    ke_t = 0.5 * np.sum(P ** 2 / M[:, None])
    r = R - (np.einsum("wa,wax->wx", m, R) / M[:, None])[:, None]
    v = p / m[..., None] - (P / M[:, None])[:, None]
    ang = np.sum(m[..., None] * np.cross(r, v), 1)
    ke_r = 0.0
    for w in range(len(M)):
        I = sum(m[w, a] * (np.dot(r[w, a], r[w, a]) * np.eye(3) - np.outer(r[w, a], r[w, a])) for a in range(3))
        ke_r += 0.5 * ang[w] @ np.linalg.solve(I, ang[w])
    n, k = len(M), UNIT["temperature"]
    return 2 * ke_t / (3 * n - 3) / k, 2 * ke_r / (3 * n) / k


def test_constrained_nose_hoover_equipartition():
    """Rigid water under the constrained Nose-Hoover chain (3N - N_c - 3 degrees of freedom):
    the kinetic temperature, and the waters' translational and rotational temperatures each,
    average the target (300 K) within 6 %."""
    atoms = _water64()
    cons, topo = _constraints(atoms, "water")
    toy = Toy(atoms)
    R, m, L = _on_constraints(atoms, cons)
    kT = _kT(300.0)
    force = jax.jit(lambda R, **kw: toy.force(R, L))
    init, apply = C.nvt_nose_hoover(force, cons, _dt(2.0), kT, L, tau=_dt(2.0) * 50)
    s = jax.jit(lambda R: init(jax.random.PRNGKey(3), R, kT=kT, mass=m))(R)
    assert s.chain.degrees_of_freedom == 381
    s = _run(apply, s, 1000)
    T, Tt, Tr = [], [], []
    for _ in range(60):
        s = _run(apply, s, 50)
        ke = float(jax_md.quantity.kinetic_energy(momentum=s.momentum, mass=s.mass))
        T.append(2 * ke / cons.dof() / UNIT["temperature"])
        t, r = _rigid_water_temperatures(s, topo.waters, np.asarray(L))
        Tt.append(t)
        Tr.append(r)
    for name, v in (("T", T), ("T_trans", Tt), ("T_rot", Tr)):
        assert abs(np.mean(v) / 300.0 - 1) < 0.06, (name, np.mean(v))


def test_constrained_langevin_and_nose_hoover_keep_constraints():
    """g-BAOAB Langevin and the Nose-Hoover chain on benzoic acid + waters (h_bonds_water): the
    constraints hold after 300 steps of 2 fs; Langevin keeps the total momentum zero."""
    atoms = _benzoic()
    cons, _ = _constraints(atoms, "h_bonds_water")
    toy = Toy(atoms)
    R, m, L = _on_constraints(atoms, cons)
    kT = _kT(300.0)
    force = jax.jit(lambda R, **kw: toy.force(R, L))
    for init, apply in (C.nvt_langevin(force, cons, _dt(2.0), kT, L, gamma=1.0 / (_dt(2.0) * 50)),
                        C.nvt_nose_hoover(force, cons, _dt(2.0), kT, L)):
        s = jax.jit(lambda R: init(jax.random.PRNGKey(5), R, kT=kT, mass=m))(R)
        s = _run(apply, s, 300)
        dr, dv = cons.violation(s.position, s.momentum, s.mass, L)
        assert float(dr) < 1e-9 and float(dv) < 1e-9
        assert float(jnp.max(jnp.abs(s.momentum.sum(0)))) < 1e-9


# ---- Monte Carlo barostat ------------------------------------------------------------

def test_molecule_scaling_keeps_molecules_rigid():
    """A volume move translates each molecule (its centre of mass scaled with the box): the
    constrained lengths and every intramolecular vector stay, also across the boundary."""
    atoms = _benzoic()
    atoms.positions += np.array([12.0, 12.0, 12.0])        # the molecule across the boundary
    atoms.wrap()
    cons, topo = _constraints(atoms, "h_bonds_water")
    R, m, L = _on_constraints(atoms, cons)
    mols = C.Molecules(topo, atoms.get_masses(), jnp.float64)
    u = mols.unwrapped(R, L)
    L1 = L * 1.05
    R1 = mols.scaled(R, L, L1)
    u1 = mols.unwrapped(R1, L1)
    for c in range(topo.n_molecules):
        idx = np.where(topo.molecule == c)[0]
        np.testing.assert_allclose(np.asarray(u1[idx] - u1[idx[0]]), np.asarray(u[idx] - u[idx[0]]), atol=1e-10)
    for g, q in zip(cons.groups, cons.vectors(R1, L1)):
        np.testing.assert_allclose(np.linalg.norm(np.asarray(q), axis=-1), g.lengths, rtol=1e-10)


def test_a_failed_constraint_step_raises_a_constraint_error():
    """The two-call steps say what failed where a step's positions are NaN from finite ones."""
    from types import SimpleNamespace
    from so3lr.flash.md import _shake_checked
    st = SimpleNamespace(position=jnp.zeros((3, 3)))
    assert _shake_checked(lambda st: st.position)(st) is st.position
    with pytest.raises(RuntimeError, match="bond lengths could not be restored"):
        _shake_checked(lambda st: st.position * jnp.nan)(st)


@pytest.mark.parametrize("n_waters", [64, 4])
def test_mc_barostat_ideal_gas_volume(monkeypatch, n_waters):
    """With no energy the Monte Carlo moves in ln V sample p(V) dV ~ V^N_mol exp(-P V / kT) dV:
    the mean volume is (N_mol + 1) kT / P (also at small N_mol, where missing the dV = V d(ln V)
    Jacobian or an asymmetric dV ~ V proposal shifts <V> by (N_mol - 1) / (N_mol + 1))."""
    monkeypatch.setattr(C, "MC_ADAPT_EVERY", 10 ** 9)       # a fixed move size: detailed balance
    atoms = _water64()[:3 * n_waters]
    cons, topo = _constraints(atoms, "water")
    assert topo.n_molecules == n_waters
    R, m, L = _on_constraints(atoms, cons)
    mols = C.Molecules(topo, atoms.get_masses(), jnp.float64)
    kT = _kT(300.0)
    V0 = float(jnp.prod(L))
    P = (mols.n_molecules + 1) * kT / V0                       # <V> = V0
    init, _, trial, decide = C.mc_npt(cons, mols, _dt(1.0), kT, P)
    s = init(jax.random.PRNGKey(0), R, L, m, 0.0, jnp.zeros_like(R))
    s = s.set(mc_scale=jnp.asarray(0.1 if n_waters > 10 else 0.35))

    def move(s, _):
        s, box1, R1, dV, logu = trial(s)
        s, _ = decide(s, box1, R1, dV, logu, jnp.zeros(()), jnp.zeros_like(R1))
        return s, jnp.prod(s.box)
    s, V = jax.jit(lambda s: jax.lax.scan(move, s, None, length=40000))(s)
    V = np.asarray(V)[4000:]
    assert abs(V.mean() / V0 - 1) < 0.025, V.mean() / V0
    # the variance too: <V^2> - <V>^2 = (N+1) (kT/P)^2
    assert abs(V.var() / ((mols.n_molecules + 1) * (kT / P) ** 2) - 1) < 0.15


# ---- the MD driver (perform_md_flash) on a stand-in engine -------------------------

class _ToyEngine:
    """FlashSO3LR as perform_md_flash uses it, around the toy force field: _energy_forces(R, L)
    with overflow emulation (a jitted loop overflows while ``overflows`` > 0, the engine's own
    call then widens), dE/d(strain) per axis, set_box within a 3 % margin."""
    P, device_mesh, K, maxh, vacuum, cuda_kernels, kernel_precision, box_margin = \
        1, None, 0, 0, False, None, "strict", 0.03

    def __init__(self, atoms, overflows=0, reference=None):
        # the force field's rest lengths from the input structure in its own box (a restart
        # builds the engine in the restart's box, which would change bonds across the boundary)
        self.toy = Toy(atoms if reference is None else reference)
        self.loops, self.overflows, self._overflowed, self.builds, self._own = {}, overflows, False, 0, False
        self._layout(np.diag(atoms.cell[:]))
        self._jit = jax.jit(self._energy_forces)

    def _layout(self, L):
        self.L = [float(v) for v in L]
        self.L_lo = [v * (1 - self.box_margin) for v in self.L]
        self.box = jnp.asarray(self.L)

    def _energy_forces(self, R, L=None, perm=None):
        L = self.box if L is None else L

        def strained(eps):
            return self.toy.energy(R * (1 + eps), L * (1 + eps))
        e, g = jax.value_and_grad(self.toy.energy)(R, L)
        w = jax.grad(strained)(jnp.zeros(3, R.dtype))
        over = self.overflows > 0 and not self._own          # traced into a jitted loop: it overflows
        self._overflowed |= over
        return e, -g, jnp.asarray(int(over)), w

    def widen(self):
        self.overflows -= 1
        self._overflowed = False
        self.loops = {}

    def energy_forces_strain(self, R, diag=False):
        if self._overflowed and self.overflows > 0:
            self.widen()
        self._own = True
        try:
            e, f, _, w = self._jit(R, self.box)
        finally:
            self._own = False
        return e, f, (w if diag else w.sum())

    def energy_forces(self, R):
        return self.energy_forces_strain(R)[:2]

    def set_box(self, L, exact_mesh=False):
        L = [float(v) for v in np.asarray(L, np.float64).reshape(-1)[:3]]
        if all(lo <= v <= (1 + self.box_margin) * b for v, lo, b in zip(L, self.L_lo, self.L)):
            self.box = jnp.asarray(L)
            return
        self._layout(L)
        self.loops, self.builds = {}, self.builds + 1


def _md(tmp_path, name, monkeypatch, atoms, overflows=0, **change):
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import md as flash_md
    d = tmp_path / name
    d.mkdir()
    s = dict(YAML_DEFAULTS, input_file=str(DATA / "water_64.xyz"), output_file=str(d / "out.hdf5"),
             output_format="hdf5", log_file=str(d / "out.log"), ensemble="nvt", precision="mixed",
             model_path="so3lr-tauri-m-2606", lr_cutoff=12.0, relax_before_run=False, md_dt=0.002,
             md_cycles=4, md_steps=10, save_buffer=2, restart_save_path=str(d / "r.npz"), md_T=300.0,
             constraints="water", seed=7)
    s.update(change)
    monkeypatch.chdir(d)
    engines = []

    def build(a, settings, dtype, **kw):
        engines.append(_ToyEngine(a, overflows, reference=atoms))
        return engines[-1], False
    monkeypatch.setattr(flash_md, "flash_problem", lambda settings, atoms, task="md": None)
    monkeypatch.setattr(flash_md, "build_engine", build)
    flash_md.perform_md_flash(s, restart=s.get("restart_load_path") is not None, atoms=atoms.copy())
    return d, (d / "out.log").read_text()


def _final(d):
    z = np.load(d / "r.npz")
    return {k: z[k] for k in z.files}


@pytest.mark.parametrize("ensemble", ["nve", "nvt", "nvt-langevin", "npt"])
def test_md_driver_with_constraints(tmp_path, monkeypatch, ensemble):
    """perform_md_flash with rigid water: the log names the constraints and the degrees of
    freedom, the final state is on the constraints, and four cycles in one run equal two plus
    two from the restart file (NPT: the Monte Carlo barostat, a move every 5 steps). A table
    overflow in the first cycle repeats it a step at a time to the same state."""
    atoms = _water64()
    extra = dict(ensemble=ensemble)
    if ensemble == "npt":
        extra.update(md_P=1.0, mc_barostat_interval=5)
    d4, log = _md(tmp_path, "four", monkeypatch, atoms, **extra)
    assert "Constraints: water: 192 constraints" in log and "degrees of freedom 381" in log, log[-3000:]
    assert "largest relative bond-length error" in log
    if ensemble == "npt":
        assert "Monte Carlo barostat: a volume move every 5 steps, 64 molecules" in log
        assert "volume moves accepted" in log
    a = _final(d4)
    cons, _ = _constraints(atoms, "water")
    L = jnp.asarray(a["box"])
    R = jnp.asarray(a["position"])
    dr, dv = cons.violation(R, jnp.asarray(a["momentum"]), jnp.asarray(a["mass"]).reshape(-1, 1), L)
    assert float(dr) < 1e-9 and float(dv) < 1e-9
    if ensemble == "nvt":
        assert int(a["thermostat_degrees_of_freedom"]) == 381
    d2, _ = _md(tmp_path, "two", monkeypatch, atoms, md_cycles=2, **extra)
    d22, log2 = _md(tmp_path, "two_more", monkeypatch, atoms, md_cycles=2, restart_load_path=str(d2 / "r.npz"),
                    **extra)
    b = _final(d22)
    for k in ("position", "momentum", "force"):
        np.testing.assert_allclose(b[k], a[k], atol=1e-9, err_msg=k)
    assert int(b["step"]) == 4
    dov, log_ov = _md(tmp_path, "overflow", monkeypatch, atoms, overflows=1, **extra)
    assert "cycle repeated a step at a time" in log_ov
    c = _final(dov)
    for k in ("position", "momentum"):
        np.testing.assert_allclose(c[k], a[k], atol=1e-8, err_msg=k)


def test_md_driver_constrains_a_flexible_restart(tmp_path, monkeypatch):
    """A restart of a flexible NVT run with constraints: positions and momenta put on the
    constraints, the thermostat's degrees of freedom 3N -> 3N - N_c - 3; and back to flexible."""
    atoms = _water64()
    d0, _ = _md(tmp_path, "flex", monkeypatch, atoms, constraints="none", md_cycles=1)
    assert int(_final(d0)["thermostat_degrees_of_freedom"]) == 576
    d1, log = _md(tmp_path, "rigid", monkeypatch, atoms, md_cycles=1, restart_load_path=str(d0 / "r.npz"))
    assert "Thermostat degrees of freedom 576 -> 381" in log
    assert int(_final(d1)["thermostat_degrees_of_freedom"]) == 381
    d2, log = _md(tmp_path, "flex_again", monkeypatch, atoms, constraints="none", md_cycles=1,
                  restart_load_path=str(d1 / "r.npz"))
    assert int(_final(d2)["thermostat_degrees_of_freedom"]) == 576


def test_a_constrained_restart_continues_flexible_on_the_standard_engine(tmp_path, monkeypatch):
    """The neighbour-list engine's thermostat counts 3N again (with the constrained run's 381 of 576
    it held 198 K instead of 300 K): without forces it scales the momenta to the target."""
    from types import SimpleNamespace
    from jax_md import partition
    from so3lr.cli import so3lr_md
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    d, _ = _md(tmp_path, "rigid", monkeypatch, _water64(), md_cycles=1)
    saved = _final(d)
    assert int(saved["thermostat_degrees_of_freedom"]) == 381
    monkeypatch.setattr(so3lr_md, "load_model", lambda *a, **k: SimpleNamespace(cutoff=4.5, lr_cutoff=10.0))
    monkeypatch.setattr(so3lr_md, "nbrs_cutoff", lambda pot: 4.5)

    def no_forces(**kw):
        neighbors = partition.neighbor_list(
            kw["displacement"], kw["box"], r_cutoff=4.5, dr_threshold=0.0,
            fractional_coordinates=kw["fractional_coordinates"],
            format=partition.NeighborListFormat.Sparse, disable_cell_list=True)
        return neighbors, neighbors, lambda R, **k: jnp.sum(R * 0.0)
    monkeypatch.setattr(so3lr_md, "process_model", no_forces)
    so3lr_md.perform_md(dict(
        YAML_DEFAULTS, input_file=str(DATA / "water_64.xyz"), output_file=str(d / "flex.extxyz"),
        output_format="extxyz", ensemble="nvt", md_T=300.0, md_dt=0.002, md_cycles=40, md_steps=50, save_buffer=40,
        lr_cutoff=10.0, precision="mixed", restart_load_path=str(d / "r.npz"), restart_save_path=str(d / "flex.npz")),
        restart=True)
    z = np.load(d / "flex.npz")
    assert int(z["thermostat_degrees_of_freedom"]) == 576
    from ase.io import read as read_frames
    T = [f.get_kinetic_energy() * 2 / (576 * units.metal_unit_system()["temperature"])
         for f in read_frames(d / "flex.extxyz", ":")]
    assert len(T) == 40
    assert np.mean(T[10:]) == pytest.approx(300.0, rel=0.05)


def test_md_driver_flexible_mc_barostat_and_mtk_restart(tmp_path, monkeypatch):
    """npt_barostat mc without constraints runs (3N - 3 degrees of freedom), and a restart
    from the MTK barostat's file into the MC barostat re-initialises the barostat."""
    atoms = _water64()
    d0, _ = _md(tmp_path, "mtk", monkeypatch, atoms, constraints="none", ensemble="npt", md_P=1.0, md_cycles=1)
    d1, log = _md(tmp_path, "mc", monkeypatch, atoms, constraints="none", ensemble="npt", md_P=1.0,
                  npt_barostat="mc", md_cycles=2, mc_barostat_interval=10, restart_load_path=str(d0 / "r.npz"))
    assert "saved with the mtk barostat; loading into the mc barostat" in log
    assert "volume moves accepted" in log
    assert str(_final(d1)["npt_barostat"]) == "mc"


def test_md_driver_refuses_the_mc_barostat_for_a_framework_before_it_starts(tmp_path, monkeypatch):
    from ase.build import bulk
    atoms = bulk("C", "diamond", a=3.567, cubic=True).repeat(4)
    monkeypatch.setattr(_ToyEngine, "__init__", lambda *a, **k: pytest.fail("an engine was built"))
    with pytest.raises(ValueError, match="bonded to their own periodic image"):
        _md(tmp_path, "mof", monkeypatch, atoms, constraints="none", ensemble="npt", md_P=1.0, npt_barostat="mc")


# ---- the CLI flags ------------------------------------------------------------------

@pytest.mark.parametrize("args,want", [
    (["nvt", "--constraints", "water"], dict(constraints="water")),
    (["nvt-langevin", "--constraints", "h_bonds"], dict(constraints="h_bonds")),
    (["nve", "--constraints", "h_bonds_water"], dict(constraints="h_bonds_water")),
    (["npt", "--constraints", "h_bonds_water", "--mc-barostat-interval", "10"],
     dict(constraints="h_bonds_water", mc_barostat_interval=10)),
    (["npt", "--npt-barostat", "mc"], dict(npt_barostat="mc")),
    (["npt"], dict()),
    (["nvt"], dict()),
])
def test_cli_flags_reach_the_md_settings(tmp_path, monkeypatch, args, want):
    """--constraints, --npt-barostat and --mc-barostat-interval reach the MD settings of every MD
    subcommand (no model is loaded); without them the settings carry none of the keys."""
    import shutil
    from click.testing import CliRunner
    from so3lr.cli import so3lr_cli
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATA / "water_64.xyz", tmp_path / "water.xyz")
    calls = []
    monkeypatch.setattr(so3lr_cli, "_execute_md", lambda settings, **kw: calls.append(settings))
    result = CliRunner().invoke(so3lr_cli.cli, args + ["--input", "water.xyz"])
    assert result.exit_code == 0, result.output
    keys = ("constraints", "npt_barostat", "mc_barostat_interval")
    assert {k: calls[0][k] for k in keys if k in calls[0]} == want


# ---- constraints with hydrogen mass repartitioning, and the MC barostat's strict energies ----

def _md_with(tmp_path, name, monkeypatch, atoms, factory, **change):
    """_md with engines from factory(atoms in the run's box, kernel_precision) (the MC barostat's
    strict energy engine is built with kernel_precision 'strict'); returns (dir, log, engines)."""
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import md as flash_md
    d = tmp_path / name
    d.mkdir()
    s = dict(YAML_DEFAULTS, input_file=str(DATA / "water_64.xyz"), output_file=str(d / "out.hdf5"),
             output_format="hdf5", log_file=str(d / "out.log"), ensemble="nvt", precision="mixed",
             model_path="so3lr-tauri-m-2606", lr_cutoff=12.0, relax_before_run=False, md_dt=0.002,
             md_cycles=4, md_steps=10, save_buffer=2, restart_save_path=str(d / "r.npz"), md_T=300.0,
             constraints="water", seed=7)
    s.update(change)
    monkeypatch.chdir(d)
    engines = []

    def build(a, settings, dtype, kernel_precision=None, **kw):
        engines.append(factory(a, kernel_precision))
        return engines[-1], False
    monkeypatch.setattr(flash_md, "flash_problem", lambda settings, atoms, task="md": None)
    monkeypatch.setattr(flash_md, "build_engine", build)
    flash_md.perform_md_flash(s, restart=s.get("restart_load_path") is not None, atoms=atoms.copy())
    return d, (d / "out.log").read_text(), engines


class _FastToyEngine(_ToyEngine):
    """The toy on 'fast kernels': the same forces, its energy off by bias x volume (the MD steps
    do not see it; Monte Carlo volume moves that compare these energies do)."""
    kernel_precision = "fast"

    def __init__(self, atoms, bias=0.0, **kw):
        self.bias = bias
        super().__init__(atoms, **kw)

    def _energy_forces(self, R, L=None, perm=None):
        e, f, over, w = super()._energy_forces(R, L, perm=perm)
        return e + self.bias * jnp.prod(self.box if L is None else L), f, over, w


class _SpyToyEngine(_ToyEngine):
    """The toy on strict kernels, recording the box of each energy_forces call."""
    kernel_precision = "strict"

    def __init__(self, atoms, **kw):
        self.calls = []
        super().__init__(atoms, **kw)

    def energy_forces(self, R):
        self.calls.append(np.asarray(self.box).copy())
        return super().energy_forces(R)


def test_mc_barostat_volume_moves_use_the_strict_engine(tmp_path, monkeypatch):
    """MD steps on a 'fast' engine whose energy is off by 1 eV/A^3 x V, volume moves on a second,
    strict engine (mc_energy_kernels strict, the default): the run is the strict-only run (same
    positions, momenta and box), with two strict energies per move (the old box and the trial
    box). With mc_energy_kernels md the biased energies decide and the box shrinks."""
    atoms = _water64()
    npt = dict(ensemble="npt", md_P=1.0, mc_barostat_interval=5)
    ref = lambda a, kp: _ToyEngine(a, reference=atoms)                                   # noqa: E731
    d0, log0, e0 = _md_with(tmp_path, "strict_only", monkeypatch, atoms, ref, **npt)
    assert len(e0) == 1 and "MD steps and volume moves on strict kernels" in log0

    def split(a, kp):
        return _SpyToyEngine(a, reference=atoms) if kp == "strict" else _FastToyEngine(a, bias=1.0, reference=atoms)
    d1, log1, e1 = _md_with(tmp_path, "split", monkeypatch, atoms, split, **npt)
    assert [type(e).__name__ for e in e1] == ["_FastToyEngine", "_SpyToyEngine"]
    assert "a second engine on strict kernels" in log1
    a, b = _final(d0), _final(d1)
    for k in ("position", "momentum", "force", "box"):
        np.testing.assert_allclose(b[k], a[k], atol=1e-8, err_msg=k)
    moves = int(np.asarray(b["mc_total"])[0])
    assert moves == 8 and len(e1[1].calls) == 2 * moves
    # the biased energies deciding (mc_energy_kernels md): every expansion rejected, every
    # compression accepted; 40 moves of up to 1 % shrink the box by ~10 %
    d2, log2, e2 = _md_with(tmp_path, "md_kernels", monkeypatch, atoms,
                            lambda a, kp: _FastToyEngine(a, bias=1.0, reference=atoms), mc_energy_kernels="md",
                            **dict(npt, mc_barostat_interval=1))
    assert len(e2) == 1 and "compare fast-kernel energies" in log2
    c = _final(d2)
    assert np.prod(c["box"]) < 0.95 * np.prod(np.diag(atoms.cell[:]))


@pytest.mark.parametrize("ensemble", ["nve", "nvt", "npt"])
def test_md_driver_hmr_with_constraints(tmp_path, monkeypatch, ensemble):
    """hydrogen_mass 4.032 with rigid water: every H at 4.032, each O at 15.999 - 2 x 3.024, in the
    state and the restart file; the run stays on the constraints, whose cluster matrices take the
    repartitioned masses (with the elements' masses the positions would leave them); the degrees of
    freedom are 3N - N_c - 3; four cycles equal two plus two from the restart, the second leg
    giving hydrogen_mass again (already at it)."""
    atoms = _water64()
    extra = dict(ensemble=ensemble, hydrogen_mass=4.032)
    if ensemble == "npt":
        extra.update(md_P=1.0, mc_barostat_interval=5)
    d4, log = _md(tmp_path, "four", monkeypatch, atoms, **extra)
    assert "128 of 128 H atoms set from 1.008 to 4.032 amu" in log
    assert "degrees of freedom 381" in log
    a = _final(d4)
    m = np.asarray(a["mass"]).reshape(-1)
    np.testing.assert_allclose(m[atoms.numbers == 1], 4.032)
    np.testing.assert_allclose(m[atoms.numbers == 8], 15.999 - 2 * (4.032 - 1.008), atol=1e-3)
    assert m.sum() == pytest.approx(atoms.get_masses().sum(), abs=1e-9)
    cons, _ = _constraints(atoms, "water")
    dr, dv = cons.violation(jnp.asarray(a["position"]), jnp.asarray(a["momentum"]), jnp.asarray(m)[:, None],
                            jnp.asarray(a["box"]))
    assert float(dr) < 1e-9 and float(dv) < 1e-9
    d2, _ = _md(tmp_path, "two", monkeypatch, atoms, md_cycles=2, **extra)
    d22, log2 = _md(tmp_path, "two_more", monkeypatch, atoms, md_cycles=2, restart_load_path=str(d2 / "r.npz"),
                    **extra)
    assert "already at 4.032 amu" in log2
    b = _final(d22)
    for k in ("position", "momentum", "force", "mass"):
        np.testing.assert_allclose(b[k], a[k], atol=1e-9, err_msg=k)


def test_md_driver_hmr_on_an_mc_barostat_restart(tmp_path, monkeypatch):
    """A Monte Carlo barostat restart (Cartesian positions) of a run with the elements' masses,
    continued with hydrogen_mass: the H find their O at the restart's positions (not those times
    the box), masses and momenta are converted, and the run stays on the constraints."""
    atoms = _water64()
    npt = dict(ensemble="npt", md_P=1.0, mc_barostat_interval=5)
    d0, _ = _md(tmp_path, "normal", monkeypatch, atoms, md_cycles=2, **npt)
    d1, log = _md(tmp_path, "hmr", monkeypatch, atoms, md_cycles=2, restart_load_path=str(d0 / "r.npz"),
                  hydrogen_mass=3.024, **npt)
    assert "128 of 128 H atoms set from 1.008 to 3.024 amu (restart's masses)" in log
    a = _final(d1)
    m = np.asarray(a["mass"]).reshape(-1)
    np.testing.assert_allclose(m[atoms.numbers == 1], 3.024)
    cons, _ = _constraints(atoms, "water")
    dr, dv = cons.violation(jnp.asarray(a["position"]), jnp.asarray(a["momentum"]), jnp.asarray(m)[:, None],
                            jnp.asarray(a["box"]))
    assert float(dr) < 1e-9 and float(dv) < 1e-9
    assert str(a["npt_barostat"]) == "mc" and int(a["md_step"]) == 40


def test_md_driver_solute_scope_with_h_bonds_water(tmp_path, monkeypatch):
    """Benzoic acid in water, h_bonds_water, hydrogen_mass 4.032 with scope solute: the acid's H at
    4.032 and the waters' at 1.008 (their O at 15.999); the run stays on every constraint."""
    atoms = _benzoic()
    d, log = _md(tmp_path, "solute", monkeypatch, atoms, constraints="h_bonds_water", hydrogen_mass=4.032,
                 hydrogen_mass_scope="solute", md_cycles=2)
    assert "hydrogen_mass_scope solute" in log
    a = _final(d)
    m = np.asarray(a["mass"]).reshape(-1)
    cons, topo = _constraints(atoms, "h_bonds_water")
    wh = topo.waters[:, 1:].reshape(-1)
    acid_h = np.setdiff1d(np.where(atoms.numbers == 1)[0], wh)
    np.testing.assert_allclose(m[wh], 1.008, atol=1e-6)
    np.testing.assert_allclose(m[topo.waters[:, 0]], 15.999, atol=1e-6)
    np.testing.assert_allclose(m[acid_h], 4.032)
    assert m.sum() == pytest.approx(atoms.get_masses().sum(), abs=1e-9)
    dr, dv = cons.violation(jnp.asarray(a["position"]), jnp.asarray(a["momentum"]), jnp.asarray(m)[:, None],
                            jnp.asarray(np.diag(atoms.cell[:])))
    assert float(dr) < 1e-9 and float(dv) < 1e-9


def test_md_driver_stops_a_run_that_blew_up(tmp_path, monkeypatch):
    """A cycle ending above BLOWUP_FACTOR x the run's temperature raises (a blown-up run can stay
    finite); here the factor is set so low that 300 K counts."""
    from so3lr.flash import md as flash_md
    monkeypatch.setattr(flash_md, "BLOWUP_FACTOR", 1e-3)
    with pytest.raises(RuntimeError, match="diverged: temperature"):
        _md(tmp_path, "blown", monkeypatch, _water64(), md_cycles=2)


def test_cli_flags_for_hmr_scope_and_mc_energy_kernels(tmp_path, monkeypatch):
    """--hydrogen-mass-scope and --mc-energy-kernels reach the MD settings; left out, the settings
    carry neither (the YAML defaults, all and strict, apply)."""
    import shutil
    from click.testing import CliRunner
    from so3lr.cli import so3lr_cli
    monkeypatch.chdir(tmp_path)
    shutil.copy(DATA / "water_64.xyz", tmp_path / "water.xyz")
    calls = []
    monkeypatch.setattr(so3lr_cli, "_execute_md", lambda settings, **kw: calls.append(settings))
    args = ["npt", "--input", "water.xyz", "--constraints", "h_bonds_water", "--hydrogen-mass", "4.032"]
    result = CliRunner().invoke(so3lr_cli.cli, args + ["--hydrogen-mass-scope", "solute", "--mc-energy-kernels", "md"])
    assert result.exit_code == 0, result.output
    assert calls[-1]["hydrogen_mass_scope"] == "solute" and calls[-1]["mc_energy_kernels"] == "md"
    assert calls[-1]["hydrogen_mass"] == 4.032
    result = CliRunner().invoke(so3lr_cli.cli, args)
    assert result.exit_code == 0, result.output
    assert "hydrogen_mass_scope" not in calls[-1] and "mc_energy_kernels" not in calls[-1]
    result = CliRunner().invoke(so3lr_cli.cli, args + ["--hydrogen-mass-scope", "water"])
    assert result.exit_code == 2


# ---- constrained & MC-NPT integration with Verlet skin & single-VJP r-RESPA ---------

def test_verlet_skin_and_respa_with_constraints_and_mc_npt():
    """Settings validation for combining verlet_skin and respa_lr with constraints and MC NPT."""
    from so3lr.flash import check

    base = dict(ensemble="nvt", lr_cutoff=12.0, md_steps=100)
    assert check.settings_problem(dict(base, verlet_skin=0.8, respa_lr=2, constraints="water")) is None
    assert "npt_barostat mc" in check.settings_problem(dict(base, ensemble="npt", respa_lr=2))
    assert check.settings_problem(dict(base, ensemble="npt", npt_barostat="mc", respa_lr=2)) is None
    assert check.settings_problem(dict(base, ensemble="npt", constraints="water", respa_lr=2)) is None


def test_constrained_respa_nve_reversibility_and_order():
    """SETTLE/RATTLE-constrained single-VJP r-RESPA-n (unconstrained case is in test_flash_respa.py):
    1) n_respa=1 matches standard RATTLE velocity-Verlet identically.
    2) n_respa=3 is strictly time-reversible to ~1e-10 and satisfies constraints to <1e-10.
    3) Energy fluctuation scales as O(dt^2) when halving dt."""
    cmode = "water"
    atoms = _water64()
    cons, _ = _constraints(atoms, cmode)
    toy = Toy(atoms)
    box = jnp.asarray(np.diag(atoms.cell[:]), jnp.float64)
    mass = jnp.asarray(atoms.get_masses(), jnp.float64)[:, None]
    R0 = jnp.asarray(atoms.get_positions(), jnp.float64)
    if cons.groups:
        R0, _ = cons.project_positions(R0, mass, box)
        R0 = jnp.mod(R0, box)

    def e_fast_fn(R):
        return 0.75 * toy.energy(R, box)

    def e_slow_fn(R):
        return 0.25 * toy.energy(R, box)

    g_fast = jax.grad(e_fast_fn)
    g_slow = jax.grad(e_slow_fn)

    def make_evals(n_respa):
        def eval_fast(R, car):
            return -g_fast(R), car

        def eval_comb(R, car):
            e_tot = toy.energy(R, box)
            f_comb = -g_fast(R) - float(n_respa) * g_slow(R)
            return e_tot, f_comb, car
        return eval_fast, eval_comb

    # 1) Equivalence at n_respa=1
    dt = jnp.asarray(0.02, jnp.float64)
    kT = jnp.asarray(0.02585, jnp.float64)
    init_ref, apply_ref = C.nve(lambda R, **kw: -jax.grad(toy.energy)(R, box), cons, dt, box)
    st0 = init_ref(jax.random.PRNGKey(3), R0, kT, mass)
    st_ref = jax.jit(lambda s: jax.lax.fori_loop(0, 10, lambda _, x: apply_ref(x), s))(st0)
    ef1, ec1 = make_evals(1)
    macro1 = C.respa_nve(ef1, ec1, dt, 1, box, cons=cons)
    st_r1, _, _ = jax.jit(lambda s: jax.lax.fori_loop(0, 10, lambda _, c: macro1(c[0], c[2]), (s, jnp.zeros(()), None)))(st0)
    np.testing.assert_allclose(st_r1.position, st_ref.position, atol=1e-11)
    np.testing.assert_allclose(st_r1.momentum, st_ref.momentum, atol=1e-11)

    # 2) Exact time-reversibility at n_respa=3
    ef3, ec3 = make_evals(3)
    macro3 = C.respa_nve(ef3, ec3, dt, 3, box, cons=cons)
    _, F_comb0, _ = ec3(st0.position, None)
    st_fwd0 = st0.set(force=F_comb0)
    run_n = jax.jit(lambda s, n: jax.lax.fori_loop(0, n, lambda _, c: macro3(c[0], c[2]), (s, jnp.zeros(()), None)))
    st_mid, _, _ = run_n(st_fwd0, 5)
    if cons.groups:
        dr, dv = cons.violation(st_mid.position, st_mid.momentum, st_mid.mass, box)
        assert float(dr) < 1e-10 and float(dv) < 1e-10
    st_rev = st_mid.set(momentum=-st_mid.momentum)
    st_back, _, _ = run_n(st_rev, 5)
    np.testing.assert_allclose(C._mi(st_back.position - st_fwd0.position, box), 0.0, atol=1e-10)
    np.testing.assert_allclose(-st_back.momentum, st_fwd0.momentum, atol=1e-10)

    # 3) Second-order energy conservation (halving dt cuts energy std by ~4x)
    def energy_std(dt_val, n_macro):
        m_step = C.respa_nve(ef3, ec3, dt_val, 3, box, cons=cons)

        def scan_body(st, _):
            st1, pe, _ = m_step(st, None)
            ke = jax_md.quantity.kinetic_energy(momentum=st1.momentum, mass=st1.mass)
            return st1, pe + ke
        _, Etot = jax.jit(lambda s: jax.lax.scan(scan_body, s, None, length=n_macro))(st_fwd0)
        return float(np.std(np.asarray(Etot)))

    std_coarse = energy_std(dt, 15)
    std_fine = energy_std(0.5 * dt, 30)
    ratio = std_coarse / std_fine
    assert ratio > 3.2, f"expected ~4x O(dt^2) reduction for {cmode}, got {ratio:.2f} ({std_coarse:.3e} vs {std_fine:.3e})"


class _RespaSkinToyEngine(_ToyEngine):
    """Toy engine exposing exact Verlet skin (verlet_init, verlet_fn) and single-VJP r-RESPA
    (respa_mean_field, respa_fns, respa_verlet_fns) around Toy, for testing perform_md_flash."""

    def __init__(self, atoms, overflows=0, reference=None):
        super().__init__(atoms, overflows=overflows, reference=reference)
        self.vl_inits = 0

    def widen(self):
        self.overflows -= 1
        self._overflowed = False
        self.loops = {}
        self.builds += 1

    def _skin_layout(self, skin):
        if skin <= 0:
            raise ValueError("skin must be > 0")
        return 4.5 + float(skin), 64, (3, 3, 3)

    def verlet_init(self, R, L=None, skin=0.8):
        self._skin_layout(skin)
        self.vl_inits += 1
        L_arr = self.box if L is None else jnp.asarray(L, jnp.float64)
        return (jnp.asarray(R, jnp.float64), L_arr.astype(jnp.float64), jnp.zeros((), jnp.int32))

    def verlet_fn(self, skin=0.8):
        self._skin_layout(skin)

        @jax.jit
        def eval_vl(R, L, vl):
            e, f, over, w = self._energy_forces(R, L)
            R_ref, L_ref, cnt = vl
            return e, f, over, w, (R_ref, L_ref, cnt + 1)
        return eval_vl

    def respa_mean_field(self, R, L=None, move_self_bg=True):
        return (jnp.asarray(0.75, jnp.float64), jnp.asarray(0.25, jnp.float64))

    def respa_fns(self, n_respa=4, move_self_bg=True):
        @jax.jit
        def eval_fast(R, L, mf, perm=None):
            e, f, over, w = self._energy_forces(R, L, perm=perm)
            return mf[0] * e, mf[0] * f, over, mf[0] * w

        @jax.jit
        def eval_comb(R, L, mf, perm=None):
            e, f, over, w = self._energy_forces(R, L, perm=perm)
            scale = mf[0] + float(n_respa) * mf[1]
            return e, scale * f, over, scale * w
        return eval_fast, eval_comb

    def respa_verlet_fns(self, n_respa=4, skin=0.8, move_self_bg=True):
        self._skin_layout(skin)
        ef_r, ec_r = self.respa_fns(n_respa=n_respa, move_self_bg=move_self_bg)

        @jax.jit
        def eval_fast(R, L, mf, vl):
            e, f, over, w = ef_r(R, L, mf)
            return e, f, over, w, (vl[0], vl[1], vl[2] + 1)

        @jax.jit
        def eval_comb(R, L, mf, vl):
            e, f, over, w = ec_r(R, L, mf)
            return e, f, over, w, (vl[0], vl[1], vl[2] + 1)
        return eval_fast, eval_comb


@pytest.mark.parametrize("ensemble,extra", [
    ("nvt", dict(constraints="water")),
    ("nvt-langevin", dict(constraints="water")),
    ("npt", dict(constraints="water", md_P=1.0, mc_barostat_interval=5, hydrogen_mass=4.032)),
])
def test_md_driver_verlet_skin_matches_exact(tmp_path, monkeypatch, ensemble, extra):
    """Exact Verlet skin in perform_md_flash reproduces the non-skin trajectory identically across
    constrained NVT, constrained NVT-Langevin, and constrained+HMR MC NPT (single-pass SETTLE),
    and recovers cleanly from a simulated table overflow."""
    atoms = _water64()
    factory = lambda a, kp: _RespaSkinToyEngine(a, reference=atoms)                      # noqa: E731
    d0, _, _ = _md_with(tmp_path, "ref", monkeypatch, atoms, factory, ensemble=ensemble, **extra)
    d1, log1, e1 = _md_with(tmp_path, "skin", monkeypatch, atoms, factory, ensemble=ensemble,
                            verlet_skin=0.8, **extra)
    assert "exact Verlet neighbor-list skin 0.8 A" in log1
    assert e1[0].vl_inits >= 1
    a, b = _final(d0), _final(d1)
    for k in ("position", "momentum", "force", "box"):
        np.testing.assert_allclose(b[k], a[k], atol=1e-10, err_msg=f"{ensemble} {k}")

    # Simulated overflow recovery on skin path
    factory_ov = lambda a, kp: _RespaSkinToyEngine(a, overflows=1, reference=atoms)      # noqa: E731
    d2, log2, _ = _md_with(tmp_path, "skin_ov", monkeypatch, atoms, factory_ov, ensemble=ensemble,
                           verlet_skin=0.8, **extra)
    assert "a step overflowed" in log2
    c = _final(d2)
    for k in ("position", "momentum", "force", "box"):
        np.testing.assert_allclose(c[k], a[k], atol=1e-10, err_msg=f"{ensemble} overflow {k}")


@pytest.mark.parametrize("ensemble,extra", [
    ("nve", dict(constraints="water", hydrogen_mass=4.032)),
    ("nvt", dict(constraints="water", hydrogen_mass=4.032)),
    ("nvt-langevin", dict(constraints="water")),
    ("npt", dict(constraints="water", md_P=1.0, mc_barostat_interval=4, md_steps=8, hydrogen_mass=4.032)),
    ("npt", dict(constraints="none", md_dt=0.0001, md_P=1.0, npt_barostat="mc", mc_barostat_interval=4, md_steps=8)),
])
def test_md_driver_respa_with_skin_constraints_and_restart(tmp_path, monkeypatch, ensemble, extra):
    """Single-VJP r-RESPA + exact Verlet skin through perform_md_flash across NVE, NVT,
    NVT-Langevin, and MC-NPT (flexible and constrained+HMR):
    - Constraints hold to <1e-9.
    - Saved checkpoints carry true physical F_total (not F_comb).
    - 2 + 2 restarted cycles reproduce 4 continuous cycles to <1e-9."""
    atoms = _water64()
    if extra.get("constraints") == "none":
        atoms.set_momenta(None)  # start at 300 K so every flexible water is still found at the restart
    factory = lambda a, kp: _RespaSkinToyEngine(a, reference=atoms)                      # noqa: E731
    cfg = dict(ensemble=ensemble, respa_lr=2, verlet_skin=0.8, md_cycles=4, md_steps=8)
    cfg.update(extra)
    d4, log4, _ = _md_with(tmp_path, "four", monkeypatch, atoms, factory, **cfg)
    assert "single-VJP symplectic r-RESPA" in log4
    assert "exact Verlet neighbor-list skin 0.8 A" in log4
    a = _final(d4)
    # Saved checkpoint force must equal exact physical F_total at the saved positions/box
    toy = Toy(atoms)
    _, F_phys = jax.value_and_grad(toy.energy)(jnp.asarray(a["position"]), jnp.asarray(a["box"]))
    np.testing.assert_allclose(a["force"], -F_phys, atol=1e-10)
    if cfg.get("constraints", "none") != "none":
        cons, _ = _constraints(atoms, cfg["constraints"])
        m = np.asarray(a["mass"]).reshape(-1, 1)
        dr, dv = cons.violation(jnp.asarray(a["position"]), jnp.asarray(a["momentum"]),
                                jnp.asarray(m), jnp.asarray(a["box"]))
        assert float(dr) < 1e-9 and float(dv) < 1e-9
    # 2 + 2 restart continuity
    d2, _, _ = _md_with(tmp_path, "two", monkeypatch, atoms, factory, **dict(cfg, md_cycles=2))
    d22, _, _ = _md_with(tmp_path, "two_more", monkeypatch, atoms, factory,
                         **dict(cfg, md_cycles=2, restart_load_path=str(d2 / "r.npz")))
    b = _final(d22)
    for k in ("position", "momentum", "force", "box"):
        np.testing.assert_allclose(b[k], a[k], atol=1e-9, err_msg=f"{ensemble} restart {k}")


def test_gpu_flash_md_verlet_skin_respa_constraints_hmr(tmp_path, monkeypatch):
    """End-to-end live CUDA GPU test of perform_md_flash with exact Verlet skin + single-VJP
    r-RESPA + rigid water constraints + HMR + MC NPT barostat on 512-molecule (1,536-atom) water."""
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import check, md as flash_md
    if check.device_problem() is not None:
        pytest.skip("requires GPU")
    from so3lr.flash import cuda as flash_cuda
    if flash_cuda.problem() is not None:
        pytest.skip("requires CUDA kernels")

    atoms = _water64().repeat((2, 2, 2))  # 1,536 atoms, 24.8 A cube (>= 3*(4.5+0.8)=15.9 A)
    xyz = tmp_path / "water512.xyz"
    atoms.write(xyz)

    def _run(name, **extra):
        d = tmp_path / name
        d.mkdir()
        s = dict(
            YAML_DEFAULTS,
            input_file=str(xyz),
            output_file=str(d / "out.hdf5"),
            output_format="hdf5",
            log_file=str(d / "out.log"),
            restart_save_path=str(d / "r.npz"),
            ensemble="nve",
            precision="mixed",
            model_path="so3lr-tauri-m-2606",
            lr_cutoff=10.0,
            kspace_electrostatics="pme",
            kspace_smearing=2.0,
            kspace_spacing=1.55,
            kspace_dispersion="pme",
            kspace_dispersion_smearing=2.0,
            kspace_dispersion_spacing=3.0,
            relax_before_run=False,
            md_dt=0.002,
            md_cycles=2,
            md_steps=8,
            save_buffer=2,
            md_T=300.0,
            init_T=300.0,
            constraints="water",
            hydrogen_mass=4.032,
            seed=11,
            overwrite=True,
        )
        s.update(extra)
        monkeypatch.chdir(d)
        flash_md.perform_md_flash(s, restart=False, atoms=atoms.copy())
        return _final(d), (d / "out.log").read_text()

    # 1) Exact Verlet skin matches non-skin NVE on real CUDA kernels
    a0, _ = _run("nve_ref")
    a1, log1 = _run("nve_skin", verlet_skin=0.8)
    assert "exact Verlet neighbor-list skin 0.8 A" in log1
    np.testing.assert_allclose(a1["position"], a0["position"], atol=1e-4)
    np.testing.assert_allclose(a1["force"], a0["force"], atol=1e-3)

    # 2) r-RESPA-2 + Verlet skin + rigid water + HMR + MC NPT with strict MC energies
    a2, log2 = _run("mcnpt_respa_skin", ensemble="npt", md_P=1.0, respa_lr=2, verlet_skin=0.8,
                    mc_barostat_interval=4, mc_energy_kernels="strict")
    assert "single-VJP symplectic r-RESPA" in log2
    assert "a second engine on strict kernels" in log2
    cons, _ = _constraints(atoms, "water")
    m = np.asarray(a2["mass"]).reshape(-1, 1)
    dr, dv = cons.violation(jnp.asarray(a2["position"]), jnp.asarray(a2["momentum"]),
                            jnp.asarray(m), jnp.asarray(a2["box"]))
    assert float(dr) < 1e-9 and float(dv) < 1e-9
    assert str(a2["npt_barostat"]) == "mc" and int(a2["md_step"]) == 16
