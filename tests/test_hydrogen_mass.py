"""Hydrogen mass repartitioning (``hydrogen_mass``, so3lr.hydrogen_mass): mass conservation,
bonded heavy-atom assignment across orthorhombic and triclinic periodic boundaries, momenta
rescaling, restarts, CLI/settings integration, and HDF5/extxyz persistence across engines."""
from pathlib import Path

import ase
import ase.io
import h5py
import jax
import jax.numpy as jnp
import jax_md
import numpy as np
import pytest
from ase.data import atomic_masses

from so3lr import hydrogen_mass as hmr
from so3lr.bonds import Bonds

pytestmark = pytest.mark.usefixtures("x64")

MH, MC, MN, MO = (float(atomic_masses[z]) for z in (1, 6, 7, 8))


def _waters_and_methylamine(L=10.0):
    """Three waters in a periodic box of side L, one with an H across the boundary (it is
    wrapped to the far side), and a methylamine (CH3NH2)."""
    water = np.array([[0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0]])
    pos, num = [], []
    for shift in ([0.3, 5.0, 5.0], [5.0, 2.0, 2.0], [5.0, 8.0, 7.0]):
        pos += list(water + shift)
        num += [8, 1, 1]
    # methylamine: C at the origin of its frame, N 1.47 A along x
    c, n = np.array([2.0, 2.0, 7.0]), np.array([3.47, 2.0, 7.0])
    pos += [c, n, c + [-0.36, 1.03, 0.0], c + [-0.36, -0.51, 0.89], c + [-0.36, -0.51, -0.89],
            n + [0.34, 0.94, 0.0], n + [0.34, -0.47, 0.82]]
    num += [6, 7, 1, 1, 1, 1, 1]
    atoms = ase.Atoms(numbers=num, positions=pos, cell=[L, L, L], pbc=True)
    atoms.wrap()                     # the first water's H at x = -0.457 goes to 9.543
    return atoms


def test_every_h_takes_mass_from_its_bonded_heavy_atom():
    atoms = _waters_and_methylamine()
    numbers, L = atoms.numbers, np.diag(atoms.cell[:])
    assert atoms.positions[2, 0] > 9.0                      # wrapped across the boundary
    hydrogens = np.flatnonzero(numbers == 1)
    partner = Bonds(numbers, atoms.positions, L).h_parent[hydrogens]
    assert partner.tolist() == [0, 0, 3, 3, 6, 6, 9, 9, 9, 10, 10]
    # 3x3 orthorhombic cell matrix gives the exact same assignment
    assert Bonds(numbers, atoms.positions, atoms.cell[:]).h_parent[hydrogens].tolist() == partner.tolist()
    masses, report = hmr.repartition(numbers, atoms.get_masses(), atoms.positions, L, 3.024)
    d = 3.024 - MH
    np.testing.assert_allclose(masses[numbers == 1], 3.024)
    np.testing.assert_allclose(masses[[0, 3, 6]], MO - 2 * d)
    np.testing.assert_allclose(masses[9], MC - 3 * d)
    np.testing.assert_allclose(masses[10], MN - 2 * d)
    assert masses.sum() == pytest.approx(atoms.get_masses().sum(), abs=1e-9)
    assert report["n_changed"] == report["n_h"] == 11 and report["n_donors"] == 5
    assert report["heavy_min_symbol"] == "C" and report["heavy_min"] == pytest.approx(MC - 3 * d)
    # without the box the wrapped H is 9.5 A from its O: no heavy atom within bonding distance
    with pytest.raises(ValueError, match="no heavy atom within bonding distance"):
        hmr.repartition(numbers, atoms.get_masses(), atoms.positions, None, 3.024)


def test_triclinic_cell_wraps_bonds_and_water_detection():
    """A tilted triclinic cell wraps an O-H bond across an oblique face; the H's heavy atom
    and the water are found under minimum image."""
    cell = np.array([[10.0, 0.0, 0.0], [2.5, 10.0, 0.0], [1.5, 1.0, 10.0]])
    water = np.array([[0.15, 0.20, 0.20], [0.907, 0.786, 0.20], [-0.607, 0.786, 0.20]])
    c = np.array([5.0, 5.0, 5.0])
    ch4 = [c, c + [0.63, 0.63, 0.63], c + [-0.63, -0.63, 0.63],
           c + [-0.63, 0.63, -0.63], c + [0.63, -0.63, -0.63]]
    atoms = ase.Atoms(numbers=[8, 1, 1, 6, 1, 1, 1, 1], positions=list(water) + ch4, cell=cell, pbc=True)
    atoms.wrap()
    assert np.linalg.norm(atoms.positions[2] - atoms.positions[0]) > 5.0
    bonds = Bonds(atoms.numbers, atoms.positions, cell)
    assert bonds.h_parent.tolist() == [-1, 0, 0, -1, 3, 3, 3, 3]
    assert bonds.waters.tolist() == [[0, 1, 2]]
    masses, _ = hmr.repartition(atoms.numbers, atoms.get_masses(), atoms.positions, cell, 3.024, scope="solute")
    np.testing.assert_allclose(masses[[1, 2]], MH)
    np.testing.assert_allclose(masses[[4, 5, 6, 7]], 3.024)


def test_repartition_again_changes_nothing_and_1008_gives_the_mass_back():
    atoms = _waters_and_methylamine()
    L, m0 = np.diag(atoms.cell[:]), atoms.get_masses()
    m1, _ = hmr.repartition(atoms.numbers, m0, atoms.positions, L, 4.032)
    # H already at hydrogen_mass: nothing to do, and no bond search (positions are not used)
    m2, report = hmr.repartition(atoms.numbers, m1, np.full((len(atoms), 3), np.nan), L, 4.032)
    assert report["n_changed"] == 0 and np.array_equal(m1, m2)
    m3, _ = hmr.repartition(atoms.numbers, m1, atoms.positions, L, MH)
    np.testing.assert_allclose(m3, m0, atol=1e-12)
    # (N, 1) masses, as jax-md stores them
    m4, _ = hmr.repartition(atoms.numbers, m0[:, None], atoms.positions, L, 4.032)
    np.testing.assert_allclose(m4, m1)


def test_impossible_repartitions_raise():
    h2 = ase.Atoms("OH2H2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0], [5, 5, 5], [5.74, 5, 5]])
    with pytest.raises(ValueError, match="no heavy atom within bonding distance"):
        hmr.repartition(h2.numbers, h2.get_masses(), h2.positions, None, 3.024)
    ch4 = ase.Atoms("CH4", positions=[[0, 0, 0], [0.63, 0.63, 0.63], [-0.63, -0.63, 0.63],
                                      [-0.63, 0.63, -0.63], [0.63, -0.63, -0.63]])
    # C ends at -0.09, 0.04 and 0.98 amu: below 1 amu it would be lighter than a normal H
    for mass in (4.032, 4.0, 3.766):
        with pytest.raises(ValueError, match="would be left with"):
            hmr.repartition(ch4.numbers, ch4.get_masses(), ch4.positions, None, mass)
    masses, _ = hmr.repartition(ch4.numbers, ch4.get_masses(), ch4.positions, None, 3.75)
    assert masses[0] == pytest.approx(1.043)
    # a C already below that gets its mass back
    light = np.array([0.043, 4.0, 4.0, 4.0, 4.0])
    masses, _ = hmr.repartition(ch4.numbers, light, ch4.positions, None, 3.9)
    assert masses[0] == pytest.approx(0.443)
    masses, report = hmr.repartition(ch4.numbers, ch4.get_masses(), ch4.positions, None, 3.024)
    assert masses[0] == pytest.approx(MC - 4 * (3.024 - MH)) and report["n_heavy_below_h"] == 0
    # at 4.032 a methyl carbon (2.94 amu) ends lighter than its H: allowed, and counted for the log
    atoms = _waters_and_methylamine()
    masses, report = hmr.repartition(atoms.numbers, atoms.get_masses(), atoms.positions,
                                     np.diag(atoms.cell[:]), 4.032)
    assert report["n_heavy_below_h"] == 1 and masses[9] == pytest.approx(MC - 3 * (4.032 - MH))


def test_momenta_keep_each_atoms_kinetic_energy_and_the_total_momentum():
    atoms = _waters_and_methylamine()
    m0 = atoms.get_masses()
    m1, _ = hmr.repartition(atoms.numbers, m0, atoms.positions, np.diag(atoms.cell[:]), 3.024)
    p = jax.random.normal(jax.random.PRNGKey(0), (len(atoms), 3), jnp.float64) * jnp.sqrt(m0)[:, None]
    q = hmr.rescale_momenta(p, m0, m1)
    np.testing.assert_allclose(q.sum(0), p.sum(0), atol=1e-12)
    # per atom: p sqrt(m1/m0) up to the shared correction m_i dP / M
    scaled = p * jnp.sqrt(m1 / m0)[:, None]
    dP = scaled.sum(0) - p.sum(0)
    np.testing.assert_allclose(q, scaled - m1[:, None] / m1.sum() * dP, atol=1e-12)
    np.testing.assert_allclose((scaled ** 2).sum(1) / m1, (p ** 2).sum(1) / m0, rtol=1e-12)
    # zero total momentum stays zero
    p0 = p - p.mean(0)
    np.testing.assert_allclose(hmr.rescale_momenta(p0, m0, m1).sum(0), 0.0, atol=1e-12)
    assert hmr.rescale_momenta(p0.astype(jnp.float32), m0, m1).dtype == jnp.float32


def _states(atoms):
    """A jax-md state of every ensemble, for atoms with the elements' masses."""
    L = jnp.asarray(np.diag(atoms.cell[:]))
    R = jnp.asarray(atoms.positions)
    m = jnp.asarray(atoms.get_masses())
    kT, dt = 0.0257, 1e-3
    key = jax.random.PRNGKey(3)
    _, shift = jax_md.space.periodic(L)
    zero = lambda R, **kw: jnp.zeros_like(R)                    # noqa: E731
    states = {}
    states["nve"] = jax_md.simulate.nve(zero, shift, dt)[0](key, R, kT=kT, mass=m)
    states["nvt"] = jax_md.simulate.nvt_nose_hoover(zero, shift, dt, kT)[0](key, R, kT=kT, mass=m)
    states["nvt-langevin"] = jax_md.simulate.nvt_langevin(zero, shift, dt, kT, gamma=1.0)[0](key, R, kT=kT, mass=m)
    _, fshift = jax_md.space.periodic_general(L, fractional_coordinates=True)
    energy = lambda R, **kw: jnp.zeros((), R.dtype)            # noqa: E731
    states["npt"] = jax_md.simulate.npt_nose_hoover(energy, fshift, dt, 0.0, kT)[0](key, R / L, L, mass=m)
    states["npt-semi"] = jax_md.simulate.npt_nose_hoover_flex(
        energy, fshift, dt, pressure=0.0, kT=kT, coupling="semi-isotropic")[0](key, R / L, box=jnp.diag(L), mass=m, kT=kT)
    return states


@pytest.mark.parametrize("ensemble", ["nve", "nvt", "nvt-langevin", "npt", "npt-semi"])
def test_a_restarted_state_gets_the_masses_and_momenta(ensemble):
    atoms = _waters_and_methylamine()
    L = np.diag(atoms.cell[:])
    state = _states(atoms)[ensemble]
    ke0 = jax_md.quantity.kinetic_energy(momentum=state.momentum, mass=state.mass)
    out = hmr.apply_to_state(state, 3.024, atoms.numbers, atoms.positions, L)
    m1 = np.asarray(out.mass).reshape(-1)
    assert np.asarray(out.mass).shape == np.asarray(state.mass).shape
    np.testing.assert_allclose(m1[atoms.numbers == 1], 3.024)
    assert m1.sum() == pytest.approx(atoms.get_masses().sum(), abs=1e-9)
    np.testing.assert_allclose(np.asarray(out.momentum).sum(0), np.asarray(state.momentum).sum(0), atol=1e-12)
    ke1 = jax_md.quantity.kinetic_energy(momentum=out.momentum, mass=out.mass)
    assert float(ke1) == pytest.approx(float(ke0), rel=0.05)
    for name in ("chain", "thermostat"):
        if getattr(out, name, None) is not None:
            assert float(getattr(out, name).kinetic_energy) == pytest.approx(float(ke1), rel=1e-12)
    if ensemble == "npt-semi":
        np.testing.assert_allclose(out.velocity, out.momentum / out.mass, rtol=1e-12)
    # unset, or already repartitioned: the very same state
    assert hmr.apply_to_state(state, None, atoms.numbers, atoms.positions, L) is state
    assert hmr.apply_to_state(out, 3.024, atoms.numbers, atoms.positions, L) is out


@pytest.mark.parametrize("ensemble", ["nve", "npt"])
def test_restart_files_keep_the_repartitioned_masses(tmp_path, ensemble, caplog):
    from so3lr.cli.so3lr_md import RestartInNewEnsembleError, load_state, save_state
    atoms = _waters_and_methylamine()
    L = np.diag(atoms.cell[:])
    state = hmr.apply_to_state(_states(atoms)[ensemble], 4.032, atoms.numbers, atoms.positions, L)
    path = save_state(state, jnp.asarray(L), 7, str(tmp_path / "r.npz"), ensemble=ensemble,
                      fractional_coordinates=ensemble == "npt")
    loaded, box, cycle = load_state(path, ensemble=ensemble, fractional_coordinates=ensemble == "npt",
                                    precision=jnp.float64)
    np.testing.assert_array_equal(np.asarray(loaded.mass), np.asarray(state.mass))
    np.testing.assert_array_equal(np.asarray(loaded.momentum), np.asarray(state.momentum))
    assert hmr.apply_to_state(loaded, 4.032, atoms.numbers, atoms.positions, L) is loaded
    with caplog.at_level("INFO", logger="SO3LR"):
        hmr.log_kept_masses(loaded.mass, atoms.get_masses(), atoms.numbers)
    assert "masses differ from the input structure's" in caplog.text and "4.032" in caplog.text
    other = "nvt" if ensemble == "nve" else "nve"
    with pytest.raises(RestartInNewEnsembleError) as err:
        load_state(path, ensemble=other, fractional_coordinates=False, precision=jnp.float64)
    np.testing.assert_array_equal(np.asarray(err.value.loaded_state["mass"]).reshape(-1),
                                  np.asarray(state.mass).reshape(-1))


def test_a_normal_mass_restart_with_hydrogen_mass_is_converted():
    atoms = _waters_and_methylamine()
    L = np.diag(atoms.cell[:])
    m0 = jnp.asarray(atoms.get_masses())[:, None]
    p = jax.random.normal(jax.random.PRNGKey(1), (len(atoms), 3), jnp.float64) * jnp.sqrt(m0 * 0.0257)
    p = p - p.mean(0)
    m1, p1 = hmr.apply_to_masses(3.024, atoms.numbers, m0, p, atoms.positions, L, source="restart")
    assert m1.shape == m0.shape and m1.dtype == m0.dtype
    np.testing.assert_allclose(np.asarray(m1)[atoms.numbers == 1], 3.024)
    np.testing.assert_allclose(p1.sum(0), 0.0, atol=1e-12)
    ke = lambda p, m: float(jax_md.quantity.kinetic_energy(momentum=p, mass=m))   # noqa: E731
    assert ke(p1, m1) == pytest.approx(ke(p, m0), rel=0.05)
    m2, p2 = hmr.apply_to_masses(3.024, atoms.numbers, m0, None, atoms.positions, L)
    assert p2 is None and np.array_equal(m2, m1)


def test_extxyz_frames_carry_the_masses(tmp_path):
    atoms = _waters_and_methylamine()
    L = np.diag(atoms.cell[:])
    m1, _ = hmr.repartition(atoms.numbers, atoms.get_masses(), atoms.positions, L, 3.024)
    frame = atoms.copy()
    frame.set_masses(m1)
    p = np.random.default_rng(0).normal(size=(len(atoms), 3))
    frame.set_momenta(p)
    ase.io.write(tmp_path / "f.extxyz", frame, format="extxyz")
    back = ase.io.read(tmp_path / "f.extxyz")
    np.testing.assert_allclose(back.get_masses(), m1)
    np.testing.assert_allclose(back.get_momenta(), p)
    from so3lr.cli.so3lr_md import atoms_to_jnp
    geo = atoms_to_jnp(back, precision=jnp.float64)
    m2, _ = hmr.apply_to_masses(3.024, back.numbers, geo["masses"], geo["momenta"], back.positions, L)
    assert m2 is geo["masses"]


@pytest.mark.parametrize("value", [0.5, -1.0, float("nan"), True, "3"])
def test_bad_hydrogen_mass_values_raise(value):
    from so3lr.md_settings_validation import validate_md_counts
    with pytest.raises(ValueError, match="hydrogen_mass must be"):
        validate_md_counts({"hydrogen_mass": value})
    validate_md_counts({"hydrogen_mass": 3.024})
    validate_md_counts({"hydrogen_mass": None})


@pytest.mark.parametrize("value", ["water", "ALLX", 3])
def test_bad_scope_values_raise(value):
    from so3lr.md_settings_validation import validate_md_counts
    with pytest.raises(ValueError, match="hydrogen_mass_scope must be"):
        validate_md_counts({"hydrogen_mass": 3.024, "hydrogen_mass_scope": value})
    validate_md_counts({"hydrogen_mass": 3.024, "hydrogen_mass_scope": "Solute"})


def test_new_keys_are_known_and_handled():
    from so3lr.cli.so3lr_cli import known_yaml_keys
    from so3lr.flash import check
    for key in ("hydrogen_mass", "hydrogen_mass_scope"):
        assert key in known_yaml_keys() and key in check.HANDLED
    s = dict(ensemble="nvt", lr_cutoff=10.0, hydrogen_mass=3.024, hydrogen_mass_scope="solute")
    assert check.settings_problem(s, "md") is None


def test_cli_flags_reach_settings(tmp_path, monkeypatch):
    """--hydrogen-mass and --hydrogen-mass-scope reach the MD settings across engines."""
    from click.testing import CliRunner
    from so3lr.cli import so3lr_cli, so3lr_md
    seen = []
    monkeypatch.setattr(so3lr_cli, "reserve_gpu", lambda *args, **kwargs: None)
    monkeypatch.setattr(so3lr_cli, "_execute_md", lambda s, **kw: seen.append(dict(s)))
    acetone = Path(__file__).parent / "test_data" / "acetone.xyz"
    args = ["nvt", "--input", str(acetone), "--output", str(tmp_path / "o.hdf5"), "--engine", "standard"]
    result = CliRunner().invoke(so3lr_cli.cli, args + ["--hydrogen-mass", "3.024", "--hydrogen-mass-scope", "solute"])
    assert result.exit_code == 0, result.output
    assert seen[-1]["hydrogen_mass"] == pytest.approx(3.024)
    assert seen[-1]["hydrogen_mass_scope"] == "solute"
    bad = CliRunner().invoke(so3lr_cli.cli, args + ["--hydrogen-mass", "0.5"])
    assert bad.exit_code == 2 and "hydrogen-mass" in bad.output
    with pytest.raises(ValueError, match="enhanced sampling"):
        so3lr_md.perform_md({"input_file": str(acetone), "output_file": str(tmp_path / "ps.hdf5"),
                             "ensemble": "nvt", "hydrogen_mass": 3.024, "do_enhanced_sampling": True,
                             "pysages_input": "missing.yaml"})


def test_solute_scope_keeps_water_h_and_converts_an_all_restart_back():
    atoms = _waters_and_methylamine()
    numbers, L, m0 = atoms.numbers, np.diag(atoms.cell[:]), atoms.get_masses()
    assert Bonds(numbers, atoms.positions, L).waters.tolist() == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    d = 4.032 - MH
    sol, rep = hmr.repartition(numbers, m0, atoms.positions, L, 4.032, scope="solute")
    np.testing.assert_allclose(sol[[1, 2, 4, 5, 7, 8]], MH)
    np.testing.assert_allclose(sol[[0, 3, 6]], MO)
    np.testing.assert_allclose(sol[[11, 12, 13, 14, 15]], 4.032)
    np.testing.assert_allclose(sol[9], MC - 3 * d)
    np.testing.assert_allclose(sol[10], MN - 2 * d)
    assert rep["n_changed"] == 5 and rep["n_water_h"] == 6 and rep["scope"] == "solute"
    every, _ = hmr.repartition(numbers, m0, atoms.positions, L, 4.032)
    back, rep = hmr.repartition(numbers, every, atoms.positions, L, 4.032, scope="solute")
    np.testing.assert_allclose(back, sol, atol=1e-12)
    assert rep["n_changed"] == 6 and back.sum() == pytest.approx(m0.sum(), abs=1e-9)
    again, rep = hmr.repartition(numbers, sol, atoms.positions, L, 4.032, scope="solute")
    assert rep["n_changed"] == 0 and np.array_equal(again, sol)
    to_all, rep = hmr.repartition(numbers, sol, atoms.positions, L, 4.032, scope="all")
    np.testing.assert_allclose(to_all, every, atol=1e-12)
    assert rep["n_changed"] == 6


def test_solute_scope_momenta_and_log(caplog):
    atoms = _waters_and_methylamine()
    L = np.diag(atoms.cell[:])
    m0 = jnp.asarray(atoms.get_masses())[:, None]
    p = jax.random.normal(jax.random.PRNGKey(3), (len(atoms), 3), jnp.float64) * jnp.sqrt(m0 * 0.0257)
    p = p - p.mean(0)
    with caplog.at_level("INFO", logger="SO3LR"):
        m1, p1 = hmr.apply_to_masses(4.032, atoms.numbers, m0, p, atoms.positions, L, scope="solute")
    assert "hydrogen_mass_scope solute: the 6 water H at the element mass" in caplog.text
    water = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    np.testing.assert_allclose(np.asarray(m1)[water], np.asarray(m0)[water])
    q = np.asarray(p) * np.sqrt(np.asarray(m1) / np.asarray(m0))
    q = q - np.asarray(m1) / float(np.sum(m1)) * (q.sum(0) - np.asarray(p).sum(0))
    np.testing.assert_allclose(np.asarray(p1), q, atol=1e-12)
    np.testing.assert_allclose(np.asarray(p1).sum(0), 0.0, atol=1e-12)


def test_hdf5_masses_falls_back_to_dataset_for_large_systems(tmp_path):
    small = tmp_path / "small.hdf5"
    large = tmp_path / "large.hdf5"
    m_small = np.full(192, 4.032, dtype=np.float64)
    m_large = np.full(12288, 4.032, dtype=np.float64)
    for path, m in ((small, m_small), (large, m_large)):
        hmr.write_hdf5_masses(path, ase.Atoms(numbers=np.ones(len(m), int), masses=m))
    with h5py.File(small, "r") as f:
        np.testing.assert_array_equal(f.attrs["masses"], m_small)
    with h5py.File(large, "r") as f:
        assert "masses" not in f.attrs
        np.testing.assert_array_equal(f["masses"][:], m_large)
    # the elements' masses, which a reader assumes, are not written; of the atoms saved only
    normal, some = tmp_path / "normal.hdf5", tmp_path / "some.hdf5"
    water = ase.Atoms("OH2", positions=np.eye(3))
    hmr.write_hdf5_masses(normal, water)
    assert not normal.exists()
    water.set_masses([11.967, 3.024, 3.024])
    hmr.write_hdf5_masses(some, water, [0, 2])
    with h5py.File(some, "r") as f:
        np.testing.assert_array_equal(f.attrs["masses"], [11.967, 3.024])


def test_flash_and_standard_drivers_pass_repartitioned_masses_to_engine_and_outputs(tmp_path, monkeypatch):
    """Both perform_md_flash and perform_md pass repartitioned masses into k-space net-force
    removal, HDF5/extxyz outputs, and restart checkpoints."""
    from types import SimpleNamespace
    from so3lr.cli import so3lr_md
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import md as flash_md

    atoms = _waters_and_methylamine(L=22.0)
    inp = tmp_path / "in.xyz"
    ase.io.write(inp, atoms, format="extxyz")
    want_m, _ = hmr.repartition(atoms.numbers, atoms.get_masses(), atoms.positions, np.diag(atoms.cell[:]),
                                3.024, scope="solute")

    # 1. perform_md_flash stand-in engine: build_engine receives atoms with repartitioned masses
    built_masses = []

    class StandInEngine:
        P, builds, box_margin, vacuum, sort_atoms = 1, 0, 0.03, False, False
        device_mesh, kernel_precision = None, None
        L = np.diag(atoms.cell[:])
        L_lo = L * 0.97
        box = jnp.asarray(L)
        rc = 4.5

        def __init__(self):
            self.loops = {}

        def _energy_forces(self, R, L=None, perm=None):
            return jnp.zeros((), jnp.float32), jnp.zeros_like(R, dtype=jnp.float32), jnp.int32(0), jnp.zeros(3)

        def energy_forces_strain(self, R, diag=False):
            return 0.0, jnp.zeros_like(R, dtype=jnp.float32), (jnp.zeros(3) if diag else 0.0)

        def energy_forces(self, R):
            return 0.0, jnp.zeros_like(R, dtype=jnp.float32)

    def fake_build(at, settings, dtype, **kw):
        built_masses.append(at.get_masses().copy())
        return StandInEngine(), False

    monkeypatch.setattr(flash_md, "_problem", lambda *a, **k: None)
    monkeypatch.setattr(flash_md, "build_engine", fake_build)
    h5_out = tmp_path / "flash.hdf5"
    ckpt = tmp_path / "flash_ckpt.npz"
    flash_md.perform_md_flash(dict(YAML_DEFAULTS, **{
        "input_file": str(inp), "output_file": str(h5_out), "output_format": "hdf5",
        "ensemble": "nvt", "md_T": 300.0, "md_dt": 0.002, "md_cycles": 1, "md_steps": 2,
        "save_buffer": 1, "relax_before_run": False, "precision": "mixed",
        "hydrogen_mass": 3.024, "hydrogen_mass_scope": "solute", "restart_save_path": str(ckpt),
    }))
    np.testing.assert_allclose(built_masses[-1], want_m)
    with h5py.File(h5_out, "r") as f:
        np.testing.assert_allclose(f.attrs["masses"], want_m)
    with np.load(ckpt) as z:
        np.testing.assert_allclose(z["mass"].reshape(-1), want_m)

    # an input that already carries the masses (a frame of an HMR run): the HDF5 file has them too
    frame = atoms.copy()
    frame.set_masses(want_m)
    hmr_inp = tmp_path / "hmr.xyz"
    ase.io.write(hmr_inp, frame, format="extxyz")
    np.testing.assert_allclose(ase.io.read(hmr_inp).get_masses(), want_m)
    from_hmr = {"input_file": str(hmr_inp), "output_format": "hdf5", "ensemble": "nve", "init_T": 300.0,
                "md_dt": 0.002, "md_cycles": 1, "md_steps": 2, "save_buffer": 1, "relax_before_run": False,
                "lr_cutoff": 10.0, "precision": "mixed"}
    flash_md.perform_md_flash(dict(YAML_DEFAULTS, **from_hmr, output_file=str(tmp_path / "flash_hmr.hdf5")))
    with h5py.File(tmp_path / "flash_hmr.hdf5", "r") as f:
        np.testing.assert_allclose(f.attrs["masses"], want_m)

    # 2. standard perform_md: process_model and extxyz receive repartitioned masses
    pm_masses = []
    monkeypatch.setattr(so3lr_md, "load_model", lambda *a, **k: SimpleNamespace(cutoff=4.5, lr_cutoff=10.0))
    monkeypatch.setattr(so3lr_md, "nbrs_cutoff", lambda pot: 4.5)

    def fake_process_model(**kw):
        pm_masses.append(np.asarray(kw["masses"], np.float64).reshape(-1))
        n_fn = jax_md.partition.neighbor_list(
            kw["displacement"], kw["box"], r_cutoff=4.5, dr_threshold=0.0,
            fractional_coordinates=kw["fractional_coordinates"],
            format=jax_md.partition.NeighborListFormat.Sparse, disable_cell_list=True)
        return n_fn, n_fn, lambda R, **k: jnp.sum(R * 0.0)

    monkeypatch.setattr(so3lr_md, "process_model", fake_process_model)
    xyz_out = tmp_path / "std.extxyz"
    so3lr_md.perform_md(dict(YAML_DEFAULTS, **{
        "input_file": str(inp), "output_file": str(xyz_out), "output_format": "extxyz",
        "ensemble": "nve", "init_T": 300.0, "md_dt": 0.002, "md_cycles": 1, "md_steps": 2,
        "save_buffer": 1, "lr_cutoff": 10.0, "precision": "mixed",
        "hydrogen_mass": 3.024, "hydrogen_mass_scope": "solute",
    }))
    np.testing.assert_allclose(pm_masses[-1], want_m)
    saved_frame = ase.io.read(xyz_out)
    np.testing.assert_allclose(saved_frame.get_masses(), want_m)
    so3lr_md.perform_md(dict(YAML_DEFAULTS, **from_hmr, output_file=str(tmp_path / "std_hmr.hdf5")))
    with h5py.File(tmp_path / "std_hmr.hdf5", "r") as f:
        np.testing.assert_allclose(f.attrs["masses"], want_m)
