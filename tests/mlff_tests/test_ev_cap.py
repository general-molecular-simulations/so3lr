"""The soft cap on the norms of the spherical features ev (so3krates_layer_sparse.py): the function
itself, a model's ev_cap entry, ordinary structures it must not change, then the Flax, Flash-JAX and
C++ implementations on atoms close enough to reach it."""
import functools
import json

import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from scipy.linalg import block_diag

from so3lr.flash import cpp
from so3lr.mlff.nn.layer.so3krates_layer_sparse import (
    ev_cap_by_layer,
    soft_cap_ev,
    soft_cap_ev_scale,
)

pytestmark = pytest.mark.usefixtures("x64")

DEGREES = [1, 2, 3, 4]
WIDTH = 0.15
TAURI = ["so3lr-tauri-s-2606", "so3lr-tauri-m-2606", "so3lr-tauri-l-2606"]
NO_CPP = cpp.problem()
NEED_CPP = pytest.mark.skipif(NO_CPP is not None, reason=str(NO_CPP))


def _heavy_cluster():
    """Ten heavy atoms about 1.2 A apart: every Tauri model reaches its pre and its post caps."""
    from ase import Atoms
    pos = np.array([
        [0.0, 0.0, 0.0],
        [1.15, 0.1, 0.0],
        [0.1, 1.25, 0.2],
        [1.2, 1.2, 0.15],
        [0.5, 0.6, 1.3],
        [1.8, 0.5, 1.2],
        [0.4, 1.9, 1.1],
        [1.9, 1.8, 1.35],
        [2.6, 0.9, 0.4],
        [0.9, 2.5, 0.3],
    ])
    pos += np.random.default_rng(7).normal(0.0, 0.03, pos.shape)
    return Atoms(numbers=[79, 78, 77, 74, 82, 83, 80, 76, 75, 73], positions=pos)


@functools.cache
def _params(model, precision, lr):
    from so3lr.flash.loader import load_params
    return load_params(model, precision=precision, lr_cutoff=lr)


def _energy_forces(atoms, model, precision, kernels, lr=12.0):
    """The CPU engine's evaluation as a function of the positions, in float64 numpy."""
    from so3lr.flash.cpu import CpuSO3LR
    params, statics = _params(model, precision, lr)
    box = np.asarray(atoms.cell[:]) if atoms.pbc.any() else None
    engine = CpuSO3LR(params, statics, atoms.get_atomic_numbers(), box=box, kernels=kernels)

    def energy_forces(pos):
        e, f = engine.energy_forces(pos)
        return float(e), np.asarray(f, dtype=np.float64)
    return energy_forces


def test_soft_cap_exact_identity_below_threshold():
    """Unchanged to the last bit where every norm is below r_on, and where the cap is off."""
    ev = np.random.default_rng(0).normal(size=(16, 24)) * 0.2
    for dtype in (jnp.float32, jnp.float64):
        below = jnp.asarray(ev, dtype=dtype)
        npt.assert_array_equal(soft_cap_ev(below, DEGREES, r_on=5.0, width=WIDTH), below)
        npt.assert_array_equal(soft_cap_ev(below * 100.0, DEGREES, r_on=0.0, width=WIDTH), below * 100.0)


def test_soft_cap_c1_bounded_monotonic_and_zero_grad():
    """f(r) grows strictly and stays below r_on + width, f' is 1 on both sides of r_on, and the
    gradient at ev = 0 is 0, not NaN."""
    r_on, w = 1.5, WIDTH

    def f(r):
        return r * soft_cap_ev_scale(r * r, r_on, w)

    values = np.asarray(f(jnp.array([0.0, 0.5, r_on - 1e-6, r_on, r_on + 1e-6, 2.0, 10.0, 1e4, 1e9])))
    assert np.all(np.diff(values) > 0.0)
    assert r_on + w - 1e-5 < values[-1] < r_on + w

    slopes = jax.vmap(jax.grad(f))(jnp.array([0.0, r_on - 1e-7, r_on, r_on + 1e-7]))
    npt.assert_allclose(slopes, 1.0, atol=1e-5)

    g0 = jax.grad(lambda ev: jnp.sum(soft_cap_ev(ev, [1, 2], r_on, w) ** 2))(jnp.zeros((4, 8)))
    npt.assert_array_equal(g0, 0.0)


def test_soft_cap_exact_so3_equivariance_and_grad():
    """The cap commutes with any orthogonal matrix on each degree (rotations are such matrices), and
    the gradient through pre cap, exchange gate and post cap matches finite differences."""
    rng = np.random.default_rng(1)
    ev = rng.normal(size=(8, 24)) * np.repeat([0.2, 3.0], 4)[:, None]      # rows below and above r_on
    rot = block_diag(*(np.linalg.qr(rng.normal(size=(2 * d + 1, 2 * d + 1)))[0] for d in DEGREES))
    npt.assert_allclose(soft_cap_ev(jnp.asarray(ev), DEGREES, 1.2, WIDTH) @ rot.T,
                        soft_cap_ev(jnp.asarray(ev @ rot.T), DEGREES, 1.2, WIDTH), atol=1e-13, rtol=1e-13)

    degree_of = np.repeat(np.arange(4), [2 * d + 1 for d in DEGREES])
    out = rng.normal(size=ev.shape)

    def loss(args):
        ev, u = args[:, :24], args[:, 24:]
        gated = soft_cap_ev(ev, DEGREES, 1.0, WIDTH) * (1.0 + u[:, degree_of])
        return jnp.sum(soft_cap_ev(gated, DEGREES, 0.8, WIDTH) * out)

    args = np.hstack([ev, np.tile([-0.3, -2.5, 0.8, -1.8], (8, 1))])        # two gates 1 + u below 0
    steps = 1e-6 * np.eye(args.size).reshape(-1, *args.shape)
    fd = jax.vmap(lambda step: (loss(args + step) - loss(args - step)) / 2e-6)(steps)
    npt.assert_allclose(jax.grad(loss)(jnp.asarray(args)), fd.reshape(args.shape), atol=1e-8, rtol=1e-8)


def test_ev_cap_entry():
    """A model's ev_cap entry: None is no cap, and a malformed one is refused."""
    assert ev_cap_by_layer(None, 2)[:2] == ((0.0, 0.0), (0.0, 0.0))
    good = {"pre": [2, 4.8], "post": [1.1, 0.0], "width": 0.15}
    assert ev_cap_by_layer(good, 2) == ((2.0, 4.8), (1.1, 0.0), 0.15)
    for bad, layers in ((good, 3), ({**good, "pre": [2.0, -1.0]}, 2), ({**good, "width": 0.0}, 2),
                        ({**good, "post": [float("nan"), 0.0]}, 2), ({"pre": [2.0, 4.8]}, 2),
                        ({**good, "wdith": 0.2}, 2)):
        with pytest.raises(ValueError, match="ev_cap needs"):
            ev_cap_by_layer(bad, layers)


def _without_cap(model, path, remove=False):
    """A copy of a bundled model, in path, with its ev_cap null (remove: without the entry)."""
    from so3lr.model_registry import resolve_model
    src = resolve_model(model).dir
    for f in src.iterdir():
        if f.name != "hyperparameters.json":
            (path / f.name).symlink_to(f)
    cfg = json.loads((src / "hyperparameters.json").read_text())
    cfg["model"]["ev_cap"] = None
    if remove:
        del cfg["model"]["ev_cap"]
    (path / "hyperparameters.json").write_text(json.dumps(cfg))
    return str(path)


def test_the_cap_belongs_to_the_checkpoint(tmp_path):
    """No entry, or null, is no cap whatever the model's shape, in the standard and the CPU engine
    alike; the bundled Tauri models have an entry and the legacy so3lr has none."""
    from so3lr import So3lrEngine
    from so3lr.model_config import load_model_config
    from so3lr.model_registry import resolve_model
    model, atoms = "so3lr-tauri-s-2606", _heavy_cluster()
    pos, z = atoms.get_positions(), atoms.get_atomic_numbers()
    (tmp_path / "null").mkdir()
    (tmp_path / "missing").mkdir()
    null = _without_cap(model, tmp_path / "null")
    missing = _without_cap(model, tmp_path / "missing", remove=True)
    energies = {}
    for m in (model, null, missing):
        energies[m] = _energy_forces(atoms, m, "float64", "jax")(pos)[0]
        standard = float(So3lrEngine(z, model=m, precision="float64", lr_cutoff=12.0, engine="standard")(pos)[0])
        assert standard == pytest.approx(energies[m], rel=1e-7)
    assert energies[null] == energies[missing]
    assert abs(energies[model] - energies[null]) > 1.0

    for name in ("s", "m", "l"):
        for generation in ("2602", "2606"):
            assert load_model_config(resolve_model(f"so3lr-tauri-{name}-{generation}").dir)["model"]["ev_cap"]
    assert "ev_cap" not in load_model_config(resolve_model("so3lr").dir)["model"]


def _far_apart(*parts):
    """Molecules 40 A from each other, as one structure."""
    atoms = parts[0].copy()
    for i, part in enumerate(parts[1:], 1):
        part = part.copy()
        part.translate([40.0 * i, 0.0, 0.0])
        atoms += part
    return atoms


@pytest.mark.parametrize("model", TAURI)
def test_ordinary_structures_are_unchanged(model, tmp_path):
    """The caps act far outside the training data alone: molecules and crystals keep their energy and
    forces, also those with some of the largest norms of any ordinary structure: LaMnO3 in S, XeF4 in
    M, and iron and tungsten with atoms displaced as at room temperature in L."""
    from ase import Atoms
    from ase.build import bulk, molecule
    from so3lr import So3lrCalculator
    d = 1.94
    xef4 = Atoms("XeF4", [[0, 0, 0], [d, 0, 0], [-d, 0, 0], [0, d, 0], [0, -d, 0]])
    lamno3 = Atoms("LaMnO3", scaled_positions=[(0, 0, 0), (.5, .5, .5), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)],
                   cell=[3.88] * 3, pbc=True) * 2
    lamno3.positions += np.random.default_rng(0).normal(0.0, 0.03, lamno3.positions.shape)
    structures = [_far_apart(molecule("CH3CH2OH"), xef4, molecule("C6H6"), molecule("SO2")), lamno3]
    for metal in ("Fe", "W"):
        atoms = bulk(metal, cubic=True) * 3
        atoms.positions += np.random.default_rng(0).normal(0.0, 0.06, atoms.positions.shape)
        structures.append(atoms)
    capped, uncapped = (So3lrCalculator(model=m, precision="float64", lr_cutoff=10.0)
                        for m in (model, _without_cap(model, tmp_path)))
    for atoms in structures:
        npt.assert_allclose(capped.get_potential_energy(atoms), uncapped.get_potential_energy(atoms), rtol=0, atol=1e-9)
        npt.assert_allclose(capped.get_forces(atoms), uncapped.get_forces(atoms), rtol=0, atol=1e-9)


@pytest.mark.parametrize("model", TAURI)
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_cross_backend_parity_actively_capped(model, precision):
    """The standard engine and the CPU engine's JAX and C++ kernels agree where the caps act."""
    from so3lr import So3lrEngine
    atoms = _heavy_cluster()
    pos = atoms.get_positions()
    e_jax, f_jax = _energy_forces(atoms, model, precision, "jax")(pos)

    def check(e, f, e_tol, f_tol):
        assert abs(e - e_jax) / len(atoms) < e_tol
        assert np.abs(f - f_jax).max() < f_tol * np.abs(f_jax).max()

    # float64: the standard engine has no radial tables (their error is 1e-8 here), C++ has the same
    # ones as JAX. float32: rounding moves each engine's forces by a few 1e-4 for M and L, and L's
    # energy, with forces up to 4e4 eV/A on this cluster, by up to 1e-2 eV/atom.
    exact = precision == "float64"
    standard = So3lrEngine(atoms.get_atomic_numbers(), model=model, precision=precision, lr_cutoff=12.0,
                           engine="standard")
    e, f = standard(pos)
    check(float(e), np.asarray(f, dtype=np.float64), *((1e-7, 1e-7) if exact else (2e-2, 1e-3)))
    if NO_CPP is None:
        check(*_energy_forces(atoms, model, precision, "cpp")(pos), *((1e-10, 1e-10) if exact else (5e-3, 1e-3)))


@NEED_CPP
@pytest.mark.parametrize("model", TAURI)
def test_cpp_forces_match_finite_differences_when_cap_active(model):
    atoms = _heavy_cluster()
    pos = atoms.get_positions()
    energy_forces = _energy_forces(atoms, model, "float64", "cpp")
    _, forces = energy_forces(pos)
    for i in (0, 1, 4):
        for axis in range(3):
            step = np.zeros_like(pos)
            step[i, axis] = 1e-6
            fd = (energy_forces(pos - step)[0] - energy_forces(pos + step)[0]) / 2e-6
            npt.assert_allclose(forces[i, axis], fd, rtol=1e-6, atol=1e-5)


def test_random_elements_stay_finite():
    """85 random elements at random places in a 15 A box: Tauri-L's largest force is 6e4 eV/A, 4e14
    without the cap."""
    from ase import Atoms
    rng = np.random.default_rng(1)
    pos = rng.uniform(0.0, 15.0, (85, 3))
    atoms = Atoms(rng.integers(1, 86, 85), pos, cell=[15.0] * 3, pbc=True)
    e, f = _energy_forces(atoms, "so3lr-tauri-l-2606", "float32", "jax", lr=7.0)(pos)
    assert np.isfinite(e)
    assert np.abs(f).max() < 1e6        # False for NaN too
