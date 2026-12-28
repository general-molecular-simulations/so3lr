"""Tests for the per-layer C1-smooth, SO(3)-equivariant radial soft-cap on ``ev``.

The cap acts strictly radially on each spherical degree head's Euclidean L2 norm
(``ev_cap_pre`` after attention update, ``ev_cap_post`` after exchange update)
with exact bit-for-bit identity below the calibrated threshold ``r_on``.
"""
import numpy as np
import numpy.testing as npt
import jax
import jax.numpy as jnp
import pytest

from so3lr.mlff.nn.layer.so3krates_layer_sparse import (
    EV_CAP_THRESHOLDS,
    EV_CAP_WIDTH,
    SO3kratesLayerSparse,
    ev_cap_thresholds,
    soft_cap_ev,
    soft_cap_ev_scale,
)


def _need_cpp():
    from so3lr.flash import cpp
    why = cpp.problem()
    return pytest.mark.skipif(why is not None, reason=str(why))


NEED_CPP = _need_cpp()


def _random_so3(rng):
    """Draw a random 3x3 proper rotation matrix R in SO(3)."""
    A = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(A)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    return Q


def _block_rotation_matrix(R, degrees):
    """Block-diagonal orthogonal representation on degrees (exact for l=1, orthogonal for l>=1)."""
    # Any orthogonal transformation on a degree's (2l+1)-dim irrep preserves the Euclidean norm;
    # for l=1 use R directly, for higher l use random orthogonal matrices of size (2l+1)x(2l+1).
    rng = np.random.default_rng(123)
    blocks = []
    for d in degrees:
        dim = 2 * d + 1
        if d == 1:
            blocks.append(R)
        else:
            A = rng.normal(size=(dim, dim))
            Q, Rm = np.linalg.qr(A)
            Q = Q @ np.diag(np.sign(np.diag(Rm)))
            blocks.append(Q)
    M = sum(2 * d + 1 for d in degrees)
    out = np.zeros((M, M), dtype=np.float64)
    off = 0
    for B in blocks:
        k = B.shape[0]
        out[off:off + k, off:off + k] = B
        off += k
    return out


def _heavy_stress_cluster():
    """Small 10-atom heavy-element cluster with close contacts that triggers both pre and post caps."""
    from ase import Atoms
    z = np.array([79, 78, 77, 74, 82, 83, 80, 76, 75, 73], dtype=np.int32)
    rng = np.random.default_rng(7)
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
    ], dtype=np.float64)
    pos += rng.normal(0.0, 0.03, pos.shape)
    return Atoms(numbers=z, positions=pos, pbc=False)


def _mendeleev_cube(n_atoms=85, box_side=15.0, seed=42):
    """Randomly placed 85-element cubic box (Z=1..85)."""
    from ase import Atoms
    rng = np.random.default_rng(seed)
    z = np.arange(1, n_atoms + 1, dtype=np.int32)
    pos = rng.uniform(0.0, box_side, size=(n_atoms, 3))
    return Atoms(numbers=z, positions=pos, cell=[box_side] * 3, pbc=True)


def test_soft_cap_exact_identity_below_threshold(x64):
    """Values with degree norm <= r_on are bit-for-bit identical in both f32 and f64."""
    degrees = [1, 2, 3, 4]
    rng = np.random.default_rng(0)
    ev = rng.normal(size=(16, 24)) * 0.2
    for dtype in (jnp.float32, jnp.float64):
        ev_j = jnp.asarray(ev, dtype=dtype)
        # r_on well above all norms
        out = soft_cap_ev(ev_j, degrees, r_on=5.0, width=EV_CAP_WIDTH)
        assert np.array_equal(np.asarray(out), np.asarray(ev_j))
        # disabled (r_on = 0)
        out0 = soft_cap_ev(ev_j * 100.0, degrees, r_on=0.0, width=EV_CAP_WIDTH)
        assert np.array_equal(np.asarray(out0), np.asarray(ev_j * 100.0))


def test_soft_cap_c1_bounded_monotonic_and_zero_grad(x64):
    """C1 continuity at r_on, strict monotonicity, asymptotic bound < r_on + w, finite grad at 0 and r_on."""
    r_on, w = 1.5, EV_CAP_WIDTH

    def scalar_f(r):
        s2 = r * r
        return r * soft_cap_ev_scale(s2, r_on, w)

    # Bounded and strictly increasing across 12 orders of magnitude
    rs = jnp.array([0.0, 0.5, r_on - 1e-6, r_on, r_on + 1e-6, 2.0, 10.0, 1e4, 1e9], dtype=jnp.float64)
    vals = jax.vmap(scalar_f)(rs)
    assert np.all(np.isfinite(vals))
    assert np.all(np.diff(np.asarray(vals)) > 0.0)
    assert float(vals[-1]) < r_on + w
    assert float(vals[-1]) > r_on + w - 1e-5

    # Exact C1 derivative continuity at r_on
    df = jax.grad(scalar_f)
    for r_pt in (0.0, r_on - 1e-7, r_on, r_on + 1e-7):
        g = float(df(jnp.asarray(r_pt, dtype=jnp.float64)))
        assert np.isfinite(g)
        npt.assert_allclose(g, 1.0, atol=1e-5)

    # Finite gradient on exact zero ev vector (no 0/0 NaN)
    ev0 = jnp.zeros((4, 8), dtype=jnp.float64)
    g0 = jax.grad(lambda e: jnp.sum(soft_cap_ev(e, [1, 2], r_on, w) ** 2))(ev0)
    assert np.all(np.isfinite(np.asarray(g0)))
    npt.assert_array_equal(np.asarray(g0), 0.0)


def test_soft_cap_exact_so3_equivariance_and_grad(x64):
    """Radial soft-cap commutes with SO(3) / O(2l+1) rotations and has exact gradients."""
    degrees = [1, 2, 3, 4]
    mdeg = jnp.array([i for i, d in enumerate(degrees) for _ in range(2 * d + 1)], dtype=jnp.int32)
    rng = np.random.default_rng(1)
    # Mix of inactive (< r_on) and strongly active (> r_on) rows
    ev = rng.normal(size=(8, 24))
    ev[:4] *= 0.2
    ev[4:] *= 3.0

    R = _random_so3(rng)
    D_rot = _block_rotation_matrix(R, degrees)
    r_on, w = 1.2, EV_CAP_WIDTH

    y_then_rot = np.asarray(soft_cap_ev(jnp.asarray(ev), degrees, r_on, w)) @ D_rot.T
    rot_then_y = np.asarray(soft_cap_ev(jnp.asarray(ev @ D_rot.T), degrees, r_on, w))
    npt.assert_allclose(y_then_rot, rot_then_y, atol=1e-13, rtol=1e-13)

    # Central finite-difference gradient check with active pre & post caps AND negative gate (1 + u < 0)
    u = jnp.array([[-0.3, -2.5, 0.8, -1.8]] * 8, dtype=jnp.float64)  # includes 1 + u < 0!
    w_out = jnp.asarray(rng.normal(size=(8, 24)))

    def loss_fn(ev_in, u_in):
        ev_pre = soft_cap_ev(ev_in, degrees, r_on=1.0, width=w)
        ev_scaled = ev_pre * (1.0 + u_in[:, mdeg])
        ev_post = soft_cap_ev(ev_scaled, degrees, r_on=0.8, width=w)
        return jnp.sum(ev_post * w_out)

    g_ev, g_u = jax.grad(loss_fn, argnums=(0, 1))(jnp.asarray(ev), u)
    eps = 1e-6
    ev_np = ev.copy()
    fd_ev = np.zeros_like(ev_np)
    for i in range(ev_np.shape[0]):
        for j in range(ev_np.shape[1]):
            ev_np[i, j] += eps
            lp = float(loss_fn(jnp.asarray(ev_np), u))
            ev_np[i, j] -= 2 * eps
            lm = float(loss_fn(jnp.asarray(ev_np), u))
            ev_np[i, j] += eps
            fd_ev[i, j] = (lp - lm) / (2 * eps)
    npt.assert_allclose(np.asarray(g_ev), fd_ev, atol=1e-8, rtol=1e-8)

    u_np = np.asarray(u).copy()
    fd_u = np.zeros_like(u_np)
    for i in range(u_np.shape[0]):
        for j in range(u_np.shape[1]):
            u_np[i, j] += eps
            lp = float(loss_fn(jnp.asarray(ev), jnp.asarray(u_np)))
            u_np[i, j] -= 2 * eps
            lm = float(loss_fn(jnp.asarray(ev), jnp.asarray(u_np)))
            u_np[i, j] += eps
            fd_u[i, j] = (lp - lm) / (2 * eps)
    npt.assert_allclose(np.asarray(g_u), fd_u, atol=1e-8, rtol=1e-8)


def test_ev_cap_thresholds_and_dict_repr():
    """Thresholds are active only for Tauri S/M/L (ln1 & rms_norm & !ln2) and omitted from __dict_repr__."""
    for (nl, nf), (pre, post) in EV_CAP_THRESHOLDS.items():
        got_pre, got_post = ev_cap_thresholds(
            nl, nf, layer_normalization_1=True, layer_normalization_2=False, use_rms_norm=True)
        assert got_pre == pre
        assert got_post == post
        # Legacy (ln2=True) or non-RMSNorm -> disabled
        assert ev_cap_thresholds(
            nl, nf, layer_normalization_1=True, layer_normalization_2=True, use_rms_norm=True
        ) == ((0.0,) * nl, (0.0,) * nl)
        assert ev_cap_thresholds(
            nl, nf, layer_normalization_1=True, layer_normalization_2=False, use_rms_norm=False
        ) == ((0.0,) * nl, (0.0,) * nl)
    # Custom unrecognized width -> disabled
    assert ev_cap_thresholds(
        4, 192, layer_normalization_1=True, layer_normalization_2=False, use_rms_norm=True
    ) == ((0.0,) * 4, (0.0,) * 4)

    # __dict_repr__ must not emit ev_cap_* keys so hyperparameters.json / flash/check.py stay untouched
    layer = SO3kratesLayerSparse(
        degrees=[1, 2, 3, 4],
        use_spherical_filter=True,
        num_heads=4,
        ev_cap_pre=2.0,
        ev_cap_post=0.6,
    )
    rep = layer.__dict_repr__()["so3krates_layer_sparse"]
    assert "ev_cap_pre" not in rep
    assert "ev_cap_post" not in rep
    assert "ev_cap_width" not in rep


@pytest.mark.parametrize("model", ["so3lr-tauri-s-2606", "so3lr-tauri-m-2606", "so3lr-tauri-l-2606"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_cross_backend_parity_actively_capped(x64, model, precision):
    """Standard Flax, CpuSO3LR(jax), and CpuSO3LR(cpp) agree on an actively-capped heavy cluster."""
    from so3lr import So3lrEngine
    from so3lr.flash import cpp
    from so3lr.flash.cpu import CpuSO3LR
    from so3lr.flash.loader import load_params

    atoms = _heavy_stress_cluster()
    pos = atoms.get_positions()
    z = atoms.get_atomic_numbers()

    std = So3lrEngine(z, model=model, precision=precision, lr_cutoff=12.0, engine="standard")
    e_std, f_std = std(pos)
    e_std, f_std = float(e_std), np.asarray(f_std, dtype=np.float64)
    assert np.isfinite(e_std) and np.all(np.isfinite(f_std))

    params, statics = load_params(model, precision=precision, lr_cutoff=12.0)
    eng_jax = CpuSO3LR(params, statics, z, box=None, kernels="jax")
    e_jax, f_jax = eng_jax.energy_forces(pos)
    e_jax, f_jax = float(e_jax), np.asarray(f_jax, dtype=np.float64)

    # Standard vs Flash-JAX (radial cubic-Hermite table interpolation error at 1.15 A heavy contacts
    # is ~1e-8 relative in f64; in float32, rounding alone moves each engine's forces for M and L by
    # a few 1e-4 relative on this geometry).
    e_std_tol = 1e-7 if precision == "float64" else 3e-3
    f_std_tol = 1e-7 if precision == "float64" else 1e-3
    assert abs(e_jax - e_std) / len(atoms) < e_std_tol, (e_jax, e_std)
    assert np.abs(f_jax - f_std).max() <= f_std_tol * max(1.0, np.abs(f_std).max())

    if cpp.problem() is None:
        eng_cpp = CpuSO3LR(params, statics, z, box=None, kernels="cpp")
        e_cpp, f_cpp = eng_cpp.energy_forces(pos)
        e_cpp, f_cpp = float(e_cpp), np.asarray(f_cpp, dtype=np.float64)
        # Flash-C++ vs Flash-JAX share the exact same radial tables -> machine-precision match!
        # (In float32 at |E| ~ 6400 eV, 1e-6 relative is ~0.006 eV across 10 atoms.)
        e_cpp_tol = 1e-11 if precision == "float64" else 2e-3
        f_cpp_tol = 1e-10 if precision == "float64" else 1e-3
        assert abs(e_cpp - e_jax) / len(atoms) < e_cpp_tol, (e_cpp, e_jax)
        assert np.abs(f_cpp - f_jax).max() <= f_cpp_tol * max(1.0, np.abs(f_jax).max())


@NEED_CPP
@pytest.mark.parametrize("model", ["so3lr-tauri-s-2606", "so3lr-tauri-m-2606", "so3lr-tauri-l-2606"])
def test_cpp_forces_match_finite_differences_when_cap_active(x64, model):
    """Exact conservative forces (analytical == central FD) in C++ kernels while ev cap fires."""
    from so3lr.flash.cpu import CpuSO3LR
    from so3lr.flash.loader import load_params

    atoms = _heavy_stress_cluster()
    pos = atoms.get_positions().copy()
    z = atoms.get_atomic_numbers()
    params, statics = load_params(model, precision="float64", lr_cutoff=12.0)
    eng = CpuSO3LR(params, statics, z, box=None, kernels="cpp")

    e0, f0 = eng.energy_forces(pos)
    f0 = np.asarray(f0, dtype=np.float64)
    assert np.isfinite(e0) and np.all(np.isfinite(f0))

    eps = 1e-6
    for atom_idx in (0, 1, 4):
        for axis in range(3):
            p_plus = pos.copy()
            p_plus[atom_idx, axis] += eps
            p_minus = pos.copy()
            p_minus[atom_idx, axis] -= eps
            ep, _ = eng.energy_forces(p_plus)
            em, _ = eng.energy_forces(p_minus)
            fd = -(float(ep) - float(em)) / (2.0 * eps)
            npt.assert_allclose(f0[atom_idx, axis], fd, rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize("model", ["so3lr-tauri-s-2606", "so3lr-tauri-m-2606", "so3lr-tauri-l-2606"])
def test_mendeleev_random_cube_finite_and_stable(x64, model):
    """Random 85-element cubic box (Z=1..85) yields finite, well-behaved E/F (previously blew up on L)."""
    from so3lr.flash.cpu import CpuSO3LR
    from so3lr.flash.loader import load_params

    atoms = _mendeleev_cube()
    params, statics = load_params(model, precision="float32", lr_cutoff=7.0)
    eng = CpuSO3LR(params, statics, atoms.get_atomic_numbers(),
                   box=np.asarray(atoms.cell[:]), kernels="jax")
    e, f = eng.energy_forces(atoms.get_positions())
    e, f = float(e), np.asarray(f, dtype=np.float64)
    assert np.isfinite(e) and np.all(np.isfinite(f))
    # Without the cap, Tauri-L explodes to |F| ~ 5e10 eV/A on this geometry
    assert np.abs(f).max() < 2e3, f"Force explosion on {model}: max|F|={np.abs(f).max():.2e}"
