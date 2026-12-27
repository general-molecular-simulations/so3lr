"""Unit tests for radial/spherical bases, l=0 contraction, cutoffs, and safe masking."""
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest
from scipy.spatial.transform import Rotation

try:
    from jax.experimental import enable_x64 as _enable_x64
except ImportError:
    from jax import enable_x64 as _enable_x64

from so3lr.mlff.masking.mask import safe_mask, safe_norm, safe_scale
from so3lr.mlff.sph_ops.contract import make_l0_contraction_fn
from so3lr.mlff.sph_ops.spherical_basis import (
    fn_Y0,
    fn_Y1,
    fn_Y2,
    fn_Y3,
    fn_Y4,
    init_sph_fn,
)
from so3lr.mlff.utils import cutoff_fn
from so3lr.mlff.utils.radial_basis_fn import (
    Gaussian,
    PhysNetBasis,
    FourierBasis,
)


def test_gaussian_basis_finite_shape():
    """Gaussian builds its [0, r_cut] grid and returns finite output.

    Regression: Gaussian.__call__ previously referenced an undeclared
    ``self.r_0`` (the class only declares n_rbf / r_cut), so any
    instantiation+call raised AttributeError before this test could assert.
    """
    n_rbf = 8
    m = Gaussian(n_rbf=n_rbf, r_cut=5.0)
    r = jnp.array([[0.5], [1.0], [2.0]])  # (3, 1)
    params = m.init(jax.random.PRNGKey(0), r)
    out = m.apply(params, r)
    assert out.shape == (r.shape[0], n_rbf)
    assert bool(jnp.all(jnp.isfinite(out)))
    # Grid params built with the right shapes (proves no r_0 dependency).
    assert params['params']['centers'].shape == (n_rbf,)
    assert params['params']['widths'].shape == (n_rbf,)


@pytest.mark.parametrize('basis_cls', [Gaussian, PhysNetBasis, FourierBasis])
def test_radial_basis_dispatch_finite(basis_cls):
    """Each (n_rbf, r_cut)-style radial basis returns finite (N, n_rbf) output.

    Guards the embed_sparse dispatch contract (getattr(radial_basis_fn, name)
    constructed with n_rbf=..., r_cut=...).
    """
    n_rbf = 16
    m = basis_cls(n_rbf=n_rbf, r_cut=5.0)
    r = jnp.array([[0.5], [1.0], [2.0], [4.5]])  # (4, 1)
    params = m.init(jax.random.PRNGKey(0), r)
    out = m.apply(params, r)
    assert out.shape == (r.shape[0], n_rbf)
    assert bool(jnp.all(jnp.isfinite(out)))


def test_spherical_basis_degrees_addition_theorem_and_equivariance():
    """fn_Y0..Y4 and init_sph_fn obey shapes, z-axis values, SO(3) addition theorem, and l>4 guard."""
    fns = [fn_Y0, fn_Y1, fn_Y2, fn_Y3, fn_Y4]
    legendre = [
        lambda t: jnp.ones_like(t),
        lambda t: t,
        lambda t: 0.5 * (3.0 * t ** 2 - 1.0),
        lambda t: 0.5 * (5.0 * t ** 3 - 3.0 * t),
        lambda t: 0.125 * (35.0 * t ** 4 - 30.0 * t ** 2 + 3.0),
    ]

    rng = np.random.default_rng(42)
    u = rng.normal(size=(5, 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    # Include +z as row 0 so z-axis and random vectors share one static batch shape (6, 3).
    u = np.vstack([[0.0, 0.0, 1.0], u])
    v = rng.normal(size=(6, 3))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    rot = Rotation.from_euler('xyz', [53.0, -29.0, 141.0], degrees=True).as_matrix()

    u_j = jnp.asarray(u, dtype=jnp.float32)
    v_j = jnp.asarray(v, dtype=jnp.float32)
    u_rot = jnp.asarray(u @ rot, dtype=jnp.float32)
    v_rot = jnp.asarray(v @ rot, dtype=jnp.float32)
    cos_uv = jnp.sum(u_j * v_j, axis=-1)

    for l, (fn_yl, p_l) in enumerate(zip(fns, legendre)):
        sph = init_sph_fn(l)
        yu = sph(u_j)
        yv = sph(v_j)
        yu_direct = fn_yl(*jnp.split(u_j, 3, axis=-1))
        assert yu.shape == (6, 2 * l + 1)
        npt.assert_allclose(yu, yu_direct, atol=1e-6)

        # Row 0 is +z: only m=0 is non-zero with value sqrt((2l+1)/(4*pi)).
        expected_z = np.zeros(2 * l + 1, dtype=np.float32)
        expected_z[l] = np.sqrt((2 * l + 1) / (4.0 * np.pi))
        npt.assert_allclose(yu[0], expected_z, rtol=1e-5, atol=1e-6)

        # Spherical harmonic addition theorem: sum_m Y_lm(u) Y_lm(v) = (2l+1)/(4*pi) P_l(u.v).
        inner = jnp.sum(yu * yv, axis=-1)
        expected_inner = (2 * l + 1) / (4.0 * np.pi) * p_l(cos_uv)
        npt.assert_allclose(inner, expected_inner, rtol=1e-5, atol=1e-5)

        # Rotational equivariance (invariance of all pairwise inner products under SO(3)).
        inner_rot = jnp.sum(sph(u_rot) * sph(v_rot), axis=-1)
        npt.assert_allclose(inner_rot, inner, rtol=1e-5, atol=1e-5)

    for bad_l in (-1, 5, 6):
        with pytest.raises(NotImplementedError):
            init_sph_fn(bad_l)


def test_l0_contraction_rotational_invariance_dtype_and_repeated_degrees():
    """make_l0_contraction_fn is SO(3)-invariant, preserves float64, and handles repeated degrees."""
    rng = np.random.default_rng(7)
    # Build anisotropic per-node spherical features by summing 3 neighbor directions per node.
    dirs = rng.normal(size=(4, 3, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    rot = Rotation.from_euler('zyx', [112.0, 44.0, -73.0], degrees=True).as_matrix()
    dirs_rot = dirs @ rot

    degrees = [1, 2, 3, 4]
    with _enable_x64():
        d_j = jnp.asarray(dirs, dtype=jnp.float64)
        dr_j = jnp.asarray(dirs_rot, dtype=jnp.float64)
        contract_f64 = jax.jit(make_l0_contraction_fn(degrees, dtype=jnp.float64))
        ev = jnp.concatenate([jnp.sum(init_sph_fn(l)(d_j), axis=1) for l in degrees], axis=-1)
        ev_rot = jnp.concatenate([jnp.sum(init_sph_fn(l)(dr_j), axis=1) for l in degrees], axis=-1)

        out = contract_f64(ev)
        out_rot = contract_f64(ev_rot)
        assert out.dtype == jnp.float64
        assert out.shape == (4, len(degrees))
        npt.assert_allclose(out_rot, out, rtol=1e-12, atol=1e-12)

    # Repeated degrees [1, 1, 2, 2]: each entry contracts its own independent 2l+1 block.
    rep_degrees = [1, 1, 2, 2]
    contract_rep = jax.jit(make_l0_contraction_fn(rep_degrees, dtype=jnp.float32))
    b1a = jnp.array([[1.0, 2.0, 3.0], [0.5, -0.5, 1.0]], dtype=jnp.float32)
    b1b = jnp.array([[-2.0, 0.0, 1.0], [3.0, 1.0, 0.0]], dtype=jnp.float32)
    b2a = jnp.array([[1.0, 0.0, -1.0, 2.0, 0.5], [0.2, 0.4, 0.6, 0.8, 1.0]], dtype=jnp.float32)
    b2b = jnp.array([[0.0, 3.0, 0.0, -1.0, 2.0], [1.0, -1.0, 1.0, -1.0, 1.0]], dtype=jnp.float32)
    sphc = jnp.concatenate([b1a, b1b, b2a, b2b], axis=-1)
    got_rep = contract_rep(sphc)
    expected_rep = jnp.stack([
        jnp.sum(b1a ** 2, axis=-1) / np.sqrt(3.0),
        jnp.sum(b1b ** 2, axis=-1) / np.sqrt(3.0),
        jnp.sum(b2a ** 2, axis=-1) / np.sqrt(5.0),
        jnp.sum(b2b ** 2, axis=-1) / np.sqrt(5.0),
    ], axis=-1)
    assert got_rep.shape == (2, 4)
    npt.assert_allclose(got_rep, expected_rep, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize('fn', [cutoff_fn.cosine, cutoff_fn.exponential])
def test_cutoff_fn_boundaries_and_zero_derivative_at_rcut(fn):
    """cosine and exponential cutoffs equal 1 at r=0, 0 at r>=r_cut, with zero grad at r_cut."""
    r_cut = 5.0
    r_mid = 2.5
    eps = 1e-3
    r_pts = jnp.array(
        [0.0, 1.0, r_mid, r_mid - eps, r_mid + eps, r_cut - 1e-3, r_cut, r_cut + 0.5],
        dtype=jnp.float32,
    )
    vals, grads = jax.jit(jax.vmap(jax.value_and_grad(lambda x: fn(x, r_cut))))(r_pts)

    assert bool(jnp.all(jnp.isfinite(vals))) and bool(jnp.all(jnp.isfinite(grads)))
    npt.assert_allclose(vals[0], 1.0, atol=1e-6)
    assert 0.0 < float(vals[1]) < 1.0 and 0.0 < float(vals[2]) < 1.0
    npt.assert_allclose(vals[6], 0.0, atol=1e-7)
    npt.assert_allclose(vals[7], 0.0, atol=1e-7)
    npt.assert_allclose(grads[6], 0.0, atol=1e-7)
    npt.assert_allclose(grads[7], 0.0, atol=1e-7)
    assert abs(float(grads[5])) < 1e-3

    fd = (float(vals[4]) - float(vals[3])) / (2.0 * eps)
    npt.assert_allclose(grads[2], fd, rtol=1e-3, atol=1e-4)


def test_safe_mask_scale_and_norm_finite_values_and_gradients_at_zero():
    """safe_mask, safe_scale, and safe_norm avoid NaN values and gradients at 0."""
    @jax.jit
    def _eval_all(x, arr, sc, vecs):
        m = x > 0.0
        val_sqrt, grad_sqrt = jax.value_and_grad(
            lambda u: jnp.sum(safe_mask(m, jnp.sqrt, u, placeholder=-1.0))
        )(x)
        val_inv, grad_inv = jax.value_and_grad(
            lambda u: jnp.sum(safe_mask(m, lambda z: 1.0 / z, u, placeholder=0.0))
        )(x)
        val_sc, (g_arr, g_sc) = jax.value_and_grad(
            lambda a, s: jnp.sum(safe_scale(a, s, placeholder=7.0)), argnums=(0, 1)
        )(arr, sc)
        norms = safe_norm(vecs, axis=-1, placeholder=0.0)
        g_vecs = jax.grad(lambda v: jnp.sum(safe_norm(v, axis=-1, placeholder=0.0)))(vecs)
        return val_sqrt, grad_sqrt, val_inv, grad_inv, val_sc, g_arr, g_sc, norms, g_vecs

    x = jnp.array([0.0, 4.0, 0.0, 9.0], dtype=jnp.float32)
    arr = jnp.array([2.0, 5.0, 3.0], dtype=jnp.float32)
    sc = jnp.array([0.0, 2.0, 0.0], dtype=jnp.float32)
    vecs = jnp.array([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]], dtype=jnp.float32)

    val_sqrt, grad_sqrt, val_inv, grad_inv, val_sc, g_arr, g_sc, norms, g_vecs = _eval_all(
        x, arr, sc, vecs
    )
    npt.assert_allclose(val_sqrt, -1.0 + 2.0 - 1.0 + 3.0, atol=1e-6)
    assert bool(jnp.all(jnp.isfinite(grad_sqrt)))
    npt.assert_allclose(grad_sqrt, jnp.array([0.0, 0.25, 0.0, 1.0 / 6.0]), rtol=1e-6)

    npt.assert_allclose(val_inv, 0.25 + 1.0 / 9.0, rtol=1e-6)
    assert bool(jnp.all(jnp.isfinite(grad_inv)))
    npt.assert_allclose(grad_inv, jnp.array([0.0, -1.0 / 16.0, 0.0, -1.0 / 81.0]), rtol=1e-6)

    npt.assert_allclose(val_sc, 7.0 + 10.0 + 7.0, atol=1e-6)
    assert bool(jnp.all(jnp.isfinite(g_arr))) and bool(jnp.all(jnp.isfinite(g_sc)))
    npt.assert_allclose(g_arr, jnp.array([0.0, 2.0, 0.0]), atol=1e-6)
    npt.assert_allclose(g_sc, jnp.array([0.0, 5.0, 0.0]), atol=1e-6)

    npt.assert_allclose(norms, jnp.array([0.0, 5.0]), atol=1e-6)
    assert bool(jnp.all(jnp.isfinite(g_vecs)))
    npt.assert_allclose(
        g_vecs,
        jnp.array([[0.0, 0.0, 0.0], [0.6, 0.8, 0.0]], dtype=jnp.float32),
        atol=1e-6,
    )
