"""ensure_adaptive_robust_loss_params: the fine-tuning repair path.

Fine-tuning restores a checkpoint, so fit()'s params-is-None init branch never
runs; this helper attaches or repairs the adaptive robust loss parameters
instead. Lives in its own file (not test_training_utils.py) so stacked PRs
appending there do not collide.
"""
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

from so3lr.mlff.utils import training_utils
from so3lr.mlff.utils.robust_loss_jax import cubic_spline, distribution, general

def test_ensure_adaptive_robust_loss_params():
    """Fine-tuning restores a checkpoint, so fit()'s params-is-None init branch
    never runs; this helper has to attach/repair the adaptive robust loss
    parameters instead. Three cases: absent -> created; wrong length ->
    re-initialized (positional indexing makes the old values meaningless);
    matching length -> reused unchanged (a continuation run)."""
    checkpoint = {'params': {'observables_0': {'energy_offset': jnp.ones((4,))}}}

    # Absent -> created for exactly the run's targets.
    out = training_utils.ensure_adaptive_robust_loss_params(
        checkpoint, targets=['forces'])
    npt.assert_equal(out['adaptive_robust_loss']['alpha_raw'].shape, (1,))
    npt.assert_equal(out['adaptive_robust_loss']['scale_raw'].shape, (1,))
    assert 'adaptive_robust_loss' not in checkpoint  # input not mutated

    # Length mismatch (pretraining had 5 targets, this run trains 1) -> discard
    # and re-initialize; keeping them would scale `forces` by whatever alpha the
    # pretraining learned for its first target.
    stale = dict(checkpoint)
    stale.update(training_utils.init_adaptive_robust_loss_params(
        targets=['energy', 'forces', 'dipole_vec', 'hirshfeld_ratios', 'c6_ratios']))
    out = training_utils.ensure_adaptive_robust_loss_params(
        stale, targets=['forces'], init_alpha=1.5)
    npt.assert_equal(out['adaptive_robust_loss']['alpha_raw'].shape, (1,))

    # Matching length -> reused as-is (the arrays carry no target names, so a
    # same-length continuation is trusted positionally).
    trained = dict(checkpoint)
    trained.update(training_utils.init_adaptive_robust_loss_params(
        targets=['energy', 'forces'], init_alpha=0.7))
    out = training_utils.ensure_adaptive_robust_loss_params(
        trained, targets=['energy', 'forces'], init_alpha=1.5)
    npt.assert_array_equal(out['adaptive_robust_loss']['alpha_raw'],
                           trained['adaptive_robust_loss']['alpha_raw'])


def test_general_lossfun_all_alpha_branches_and_gradients():
    """All alpha branches of general.lossfun match closed forms with finite grads."""
    x = jnp.array([0.0, 0.5, -1.5, 3.0], dtype=jnp.float32)
    scale = jnp.asarray(2.0, dtype=jnp.float32)
    u = x / scale

    val_and_grad = jax.jit(
        jax.value_and_grad(
            lambda x_, a_, s_: (
                jnp.sum(general.lossfun(x_, a_, s_)),
                general.lossfun(x_, a_, s_),
            ),
            argnums=(0, 1, 2),
            has_aux=True,
        )
    )

    finite_cases = [
        (2.0, 0.5 * u ** 2, u / scale),
        (0.0, jnp.log1p(0.5 * u ** 2), u / (scale * (0.5 * u ** 2 + 1.0))),
        (-2.0, 2.0 * u ** 2 / (u ** 2 + 4.0), 16.0 * u / (scale * (u ** 2 + 4.0) ** 2)),
        (1.0, jnp.sqrt(u ** 2 + 1.0) - 1.0, u / (scale * jnp.sqrt(u ** 2 + 1.0))),
        (3.0, (1.0 / 3.0) * ((u ** 2 + 1.0) ** 1.5 - 1.0), u * jnp.sqrt(u ** 2 + 1.0) / scale),
    ]
    for alpha_val, expected, expected_gx in finite_cases:
        alpha = jnp.asarray(alpha_val, dtype=jnp.float32)
        (_, got), (gx, ga, gs) = val_and_grad(x, alpha, scale)
        npt.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)
        assert bool(jnp.all(jnp.isfinite(gx)))
        assert bool(jnp.isfinite(ga)) and bool(jnp.isfinite(gs))
        npt.assert_allclose(gx, expected_gx, rtol=1e-5, atol=1e-6)

    # Infinite alpha branches match Welsch (-inf) and exponential (+inf) closed forms.
    # (Backward through general.lossfun evaluates inf/inf in the unselected loss_ow branch,
    # so only forward values are asserted at +-inf.)
    npt.assert_allclose(
        general.lossfun(x, jnp.asarray(-jnp.inf, dtype=jnp.float32), scale),
        1.0 - jnp.exp(-0.5 * u ** 2),
        rtol=1e-5,
        atol=1e-6,
    )
    npt.assert_allclose(
        general.lossfun(x, jnp.asarray(jnp.inf, dtype=jnp.float32), scale),
        jnp.expm1(0.5 * u ** 2),
        rtol=1e-5,
        atol=1e-6,
    )

    # fake_clip clips forward values while passing backward gradients through (custom JVP),
    # and large |x| beyond internal maxval=1e15 keeps lossfun value & gradient finite.
    @jax.jit
    def _clip_and_huge(z_clip, z_huge):
        v_c, g_c = jax.value_and_grad(lambda z: general.fake_clip(z, -2.0, 2.0))(z_clip)
        v_h, g_h = jax.value_and_grad(
            lambda z: general.lossfun(z, jnp.asarray(1.0, dtype=jnp.float32), scale)
        )(z_huge)
        return v_c, g_c, v_h, g_h

    v_c, g_c, v_h, g_h = _clip_and_huge(
        jnp.asarray(10.0, dtype=jnp.float32), jnp.asarray(1e16, dtype=jnp.float32)
    )
    npt.assert_allclose(v_c, 2.0)
    npt.assert_allclose(g_c, 1.0)
    assert bool(jnp.isfinite(v_h)) and bool(jnp.isfinite(g_h))
    npt.assert_allclose(g_h, 1.0 / scale, rtol=1e-5)


def test_cubic_spline_interpolate1d_interior_extrapolation_and_grad():
    """Cubic Hermite spline reproduces cubics on interior and extrapolates outside."""
    # Exact cubic p(x) = 2x^3 - 3x^2 + x + 5, p'(x) = 6x^2 - 6x + 1
    knots = jnp.array([0.0, 1.0, 2.0, 3.0], dtype=jnp.float32)
    values = 2.0 * knots ** 3 - 3.0 * knots ** 2 + knots + 5.0
    tangents = 6.0 * knots ** 2 - 6.0 * knots + 1.0

    x_int = jnp.array([0.0, 0.25, 0.7, 1.5, 2.8, 3.0], dtype=jnp.float32)
    x_out = jnp.array([-1.5, -0.25, 3.25, 5.0], dtype=jnp.float32)
    x_all = jnp.concatenate([x_int, x_out])

    @jax.jit
    def _eval_and_grad(q):
        (_, vals), grads = jax.value_and_grad(
            lambda u: (
                jnp.sum(cubic_spline.interpolate1d(u, values, tangents)),
                cubic_spline.interpolate1d(u, values, tangents),
            ),
            has_aux=True,
        )(q)
        return vals, grads

    got_vals, got_grads = _eval_and_grad(x_all)
    expected_vals = jnp.concatenate([
        2.0 * x_int ** 3 - 3.0 * x_int ** 2 + x_int + 5.0,
        jnp.array([
            values[0] + tangents[0] * (-1.5),
            values[0] + tangents[0] * (-0.25),
            values[-1] + tangents[-1] * (3.25 - 3.0),
            values[-1] + tangents[-1] * (5.0 - 3.0),
        ], dtype=jnp.float32),
    ])
    expected_grads = jnp.concatenate([
        6.0 * x_int ** 2 - 6.0 * x_int + 1.0,
        jnp.array([tangents[0], tangents[0], tangents[-1], tangents[-1]], dtype=jnp.float32),
    ])
    assert bool(jnp.all(jnp.isfinite(got_grads)))
    npt.assert_allclose(got_vals, expected_vals, rtol=1e-5, atol=1e-5)
    npt.assert_allclose(got_grads, expected_grads, rtol=1e-5, atol=1e-5)


def test_distribution_partition_and_nllfun_values_and_gradients():
    """Distribution log_base_partition_function and nllfun match reference & differentiate cleanly."""
    dist = distribution.Distribution()

    @jax.jit
    def _check_all(x, alpha, scale, alphas_rt, alpha_pts):
        rt = distribution.inv_partition_spline_curve(
            distribution.partition_spline_curve(alphas_rt)
        )
        log_z_2 = dist.log_base_partition_function(jnp.asarray(2.0, dtype=jnp.float32))
        log_z_neg = dist.log_base_partition_function(jnp.asarray(-1.0, dtype=jnp.float32))
        log_z_0 = dist.log_base_partition_function(jnp.asarray(0.0, dtype=jnp.float32))
        g_log_z = jax.grad(lambda a: jnp.sum(dist.log_base_partition_function(a)))(alpha_pts)
        (_, nll), (gx, ga, gs) = jax.value_and_grad(
            lambda x_, a_, s_: (jnp.sum(dist.nllfun(x_, a_, s_)), dist.nllfun(x_, a_, s_)),
            argnums=(0, 1, 2),
            has_aux=True,
        )(x, alpha, scale)
        expected_nll = (
            general.lossfun(x, alpha, scale)
            + jnp.log(scale)
            + dist.log_base_partition_function(alpha)
        )
        nll_gauss = dist.nllfun(x, jnp.asarray(2.0, dtype=jnp.float32), scale)
        return rt, log_z_2, log_z_neg, log_z_0, g_log_z, nll, expected_nll, nll_gauss, gx, ga, gs

    x = jnp.array([-1.5, 0.0, 0.7, 2.3], dtype=jnp.float32)
    alpha = jnp.asarray(1.2, dtype=jnp.float32)
    scale = jnp.asarray(0.8, dtype=jnp.float32)
    alphas_rt = jnp.array([0.0, 1.0, 2.0, 3.5, 4.0, 10.0], dtype=jnp.float32)
    alpha_pts = jnp.array([0.5, 1.2, 1.8, 3.0, 6.0], dtype=jnp.float32)

    rt, log_z_2, log_z_neg, log_z_0, g_log_z, nll, expected_nll, nll_gauss, gx, ga, gs = _check_all(
        x, alpha, scale, alphas_rt, alpha_pts
    )
    npt.assert_allclose(rt, alphas_rt, rtol=1e-5, atol=1e-5)
    npt.assert_allclose(log_z_2, 0.5 * np.log(2.0 * np.pi), rtol=1e-4, atol=1e-5)
    npt.assert_allclose(log_z_neg, log_z_0, atol=1e-6)
    assert bool(jnp.all(jnp.isfinite(g_log_z)))
    npt.assert_allclose(nll, expected_nll, rtol=1e-6, atol=1e-6)
    expected_gauss = 0.5 * (x / scale) ** 2 + jnp.log(scale) + 0.5 * jnp.log(2.0 * jnp.pi)
    npt.assert_allclose(nll_gauss, expected_gauss, rtol=1e-4, atol=1e-5)
    assert bool(jnp.all(jnp.isfinite(gx)))
    assert bool(jnp.isfinite(ga)) and float(jnp.abs(ga)) > 0.0
    assert bool(jnp.isfinite(gs)) and float(jnp.abs(gs)) > 0.0


def test_transform_adaptive_robust_params_bounds_and_roundtrip():
    """transform_adaptive_robust_params maps raw params to (0, 2) and (1e-6, inf)."""
    init_dict = training_utils.init_adaptive_robust_loss_params(
        targets=['energy', 'forces'], init_alpha=1.25, init_scale=0.75
    )
    alpha, scale = training_utils.transform_adaptive_robust_params(
        init_dict['adaptive_robust_loss']['alpha_raw'],
        init_dict['adaptive_robust_loss']['scale_raw'],
    )
    npt.assert_allclose(alpha, jnp.full((2,), 1.25), rtol=1e-5, atol=1e-5)
    npt.assert_allclose(scale, jnp.full((2,), 0.75), rtol=1e-5, atol=1e-5)

    extreme = jnp.array([-50.0, 0.0, 50.0], dtype=jnp.float32)
    a_ext, s_ext = training_utils.transform_adaptive_robust_params(extreme, extreme)
    assert bool(jnp.all((a_ext >= 0.0) & (a_ext <= 2.0)))
    assert bool(jnp.all(s_ext >= 1e-6))
    assert bool(jnp.all(jnp.isfinite(a_ext))) and bool(jnp.all(jnp.isfinite(s_ext)))


def test_robust_and_adaptive_graph_and_node_mse_losses():
    """Fixed robust and adaptive robust branches in graph_mse_loss and node_mse_loss."""
    scale = jnp.asarray(1.0, dtype=jnp.float32)
    alpha = jnp.asarray(1.0, dtype=jnp.float32)
    adapt_scale = jnp.asarray(0.8, dtype=jnp.float32)

    yg = jnp.array([1.2, -0.5, 3.0, 99.0], dtype=jnp.float32)
    yg_lbl = jnp.array([1.0, 0.5, jnp.nan, 0.0], dtype=jnp.float32)
    gmask = jnp.array([True, True, True, False])

    yn = jnp.array([1.2, 0.5, -2.0, 4.0, 99.0], dtype=jnp.float32)
    yn_lbl = jnp.array([1.0, 0.0, -1.0, jnp.nan, 0.0], dtype=jnp.float32)
    bseg = jnp.array([0, 1, 1, 2, 3], dtype=jnp.int32)
    gmask_n = jnp.array([True, True, True, False])

    @jax.jit
    def _eval_all(yg_, yn_, a_, s_):
        g_rob = training_utils.graph_mse_loss(
            yg_, yg_lbl, None, gmask, scale, use_robust_loss=True, robust_loss_alpha=1.0
        )
        g_adp, (gy_g, ga_g, gs_g) = jax.value_and_grad(
            lambda y, a, s: training_utils.graph_mse_loss(
                y, yg_lbl, None, gmask, scale, adaptive_alpha=a, adaptive_scale=s
            ),
            argnums=(0, 1, 2),
        )(yg_, a_, s_)
        n_rob = training_utils.node_mse_loss(
            yn_, yn_lbl, bseg, gmask_n, scale, use_robust_loss=True, robust_loss_alpha=1.0
        )
        n_adp, (gy_n, ga_n, gs_n) = jax.value_and_grad(
            lambda y, a, s: training_utils.node_mse_loss(
                y, yn_lbl, bseg, gmask_n, scale, adaptive_alpha=a, adaptive_scale=s
            ),
            argnums=(0, 1, 2),
        )(yn_, a_, s_)
        return g_rob, g_adp, gy_g, ga_g, gs_g, n_rob, n_adp, gy_n, ga_n, gs_n

    g_rob, g_adp, gy_g, ga_g, gs_g, n_rob, n_adp, gy_n, ga_n, gs_n = _eval_all(
        yg, yn, alpha, adapt_scale
    )

    valid_diff_g = jnp.array([0.2, -1.0], dtype=jnp.float32)
    npt.assert_allclose(g_rob, jnp.mean(2.0 * general.lossfun(valid_diff_g, alpha, 1.0)), rtol=1e-5, atol=1e-6)
    npt.assert_allclose(
        g_adp,
        jnp.mean(2.0 * training_utils.ROBUST_LOSS_DIST.nllfun(valid_diff_g, alpha, adapt_scale)),
        rtol=1e-5,
        atol=1e-6,
    )
    assert bool(jnp.all(jnp.isfinite(gy_g)))
    npt.assert_array_equal(np.asarray(gy_g[2:]), np.zeros(2))
    assert bool(jnp.isfinite(ga_g)) and bool(jnp.isfinite(gs_g))

    r_vals = 2.0 * general.lossfun(jnp.array([0.2, 0.5, -1.0], dtype=jnp.float32), alpha, 1.0)
    npt.assert_allclose(n_rob, 0.5 * (r_vals[0] + 0.5 * (r_vals[1] + r_vals[2])), rtol=1e-5, atol=1e-6)
    a_vals = 2.0 * training_utils.ROBUST_LOSS_DIST.nllfun(
        jnp.array([0.2, 0.5, -1.0], dtype=jnp.float32), alpha, adapt_scale
    )
    npt.assert_allclose(n_adp, 0.5 * (a_vals[0] + 0.5 * (a_vals[1] + a_vals[2])), rtol=1e-5, atol=1e-6)
    assert bool(jnp.all(jnp.isfinite(gy_n)))
    npt.assert_array_equal(np.asarray(gy_n[3:]), np.zeros(2))
    assert bool(jnp.isfinite(ga_n)) and bool(jnp.isfinite(gs_n))


@pytest.mark.parametrize('mode', ['fixed_robust', 'adaptive_robust'])
def test_make_loss_and_val_fn_robust_modes(mode):
    """make_loss_fn and make_val_fn support fixed and adaptive robust loss with finite grads."""
    def obs_fn(params, **inputs):
        w = params['w']
        return {
            'energy': w * jnp.array([2.0, 6.0, 0.0], dtype=jnp.float32),
            'forces': w * jnp.array(
                [[0.5, -0.5, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
                dtype=jnp.float32,
            ),
        }

    batch = {
        'batch_segments': jnp.array([0, 1, 1, 2], dtype=jnp.int32),
        'graph_mask': jnp.array([True, True, False]),
        'energy': jnp.array([1.5, 5.0, 0.0], dtype=jnp.float32),
        'forces': jnp.zeros((4, 3), dtype=jnp.float32),
    }
    weights = {'energy': 0.7, 'forces': 0.3}
    params = {'w': jnp.asarray(1.0, dtype=jnp.float32)}
    if mode == 'adaptive_robust':
        params.update(
            training_utils.init_adaptive_robust_loss_params(
                targets=['energy', 'forces'], init_alpha=1.2, init_scale=0.9
            )
        )

    kwargs = dict(
        weights=weights,
        use_robust_loss=(mode == 'fixed_robust'),
        robust_loss_alpha=1.0,
        use_adaptive_robust_loss=(mode == 'adaptive_robust'),
    )
    loss_fn = training_utils.make_loss_fn(obs_fn, **kwargs)
    val_fn = training_utils.make_val_fn(obs_fn, **kwargs)

    (loss, train_metrics), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, batch)
    val_loss, val_metrics = val_fn(params, batch)

    assert bool(jnp.isfinite(loss))
    npt.assert_allclose(loss, jnp.squeeze(val_loss), rtol=1e-5, atol=1e-6)
    for k in ('energy_mse', 'forces_mse', 'energy_mae', 'forces_mae'):
        npt.assert_allclose(train_metrics[k], val_metrics[k], rtol=1e-5, atol=1e-6)

    assert bool(jnp.isfinite(grads['w'])) and float(jnp.abs(grads['w'])) > 0.0
    if mode == 'adaptive_robust':
        for t in ('energy', 'forces'):
            assert f'{t}_robust_alpha' in train_metrics
            assert f'{t}_robust_scale' in train_metrics
            npt.assert_allclose(train_metrics[f'{t}_robust_alpha'], 1.2, rtol=1e-4)
            npt.assert_allclose(val_metrics[f'{t}_robust_scale'], 0.9, rtol=1e-4)
        ar_grads = grads['adaptive_robust_loss']
        assert bool(jnp.all(jnp.isfinite(ar_grads['alpha_raw'])))
        assert bool(jnp.all(jnp.isfinite(ar_grads['scale_raw'])))
        assert bool(jnp.all(jnp.abs(ar_grads['alpha_raw']) > 0.0))
        assert bool(jnp.all(jnp.abs(ar_grads['scale_raw']) > 0.0))


def test_mae_and_per_atom_losses_variable_sizes_and_all_nan_guard():
    """Direct tests for graph_mae_loss, node_mae_loss, graph_mse_loss_per_atom, graph_mae_loss_per_atom."""
    scale = jnp.asarray(1.0, dtype=jnp.float32)
    # Graph 0 has 1 atom, graph 1 has 4 atoms, graph 2 is padding (1 dummy node).
    bseg = jnp.array([0, 1, 1, 1, 1, 2], dtype=jnp.int32)
    gmask = jnp.array([True, True, False])
    yg = jnp.array([11.0, 22.0, 99.0], dtype=jnp.float32)
    yg_lbl = jnp.array([10.0, 20.0, 0.0], dtype=jnp.float32)
    yd = jnp.repeat(yg[:, None], 3, axis=-1)
    yd_lbl = jnp.repeat(yg_lbl[:, None], 3, axis=-1)
    yn = jnp.array([0.4, 0.1, -0.3, 0.5, -0.7, 50.0], dtype=jnp.float32)
    yn_lbl = jnp.zeros_like(yn)

    @jax.jit
    def _eval_all(yg_l, yn_l):
        return (
            training_utils.graph_mae_loss(yg, yg_l, bseg, gmask, scale),
            training_utils.graph_mae_loss_per_atom(yg, yg_l, bseg, gmask, scale),
            training_utils.graph_mse_loss_per_atom(yg, yg_l, bseg, gmask, scale),
            training_utils.graph_mae_loss_per_atom(yd, jnp.repeat(yg_l[:, None], 3, axis=-1), bseg, gmask, scale),
            training_utils.graph_mse_loss_per_atom(yd, jnp.repeat(yg_l[:, None], 3, axis=-1), bseg, gmask, scale),
            training_utils.node_mae_loss(yn, yn_l, bseg, gmask, scale),
        )

    g_mae, g_mae_pa, g_mse_pa, d_mae_pa, d_mse_pa, n_mae = _eval_all(yg_lbl, yn_lbl)
    npt.assert_allclose(g_mae, 0.5 * (1.0 + 2.0), atol=1e-6)
    npt.assert_allclose(g_mae_pa, 0.5 * (1.0 / 1.0 + 2.0 / 4.0), atol=1e-6)
    npt.assert_allclose(g_mse_pa, 0.5 * ((1.0 / 1.0) ** 2 + (2.0 / 4.0) ** 2), atol=1e-6)
    npt.assert_allclose(d_mae_pa, 0.5 * (1.0 + 0.5), atol=1e-6)
    npt.assert_allclose(d_mse_pa, 0.5 * (1.0 ** 2 + 0.5 ** 2), atol=1e-6)
    npt.assert_allclose(n_mae, 0.5 * (0.4 + 0.4), atol=1e-6)

    # All-NaN guard: every loss returns exact finite 0.0 (no division-by-zero NaN).
    for val in _eval_all(jnp.full_like(yg, jnp.nan), jnp.full_like(yn, jnp.nan)):
        assert bool(jnp.isfinite(val))
        npt.assert_allclose(val, 0.0, atol=1e-7)
