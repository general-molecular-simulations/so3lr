import flax.linen as nn
import pytest

import jax
import jax.numpy as jnp

import numpy.testing as npt

from so3lr.mlff.nn.layer import SO3kratesLayerSparse
from so3lr.mlff.nn.layer.so3krates_layer_sparse import functional_rms_norm
from so3lr.mlff.nn import GeometryEmbedSparse
from so3lr.mlff.nn.stacknet.stacknet_sparse import StackNetSparse

rng1, rng2 = jax.random.split(jax.random.PRNGKey(0), 2)

num_nodes = 7
num_edges = 10
num_features = 64

x = jnp.ones((num_nodes, num_features))
ev = jnp.ones((num_nodes, 8))
rbf_ij = jnp.ones((num_edges, 15))
ylm_ij = jnp.ones((num_edges, 8))
cut = jnp.ones((num_edges,))
idx_i = jax.random.randint(rng1, shape=(num_edges,), minval=0, maxval=num_nodes)
idx_j = jax.random.randint(rng2, shape=(num_edges,), minval=0, maxval=num_nodes)


@pytest.mark.parametrize("behave_like_identity_fn_at_init", [True, False])
def test_apply(behave_like_identity_fn_at_init):
    so3krates_layer = SO3kratesLayerSparse(
        degrees=[1, 2],
        use_spherical_filter=True,
        num_heads=2,
        num_features_head=16,
        qk_non_linearity=jax.nn.softplus,
        residual_mlp_1=True,
        residual_mlp_2=True,
        layer_normalization_1=False,
        layer_normalization_2=False,
        activation_fn=jax.nn.softplus,
        behave_like_identity_fn_at_init=behave_like_identity_fn_at_init
    )

    params = so3krates_layer.init(
        jax.random.PRNGKey(0),
        x=x,
        ev=ev,
        rbf_ij=rbf_ij,
        ylm_ij=ylm_ij,
        cut=cut,
        idx_i=idx_i,
        idx_j=idx_j,
    )

    output = so3krates_layer.apply(
        params,
        x=x,
        ev=ev,
        rbf_ij=rbf_ij,
        ylm_ij=ylm_ij,
        cut=cut,
        idx_i=idx_i,
        idx_j=idx_j
    )

    npt.assert_equal(output.get('x').shape, x.shape)
    npt.assert_equal(output.get('ev').shape, ev.shape)

    if behave_like_identity_fn_at_init:
        npt.assert_allclose(output.get('x'), x)
    else:
        with npt.assert_raises(AssertionError):
            npt.assert_allclose(output.get('x'), x)


def test_rotation_equivariance():
    from scipy.spatial.transform import Rotation

    x = jnp.ones((3, 64))
    positions = jnp.array([
        [0., 0., 0.],
        [0., -2., 0.],
        [1., 0.5, 0.],
    ])
    idx_i = jnp.array([0, 0, 1, 2])
    idx_j = jnp.array([1, 2, 0, 0])

    geometry_embed = GeometryEmbedSparse(degrees=[1, 2],
                                         radial_basis_fn='bernstein',
                                         num_radial_basis_fn=16,
                                         cutoff_fn='exponential',
                                         cutoff=2.5,
                                         input_convention='positions',
                                         prop_keys=None)

    geometry_embed_inputs = dict(
        positions=positions,
        atomic_numbers=jnp.array([1, 1, 1]),
        idx_i=idx_i,
        idx_j=idx_j,
        cell=None,
        cell_offset=None
    )
    rot = Rotation.from_euler('xyz', [87, 14, 156], degrees=True).as_matrix()
    geometry_embed_inputs_rotated = dict(
        positions=positions@rot,
        atomic_numbers=jnp.array([1, 1, 1]),
        idx_i=idx_i,
        idx_j=idx_j,
        cell=None,
        cell_offset=None
    )

    params = geometry_embed.init(
        jax.random.PRNGKey(0),
        geometry_embed_inputs
    )

    geometry_embed_output = geometry_embed.apply(
        params,
        geometry_embed_inputs
    )

    geometry_embed_output_rotated = geometry_embed.apply(
        params,
        geometry_embed_inputs_rotated
    )

    so3krates_layer = SO3kratesLayerSparse(
        degrees=[1, 2],
        use_spherical_filter=True,
        num_heads=2,
        num_features_head=16,
        qk_non_linearity=jax.nn.softplus,
        residual_mlp_1=True,
        residual_mlp_2=True,
        layer_normalization_1=False,
        layer_normalization_2=False,
        activation_fn=jax.nn.softplus,
        behave_like_identity_fn_at_init=False
    )

    ev = jax.ops.segment_sum(
        geometry_embed_output.get('ylm_ij'),
        segment_ids=idx_i,
        num_segments=len(x)
    )

    ev_rotated = jax.ops.segment_sum(
        geometry_embed_output_rotated.get('ylm_ij'),
        segment_ids=idx_i,
        num_segments=len(x)
    )

    so3k_params = so3krates_layer.init(
        jax.random.PRNGKey(0),
        x=x,
        ev=ev,
        rbf_ij=geometry_embed_output.get('rbf_ij'),
        ylm_ij=geometry_embed_output.get('ylm_ij'),
        cut=geometry_embed_output.get('cut'),
        idx_i=idx_i,
        idx_j=idx_j,
    )

    output = so3krates_layer.apply(
        so3k_params,
        x=x,
        ev=ev,
        rbf_ij=geometry_embed_output.get('rbf_ij'),
        ylm_ij=geometry_embed_output.get('ylm_ij'),
        cut=geometry_embed_output.get('cut'),
        idx_i=idx_i,
        idx_j=idx_j,
    )

    output_rotated = so3krates_layer.apply(
        so3k_params,
        x=x,
        ev=ev_rotated,
        rbf_ij=geometry_embed_output_rotated.get('rbf_ij'),
        ylm_ij=geometry_embed_output_rotated.get('ylm_ij'),
        cut=geometry_embed_output_rotated.get('cut'),
        idx_i=idx_i,
        idx_j=idx_j,
    )

    npt.assert_allclose(output_rotated.get('x'), output.get('x'), atol=1e-5)
    with npt.assert_raises(AssertionError):
        npt.assert_allclose(output_rotated.get('ev'), output.get('ev'), atol=1e-5)

    P = jnp.array([2, 0, 1])
    npt.assert_allclose(
        output_rotated.get('ev')[:, :3][:, P]@rot.T,
        output.get('ev')[:, :3][:, P],
        atol=1e-5
    )


def _tiny_graph_inputs():
    """Tiny 4-atom, 6-edge, 8-feature graph for fast jitted layer/StackNet tests."""
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(123), 3)
    return dict(
        x=jax.random.normal(k1, (4, 8), dtype=jnp.float32),
        ev=jax.random.normal(k2, (4, 8), dtype=jnp.float32),
        rbf_ij=jax.random.normal(k3, (6, 4), dtype=jnp.float32),
        ylm_ij=jnp.ones((6, 8), dtype=jnp.float32),
        cut=jnp.full((6,), 0.8, dtype=jnp.float32),
        idx_i=jnp.array([0, 1, 1, 2, 2, 3], dtype=jnp.int32),
        idx_j=jnp.array([1, 0, 2, 1, 3, 2], dtype=jnp.int32),
    )


def test_so3krates_layer_rms_norm_qk_norm_spherical_filter_and_msg_norm():
    """Jitted checks testing use_rms_norm, qk_norm, use_spherical_filter=False, and
    message_normalization independently so each option is verified directly."""
    inp = _tiny_graph_inputs()
    base_kw = dict(degrees=[1, 2], num_heads=2, num_features_head=4, use_spherical_filter=False)

    # All four configurations share the exact same parameter tree (parameter-free RMSNorm/qk_norm).
    layer_base = SO3kratesLayerSparse(**base_kw)
    layer_rms = SO3kratesLayerSparse(**base_kw, layer_normalization_1=True, layer_normalization_2=True, use_rms_norm=True)
    layer_qk = SO3kratesLayerSparse(**base_kw, qk_norm=True)
    layer_msg = SO3kratesLayerSparse(**base_kw, message_normalization='avg_num_neighbors', avg_num_neighbors=6.0)

    params = jax.jit(lambda k, kw: layer_rms.init(k, **kw))(jax.random.PRNGKey(0), inp)
    assert 'layer_normalization_1' not in params['params']
    assert 'layer_normalization_2' not in params['params']
    assert 'spherical_filter1_layer_1' not in params['params']['attention_block']
    assert 'spherical_filter2_layer_1' not in params['params']['attention_block']

    @jax.jit
    def _run_all(p, kw):
        return (
            layer_base.apply(p, **kw),
            layer_rms.apply(p, **kw),
            layer_qk.apply(p, **kw),
            layer_msg.apply(p, **kw),
        )

    out_base, out_rms, out_qk, out_msg = _run_all(params, inp)
    for out in (out_base, out_rms, out_qk, out_msg):
        assert out['x'].shape == inp['x'].shape
        assert out['ev'].shape == inp['ev'].shape
        assert bool(jnp.all(jnp.isfinite(out['x'])))
        assert bool(jnp.all(jnp.isfinite(out['ev'])))

    # Each option independently alters the output relative to baseline (unmasked by LN2):
    npt.assert_allclose(jnp.sqrt(jnp.mean(out_rms['x'] ** 2, axis=-1)), jnp.ones(4), atol=1e-4)
    assert not jnp.allclose(out_rms['x'], out_base['x'])
    assert not jnp.allclose(out_qk['x'], out_base['x']) or not jnp.allclose(out_qk['ev'], out_base['ev'])
    assert not jnp.allclose(out_msg['x'], out_base['x']) and not jnp.allclose(out_msg['ev'], out_base['ev'])

    # functional_rms_norm used by qk_norm normalizes RMS along the feature axis.
    normed = functional_rms_norm(inp['x'])
    npt.assert_allclose(jnp.sqrt(jnp.mean(normed ** 2, axis=-1)), jnp.ones(4), atol=1e-5)

    # Missing avg_num_neighbors or invalid message_normalization raises ValueError.
    with pytest.raises(ValueError, match='avg_num_neighbors'):
        jax.eval_shape(
            lambda k, kw: SO3kratesLayerSparse(
                **base_kw,
                message_normalization='avg_num_neighbors',
                avg_num_neighbors=None,
            ).init(k, **kw),
            jax.random.PRNGKey(0),
            inp,
        )

    with pytest.raises(ValueError, match='is not supported'):
        jax.eval_shape(
            lambda k, kw: SO3kratesLayerSparse(
                **base_kw,
                message_normalization='bogus_normalization',
            ).init(k, **kw),
            jax.random.PRNGKey(0),
            inp,
        )


class _PassThroughEmbed(nn.Module):
    def __call__(self, inputs):
        return inputs['x']


class _SumObservable(nn.Module):
    def __call__(self, inputs):
        return {'energy': jnp.sum(inputs['x'], axis=-1)}


def test_stacknet_sparse_residual_scalars_representations_and_validation():
    """StackNetSparse supports use_residual_scalars, return_representations_bool, and validates inputs."""
    inp = _tiny_graph_inputs()
    layers = [
        SO3kratesLayerSparse(
            degrees=[1, 2], use_spherical_filter=False, num_heads=2, num_features_head=4
        )
        for _ in range(2)
    ]

    # use_residual_scalars=True creates resid_lambdas (1.0) & x0_lambdas (0.1) per layer.
    net_res = StackNetSparse(
        geometry_embeddings=[],
        feature_embeddings=[_PassThroughEmbed()],
        layers=layers,
        observables=[_SumObservable()],
        prop_keys={},
        use_residual_scalars=True,
    )
    params_res = jax.jit(lambda k, kw: net_res.init(k, kw))(jax.random.PRNGKey(0), inp)
    npt.assert_allclose(params_res['params']['resid_lambdas'], jnp.ones(2))
    npt.assert_allclose(params_res['params']['x0_lambdas'], jnp.full(2, 0.1))

    # return_representations_bool=True returns only atomic_representations of shape (N, F).
    net_repr = StackNetSparse(
        geometry_embeddings=[],
        feature_embeddings=[_PassThroughEmbed()],
        layers=layers,
        observables=[_SumObservable()],
        prop_keys={},
        use_residual_scalars=True,
        return_representations_bool=True,
    )

    @jax.jit
    def _apply_pair(p, kw):
        return net_res.apply(p, kw), net_repr.apply(p, kw)

    out_res, out_repr = _apply_pair(params_res, inp)
    assert out_res['energy'].shape == (4,)
    assert bool(jnp.all(jnp.isfinite(out_res['energy'])))
    assert list(out_repr.keys()) == ['atomic_representations']
    assert out_repr['atomic_representations'].shape == (4, 8)
    assert bool(jnp.all(jnp.isfinite(out_repr['atomic_representations'])))

    # Changing x0_lambdas affects the residual stream and output energy.
    params_mod = {
        'params': {**params_res['params'], 'x0_lambdas': jnp.full(2, 0.5, dtype=jnp.float32)}
    }
    out_mod, _ = _apply_pair(params_mod, inp)
    assert not jnp.allclose(out_mod['energy'], out_res['energy'])

    # Empty observables or empty feature_embeddings raises ValueError in setup().
    with pytest.raises(ValueError, match='observables'):
        jax.eval_shape(
            lambda k, kw: StackNetSparse(
                geometry_embeddings=[],
                feature_embeddings=[_PassThroughEmbed()],
                layers=layers,
                observables=[],
                prop_keys={},
            ).init(k, kw),
            jax.random.PRNGKey(0),
            inp,
        )

    with pytest.raises(ValueError, match='feature_embeddings'):
        jax.eval_shape(
            lambda k, kw: StackNetSparse(
                geometry_embeddings=[],
                feature_embeddings=[],
                layers=layers,
                observables=[_SumObservable()],
                prop_keys={},
            ).init(k, kw),
            jax.random.PRNGKey(0),
            inp,
        )
