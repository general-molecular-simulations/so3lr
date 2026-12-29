import math

import jax.numpy as jnp
import flax.linen as nn
import jax
import numpy as np

from jax.ops import segment_sum
from functools import partial
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from so3lr.mlff.nn.sub_module import BaseSubModule
from so3lr.mlff.sph_ops import make_l0_contraction_fn
from so3lr.mlff.masking import mask


# --- soft-cap on the norms of the spherical features ev --------------------------
# The Tauri models normalize x (RMSNorm, QK-norm) but not ev. Far outside the training data
# (mixtures of heavy elements, rattled or compressed metals) ev then grows from layer to layer:
# ||ev||^2 enters the exchange block, which scales ev, and the next layer's spherical filter.
# Charges and forces reach 1e10 or NaN. So each degree's norm r = ||ev_l|| is capped before and
# after the exchange block:
#
#   f(r) = r                                               r <= r_on
#   f(r) = r_on + (r - r_on) / (1 + (r - r_on) / width)    above; at most r_on + width
#
# f and f' are continuous, so forces stay exact, and scaling a degree by a function of its own
# norm keeps the equivariance. The same formula is in flash/cpp/post.cc and flash/cuda/post.cu.
#
# How large the norms get depends on the weights, not on the architecture, so the thresholds
# r_on belong to a checkpoint: "ev_cap" in the model section of its hyperparameters.json,
#
#   "ev_cap": {"pre": [r_on of each layer], "post": [r_on of each layer], "width": 0.15}
#
# before (pre) and after (post) the exchange block; 0.0 switches one cap off, and null or no
# entry all of them. The last layer's ev is not used after its exchange block (post 0.0).
#
# In the bundled Tauri models every r_on is at least 10% above the largest norm of ordinary
# structures, for 2602 and 2606 alike: the held-out test sets, OMol25 electrolytes, biomolecules
# and metal complexes, noble-gas compounds, MOFs, reactions and bulk crystals. There the cap is
# exactly the identity. It bounds the forces far outside that, it does not make them right: in dense
# random mixtures of elements Tauri-L still reaches 1e3-1e5 eV/A (1e7-1e16 without a cap). Limits
# that hold it near 30 eV/A act on iron, tungsten and other bulk metals at equilibrium too, and so
# do separate limits per degree: metals and runaways both have their largest norms in degree 4.
# Pre 2.0 of M and L's first layer is far above anything seen (0.14).
def ev_cap_by_layer(
    ev_cap: Optional[Mapping[str, Any]],
    num_layers: int,
) -> Tuple[Tuple[float, ...], Tuple[float, ...], float]:
    """``(pre, post, width)`` from a model's ``ev_cap`` entry; zeros (no cap) for None."""
    if ev_cap is None:
        return (0.0,) * num_layers, (0.0,) * num_layers, 1.0
    if set(ev_cap) != {"pre", "post", "width"}:
        raise ValueError(f"ev_cap needs the keys pre, post and width (received {sorted(ev_cap)})")
    pre, post = (tuple(float(r) for r in ev_cap[k]) for k in ("pre", "post"))
    width = float(ev_cap["width"])
    if len(pre) != num_layers or len(post) != num_layers:
        raise ValueError(f"ev_cap needs one pre and one post per layer ({num_layers}; received "
                         f"{len(pre)} and {len(post)})")
    if not (all(math.isfinite(r) and r >= 0.0 for r in pre + post) and math.isfinite(width) and width > 0.0):
        raise ValueError(f"ev_cap needs finite pre and post >= 0 and a width > 0 (received {dict(ev_cap)})")
    return pre, post, width


def soft_cap_ev_scale(s2: jnp.ndarray, r_on: float, width: float) -> jnp.ndarray:
    """The cap's factor on ev, ``f(r) / r``, from the squared norms ``s2 = r^2``.

    Exactly 1 where ``s2 <= r_on^2`` or ``r_on <= 0``. The inner ``where`` keeps ``sqrt`` away
    from 0, where its gradient is infinite.
    """
    if r_on <= 0.0:
        return jnp.ones_like(s2)
    r_on_a = jnp.asarray(r_on, dtype=s2.dtype)
    r_on_sq = r_on_a * r_on_a
    w_a = jnp.asarray(width, dtype=s2.dtype)
    active = s2 > r_on_sq
    r = jnp.sqrt(jnp.where(active, s2, r_on_sq))
    dr = r - r_on_a
    r_cap = r_on_a + dr / (1.0 + dr / w_a)
    return jnp.where(active, r_cap / r, jnp.ones_like(s2))


def soft_cap_ev(
    ev: jnp.ndarray,
    degrees: Sequence[int],
    r_on: float,
    width: float,
) -> jnp.ndarray:
    """``ev``, shape ``(..., M)``, with each degree's norm capped (``r_on`` 0: unchanged)."""
    if r_on <= 0.0:
        return ev
    # (M, number of degrees): 1 where the component belongs to the degree
    in_degree = np.repeat(np.eye(len(degrees)), [2 * d + 1 for d in degrees], axis=0)
    s2 = (ev * ev) @ jnp.asarray(in_degree, dtype=ev.dtype)
    scale = soft_cap_ev_scale(s2, r_on, width)
    return ev * (scale @ jnp.asarray(in_degree.T, dtype=ev.dtype))


def functional_rms_norm(x: jnp.ndarray, eps: float = 1e-6) -> jnp.ndarray:
    """Functional RMSNorm without learnable parameters.

    Used for QK normalization where we need to normalize intermediate tensors
    inline without creating a module. For layer normalization, prefer using
    nn.RMSNorm(use_scale=False) instead.

    Args:
        x: Input array of shape (..., features)
        eps: Small constant for numerical stability

    Returns:
        Normalized array of the same shape
    """
    return x * jax.lax.rsqrt(jnp.mean(x ** 2, axis=-1, keepdims=True) + eps)


def split_in_heads(x: jnp.ndarray, num_heads: int) -> (Callable, jnp.ndarray):
    def inv_split(inputs):
        return inputs.reshape(*x.shape[:-1], -1)

    return inv_split, x.reshape(*x.shape[:-1], num_heads, -1)


def make_degree_repeat_fn(degrees: Sequence[int], axis: int = -1):
    repeats = np.array([2 * y + 1 for y in degrees])
    repeat_fn = partial(jnp.repeat, repeats=repeats, axis=axis, total_repeat_length=np.sum(repeats))
    return repeat_fn


class SO3kratesLayerSparse(BaseSubModule):
    degrees: Sequence[int]
    use_spherical_filter: bool
    num_heads: int = 4
    num_features_head: int = 32
    qk_non_linearity: Callable = jax.nn.silu
    residual_mlp_1: bool = False
    residual_mlp_2: bool = False
    layer_normalization_1: bool = False
    layer_normalization_2: bool = False
    use_rms_norm: bool = False  # Use RMSNorm instead of LayerNorm (no learnable params)
    qk_norm: bool = False  # Apply RMSNorm to Q and K in attention
    message_normalization: str = 'sqrt_num_features'
    avg_num_neighbors: float = None
    activation_fn: Callable = jax.nn.silu
    behave_like_identity_fn_at_init: bool = False
    ev_cap_pre: float = 0.0  # soft_cap_ev's r_on before the exchange block (0: no cap)
    ev_cap_post: float = 0.0  # and after it
    ev_cap_width: float = 1.0
    module_name: str = 'so3krates_layer_sparse'

    def setup(self):
        if self.behave_like_identity_fn_at_init:
            self.last_layer_kernel_init = jax.nn.initializers.zeros
        else:
            self.last_layer_kernel_init = jax.nn.initializers.lecun_normal()
        if self.message_normalization == 'avg_num_neighbors':
            if self.avg_num_neighbors is None:
                raise ValueError(
                    '`avg_num_neighbors` must be set for `SO3kratesLayerSparse` if using '
                    '`message_normalization=avg_num_neighbors`.'
                )

    @nn.compact
    def __call__(self,
                 x: jnp.ndarray,
                 ev: jnp.ndarray,
                 rbf_ij: jnp.ndarray,
                 ylm_ij: jnp.ndarray,
                 cut: jnp.ndarray,
                 idx_i: jnp.ndarray,
                 idx_j: jnp.ndarray,
                 atomic_numbers: jnp.ndarray = None,
                 *args,
                 **kwargs):
        """

        Args:
            x (Array): Node features, shape: (num_nodes, num_features)
            ev (Array): Euclidean variables, shape: (num_nodes, num_orders)
            rbf_ij (Array): RBF expanded distances, shape: (num_pairs, K)
            ylm_ij (Array): Spherical harmonics from i to j, shape: (num_pairs, num_orders)
            cut (Array): Output of the cutoff function feature block, shape: (num_pairs)
            idx_i (Array): index centering atom, shape: (num_pairs)
            idx_j (Array): index neighboring atom, shape: (num_pairs)
            *args ():
            **kwargs ():

        Returns:

        """
        num_features = x.shape[-1]

        x_att, ev_att = AttentionBlock(
            degrees=self.degrees,
            use_spherical_filter=self.use_spherical_filter,
            num_heads=self.num_heads,
            num_features_head=self.num_features_head,
            qk_non_linearity=self.qk_non_linearity,
            output_is_zero_at_init=self.behave_like_identity_fn_at_init,
            activation_fn=self.activation_fn,
            normalization=self.message_normalization,
            avg_num_neighbors=self.avg_num_neighbors,
            qk_norm=self.qk_norm,
            name='attention_block')(x=x,
                                    ev=ev,
                                    rbf_ij=rbf_ij,
                                    ylm_ij=ylm_ij,
                                    cut=cut,
                                    idx_i=idx_i,
                                    idx_j=idx_j,
                                    atomic_numbers=atomic_numbers,
                                    avg_num_neighbors=self.avg_num_neighbors)  # (num_nodes, num_features), (num_nodes, num_orders)

        x = x + x_att  # (num_nodes, num_features)
        ev = ev + ev_att  # (num_nodes, num_orders)
        ev = soft_cap_ev(ev, self.degrees, self.ev_cap_pre, self.ev_cap_width)

        if self.layer_normalization_1:
            if self.use_rms_norm:
                x = nn.RMSNorm(use_scale=False, name='layer_normalization_1')(x)  # (num_nodes, num_features)
            else:
                x = nn.LayerNorm(name='layer_normalization_1')(x)  # (num_nodes, num_features)

        if self.residual_mlp_1:
            y = self.activation_fn(x)  # (num_nodes, num_features)
            y = nn.Dense(
                features=num_features,
                name='res_mlp_1_layer_1'
            )(y)  # (num_nodes, num_features)
            y = self.activation_fn(y)  # (num_nodes, num_features)
            y = nn.Dense(
                features=num_features,
                kernel_init=self.last_layer_kernel_init,
                name='res_mlp_1_layer_2'
            )(y)  # (num_nodes, num_features)
            x = x + y  # (num_nodes, num_features)

        # Interaction layer
        x_ex, ev_ex = ExchangeBlock(
            degrees=self.degrees,
            output_is_zero_at_init=self.behave_like_identity_fn_at_init,
            activation_fn=self.activation_fn,
            name='exchange_block'
        )(x=x, ev=ev, atomic_numbers=atomic_numbers)  # (num_nodes, num_features), (num_nodes, num_orders)

        x = x + x_ex  # (num_nodes, num_features)
        ev = ev + ev_ex  # (num_nodes, num_orders)
        ev = soft_cap_ev(ev, self.degrees, self.ev_cap_post, self.ev_cap_width)

        if self.residual_mlp_2:
            y = self.activation_fn(x)  # (num_nodes, num_features)
            y = nn.Dense(
                features=num_features,
                name='res_mlp_2_layer_1'
            )(y)  # (num_nodes, num_features)
            y = self.activation_fn(y)  # (num_nodes, num_features)
            y = nn.Dense(
                features=num_features,
                kernel_init=self.last_layer_kernel_init,
                name='res_mlp_2_layer_2'
            )(y)  # (num_nodes, num_features)
            x = x + y  # (num_nodes, num_features)

        if self.layer_normalization_2:
            if self.use_rms_norm:
                x = nn.RMSNorm(use_scale=False, name='layer_normalization_2')(x)  # (num_nodes, num_features)
            else:
                x = nn.LayerNorm(name='layer_normalization_2')(x)  # (num_nodes, num_features)

        return {'x': x, 'ev': ev}  # (num_nodes, num_features), (num_nodes, num_orders)

    def __dict_repr__(self) -> Dict[str, Dict[str, Any]]:
        return {self.module_name: {'degrees': self.degrees,
                                   'use_spherical_filter': self.use_spherical_filter,
                                   'num_heads': self.num_heads,
                                   'num_features_head': self.num_features_head,
                                   'qk_non_linearity': self.qk_non_linearity,
                                   'residual_mlp_1': self.residual_mlp_1,
                                   'residual_mlp_2': self.residual_mlp_2,
                                   'layer_normalization_1': self.layer_normalization_1,
                                   'layer_normalization_2': self.layer_normalization_2,
                                   'use_rms_norm': self.use_rms_norm,
                                   'qk_norm': self.qk_norm,
                                   'message_normalization': self.message_normalization,
                                   'avg_num_neighbors': self.avg_num_neighbors,
                                   'activation_fn': self.activation_fn,
                                   'behave_like_identity_fn_at_init': self.behave_like_identity_fn_at_init,
                                   'ev_cap_pre': self.ev_cap_pre,
                                   'ev_cap_post': self.ev_cap_post,
                                   'ev_cap_width': self.ev_cap_width
                                   }
                }


class AttentionBlock(nn.Module):
    degrees: Sequence[int]
    num_heads: int = 4
    num_features_head: int = 32
    normalization: str = 'sqrt_num_features'
    avg_num_neighbors: float = None
    qk_non_linearity: Callable = jax.nn.silu
    activation_fn: Callable = jax.nn.silu
    output_is_zero_at_init: bool = False
    use_spherical_filter: bool = True
    qk_norm: bool = False  # Apply RMSNorm to Q and K after projection

    def setup(self):
        if self.output_is_zero_at_init:
            self.value_kernel_init = jax.nn.initializers.zeros
        else:
            self.value_kernel_init = jax.nn.initializers.lecun_normal(batch_axis=(0,))

    @nn.compact
    def __call__(self,
                 x: jnp.ndarray,
                 ev: jnp.ndarray,
                 rbf_ij: jnp.ndarray,
                 ylm_ij: jnp.ndarray,
                 cut: jnp.ndarray,
                 idx_i: jnp.ndarray,
                 idx_j: jnp.ndarray,
                 atomic_numbers: jnp.ndarray = None,
                 *args,
                 **kwargs):
        """

        Args:
            x (Array): Node features, shape: (num_nodes, num_features)
            ev (Array): Euclidean variables, shape: (num_nodes, num_orders)
            rbf_ij (Array): RBF expanded distances, shape: (num_pairs, K)
            ylm_ij (Array): Spherical harmonics from i to j, shape: (num_pairs, num_orders)
            cut (Array): Output of the cutoff function feature block, shape: (num_pairs)
            idx_i (Array): index centering atom, shape: (num_pairs)
            idx_j (Array): index neighboring atom, shape: (num_pairs)
            *args ():
            **kwargs ():

        Returns:

        """
        assert x.ndim == 2
        assert ev.ndim == 2
        assert idx_i.ndim == 1
        assert idx_j.ndim == 1
        assert cut.ndim == 1

        num_features = x.shape[-1]
        assert num_features % self.num_heads == 0

        # tot_num_heads = self.num_heads + len(self.degrees)
        assert num_features % len(self.degrees) == 0

        # tot_num_features = tot_num_heads * self.num_features_head

        contraction_fn = make_l0_contraction_fn(self.degrees, dtype=ev.dtype)
        degree_repeat_fn = make_degree_repeat_fn(self.degrees, axis=-1)

        w1_ij = nn.Dense(
            features=num_features,
            name='radial_filter1_layer_2'
        )(
            self.activation_fn(
                nn.Dense(
                    features=num_features,
                    name='radial_filter1_layer_1')(rbf_ij)
            )
        )  # (num_pairs, tot_num_features)

        w2_ij = nn.Dense(
            features=num_features,
            name='radial_filter2_layer_2'
        )(
            self.activation_fn(
                nn.Dense(
                    features=num_features,
                    name='radial_filter2_layer_1')(rbf_ij)
            )
        )  # (num_pairs, tot_num_features)

        ev_i = ev[idx_i]  # (num_pairs)
        ev_j = ev[idx_j]  # (num_pairs)

        if self.use_spherical_filter:
            w1_ij += nn.Dense(
                features=num_features,
                name='spherical_filter1_layer_2'
            )(
                self.activation_fn(
                    nn.Dense(
                        features=num_features // 4,
                        name='spherical_filter1_layer_1')(contraction_fn(ev_j - ev_i))
                )
            )  # (num_pairs, tot_num_features)

            w2_ij += nn.Dense(
                features=num_features,
                name='spherical_filter2_layer_2'
            )(
                self.activation_fn(
                    nn.Dense(
                        features=num_features // 4,
                        name='spherical_filter2_layer_1')(contraction_fn(ev_j - ev_i))
                )
            )  # (num_pairs, tot_num_features)

        _, w1_ij = split_in_heads(w1_ij, num_heads=self.num_heads)
        _, w2_ij = split_in_heads(w2_ij, num_heads=len(self.degrees))
        # _, (num_pairs, tot_num_heads, num_features_head)

        Wq1 = self.param(
            'Wq1',
            jax.nn.initializers.lecun_normal(batch_axis=(0,)),
            (self.num_heads, num_features // self.num_heads, num_features // self.num_heads)
        )  # (tot_num_heads, num_features_head, num_features // tot_num_heads)

        Wk1 = self.param(
            'Wk1',
            jax.nn.initializers.lecun_normal(batch_axis=(0,)),
            (self.num_heads, num_features // self.num_heads, num_features // self.num_heads)
        )  # (tot_num_heads, num_features_head, num_features // tot_num_heads)

        Wq2 = self.param(
            'Wq2',
            jax.nn.initializers.lecun_normal(batch_axis=(0,)),
            (len(self.degrees), num_features // len(self.degrees), num_features // len(self.degrees))
        )  # (tot_num_heads, num_features_head, num_features // tot_num_heads)

        Wk2 = self.param(
            'Wk2',
            jax.nn.initializers.lecun_normal(batch_axis=(0,)),
            (len(self.degrees), num_features // len(self.degrees), num_features // len(self.degrees))
        )  # (tot_num_heads, num_features_head, num_features // tot_num_heads)

        inv_split1_h, x1_h = split_in_heads(x, num_heads=self.num_heads)
        _, x2_h = split_in_heads(x, num_heads=len(self.degrees))

        q1_i = self.qk_non_linearity(jnp.einsum('Hij, NHj -> NHi', Wq1, x1_h))[idx_i]
        # (num_pairs, tot_num_heads, num_features_head)
        k1_j = self.qk_non_linearity(jnp.einsum('Hij, NHj -> NHi', Wk1, x1_h))[idx_j]
        # (num_pairs, tot_num_heads, num_features_head)

        q2_i = self.qk_non_linearity(jnp.einsum('Hij, NHj -> NHi', Wq2, x2_h))[idx_i]
        # (num_pairs, tot_num_heads, num_features_head)
        k2_j = self.qk_non_linearity(jnp.einsum('Hij, NHj -> NHi', Wk2, x2_h))[idx_j]
        # (num_pairs, tot_num_heads, num_features_head)

        # QK Normalization: stabilizes attention without need for softcap or careful scaling
        if self.qk_norm:
            q1_i = functional_rms_norm(q1_i)
            k1_j = functional_rms_norm(k1_j)
            q2_i = functional_rms_norm(q2_i)
            k2_j = functional_rms_norm(k2_j)

        if self.normalization == 'identity':
            nc1 = jnp.array([1.])
            nc2 = jnp.array([1.])
        elif self.normalization == 'sqrt_num_features':
            nc1 = jnp.sqrt(q1_i.shape[-1])
            nc2 = jnp.sqrt(q2_i.shape[-1])
        elif self.normalization == 'avg_num_neighbors':
            nc1 = jnp.asarray(self.avg_num_neighbors)
            nc2 = jnp.asarray(self.avg_num_neighbors)
        else:
            raise ValueError(f'{self.normalization} is not supported.')

        nc1 = nc1.astype(x.dtype)
        nc2 = nc2.astype(x.dtype)

        alpha1_ij = (q1_i * w1_ij * k1_j).sum(axis=-1) / nc1
        alpha1_ij = mask.safe_scale(alpha1_ij, jnp.expand_dims(cut, axis=-1))
        # (num_pairs, num_heads)
        alpha2_ij = (q2_i * w2_ij * k2_j).sum(axis=-1) / nc2
        alpha2_ij = mask.safe_scale(alpha2_ij, jnp.expand_dims(cut, axis=-1))
        # (num_pairs, num_degrees)

        # Aggregation for invariant features
        Wv1 = self.param(
            'Wv1',
            self.value_kernel_init,
            (self.num_heads, num_features // self.num_heads, num_features // self.num_heads)
        )  # (tot_num_heads, num_features // tot_num_heads, num_features // tot_num_heads)

        v_j = jnp.einsum('hij, Nhj -> Nhi', Wv1, x1_h)[idx_j]  # (num_pairs, num_heads, num_features_head)

        x_att = segment_sum(
            jnp.expand_dims(alpha1_ij, axis=-1) * v_j,
            segment_ids=idx_i,
            num_segments=x.shape[0]
        )  # (N, num_heads, num_features_head)

        x_att = inv_split1_h(x_att)  # (N, num_features)
        assert x_att.shape == x.shape

        # Aggregation for Euclidean variables
        ev_att = segment_sum(
            degree_repeat_fn(alpha2_ij) * ylm_ij,
            segment_ids=idx_i,
            num_segments=x.shape[0]
        )  # (N, num_degrees)

        assert ev_att.shape == ev.shape

        return x_att, ev_att


class ExchangeBlock(nn.Module):
    degrees: Sequence[int]
    activation_fn: Callable = jax.nn.silu
    output_is_zero_at_init: bool = False

    def setup(self):
        if self.output_is_zero_at_init:
            self.last_layer_kernel_init = jax.nn.initializers.zeros
        else:
            self.last_layer_kernel_init = jax.nn.initializers.lecun_normal()

    @nn.compact
    def __call__(self, x, ev, atomic_numbers=None, *args, **kwargs):
        """

        Args:
            x (Array): shape: (N,num_features)
            ev (Array): shape: (N,m_tot)
            *args ():
            **kwargs ():

        Returns:

        """
        num_features = x.shape[-1]
        num_degrees = len(self.degrees)

        contraction_fn = make_l0_contraction_fn(self.degrees, dtype=x.dtype)
        degree_repeat_fn = make_degree_repeat_fn(self.degrees, axis=-1)

        y = jnp.concatenate([x, contraction_fn(ev)], axis=-1)  # shape: (N, num_features+num_degrees)
        y = nn.Dense(
            features=num_features + num_degrees,
            kernel_init=self.last_layer_kernel_init,
            name='mlp_layer_2'
        )(y)  # (N, num_features + num_degrees)
        cx, cev = jnp.split(
            y,
            indices_or_sections=np.array([num_features]),
            axis=-1
        )  # (N, num_features) / (N, num_degrees)
        return cx, degree_repeat_fn(cev) * ev


