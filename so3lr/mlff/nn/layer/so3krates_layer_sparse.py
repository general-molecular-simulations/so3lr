import jax.numpy as jnp
import flax.linen as nn
import jax
import numpy as np

from jax.ops import segment_sum
from functools import partial
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from so3lr.mlff.nn.sub_module import BaseSubModule
from so3lr.mlff.sph_ops import make_l0_contraction_fn
from so3lr.mlff.masking import mask


# --- spherical-feature (ev) norm soft-cap --------------------------------------
# Tauri models (layer_normalization_1=True, use_rms_norm=True, layer_normalization_2=False)
# bound the invariant stream ``x`` via RMSNorm and QK-norm, but leave the equivariant
# spherical-harmonic stream ``ev`` unnormalized between layers. On out-of-distribution
# geometries -- heavy-element mixtures (e.g. 85-element Mendeleev cells), rattled bulk
# transition metals, or compressed heavy dimers -- the quadratic contraction
# ``l0(ev) = ||ev||^2 / sqrt(2l+1)`` feeds into the exchange block ``ev * (1 + u(x, l0))``
# and the next layer's spherical filter ``||ev_j - ev_i||^2``, creating a super-exponential
# feedback loop that can drive partial charges and forces past 1e10 / NaN (and overflow
# FP16/WebGPU intermediate buffers).
#
# Bounding each atom's per-degree L2 norm ||ev_{i,h}||_2 with a C1-smooth, radial
# soft-cap breaks that feedback loop while preserving exact SO(3) equivariance
# (each degree block is multiplied by a scalar function of its own L2 norm) and
# exact energy conservation in NVE dynamics. Below ``r_on`` the map is identically
# the identity (zero sqrt/division on the fast path; bit-for-bit zero intrusion on
# in-distribution chemistry); above ``r_on`` it bends smoothly onto ``r_on + width``
# via the rational saturation ``f(r) = r_on + (r - r_on) / (1 + (r - r_on) / width)``,
# which requires no transcendentals and matches across JAX, C++, CUDA, and WGSL.
#
# Per-architecture thresholds ``EV_CAP_THRESHOLDS[(num_layers, num_features)]`` were
# calibrated to sit ~10-15% above the largest norms observed across all 11 held-out
# PBE0+MBD(-NL) test splits, MOFs, reactions, and thermally rattled molecules on all
# six Tauri checkpoints (s/m/l x 2602/2606), giving max |dE| = 0, max |dF| = 0 on
# ordinary chemistry while bounding all tested stress cases. Both ``pre`` (after
# ``ev + ev_att``, before ``l0``) and ``post`` (after ``ev + ev_ex``, before the next
# layer's spherical filter) are needed: layer 0's ``pre`` is bounded by QK-norm + the
# descriptor floor (capped loosely at 2.0 to avoid interfering with training), while
# intermediate layers require both ``pre`` and ``post`` to prevent runaway on rattled
# bulk metals and heavy-element clusters. The last layer's ``ev_out`` is unused, so
# its ``post`` cap is disabled (0.0). Legacy SO3LR (layer_normalization_2=True) already
# bounds ``x`` after exchange and does not exhibit this instability, so it stays uncapped.
EV_CAP_WIDTH = 0.15
EV_CAP_THRESHOLDS: Dict[Tuple[int, int], Tuple[Tuple[float, ...], Tuple[float, ...]]] = {
    # (num_layers, num_features): (pre_on_per_layer, post_on_per_layer)
    (2, 128): ((2.00, 4.80), (1.10, 0.0)),            # so3lr-tauri-s
    (3, 128): ((2.00, 1.85, 2.85), (0.60, 1.55, 0.0)),  # so3lr-tauri-m
    (3, 256): ((2.00, 1.30, 3.55), (0.58, 0.95, 0.0)),  # so3lr-tauri-l
}


def ev_cap_thresholds(
    num_layers: int,
    num_features: int,
    *,
    layer_normalization_1: bool,
    layer_normalization_2: bool,
    use_rms_norm: bool,
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Return ``(pre_on, post_on)`` per-layer ev norm cap thresholds for this architecture.

    Active only for Tauri-style architectures (RMSNorm before exchange, no second norm)
    whose ``(num_layers, num_features)`` is in ``EV_CAP_THRESHOLDS``. Returns all zeros
    (disabled) for legacy SO3LR and unrecognized custom shapes.
    """
    if layer_normalization_1 and use_rms_norm and not layer_normalization_2:
        entry = EV_CAP_THRESHOLDS.get((int(num_layers), int(num_features)))
        if entry is not None:
            return entry
    zeros = (0.0,) * int(num_layers)
    return zeros, zeros


def soft_cap_ev_scale(s2: jnp.ndarray, r_on: float, width: float = EV_CAP_WIDTH) -> jnp.ndarray:
    """Radial scale factor ``f(sqrt(s2)) / sqrt(s2)`` for squared degree norms ``s2``.

    Identically 1.0 when ``r_on <= 0`` or ``s2 <= r_on^2``, C1-smooth across ``r_on``,
    and safe to differentiate at ``s2 = 0`` (the inner ``jnp.where`` shields ``sqrt``
    from zero so reverse-mode AD never forms ``0 * inf``).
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
    r_on: Optional[float],
    width: float = EV_CAP_WIDTH,
) -> jnp.ndarray:
    """SO(3)-equivariant per-degree L2 norm soft-cap on ``ev`` of shape ``(..., M)``."""
    if r_on is None or r_on <= 0.0:
        return ev
    repeats = tuple(2 * int(d) + 1 for d in degrees)
    m_tot = sum(repeats)
    ind = np.zeros((m_tot, len(degrees)), dtype=np.float64)
    off = 0
    for h, rep in enumerate(repeats):
        ind[off:off + rep, h] = 1.0
        off += rep
    s2 = (ev * ev) @ jnp.asarray(ind, dtype=ev.dtype)
    scale = soft_cap_ev_scale(s2, float(r_on), float(width))
    return ev * (scale @ jnp.asarray(ind.T, dtype=ev.dtype))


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
    # Optional per-degree L2 norm soft-cap on ev before and after ExchangeBlock.
    # Not exposed in __dict_repr__ on purpose: derived from architecture (like the
    # descriptor floor) so existing hyperparameters.json files stay unchanged.
    ev_cap_pre: Optional[float] = None
    ev_cap_post: Optional[float] = None
    ev_cap_width: float = EV_CAP_WIDTH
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
        if self.ev_cap_pre is not None and self.ev_cap_pre > 0.0:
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
        if self.ev_cap_post is not None and self.ev_cap_post > 0.0:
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
                                   'behave_like_identity_fn_at_init': self.behave_like_identity_fn_at_init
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


