"""The per-atom pieces of SO3LR the flash engine applies in atom tiles, written on plain
parameter dicts (the tree ``load_params`` returns). They match the corresponding
modules of ``so3lr.mlff``; the engine's kernels do the per-edge work."""
import jax
import jax.numpy as jnp


def functional_rms_norm(x, *, eps: float = 1.0e-6):
    return x * jax.lax.rsqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + jnp.asarray(eps, dtype=x.dtype))


def layer_norm(p, x, *, eps: float = 1.0e-6):
    """flax's nn.LayerNorm (scale and bias; its fast variance, mean(x^2) - mean(x)^2)."""
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.maximum(jnp.mean(jnp.square(x), axis=-1, keepdims=True) - jnp.square(mean), 0.0)
    return (x - mean) * (jax.lax.rsqrt(var + jnp.asarray(eps, dtype=x.dtype)) * p["scale"]) + p["bias"]


def degree_repeats(degrees):
    sizes = [2 * int(d) + 1 for d in degrees]
    return jnp.asarray(sizes), int(sum(sizes))


def l0_contraction(ev, degrees):
    out = []
    offset = 0
    for d in degrees:
        n = 2 * int(d) + 1
        block = ev[..., offset:offset + n]
        out.append(jnp.sum(block ** 2, axis=-1) / jnp.sqrt(jnp.asarray(float(n), dtype=ev.dtype)))
        offset += n
    return jnp.stack(out, axis=-1)


def linear(p, x, *, use_bias=True):
    y = x @ p["kernel"]
    if use_bias and ("bias" in p) and (p["bias"] is not None):
        y = y + p["bias"]
    return y


def mlp(p, names, x, *, use_bias=True, final_use_bias=True):
    """Dense layers with silu between them (none after the last)."""
    n = len(names)
    for i, name in enumerate(names):
        is_last = i == n - 1
        x = linear(p[name], x, use_bias=final_use_bias if is_last else use_bias)
        if not is_last:
            x = jax.nn.silu(x)
    return x


def scalar_equivariant_exchange(p, scalar_features, equivariant_features, *, degrees):
    repeats, total = degree_repeats(degrees)
    F = scalar_features.shape[-1]
    l0 = l0_contraction(equivariant_features, degrees)
    w = p["mlp_layer_2"]["kernel"]
    updates = scalar_features @ w[:F, :] + l0 @ w[F:, :]
    if "bias" in p["mlp_layer_2"] and p["mlp_layer_2"]["bias"] is not None:
        updates = updates + p["mlp_layer_2"]["bias"]
    scalar_update, equivariant_update = jnp.split(updates, [F], axis=-1)
    equivariant_update = jnp.repeat(equivariant_update, repeats=repeats, axis=-1, total_repeat_length=total)
    return scalar_update, equivariant_update * equivariant_features


def local_node_energy(p, x, atomic_numbers, *, head_index):
    # a bias on the final layer where the model has one (the legacy so3lr; loader.load_params)
    atomic_energy = mlp(p, ("energy_dense_regression", "energy_dense_final"), x)
    atomic_energy = atomic_energy * p["atomic_scales"][atomic_numbers] + p["energy_offset"][atomic_numbers]
    return atomic_energy[:, head_index]


def ratio_head(p, names, x, atomic_numbers):
    shift = p["Embed_0"]["embedding"][atomic_numbers].squeeze(axis=-1)
    return jnp.abs(mlp(p, names, x).squeeze(axis=-1) + shift)


def legacy_hirshfeld_head(p, x, atomic_numbers):
    """The legacy so3lr's Hirshfeld ratios: |shift(Z) + q(Z) . k(x) / sqrt(F/2)|."""
    k = mlp(p, ("hirshfeld_ratios_dense_regression", "hirshfeld_ratios_dense_final"), x)
    q = p["Embed_1"]["embedding"][atomic_numbers]
    shift = p["Embed_0"]["embedding"][atomic_numbers].squeeze(axis=-1)
    return jnp.abs(shift + (q * k / jnp.sqrt(k.shape[-1])).sum(axis=-1))
