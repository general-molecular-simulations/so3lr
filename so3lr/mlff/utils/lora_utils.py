"""Low-rank adaptation (LoRA) of the message-passing blocks: ``so3lr finetune --strategy lora``.

Every adapted matrix W is trained as ``W0 + scale * A @ B``: W0 is the pretrained matrix
and stays frozen, A (in, r) starts random and B (r, out) starts at zero, so a fine-tune
starts from exactly the pretrained model. ``scale = alpha / rank``.

What is adapted, and why. LoRA goes on the message-passing blocks (``layers_<n>``) only:
every Dense kernel there and the per-head attention matrices Wq1/Wk1/Wq2/Wk2/Wv1 (shape
(heads, in, out), adapted per head). The embeddings and the observables are not adapted:
the energy readout trains in full (it is small), and the charge, a0 and C6 heads stay
frozen. Freezing those heads does not keep the long-range terms by itself -- they read the
adapted features (see REMOVED_FINETUNING_STRATEGIES) -- so the recommended recipe adds
``training.long_range_anchor_weights``.

SO3krates needs no equivariant variant of LoRA (as MACE/NequIP-type models do): every
learnable matrix in a block acts on invariant inputs -- the scalar features, the radial
basis, per-degree contractions of the equivariant features -- and the equivariant features
are only ever scaled by invariant coefficients. Any change to these matrices keeps the
model exactly equivariant.

Checkpoints. Each checkpoint stores the MERGED weights as its ``params`` item, which is an
ordinary model that every reader (``so3lr eval``, MD, the ASE calculator, flash, a further
fine-tune) loads unchanged. The factors are a second item, ``lora``, read only when a
fine-tune restarts. Merging at load time instead would let any reader that skipped the
merge silently run the pretrained model: flax ignores the extra collection.
"""
import logging
import re
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from flax import traverse_util
from flax.core import unfreeze

logger = logging.getLogger("SO3LR")

# Top-level collection of the parameter tree that holds the factors during training.
LORA_COLLECTION = 'lora'
# Leaf names of the factors; also the selection keys that make them trainable.
LORA_FACTOR_KEYS = ('lora_a', 'lora_b')

DEFAULT_LORA_RANK = 8
LORA_CONFIG_KEYS = ('rank', 'alpha')

_BLOCK = re.compile(r'layers_\d+')
# The per-head query/key/value matrices of the attention block, shape (heads, in, out).
_ATTENTION_MATRICES = frozenset({'Wq1', 'Wk1', 'Wq2', 'Wk2', 'Wv1'})


def _flat(tree):
    return traverse_util.flatten_dict(unfreeze(tree))


def _in_block(path) -> bool:
    """A parameter of a message-passing block: ('params', 'layers_<n>', ...). Matched at
    that depth only: the charge/spin embedding has an MLP whose Dense layers are also
    named 'layers_0'/'layers_1'."""
    return len(path) > 2 and path[0] == 'params' and _BLOCK.fullmatch(path[1]) is not None


def lora_target_paths(params) -> List[Tuple[Tuple[str, ...], Tuple[int, ...]]]:
    """(path, shape) of every matrix LoRA adapts, in the parameter tree's order.

    Raises when a block holds a weight with two or more dimensions that is neither a
    Dense kernel nor an attention matrix: a new kind of weight must be classified
    (a per-element table, for example, should not be low-ranked across elements)
    rather than silently adapted or skipped.
    """
    targets = []
    for path, value in _flat(params).items():
        if not _in_block(path) or np.ndim(value) < 2:
            continue  # biases and normalisation scales stay frozen
        shape = tuple(np.shape(value))
        if (path[-1] == 'kernel' and len(shape) == 2) or (path[-1] in _ATTENTION_MATRICES and len(shape) == 3):
            targets.append((path, shape))
        else:
            raise ValueError(
                f'LoRA does not know how to adapt {"/".join(path)} with shape {shape}: only '
                f'Dense kernels and the attention matrices {sorted(_ATTENTION_MATRICES)} of the '
                f'message-passing blocks are classified.'
            )
    if not targets:
        raise ValueError('LoRA found no message-passing block (params/layers_<n>) to adapt.')
    return targets


def init_lora(params, rank: int, seed: int) -> Tuple[Dict, List[Tuple[Tuple[str, ...], Tuple[int, ...], int]]]:
    """``params`` with a ``lora`` collection added: per adapted matrix of shape (..., in, out)
    a factor A (..., in, r), normal with standard deviation 1/sqrt(in), and B (..., r, out)
    of zeros. r is ``rank`` capped at min(in, out), where a rank-r update is already a
    full one. Returns the new tree and (path, shape, r) for each adapted matrix."""
    if int(rank) < 1:
        raise ValueError(f'training.lora.rank must be a positive integer, got {rank!r}.')
    if LORA_COLLECTION in params:
        raise ValueError(
            f'The parameters already hold a {LORA_COLLECTION!r} collection; a fine-tuned model '
            'is loaded with its LoRA updates merged, so this is not a model directory.'
        )
    targets = lora_target_paths(params)
    flat = _flat(params)
    key = jax.random.PRNGKey(seed)
    factors, adapted = {}, []
    for path, shape in targets:
        *lead, n_in, n_out = shape
        r = min(int(rank), n_in, n_out)
        key, sub = jax.random.split(key)
        dtype = jnp.asarray(flat[path]).dtype
        factors[path[1:] + ('lora_a',)] = (
            jax.random.normal(sub, (*lead, n_in, r), dtype=dtype) / np.sqrt(n_in)
        )
        factors[path[1:] + ('lora_b',)] = jnp.zeros((*lead, r, n_out), dtype=dtype)
        adapted.append((path, shape, r))
    out = dict(unfreeze(params))
    out[LORA_COLLECTION] = traverse_util.unflatten_dict(factors)
    return out, adapted


def _factor_pairs(lora_tree):
    """{base path: (A, B)} of a ``lora`` collection."""
    flat = _flat(lora_tree)
    pairs = {}
    for path, a in flat.items():
        if path[-1] == 'lora_a':
            pairs[('params',) + path[:-1]] = (a, flat[path[:-1] + ('lora_b',)])
    return pairs


def merge_lora(params, scale: float):
    """The ordinary parameter tree: every adapted matrix replaced by W0 + scale * A @ B,
    and the ``lora`` collection dropped. Works inside jit (the training loss calls it on
    every step, so the gradient reaches A and B through the merge)."""
    if LORA_COLLECTION not in params:
        return params
    pairs = _factor_pairs(params[LORA_COLLECTION])
    flat = _flat({k: v for k, v in params.items() if k != LORA_COLLECTION})
    for path, (a, b) in pairs.items():
        flat[path] = flat[path] + scale * jnp.matmul(a, b)
    return traverse_util.unflatten_dict(flat)


def strip_lora(params):
    """``params`` without the ``lora`` collection (the frozen pretrained weights)."""
    return {k: v for k, v in params.items() if k != LORA_COLLECTION}


def with_merged_lora(obs_fn, scale: float):
    """``obs_fn(params, **inputs)`` evaluated with the LoRA updates merged into ``params``."""
    def merged_obs_fn(params, **inputs):
        return obs_fn(merge_lora(params, scale), **inputs)

    return merged_obs_fn


class LoraCheckpointing:
    """How ``fit`` saves and restores a LoRA fine-tune (see the module docstring).

    ``base_params`` is the starting tree with its ``lora`` collection: on a restart the
    adapted matrices are reset to their frozen pretrained values from it, every other
    parameter is taken from the checkpoint's merged ``params`` (where only the energy
    readout differs from the start), and the factors from its ``lora`` item.
    """
    item_names = ('params', LORA_COLLECTION)

    def __init__(self, base_params, scale: float):
        self.scale = float(scale)
        flat = _flat(base_params)
        self._frozen = {path: flat[path] for path in _factor_pairs(base_params[LORA_COLLECTION])}

    def items(self, params) -> Dict:
        return {'params': merge_lora(params, self.scale), LORA_COLLECTION: params[LORA_COLLECTION]}

    def restore(self, ckpt_mngr, step):
        restored = ckpt_mngr.restore(
            step,
            args=ocp.args.Composite(**{name: ocp.args.StandardRestore() for name in self.item_names}),
        )
        if restored.get(LORA_COLLECTION) is None:
            raise RuntimeError(
                f'Checkpoint step {step} has no {LORA_COLLECTION!r} item, so it was not written by a '
                '--strategy lora fine-tune; resume it with the strategy that wrote it, or use a new --workdir.'
            )
        flat = _flat(restored['params'])
        missing = [path for path in self._frozen if path not in flat]
        if missing:
            raise RuntimeError(f'Checkpoint step {step} lacks the adapted matrices {missing[:3]}.')
        flat.update(self._frozen)
        params = traverse_util.unflatten_dict(flat)
        params[LORA_COLLECTION] = unfreeze(restored[LORA_COLLECTION])
        if set(_factor_pairs(params[LORA_COLLECTION])) != set(self._frozen):
            raise RuntimeError(
                f'Checkpoint step {step} adapts other matrices than this run; it was written '
                'with another model or LoRA setting.'
            )
        return params
