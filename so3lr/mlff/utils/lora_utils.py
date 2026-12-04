"""Low-rank adaptation (LoRA) of the message-passing blocks: ``so3lr finetune --strategy lora``.

Every adapted matrix W is trained as ``W0 + scale * A @ B``: W0 is the pretrained matrix
and stays frozen, A (rows, r) starts random and B (r, cols) starts at zero, so a fine-tune
starts from exactly the pretrained model. ``scale = alpha / rank`` for every matrix, also
one whose r is capped below ``rank`` (see init_lora).

What is adapted, and why. LoRA goes on the message-passing blocks (``layers_<n>``) only:
every Dense kernel there (in, out) and the per-head attention matrices Wq1/Wk1/Wq2/Wk2/Wv1
(heads, out, in: the layer applies them as W @ x), adapted per head. The embeddings and the observables are not adapted:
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
import pathlib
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
# The per-head query/key/value matrices of the attention block, shape (heads, out, in).
_ATTENTION_MATRICES = frozenset({'Wq1', 'Wk1', 'Wq2', 'Wk2', 'Wv1'})


def _flat(tree):
    return traverse_util.flatten_dict(unfreeze(tree))


def parse_lora_settings(settings) -> Tuple[int, float]:
    """(rank, alpha) from the ``training.lora`` block, which may be unset. Defaults: rank 8,
    alpha 2 * rank. Refuses unknown keys and values that are not a positive integer rank
    and a positive alpha, rather than rounding them."""
    if settings is None:
        settings = {}
    if not hasattr(settings, 'keys'):
        raise ValueError(
            f'training.lora must be a mapping such as {{rank: 8, alpha: 16}}, got {settings!r}.')
    settings = dict(settings)
    unknown = sorted(set(settings) - set(LORA_CONFIG_KEYS))
    if unknown:
        raise ValueError(f'training.lora has unknown keys {unknown}; choose from {list(LORA_CONFIG_KEYS)}.')
    rank = settings.get('rank', None)
    rank = DEFAULT_LORA_RANK if rank is None else rank
    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)) or rank < 1:
        raise ValueError(f'training.lora.rank must be a positive integer, got {rank!r}.')
    # alpha = 2 * rank (scale 2): an Adam step then changes W roughly as much as a step of
    # full fine-tuning at the same learning rate, for the 128-256 wide SO3LR blocks.
    alpha = settings.get('alpha', None)
    alpha = 2.0 * rank if alpha is None else alpha
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.number)) or not alpha > 0:
        raise ValueError(f'training.lora.alpha must be a positive number, got {alpha!r}.')
    return int(rank), float(alpha)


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
    """``params`` with a ``lora`` collection added: per adapted matrix of shape
    (..., rows, cols) a factor A (..., rows, r), normal with standard deviation 1/sqrt(rows),
    and B (..., r, cols) of zeros. r is ``rank`` capped at min(rows, cols), where a rank-r
    update is already a full one; the merge still scales it by alpha / rank, so a capped
    matrix trains like the others. Returns the new tree and (path, shape, r) for each
    adapted matrix."""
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
        *lead, n_rows, n_cols = shape
        r = min(int(rank), n_rows, n_cols)
        key, sub = jax.random.split(key)
        dtype = jnp.asarray(flat[path]).dtype
        factors[path[1:] + ('lora_a',)] = (
            jax.random.normal(sub, (*lead, n_rows, r), dtype=dtype) / np.sqrt(n_rows)
        )
        factors[path[1:] + ('lora_b',)] = jnp.zeros((*lead, r, n_cols), dtype=dtype)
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


def _saved_items(ckpt_mngr, step):
    """The item names saved at ``step`` (the subdirectories of its step directory), or None
    when the step directory is not found under the names checkpoint_utils gives it."""
    root = pathlib.Path(str(ckpt_mngr.directory))
    for name in (f'ckpt_{step}', str(step)):
        if (root / name).is_dir():
            return {p.name for p in (root / name).iterdir() if p.is_dir()}
    return None


class LoraCheckpointing:
    """How ``fit`` saves and restores a LoRA fine-tune (see the module docstring).

    ``base_params`` is the starting tree with its ``lora`` collection: on a restart the
    adapted matrices are reset to their frozen pretrained values from it, every other
    parameter is taken from the checkpoint's merged ``params`` (where only the energy
    readout differs from the start), and the factors from its ``lora`` item. The restart is
    refused unless the factors have this run's shapes (rank) and W0 + scale * A @ B with this
    run's pretrained weights and scale gives back the saved merged weights, so a changed
    ``--model`` or ``training.lora`` cannot silently continue from another model.
    """
    item_names = ('params', LORA_COLLECTION)

    def __init__(self, base_params, scale: float):
        self.scale = float(scale)
        flat = _flat(base_params)
        pairs = _factor_pairs(base_params[LORA_COLLECTION])
        self._frozen = {path: flat[path] for path in pairs}
        self._shapes = {path: (np.shape(a), np.shape(b)) for path, (a, b) in pairs.items()}

    def items(self, params) -> Dict:
        return {'params': merge_lora(params, self.scale), LORA_COLLECTION: params[LORA_COLLECTION]}

    def restore(self, ckpt_mngr, step):
        not_lora = RuntimeError(
            f'Checkpoint step {step} has no {LORA_COLLECTION!r} item, so it was not written by a '
            '--strategy lora fine-tune; resume it with the strategy that wrote it, or use a new --workdir.'
        )
        saved = _saved_items(ckpt_mngr, step)
        if saved is not None and LORA_COLLECTION not in saved:
            raise not_lora
        restored = ckpt_mngr.restore(
            step,
            args=ocp.args.Composite(**{name: ocp.args.StandardRestore() for name in self.item_names}),
        )
        if restored.get(LORA_COLLECTION) is None:
            raise not_lora
        flat = _flat(restored['params'])
        missing = [path for path in self._frozen if path not in flat]
        if missing:
            raise RuntimeError(f'Checkpoint step {step} lacks the adapted matrices {missing[:3]}.')
        pairs = _factor_pairs(restored[LORA_COLLECTION])
        if set(pairs) != set(self._frozen):
            raise RuntimeError(
                f'Checkpoint step {step} adapts other matrices than this run; it was written '
                'with another model or LoRA setting.'
            )
        redo = 'Resume with the --model and training.lora settings that wrote it, or use a new --workdir.'
        for path, (a, b) in pairs.items():
            if (np.shape(a), np.shape(b)) != self._shapes[path]:
                raise RuntimeError(
                    f'Checkpoint step {step} holds rank-{np.shape(a)[-1]} factors on {"/".join(path)}, '
                    f'where this run uses rank {self._shapes[path][0][-1]} (training.lora.rank). {redo}'
                )
            # Recomputed in float64 on the host; the saved weights were merged in float32 on
            # the training device, possibly with reduced-precision matmuls, hence the tolerance.
            update = self.scale * np.matmul(np.asarray(a, np.float64), np.asarray(b, np.float64))
            saved_w = np.asarray(flat[path], np.float64)
            error = np.max(np.abs(np.asarray(self._frozen[path], np.float64) + update - saved_w))
            if error > 1e-2 * np.max(np.abs(update)) + 1e-5 * max(1.0, np.max(np.abs(saved_w))):
                raise RuntimeError(
                    f'Checkpoint step {step} does not match this run: its {"/".join(path)} is not '
                    f'W0 + {self.scale:g} * A @ B with this run\'s pretrained weights and LoRA scale '
                    f'(alpha / rank); max deviation {error:.3g}. {redo}'
                )
        flat.update(self._frozen)
        params = traverse_util.unflatten_dict(flat)
        params[LORA_COLLECTION] = unfreeze(restored[LORA_COLLECTION])
        return params
