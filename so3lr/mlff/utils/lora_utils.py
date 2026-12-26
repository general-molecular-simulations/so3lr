"""Low-rank adaptation (LoRA) of the message-passing blocks: ``so3lr finetune --strategy lora``.

Every adapted matrix W is trained as ``W0 + scale * A @ B`` with ``scale = alpha / rank``:
W0 is the pretrained matrix and stays frozen, A (rows, r) starts random and B (r, cols)
starts at zero, so a fine-tune starts from exactly the pretrained model.

What is adapted: every Dense kernel (in, out) of the blocks ``layers_<n>`` and, per head,
their attention matrices Wq1/Wk1/Wq2/Wk2/Wv1 (heads, out, in). Which other weights train is
set in so3lr/finetuning_strategies.py.

SO3krates needs no equivariant variant of LoRA (as MACE/NequIP-type models do): every
learnable matrix in a block acts on invariant inputs -- the scalar features, the radial
basis, per-degree contractions of the equivariant features -- and the equivariant features
are only ever scaled by invariant coefficients. Any change to these matrices keeps the
model exactly equivariant.

Checkpoints. The ``params`` item holds the MERGED weights, an ordinary model that every
reader (``so3lr eval``, MD, the ASE calculator, flash, a further fine-tune) loads unchanged.
The factors are a second item, ``lora``, read only when a fine-tune restarts. Merging at load
time instead would let any reader that skipped the merge silently run the pretrained model:
flax ignores the extra collection.
"""
import re
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from flax import traverse_util

# Top-level collection of the parameter tree that holds the factors during training; also
# the key that selects them for training in so3lr/finetuning_strategies.py.
LORA_COLLECTION = 'lora'

DEFAULT_LORA_RANK = 8
LORA_CONFIG_KEYS = ('rank', 'alpha')

_BLOCK = re.compile(r'layers_\d+')
# The per-head query/key/value matrices of the attention block, shape (heads, out, in).
_ATTENTION_MATRICES = frozenset({'Wq1', 'Wk1', 'Wq2', 'Wk2', 'Wv1'})


_flat = traverse_util.flatten_dict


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


def lora_target_paths(params) -> List[Tuple[str, ...]]:
    """The path of every matrix LoRA adapts, in the parameter tree's order.

    Raises when a block holds a weight with two or more dimensions that is neither a
    Dense kernel nor an attention matrix: a new kind of weight must be classified
    (a per-element table, for example, should not be low-ranked across elements)
    rather than silently adapted or skipped.
    """
    targets = []
    for path, value in _flat(params).items():
        ndim = np.ndim(value)
        if not _in_block(path) or ndim < 2:
            continue  # biases and normalisation scales stay frozen
        if not ((path[-1] == 'kernel' and ndim == 2) or (path[-1] in _ATTENTION_MATRICES and ndim == 3)):
            raise ValueError(
                f'LoRA does not know how to adapt {"/".join(path)} with shape {np.shape(value)}: only '
                f'Dense kernels and the attention matrices {sorted(_ATTENTION_MATRICES)} of the '
                f'message-passing blocks are classified.'
            )
        targets.append(path)
    if not targets:
        raise ValueError('LoRA found no message-passing block (params/layers_<n>) to adapt.')
    return targets


def init_lora(params, rank: int, seed: int) -> Dict:
    """``params`` with a ``lora`` collection added: per adapted matrix of shape
    (..., rows, cols) a factor A (..., rows, r), normal with standard deviation 1/sqrt(rows),
    and B (..., r, cols) of zeros. r is ``rank`` capped at min(rows, cols), where a rank-r
    update is already a full one; the merge still scales it by alpha / rank, so a capped
    matrix trains like the others."""
    if LORA_COLLECTION in params:
        raise ValueError(
            f'The parameters already hold a {LORA_COLLECTION!r} collection; a fine-tuned model '
            'is loaded with its LoRA updates merged, so this is not a model directory.'
        )
    flat = _flat(params)
    key = jax.random.PRNGKey(seed)
    factors = {}
    for path in lora_target_paths(params):
        *lead, n_rows, n_cols = np.shape(flat[path])
        r = min(rank, n_rows, n_cols)
        dtype = jnp.asarray(flat[path]).dtype
        key, sub = jax.random.split(key)
        # float(): a numpy float64 scalar would make A, and with it the merged matrix, float64
        # when x64 is on, as it is in every run with PySAGES installed.
        factors[path[1:] + ('lora_a',)] = (
            jax.random.normal(sub, (*lead, n_rows, r), dtype=dtype) / float(np.sqrt(n_rows))
        )
        factors[path[1:] + ('lora_b',)] = jnp.zeros((*lead, r, n_cols), dtype=dtype)
    return {**params, LORA_COLLECTION: traverse_util.unflatten_dict(factors)}


def _factor_pairs(lora_tree):
    """{path of the adapted matrix: (A, B)} of a ``lora`` collection."""
    flat = _flat(lora_tree)
    return {('params',) + path[:-1]: (a, flat[path[:-1] + ('lora_b',)])
            for path, a in flat.items() if path[-1] == 'lora_a'}


def strip_lora(params):
    """``params`` without the ``lora`` collection (the frozen pretrained weights)."""
    return {k: v for k, v in params.items() if k != LORA_COLLECTION}


def merge_lora(params, scale: float):
    """The ordinary parameter tree: every adapted matrix replaced by W0 + scale * A @ B,
    and the ``lora`` collection dropped. Works inside jit (the training loss calls it on
    every step, so the gradient reaches A and B through the merge)."""
    flat = _flat(strip_lora(params))
    for path, (a, b) in _factor_pairs(params[LORA_COLLECTION]).items():
        flat[path] = flat[path] + scale * jnp.matmul(a, b)
    return traverse_util.unflatten_dict(flat)


def with_merged_lora(obs_fn, scale: float):
    """``obs_fn(params, **inputs)`` evaluated with the LoRA updates merged into ``params``."""
    def merged_obs_fn(params, **inputs):
        return obs_fn(merge_lora(params, scale), **inputs)

    return merged_obs_fn


class LoraCheckpointing:
    """How ``fit`` saves and restores a LoRA fine-tune (see the module docstring).

    ``base_params`` is the starting tree with its ``lora`` collection. A restart takes the
    adapted matrices W0 from it, the factors from the checkpoint's ``lora`` item and every
    other parameter from its merged ``params``. It is refused unless the factors have this
    run's shapes and W0 + scale * A @ B gives back the saved merged weights, so a changed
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
        def refuse(reason):
            raise RuntimeError(
                f'Checkpoint step {step} {reason}. Resume with the --strategy, --model and '
                'training.lora settings that wrote it, or use a new --workdir.'
            )

        if ckpt_mngr.item_metadata(step).get(LORA_COLLECTION) is None:
            refuse(f'has no {LORA_COLLECTION!r} item: it was not written by a --strategy lora fine-tune')
        restored = ckpt_mngr.restore(
            step,
            args=ocp.args.Composite(**{name: ocp.args.StandardRestore() for name in self.item_names}),
        )
        flat = _flat(restored['params'])
        pairs = _factor_pairs(restored[LORA_COLLECTION])
        if pairs.keys() != self._frozen.keys():
            refuse('adapts other matrices than this run')
        for path, (a, b) in pairs.items():
            shapes = (np.shape(a), np.shape(b))
            if shapes != self._shapes[path]:
                refuse(f'holds factors of shapes {shapes} on {"/".join(path)}, where this run has '
                       f'{self._shapes[path]} (another training.lora.rank or model)')
            # Recomputed in float64 on the host; the saved weights were merged in float32 on
            # the training device, possibly with reduced-precision matmuls, hence the tolerance.
            update = self.scale * np.matmul(np.asarray(a, np.float64), np.asarray(b, np.float64))
            saved = np.asarray(flat[path], np.float64)
            error = np.max(np.abs(np.asarray(self._frozen[path], np.float64) + update - saved))
            if error > 1e-2 * np.max(np.abs(update)) + 1e-5 * max(1.0, np.max(np.abs(saved))):
                refuse(f'does not match this run: its {"/".join(path)} is not W0 + {self.scale:g} * A @ B '
                       f'with this run\'s pretrained weights and LoRA scale (alpha / rank); max '
                       f'deviation {error:.3g}')
        params = traverse_util.unflatten_dict({**flat, **self._frozen})
        params[LORA_COLLECTION] = restored[LORA_COLLECTION]
        return params
