"""LoRA fine-tuning (`--strategy lora`, so3lr/mlff/utils/lora_utils.py) on the bundled checkpoints.

The CLI run (training, restart, a second fine-tune) is in test_cli_finetune.py; these check
the pieces without a training run: what is adapted, that the start is exact, that a merged
model is still equivariant, and that a checkpoint restores the exact training state.
"""
import functools
import json
import pathlib
import pickle
import shutil

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import pytest
from flax import traverse_util

from so3lr.finetuning_strategies import LORA_STRATEGY, resolve_finetuning_strategy
from so3lr.mlff.utils import checkpoint_utils, lora_utils
from so3lr.mlff.utils.param_utils import count_trainable_params

MODELS_DIR = pathlib.Path(__file__).resolve().parent.parent / 'so3lr' / 'models'
# The Tauri models and the original `so3lr`: --strategy lora is offered for all of them.
MODELS = sorted(p.parent.name for p in MODELS_DIR.glob('*/params.pkl'))
MODEL = 'so3lr-tauri-s-2606'  # for the tests that need just one
DATAFILE = pathlib.Path(__file__).resolve().parent / 'test_data' / 'ac.xyz'


@functools.lru_cache(maxsize=None)
def _load(model_name):
    with open(MODELS_DIR / model_name / 'params.pkl', 'rb') as fp:
        params = pickle.load(fp)
    with open(MODELS_DIR / model_name / 'hyperparameters.json') as fp:
        num_layers = json.load(fp)['model']['num_layers']
    return params, num_layers


_flat = traverse_util.flatten_dict


def _assert_same_weights(tree, reference):
    flat, ref = _flat(tree), _flat(reference)
    assert flat.keys() == ref.keys()
    for path, value in ref.items():
        np.testing.assert_array_equal(np.asarray(flat[path]), np.asarray(value), err_msg=str(path))


def _random_factors(params, seed=1, size=0.05):
    """`params` with its LoRA B factors random as well, so the merge changes the model."""
    lora = _flat(params[lora_utils.LORA_COLLECTION])
    key = jax.random.PRNGKey(seed)
    for path in lora:
        if path[-1] == 'lora_b':
            key, sub = jax.random.split(key)
            lora[path] = size * jax.random.normal(sub, lora[path].shape, lora[path].dtype)
    return {**params, lora_utils.LORA_COLLECTION: traverse_util.unflatten_dict(lora)}


@pytest.mark.parametrize('model_name', MODELS)
def test_lora_adapts_exactly_the_message_passing_matrices(model_name):
    params, num_layers = _load(model_name)
    targets = lora_utils.lora_target_paths(params)
    # Nothing from the charge/spin embedding, whose MLP layers are also called
    # 'layers_0'/'layers_1', and the same matrices in every block.
    assert all(path[0] == 'params' for path in targets)
    per_block = {}
    for path in targets:
        per_block.setdefault(path[1], set()).add(path[2:])
    assert per_block.keys() == {f'layers_{i}' for i in range(num_layers)}
    assert all(matrices == per_block['layers_0'] for matrices in per_block.values())
    assert {path[-1] for path in targets} == {'kernel', 'Wq1', 'Wk1', 'Wq2', 'Wk2', 'Wv1'}


@pytest.mark.parametrize('model_name', MODELS)
def test_lora_starts_from_the_pretrained_model_bit_for_bit(model_name):
    params, _ = _load(model_name)
    with_lora = lora_utils.init_lora(params, rank=8, seed=0)
    lora = _flat(with_lora[lora_utils.LORA_COLLECTION])
    for path in lora_utils.lora_target_paths(params):  # the rank is capped by the matrix
        rows, cols = _flat(params)[path].shape[-2:]
        assert lora[path[1:] + ('lora_a',)].shape[-1] == min(8, rows, cols)
    _assert_same_weights(lora_utils.merge_lora(with_lora, scale=2.0), params)


def test_merge_adds_the_scaled_low_rank_update_per_head():
    params, _ = _load(MODEL)
    with_lora = _random_factors(lora_utils.init_lora(params, rank=4, seed=0))
    merged = _flat(lora_utils.merge_lora(with_lora, scale=0.5))
    lora = _flat(with_lora[lora_utils.LORA_COLLECTION])
    path = ('params', 'layers_0', 'attention_block', 'Wq1')
    a, b = lora[path[1:] + ('lora_a',)], lora[path[1:] + ('lora_b',)]
    w0 = np.asarray(_flat(params)[path])
    expected = w0 + 0.5 * np.einsum('hir,hrj->hij', np.asarray(a), np.asarray(b))
    np.testing.assert_allclose(np.asarray(merged[path]), expected, rtol=1e-6, atol=1e-7)
    # everything LoRA does not adapt is untouched: biases, the embeddings, every observable
    adapted = set(lora_utils.lora_target_paths(params))
    for p, v in _flat(params).items():
        if p not in adapted:
            np.testing.assert_array_equal(np.asarray(merged[p]), np.asarray(v), err_msg=str(p))


@pytest.mark.parametrize('model_name', MODELS)
def test_the_lora_strategy_trains_the_factors_and_the_energy_readout(model_name):
    params, num_layers = _load(model_name)
    with_lora = lora_utils.init_lora(params, rank=8, seed=0)
    trainable_keys, _ = resolve_finetuning_strategy(LORA_STRATEGY, num_layers)
    # Of the pretrained weights only the per-atom energy readout trains: not the backbone,
    # not the charge (observables_0/electrostatic_energy), a0 or C6 heads.
    for path, value in _flat(with_lora).items():
        trains = count_trainable_params(
            traverse_util.unflatten_dict({path: value}), trainable_keys=trainable_keys) > 0
        is_readout = path[1] == 'observables_0' and (
            path[2] in ('atomic_scales', 'energy_offset') or path[2].startswith('energy_dense'))
        assert trains == (path[0] == lora_utils.LORA_COLLECTION or is_readout), path


def test_lora_settings_default_and_refuse_bad_values():
    assert lora_utils.parse_lora_settings(None) == (8, 16.0)
    assert lora_utils.parse_lora_settings({'rank': 4}) == (4, 8.0)
    assert lora_utils.parse_lora_settings({'rank': 16, 'alpha': 8}) == (16, 8.0)
    for bad, match in [(8, 'must be a mapping'), ({'rnak': 4}, "unknown keys \\['rnak'\\]"),
                       ({'rank': 2.5}, 'rank must be a positive integer'),
                       ({'rank': True}, 'rank must be a positive integer'),
                       ({'rank': 0}, 'rank must be a positive integer'),
                       ({'alpha': 0}, 'alpha must be a positive number'),
                       ({'alpha': '16'}, 'alpha must be a positive number')]:
        with pytest.raises(ValueError, match=match):
            lora_utils.parse_lora_settings(bad)


def test_lora_refuses_a_weight_it_does_not_classify():
    params = {'params': {'layers_0': {'element_table': jnp.ones((119, 8)), 'mlp': {'kernel': jnp.ones((8, 8))}}}}
    with pytest.raises(ValueError, match='element_table'):
        lora_utils.lora_target_paths(params)


def _manager(ckpt_dir, item_names):
    return checkpoint_utils.make_checkpoint_manager(
        ckpt_dir, checkpoint_utils.make_training_checkpoint_options(), item_names=item_names)


def _save(ckpt_dir, step, items):
    """A manager on `ckpt_dir` that has saved `items` at `step`, as fit() does."""
    mngr = _manager(ckpt_dir, tuple(items))
    mngr.save(step, args=ocp.args.Composite(**{k: ocp.args.StandardSave(v) for k, v in items.items()}),
              metrics={'loss': 1.0})
    mngr.wait_until_finished()
    return mngr


def test_lora_checkpoint_saves_the_merged_model_and_restores_the_training_state(tmp_path):
    params, _ = _load(MODEL)
    start = lora_utils.init_lora(params, rank=4, seed=0)
    checkpointing = lora_utils.LoraCheckpointing(start, scale=2.0)
    # a trained state: new factors and a changed energy readout
    flat = _flat(_random_factors(start))
    readout = ('params', 'observables_0', 'energy_offset')
    flat[readout] = flat[readout] + 0.1
    trained = traverse_util.unflatten_dict(flat)
    mngr = _save(tmp_path / 'checkpoints', 7, checkpointing.items(trained))

    # What every reader loads is the merged model ...
    _assert_same_weights(checkpoint_utils.load_params_from_checkpoint(tmp_path / 'checkpoints'),
                         lora_utils.merge_lora(trained, 2.0))
    # ... and a restart continues from the exact training state.
    _assert_same_weights(checkpointing.restore(mngr, 7), trained)


def test_a_lora_restart_refuses_another_rank_scale_model_or_strategy(tmp_path):
    """A resumed run must continue from the model it saved: changing training.lora or
    --model between runs, or resuming a non-LoRA checkpoint, is refused."""
    params, _ = _load(MODEL)
    start = lora_utils.init_lora(params, rank=4, seed=0)
    checkpointing = lora_utils.LoraCheckpointing(start, scale=2.0)
    mngr = _save(tmp_path / 'lora', 7, checkpointing.items(_random_factors(start)))

    rank8 = lora_utils.init_lora(params, rank=8, seed=0)
    with pytest.raises(RuntimeError, match='another training.lora.rank or model'):
        lora_utils.LoraCheckpointing(rank8, scale=2.0).restore(mngr, 7)
    with pytest.raises(RuntimeError, match='does not match this run'):
        lora_utils.LoraCheckpointing(start, scale=1.0).restore(mngr, 7)
    flat = _flat(params)
    path = ('params', 'layers_0', 'attention_block', 'Wq1')
    flat[path] = flat[path] + 0.1
    other_model = lora_utils.init_lora(traverse_util.unflatten_dict(flat), rank=4, seed=0)
    with pytest.raises(RuntimeError, match='does not match this run'):
        lora_utils.LoraCheckpointing(other_model, scale=2.0).restore(mngr, 7)

    # A checkpoint written by another strategy holds the params item alone.
    _save(tmp_path / 'full', 3, {'params': params})
    with pytest.raises(RuntimeError, match='not written by a --strategy lora'):
        checkpointing.restore(_manager(tmp_path / 'full', checkpointing.item_names), 3)


def test_a_merged_lora_model_stays_equivariant(tmp_path, x64):
    """Every adapted matrix acts on invariant inputs, so any update keeps the energy
    invariant and the forces equivariant under rotations (no equivariant LoRA needed)."""
    from ase.io import read
    from scipy.spatial.transform import Rotation
    from so3lr import So3lrCalculator

    params, _ = _load(MODEL)
    merged = lora_utils.merge_lora(_random_factors(lora_utils.init_lora(params, rank=8, seed=0), size=0.2), 2.0)
    shutil.copy(MODELS_DIR / MODEL / 'hyperparameters.json', tmp_path)
    with open(tmp_path / 'params.pkl', 'wb') as fp:
        pickle.dump(jax.tree_util.tree_map(np.asarray, merged), fp)

    atoms = read(DATAFILE, index=0)
    atoms.cell, atoms.pbc = None, False
    rotation = Rotation.random(random_state=3).as_matrix()
    rotated = atoms.copy()
    rotated.positions = atoms.positions @ rotation.T

    atoms.calc = rotated.calc = So3lrCalculator(model=str(tmp_path), dtype=np.float64)
    e, f = atoms.get_potential_energy(), atoms.get_forces()
    # float64 rounding only (the bounds of test_model_invariance.py); a broken symmetry
    # from these O(0.1) weight updates would be off by far more than meV.
    np.testing.assert_allclose(rotated.get_potential_energy(), e, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(rotated.get_forces(), f @ rotation.T, rtol=0, atol=1e-9)
    # and the update did change the model
    atoms.calc = So3lrCalculator(model=MODEL, dtype=np.float64)
    assert abs(atoms.get_potential_energy() - e) > 1e-3


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_lora_keeps_the_dtype_of_the_model_with_x64_on(dtype, x64):
    """x64 is on in `so3lr finetune` whenever PySAGES is installed; the factors of a float32
    model, and so the weights it saved, then came out float64."""
    params = jax.tree_util.tree_map(lambda v: np.asarray(v, dtype), _load(MODEL)[0])
    with_lora = lora_utils.init_lora(params, rank=8, seed=0)
    merged = lora_utils.merge_lora(with_lora, scale=2.0)
    for tree in (with_lora[lora_utils.LORA_COLLECTION], merged):
        assert {v.dtype for v in jax.tree_util.tree_leaves(tree)} == {np.dtype(dtype)}
