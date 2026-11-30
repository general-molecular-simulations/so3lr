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
from so3lr.mlff.utils import lora_utils
from so3lr.mlff.utils.param_utils import count_trainable_params

MODELS_DIR = pathlib.Path(__file__).resolve().parent.parent / 'so3lr' / 'models'
TAURI_MODELS = sorted(p.name for p in MODELS_DIR.glob('so3lr-tauri-*') if (p / 'params.pkl').exists())
# --strategy lora is offered for the original so3lr model too.
ALL_MODELS = TAURI_MODELS + (['so3lr'] if (MODELS_DIR / 'so3lr' / 'params.pkl').exists() else [])
DATAFILE = pathlib.Path(__file__).resolve().parent / 'test_data' / 'ac.xyz'


@functools.lru_cache(maxsize=None)
def _load(model_name):
    with open(MODELS_DIR / model_name / 'params.pkl', 'rb') as fp:
        params = pickle.load(fp)
    with open(MODELS_DIR / model_name / 'hyperparameters.json') as fp:
        num_layers = json.load(fp)['model']['num_layers']
    return params, num_layers


def _flat(tree):
    return traverse_util.flatten_dict(tree)


def _random_factors(params, seed=1, size=0.05):
    """`params`' LoRA factors with B random as well, so the merge changes the model."""
    lora = _flat(params[lora_utils.LORA_COLLECTION])
    key = jax.random.PRNGKey(seed)
    for path in lora:
        if path[-1] == 'lora_b':
            key, sub = jax.random.split(key)
            lora[path] = size * jax.random.normal(sub, lora[path].shape, lora[path].dtype)
    return {**params, lora_utils.LORA_COLLECTION: traverse_util.unflatten_dict(lora)}


@pytest.mark.parametrize('model_name', ALL_MODELS)
def test_lora_adapts_exactly_the_message_passing_matrices(model_name):
    params, num_layers = _load(model_name)
    targets = lora_utils.lora_target_paths(params)
    blocks = {path[1] for path, _ in targets}
    assert blocks == {f'layers_{i}' for i in range(num_layers)}
    names = {path[-1] for path, _ in targets}
    assert 'kernel' in names and names <= {'kernel', 'Wq1', 'Wk1', 'Wq2', 'Wk2', 'Wv1'}
    if model_name in TAURI_MODELS:
        assert names == {'kernel', 'Wq1', 'Wk1', 'Wq2', 'Wk2', 'Wv1'}
    # The same number of matrices in every block, and nothing from the charge/spin
    # embedding, whose MLP layers are also called 'layers_0'/'layers_1'.
    per_block = [sum(p[1] == b for p, _ in targets) for b in sorted(blocks)]
    assert len(set(per_block)) == 1 and per_block[0] >= 10, per_block
    assert all(path[0] == 'params' and len(path) > 3 for path, _ in targets)


@pytest.mark.parametrize('model_name', ALL_MODELS)
def test_lora_starts_from_the_pretrained_model_bit_for_bit(model_name):
    params, _ = _load(model_name)
    with_lora, adapted = lora_utils.init_lora(params, rank=8, seed=0)
    assert all(r == min(8, *shape[-2:]) for _, shape, r in adapted)
    merged = lora_utils.merge_lora(with_lora, scale=2.0)
    assert lora_utils.LORA_COLLECTION not in merged
    flat, ref = _flat(merged), _flat(params)
    assert flat.keys() == ref.keys()
    for path in ref:
        np.testing.assert_array_equal(np.asarray(flat[path]), np.asarray(ref[path]), err_msg=str(path))


def test_merge_adds_the_scaled_low_rank_update_per_head():
    params, _ = _load(TAURI_MODELS[0])
    with_lora = _random_factors(lora_utils.init_lora(params, rank=4, seed=0)[0])
    merged = lora_utils.merge_lora(with_lora, scale=0.5)
    lora = _flat(with_lora[lora_utils.LORA_COLLECTION])
    path = ('params', 'layers_0', 'attention_block', 'Wq1')
    a, b = lora[path[1:] + ('lora_a',)], lora[path[1:] + ('lora_b',)]
    w0 = np.asarray(_flat(params)[path])
    expected = w0 + 0.5 * np.einsum('hir,hrj->hij', np.asarray(a), np.asarray(b))
    np.testing.assert_allclose(np.asarray(_flat(merged)[path]), expected, rtol=1e-6, atol=1e-7)
    # untouched: biases, the embeddings, every observable
    for p, v in _flat(params).items():
        if p[-1] == 'bias' or p[1].startswith(('observables', 'feature_embeddings', 'geometry_embeddings')):
            np.testing.assert_array_equal(np.asarray(_flat(merged)[p]), np.asarray(v), err_msg=str(p))


@pytest.mark.parametrize('model_name', TAURI_MODELS)
def test_the_lora_strategy_trains_the_factors_and_the_energy_readout(model_name):
    params, num_layers = _load(model_name)
    with_lora = lora_utils.init_lora(params, rank=8, seed=0)[0]
    trainable_keys, frozen_keys = resolve_finetuning_strategy(LORA_STRATEGY, num_layers)
    n_factors = sum(v.size for v in jax.tree_util.tree_leaves(with_lora[lora_utils.LORA_COLLECTION]))
    readout = count_trainable_params(params, trainable_keys=trainable_keys)
    assert 0 < readout < 0.1 * sum(v.size for v in jax.tree_util.tree_leaves(params))
    assert count_trainable_params(with_lora, trainable_keys=trainable_keys) == n_factors + readout
    # Of the pretrained weights only the per-atom energy readout trains: not the backbone,
    # not the charge (observables_0/electrostatic_energy), a0 or C6 heads.
    for path, value in _flat(params).items():
        trains = count_trainable_params(
            traverse_util.unflatten_dict({path: value}), trainable_keys=trainable_keys) > 0
        is_readout = path[1] == 'observables_0' and (
            path[2] in ('atomic_scales', 'energy_offset') or path[2].startswith('energy_dense'))
        assert trains == is_readout, path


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


def test_lora_checkpoint_saves_the_merged_model_and_restores_the_training_state(tmp_path):
    from so3lr.mlff.utils import checkpoint_utils

    params, _ = _load(TAURI_MODELS[0])
    start = lora_utils.init_lora(params, rank=4, seed=0)[0]
    checkpointing = lora_utils.LoraCheckpointing(start, scale=2.0)
    # a trained state: new factors and a changed energy readout
    trained = _random_factors(start)
    flat = _flat(trained)
    readout = ('params', 'observables_0', 'energy_offset')
    flat[readout] = flat[readout] + 0.1
    trained = traverse_util.unflatten_dict(flat)

    mngr = checkpoint_utils.make_checkpoint_manager(
        tmp_path / 'checkpoints', checkpoint_utils.make_training_checkpoint_options(),
        item_names=checkpointing.item_names)
    mngr.save(7, args=ocp.args.Composite(**{
        k: ocp.args.StandardSave(v) for k, v in checkpointing.items(trained).items()}), metrics={'loss': 1.0})
    mngr.wait_until_finished()

    # What every reader loads is the merged model ...
    deployed = checkpoint_utils.load_params_from_checkpoint(tmp_path / 'checkpoints')
    expected = lora_utils.merge_lora(trained, 2.0)
    assert lora_utils.LORA_COLLECTION not in deployed
    for path, value in _flat(expected).items():
        np.testing.assert_allclose(np.asarray(_flat(deployed)[path]), np.asarray(value), rtol=0, atol=0)
    # ... and a restart continues from the exact training state.
    restored = checkpointing.restore(mngr, 7)
    assert _flat(restored).keys() == _flat(trained).keys()
    for path, value in _flat(trained).items():
        np.testing.assert_array_equal(np.asarray(_flat(restored)[path]), np.asarray(value), err_msg=str(path))


def test_a_lora_restart_refuses_another_rank_scale_model_or_strategy(tmp_path):
    """A resumed run must continue from the model it saved: changing training.lora or
    --model between runs, or resuming a non-LoRA checkpoint, is refused."""
    from so3lr.mlff.utils import checkpoint_utils

    params, _ = _load(TAURI_MODELS[0])
    start = lora_utils.init_lora(params, rank=4, seed=0)[0]
    checkpointing = lora_utils.LoraCheckpointing(start, scale=2.0)
    mngr = checkpoint_utils.make_checkpoint_manager(
        tmp_path / 'lora', checkpoint_utils.make_training_checkpoint_options(),
        item_names=checkpointing.item_names)
    mngr.save(7, args=ocp.args.Composite(**{
        k: ocp.args.StandardSave(v) for k, v in checkpointing.items(_random_factors(start)).items()}),
        metrics={'loss': 1.0})
    mngr.wait_until_finished()

    rank8 = lora_utils.init_lora(params, rank=8, seed=0)[0]
    with pytest.raises(RuntimeError, match='holds rank-4 factors'):
        lora_utils.LoraCheckpointing(rank8, scale=2.0).restore(mngr, 7)
    with pytest.raises(RuntimeError, match='does not match this run'):
        lora_utils.LoraCheckpointing(start, scale=1.0).restore(mngr, 7)
    flat = _flat(params)
    path = ('params', 'layers_0', 'attention_block', 'Wq1')
    flat[path] = flat[path] + 0.1
    other_model = lora_utils.init_lora(traverse_util.unflatten_dict(flat), rank=4, seed=0)[0]
    with pytest.raises(RuntimeError, match='does not match this run'):
        lora_utils.LoraCheckpointing(other_model, scale=2.0).restore(mngr, 7)

    # A checkpoint written by another strategy holds the params item alone.
    full = checkpoint_utils.make_checkpoint_manager(
        tmp_path / 'full', checkpoint_utils.make_training_checkpoint_options())
    full.save(3, args=ocp.args.Composite(params=ocp.args.StandardSave(params)), metrics={'loss': 1.0})
    full.wait_until_finished()
    as_lora = checkpoint_utils.make_checkpoint_manager(
        tmp_path / 'full', checkpoint_utils.make_training_checkpoint_options(),
        item_names=checkpointing.item_names)
    with pytest.raises(RuntimeError, match='not written by a --strategy lora'):
        checkpointing.restore(as_lora, 3)


def _write_model(tmp_path, model_name, params):
    model_dir = tmp_path / 'model'
    model_dir.mkdir()
    shutil.copy(MODELS_DIR / model_name / 'hyperparameters.json', model_dir)
    with open(model_dir / 'params.pkl', 'wb') as fp:
        pickle.dump(jax.tree_util.tree_map(np.asarray, params), fp)
    return model_dir


def test_a_merged_lora_model_stays_equivariant(tmp_path, x64):
    """Every adapted matrix acts on invariant inputs, so any update keeps the energy
    invariant and the forces equivariant under rotations (no equivariant LoRA needed)."""
    from ase.io import read
    from scipy.spatial.transform import Rotation
    from so3lr import So3lrCalculator

    model_name = TAURI_MODELS[0]
    params, _ = _load(model_name)
    merged = lora_utils.merge_lora(_random_factors(lora_utils.init_lora(params, rank=8, seed=0)[0], size=0.2), 2.0)
    calc = So3lrCalculator(model=str(_write_model(tmp_path, model_name, merged)), dtype=np.float64)
    reference = So3lrCalculator(model=model_name, dtype=np.float64)

    atoms = read(DATAFILE, index=0)
    atoms.cell, atoms.pbc = None, False
    rotation = Rotation.random(random_state=3).as_matrix()
    rotated = atoms.copy()
    rotated.positions = atoms.positions @ rotation.T

    atoms.calc = calc
    e, f = atoms.get_potential_energy(), atoms.get_forces()
    rotated.calc = calc
    # float64 rounding only (the bounds of test_model_invariance.py); a broken symmetry
    # from these O(0.1) weight updates would be off by far more than meV.
    np.testing.assert_allclose(rotated.get_potential_energy(), e, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(rotated.get_forces(), f @ rotation.T, rtol=0, atol=1e-9)
    # and the update did change the model
    atoms.calc = reference
    assert abs(atoms.get_potential_energy() - e) > 1e-3
