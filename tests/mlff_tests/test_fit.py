import copy
import logging
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import jraph
import numpy as np
import optax
import pytest
from ase import units

from so3lr.mlff import jraph_utils, training_utils
from so3lr.mlff.data import NpzDataLoaderSparse, transformations
from so3lr.mlff.utils import checkpoint_utils
from so3lr.mlff.nn import SO3kratesSparse
from so3lr.mlff.nn.stacknet.observable_function_sparse import get_energy_and_force_fn_sparse


TEST_DIR = Path(__file__).parent


# 4 training + 2 validation frames for the single real-model smoke test.
SMOKE_NUM_FRAMES = 6


@pytest.fixture(scope='module')
def ethanol_frames():
    """6 random ethanol frames, shuffled, as stored (kcal/mol, no shifts)."""
    loader = NpzDataLoaderSparse(input_file=TEST_DIR / 'test_data/ethanol.npz')
    pick_idx = np.random.RandomState(0).permutation(loader.cardinality())[:SMOKE_NUM_FRAMES]
    frames, _ = loader.load(cutoff=5., pick_idx=pick_idx)
    np.random.RandomState(0).shuffle(frames)
    return frames


def _ethanol(frames, num_train=4, num_valid=2):
    """(training, validation) in eV/Angstrom with per-atom energy shifts removed.

    Works on a deep copy: unit_conversion and subtract_atomic_energy_shifts
    rewrite the graphs in place, and the module fixture shares them."""
    all_data = copy.deepcopy(frames)
    energy_unit = units.kcal / units.mol
    energy_mean = transformations.calculate_energy_mean(all_data[:num_train]) * energy_unit
    num_nodes = transformations.calculate_average_number_of_nodes(all_data[:num_train])
    shifts = {a: energy_mean / num_nodes for a in range(119)}

    def prep(frames):
        return list(transformations.subtract_atomic_energy_shifts(
            transformations.unit_conversion(frames, energy_unit=energy_unit, length_unit=units.Angstrom,
                                            dipole_vec_unit=units.Debye),
            atomic_energy_shifts=shifts))

    return prep(all_data[:num_train]), prep(all_data[num_train:num_train + num_valid])


def _so3krates():
    return SO3kratesSparse(
        cutoff=5., num_layers=1, num_features=8, num_features_head=4, num_heads=2,
        degrees=[1], message_normalization='avg_num_neighbors', avg_num_neighbors=8.)


def _loss(model, energy=0.001, forces=0.999):
    return training_utils.make_loss_fn(
        get_energy_and_force_fn_sparse(model), weights={'energy': energy, 'forces': forces})


# Two ethanol frames per batch.
_BATCH_LIMITS = dict(batch_max_num_nodes=9 + 9 + 1, batch_max_num_edges=72 + 72 + 1,
                     batch_max_num_graphs=3, batch_max_num_pairs=100)


def test_fit_so3krates_smoke(tmp_path, ethanol_frames):
    """Real SO3kratesSparse + get_energy_and_force_fn_sparse smoke test through fit()."""
    model = _so3krates()
    training_data, validation_data = _ethanol(ethanol_frames, num_train=4, num_valid=2)
    ckpt_dir = tmp_path / 'checkpoints'
    training_utils.fit(
        model=model,
        optimizer=optax.adam(learning_rate=1e-3),
        loss_fn=_loss(model),
        graph_to_batch_fn=jraph_utils.graph_to_batch_fn,
        **_BATCH_LIMITS,
        training_data=training_data,
        validation_data=validation_data,
        num_epochs=1,
        ckpt_dir=ckpt_dir,
        eval_every_num_steps=2,
        allow_restart=False,
        use_wandb=False,
    )
    manager = checkpoint_utils.make_checkpoint_manager(ckpt_dir)
    steps = sorted(manager.all_steps())
    manager.close()
    assert steps == [2]
    params = checkpoint_utils.load_params_from_checkpoint(ckpt_dir)
    assert all(np.all(np.isfinite(np.asarray(x))) for x in jax.tree_util.tree_leaves(params))


# ---------------------------------------------------------------------------
# Fast 1-parameter Flax model for training-loop orchestration tests.
# Exercises the real fit() / fit_from_iterator(), optax, EMA, plateau LR,
# early stopping, two-stage loss swapping, and Orbax checkpointing without
# compiling a full equivariant network on every test.
# ---------------------------------------------------------------------------

class _ScalarModel(nn.Module):
    """One-parameter Flax module predicting a scalar per graph."""

    @nn.compact
    def __call__(self, batch):
        w = self.param('w', nn.initializers.zeros, ())
        return w * batch['graph_mask'].astype(jnp.float32)


_TOY_BATCH_LIMITS = dict(
    batch_max_num_nodes=3,
    batch_max_num_edges=1,
    batch_max_num_graphs=3,
    batch_max_num_pairs=0,
)


def _toy_frames(n_frames, target=1.0):
    """Minimal 1-node jraph graphs + empty long-range dicts (2 graphs per batch)."""
    frames = []
    for _ in range(n_frames):
        graph = jraph.GraphsTuple(
            nodes={
                'positions': np.zeros((1, 3), dtype=np.float32),
                'atomic_numbers': np.array([1], dtype=np.int32),
            },
            edges={},
            receivers=np.zeros((0,), dtype=np.int32),
            senders=np.zeros((0,), dtype=np.int32),
            globals={'energy': np.array([target], dtype=np.float32)},
            n_node=np.array([1], dtype=np.int32),
            n_edge=np.array([0], dtype=np.int32),
        )
        lr = {
            'idx_i_lr': np.zeros((0,), dtype=np.int32),
            'idx_j_lr': np.zeros((0,), dtype=np.int32),
            'n_pairs': np.array([0], dtype=np.int32),
        }
        frames.append((graph, lr))
    return frames


def _toy_graph_to_batch(graph_batch, lr_batch):
    graph_mask = jraph.get_graph_padding_mask(graph_batch)
    return {
        'num_of_non_padded_graphs': int(np.sum(graph_mask)),
        'graph_mask': graph_mask,
        'energy': graph_batch.globals['energy'],
    }


def _toy_loss(model, target_offset=0.0):
    def loss_fn(params, batch):
        pred = model.apply(params, batch)
        target = batch['energy'] + target_offset
        mask = batch['graph_mask'].astype(jnp.float32)
        mse = jnp.sum(mask * jnp.square(pred - target)) / jnp.maximum(jnp.sum(mask), 1.0)
        return mse, {'loss': mse}

    return loss_fn


def _fit_toy(ckpt_dir, model, loss_fn, num_train=10, num_valid=2, **kwargs):
    """Run fit() on synthetic 1-node frames with 2 frames per batch."""
    kwargs = {'optimizer': optax.sgd(learning_rate=0.1), 'num_epochs': 2,
              'eval_every_num_steps': 2, **kwargs}
    training_utils.fit(
        model=model,
        loss_fn=loss_fn,
        graph_to_batch_fn=_toy_graph_to_batch,
        **_TOY_BATCH_LIMITS,
        training_data=_toy_frames(num_train),
        validation_data=_toy_frames(num_valid),
        ckpt_dir=ckpt_dir,
        allow_restart=False,
        use_wandb=False,
        **kwargs,
    )


def _saved_w(ckpt_dir, step=None):
    return float(checkpoint_utils.load_params_from_checkpoint(ckpt_dir, step=step)['params']['w'])


def _ckpt_steps(ckpt_dir):
    manager = checkpoint_utils.make_checkpoint_manager(ckpt_dir)
    steps = sorted(manager.all_steps())
    manager.close()
    return steps


def test_fit_with_ema(tmp_path):
    """EMA maintains a smoothed shadow copy that actually updates and is saved."""
    model = _ScalarModel()
    loss_fn = _toy_loss(model)
    decay = 0.5
    ema_dir = tmp_path / 'ema_ckpt'
    raw_dir = tmp_path / 'raw_ckpt'

    _fit_toy(ema_dir, model, loss_fn, num_train=8, num_epochs=1,
             eval_every_num_steps=2, use_ema=True, ema_decay=decay)
    _fit_toy(raw_dir, model, loss_fn, num_train=8, num_epochs=1,
             eval_every_num_steps=2, use_ema=False)

    assert _ckpt_steps(ema_dir) == [2, 4]
    ema_w = _saved_w(ema_dir, step=4)
    raw_w = _saved_w(raw_dir, step=4)

    # Analytic 4-step SGD (lr=0.1, grad=2*(w-1)) and EMA (decay=0.5) from w=0:
    w, ema = 0.0, 0.0
    for _ in range(4):
        w = w - 0.1 * 2.0 * (w - 1.0)
        ema = decay * ema + (1.0 - decay) * w

    assert raw_w == pytest.approx(w, abs=1e-5)
    assert ema_w == pytest.approx(ema, abs=1e-5)
    assert 0.0 < ema_w < raw_w


def test_fit_saves_the_final_weights(tmp_path):
    """fit() validates and saves the last step even when it is not a multiple of
    eval_every_num_steps: a run shorter than that used to write no checkpoint."""
    model = _ScalarModel()
    ckpt_dir = tmp_path / 'checkpoints'
    _fit_toy(ckpt_dir, model, _toy_loss(model), num_train=6, num_epochs=1,
             eval_every_num_steps=10_000)
    assert _ckpt_steps(ckpt_dir) == [3]
    assert _saved_w(ckpt_dir, step=3) > 0.0


class _Epochs:
    """The next_epoch() interface fit_from_iterator reads, batching in-memory
    frames with _TOY_BATCH_LIMITS."""

    def __init__(self, frames):
        self.frames = frames

    def next_epoch(self, split, mode, epoch_index=None):
        return jraph_utils.dynamically_batch_with_lr(
            iter(self.frames), n_node=_TOY_BATCH_LIMITS['batch_max_num_nodes'],
            n_edge=_TOY_BATCH_LIMITS['batch_max_num_edges'],
            n_graph=_TOY_BATCH_LIMITS['batch_max_num_graphs'],
            n_pairs=_TOY_BATCH_LIMITS['batch_max_num_pairs'])


def test_fit_from_iterator_saves_the_final_weights(tmp_path):
    """fit_from_iterator() (the TFDS path) also validates and saves the last
    step, with the training state a resume needs. 15 frames make 8 steps per
    epoch, so evaluating every 5 steps used to leave the last checkpoint at
    step 5. The resume from that final save is checked against uninterrupted
    training in test_tfds_pipeline_logic.py."""
    model = _ScalarModel()
    loss_fn = _toy_loss(model)
    training = _toy_frames(15)
    validation = _toy_frames(2)
    ckpt_dir = tmp_path / 'checkpoints'
    training_utils.fit_from_iterator(
        model=model, optimizer=optax.adam(learning_rate=1e-2), loss_fn=loss_fn,
        val_fn=loss_fn, graph_to_batch_fn=_toy_graph_to_batch,
        training_iterator=_Epochs(training), validation_iterator=_Epochs(validation),
        **_TOY_BATCH_LIMITS, num_epochs=1, ckpt_dir=ckpt_dir,
        ckpt_manager_options={'max_to_keep': 10}, eval_every_num_steps=5, use_wandb=False)

    manager = checkpoint_utils.make_training_checkpoint_manager(ckpt_dir)
    assert list(manager.all_steps()) == [5, 8]
    state = training_utils._restore_tfds_training_state(
        manager, step=8, optimizer=optax.adam(learning_rate=1e-2))
    manager.close()
    assert (state['checkpoint_step'], state['epoch'], state['batches_consumed'],
            state['processed_graphs']) == (8, 0, 8, 15)


def test_fit_early_stopping(tmp_path, caplog):
    """Early stopping halts training and logs once the validation loss stalls.

    The first evaluation (step 2) always improves on the initial best of inf.
    With an enormous min_delta no later one can, so the evaluations at steps 4
    and 6 exhaust ``patience=2`` and training stops at step 6, inside the 20
    steps the two epochs provide.
    """
    model = _ScalarModel()
    ckpt_dir = tmp_path / 'checkpoints'
    with caplog.at_level(logging.INFO, logger="SO3LR"):
        _fit_toy(ckpt_dir, model, _toy_loss(model), num_train=20, num_epochs=2,
                 eval_every_num_steps=2,
                 early_stopping_patience=2, early_stopping_min_delta=1e9)
    stops = [r.getMessage() for r in caplog.records if 'Early stopping at step' in r.getMessage()]
    # Exactly once: a loop that logged the stop but kept training would log it again.
    assert len(stops) == 1 and 'Early stopping at step 6' in stops[0], stops
    assert max(_ckpt_steps(ckpt_dir)) == 6


def test_make_optimizer_plateau_knob():
    """``make_optimizer(reduce_lr_on_plateau=True)`` exposes a settable
    ``plateau_lr_scale`` hyperparameter; the default optimizer does not."""
    import optax.tree_utils as otu

    opt_plain = training_utils.make_optimizer(learning_rate=1e-3)
    opt_plateau = training_utils.make_optimizer(
        learning_rate=1e-3, reduce_lr_on_plateau=True)

    params = {'w': jax.numpy.ones((4,))}
    assert otu.tree_get(opt_plain.init(params), 'plateau_lr_scale') is None

    st = opt_plateau.init(params)
    assert otu.tree_get(st, 'plateau_lr_scale') == 1.0
    st = otu.tree_set(st, plateau_lr_scale=0.25)
    assert otu.tree_get(st, 'plateau_lr_scale') == 0.25


def test_fit_reduce_lr_on_plateau(tmp_path, caplog):
    """Reduce-LR-on-plateau fires when the validation loss never improves.

    As for early stopping: the step-2 evaluation sets the best loss, and with
    an enormous ``reduce_lr_min_delta`` the evaluations at steps 4 and 6 reach
    ``reduce_lr_patience=2``, so the learning-rate scale is halved at step 6.
    """
    model = _ScalarModel()
    with caplog.at_level(logging.INFO, logger="SO3LR"):
        _fit_toy(tmp_path / 'checkpoints', model, _toy_loss(model), num_train=20, num_epochs=2,
                 eval_every_num_steps=2,
                 # The optimizer must carry the injectable knob for plateau scaling to engage.
                 optimizer=training_utils.make_optimizer(learning_rate=1e-2, reduce_lr_on_plateau=True),
                 reduce_lr_on_plateau=True, reduce_lr_factor=0.5, reduce_lr_patience=2,
                 reduce_lr_min_delta=1e9, reduce_lr_min_scale=1e-3)
    assert any('Reduce-LR-on-plateau' in r.getMessage() and 'scaling LR' in r.getMessage()
               and 'at step 6' in r.getMessage() for r in caplog.records)


def test_fit_two_stage_loss(tmp_path, caplog):
    """Two-stage loss reweighting swaps to the stage-two loss at the configured
    epoch, logs the switch, and actually drives optimization with the new loss.
    Epochs count from 0, so stage_two_start_epoch=1 switches at epoch 1."""
    model = _ScalarModel()
    ckpt_dir = tmp_path / 'checkpoints'
    with caplog.at_level(logging.INFO, logger="SO3LR"):
        # Stage one fits target=+1.0 (w moves positive); stage two switches to
        # target=-5.0 (w reverses sign into negative territory).
        _fit_toy(ckpt_dir, model, _toy_loss(model, target_offset=0.0),
                 num_train=6, num_epochs=2, eval_every_num_steps=3,
                 ckpt_manager_options={'max_to_keep': 10},
                 stage_two_start_epoch=1,
                 stage_two_loss_fn=_toy_loss(model, target_offset=-6.0))
    assert any('switching to the stage-two loss at epoch 1' in r.getMessage()
               for r in caplog.records)
    assert _ckpt_steps(ckpt_dir) == [3, 6]
    w_stage1 = _saved_w(ckpt_dir, step=3)
    w_stage2 = _saved_w(ckpt_dir, step=6)
    assert w_stage1 > 0.3, f'stage 1 did not move toward +1: w={w_stage1}'
    assert w_stage2 < 0.0, f'stage 2 did not take over toward -5: w={w_stage2}'
