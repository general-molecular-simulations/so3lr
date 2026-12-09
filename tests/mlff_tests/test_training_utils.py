import pickle
from types import SimpleNamespace

import jax.numpy as jnp
import jraph
import numpy as np
import numpy.testing as npt
import optax
import pytest
from so3lr.mlff import training_utils
from so3lr.mlff.data import preprocessing, transformations
from so3lr.mlff.utils import checkpoint_utils


def test_optimizer():
    optimizer = training_utils.make_optimizer(
        name='adamw',
        learning_rate=1e-3,
        learning_rate_schedule='exponential_decay',
        learning_rate_schedule_args=dict(transition_steps=10, decay_rate=0.7),
        num_of_nans_to_ignore=2
    )

    _ = optimizer.init({'weights': jnp.ones((20, 50))})


@pytest.mark.parametrize("vectorial", [True, False])
def test_graph_mse_loss(vectorial: bool):
    y = jnp.array([1., 0.2, 0.5])
    y_label = jnp.array([0.9, 0.4, 0.])
    if vectorial:
        y = jnp.repeat(y[:, None], repeats=5, axis=-1)
        y_label = jnp.repeat(y_label[:, None], repeats=5, axis=-1)

    graph_mask = jnp.array([True, True, False])

    loss_value = training_utils.graph_mse_loss(
        y=y,
        y_label=y_label,
        batch_segments=None,
        graph_mask=graph_mask,
        scale=jnp.asarray(1.).reshape(-1)
    )
    expected_loss = 1 / 2 * (0.1 ** 2 + 0.2 ** 2)

    npt.assert_allclose(loss_value, expected_loss, atol=1e-6)


@pytest.mark.parametrize("vectorial", [True, False])
def test_graph_mse_loss_nan(vectorial: bool):
    y = jnp.array([1., 0.2, 0.5])
    y_label = jnp.array([0.9, jnp.nan, 0.])
    if vectorial:
        y = jnp.repeat(y[:, None], repeats=5, axis=-1)
        y_label = jnp.repeat(y_label[:, None], repeats=5, axis=-1)

    graph_mask = jnp.array([True, True, False])

    loss_value = training_utils.graph_mse_loss(
        y=y,
        y_label=y_label,
        batch_segments=None,
        graph_mask=graph_mask,
        scale=jnp.asarray(1.).reshape(-1)
    )
    expected_loss = 1 / 1 * (0.1 ** 2)

    npt.assert_allclose(loss_value, expected_loss, atol=1e-6)


@pytest.mark.parametrize("vectorial", [True, False])
def test_node_mse_loss(vectorial: bool):
    y = jnp.array([1., 0.2, -3., 0.5])
    y_label = jnp.array([0.9, 0.4, -2.7, 0.])
    if vectorial:
        y = jnp.repeat(y[:, None], repeats=5, axis=-1)
        y_label = jnp.repeat(y_label[:, None], repeats=5, axis=-1)

    batch_segments = jnp.array([0, 1, 1, 2])
    graph_mask = jnp.array([True, True, False])

    loss_value = training_utils.node_mse_loss(
        y=y,
        y_label=y_label,
        batch_segments=batch_segments,
        graph_mask=graph_mask,
        scale=jnp.asarray(1.).reshape(-1)
    )
    expected_loss = 1/2 * (1/1 * 0.1**2 + 1/2 * (0.2**2 + 0.3**2))

    npt.assert_allclose(loss_value, expected_loss, atol=1e-6)


@pytest.mark.parametrize("vectorial", [True, False])
def test_node_mse_loss_nan(vectorial: bool):
    y = jnp.array([1., 0.2, -3., 0.5])
    y_label = jnp.array([0.9, jnp.nan, jnp.nan, 0.])
    if vectorial:
        y = jnp.repeat(y[:, None], repeats=5, axis=-1)
        y_label = jnp.repeat(y_label[:, None], repeats=5, axis=-1)

    batch_segments = jnp.array([0, 1, 1, 2])
    graph_mask = jnp.array([True, True, False])

    loss_value = training_utils.node_mse_loss(
        y=y,
        y_label=y_label,
        batch_segments=batch_segments,
        graph_mask=graph_mask,
        scale=jnp.asarray(1.).reshape(-1)
    )

    expected_loss = 1 / 1 * (1 / 1 * 0.1 ** 2)

    npt.assert_allclose(loss_value, expected_loss, atol=1e-6)


def test_expand_observables_to_theory_levels():
    """1D energy-head params are tiled to N theory levels; multi-level and
    missing entries are left unchanged."""
    n = 16
    params = {'params': {'observables_0': {
        'energy_offset': jnp.arange(3.0),                       # (3,)
        'atomic_scales': jnp.ones((3,)),                        # (3,)
        'energy_dense_final': {'kernel': jnp.ones((8, 1))},     # (8, 1)
    }}}
    out = training_utils.expand_observables_to_theory_levels(params, num_theory_levels=n)
    obs0 = out['params']['observables_0']
    npt.assert_equal(obs0['energy_offset'].shape, (3, n))
    npt.assert_equal(obs0['atomic_scales'].shape, (3, n))
    npt.assert_equal(obs0['energy_dense_final']['kernel'].shape, (8, n))
    # First column preserves the original 1D values.
    npt.assert_allclose(obs0['energy_offset'][:, 0], jnp.arange(3.0))

    # Already multi-level -> unchanged.
    already = {'params': {'observables_0': {
        'energy_offset': jnp.ones((3, n)),
        'energy_dense_final': {'kernel': jnp.ones((8, n))},
    }}}
    out2 = training_utils.expand_observables_to_theory_levels(already, num_theory_levels=n)
    npt.assert_equal(out2['params']['observables_0']['energy_offset'].shape, (3, n))
    npt.assert_equal(out2['params']['observables_0']['energy_dense_final']['kernel'].shape, (8, n))

    # Missing observables_0 -> returned unchanged.
    empty = {'params': {}}
    assert training_utils.expand_observables_to_theory_levels(empty) is empty


def test_expand_observables_tiles_the_optional_final_bias():
    """`use_final_bias_bool=True` models (the legacy single-level SO3LR) carry a
    'bias' next to the kernel; leaving it 1-wide while the kernel is tiled makes
    the head shapes inconsistent. Bias-free models must stay untouched."""
    n = 4
    with_bias = {'params': {'observables_0': {'energy_dense_final': {
        'kernel': jnp.ones((8, 1)),
        'bias': jnp.full((1,), 0.5),
    }}}}
    obs0 = training_utils.expand_observables_to_theory_levels(
        with_bias, num_theory_levels=n
    )['params']['observables_0']
    npt.assert_equal(obs0['energy_dense_final']['kernel'].shape, (8, n))
    npt.assert_equal(obs0['energy_dense_final']['bias'].shape, (n,))
    npt.assert_allclose(obs0['energy_dense_final']['bias'], jnp.full((n,), 0.5))

    # No bias key (so3lr-tauri-s/m/l) -> nothing added.
    without_bias = {'params': {'observables_0': {'energy_dense_final': {
        'kernel': jnp.ones((8, 1)),
    }}}}
    out = training_utils.expand_observables_to_theory_levels(
        without_bias, num_theory_levels=n
    )
    assert 'bias' not in out['params']['observables_0']['energy_dense_final']

    # Already multi-level bias -> unchanged.
    already = {'params': {'observables_0': {'energy_dense_final': {
        'kernel': jnp.ones((8, n)),
        'bias': jnp.ones((n,)),
    }}}}
    out = training_utils.expand_observables_to_theory_levels(
        already, num_theory_levels=n
    )
    npt.assert_equal(out['params']['observables_0']['energy_dense_final']['bias'].shape, (n,))


def test_log_gradient_values_is_not_overwritten():
    """Per-leaf gradient norms must survive the step function.

    They were written to metrics['grad_norm'], which the unconditional global
    norm assignment then overwrote, making log_gradient_values a pure no-op.
    """
    def loss_fn(params, batch):
        loss = 0.5 * (jnp.sum(params['a'] ** 2) + jnp.sum(params['b'] ** 2))
        return loss, {'loss': loss}

    params = {'a': jnp.array([3., 4.]), 'b': jnp.array([1.])}
    optimizer = optax.sgd(0.1)
    step_fn = training_utils.make_training_step_fn(
        optimizer, loss_fn, log_gradient_values=True)
    _, _, metrics = step_fn(params, optimizer.init(params), {})

    # The gradient of this loss is the params themselves: per-leaf norms 5 and 1.
    npt.assert_allclose(metrics['grad_norm_per_leaf']['a'], 5., rtol=1e-6)
    npt.assert_allclose(metrics['grad_norm_per_leaf']['b'], 1., rtol=1e-6)
    # The global norm still lands under its own key.
    npt.assert_allclose(metrics['grad_norm'], jnp.sqrt(26.), rtol=1e-6)


class _RecordingManager:
    """Stands in for the orbax manager: no existing checkpoint, records saves."""

    def __init__(self):
        self.saved_steps = []

    def latest_step(self):
        return None

    def save(self, step, **kwargs):
        self.saved_steps.append(step)
        return True

    def wait_until_finished(self):
        pass


class _OneBatchIterator:
    """The loader interface fit_from_iterator expects, one batch per epoch."""

    def next_epoch(self, split, mode, epoch_index=None, **kwargs):
        return iter([('graph', {})])


@pytest.mark.parametrize('entry_point', ['fit', 'fit_from_iterator'])
@pytest.mark.parametrize('eval_loss, saved_steps', [(float('nan'), []), (1.0, [1])])
def test_fit_skips_checkpoints_with_non_finite_loss(
        tmp_path, monkeypatch, entry_point, eval_loss, saved_steps):
    """fit() used to save NaN-loss checkpoints; orbax ranks with best_mode='min'
    and a NaN can be retained as 'best', evicting the real best weights.
    Both save through _save_if_finite.
    The finite case shows the stubbed loop does reach the save."""
    manager = _RecordingManager()
    for name in ('make_checkpoint_manager', 'make_training_checkpoint_manager'):
        monkeypatch.setattr(training_utils.checkpoint_utils, name,
                            lambda **kwargs: manager)
    monkeypatch.setattr(training_utils, 'dynamically_batch_with_lr',
                        lambda *args, **kwargs: iter([('graph', {})]))
    monkeypatch.setattr(training_utils.jraph, 'get_number_of_padding_with_graphs_nodes',
                        lambda graph: 0)
    monkeypatch.setattr(
        training_utils, 'make_training_step_fn',
        lambda *args: lambda params, opt_state, batch: (
            params, opt_state, {'loss': jnp.array(1.0)}))
    monkeypatch.setattr(
        training_utils, 'make_validation_step_fn',
        lambda *args: lambda params, batch: {'loss': jnp.array(eval_loss)})

    kwargs = dict(
        model=None, optimizer=SimpleNamespace(init=lambda params: ()), loss_fn=None,
        graph_to_batch_fn=lambda *args: {'num_of_non_padded_graphs': 1},
        batch_max_num_nodes=8, batch_max_num_edges=16,
        batch_max_num_graphs=4, batch_max_num_pairs=0,
        num_epochs=1, params={'w': jnp.array(0.0)}, ckpt_dir=tmp_path,
        eval_every_num_steps=1, use_wandb=False,
    )
    if entry_point == 'fit':
        training_utils.fit(training_data=[('graph', {})],
                           validation_data=[('graph', {})], **kwargs)
    else:
        training_utils.fit_from_iterator(training_iterator=_OneBatchIterator(),
                                         validation_iterator=_OneBatchIterator(),
                                         **kwargs)
    assert manager.saved_steps == saved_steps


@pytest.mark.parametrize('fn_factory', [training_utils.make_loss_fn, training_utils.make_val_fn])
@pytest.mark.parametrize(
    'target_key, label_key, pred_key',
    [
        ('a0_ratios', 'hirshfeld_ratios', 'a0_ratios'),
        ('a0_ratios', 'hirshfeld_ratios', 'hirshfeld_ratios'),
        ('hirshfeld_ratios', 'a0_ratios', 'a0_ratios'),
    ],
)
def test_ratio_alias_remaps_batch_labels(fn_factory, target_key, label_key, pred_key):
    """A ratio target is scored on the batch label of either spelling, and that label
    is never passed to the model as an input."""

    def obs_fn(params, **inputs):
        assert label_key not in inputs
        return {pred_key: jnp.array([1.2, 0.8, 1.5])}

    batch = {
        'positions': jnp.zeros((3, 3)),
        'batch_segments': jnp.zeros(3, dtype=int),
        'graph_mask': jnp.ones(1, dtype=bool),
        label_key: jnp.array([1.0, 1.0, 1.0]),
    }

    eval_fn = fn_factory(obs_fn, weights={target_key: 1.0})
    loss, metrics = eval_fn({}, batch)

    expected_mae = (0.2 + 0.2 + 0.5) / 3.0
    expected_mse = (0.2 ** 2 + 0.2 ** 2 + 0.5 ** 2) / 3.0
    npt.assert_allclose(loss, expected_mse, atol=1e-6)
    npt.assert_allclose(metrics[f'{target_key}_mae'], expected_mae, atol=1e-6)
    npt.assert_allclose(metrics[f'{target_key}_mse'], expected_mse, atol=1e-6)


@pytest.mark.parametrize('fn_factory', [training_utils.make_loss_fn, training_utils.make_val_fn])
def test_both_ratio_spellings_are_refused(fn_factory):
    """Both spellings would score one label twice, doubling its weight."""
    batch = {'batch_segments': jnp.zeros(3, dtype=int), 'graph_mask': jnp.ones(1, dtype=bool),
             'hirshfeld_ratios': jnp.ones(3)}
    eval_fn = fn_factory(lambda params, **inputs: {'a0_ratios': jnp.ones(3)},
                         weights={'a0_ratios': 1.0, 'hirshfeld_ratios': 1.0})
    with pytest.raises(ValueError, match='both spellings'):
        eval_fn({}, batch)


def test_reduce_lr_on_plateau_step_cooldown_floor_and_reset():
    """_reduce_lr_on_plateau_step enforces patience, cooldown, min_scale floor, and improvement reset."""
    params = {'w': jnp.ones((2,))}
    opt_plain = training_utils.make_optimizer(name='adam', learning_rate=1e-3, reduce_lr_on_plateau=False)
    assert not training_utils._has_plateau_lr_knob(opt_plain.init(params))

    opt = training_utils.make_optimizer(name='adam', learning_rate=1e-3, reduce_lr_on_plateau=True)
    opt_state = opt.init(params)
    assert training_utils._has_plateau_lr_knob(opt_state)
    npt.assert_allclose(optax.tree_utils.tree_get(opt_state, 'plateau_lr_scale'), 1.0)

    state = dict(best_loss=10.0, wait=0, cooldown_counter=0, scale=1.0)
    cfg = dict(factor=0.5, patience=2, min_scale=0.3, min_delta=0.1, cooldown=2)

    def advance(eval_loss, step):
        nonlocal opt_state
        opt_state, state['best_loss'], state['wait'], state['cooldown_counter'], state['scale'] = (
            training_utils._reduce_lr_on_plateau_step(
                opt_state, eval_loss, **state, **cfg, step=step
            )
        )

    # Clear improvement resets wait and updates best_loss.
    advance(5.0, step=1)
    assert state == dict(best_loss=5.0, wait=0, cooldown_counter=0, scale=1.0)

    # Marginal drop (<= min_delta) increments wait; clear improvement resets wait to 0.
    advance(4.95, step=2)
    assert state['wait'] == 1 and state['scale'] == 1.0
    advance(4.0, step=3)
    assert state['best_loss'] == 4.0 and state['wait'] == 0 and state['scale'] == 1.0

    # Two stalled evaluations hit patience=2 -> shrink scale 1.0 -> 0.5, set cooldown=2.
    advance(4.0, step=4)
    assert state['wait'] == 1 and state['scale'] == 1.0
    advance(4.0, step=5)
    npt.assert_allclose(state['scale'], 0.5)
    npt.assert_allclose(optax.tree_utils.tree_get(opt_state, 'plateau_lr_scale'), 0.5)
    assert state['wait'] == 0 and state['cooldown_counter'] == 2

    # First eval during cooldown: decrements cooldown 2 -> 1 without incrementing wait.
    advance(4.0, step=6)
    assert state['cooldown_counter'] == 1 and state['wait'] == 0
    npt.assert_allclose(state['scale'], 0.5)

    # Second eval: cooldown reaches 0 and resumes counting (wait=1); next stalled eval hits patience=2
    # and clamps new_scale = max(0.5 * 0.5, 0.3) = 0.3 (min_scale floor).
    advance(4.0, step=7)
    assert state['cooldown_counter'] == 0 and state['wait'] == 1
    advance(4.0, step=8)
    npt.assert_allclose(state['scale'], 0.3)
    npt.assert_allclose(optax.tree_utils.tree_get(opt_state, 'plateau_lr_scale'), 0.3)
    assert state['cooldown_counter'] == 2

    # Already at min_scale floor: further stalls never drop below 0.3.
    for s in range(9, 14):
        advance(4.0, step=s)
    npt.assert_allclose(state['scale'], 0.3)
    npt.assert_allclose(optax.tree_utils.tree_get(opt_state, 'plateau_lr_scale'), 0.3)


def test_make_optimizer_gradient_clipping_and_unknown_optimizer():
    """make_optimizer applies configured gradient clipping and rejects unknown optimizer names."""
    opt = training_utils.make_optimizer(
        name='sgd',
        learning_rate=1.0,
        gradient_clipping='clip_by_global_norm',
        gradient_clipping_args={'max_norm': 1.0},
    )
    params = {'w': jnp.array([0.0, 0.0], dtype=jnp.float32)}
    state = opt.init(params)

    # Large gradient (norm 50) is clipped to norm 1 -> update = -grad / 50.
    updates_large, state = opt.update({'w': jnp.array([30.0, 40.0], dtype=jnp.float32)}, state, params)
    npt.assert_allclose(updates_large['w'], jnp.array([-0.6, -0.8], dtype=jnp.float32), atol=1e-6)

    # Small gradient (norm 0.5) passes through unclipped.
    updates_small, _ = opt.update({'w': jnp.array([0.3, 0.4], dtype=jnp.float32)}, state, params)
    npt.assert_allclose(updates_small['w'], jnp.array([-0.3, -0.4], dtype=jnp.float32), atol=1e-6)

    with pytest.raises(ValueError, match='Unknown optimizer'):
        training_utils.make_optimizer(name='not_a_real_optimizer_xyz')


def test_per_atom_shift_lse_shifts_and_avg_neighbors():
    """Exact synthetic checks for get_per_atom_shift, calculate_lse_energy_shifts, and avg neighbors."""
    true_e = {1: -13.6, 6: -37.8, 8: -75.0}
    # H2, H2O, CH4, CO2 (padded with 0 to length 5)
    z_padded = np.array([
        [1, 1, 0, 0, 0],
        [8, 1, 1, 0, 0],
        [6, 1, 1, 1, 1],
        [6, 8, 8, 0, 0],
    ], dtype=np.int32)
    q = np.array([
        2 * true_e[1],
        true_e[8] + 2 * true_e[1],
        true_e[6] + 4 * true_e[1],
        true_e[6] + 2 * true_e[8],
    ], dtype=np.float64)

    shifts, q_scaled = preprocessing.get_per_atom_shift(z=z_padded, q=q, pad_value=0)
    assert shifts.shape == (9,)
    npt.assert_allclose(shifts[0], 0.0, atol=1e-12)
    npt.assert_allclose(shifts[1], true_e[1], atol=1e-12)
    npt.assert_allclose(shifts[6], true_e[6], atol=1e-12)
    npt.assert_allclose(shifts[8], true_e[8], atol=1e-12)
    npt.assert_allclose(q_scaled, np.zeros_like(q), atol=1e-12)

    # Also without pad_value on uniform-length structures.
    z_fixed = np.array([[1, 1], [8, 8], [1, 8]], dtype=np.int32)
    q_fixed = np.array([2 * true_e[1], 2 * true_e[8], true_e[1] + true_e[8]])
    shifts_f, q_scaled_f = preprocessing.get_per_atom_shift(z=z_fixed, q=q_fixed, pad_value=None)
    npt.assert_allclose(shifts_f[1], true_e[1], atol=1e-12)
    npt.assert_allclose(shifts_f[8], true_e[8], atol=1e-12)
    npt.assert_allclose(q_scaled_f, np.zeros_like(q_fixed), atol=1e-12)

    # calculate_lse_energy_shifts on mixed plain graphs and (graph, lr) tuples with energy_unit=2.0.
    def _mk_graph(z_vals, energy, n_edges):
        n_nodes = len(z_vals)
        return jraph.GraphsTuple(
            nodes={'atomic_numbers': np.array(z_vals, dtype=np.int32)},
            edges={},
            senders=np.zeros(n_edges, dtype=np.int32),
            receivers=np.zeros(n_edges, dtype=np.int32),
            globals={'energy': np.array([energy], dtype=np.float64)},
            n_node=np.array([n_nodes]),
            n_edge=np.array([n_edges]),
        )

    dataset = [
        _mk_graph([1, 1], q[0], n_edges=2),              # 2/2 = 1.0 neighbors/node
        (_mk_graph([8, 1, 1], q[1], n_edges=6), {}),     # 6/3 = 2.0 neighbors/node
        _mk_graph([6, 1, 1, 1, 1], q[2], n_edges=15),    # 15/5 = 3.0 neighbors/node
        (_mk_graph([6, 8, 8], q[3], n_edges=12), {}),    # 12/3 = 4.0 neighbors/node
    ]
    lse = transformations.calculate_lse_energy_shifts(dataset, energy_unit=2.0)
    assert len(lse) == 119
    npt.assert_allclose(lse['1'], 2.0 * true_e[1], atol=1e-10)
    npt.assert_allclose(lse['6'], 2.0 * true_e[6], atol=1e-10)
    npt.assert_allclose(lse['8'], 2.0 * true_e[8], atol=1e-10)
    assert lse['0'] == 0.0 and lse['2'] == 0.0

    avg_nb = transformations.calculate_average_number_of_neighbors(dataset)
    npt.assert_allclose(avg_nb, (1.0 + 2.0 + 3.0 + 4.0) / 4.0, atol=1e-12)


def test_checkpoint_utils_missing_dir_and_params_pkl_precedence(tmp_path, monkeypatch):
    """load_params_from_checkpoint raises on missing dir; load_params_from_workdir prefers params.pkl."""
    with pytest.raises(ValueError, match='does not exist'):
        checkpoint_utils.load_params_from_checkpoint(str(tmp_path / 'no_such_ckpt'))

    # Empty workdir without params.pkl or checkpoints/ -> ValueError.
    empty_dir = tmp_path / 'empty_workdir'
    empty_dir.mkdir()
    with pytest.raises(ValueError, match='does not exist'):
        checkpoint_utils.load_params_from_workdir(str(empty_dir))

    # Both params.pkl and checkpoints/ present -> params.pkl wins without touching checkpoints/.
    workdir = tmp_path / 'with_pkl'
    (workdir / 'checkpoints').mkdir(parents=True)
    expected = {'params': {'layer': np.array([1.0, 2.0, 3.0])}}
    with open(workdir / 'params.pkl', 'wb') as f:
        pickle.dump(expected, f)

    monkeypatch.setattr(
        checkpoint_utils,
        'load_params_from_checkpoint',
        lambda *a, **k: pytest.fail('should load params.pkl before falling back to checkpoints/'),
    )
    loaded = checkpoint_utils.load_params_from_workdir(str(workdir))
    npt.assert_array_equal(loaded['params']['layer'], expected['params']['layer'])
