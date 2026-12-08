"""The energy/force wrapper must forward every head, exactly once.

Two defects lived here: the wrapper dropped 'a0_ratios' (the key the current
so3lr-tauri-s/m/l models emit for the ratio head), and it ran a second full
model.apply purely to read the non-energy outputs.
"""
import functools
import json
import pathlib
import pickle

import jax
import jax.numpy as jnp
import numpy.testing as npt
import pytest
from ml_collections import config_dict

from so3lr.mlff.config.from_config import make_so3krates_sparse_from_config
from so3lr.mlff.nn.stacknet.observable_function_sparse import get_energy_and_force_fn_sparse
from so3lr.mlff.utils import training_utils

MODELS_DIR = pathlib.Path(__file__).resolve().parents[2] / 'so3lr' / 'models'


def _water_inputs(n=3):
    return dict(
        positions=jnp.array([[0., 0., 0.], [0.96, 0., 0.], [-0.24, 0.93, 0.]]),
        atomic_numbers=jnp.array([8, 1, 1]),
        idx_i=jnp.array([0, 0, 1, 1, 2, 2]), idx_j=jnp.array([1, 2, 0, 2, 0, 1]),
        idx_i_lr=jnp.array([0, 0, 1, 1, 2, 2]), idx_j_lr=jnp.array([1, 2, 0, 2, 0, 1]),
        cell=None, cell_offsets=None, cell_offsets_lr=None,
        batch_segments=jnp.zeros(n, dtype=int),
        node_mask=jnp.ones(n, dtype=bool),
        graph_mask=jnp.ones(1, dtype=bool),
        graph_mask_expanded=jnp.ones((1, 1), dtype=bool),
        total_charge=jnp.zeros(1), num_unpaired_electrons=jnp.zeros(1),
        theory_mask=jnp.eye(16)[5].reshape(1, -1),
    )


@functools.lru_cache(maxsize=None)
def _load(model_name):
    # One load per model; no test modifies the params.
    d = MODELS_DIR / model_name
    cfg = config_dict.ConfigDict(json.loads((d / 'hyperparameters.json').read_text()))
    params = training_utils.expand_observables_to_theory_levels(
        pickle.load(open(d / 'params.pkl', 'rb'))
    )
    return make_so3krates_sparse_from_config(cfg), params


@pytest.mark.parametrize('model_name', ['so3lr-tauri-s-2606', 'so3lr'])
def test_every_ratio_head_is_forwarded(model_name):
    """Whatever ratio keys the model emits must survive the wrapper.

    'a0_ratios' used to be dropped, which also made the _RATIO_ALIAS remap in
    make_loss_fn dead code -- it can only rename a key that actually arrives.
    """
    net, params = _load(model_name)
    inputs = _water_inputs()
    emitted = {k for k in jax.eval_shape(net.apply, params, inputs) if 'ratio' in k}
    out = jax.jit(get_energy_and_force_fn_sparse(net))(params, **inputs)
    forwarded = {k for k in out if 'ratio' in k}
    assert emitted, f'{model_name} emits no ratio head at all'
    assert emitted <= forwarded, f'wrapper dropped {sorted(emitted - forwarded)}'


def test_energy_and_force_call_runs_one_forward_pass():
    """The wrapper used to call model.apply a second time just to read the
    non-energy heads, doubling the cost of every training/validation step."""
    calls = {'n': 0}

    class _StubModel:
        def apply(self, params, inputs):
            calls['n'] += 1
            pos = inputs['positions']
            n_nodes = pos.shape[0]
            n_graphs = inputs['graph_mask'].shape[0]
            return {
                'energy': jnp.sum(pos ** 2) * jnp.ones((n_graphs,)),
                'dipole_vec': jnp.ones((n_graphs, 3)),
                'a0_ratios': jnp.ones((n_nodes,)),
                'c6_ratios': jnp.full((n_nodes,), 2.0),
                'partial_charges': jnp.zeros((n_nodes,)),
            }

    inputs = _water_inputs()
    out = get_energy_and_force_fn_sparse(_StubModel())({}, **inputs)
    assert calls['n'] == 1, f'model.apply ran {calls["n"]} times'
    npt.assert_allclose(out['forces'], -2.0 * inputs['positions'], rtol=1e-6)
    for key in ('dipole_vec', 'a0_ratios', 'c6_ratios', 'partial_charges'):
        assert key in out, f'wrapper dropped {key}'
