"""A run's precision: float32 or float64 throughout, or mixed (the default), a float32 model
around a float64 MD state, on the neighbour-list engine as on flash, in so3lr eval, the ASE
calculator and the jax-md potential; float64 needs x64."""
import logging
import pathlib
import re
import subprocess
from unittest import mock

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax_md import space

from subprocess_env import so3lr_subprocess_env
from so3lr.jaxmd_utils import neighbor_list_featurizer, to_jax_md
from so3lr.md_settings_validation import (
    available_precision, canonical_precision, model_precision, resolve_precision, state_precision)

ACETONE = pathlib.Path(__file__).resolve().parent / 'test_data' / 'acetone.xyz'


@pytest.fixture  # per test, unlike conftest's per module
def x64():
    """float64 arrays for the test, then back to the previous setting (the CLI turns x64 on itself)."""
    previous = jax.config.jax_enable_x64
    jax.config.update('jax_enable_x64', True)
    yield
    jax.config.update('jax_enable_x64', previous)


def test_precision_helpers():
    assert canonical_precision(None) == 'mixed' and canonical_precision(' Float64 ') == 'float64'
    with pytest.raises(ValueError, match='float32, float64 or mixed'):
        canonical_precision('flaot32')
    assert [(model_precision(p), state_precision(p)) for p in ('float32', 'mixed', 'float64')] == [
        ('float32', 'float32'), ('float32', 'float64'), ('float64', 'float64')]
    # flash_mixed, deprecated, decides a float32 model's run as it did before precision took mixed
    with mock.patch.object(logging.getLogger('SO3LR'), 'warning') as warning:
        assert resolve_precision({}) == 'mixed' and not warning.called
        for precision in (None, 'float32', 'mixed'):
            assert resolve_precision({'precision': precision, 'flash_mixed': True}) == 'mixed'
            assert resolve_precision({'precision': precision, 'flash_mixed': False}) == 'float32'
        assert resolve_precision({'precision': 'float64', 'flash_mixed': False}) == 'float64'
    assert warning.call_count == 7
    assert all('flash_mixed is deprecated' in call.args[0] for call in warning.call_args_list)
    with pytest.raises(ValueError, match='md_precision was replaced'):
        resolve_precision({'md_precision': 'float32'})
    with pytest.raises(ValueError, match='flash_mixed must be true or false'):
        resolve_precision({'flash_mixed': 'false'})  # a settings file bypasses the CLI's choices


def test_without_x64_an_unset_precision_is_float32_and_mixed_or_float64_raise():
    with jax.enable_x64(False):
        assert available_precision({}) == available_precision({'precision': 'float32'}) == 'float32'
        for precision in ('mixed', 'float64'):
            with pytest.raises(ValueError, match='float64 needs'):
                available_precision({'precision': precision})


def test_featurizer_forms_displacements_before_the_cast(x64):
    """Far from the origin, float32 positions lose what the displacement needs."""
    R = jnp.array([[400.0, 0.0, 0.0], [400.123456789, 0.0, 0.0]], dtype=jnp.float64)
    nbr = jnp.array([[0, 1], [1, 0]])
    displacement, _ = space.free()
    graph = neighbor_list_featurizer(displacement, jnp.array([1, 1]), precision=jnp.float32,
                                     fractional_coordinates=False)(R, nbr, nbr)
    expected = (R[nbr[0]] - R[nbr[1]]).astype(jnp.float32)
    cast_first = R.astype(jnp.float32)[nbr[0]] - R.astype(jnp.float32)[nbr[1]]
    assert graph.edges.dtype == jnp.float32 and graph.positions.dtype == jnp.float32
    np.testing.assert_array_equal(graph.edges, expected)
    assert not np.array_equal(cast_first, expected)


class _Stub:
    """Per-atom energies in float32 whose float32 sum loses the 1."""
    cutoff = long_range_cutoff = 3.0

    def __call__(self, graph, has_aux=False):
        energies = jnp.array([1e8, 1.0, -1e8], jnp.float32) + 0.0 * jnp.sum(graph.edges)
        return (energies, {}) if has_aux else energies


def test_energy_is_summed_in_the_state_dtype(x64):
    displacement, _ = space.free()
    _, _, energy_fn = to_jax_md(_Stub(), displacement, None, species=jnp.array([1, 1, 1]),
                                disable_cell_list=True, fractional_coordinates=False, precision=jnp.float32)
    R = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=jnp.float64)
    nbr = jnp.array([[0, 1, 2, 0], [1, 0, 0, 2]])
    energy, forces = jax.value_and_grad(energy_fn)(R, neighbor=nbr, neighbor_lr=nbr)
    assert energy.dtype == jnp.float64 and float(energy) == 1.0
    assert forces.dtype == jnp.float64


BOX = jnp.array([[9.0, 1.0, -0.5], [0.0, 8.0, 0.7], [0.0, 0.0, 10.0]], jnp.float32)  # columns


def _precisions(fn, *args, setting=None):
    """The precisions that the matrix products of fn's program ask for under this JAX setting (None:
    not set; conftest sets it). On CPU the values cannot show them: every product is exact there."""
    with jax.default_matmul_precision(setting):
        program = jax.jit(fn).lower(*args).as_text()
    return set(re.findall(r'precision = \[(\w+)', program))


@pytest.mark.parametrize('kspace', [None, 'ewald', 'pme', 'p3m'])
def test_jax_md_potential_runs_in_full_float32(kspace):
    """TF32, which JAX's default may be on GPU, put distances in a 3x3 box off by 0.01 A. A jitted
    energy differentiated from outside traces the derivative rule of jax-md's transform again, and
    so does every second derivative (Hessians, elastic constants)."""
    from so3lr import So3lrPotential
    R = jnp.asarray(np.random.default_rng(0).random((6, 3)), jnp.float32)
    neighbor_fn, _, energy_fn = to_jax_md(
        So3lrPotential(model=MODEL, lr_cutoff=4.0, coulomb_kspace_method=kspace),
        space.periodic_general(BOX, fractional_coordinates=True)[0], BOX,
        species=jnp.array([8, 1, 1, 8, 1, 1]), disable_cell_list=True)
    neighbors = neighbor_fn.allocate(R)
    grid = {} if kspace is None else dict(k_grid=jnp.ones((8, 8, 8), jnp.float32), k_smearing=jnp.float32(1.0))

    def energy(R, strain):
        return energy_fn(R, neighbors.idx, neighbors.idx, box=BOX, perturbation=strain, **grid)

    def along_R(grad):
        return lambda R, strain: jax.jvp(lambda R: grad(R, strain), (R,), (R,))[1]
    strain = jnp.eye(3, dtype=jnp.float32)
    for fn in (jax.value_and_grad(energy, (0, 1)), jax.grad(jax.jit(energy), (0, 1)),
               along_R(jax.grad(jax.jit(energy))), along_R(jax.jit(jax.grad(energy))),
               jax.grad(lambda R, strain: jax.grad(jax.jit(energy), 1)(R, strain)[0, 0], 1)):
        assert _precisions(fn, R, strain) == {'HIGHEST'}
        assert 'DEFAULT' in _precisions(fn, R, strain, setting='default')  # the caller's choice
    assert _precisions(lambda R: neighbors.update(R).idx, R) == {'HIGHEST'}


class _Quartic:
    """A potential of the edges alone."""
    cutoff = long_range_cutoff = 3.5

    def __call__(self, graph, has_aux=False):
        return jnp.sum(graph.edges ** 4)


QUARTIC_R = jnp.asarray(np.random.default_rng(0).random((8, 3)), jnp.float32)
QUARTIC_PAIRS = jnp.array([[0, 1, 2, 5], [1, 0, 7, 6]])


def test_the_box_may_be_captured_from_outside():
    """to_jax_md inside a function of the box: the derivative through the displacement function."""
    def energy(outer_box, **kwargs):
        displacement = space.periodic_general(outer_box, fractional_coordinates=True)[0]
        return to_jax_md(_Quartic(), displacement, outer_box, species=jnp.ones(8, int),
                         disable_cell_list=True)[2](QUARTIC_R, QUARTIC_PAIRS, QUARTIC_PAIRS, **kwargs)
    with jax.default_matmul_precision(None):
        captured = jax.grad(energy)(BOX)
        passed = jax.grad(lambda box: energy(BOX, box=box))(BOX)
    assert np.abs(passed).max() > 0
    np.testing.assert_allclose(captured, passed, rtol=1e-5)


def test_the_displacement_function_may_have_a_custom_vjp():
    """A user's own displacement function with a derivative rule for reverse mode only."""
    side = 10.0

    @jax.custom_vjp
    def nearest(d):
        return d - side * jnp.round(d / side)
    nearest.defvjp(lambda d: (nearest(d), None), lambda _, g: (g,))

    def forces(displacement):
        energy_fn = to_jax_md(_Quartic(), displacement, side, species=jnp.ones(8, int), disable_cell_list=True,
                              fractional_coordinates=False)[2]
        with jax.default_matmul_precision(None):
            return jax.grad(energy_fn)(QUARTIC_R * side, QUARTIC_PAIRS, QUARTIC_PAIRS)
    own = forces(lambda a, b, **kwargs: nearest(a - b))
    assert np.abs(own).max() > 0
    np.testing.assert_allclose(own, forces(space.periodic(side)[0]), rtol=1e-5)


def test_so3lr_runs_in_full_float32():
    from so3lr import So3lr
    pairs = jnp.array([[0, 1, 2, 0], [1, 0, 0, 2]])
    offsets = jnp.zeros((4, 3), jnp.float32)
    inputs = dict(
        positions=jnp.eye(3, dtype=jnp.float32), atomic_numbers=jnp.array([8, 1, 1]), cell=BOX.T,
        idx_i=pairs[0], idx_j=pairs[1], cell_offset=offsets,
        idx_i_lr=pairs[0], idx_j_lr=pairs[1], cell_offset_lr=offsets,
        total_charge=jnp.zeros(1, jnp.float32), num_unpaired_electrons=jnp.zeros(1, jnp.float32),
        node_mask=jnp.ones(3, bool), theory_mask=jnp.eye(16, dtype=jnp.float32)[5:6])
    fn = So3lr(model=MODEL)
    assert _precisions(fn, inputs) == {'HIGHEST'}
    assert 'DEFAULT' in _precisions(fn, inputs, setting='default')


def _so3lr(tmp_path, *args):
    run = subprocess.run(['so3lr', *args, '--input', str(ACETONE), '--engine', 'standard', '--no-relax',
                          '--md-cycles', '2', '--md-steps', '2'],
                         cwd=tmp_path, capture_output=True, text=True, env=so3lr_subprocess_env(), timeout=900)
    assert run.returncode == 0, f'so3lr {args[0]} failed:\n{run.stdout[-2000:]}\n{run.stderr[-2000:]}'


@pytest.mark.slow
def test_neighbour_list_engine_state_trajectory_and_restart_dtypes(tmp_path):
    """Default (mixed): float64 state, trajectories in the model's float32. A float32 run's
    checkpoint continues in another ensemble with the float64 state (the loaded arrays are cast)."""
    _so3lr(tmp_path, 'nve', '--output', str(tmp_path / 'a.hdf5'), '--restart-save', str(tmp_path / 'a.npz'))
    assert np.load(tmp_path / 'a.npz')['position'].dtype == np.float64
    with h5py.File(tmp_path / 'a.hdf5') as f:
        assert f['positions'].dtype == np.float32

    _so3lr(tmp_path, 'nve', '--precision', 'float32', '--output', str(tmp_path / 'b.xyz'),
           '--restart-save', str(tmp_path / 'b.npz'))
    assert np.load(tmp_path / 'b.npz')['position'].dtype == np.float32

    _so3lr(tmp_path, 'nvt-langevin', '--output', str(tmp_path / 'c.xyz'),
           '--restart-load', str(tmp_path / 'b.npz'), '--restart-save', str(tmp_path / 'c.npz'))
    c = np.load(tmp_path / 'c.npz')
    assert c['position'].dtype == np.float64 and c['momentum'].dtype == np.float64


def test_restart_into_another_ensemble_gives_jax_arrays_in_the_state_dtype(tmp_path, x64):
    """load_state casts before it raises, so the caller gets device arrays in the run's dtype
    (numpy positions raise on the neighbour lists' padding index)."""
    from so3lr.cli.so3lr_md import RestartInNewEnsembleError, load_state
    path = tmp_path / 'nvt.npz'
    f32 = np.float32
    np.savez(path, position=np.zeros((2, 3), f32), momentum=np.zeros((2, 3), f32), mass=np.ones(2, f32),
             box=np.zeros(1, f32), ensemble='nvt', step=0)
    with pytest.raises(RestartInNewEnsembleError) as err:
        load_state(path_to_load=str(path), ensemble='nve', precision=jnp.float64)
    for key in ('position', 'momentum', 'mass', 'box'):
        value = err.value.loaded_state[key]
        assert isinstance(value, jax.Array) and value.dtype == jnp.float64, key


# so3lr eval and the ASE calculator: `precision` is the model's dtype there too.

MODEL = 'so3lr-tauri-s-2606'


def _near_and_far():
    """Acetone at the origin and the same molecule 400 A away."""
    from ase.io import read
    near = read(ACETONE)
    far = near.copy()
    far.positions += 400.0
    return near, far


def _eval_batch(frames, tmp_path):
    """frames as one padded batch of so3lr eval's model inputs (read back from an extxyz)."""
    from ase.io import write
    from so3lr.mlff.data import AseDataLoaderSparse
    from so3lr.mlff.utils import jraph_utils
    from so3lr.model_config import load_model_config
    from so3lr.model_registry import resolve_model
    write(tmp_path / 'frames.extxyz', frames)
    cutoff = load_model_config(resolve_model(MODEL).dir)['model']['cutoff']
    data, stats = AseDataLoaderSparse(str(tmp_path / 'frames.extxyz')).load(
        cutoff=cutoff, cutoff_lr=12.0, calculate_neighbors_lr=True)
    n = len(data)
    (batch,) = jraph_utils.dynamically_batch_with_lr(
        data, n_node=stats['max_num_of_nodes'] * n + 1, n_edge=stats['max_num_of_edges'] * n + 1,
        n_graph=n + 1, n_pairs=stats['max_num_of_pairs'] * n + 1)
    return jraph_utils.graph_to_batch_fn(*batch)


def test_eval_model_forms_displacements_before_the_cast(tmp_path, x64):
    """so3lr eval's model in float32 around float64 positions: 400 A from the origin the forces are
    the molecule's at the origin, as in MD. Cast to float32 first, the displacements lose that."""
    from so3lr.base_calculator import make_so3lr
    from so3lr.mlff.calculators.potential import cast_float_params
    near, far = _near_and_far()
    inputs = _eval_batch([near, far], tmp_path)
    n = len(near)
    model = jax.jit(make_so3lr(model=MODEL, precision=jnp.float32))

    out = model(inputs)
    forces, energy = np.asarray(out['forces']), np.asarray(out['energy'])
    # the structures' energies summed over their atoms in float64 too, not inside the model
    assert forces.dtype == energy.dtype == np.float64
    assert abs(energy[0] - energy[1]) < 1e-4, energy
    cast_first = np.asarray(model(cast_float_params(inputs, jnp.float32))['forces'])
    moved, moved_cast_first = (np.abs(f[:n] - f[n:2 * n]).max() for f in (forces, cast_first))
    assert moved < 1e-5 < moved_cast_first, (moved, moved_cast_first)


def test_eval_precision_is_the_models_and_predictions_are_saved_unrounded(tmp_path):
    """so3lr eval in float32 computes in float32, and in float64 it saves So3lrCalculator's
    float64 energy, not one rounded to 6 digits. No x64 fixture: eval turns x64 on itself, once
    per process (setup_jax_globals), so a fixture turning it off afterwards would leave it off."""
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import read, write
    from so3lr import So3lrCalculator
    from so3lr.cli.so3lr_eval import evaluate_so3lr_on
    atoms = read(ACETONE)
    atoms.calc = SinglePointCalculator(atoms, energy=0.0, forces=np.zeros((len(atoms), 3)))
    write(tmp_path / 'data.extxyz', atoms)
    saved = {}
    for precision in ('float32', 'float64'):
        evaluate_so3lr_on(str(tmp_path / 'data.extxyz'), model_path=MODEL, precision=precision,
                          targets='energy,forces', engine='standard', save_to=str(tmp_path / f'{precision}.extxyz'))
        saved[precision] = read(tmp_path / f'{precision}.extxyz')
    f32, f64 = (saved[p].arrays['forces_so3lr'] for p in ('float32', 'float64'))
    assert 0 < np.abs(f32 - f64).max() < 1e-3

    atoms.calc = So3lrCalculator(model=MODEL, lr_cutoff=12.0, dtype=np.float64)
    assert abs(saved['float64'].info['energy_so3lr'] - atoms.get_potential_energy()) < 1e-8


def test_jax_md_potential_computes_in_its_dtype(x64):
    """So3lrPotential(dtype=float32) through to_jax_md around float64 positions: a float32 model on
    float64 displacements."""
    from ase.io import read
    from so3lr import So3lrPotential, to_jax_md
    atoms = read(ACETONE)
    R = jnp.asarray(atoms.positions, jnp.float64)
    displacement, _ = space.free()

    def forces(dtype):
        neighbor_fn, neighbor_fn_lr, energy_fn = to_jax_md(
            So3lrPotential(model=MODEL, dtype=dtype), displacement, None, species=jnp.asarray(atoms.numbers),
            disable_cell_list=True, fractional_coordinates=False)
        return jax.jit(jax.grad(energy_fn))(
            R, neighbor=neighbor_fn.allocate(R).idx, neighbor_lr=neighbor_fn_lr.allocate(R).idx)

    f32, f64 = forces(jnp.float32), forces(jnp.float64)
    assert f32.dtype == jnp.float64
    assert 0 < np.abs(f32 - f64).max() < 1e-3


def test_float64_without_x64_raises():
    """JAX truncates float64 to float32 without x64, with a warning only: the ASE calculator and the
    potential refuse it before loading the model, the ASE calculator also precision mixed."""
    from so3lr import So3lrCalculator, So3lrPotential
    with jax.enable_x64(False):
        for make in (So3lrCalculator, So3lrPotential):
            with pytest.raises(ValueError, match='float64 needs'):
                make(model=MODEL, dtype=np.float64)
        with pytest.raises(ValueError, match='float64 needs'):
            So3lrCalculator(model=MODEL, precision='mixed')


def test_ase_calculator_forms_displacements_before_the_cast(x64):
    """So3lrCalculator's default precision, mixed, as in so3lr's MD: 400 A from the origin it gives
    the forces at the origin, in float64; precision float32 does not."""
    from so3lr import So3lrCalculator
    near, far = _near_and_far()

    def forces(**kwargs):
        calc = So3lrCalculator(model=MODEL, **kwargs)
        return [calc.get_forces(atoms) for atoms in (near, far)]

    (f_near, f_far), (g_near, g_far) = forces(), forces(precision='float32')
    assert f_near.dtype == np.float64 and g_near.dtype == np.float32
    with pytest.raises(ValueError, match='contradicts precision'):
        So3lrCalculator(model=MODEL, precision='mixed', dtype=np.float64)
    moved, moved_float32 = np.abs(f_near - f_far).max(), np.abs(g_near - g_far).max()
    assert moved < 1e-5 < moved_float32, (moved, moved_float32)


def test_handle_box_periodic_cart_respects_float32_precision(x64):
    """handle_box('periodic_cart', ..., precision=jnp.float32) returns a float32 box
    even when jax_enable_x64=True."""
    from so3lr.cli.so3lr_md import handle_box

    pos = jnp.zeros((3, 3), dtype=jnp.float32)
    cell = np.diag([20.0, 20.0, 20.0])
    _, box, _, _, frac = handle_box('periodic_cart', pos, cell, precision=jnp.float32)
    assert frac is False
    assert box.dtype == jnp.float32
