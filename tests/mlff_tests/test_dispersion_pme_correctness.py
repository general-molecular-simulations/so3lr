"""Scientific regression tests for the dispersion-PME decomposition."""

import functools

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

try:
    # JAX <= 0.5 exposed this context manager from ``experimental``.
    from jax.experimental import enable_x64 as _enable_x64
except ImportError:
    from jax import enable_x64 as _enable_x64

from ase.units import Bohr, Hartree

from so3lr.mlff.nn.observable.dispersion_ref_data import (
    C6_coef,
    C6_coef_legacy,
    alphas,
)
from so3lr.mlff.nn.observable.observable_sparse import (
    DispersionEnergyKspace,
    DispersionEnergySparse,
    ElectrostaticEnergyKspace,
    _batched_kspace_dispersion,
    _batched_kspace_electrostatic,
    compute_avg_dispersion_coefficients,
    dispersion_tail_correction_energy,
    gamma_cubic_fit,
)


class _OnesC6Head(nn.Module):
    """Deterministic C6 head for comparing model generations."""

    def __call__(self, inputs):
        return {
            'c6_ratios': jnp.ones_like(
                inputs['atomic_numbers'], dtype=inputs['positions'].dtype
            )
        }


class _InputC6Head(nn.Module):
    """Expose deterministic predictions without using dataset C6 labels."""

    def __call__(self, inputs):
        return {'c6_ratios': inputs['predicted_c6_ratios']}


def _real_space_energy_fn(cutoff=6.0, damping=1.0):
    """Return the (legacy) PME real-space residual energy of an H-H pair."""
    module = DispersionEnergySparse(
        prop_keys=None,
        cutoff_lr=cutoff,
        cutoff_lr_damping=damping,
        hirshfeld_ratios=None,
        dispersion_energy_scale=1.0,
        do_dispersion_kspace=True,
        legacy=True,
        neighborlist_format='sparse',
    )

    def energy(distance):
        inputs = {
            'positions': jnp.array([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]]),
            'node_mask': jnp.array([True, True]),
            'idx_i_lr': jnp.array([0, 1]),
            'idx_j_lr': jnp.array([1, 0]),
            'd_ij_lr': jnp.array([distance, distance]),
            'atomic_numbers': jnp.array([1, 1]),
            'k_smearing_disp': jnp.asarray(2.0, dtype=distance.dtype),
            'hirshfeld_ratios': jnp.ones(2, dtype=distance.dtype),
        }
        return jnp.sum(module.apply({}, inputs)['dispersion_energy'])

    return energy


def test_complete_pme_residual_is_value_and_force_continuous_at_cutoff():
    """C6, C8, and C10 must all vanish smoothly with the neighbor pair."""
    with _enable_x64():
        energy_fn = _real_space_energy_fn(cutoff=6.0)
        force_fn = jax.jit(lambda r: -jax.grad(energy_fn)(r))
        energy_fn = jax.jit(energy_fn)
        e = lambda r: float(energy_fn(jnp.asarray(r)))

        step = 0.1
        crossing_fd_force = -(e(6.0 + step) - e(6.0 - step)) / (2 * step)
        fd_step = 1.0e-4
        midpoint_fd_force = -(e(5.5 + fd_step) - e(5.5 - fd_step)) / (2 * fd_step)

        assert abs(e(6.0)) < 1.0e-14
        assert abs(e(6.0 + step)) < 1.0e-14
        assert abs(float(force_fn(jnp.asarray(6.0)))) < 1.0e-13
        assert abs(crossing_fd_force) < 1.0e-6
        npt.assert_allclose(float(force_fn(jnp.asarray(5.5))), midpoint_fd_force,
                            rtol=2.0e-6, atol=1.0e-10)


def _kspace_energies(*, legacy):
    """Return single-graph and batched PME energies for an H-H cell."""
    module = DispersionEnergyKspace(
        prop_keys=None,
        hirshfeld_ratios=None,
        c6_ratios=None if legacy else _OnesC6Head(),
        do_ewald=False,
        interpolation_nodes=4,
        legacy=legacy,
    )
    inputs = {
        'positions': jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        'k_grid_disp': jnp.ones((8, 8, 8)),
        'k_smearing_disp': jnp.asarray(2.0),
        'cell': jnp.eye(3) * 10.0,
        'node_mask': jnp.array([True, True]),
        'atomic_numbers': jnp.array([1, 1]),
    }
    if legacy:
        inputs['hirshfeld_ratios'] = jnp.ones(2)
    else:
        inputs['c6_ratios'] = jnp.ones(2)

    assert jax.eval_shape(module.init, jax.random.key(0), inputs) == {}
    variables = {}
    single = jax.jit(lambda x: jnp.sum(module.apply(variables, x)['dispersion_energy_kspace']))(
        inputs
    )

    batched_inputs = dict(inputs)
    batched_inputs.update({
        'cell': inputs['cell'][None, ...],
        'batch_segments': jnp.zeros(2, dtype=jnp.int32),
        'graph_mask': jnp.array([True]),
    })
    bound_module = module.bind(variables)
    batched = jax.jit(
        lambda x: jnp.sum(_batched_kspace_dispersion(bound_module, x)['dispersion_energy_kspace'])
    )(batched_inputs)
    return float(single), float(batched)


def test_legacy_reciprocal_c6_selection_matches_single_and_batched_paths():
    """Both PME paths scale with the selected generation's H reference C6."""
    # Keep this comparison in float32 even if another test module has globally
    # enabled x64; production batching uses int32 segment indices, and the
    # coefficient-selection signal is much larger than float32 roundoff.
    with _enable_x64(False):
        legacy_single, legacy_batched = _kspace_energies(legacy=True)
        v2_single, v2_batched = _kspace_energies(legacy=False)

    expected_ratio = C6_coef_legacy[0] / C6_coef[0]
    npt.assert_allclose(legacy_single, legacy_batched, rtol=2.0e-6, atol=1.0e-9)
    npt.assert_allclose(v2_single, v2_batched, rtol=2.0e-6, atol=1.0e-9)
    npt.assert_allclose(
        legacy_single / v2_single, expected_ratio, rtol=2.0e-6, atol=1.0e-9
    )


def _heteronuclear_kspace_case(*, do_ewald, grid_size):
    """Build one triclinic H-O reference case for either reciprocal solver."""
    module = DispersionEnergyKspace(
        prop_keys=None,
        hirshfeld_ratios=None,
        c6_ratios=_InputC6Head(),
        do_ewald=do_ewald,
        interpolation_nodes=4,
        legacy=False,
    )
    inputs = {
        'positions': jnp.array([[0.2, 0.3, 0.4], [1.7, 0.8, 0.6]]),
        'k_grid_disp': jnp.ones((grid_size, grid_size, grid_size)),
        'k_smearing_disp': jnp.asarray(2.0),
        'cell': jnp.array([[9.0, 0.4, 0.1], [0.0, 8.5, 0.3], [0.0, 0.0, 8.0]]),
        'node_mask': jnp.array([True, True]),
        'atomic_numbers': jnp.array([1, 8]),
        'predicted_c6_ratios': jnp.array([0.8, 1.3]),
    }
    return module, {}, inputs


def _energy_and_forces(per_atom, positions):
    """Per-atom energies and forces via a single fused value_and_grad JIT."""
    def neg_total(p):
        energies = per_atom(p)
        return -jnp.sum(energies), energies

    (_, energies), forces = jax.jit(jax.value_and_grad(neg_total, has_aux=True))(positions)
    return energies, forces


def _single_energy_and_forces(module, variables, inputs):
    """Single-graph reciprocal module."""
    return _energy_and_forces(
        lambda p: module.apply(variables, {**inputs, 'positions': p})['dispersion_energy_kspace'],
        inputs['positions'],
    )


@functools.lru_cache(maxsize=None)
def _batched_val_and_grads_fn(do_ewald, grid_size):
    """Cached fused batched (energies, forces, dE/dc6) solver per solver & grid."""
    module = DispersionEnergyKspace(
        prop_keys=None,
        hirshfeld_ratios=None,
        c6_ratios=_InputC6Head(),
        do_ewald=do_ewald,
        interpolation_nodes=4,
        legacy=False,
    )
    bound_module = module.bind({})

    @jax.jit
    def fn(positions, c6, inputs):
        def neg_total(p, c):
            energies = _batched_kspace_dispersion(
                bound_module, {**inputs, 'positions': p, 'predicted_c6_ratios': c}
            )['dispersion_energy_kspace']
            return -jnp.sum(energies), energies

        (_, energies), (forces, neg_c6_grad) = jax.value_and_grad(
            neg_total, argnums=(0, 1), has_aux=True
        )(positions, c6)
        return energies, forces, -neg_c6_grad

    return fn


def _batched_energy_and_grads(do_ewald, grid_size, inputs):
    """Batched (vmapped) reciprocal energies, forces, and C6 gradients."""
    return _batched_val_and_grads_fn(do_ewald, grid_size)(
        inputs['positions'], inputs['predicted_c6_ratios'], inputs
    )


def test_pme_matches_ewald_reference_for_heteronuclear_cell():
    """Converged PME must match an independently evaluated Ewald sum."""
    with _enable_x64(False):
        pme_energy, pme_forces = _single_energy_and_forces(
            *_heteronuclear_kspace_case(do_ewald=False, grid_size=32))
        ewald_energy, ewald_forces = _single_energy_and_forces(
            *_heteronuclear_kspace_case(do_ewald=True, grid_size=32))

    npt.assert_allclose(jnp.sum(pme_energy), jnp.sum(ewald_energy), rtol=2.0e-4, atol=1.0e-9)
    relative_force_error = (
        jnp.linalg.norm(pme_forces - ewald_forces) / jnp.linalg.norm(ewald_forces))
    assert float(relative_force_error) < 3.0e-3


@pytest.mark.parametrize('do_ewald', [False, True], ids=['pme', 'ewald'])
def test_mixed_periodicity_batch_is_finite_and_matches_single_graph(do_ewald):
    """Zero cells for non-PBC/padding graphs must never reach the solver."""
    with _enable_x64(False):
        module, variables, single = _heteronuclear_kspace_case(
            do_ewald=do_ewald, grid_size=8)
        single_energies, single_forces = _single_energy_and_forces(
            module, variables, single)

        # Graph 0 is periodic H-O, graph 1 a real non-periodic C atom, graph 2
        # jraph-style padding (unified 4N, 3G batch shape). Both skipped graphs
        # carry singular zero cells.
        batched = {
            **single,
            'positions': jnp.concatenate([
                single['positions'], jnp.array([[0.5, 0.6, 0.7], [0.0, 0.0, 0.0]])]),
            'cell': jnp.stack([single['cell'], jnp.zeros((3, 3)), jnp.zeros((3, 3))]),
            'node_mask': jnp.array([True, True, True, False]),
            'atomic_numbers': jnp.array([1, 8, 6, 1]),
            'predicted_c6_ratios': jnp.array([0.8, 1.3, 1.1, 0.0]),
            'batch_segments': jnp.array([0, 0, 1, 2], dtype=jnp.int32),
            'graph_mask': jnp.array([True, True, False]),
        }
        energies, forces, _ = _batched_energy_and_grads(do_ewald, 8, batched)

    assert np.all(np.isfinite(np.asarray(energies)))
    assert np.all(np.isfinite(np.asarray(forces)))
    npt.assert_allclose(energies[:2], single_energies, rtol=3.0e-6, atol=1.0e-9)
    npt.assert_allclose(forces[:2], single_forces, rtol=3.0e-5, atol=2.0e-8)
    npt.assert_array_equal(np.asarray(energies[2:]), np.zeros(2))
    npt.assert_array_equal(np.asarray(forces[2:]), np.zeros((2, 3)))


@pytest.mark.parametrize('do_ewald', [False, True], ids=['pme', 'ewald'])
def test_explicit_vacuum_flags_override_a_nonzero_batch_cell(do_ewald):
    """Keeping a vacuum box must not enable reciprocal-space interactions."""
    with _enable_x64(False):
        _, _, single = _heteronuclear_kspace_case(do_ewald=do_ewald, grid_size=8)
        batched = {
            **single,
            'positions': jnp.concatenate([single['positions'], jnp.zeros((2, 3))]),
            'cell': jnp.stack([single['cell'], jnp.zeros((3, 3)), jnp.zeros((3, 3))]),
            'pbc': jnp.zeros((3, 3), dtype=bool),
            'node_mask': jnp.array([True, True, False, False]),
            'atomic_numbers': jnp.array([1, 8, 0, 0]),
            'predicted_c6_ratios': jnp.array([0.8, 1.3, 0.0, 0.0]),
            'batch_segments': jnp.array([0, 0, 1, 2], dtype=jnp.int32),
            'graph_mask': jnp.array([True, False, False]),
        }
        energies, forces, _ = _batched_energy_and_grads(do_ewald, 8, batched)

    npt.assert_array_equal(energies, np.zeros(4))
    npt.assert_array_equal(forces, np.zeros((4, 3)))


@pytest.mark.parametrize('do_ewald', [False, True], ids=['pme', 'ewald'])
def test_padded_reciprocal_dispersion_has_finite_c6_gradients(do_ewald):
    """Training differentiates predicted C6 values as well as positions."""
    with _enable_x64(False):
        _, _, single = _heteronuclear_kspace_case(do_ewald=do_ewald, grid_size=8)
        # Same (4N, 3G) padded shape as mixed-periodicity to reuse the compiled program.
        batched = {
            **single,
            'positions': jnp.concatenate([single['positions'], jnp.zeros((2, 3))]),
            'cell': jnp.stack([single['cell'], jnp.zeros((3, 3)), jnp.zeros((3, 3))]),
            'atomic_numbers': jnp.array([1, 8, 0, 0]),
            'predicted_c6_ratios': jnp.array([0.8, 1.3, 0.0, 0.0]),
            'node_mask': jnp.array([True, True, False, False]),
            'batch_segments': jnp.array([0, 0, 1, 2], dtype=jnp.int32),
            'graph_mask': jnp.array([True, False, False]),
        }
        _, _, gradient = _batched_energy_and_grads(do_ewald, 8, batched)
    assert np.all(np.isfinite(np.asarray(gradient)))
    npt.assert_array_equal(np.asarray(gradient[2:]), np.zeros(2))
    assert np.all(np.asarray(gradient[:2]) != 0.0)


def test_compute_avg_dispersion_coefficients_matches_manual_pair_average():
    """compute_avg_dispersion_coefficients matches independent reference values and manual N x N average."""
    with _enable_x64():
        # Hard-coded independent reference values for single-species H (z=[1], h=1, c6r=1)
        # and an O-H heteronuclear pair (z=[8, 1], h=[0.9, 0.8], c6r=[1.1, 0.7]).
        c6_h, c8_h, c10_h = compute_avg_dispersion_coefficients(
            jnp.array([1], dtype=jnp.int32),
            jnp.array([1.0], dtype=jnp.float64),
            jnp.array([1.0], dtype=jnp.float64),
        )
        npt.assert_allclose(float(c6_h), 6.916624000000, rtol=1e-9, atol=1e-12)
        npt.assert_allclose(float(c8_h), 93.356395753209, rtol=1e-9, atol=1e-12)
        npt.assert_allclose(float(c10_h), 1543.583310201117, rtol=1e-9, atol=1e-12)

        c6_oh, c8_oh, c10_oh = compute_avg_dispersion_coefficients(
            jnp.array([8, 1], dtype=jnp.int32),
            jnp.array([0.9, 0.8], dtype=jnp.float64),
            jnp.array([1.1, 0.7], dtype=jnp.float64),
        )
        npt.assert_allclose(float(c6_oh), 10.851676508661, rtol=1e-9, atol=1e-12)
        npt.assert_allclose(float(c8_oh), 143.965849459993, rtol=1e-9, atol=1e-12)
        npt.assert_allclose(float(c10_oh), 2341.954870194661, rtol=1e-9, atol=1e-12)

        z = jnp.array([8, 1, 1], dtype=jnp.int32)
        h = jnp.array([0.92, 0.78, 0.85], dtype=jnp.float64)
        c6r = jnp.array([1.15, 0.65, 0.72], dtype=jnp.float64)

        c6_avg, c8_avg, c10_avg = compute_avg_dispersion_coefficients(z, h, c6r)

        # Manual N x N sum over all ordered pairs (i, j), including self pairs i == j.
        alpha_i = np.asarray(alphas, dtype=np.float64)[np.asarray(z) - 1] * np.asarray(h)
        c6_i = np.asarray(C6_coef, dtype=np.float64)[np.asarray(z) - 1] * np.asarray(c6r)
        ai = alpha_i[:, None]
        aj = alpha_i[None, :]
        ci = c6_i[:, None]
        cj = c6_i[None, :]
        a_ij = 0.5 * (ai + aj)
        c6_ij = 2.0 * ci * cj * ai * aj / (ai ** 2 * cj + aj ** 2 * ci)
        gamma_ij = np.asarray(gamma_cubic_fit(jnp.asarray(a_ij.ravel(), dtype=jnp.float64))).reshape(a_ij.shape)
        c8_ij = 5.0 / gamma_ij * c6_ij
        c10_ij = 245.0 / 8.0 / (gamma_ij ** 2) * c6_ij

        npt.assert_allclose(c6_avg, np.mean(c6_ij), rtol=1e-12, atol=1e-14)
        npt.assert_allclose(c8_avg, np.mean(c8_ij), rtol=1e-12, atol=1e-14)
        npt.assert_allclose(c10_avg, np.mean(c10_ij), rtol=1e-12, atol=1e-14)


def test_dispersion_tail_correction_formula_scaling_and_pressure_grad():
    """Tail correction matches analytical formula, 1/V & 1/r_c^3 scaling, and pressure gradient."""
    with _enable_x64():
        n_atoms = 12
        c6_avg = jnp.asarray(18.5, dtype=jnp.float64)
        c8_avg = jnp.asarray(210.0, dtype=jnp.float64)
        c10_avg = jnp.asarray(3400.0, dtype=jnp.float64)
        zero = jnp.asarray(0.0, dtype=jnp.float64)
        r_c = 10.0
        box_diag = jnp.array([15.0, 16.0, 18.0], dtype=jnp.float64)
        box_mat = jnp.diag(box_diag)

        tail_vg = jax.jit(
            jax.value_and_grad(
                lambda b, c6, c8, c10, ron, roff: dispersion_tail_correction_energy(
                    b, n_atoms, c6, c8, c10, r_on=ron, r_off=roff
                )
            )
        )

        # Narrow switching width approaches the sharp-cutoff analytical C6 formula:
        # E_tail = -(2/3) * pi * N^2 * C6_avg / (V_bohr * r_c_bohr^3) * Hartree
        e_sharp, _ = tail_vg(
            box_diag, c6_avg, zero, zero, jnp.asarray(r_c - 1e-5), jnp.asarray(r_c)
        )
        v_bohr = float(jnp.prod(box_diag)) / (Bohr ** 3)
        r_c_bohr = r_c / Bohr
        expected_c6_only = (
            -(2.0 / 3.0) * np.pi * (n_atoms ** 2) * float(c6_avg) / (v_bohr * r_c_bohr ** 3) * Hartree
        )
        npt.assert_allclose(float(e_sharp), expected_c6_only, rtol=1e-5, atol=1e-12)
        assert float(e_sharp) < 0.0

        # 1D diagonal box and 2D diagonal matrix agree identically; 1D grad matches -E/L_k.
        r_on_j, r_off_j = jnp.asarray(8.0), jnp.asarray(10.0)
        e_1d, grad_d = tail_vg(box_diag, c6_avg, c8_avg, c10_avg, r_on_j, r_off_j)
        e_2d, _ = tail_vg(box_mat, c6_avg, c8_avg, c10_avg, r_on_j, r_off_j)
        npt.assert_allclose(e_1d, e_2d, rtol=1e-14, atol=1e-14)
        npt.assert_allclose(grad_d, -e_1d / box_diag, rtol=1e-12, atol=1e-14)

        # Exact 1/V volume scaling (box lengths * s => V * s^3 => E * s^-3).
        s = 1.3
        e_scaled_v, _ = tail_vg(box_diag * s, c6_avg, c8_avg, c10_avg, r_on_j, r_off_j)
        npt.assert_allclose(e_scaled_v, e_1d / (s ** 3), rtol=1e-12, atol=1e-14)

        # Exact 1/r_c^3 cutoff scaling for C6-only (including scale-invariant switching region).
        alpha_r = 1.4
        e_c6_base, _ = tail_vg(box_diag, c6_avg, zero, zero, r_on_j, r_off_j)
        e_c6_scaled_r, _ = tail_vg(
            box_diag, c6_avg, zero, zero, r_on_j * alpha_r, r_off_j * alpha_r
        )
        npt.assert_allclose(e_c6_scaled_r, e_c6_base / (alpha_r ** 3), rtol=1e-12, atol=1e-14)

        # Analytical gradient w.r.t. 2D triclinic box matches dE_tail/dH = -E_tail * H^{-T}
        # and hydrostatic pressure P_tail = -dE_tail/dV = E_tail / V.
        triclinic = jnp.array(
            [[14.0, 1.2, 0.3], [0.0, 15.0, 0.7], [0.0, 0.0, 16.0]], dtype=jnp.float64
        )
        e_tri, grad_tri = tail_vg(triclinic, c6_avg, c8_avg, c10_avg, r_on_j, r_off_j)
        npt.assert_allclose(grad_tri, -e_tri * jnp.linalg.inv(triclinic).T, rtol=1e-12, atol=1e-14)
        v_tri = jnp.abs(jnp.linalg.det(triclinic))
        p_from_virial = -jnp.sum(triclinic * grad_tri) / (3.0 * v_tri)
        npt.assert_allclose(p_from_virial, e_tri / v_tri, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize('kspace_method', ['pme', 'ewald'])
def test_batched_kspace_electrostatic_matches_single_and_masks_nonperiodic(kspace_method):
    """_batched_kspace_electrostatic matches single-graph on PBC and zeroes non-PBC/padding."""
    with _enable_x64(False):
        module = ElectrostaticEnergyKspace(
            prop_keys=None,
            partial_charges=None,
            kspace_method=kspace_method,
            interpolation_nodes=4,
        )
        cell = jnp.array([[9.0, 0.4, 0.1], [0.0, 8.5, 0.3], [0.0, 0.0, 8.0]], dtype=jnp.float32)
        single = {
            'positions': jnp.array([[0.2, 0.3, 0.4], [1.7, 0.8, 0.6]], dtype=jnp.float32),
            'partial_charges': jnp.array([0.6, -0.6], dtype=jnp.float32),
            'k_grid': jnp.ones((8, 8, 8), dtype=jnp.float32),
            'k_smearing': jnp.asarray(2.0, dtype=jnp.float32),
            'cell': cell,
            'node_mask': jnp.array([True, True]),
        }

        single_e, single_f = _energy_and_forces(
            lambda p: module.apply({}, {**single, 'positions': p})['electrostatic_energy_kspace'],
            single['positions'],
        )

        # Graph 0: periodic dipole; graph 1: real non-periodic atom (zero cell); graph 2: padding.
        batched = {
            **single,
            'positions': jnp.concatenate([
                single['positions'],
                jnp.array([[0.5, 0.6, 0.7], [0.0, 0.0, 0.0]], dtype=jnp.float32),
            ]),
            'partial_charges': jnp.array([0.6, -0.6, 0.5, 0.0], dtype=jnp.float32),
            'cell': jnp.stack([cell, jnp.zeros((3, 3), dtype=jnp.float32), jnp.zeros((3, 3), dtype=jnp.float32)]),
            'pbc': jnp.array([[True, True, True], [False, False, False], [False, False, False]]),
            'node_mask': jnp.array([True, True, True, False]),
            'batch_segments': jnp.array([0, 0, 1, 2], dtype=jnp.int32),
            'graph_mask': jnp.array([True, True, False]),
        }
        bound_module = module.bind({})

        @jax.jit
        def _batched_e_and_f(positions, pbc_flags):
            def neg_total(p):
                e = _batched_kspace_electrostatic(
                    bound_module, {**batched, 'positions': p, 'pbc': pbc_flags}
                )['electrostatic_energy_kspace']
                return -jnp.sum(e), e
            (_, e), f = jax.value_and_grad(neg_total, has_aux=True)(positions)
            return e, f

        batched_e, batched_f = _batched_e_and_f(batched['positions'], batched['pbc'])
        assert np.all(np.isfinite(np.asarray(batched_e)))
        assert np.all(np.isfinite(np.asarray(batched_f)))
        npt.assert_allclose(batched_e[:2], single_e, rtol=3e-5, atol=1e-6)
        npt.assert_allclose(batched_f[:2], single_f, rtol=3e-5, atol=1e-6)
        npt.assert_array_equal(np.asarray(batched_e[2:]), np.zeros(2))
        npt.assert_array_equal(np.asarray(batched_f[2:]), np.zeros((2, 3)))

        # Explicit pbc=False zeroes even a non-zero cell (reuses same compiled program!).
        vacuum_e, vacuum_f = _batched_e_and_f(batched['positions'], jnp.zeros((3, 3), dtype=bool))
        npt.assert_array_equal(np.asarray(vacuum_e), np.zeros(4))
        npt.assert_array_equal(np.asarray(vacuum_f), np.zeros((4, 3)))
