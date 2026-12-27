"""
Test observable gradients and Jacobians against finite differences.

``<observable>_grad`` and ``<observable>_jac`` are derivatives with respect to
the position of each atom in ``output_atom_indices``, computed by writing that
atom's position back into the full position array
(``calculate_obs_grads`` in so3lr/mlff/calculators/ase_calculator.py). A wrong
index or mask there still returns arrays of the right shape, so the check is
against central finite differences of the plain observables, for a
non-contiguous selection of atoms.
"""

import jax
jax.config.update("jax_enable_x64", True)

import copy
import numpy as np
import numpy.testing as npt
import pathlib
import pytest
from ase.io import read
from so3lr.mlff.calculators.ase_calculator import AseCalculatorSparse
from so3lr.model_registry import resolve_model

# Original/legacy SO3LR model, resolved via the registry so the test is
# decoupled from the on-disk layout (the model now lives under models/so3lr).
MODEL_DIR = resolve_model('so3lr').dir

# Scalar observables (summed over atoms) checked through '<name>_grad', and
# per-atom observables checked through '<name>_jac'.
GRAD_OBSERVABLES = ['nn_energy', 'electrostatic_energy', 'dispersion_energy']
JAC_OBSERVABLES = ['partial_charges', 'hirshfeld_ratios']
# Observable -> the calculator key holding its derivative.
DERIVATIVE_KEYS = {**{o: f'{o}_grad' for o in GRAD_OBSERVABLES},
                   **{o: f'{o}_jac' for o in JAC_OBSERVABLES}}

# Non-contiguous on purpose: a mask that assumed a contiguous range, or dropped
# the index altogether, would put atom 0's derivative under atom 2.
OUTPUT_ATOM_INDICES = [0, 2]

# Finite-difference step and tolerances, carried over from the per-observable
# tests this one replaced.
EPS = 1e-4
RTOL = 1e-3
ATOL = 1e-5


def get_package_dir():
    """Return the package directory path."""
    return pathlib.Path(__file__).parent.parent.resolve()


@pytest.fixture
def package_dir():
    """Fixture providing the package directory path."""
    return get_package_dir()


def _calculator(observables, **kwargs):
    return AseCalculatorSparse.create_from_workdir(
        workdir=MODEL_DIR,
        lr_cutoff=12.,
        dispersion_energy_cutoff_lr_damping=2.,
        from_file=True,
        dtype=np.float64,
        has_aux=True,
        observables=observables,
        **kwargs
    )


def _observables_at(atoms, calc, positions):
    """The calculator's observables for `atoms` moved to `positions`."""
    atoms.set_positions(positions)
    atoms.calc = calc
    _ = atoms.get_potential_energy()
    # A copy: the same calculator is called again for the next displacement.
    return copy.deepcopy(calc.results['aux'])


@pytest.mark.parametrize('name', ['acetone'])
def test_gradients_and_jacobians_match_finite_differences(name: str, package_dir):
    """Every derivative observable, for every selected atom, against central differences.

    ``<name>_grad`` is the gradient of the observable summed over atoms;
    ``<name>_jac`` is the (n_atoms, 3) Jacobian of all per-atom values with
    respect to the selected atom's position.
    """
    atoms = read(package_dir / f'tests/test_data/{name}.xyz')
    atoms.cell = None
    atoms.pbc = False
    n_atoms = len(atoms)
    positions = atoms.get_positions().copy()

    calc_derivatives = _calculator(list(DERIVATIVE_KEYS.values()),
                                   output_atom_indices=OUTPUT_ATOM_INDICES)
    analytical = _observables_at(atoms, calc_derivatives, positions)

    # Plain observables: the reference values and the finite differences.
    calc_plain = _calculator(list(DERIVATIVE_KEYS))
    reference = _observables_at(atoms, calc_plain, positions)

    numerical = {idx: {o: np.zeros((n_atoms, 3) if o in JAC_OBSERVABLES else 3)
                       for o in DERIVATIVE_KEYS}
                 for idx in OUTPUT_ATOM_INDICES}
    for idx in OUTPUT_ATOM_INDICES:
        for dim in range(3):
            plus, minus = positions.copy(), positions.copy()
            plus[idx, dim] += EPS
            minus[idx, dim] -= EPS
            obs_plus = _observables_at(atoms, calc_plain, plus)
            obs_minus = _observables_at(atoms, calc_plain, minus)
            for o in GRAD_OBSERVABLES:
                numerical[idx][o][dim] = (
                    np.sum(obs_plus[o]) - np.sum(obs_minus[o])) / (2 * EPS)
            for o in JAC_OBSERVABLES:
                numerical[idx][o][:, dim] = (
                    np.array(obs_plus[o]) - np.array(obs_minus[o])) / (2 * EPS)
    atoms.set_positions(positions)

    for o, key in DERIVATIVE_KEYS.items():
        assert key in analytical, f"{key} not found in observables"
        derivatives = analytical[key]
        # Only the requested atoms, keyed by their index.
        assert sorted(derivatives) == OUTPUT_ATOM_INDICES, (
            f"{key}: expected entries for atoms {OUTPUT_ATOM_INDICES}, got {sorted(derivatives)}"
        )
        for idx in OUTPUT_ATOM_INDICES:
            value, derivative = derivatives[idx]
            # The value reported next to the derivative is the selected atom's own.
            npt.assert_allclose(
                value, np.array(reference[o])[idx], rtol=RTOL, atol=ATOL,
                err_msg=f"{key} value mismatch for {name}, atom {idx}"
            )
            npt.assert_allclose(
                np.array(derivative),
                numerical[idx][o],
                rtol=RTOL,
                atol=ATOL,
                err_msg=f"{key} mismatch for {name}, atom {idx}"
            )


def test_coulomb_kernels_have_finite_zero_value_and_gradients_at_zero_distance():
    """All six pairwise coulomb_* kernels return 0.0 and finite zero gradients at rij == 0."""
    import jax.numpy as jnp
    from so3lr.mlff.nn.observable.observable_sparse import (
        coulomb_bare,
        coulomb_erf,
        coulomb_erf_shifted_force_smooth,
        coulomb_erf_shifted_force_smooth_nosigma,
        coulomb_erf_shifted_force_smooth_pme,
        coulomb_erf_shifted_force_smooth_pme_nosigma,
    )

    q = jnp.array([0.5, -0.5, 0.25], dtype=jnp.float64)
    rij = jnp.array([0.0, 2.0, 0.0], dtype=jnp.float64)
    idx_i = jnp.array([0, 0, 2], dtype=jnp.int32)
    idx_j = jnp.array([1, 1, 2], dtype=jnp.int32)
    ke = 14.399645351950548

    cases = [
        ('bare', lambda q_, r_: coulomb_bare(q_, r_, idx_i, idx_j, ke=ke)),
        ('erf_nocut', lambda q_, r_: coulomb_erf(q_, r_, idx_i, idx_j, ke=ke, sigma=4.0)),
        ('erf_cut', lambda q_, r_: coulomb_erf(q_, r_, idx_i, idx_j, ke=ke, sigma=4.0, cutoff=2.0)),
        ('pme', lambda q_, r_: coulomb_erf_shifted_force_smooth_pme(
            q_, r_, idx_i, idx_j, ke=ke, sigma=4.0, cutoff=10.0, cuton=4.5, smearing=2.0)),
        ('pme_nosigma', lambda q_, r_: coulomb_erf_shifted_force_smooth_pme_nosigma(
            q_, r_, idx_i, idx_j, ke=ke, sigma=4.0, cutoff=10.0, cuton=4.5, smearing=2.0)),
        ('smooth', lambda q_, r_: coulomb_erf_shifted_force_smooth(
            q_, r_, idx_i, idx_j, ke=ke, sigma=4.0, cutoff=10.0, cuton=4.5)),
        ('smooth_nosigma', lambda q_, r_: coulomb_erf_shifted_force_smooth_nosigma(
            q_, r_, idx_i, idx_j, ke=ke, sigma=4.0, cutoff=10.0, cuton=4.5)),
    ]

    for name, fn in cases:
        vals = fn(q, rij)
        assert np.all(np.isfinite(vals)), f'{name} produced non-finite values: {vals}'
        assert float(vals[0]) == 0.0 and float(vals[2]) == 0.0, f'{name} non-zero at r=0: {vals}'

        dq, dr = jax.grad(lambda q_, r_: jnp.sum(fn(q_, r_)), argnums=(0, 1))(q, rij)
        assert np.all(np.isfinite(dq)), f'{name} produced non-finite dq: {dq}'
        assert np.all(np.isfinite(dr)), f'{name} produced non-finite dr: {dr}'
        assert float(dr[0]) == 0.0 and float(dr[2]) == 0.0, f'{name} non-zero dr at r=0: {dr}'


def test_dispersion_pme_lr_r_float32_accuracy_and_lr_k2_at_zero():
    """Dispersion PME lr_r avoids float32 cancellation at small r, lr_k2 has finite
    value and gradient at k2 == 0, and DispersionEnergySparse keeps accurate float32
    gradients at short range."""
    import jax.numpy as jnp
    from so3lr.mlff.nn.observable.observable_sparse import DispersionEnergySparse, c6_raw_potential

    pot = c6_raw_potential()
    sm64, sm32 = jnp.float64(2.0), jnp.float32(2.0)

    rs = (0.0, 0.2, 0.3, 0.5, 1.0, 3.0)
    lr_r_vg64 = jax.jit(jax.vmap(jax.value_and_grad(lambda d: pot.lr_r(sm64, d))))
    lr_r_vg32 = jax.jit(jax.vmap(jax.value_and_grad(lambda d: pot.lr_r(sm32, d))))
    vs64, gs64 = lr_r_vg64(jnp.asarray(rs, dtype=jnp.float64))
    vs32, gs32 = lr_r_vg32(jnp.asarray(rs, dtype=jnp.float32))

    for r, v64, g64, v32, g32 in zip(
        rs, np.asarray(vs64), np.asarray(gs64), np.asarray(vs32), np.asarray(gs32)
    ):
        v64, g64, v32, g32 = float(v64), float(g64), float(v32), float(g32)
        assert np.isfinite(v32) and np.isfinite(g32)
        assert v32 == pytest.approx(v64, rel=1e-5, abs=1e-10)
        if r == 0.0:
            assert g32 == 0.0 and g64 == 0.0
        else:
            assert np.sign(g32) == np.sign(g64)
            assert g32 == pytest.approx(g64, rel=1e-5, abs=1e-10)

    lr_k2_vg64 = jax.jit(jax.vmap(jax.value_and_grad(lambda k: pot.lr_k2(sm64, k))))
    lr_k2_vg32 = jax.jit(jax.value_and_grad(lambda k: pot.lr_k2(sm32, k)))
    (v0_64, v_eps_64), (g0_64, g_eps_64) = lr_k2_vg64(jnp.array([0.0, 1e-12], dtype=jnp.float64))
    v0_64, v_eps_64 = float(v0_64), float(v_eps_64)
    g0_64, g_eps_64 = float(g0_64), float(g_eps_64)
    assert np.isfinite(v0_64) and np.isfinite(g0_64)
    assert v0_64 == pytest.approx(v_eps_64, rel=1e-10)
    assert g0_64 == pytest.approx(g_eps_64, rel=1e-5)

    v0_32, g0_32 = lr_k2_vg32(jnp.float32(0.0))
    v0_32, g0_32 = float(v0_32), float(g0_32)
    assert np.isfinite(v0_32) and np.isfinite(g0_32)
    assert v0_32 == pytest.approx(v0_64, rel=1e-6)
    assert g0_32 == pytest.approx(g0_64, rel=1e-6)

    disp_mod = DispersionEnergySparse(
        prop_keys=None,
        hirshfeld_ratios=None,
        cutoff_lr=10.0,
        cutoff_lr_damping=2.0,
        dispersion_energy_scale=1.0,
        do_dispersion_kspace=True,
        legacy=True,
    )

    def _disp_energy(r_val, dt):
        inp = dict(
            node_mask=jnp.array([True, True]),
            idx_i_lr=jnp.array([0, 1], dtype=jnp.int32),
            idx_j_lr=jnp.array([1, 0], dtype=jnp.int32),
            d_ij_lr=jnp.array([r_val, r_val], dtype=dt),
            atomic_numbers=jnp.array([6, 6], dtype=jnp.int32),
            hirshfeld_ratios=jnp.array([1.0, 1.0], dtype=dt),
            k_smearing_disp=jnp.asarray(2.0, dtype=dt),
        )
        return jnp.sum(disp_mod.apply({}, inp)['dispersion_energy'])

    g_disp_64 = float(jax.jit(jax.grad(lambda d: _disp_energy(d, jnp.float64)))(jnp.float64(0.3)))
    g_disp_32 = float(jax.jit(jax.grad(lambda d: _disp_energy(d, jnp.float32)))(jnp.float32(0.3)))
    assert np.isfinite(g_disp_32) and np.sign(g_disp_32) == np.sign(g_disp_64)
    assert g_disp_32 == pytest.approx(g_disp_64, rel=1e-4, abs=1e-7)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
