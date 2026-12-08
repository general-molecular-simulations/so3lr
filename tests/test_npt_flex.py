"""Test flexible cell NPT (anisotropic/semi-isotropic/isotropic coupling).

The anisotropic mode is rejected by the CLI and by create_npt_nhc_fn
(tests/test_npt_coupling_safety.py), so its case here only checks the jax-md
integrator and runs with --full.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pathlib
import pytest

from ase.io import read
from jax_md import space, simulate, units

from so3lr.mlff.calculators.potential import PotentialSparse
from so3lr.model_registry import resolve_model

jax.config.update('jax_enable_x64', True)

PACKAGE_DIR = pathlib.Path(__file__).parent.parent.resolve()
# 'sv2j_b128_l3nnn_2_nano_lr_full_2' was the dev name for the current v2 M lineage.
# Resolve via the registry so the test is runnable from a clean checkout/install.
_SPEC = resolve_model('so3lr-tauri-m')
MODEL_DIR, MODEL_FROM_FILE = _SPEC.dir, _SPEC.from_file


def _setup_system():
    """Load water_64 system and create energy function."""
    mol = read(PACKAGE_DIR / 'tests' / 'test_data' / 'water_64.xyz')
    cell = jnp.array(np.diag(mol.get_cell()))
    species = jnp.array(mol.get_atomic_numbers())
    masses = jnp.array(mol.get_masses())

    # Use fractional coordinates
    displacement, shift = space.periodic_general(cell, fractional_coordinates=True)
    positions = jnp.array(mol.get_positions()) / cell

    mlff_potential = PotentialSparse.create_from_workdir(
        MODEL_DIR,
        from_file=MODEL_FROM_FILE,
        long_range_kwargs=dict(
            cutoff_lr=10.0,
            dispersion_energy_cutoff_lr_damping=2.0,
            neighborlist_format_lr='ordered_sparse'
        ),
        dtype=jnp.float64
    )

    from jax_md import partition
    neighbor_fn = partition.neighbor_list(
        displacement, cell, r_cutoff=mlff_potential.cutoff,
        capacity_multiplier=1.25, buffer_size_multiplier=1.25,
        fractional_coordinates=True,
        format=partition.NeighborListFormat(1),
        disable_cell_list=True,
    )
    neighbor_fn_lr = partition.neighbor_list(
        displacement, cell, r_cutoff=mlff_potential.long_range_cutoff,
        capacity_multiplier=1.25, buffer_size_multiplier=1.25,
        fractional_coordinates=True,
        format=partition.NeighborListFormat(2),
        disable_cell_list=True,
    )

    from so3lr.jaxmd_utils import neighbor_list_featurizer
    featurizer = neighbor_list_featurizer(
        displacement, species, total_charge=0., precision=jnp.float64,
        fractional_coordinates=True,
    )

    def energy_fn(R, neighbor, neighbor_lr, **kwargs):
        graph = featurizer(R, neighbor, neighbor_lr, **kwargs)
        return mlff_potential(graph).sum()

    nbrs = neighbor_fn.allocate(positions, box=cell)
    nbrs_lr = neighbor_fn_lr.allocate(positions, box=cell)

    return energy_fn, shift, positions, cell, masses, species, nbrs, nbrs_lr


@pytest.fixture(scope='module')
def water_system():
    """The water_64 system, built (model loaded) once for every coupling mode.

    The energy function is jitted here, not each integrator step: every
    coupling mode builds a different step, so a jitted step would compile
    three times to run two steps each, while the shared jitted energy (and its
    gradient) compiles once and serves all modes.
    """
    energy_fn, *rest = _setup_system()
    return (jax.jit(energy_fn), *rest)


@pytest.mark.parametrize('coupling', [
    'isotropic',
    'semi-isotropic',
    pytest.param('anisotropic', marks=pytest.mark.slow),
])
def test_npt_flex_coupling_modes(coupling, water_system):
    """Test that NPT flex runs without error for each coupling mode."""
    energy_fn, shift, positions, cell, masses, species, nbrs, nbrs_lr = water_system

    # Unit conversion (jax-md metal units)
    unit_system = units.metal_unit_system()
    dt = 0.5e-3 * unit_system['time']  # 0.5 fs in ps -> jax-md units
    kT = 300.0 * unit_system['temperature']
    P = 1.0 * unit_system['pressure']

    init_fn, apply_fn = simulate.npt_nose_hoover_flex(
        energy_fn,
        shift,
        dt=dt,
        pressure=P,
        kT=kT,
        coupling=coupling,
        barostat_kwargs={'tau': dt * 1000},
        thermostat_kwargs={'tau': dt * 100},
    )

    key = jax.random.PRNGKey(42)
    state = init_fn(
        key, positions, box=cell, mass=masses,
        neighbor=nbrs.idx, neighbor_lr=nbrs_lr.idx, kT=kT,
    )

    # Verify state structure
    assert state.position.shape == positions.shape
    assert state.velocity.shape == positions.shape
    assert state.box_position.shape == (3, 3)
    assert state.box_velocity.shape == (3, 3)
    assert state.stress_tensor.shape == (3, 3)

    # Check momentum property works
    mom = state.momentum
    assert mom.shape == positions.shape
    np.testing.assert_allclose(mom, state.velocity * state.mass, atol=1e-12)

    # Run 2 steps
    for _ in range(2):
        state = apply_fn(
            state,
            neighbor=nbrs.idx,
            neighbor_lr=nbrs_lr.idx,
            kT=kT,
            pressure=P,
        )

    # Box should still be valid
    box_out = simulate.npt_box_flex(state)
    assert box_out.shape == (3, 3)
    vol = jnp.linalg.det(box_out)
    assert vol > 0, f"Volume should be positive, got {vol}"

    # Coupling constraints should be respected
    diag = jnp.diag(state.box_velocity)
    off_diag = state.box_velocity - jnp.diag(diag)

    if coupling == 'isotropic':
        # All diagonal elements should be equal
        np.testing.assert_allclose(diag[0], diag[1], atol=1e-10)
        np.testing.assert_allclose(diag[0], diag[2], atol=1e-10)
        # Off-diagonals should be zero
        np.testing.assert_allclose(off_diag, 0.0, atol=1e-10)
    elif coupling == 'semi-isotropic':
        # xy should be equal, z independent
        np.testing.assert_allclose(diag[0], diag[1], atol=1e-10)
        # xy should differ from z
        assert not np.allclose(diag[0], diag[2], atol=1e-10)
        # Off-diagonals should be zero
        np.testing.assert_allclose(off_diag, 0.0, atol=1e-10)
    elif coupling == 'anisotropic':
        # All three diagonal elements should differ
        assert not np.allclose(diag[0], diag[1], atol=1e-10)
        assert not np.allclose(diag[1], diag[2], atol=1e-10)
        assert not np.allclose(diag[0], diag[2], atol=1e-10)


def test_npt_flex_energy_conservation(water_system):
    """The extended Hamiltonian is conserved over a few steps: the one check of
    npt_nose_hoover_flex_invariant (the conserved quantity the MD log reports) in
    the short suite. The drift suite (--full) measures longer runs."""
    energy_fn, shift, positions, cell, masses, species, nbrs, nbrs_lr = water_system

    unit_system = units.metal_unit_system()
    dt = 0.5e-3 * unit_system['time']
    kT = 300.0 * unit_system['temperature']
    P = 1.0 * unit_system['pressure']

    init_fn, apply_fn = simulate.npt_nose_hoover_flex(
        energy_fn,
        shift,
        dt=dt,
        pressure=P,
        kT=kT,
        coupling='anisotropic',
        barostat_kwargs={'tau': dt * 1000},
        thermostat_kwargs={'tau': dt * 100},
    )

    key = jax.random.PRNGKey(123)
    state = init_fn(
        key, positions, box=cell, mass=masses,
        neighbor=nbrs.idx, neighbor_lr=nbrs_lr.idx, kT=kT,
    )

    # Compute initial invariant
    H0 = simulate.npt_nose_hoover_flex_invariant(
        energy_fn, state, pressure=P, kT=kT,
        neighbor=nbrs.idx, neighbor_lr=nbrs_lr.idx,
    )

    # Run 5 steps
    for _ in range(5):
        state = apply_fn(
            state,
            neighbor=nbrs.idx,
            neighbor_lr=nbrs_lr.idx,
            kT=kT,
            pressure=P,
        )

    H1 = simulate.npt_nose_hoover_flex_invariant(
        energy_fn, state, pressure=P, kT=kT,
        neighbor=nbrs.idx, neighbor_lr=nbrs_lr.idx,
    )

    # The drift suite holds 100 float64 steps of every flex mode under 1e-3 x |H0|
    # (tests/test_integrator_drift.py); 5 steps must stay well inside that.
    rel_drift = abs(float(H1 - H0)) / abs(float(H0))
    assert np.isfinite(rel_drift) and rel_drift < 1e-3, (
        f"Extended Hamiltonian drifted by {rel_drift*100:.2f}%: "
        f"H0={float(H0):.6f}, H1={float(H1):.6f}"
    )


def test_fixed_atoms_on_the_flex_state():
    """Semi-isotropic NPT with fixed atoms: the flex state stores velocity, and
    apply_atom_constraints_to_state used to set a 'momentum' field it does not have."""
    from so3lr.cli.so3lr_md import apply_atom_constraints_to_state
    box = jnp.diag(jnp.array([10., 10., 10.]))
    _, shift = space.periodic_general(box, fractional_coordinates=True)
    init_fn, _ = simulate.npt_nose_hoover_flex(
        lambda R, **kwargs: jnp.sum(R ** 2), shift, dt=1e-3, pressure=0.0, kT=1.0,
        coupling='semi-isotropic')
    R = jax.random.uniform(jax.random.PRNGKey(0), (4, 3))
    state = init_fn(jax.random.PRNGKey(1), R, box=box, mass=1.0, kT=1.0)
    mobile = jnp.array([[0.], [1.], [1.], [1.]])  # atom 0 frozen
    out = apply_atom_constraints_to_state(state, mobile, R + 0.1, box=box, fractional_coordinates=True)
    np.testing.assert_allclose(out.position[0], R[0] + 0.1)
    np.testing.assert_allclose(out.velocity[0], 0.)
    np.testing.assert_allclose(out.velocity[1:], state.velocity[1:])


def test_apply_atom_constraints_updates_npt_and_flex_thermostat():
    """apply_atom_constraints_to_state updates thermostat degrees_of_freedom,
    mass[0], and kinetic_energy for both isotropic NPT and semi-isotropic flex NPT."""
    from jax_md import quantity
    from so3lr.cli.so3lr_md import apply_atom_constraints_to_state, make_mobile_mask

    n_total = 6
    mobile_mask = make_mobile_mask(np.array([4, 5]), n_total, jnp.float64)
    mobile_dof = 6
    R0 = jnp.linspace(0.05, 0.85, n_total * 3, dtype=jnp.float64).reshape(n_total, 3)
    box = jnp.array([15.0, 15.0, 15.0], dtype=jnp.float64)
    masses = jnp.full((n_total,), 12.0, dtype=jnp.float64)
    _, shift_fn = space.periodic_general(box, fractional_coordinates=True)

    def energy_fn(R, box=None, perturbation=1.0, **kwargs):
        return 0.5 * jnp.sum((R - R0) ** 2)

    dt, kT, P = 0.01, 0.025, 0.0001
    nhc = dict(chain_length=3, chain_steps=2, sy_steps=3, tau=10.0 * dt)
    baro = dict(nhc, tau=100.0 * dt)

    # Isotropic NPT
    init_iso, _ = simulate.npt_nose_hoover(
        energy_fn, shift_fn, dt=dt, pressure=P, kT=kT,
        thermostat_kwargs=nhc, barostat_kwargs=baro,
    )
    st_iso = init_iso(jax.random.PRNGKey(1), R0, box, mass=masses, kT=kT)
    assert st_iso.thermostat.degrees_of_freedom == 3 * n_total
    st_iso_c = apply_atom_constraints_to_state(
        st_iso, mobile_mask, R0, box=box, fractional_coordinates=True
    )
    assert st_iso_c.thermostat.degrees_of_freedom == mobile_dof
    assert isinstance(st_iso_c.thermostat.degrees_of_freedom, int)
    assert float(st_iso_c.thermostat.mass[0]) == pytest.approx(
        float(st_iso.thermostat.mass[0]) * (mobile_dof / (3 * n_total)), rel=1e-6
    )
    expected_ke_iso = float(quantity.kinetic_energy(momentum=st_iso_c.momentum, mass=st_iso_c.mass))
    assert float(st_iso_c.thermostat.kinetic_energy) == pytest.approx(expected_ke_iso, rel=1e-12)
    np.testing.assert_array_equal(np.asarray(st_iso_c.momentum[:4]), 0.0)

    # Semi-isotropic flexible NPT
    init_flex, _ = simulate.npt_nose_hoover_flex(
        energy_fn, shift_fn, dt=dt, pressure=P, kT=kT,
        thermostat_kwargs=nhc, barostat_kwargs=baro, coupling='semi-isotropic',
    )
    st_flex = init_flex(jax.random.PRNGKey(2), R0, jnp.diag(box), mass=masses, kT=kT)
    assert st_flex.thermostat.degrees_of_freedom == 3 * n_total
    st_flex_c = apply_atom_constraints_to_state(
        st_flex, mobile_mask, R0, box=jnp.diag(box), fractional_coordinates=True
    )
    assert st_flex_c.thermostat.degrees_of_freedom == mobile_dof
    assert isinstance(st_flex_c.thermostat.degrees_of_freedom, int)
    assert float(st_flex_c.thermostat.mass[0]) == pytest.approx(
        float(st_flex.thermostat.mass[0]) * (mobile_dof / (3 * n_total)), rel=1e-6
    )
    expected_ke_flex = float(quantity.kinetic_energy(momentum=st_flex_c.momentum, mass=st_flex_c.mass))
    assert float(st_flex_c.thermostat.kinetic_energy) == pytest.approx(expected_ke_flex, rel=1e-12)
    np.testing.assert_array_equal(np.asarray(st_flex_c.velocity[:4]), 0.0)


def test_npt_flex_nose_hoover_invariant_conserved_with_frozen_atoms():
    """On semi-isotropic flexible NPT with frozen atoms, nose_hoover_invariant
    (using thermostat.degrees_of_freedom = 3*n_mobile) is conserved while raw
    npt_nose_hoover_flex_invariant (which hardcodes 3*N) drifts."""
    from types import SimpleNamespace
    from so3lr.cli.so3lr_md import (
        apply_atom_constraints_to_state,
        compute_quantities,
        make_mobile_mask,
        nose_hoover_invariant,
        wrap_energy_fn_with_frozen_atoms,
    )

    n_total = 6
    mobile_mask = make_mobile_mask(np.array([4, 5]), n_total, jnp.float64)
    mobile_dof = 6
    box0 = jnp.diag(jnp.array([15.0, 15.0, 15.0], dtype=jnp.float64))
    R0 = jnp.linspace(0.1, 0.8, n_total * 3, dtype=jnp.float64).reshape(n_total, 3)
    masses = jnp.full((n_total,), 12.0, dtype=jnp.float64)
    disp_fn, shift_fn = space.periodic_general(box0, fractional_coordinates=True)

    # Smooth cell + harmonic potential using jax-md's periodic displacement so gradients
    # with respect to fractional R stay in Cartesian units and strain derivatives are exact.
    v0 = float(jnp.linalg.det(box0))

    def raw_energy_fn(R, box=box0, perturbation=1.0, **kwargs):
        d_cart = jax.vmap(lambda r, r0: disp_fn(r, r0, box=box, perturbation=perturbation))(R, R0)
        eff_box = box @ perturbation if jnp.ndim(perturbation) == 2 else box * perturbation
        vol = jnp.abs(jnp.linalg.det(eff_box))
        return 0.5 * 0.2 * jnp.sum(d_cart ** 2) + 5.0 * (vol / v0 - 1.0) ** 2

    energy_fn = wrap_energy_fn_with_frozen_atoms(
        raw_energy_fn, mobile_mask, R0, box0, fractional_coordinates=True,
        reference_is_cartesian=False,
    )

    unit_sys = units.metal_unit_system()
    dt = float(0.0005 * unit_sys['time'])
    kT = float(300.0 * unit_sys['temperature'])
    P = float(1.0 * unit_sys['pressure'])
    nhc = dict(chain_length=3, chain_steps=2, sy_steps=3, tau=20.0 * dt)
    baro = dict(nhc, tau=100.0 * dt)

    init_fn, apply_fn = simulate.npt_nose_hoover_flex(
        energy_fn, shift_fn, dt=dt, pressure=P, kT=kT,
        thermostat_kwargs=nhc, barostat_kwargs=baro, coupling='semi-isotropic',
    )
    state = init_fn(jax.random.PRNGKey(3), R0, box0, mass=masses, kT=kT)
    state = apply_atom_constraints_to_state(
        state, mobile_mask, R0, box=box0, fractional_coordinates=True, mobile_dof=mobile_dof,
    )

    dummy_nbrs = SimpleNamespace(idx=None)
    _, _, H0, _ = compute_quantities(
        energy_fn, state, dummy_nbrs, dummy_nbrs, state.box_position, None,
        unit_sys, 'npt', kT, P, mobile_dof=mobile_dof,
    )
    H_raw0 = float(simulate.npt_nose_hoover_flex_invariant(energy_fn, state, pressure=P, kT=kT))

    @jax.jit
    def step(s):
        s = apply_fn(s, kT=kT, pressure=P)
        return apply_atom_constraints_to_state(
            s, mobile_mask, R0, box=s.box_position, fractional_coordinates=True,
            mobile_dof=mobile_dof,
        )

    state = jax.lax.fori_loop(0, 40, lambda i, s: step(s), state)

    KE1, _, H1, T1 = compute_quantities(
        energy_fn, state, dummy_nbrs, dummy_nbrs, state.box_position, None,
        unit_sys, 'npt', kT, P, mobile_dof=mobile_dof,
    )
    H_direct = float(nose_hoover_invariant(
        simulate.npt_nose_hoover_flex_invariant, energy_fn, state, kT=kT, pressure=P,
    ))
    H_raw1 = float(simulate.npt_nose_hoover_flex_invariant(energy_fn, state, pressure=P, kT=kT))

    assert float(H1) == pytest.approx(H_direct, rel=1e-12, abs=1e-12)
    assert float(T1) == pytest.approx((2.0 * float(KE1) / mobile_dof) / unit_sys['temperature'], rel=1e-12)
    drift_fixed = abs(float(H1) - float(H0))
    drift_raw = abs(H_raw1 - H_raw0)
    assert drift_fixed < 1e-4, f'DOF-consistent flex NPT invariant drifted: {drift_fixed}'
    assert drift_raw > 10.0 * drift_fixed, (
        f'Expected raw flex invariant (3*N DOF) to drift more than fixed: {drift_raw} vs {drift_fixed}'
    )
