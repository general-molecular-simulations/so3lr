import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pathlib
import pytest

from ase.io import read
from jax_md import space, quantity
from so3lr.mlff.calculators.potential import PotentialSparse
from so3lr import jaxmd_utils
from so3lr.model_registry import resolve_model

from model_references import TOLERANCES, V2_MODELS, reference_path

# Original/legacy SO3LR model, resolved via the registry so the test is
# decoupled from the on-disk layout (the model now lives under models/so3lr).
MODEL_DIR = resolve_model('so3lr').dir

lr_cutoff = 12.0
lr_cutoff_damp = 2.0

capacity_multiplier = 1.25
buffer_size_multiplier_sr = 1.25
buffer_size_multiplier_lr = 1.25
minimum_cell_size_multiplier_sr = 1.0


def test_water(x64):
    package_dir = pathlib.Path(__file__).parent.parent.resolve()

    # targets
    target_predictions = np.load(package_dir / f'tests/test_data/water_jaxmd.npz')

    # read molecule
    mol = read(
        package_dir / f'tests/test_data/water_64.xyz'
    )
    mol.wrap()

    # Repeat the cell to match reference predictions.
    mol = mol.repeat([2, 2, 2])

    species = jnp.array(mol.get_atomic_numbers())
    atomic_masses = jnp.array(mol.get_masses())
    box = jnp.array(jnp.diag(mol.get_cell().T))
    R0 = jnp.array(mol.get_positions()) / box  # box can have different side lengths

    # define mlff potential
    mlff_potential = PotentialSparse.create_from_workdir(
        MODEL_DIR,
        from_file=True,
        long_range_kwargs=dict(
            cutoff_lr=lr_cutoff,  # this controls whether elec and disp modules use force shifting and damping.
            dispersion_energy_cutoff_lr_damping=lr_cutoff_damp,
            neighborlist_format_lr='ordered_sparse'
        ),
        dtype=jnp.float64
        # determines the output dtype. When float64 is passed all calculations are performed in float64 and
        # final result is casted to dtype.
    )

    displacement, shift = space.periodic_general(
        box,
        fractional_coordinates=True
    )

    neighbor_fn, neighbor_fn_lr, energy_fn = jaxmd_utils.to_jax_md(
        potential=mlff_potential,
        displacement_or_metric=displacement,
        box_size=box,
        species=species,
        capacity_multiplier=capacity_multiplier,
        buffer_size_multiplier_sr=buffer_size_multiplier_sr,
        buffer_size_multiplier_lr=buffer_size_multiplier_lr,
        minimum_cell_size_multiplier_sr=minimum_cell_size_multiplier_sr
    )

    nbrs = neighbor_fn.allocate(R0, box=box)
    nbrs_lr = neighbor_fn_lr.allocate(R0, box=box)

    # One compile for both: jax_md.space.transform's custom JVP passes the
    # gradient through unscaled, so -grad in fractional coordinates is Cartesian force.
    energy, grad = jax.jit(jax.value_and_grad(energy_fn))(
        R0, neighbor=nbrs.idx, neighbor_lr=nbrs_lr.idx, box=box)
    forces = -grad

    npt.assert_allclose(
        target_predictions['energy'],
        energy,
        atol=1e-6,
    )

    npt.assert_allclose(
        target_predictions['forces'],
        forces,
        atol=5e-4
    )

    with npt.assert_raises(AssertionError):
        npt.assert_allclose(target_predictions['energy'], np.zeros_like(energy))

    with npt.assert_raises(AssertionError):
        npt.assert_allclose(target_predictions['forces'], np.zeros_like(forces))


@pytest.mark.parametrize('model', V2_MODELS)
def test_with_solar_potential_v2(model: str, x64):
    """jax-md energy/forces for bundled v2 models against the saved ASE references
    (tests/test_ase.py::test_v2_ase_calculator), across the two code paths."""
    from so3lr import So3lrPotential

    package_dir = pathlib.Path(__file__).parent.parent.resolve()

    target_predictions = np.load(reference_path(model))

    mol = read(
        package_dir / 'tests/test_data/dha.xyz'
    )

    species = jnp.array(mol.get_atomic_numbers())
    box = None
    R0 = jnp.array(mol.get_positions())

    displacement, shift = space.free()

    neighbor_fn, neighbor_fn_lr, energy_fn = jaxmd_utils.to_jax_md(
        potential=So3lrPotential(
            model=model,
            dtype=np.float64
        ),
        displacement_or_metric=displacement,
        box_size=box,
        species=species,
        capacity_multiplier=capacity_multiplier,
        buffer_size_multiplier_sr=buffer_size_multiplier_sr,
        buffer_size_multiplier_lr=buffer_size_multiplier_lr,
        minimum_cell_size_multiplier_sr=minimum_cell_size_multiplier_sr,
        disable_cell_list=True
    )

    nbrs = neighbor_fn.allocate(R0, box=box)
    nbrs_lr = neighbor_fn_lr.allocate(R0, box=box)

    # One compile for both: free space, so the gradient is already Cartesian.
    energy, grad = jax.jit(jax.value_and_grad(energy_fn))(
        R0, neighbor=nbrs.idx, neighbor_lr=nbrs_lr.idx, box=box)
    forces = -grad

    npt.assert_allclose(energy, target_predictions['energy'], rtol=0, atol=TOLERANCES['energy'])
    npt.assert_allclose(forces, target_predictions['forces'], rtol=0, atol=TOLERANCES['forces'])

    with npt.assert_raises(AssertionError):
        npt.assert_allclose(target_predictions['energy'], np.zeros_like(energy))

    with npt.assert_raises(AssertionError):
        npt.assert_allclose(target_predictions['forces'], np.zeros_like(forces))


@pytest.mark.parametrize('name', ['dha'])
def test_with_solar_potential(name: str, x64):
    """jax-md energy/forces for the legacy model in vacuum against saved references,
    through the public So3lrPotential entry point."""
    from so3lr import So3lrPotential

    package_dir = pathlib.Path(__file__).parent.parent.resolve()

    # targets
    target_predictions = np.load(package_dir / f'tests/test_data/{name}_jaxmd.npz')

    # read molecule
    mol = read(
        package_dir / f'tests/test_data/{name}.xyz'
    )

    species = jnp.array(mol.get_atomic_numbers())
    box = None
    R0 = jnp.array(mol.get_positions())

    displacement, shift = space.free()

    neighbor_fn, neighbor_fn_lr, energy_fn = jaxmd_utils.to_jax_md(
        potential=So3lrPotential(
            model="so3lr",  # reference .npz generated with the legacy (v1) model
            dtype=np.float64
        ),
        displacement_or_metric=displacement,
        box_size=box,
        species=species,
        capacity_multiplier=capacity_multiplier,
        buffer_size_multiplier_sr=buffer_size_multiplier_sr,
        buffer_size_multiplier_lr=buffer_size_multiplier_lr,
        minimum_cell_size_multiplier_sr=minimum_cell_size_multiplier_sr,
        disable_cell_list=True
    )

    nbrs = neighbor_fn.allocate(R0, box=box)
    nbrs_lr = neighbor_fn_lr.allocate(R0, box=box)

    # One compile for both: free space, so the gradient is already Cartesian.
    energy, grad = jax.jit(jax.value_and_grad(energy_fn))(
        R0, neighbor=nbrs.idx, neighbor_lr=nbrs_lr.idx, box=box)
    forces = -grad

    npt.assert_allclose(
        target_predictions['energy'],
        energy,
        atol=1e-6
    )

    npt.assert_allclose(
        target_predictions['forces'],
        forces,
        atol=1e-4
    )

    with npt.assert_raises(AssertionError):
        npt.assert_allclose(target_predictions['energy'], np.zeros_like(energy))

    with npt.assert_raises(AssertionError):
        npt.assert_allclose(target_predictions['forces'], np.zeros_like(forces))


def test_check_overflow_reallocates_when_the_box_shrinks_below_the_cells():
    """An NPT box that shrinks below the cell list's cells: jax-md flags it (the
    cell list would miss pairs) and check_overflow allocates again, as on an
    overflow, so the list holds every pair within the cutoff of the new box."""
    from types import SimpleNamespace
    from jax_md import partition
    from so3lr.cli.so3lr_md import check_overflow

    L, cutoff, n = 50.0, 12.0, 400               # 4 cells per side; 47.5 A fits 3
    R = jax.random.uniform(jax.random.PRNGKey(0), (n, 3))
    box = jnp.full(3, L)
    displacement, _ = space.periodic_general(jnp.diag(box), fractional_coordinates=True)
    neighbor_fn = partition.neighbor_list(displacement, jnp.diag(box), cutoff, fractional_coordinates=True,
                                          format=partition.Sparse)
    nbrs = neighbor_fn.allocate(R, box=box)
    shrunk = 0.95 * box
    nbrs = nbrs.update(R, box=shrunk)
    assert nbrs.cell_size_too_small and not nbrs.did_buffer_overflow

    nbrs, _, sr_overflow, _ = check_overflow(neighbor_fn, neighbor_fn, nbrs, nbrs, SimpleNamespace(position=R), shrunk)
    assert sr_overflow and not nbrs.cell_size_too_small

    def within(i, j):
        d = np.asarray(R)[i] - np.asarray(R)[j]
        return np.linalg.norm((d - np.round(d)) * np.asarray(shrunk), axis=-1) < cutoff

    i, j = np.asarray(nbrs.idx)
    listed = within(i[i < n], j[i < n]).sum()
    a, b = np.nonzero(~np.eye(n, dtype=bool))
    assert listed == within(a, b).sum()


def test_frozen_atoms_nvt_nose_hoover_equilibrates_mobile_temperature(x64):
    """Frozen-atom NVT Nose-Hoover using the real constraint wrapper and state
    constraint helper equilibrates mobile atoms near target T (300 K) instead of
    overheating by N/n_mobile, keeps frozen forces/momenta identically zero, and
    conserves the Nose-Hoover invariant."""
    from types import SimpleNamespace
    import jax_md
    from jax_md import units
    from so3lr.cli.so3lr_md import (
        apply_atom_constraints_to_state,
        compute_quantities,
        make_mobile_mask,
        wrap_energy_fn_with_frozen_atoms,
    )

    n_total = 10
    fixed_idx = list(range(8))
    mobile_idx = [8, 9]
    mobile_dof = 3 * len(mobile_idx)

    unit_sys = units.metal_unit_system()
    T_target_K = 300.0
    kT = float(T_target_K * unit_sys['temperature'])
    dt = float(0.001 * unit_sys['time'])
    tau = 20.0 * dt

    rng = np.random.default_rng(42)
    R0 = jnp.asarray(rng.uniform(0.0, 5.0, size=(n_total, 3)), dtype=jnp.float64)
    masses = jnp.full((n_total,), 12.0, dtype=jnp.float64)
    mobile_mask = make_mobile_mask(np.asarray(mobile_idx), n_total, jnp.float64)

    def raw_energy_fn(R, **kwargs):
        d = R - R0
        # Non-zero linear tilt on every atom (including frozen) + anharmonic wells
        # and pairwise coupling between mobile atoms to thermalize all 6 mobile DOF.
        e_well = 0.5 * 1.5 * jnp.sum(d ** 2) + 0.1 * jnp.sum(d ** 4) + 0.25 * jnp.sum(d)
        sep = R[8] - R[9]
        r2 = jnp.sum(sep ** 2)
        e_pair = 0.25 * (r2 - jnp.sum((R0[8] - R0[9]) ** 2)) ** 2
        return e_well + e_pair

    constrained_energy_fn = wrap_energy_fn_with_frozen_atoms(
        raw_energy_fn,
        mobile_mask,
        R0,
        box=jnp.array([0.0], dtype=jnp.float64),
        fractional_coordinates=False,
        reference_is_cartesian=False,
    )

    # Real wrapper zeroes gradients on frozen atoms even when raw_energy_fn has a tilt.
    raw_grad = np.asarray(jax.grad(raw_energy_fn)(R0))
    wrapped_grad = np.asarray(jax.grad(constrained_energy_fn)(R0))
    assert np.abs(raw_grad[fixed_idx]).max() > 0.2
    npt.assert_array_equal(wrapped_grad[fixed_idx], 0.0)
    npt.assert_allclose(wrapped_grad[mobile_idx], raw_grad[mobile_idx], atol=1e-12)

    _, shift_fn = space.free()
    init_fn, apply_fn = jax_md.simulate.nvt_nose_hoover(
        constrained_energy_fn,
        shift_fn,
        dt=dt,
        kT=kT,
        chain_length=3,
        chain_steps=2,
        sy_steps=3,
        tau=tau,
    )

    state = init_fn(jax.random.PRNGKey(0), R0, mass=masses, kT=kT)
    state = apply_atom_constraints_to_state(state, mobile_mask, R0, mobile_dof=mobile_dof)

    assert state.chain.degrees_of_freedom == mobile_dof
    assert isinstance(state.chain.degrees_of_freedom, int)
    assert float(state.chain.mass[0]) == pytest.approx(mobile_dof * kT * tau ** 2, rel=1e-5)
    expected_ke0 = float(quantity.kinetic_energy(momentum=state.momentum, mass=state.mass))
    assert float(state.chain.kinetic_energy) == pytest.approx(expected_ke0, rel=1e-12)
    npt.assert_array_equal(np.asarray(state.momentum)[fixed_idx], 0.0)
    npt.assert_array_equal(np.asarray(state.force)[fixed_idx], 0.0)

    @jax.jit
    def step(s):
        s = apply_fn(s, kT=kT)
        return apply_atom_constraints_to_state(s, mobile_mask, R0, mobile_dof=mobile_dof)

    dummy_nbrs = SimpleNamespace(idx=None)
    _, _, H0, T0 = compute_quantities(
        constrained_energy_fn, state, dummy_nbrs, dummy_nbrs,
        None, None, unit_sys, 'nvt', kT, mobile_dof=mobile_dof,
    )
    assert float(T0) == pytest.approx((2.0 * expected_ke0 / mobile_dof) / unit_sys['temperature'], rel=1e-12)

    state = jax.lax.fori_loop(0, 1500, lambda i, s: step(s), state)

    def scan_body(s, _):
        s = step(s)
        ke_mob = 0.5 * jnp.sum(s.momentum[8:] ** 2 / s.mass[8:])
        t_mob = (2.0 * ke_mob / mobile_dof) / unit_sys['temperature']
        return s, t_mob

    state, temps = jax.lax.scan(scan_body, state, None, length=1500)
    mean_T_mobile = float(jnp.mean(temps))
    assert 200.0 < mean_T_mobile < 420.0, f'mobile T overheated: {mean_T_mobile:.1f} K'

    npt.assert_allclose(np.asarray(state.position)[fixed_idx], np.asarray(R0)[fixed_idx], atol=0.0)
    npt.assert_array_equal(np.asarray(state.momentum)[fixed_idx], 0.0)
    npt.assert_array_equal(np.asarray(state.force)[fixed_idx], 0.0)

    KE_end, _, H_end, T_reported = compute_quantities(
        constrained_energy_fn, state, dummy_nbrs, dummy_nbrs,
        None, None, unit_sys, 'nvt', kT, mobile_dof=mobile_dof,
    )
    T_actual_end = float((2.0 * KE_end / mobile_dof) / unit_sys['temperature'])
    assert float(T_reported) == pytest.approx(T_actual_end, rel=1e-12)
    assert abs(float(H_end) - float(H0)) < 1e-2, f'NH invariant drifted: {float(H0)} -> {float(H_end)}'


def test_langevin_fix_center_of_mass_restart_and_temperature(tmp_path, monkeypatch, x64):
    """NVT-Langevin wires fix_center_of_mass (not center_velocity), preserves
    fix_center_of_mass across save_state/load_state restarts, and reports temperature
    using 3*N - 3 (or 3*n_mobile - 3) active degrees of freedom when COM removal is active."""
    import dataclasses
    from types import SimpleNamespace
    from ase.build import molecule
    from ase.io import write
    import jax_md
    from jax_md import units
    import so3lr.cli.so3lr_md as so3lr_md
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS

    unit_sys = units.metal_unit_system()
    kB = unit_sys['temperature']
    dummy_nbrs = SimpleNamespace(idx=None)
    zero_e = lambda R, **kw: jnp.asarray(0.0, dtype=jnp.float64)

    # 1. Reported temperature divides by 3*N - 3 when fix_center_of_mass=True, and 3*N when False.
    pos4 = jnp.zeros((4, 3), dtype=jnp.float64)
    mom4 = jnp.array(
        [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, -0.5, 0.0]],
        dtype=jnp.float64,
    )
    mass4 = jnp.full((4, 1), 12.0, dtype=jnp.float64)
    ke4 = float(quantity.kinetic_energy(momentum=mom4, mass=mass4))

    st_fixed = SimpleNamespace(position=pos4, momentum=mom4, mass=mass4, fix_center_of_mass=True)
    st_free = SimpleNamespace(position=pos4, momentum=mom4, mass=mass4, fix_center_of_mass=False)

    _, _, _, T_fixed = so3lr_md.compute_quantities(
        zero_e, st_fixed, dummy_nbrs, dummy_nbrs, None, None, unit_sys, 'nvt-langevin', 0.025
    )
    _, _, _, T_free = so3lr_md.compute_quantities(
        zero_e, st_free, dummy_nbrs, dummy_nbrs, None, None, unit_sys, 'nvt-langevin', 0.025
    )
    assert float(T_fixed) == pytest.approx((2.0 * ke4 / 9.0) / kB, rel=1e-12)
    assert float(T_free) == pytest.approx((2.0 * ke4 / 12.0) / kB, rel=1e-12)

    # With frozen atoms: 2 mobile atoms -> 6 - 3 = 3 DOF; 1 mobile atom -> guarded at 3 DOF.
    _, _, _, T_mob2 = so3lr_md.compute_quantities(
        zero_e, st_fixed, dummy_nbrs, dummy_nbrs, None, None, unit_sys, 'nvt-langevin', 0.025,
        mobile_dof=6,
    )
    _, _, _, T_mob1 = so3lr_md.compute_quantities(
        zero_e, st_fixed, dummy_nbrs, dummy_nbrs, None, None, unit_sys, 'nvt-langevin', 0.025,
        mobile_dof=3,
    )
    assert float(T_mob2) == pytest.approx((2.0 * ke4 / 3.0) / kB, rel=1e-12)
    assert float(T_mob1) == pytest.approx((2.0 * ke4 / 3.0) / kB, rel=1e-12)

    # 2. save_state / load_state preserves fix_center_of_mass (never drops it to False).
    native_fix_com = so3lr_md._langevin_state_supports_fix_com()
    ckpt_unit = str(tmp_path / 'langevin_unit.npz')
    if native_fix_com:
        R_eq = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=jnp.float64)
        _, shift_fn = space.free()
        init_fn, apply_fn = jax_md.simulate.nvt_langevin(
            lambda R, **kw: 0.5 * jnp.sum((R - R_eq) ** 2),
            shift_fn,
            dt=0.001,
            kT=0.025,
            gamma=1.0,
            fix_center_of_mass=True,
        )
        st = init_fn(jax.random.PRNGKey(0), R_eq, mass=jnp.array([16.0, 1.0, 1.0], dtype=jnp.float64))
        for _ in range(10):
            st = apply_fn(st)
        npt.assert_allclose(np.asarray(jnp.sum(st.momentum, axis=0)), 0.0, atol=1e-12)

        so3lr_md.save_state(st, jnp.array([0.0]), 1, ckpt_unit, ensemble='nvt-langevin',
                            fractional_coordinates=False)
        loaded_true, _, _ = so3lr_md.load_state(
            ckpt_unit, ensemble='nvt-langevin', fractional_coordinates=False,
            precision=jnp.float64, fix_center_of_mass=True,
        )
        assert loaded_true.fix_center_of_mass is True
        # Post-restart steps must keep COM momentum strictly zero (would drift if dropped to False).
        for _ in range(10):
            loaded_true = apply_fn(loaded_true)
        npt.assert_allclose(np.asarray(jnp.sum(loaded_true.momentum, axis=0)), 0.0, atol=1e-12)
        ke_post, _, _, T_post = so3lr_md.compute_quantities(
            lambda R, **kw: 0.5 * jnp.sum((R - R_eq) ** 2),
            loaded_true, dummy_nbrs, dummy_nbrs, None, None, unit_sys, 'nvt-langevin', 0.025,
        )
        assert float(T_post) == pytest.approx((2.0 * float(ke_post) / 6.0) / kB, rel=1e-12)

        # Default (fix_center_of_mass=None) restores the saved flag; False overrides it.
        loaded_saved, _, _ = so3lr_md.load_state(
            ckpt_unit, ensemble='nvt-langevin', fractional_coordinates=False, precision=jnp.float64
        )
        assert loaded_saved.fix_center_of_mass is True
        loaded_false, _, _ = so3lr_md.load_state(
            ckpt_unit, ensemble='nvt-langevin', fractional_coordinates=False,
            precision=jnp.float64, fix_center_of_mass=False,
        )
        assert loaded_false.fix_center_of_mass is False
    else:
        # Older jax-md without NVTLangevinState.fix_center_of_mass: load_state must not raise.
        st_old = jax_md.simulate.NVTLangevinState(
            pos4, mom4, jnp.zeros_like(pos4), mass4, jax.random.PRNGKey(0)
        )
        so3lr_md.save_state(st_old, jnp.array([0.0]), 1, ckpt_unit, ensemble='nvt-langevin',
                            fractional_coordinates=False)
        loaded_old, _, _ = so3lr_md.load_state(
            ckpt_unit, ensemble='nvt-langevin', fractional_coordinates=False,
            precision=jnp.float64, fix_center_of_mass=True,
        )
        assert isinstance(loaded_old, jax_md.simulate.NVTLangevinState)

        # Also exercise the newer jax-md static-field restoration path directly.
        @dataclasses.dataclass
        class _NewNVTLangevinState:
            position: object
            momentum: object
            force: object
            mass: object
            rng: object
            fix_center_of_mass: bool = dataclasses.field(
                default=False, kw_only=True, metadata={'pytree_node': False}
            )

            def set(self, **kw):
                return dataclasses.replace(self, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(jax_md.simulate, 'NVTLangevinState', _NewNVTLangevinState)
            st_new = _NewNVTLangevinState(
                pos4, mom4, jnp.zeros_like(pos4), mass4, jax.random.PRNGKey(0),
                fix_center_of_mass=True,
            )
            ckpt_new = str(tmp_path / 'langevin_new.npz')
            so3lr_md.save_state(st_new, jnp.array([0.0]), 1, ckpt_new, ensemble='nvt-langevin',
                                fractional_coordinates=False)
            loaded_t, _, _ = so3lr_md.load_state(
                ckpt_new, ensemble='nvt-langevin', fractional_coordinates=False,
                precision=jnp.float64, fix_center_of_mass=True,
            )
            loaded_s, _, _ = so3lr_md.load_state(
                ckpt_new, ensemble='nvt-langevin', fractional_coordinates=False,
                precision=jnp.float64,
            )
            loaded_f, _, _ = so3lr_md.load_state(
                ckpt_new, ensemble='nvt-langevin', fractional_coordinates=False,
                precision=jnp.float64, fix_center_of_mass=False,
            )
            assert loaded_t.fix_center_of_mass is True
            assert loaded_s.fix_center_of_mass is True
            assert loaded_f.fix_center_of_mass is False

    # 3. perform_md live fresh + restart wiring passes fix_center_of_mass (never center_velocity).
    atoms = molecule('H2O')
    xyz = tmp_path / 'h2o.xyz'
    write(xyz, atoms)
    R_eq_h2o = jnp.asarray(atoms.positions, dtype=jnp.float64)

    def _fake_load_model(*a, **kw):
        return SimpleNamespace(cutoff=4.5, long_range_cutoff=12.0, supported_atomic_numbers=None)

    def _fake_process_model(*, displacement, box, fractional_coordinates=False, **kw):
        nfn = jax_md.partition.neighbor_list(
            displacement, box, r_cutoff=4.5, dr_threshold=0.0,
            fractional_coordinates=fractional_coordinates, disable_cell_list=True,
            format=jax_md.partition.NeighborListFormat.Sparse,
        )

        def energy_or_obs(R, has_aux=False, **kwargs):
            e = 0.5 * jnp.sum((R - R_eq_h2o) ** 2)
            return (e, {}) if has_aux else e

        return nfn, nfn, energy_or_obs

    monkeypatch.setattr(so3lr_md, 'load_model', _fake_load_model)
    monkeypatch.setattr(so3lr_md, 'process_model', _fake_process_model)

    seen_langevin = []
    orig_nvt_langevin = jax_md.simulate.nvt_langevin

    def spy_nvt_langevin(*a, **kw):
        seen_langevin.append(dict(kw))
        return orig_nvt_langevin(*a, **kw)

    seen_load_state = []
    orig_load_state = so3lr_md.load_state

    def spy_load_state(*a, **kw):
        seen_load_state.append(dict(kw))
        return orig_load_state(*a, **kw)

    monkeypatch.setattr(jax_md.simulate, 'nvt_langevin', spy_nvt_langevin)
    monkeypatch.setattr(so3lr_md, 'load_state', spy_load_state)

    ckpt_md = tmp_path / 'md_langevin.npz'
    base_settings = dict(
        YAML_DEFAULTS,
        input_file=str(xyz),
        output_file=str(tmp_path / 'traj1.xyz'),
        output_format='extxyz',
        log_file=str(tmp_path / 'run1.log'),
        ensemble='nvt-langevin',
        precision='float64',
        md_cycles=1,
        md_steps=3,
        md_dt=0.0005,
        md_T=300.0,
        langevin_thermo=10.0,
        langevin_removecmmotion=True,
        relax_before_run=False,
        save_buffer=1,
        seed=3,
        restart_save_path=str(ckpt_md),
    )
    so3lr_md.perform_md(base_settings, restart=False)
    assert seen_langevin and 'center_velocity' not in seen_langevin[-1]
    assert seen_langevin[-1]['fix_center_of_mass'] is True

    ckpt_md2 = tmp_path / 'md_langevin2.npz'
    restart_settings = dict(
        base_settings,
        output_file=str(tmp_path / 'traj2.xyz'),
        log_file=str(tmp_path / 'run2.log'),
        restart_load_path=str(ckpt_md),
        restart_save_path=str(ckpt_md2),
    )
    so3lr_md.perform_md(restart_settings, restart=True)
    assert seen_load_state and seen_load_state[-1]['fix_center_of_mass'] is True
    if native_fix_com:
        saved_post = np.load(ckpt_md2)
        npt.assert_allclose(np.asarray(saved_post['momentum']).sum(axis=0), 0.0, atol=1e-10)
