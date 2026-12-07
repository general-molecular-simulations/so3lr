"""The k-space net force (kspace_remove_net_force).

Smooth PME spreads the charges on a mesh fixed in space, so its forces are not
translation invariant and sum to a small net force. In MD nothing cancels it, and
it accumulates into a drift of the whole box (seen as superdiffusive MSDs in slow
bulk liquids). With k-space on, MD and opt apply mass-weighted net-force removal
(``F_i - (m_i / M_tot) * F_net``), giving every atom the same acceleration shift
and zero spurious internal work when ``P_COM = 0``, while keeping the energy and
its box derivative (the pressure) unchanged.
"""
import functools
import pathlib
import warnings

import jax
import jax.numpy as jnp
import jax_md
import numpy as np
import numpy.testing as npt
import pytest
from ase.io import read

from so3lr.jaxmd_utils import net_force_weights, remove_net_force_array, without_net_force

pytestmark = pytest.mark.usefixtures("x64")

WATER = pathlib.Path(__file__).parent / 'test_data' / 'water_64.xyz'
LR_CUTOFF = 6.0      # minimum image holds in the 12.4 A cell


def test_without_net_force_is_identity_with_mean_free_gradient():
    R = jax.random.uniform(jax.random.PRNGKey(0), (7, 3), dtype=jnp.float64)
    a = jax.random.normal(jax.random.PRNGKey(1), (7, 3), dtype=jnp.float64)

    def energy(R):
        return jnp.sum(a * jnp.sin(3.0 * R))

    npt.assert_array_equal(without_net_force(R), R)
    g = jax.grad(energy)(R)
    g_free = jax.grad(lambda R: energy(without_net_force(R)))(R)
    npt.assert_allclose(g_free, g - g.mean(0), atol=1e-14)
    npt.assert_allclose(g_free.sum(0), 0.0, atol=1e-13)
    # forward mode agrees (custom_jvp, so jacfwd works too)
    npt.assert_allclose(jax.jacfwd(lambda R: energy(without_net_force(R)))(R), g_free, atol=1e-14)


def test_net_force_weights_and_remove_net_force_array():
    """Mass-weighted net-force removal yields zero net force, uniform acceleration shift,
    zero spurious internal power when P_COM = 0, uniform fallback when masses=None, and
    strictly preserves forces.dtype (float32 stays float32)."""
    masses = np.array([15.999, 1.008, 1.008, 15.999, 1.008, 1.008], dtype=np.float64)
    n = len(masses)
    w = net_force_weights(n, masses)
    assert w.shape == (n, 1) and w.dtype == jnp.float64
    npt.assert_allclose(w[:, 0], masses / masses.sum(), rtol=0, atol=1e-15)
    npt.assert_allclose(net_force_weights(n, masses[:, None]), w, rtol=0, atol=1e-15)

    w_unif = net_force_weights(n, None)
    assert w_unif.shape == (n, 1) and w_unif.dtype == jnp.float64
    npt.assert_allclose(w_unif, np.full((n, 1), 1.0 / n), rtol=0, atol=1e-15)

    for bad_n, bad_m in [
        (0, None),
        (n, [1.0, 2.0]),
        (n, [np.nan] + [1.0] * (n - 1)),
        (n, [np.inf] + [1.0] * (n - 1)),
        (n, [-1.0] + [2.0] * (n - 1)),
        (n, [0.0] * n),
    ]:
        with pytest.raises(ValueError):
            net_force_weights(bad_n, bad_m)

    rng = np.random.default_rng(42)
    forces = jnp.asarray(rng.normal(size=(n, 3)) + np.array([0.4, -0.25, 0.15]), jnp.float64)
    f_net = np.asarray(forces).sum(0)
    f_mw = remove_net_force_array(forces, w)
    f_unif = remove_net_force_array(forces, None)

    assert f_mw.dtype == jnp.float64 and f_unif.dtype == jnp.float64
    npt.assert_allclose(np.asarray(f_mw).sum(0), 0.0, atol=1e-13)
    npt.assert_allclose(f_unif, forces - forces.mean(0, keepdims=True), atol=1e-14)

    # Uniform acceleration shift: dF_i / m_i == -F_net / M_tot for every atom.
    df_mw = np.asarray(f_mw - forces)
    da_mw = df_mw / masses[:, None]
    expected_da = np.broadcast_to(-f_net / masses.sum(), da_mw.shape)
    npt.assert_allclose(da_mw, expected_da, rtol=0, atol=1e-14)

    # Zero spurious internal power sum(v_i . dF_i) == 0 when P_COM == 0.
    p = rng.normal(size=(n, 3))
    p -= p.sum(0, keepdims=True) / n                    # exact P_COM = sum(p_i) = 0
    v = p / masses[:, None]
    power_mw = float(np.sum(v * df_mw))
    power_unif = float(np.sum(v * np.asarray(f_unif - forces)))
    assert abs(power_mw) < 1e-14, power_mw
    assert abs(power_unif) > 1e-3, power_unif           # uniform removal injects spurious work

    # Float32 forces NEVER promote to float64 even when x64 is enabled and weights are float64.
    f32 = forces.astype(jnp.float32)
    out32_mw = remove_net_force_array(f32, w)
    out32_unif = remove_net_force_array(f32, None)
    assert out32_mw.dtype == jnp.float32
    assert out32_unif.dtype == jnp.float32
    expected32 = f32 - (w * jnp.sum(f32.astype(jnp.float64), axis=0, keepdims=True)).astype(jnp.float32)
    npt.assert_array_equal(out32_mw, expected32)

    # Works cleanly with x64 disabled without JAX float64 truncation warnings.
    jax.config.update('jax_enable_x64', False)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            w32 = net_force_weights(n, masses)
            out32 = remove_net_force_array(jnp.asarray(np.asarray(f32), jnp.float32), w32)
        assert w32.dtype == jnp.float32 and out32.dtype == jnp.float32
        assert not [x for x in caught if issubclass(x.category, UserWarning)], [str(x.message) for x in caught]
    finally:
        jax.config.update('jax_enable_x64', True)


def test_without_net_force_mass_weighted_grad_jacfwd_and_dtype():
    """without_net_force(R, masses=m) keeps R unchanged, matches remove_net_force_array
    in reverse and forward AD (and under jit with traced masses), and preserves float32."""
    masses = np.array([15.999, 1.008, 1.008, 12.011, 14.007, 1.008, 15.999], dtype=np.float64)
    w = net_force_weights(len(masses), masses)
    R = jax.random.uniform(jax.random.PRNGKey(2), (7, 3), dtype=jnp.float64)
    a = jax.random.normal(jax.random.PRNGKey(3), (7, 3), dtype=jnp.float64)

    def energy(R):
        return jnp.sum(a * jnp.sin(3.0 * R))

    npt.assert_array_equal(without_net_force(R, masses=masses), R)
    g = jax.grad(energy)(R)
    g_free = jax.grad(lambda r: energy(without_net_force(r, masses=masses)))(R)
    npt.assert_array_equal(g_free, remove_net_force_array(g, w))
    npt.assert_allclose(g_free.sum(0), 0.0, atol=1e-13)
    # Forward-mode AD (jacfwd) and jitted traced masses agree.
    npt.assert_allclose(jax.jacfwd(lambda r: energy(without_net_force(r, masses=masses)))(R), g_free, atol=1e-14)
    g_traced = jax.jit(lambda r, m: jax.grad(lambda x: energy(without_net_force(x, masses=m)))(r))(
        R, jnp.asarray(masses))
    npt.assert_allclose(g_traced, g_free, atol=1e-14)

    # Float32 positions keep float32 gradients bit-for-bit equal to remove_net_force_array.
    R32, a32 = R.astype(jnp.float32), a.astype(jnp.float32)
    e32 = lambda r: jnp.sum(a32 * jnp.sin(jnp.float32(3.0) * r))
    g32 = jax.grad(e32)(R32)
    g32_free = jax.grad(lambda r: e32(without_net_force(r, masses=masses)))(R32)
    assert g32_free.dtype == jnp.float32
    npt.assert_array_equal(g32_free, remove_net_force_array(g32, w))
    g32_unif = jax.grad(lambda r: e32(without_net_force(r)))(R32)
    assert g32_unif.dtype == jnp.float32
    npt.assert_array_equal(g32_unif, remove_net_force_array(g32, None))


@pytest.mark.parametrize('settings, expected', [
    (dict(kspace_electrostatics='pme'), True),
    (dict(kspace_dispersion='pme'), True),
    (dict(kspace_electrostatics='ewald', kspace_remove_net_force=True), True),
    (dict(kspace_electrostatics='pme', kspace_remove_net_force=False), False),
    (dict(), False),
    (dict(kspace_electrostatics=None, kspace_dispersion=None), False),
    (dict(kspace_electrostatics='', kspace_dispersion=False), False),            # no k-space, as elsewhere
])
def test_remove_kspace_net_force_settings(settings, expected):
    from so3lr.cli.so3lr_md import remove_kspace_net_force
    assert remove_kspace_net_force(settings) is expected


@pytest.mark.parametrize('settings, expected', [
    (dict(ensemble='nvt'), True),
    (dict(ensemble='npt', kspace_electrostatics='pme'), True),
    (dict(ensemble='nvt', kspace_remove_net_force=False), False),                 # the old behaviour
    (dict(ensemble='nvt-langevin'), False),                                     # thermal COM motion
    (dict(ensemble='nvt_langevin', langevin_removecmmotion=True), False),
])
def test_restart_removes_com_motion_settings(settings, expected):
    from so3lr.cli.so3lr_md import restart_removes_com_motion
    assert restart_removes_com_motion(settings) is expected


def test_restart_keeps_pysages_and_held_atoms_momenta():
    """A restarted PySAGES state keeps its snapshot's momenta, and held atoms their zero
    momenta, in both engines."""
    from so3lr.cli.so3lr_md import restart_removes_com_motion
    assert restart_removes_com_motion(dict(ensemble='nvt'), restart_pysages=True) is False
    assert restart_removes_com_motion(dict(ensemble='nvt'), held_atoms=True) is False


def test_flash_single_points_keep_the_model_forces(monkeypatch):
    """so3lr eval and the flash ASE calculator return the forces So3lrCalculator does; only
    MD and opt take them without the net force."""
    import so3lr.flash.md as flash_md
    from so3lr.cli.so3lr_md import remove_kspace_net_force
    seen = {}

    class Engine:
        device_mesh, builds = None, 0

        def energy_forces(self, R):
            return 0.0, jnp.zeros_like(R)

    def build_engine(atoms, settings, dtype, box_margin=None, positions=None):
        seen['remove_net_force'] = remove_kspace_net_force(settings)
        return Engine(), False

    monkeypatch.setattr(flash_md, 'build_engine', build_engine)
    for check in ('flash_problem', 'structure_problem'):          # no GPU, a small box
        monkeypatch.setattr(flash_md, check, lambda *args, **kwargs: None)
    points = flash_md.SinglePoints(dict(kspace_electrostatics='pme', precision='float64'), task='eval')
    points(read(WATER))
    assert seen['remove_net_force'] is False


@functools.cache
def _md_energy_fn(remove_net_force, use_masses=False):
    """The float64 energy function `so3lr npt` integrates for water_64 with PME
    electrostatics and dispersion (fractional positions, as in NPT), and its
    arguments."""
    from so3lr import kspace_defaults as KS
    from so3lr.cli import so3lr_md
    from so3lr.model_registry import DEFAULT_MODEL

    atoms = read(WATER)
    cell = so3lr_md.cell_from_atoms_boundary_conditions(atoms, LR_CUTOFF, 'pme', KS.DEFAULT_KSPACE_SMEARING)
    atoms.wrap()
    geometry = so3lr_md.atoms_to_jnp(atoms, precision='float64')
    position, box, displacement, _, frac = so3lr_md.handle_box(
        'periodic', geometry['positions'], cell, precision=jnp.float64)
    potential = so3lr_md.load_model(DEFAULT_MODEL, precision=jnp.float64, lr_cutoff=LR_CUTOFF,
                                    dispersion_damping=2.0, kspace_electrostatics='pme',
                                    kspace_dispersion='pme')
    neighbor_fn, neighbor_fn_lr, energy_or_obs_fn = so3lr_md.process_model(
        potential=potential, species=geometry['species'], displacement=displacement, box=box,
        total_charge=0, num_unpaired_electrons=0, precision='float64', fractional_coordinates=frac,
        buffer_size_multiplier_lr=1.25, buffer_size_multiplier_sr=1.25,
        minimum_cell_size_multiplier=1.0, remove_net_force=remove_net_force,
        masses=geometry['masses'] if use_masses else None)
    k_grid, k_smearing = so3lr_md.setup_kspace_grid(
        kspace_electrostatics='pme', kspace_spacing=KS.DEFAULT_KSPACE_SPACING,
        kspace_smearing=KS.DEFAULT_KSPACE_SMEARING, box=box)
    k_grid_disp, k_smearing_disp = so3lr_md.setup_kspace_grid(
        kspace_electrostatics='pme', kspace_spacing=KS.DEFAULT_KSPACE_DISPERSION_SPACING,
        kspace_smearing=KS.DEFAULT_KSPACE_DISPERSION_SMEARING, box=box)
    energy_fn = functools.partial(energy_or_obs_fn, has_aux=False, k_smearing=k_smearing,
                                  k_smearing_disp=k_smearing_disp)
    nbrs = neighbor_fn.allocate(position, box=box)
    nbrs_lr = neighbor_fn_lr.allocate(position, box=box)
    kw = dict(neighbor=nbrs.idx, neighbor_lr=nbrs_lr.idx, box=box, k_grid=k_grid, k_grid_disp=k_grid_disp)
    return energy_fn, position, kw, atoms


def _energy_forces_strain(remove_net_force, use_masses=False):
    energy_fn, R, kw, _ = _md_energy_fn(remove_net_force, use_masses)
    e = float(jax.jit(energy_fn)(R, **kw))
    f = np.asarray(jax.jit(jax_md.quantity.force(energy_fn))(R, **kw))
    # dE/d(strain), box and positions scaled together: what jax-md's NPT takes
    w = float(jax.jit(jax.grad(lambda eps: energy_fn(R, perturbation=1.0 + eps, **kw)))(0.0))
    return e, f, w


@pytest.mark.parametrize('use_masses', [False, True])
def test_md_forces_sum_to_zero_with_pme(use_masses):
    e0, f0, w0 = _energy_forces_strain(False, False)
    e1, f1, w1 = _energy_forces_strain(True, use_masses)
    atoms = _md_energy_fn(False, False)[3]
    net0 = np.linalg.norm(f0.sum(0))
    # the mesh leaves a net force well above float64 roundoff ...
    assert net0 > 1e-6, net0
    # ... which is gone under both uniform (masses=None) and mass-weighted removal
    assert np.linalg.norm(f1.sum(0)) < 1e-10 * len(f1)
    if use_masses:
        m = atoms.get_masses()[:, None]
        expected = f0 - (m / m.sum()) * f0.sum(0, keepdims=True)
    else:
        expected = f0 - f0.mean(0)
    npt.assert_allclose(f1, expected, atol=1e-10)
    # energy and pressure unchanged (to the last bits: on a GPU the two programs sum in their own order)
    assert e1 == pytest.approx(e0, rel=1e-13)
    npt.assert_allclose(w1, w0, rtol=1e-12, atol=1e-12)


def test_mass_weighted_net_force_parity_across_engines():
    """Standard engine, CpuSO3LR (permuted & unpermuted), and FlashSO3LR all produce identical
    mass-weighted PME net-force removal on water_64 (O/H mass ratio ~16x), preserve float32
    force dtype, and keep CpuSO3LR HLO compile-cache invariance."""
    from so3lr import kspace_defaults as KS
    from so3lr.flash import cpp, engine as flash_engine, md as flash_md
    from so3lr.flash.cpu import CpuSO3LR
    from so3lr.flash.loader import load_params

    e0_std, f0_std, _ = _energy_forces_strain(False, False)
    e1_std, f1_std, _ = _energy_forces_strain(True, True)
    atoms = _md_energy_fn(False, False)[3]
    L = np.diag(np.asarray(atoms.cell[:], np.float64))
    R = atoms.get_positions()
    box = np.diag(L)
    z = atoms.get_atomic_numbers()
    masses = atoms.get_masses()
    w = masses[:, None] / masses.sum()

    f_unif = f0_std - f0_std.mean(0, keepdims=True)
    # Heterogeneous water_64: O/H force-shift ratio equals m_O / m_H (~15.9x), distinct from uniform.
    df_std = f1_std - f0_std
    o_idx, h_idx = int(np.nonzero(z == 8)[0][0]), int(np.nonzero(z == 1)[0][0])
    npt.assert_allclose(
        np.linalg.norm(df_std[o_idx]) / np.linalg.norm(df_std[h_idx]),
        masses[o_idx] / masses[h_idx],
        rtol=1e-10,
    )
    assert np.abs(f1_std - f_unif).max() > 1e-7

    pme_el = (KS.DEFAULT_KSPACE_SMEARING, KS.DEFAULT_KSPACE_SPACING)
    pme_disp = (KS.DEFAULT_KSPACE_DISPERSION_SMEARING, KS.DEFAULT_KSPACE_DISPERSION_SPACING)
    params64, statics64 = load_params(None, precision="float64", lr_cutoff=LR_CUTOFF)

    # 1. CpuSO3LR: both permuted (positions=R) and unpermuted (positions=None) match standard
    #    within the float64 radial-table floor (~1e-8 eV/A, ~600x smaller than |f_mw - f_unif|),
    #    and match exact mass-weighted subtraction on its own raw forces to < 1e-12 eV/A.
    has_cpp = cpp.problem() is None
    cpu_cases = [("jax", None)] + ([("cpp", R), ("cpp", None)] if has_cpp else [("jax", R)])
    _, f_cpu_raw = CpuSO3LR(
        params64, statics64, z, box,
        pme_electrostatics=pme_el, pme_dispersion=pme_disp,
        kernels="cpp" if has_cpp else "jax", positions=None, remove_net_force=False,
    ).energy_forces(R)
    f_cpu_expected = f_cpu_raw - w * f_cpu_raw.sum(0, keepdims=True)
    for kern, pos in cpu_cases:
        eng_cpu = CpuSO3LR(
            params64, statics64, z, box,
            pme_electrostatics=pme_el, pme_dispersion=pme_disp,
            kernels=kern, positions=pos, remove_net_force=True, masses=masses,
        )
        e_cpu, f_cpu = eng_cpu.energy_forces(R)
        assert abs(e_cpu - e1_std) < 1e-9 * len(atoms)
        npt.assert_allclose(f_cpu.sum(0), 0.0, atol=1e-12)
        npt.assert_allclose(f_cpu, f_cpu_expected, rtol=0, atol=1e-12)
        npt.assert_allclose(f_cpu, f1_std, rtol=0, atol=1e-7)
        assert np.abs(f_cpu - f_unif).max() > 1e-6
        # Uniform acceleration shift across O and H atoms.
        da = (f_cpu - f_cpu_raw) / masses[:, None]
        npt.assert_allclose(da, np.broadcast_to(-f_cpu_raw.sum(0) / masses.sum(), da.shape), atol=1e-12)

    # 2. FlashSO3LR: real engine with masses wires _net_free after _unsorted (Morton order).
    eng_flash = flash_engine.FlashSO3LR(
        params64, statics64, z, box,
        pme_electrostatics=pme_el, pme_dispersion=pme_disp,
        kernels="pallas", layer0_tables=False, remove_net_force=True, masses=masses,
    )
    f_flash_net = np.asarray(eng_flash._net_free(jnp.asarray(f0_std, jnp.float64)))
    npt.assert_allclose(f_flash_net, f1_std, rtol=0, atol=1e-12)
    # Verify Morton sort/unsort roundtrip aligns forces with caller's atom order before _net_free.
    perm, _, _, _ = flash_engine._sorted(jnp.asarray(R), eng_flash.box, eng_flash.z, eng_flash.elem)
    f_sorted = jnp.asarray(f0_std, jnp.float64)[perm]
    f_flash_unsorted = np.asarray(eng_flash._net_free(flash_engine._unsorted(f_sorted, perm)))
    npt.assert_allclose(f_flash_unsorted, f1_std, rtol=0, atol=1e-12)
    assert eng_flash._net_free(jnp.asarray(f0_std, jnp.float32)).dtype == jnp.float32
    if jax.default_backend() == "gpu":
        e_fl, f_fl = eng_flash.energy_forces(jnp.asarray(R, jnp.float64))
        f_fl = np.asarray(f_fl)
        assert abs(float(e_fl) - e1_std) < 1e-9 * len(atoms)
        npt.assert_allclose(f_fl.sum(0), 0.0, atol=1e-12)
        npt.assert_allclose(f_fl, f_cpu_expected, rtol=0, atol=1e-10)
        npt.assert_allclose(f_fl, f1_std, rtol=0, atol=1e-7)

    # 3. Float32 CpuSO3LR preserves float32 forces (never promoted to float64 by mass weights)
    #    and preserves HLO compile-cache invariance across different starting coordinates.
    params32, statics32 = load_params(None, precision="float32", lr_cutoff=LR_CUTOFF)
    kern32 = "cpp" if has_cpp else "jax"
    eng_cpu32 = CpuSO3LR(
        params32, statics32, z, box,
        pme_electrostatics=pme_el, pme_dispersion=pme_disp,
        position_dtype=np.float32, kernels=kern32, positions=R,
        remove_net_force=True, masses=masses,
    )
    _, f32_cpu = eng_cpu32.energy_forces(R.astype(np.float32), as_arrays=True)
    assert f32_cpu.dtype == jnp.float32
    if has_cpp:
        R2 = R + np.array([3.7, 5.1, 2.3]) + np.random.default_rng(7).normal(0, 0.05, R.shape)
        eng_cpu32_b = CpuSO3LR(
            params32, statics32, z, box,
            pme_electrostatics=pme_el, pme_dispersion=pme_disp,
            position_dtype=np.float32, kernels="cpp", positions=R2,
            remove_net_force=True, masses=masses,
        )
        K = 48
        L32, eps32 = jnp.asarray(L, jnp.float32), jnp.zeros(3, jnp.float32)
        kerns1 = eng_cpu32.pme_kernels(L)
        kerns2 = eng_cpu32_b.pme_kernels(L)
        hlo1 = eng_cpu32._call_cpp(K, False, eng_cpu32.meshes).lower(
            np.ascontiguousarray(R, np.float32), L32, eps32, kerns1, eng_cpu32._state).as_text()
        hlo2 = eng_cpu32_b._call_cpp(K, False, eng_cpu32_b.meshes).lower(
            np.ascontiguousarray(R2, np.float32), L32, eps32, kerns2, eng_cpu32_b._state).as_text()
        assert hlo1 == hlo2

        # 4. flash.md.build_engine wires atoms.get_masses() into CpuEngine.
        from so3lr.cli import so3lr_md
        from so3lr.cli.so3lr_cli import YAML_DEFAULTS
        s = so3lr_md.setup_run(dict(
            YAML_DEFAULTS, engine="cpu", ensemble="nvt", precision="float64", lr_cutoff=LR_CUTOFF,
            kspace_electrostatics="pme", kspace_dispersion="pme",
            kspace_smearing=pme_el[0], kspace_spacing=pme_el[1],
            kspace_dispersion_smearing=pme_disp[0], kspace_dispersion_spacing=pme_disp[1],
        ))
        ce, _ = flash_md.build_engine(atoms, s, jnp.float64)
        npt.assert_allclose(np.asarray(ce.cpu._net_weights), w, rtol=0, atol=1e-15)


def _drifting(n=6, speed_internal=0.01, seed=0):
    """Thermal-looking momenta plus a centre-of-mass velocity along x."""
    mass = jnp.asarray(np.random.default_rng(seed).uniform(1.0, 16.0, n))
    p = jax.random.normal(jax.random.PRNGKey(seed), (n, 3), dtype=jnp.float64)
    p = p - mass[:, None] * (p.sum(0) / mass.sum())
    v_com = jnp.array([speed_internal, 0.0, 0.0])
    return p + mass[:, None] * v_com, p, mass


def test_restart_loses_com_motion(caplog):
    """Momentum states, the flexible-cell state (which stores velocity) and bare momenta;
    a warning only when the box was drifting."""
    from so3lr.cli.so3lr_md import remove_restart_com_momentum, remove_restart_com_motion
    drifting, still, mass = _drifting()
    zeros = jnp.zeros_like(drifting)
    nve = jax_md.simulate.NVEState(position=zeros, momentum=drifting, force=zeros, mass=mass[:, None])
    flex = jax_md.simulate.NPTNoseHooverFlexState(
        position=zeros, velocity=drifting / mass[:, None], force=zeros, mass=mass[:, None],
        reference_box=None, box_position=None, box_velocity=None, box_mass=None,
        barostat=None, thermostat=None, stress_tensor=None)
    with caplog.at_level('INFO', logger='SO3LR'):
        for m in (mass, mass[:, None]):                  # jax-md keeps [n] or [n, 1]
            npt.assert_allclose(remove_restart_com_momentum(drifting, m), still, atol=1e-13)
        npt.assert_allclose(remove_restart_com_motion(nve).momentum, still, atol=1e-13)
        npt.assert_allclose(remove_restart_com_motion(flex).momentum, still, atol=1e-13)
    assert caplog.text.count('drifting as a whole') == 4
    assert f"{0.01 * jax_md.units.metal_unit_system()['time']:.2e} A/ps" in caplog.text
    caplog.clear()
    with caplog.at_level('INFO', logger='SO3LR'):
        npt.assert_allclose(remove_restart_com_motion(nve.set(momentum=still)).momentum, still, atol=1e-13)
    assert 'drifting' not in caplog.text and 'removed centre-of-mass motion' in caplog.text


@pytest.mark.slow
def test_cli_restart_removes_com_drift(tmp_path):
    """A restart file whose box drifts (written before the net-force removal) continues
    without the drift, and the log says so."""
    import subprocess
    from subprocess_env import so3lr_subprocess_env
    acetone = pathlib.Path(__file__).parent / 'test_data' / 'acetone.xyz'

    def so3lr(*args):
        run = subprocess.run(['so3lr', 'nvt', '--input', str(acetone), '--engine', 'standard', '--no-relax',
                              '--md-cycles', '2', '--md-steps', '2', *args],
                             cwd=tmp_path, capture_output=True, text=True, env=so3lr_subprocess_env(), timeout=900)
        assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]

    so3lr('--output', 'a.xyz', '--restart-save', 'a.npz')
    a = dict(np.load(tmp_path / 'a.npz', allow_pickle=False))
    mass = a['mass'].reshape(-1, 1)
    a['momentum'] = a['momentum'] + mass * np.array([0.01, 0.0, 0.0])    # ~1 A/ps
    np.savez(tmp_path / 'drift.npz', **a)
    so3lr('--output', 'b.xyz', '--restart-load', 'drift.npz', '--restart-save', 'b.npz')
    assert 'drifting as a whole' in (tmp_path / 'b.log').read_text()
    total = np.load(tmp_path / 'b.npz')['momentum'].sum(0)
    assert np.abs(total).max() < 1e-8 * mass.sum(), total
