"""tune-ewald's error estimates: the Ewald k-space bound must predict the actual
reciprocal-space force error, and the estimates keep their values."""

import functools

import jax.numpy as jnp
import numpy as np
import pytest


COULOMB_SCALE = 14.399645351950548


def _reciprocal_forces(positions, charges, box, smearing, spacing):
    """Plain-numpy Ewald reciprocal-space forces in a cubic box (eV/A)."""
    kcut = 2 * np.pi / spacing
    nmax = int(np.ceil(kcut * box / (2 * np.pi)))
    grid = np.arange(-nmax, nmax + 1)
    n = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), -1).reshape(-1, 3)
    k = 2 * np.pi * n / box
    k2 = (k**2).sum(1)
    keep = (k2 > 0) & (k2 <= kcut**2)
    k, k2 = k[keep], k2[keep]
    phase = np.exp(1j * positions @ k.T)
    structure_factor = (charges[:, None] * phase).sum(0)
    green = 4 * np.pi / k2 * np.exp(-k2 * smearing**2 / 2)
    im = np.imag(np.conj(structure_factor)[None, :] * phase)
    return COULOMB_SCALE / box**3 * charges[:, None] * ((im * green) @ k)


def _bound(positions, charges, box, smearing, spacing):
    from so3lr.cli.tune_ewald import EwaldErrorBounds

    bounds = EwaldErrorBounds(
        charges=jnp.asarray(charges[:, None]),
        cell=jnp.asarray(np.eye(3) * box),
        positions=jnp.asarray(positions),
    )
    return float(bounds.err_kspace(smearing=smearing, spacing=spacing))


BOX, SMEARING, N_ATOMS = 15.0, 1.5, 100


@functools.lru_cache(maxsize=None)
def _random_case(charge_scale):
    """Random neutral charges in a cubic box, with converged reciprocal forces.

    The converged reference (spacing 0.75, ~34k k-vectors) is the expensive part
    and does not depend on the spacing under test, so it is computed once per
    charge scale.
    """
    rng = np.random.default_rng(0)
    positions = rng.uniform(0, BOX, (N_ATOMS, 3))
    charges = rng.uniform(-0.5, 0.5, N_ATOMS)
    charges = charge_scale * (charges - charges.mean())
    reference = _reciprocal_forces(positions, charges, BOX, SMEARING, 0.75)
    return positions, charges, reference


@pytest.mark.parametrize("charge_scale", [1.0, 3.0])
@pytest.mark.parametrize("spacing", [2.2, 3.0])
def test_ewald_kspace_bound_matches_measured_force_error(charge_scale, spacing):
    positions, charges, reference = _random_case(charge_scale)

    truncated = _reciprocal_forces(positions, charges, BOX, SMEARING, spacing)
    measured = np.sqrt(np.mean(np.sum((truncated - reference) ** 2, axis=1)))

    ratio = measured / _bound(positions, charges, BOX, SMEARING, spacing)
    assert 0.5 < ratio < 2.0, ratio


@pytest.mark.parametrize("charge_scale", [1.0, 3.0])
@pytest.mark.parametrize("spacing", [2.5, 1.5])
def test_pme_kspace_bound_matches_measured_force_error(charge_scale, spacing, x64):
    """Petersen's PME k-space bound predicts the actual B-spline SPME (p3m) RMS force
    error against converged Ewald reciprocal forces within a factor of two."""
    import jax
    import jaxpme
    from so3lr.cli.tune_ewald import COULOMB_CONSTANT, PMEErrorBounds

    positions, charges, reference = _random_case(charge_scale)
    cell = jnp.eye(3, dtype=jnp.float64) * BOX
    R = jnp.asarray(positions, dtype=jnp.float64)
    q = jnp.asarray(charges, dtype=jnp.float64)
    solver = jaxpme.solvers.p3m(jaxpme.potentials.potential(), interpolation_nodes=4)
    k_grid = jaxpme.kspace.get_kgrid_mesh(cell, mesh_spacing=jnp.array([spacing], dtype=jnp.float64))
    reciprocal_cell = jaxpme.kspace.get_reciprocal(cell)
    kvectors = jaxpme.kspace.generate_kvectors(
        reciprocal_cell, k_grid.shape, dtype=jnp.float64, for_ewald=False
    )
    sm = jnp.asarray(SMEARING, dtype=jnp.float64)
    vol = jnp.abs(jnp.linalg.det(cell))
    pbc = jnp.array([True, True, True])

    def energy(pos):
        pot = solver.kspace(sm, q, reciprocal_cell, k_grid, kvectors, pos, vol, cell, pbc)
        return COULOMB_CONSTANT * jnp.sum(q * pot)

    pme_forces = np.asarray(-jax.grad(energy)(R))
    measured = np.sqrt(np.mean(np.sum((pme_forces - reference) ** 2, axis=1)))
    bounds = PMEErrorBounds(
        charges=jnp.asarray(charges[:, None], dtype=jnp.float64),
        cell=cell,
        positions=R,
    )
    estimate = float(bounds.err_kspace(smearing=SMEARING, spacing=spacing, interpolation_nodes=4))
    ratio = measured / estimate
    assert 0.5 < ratio < 2.0, ratio


def _neutral_box():
    return dict(charges=jnp.asarray(np.array([0.5, -0.5] * 4)[:, None]),
                cell=jnp.diag(jnp.array([20.0, 25.0, 30.0])), positions=jnp.zeros((8, 3)))


def test_estimates_keep_their_values():
    """The Kolafa-Perram and Petersen estimates keep their values for the same structure
    and parameters. PME's take h from the mesh jax-pme builds (32 x 64 x 64 points here)
    and scale with 1 / sqrt(V) so the force-error bound is intensive."""
    from so3lr.cli.tune_ewald import EwaldErrorBounds, PMEErrorBounds

    ewald = EwaldErrorBounds(**_neutral_box())
    assert ewald.err_kspace(smearing=2.0, spacing=3.0) == pytest.approx(8.89619561939042e-06, rel=1e-6)
    assert ewald.err_rspace(smearing=2.0, cutoff=10.0) == pytest.approx(1.959476866247133e-07, rel=1e-6)
    pme = PMEErrorBounds(**_neutral_box())
    for nodes, value in ((3, 8.286632952216589e-05), (4, 1.3603378316467617e-05),
                         (5, 2.976908549231766e-06)):
        assert pme.err_kspace(smearing=2.0, spacing=1.55, interpolation_nodes=nodes) == \
            pytest.approx(value, rel=1e-6)


def test_pme_kspace_bound_is_intensive_at_constant_density():
    """Doubling a periodic box at constant number density and mesh spacing keeps the
    Petersen RMS force-error bound invariant (intensive, units eV/A)."""
    from so3lr.cli.tune_ewald import PMEErrorBounds

    estimates = []
    for side, n_atoms in ((16.0, 200), (32.0, 1600), (64.0, 12800)):
        charges = jnp.asarray(np.array([0.5, -0.5] * (n_atoms // 2))[:, None])
        bounds = PMEErrorBounds(
            charges=charges,
            cell=jnp.eye(3) * side,
            positions=jnp.zeros((n_atoms, 3)),
        )
        estimates.append(bounds.err_kspace(smearing=2.0, spacing=1.55, interpolation_nodes=4))
    assert estimates[1] == pytest.approx(estimates[0], rel=1e-12)
    assert estimates[2] == pytest.approx(estimates[0], rel=1e-12)


@pytest.mark.parametrize("side", [20.0, 31.7, 64.5, 68.03])
def test_pme_candidate_spacings_give_their_mesh(side):
    """A candidate of m gets 2**m mesh points along the shortest side from jax-pme, which
    pads its mesh to a power of two (the earlier 2 L / (2**m - 1) gave 2**(m+1))."""
    from so3lr.cli.tune_ewald import pme_mesh_spacing
    from so3lr.mlff.utils.kspace_utils import kspace_grid_shape

    for m in range(2, 9):
        shape = kspace_grid_shape("pme", pme_mesh_spacing(side, m), np.diag([side, 1.5 * side, 2 * side]))
        assert shape[0] == 2 ** m, (m, shape)


@pytest.mark.parametrize("start,stop,step,expected", [
    (12, 7, -2, [12, 10, 8]), (12, 8, -2, [12, 10, 8]), (2, 6, 2, [2, 4, 6]),
    (2.0, 6.0, 1.5, [2.0, 3.5, 5.0]), (15, 15, -2, [15])])
def test_candidate_ranges_stay_within_their_bounds(start, stop, step, expected):
    """cutoff_lo 7 with cutoff_hi 12, step 2 tried 6 A as well (#42 item 4)."""
    from so3lr.cli.tune_ewald import _inclusive
    assert list(_inclusive(start, stop, step)) == pytest.approx(expected)


def test_recommendation_breaks_timing_ties_by_error():
    """Of the candidates within the accuracy and as fast as the fastest (a shared timing,
    or within 3 %), the smallest error; none within the accuracy gives None."""
    from so3lr.cli.tune_ewald import recommended_index
    errors = [5e-4, 2e-4, 3e-3, 1e-4, 9.7e-4, 3.8e-4]
    timings = [1.0, 1.0, float("inf"), 2.0, 0.99, 1.02]
    assert recommended_index(errors, timings, 1e-3) == 1
    assert recommended_index(errors, timings, 1e-3, tolerance=0.0) == 4
    assert recommended_index(errors, timings, 1e-5) is None


def _charged_box(n=60, box=14.0, seed=1):
    rng = np.random.default_rng(seed)
    positions = rng.uniform(0, box, (n, 3))
    charges = rng.uniform(-0.6, 0.6, n)
    return positions, charges - charges.mean(), box


@pytest.mark.parametrize("kernel", ["erf", "pme"])
def test_sampled_pair_forces_match_autograd(kernel, x64):
    """SamplePairs' forces (F_i = -2 de/dr along r_i - r_j, the pairs of the sampled atoms
    only) equal the gradient of the energy summed over every pair, on all atoms and on a
    sample of them."""
    from jax_md import space
    from so3lr.cli.tune_ewald import COULOMB_CONSTANT, SamplePairs, get_forces_rs
    from so3lr.mlff.nn.observable.observable_sparse import (coulomb_erf,
                                                            coulomb_erf_shifted_force_smooth_pme)

    positions, charges, box = _charged_box()
    R, q = jnp.asarray(positions, jnp.float64), jnp.asarray(charges, jnp.float64)
    displacement, _ = space.periodic(box)
    cutoff = 6.5
    # every ordered pair within the cutoff (minimum image), as so3lr's sparse lists hold them
    d = positions[:, None] - positions[None]
    r = np.linalg.norm(d - box * np.round(d / box), axis=-1)
    idx = jnp.asarray(np.stack(np.nonzero((r < cutoff) & (r > 0))))
    params = (dict(cutoff=2.0) if kernel == "erf"
              else dict(cutoff=cutoff, cuton=4.5, smearing=2.0))
    energy = coulomb_erf if kernel == "erf" else coulomb_erf_shifted_force_smooth_pme
    reference = get_forces_rs(energy, R, q, displacement, idx_i=idx[0], idx_j=idx[1],
                              ke=COULOMB_CONSTANT, sigma=4.0, **params)

    every = SamplePairs(R, displacement, cutoff)
    assert every.n == len(R)
    forces = every.forces(energy, q, cutoff, ke=COULOMB_CONSTANT, sigma=4.0, **params)
    np.testing.assert_allclose(forces, reference, rtol=1e-9, atol=1e-11)

    some = SamplePairs(R, displacement, cutoff, n_sample=17, chunk=8)
    assert some.n == 17
    forces = some.forces(energy, q, cutoff, ke=COULOMB_CONSTANT, sigma=4.0, **params)
    np.testing.assert_allclose(forces, np.asarray(reference)[some.sample], rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("method,nodes", [("pme", (3, 3)), ("pme", (4, 5)), ("p3m", (2, 2)),
                                          ("p3m", (5, 4))])
def test_unsupported_interpolation_orders_are_refused_up_front(method, nodes, monkeypatch):
    """Refused before the geometry is read (the input file does not exist) or the model
    is built."""
    from so3lr.cli import so3lr_md, tune_ewald

    monkeypatch.setattr(so3lr_md, "setup_jax_globals", lambda **_: None)
    monkeypatch.setattr(tune_ewald, "setup_logger", lambda *_: None)
    settings = dict(kspace_electrostatics=method, nodes_lo=nodes[0], nodes_hi=nodes[1],
                    input_file="missing.xyz")
    with pytest.raises(ValueError, match="interpolation nodes"):
        tune_ewald.tune(settings)


@pytest.mark.parametrize("model,disp_scale,legacy", [
    ("so3lr-tauri-s-2602", 1.2, False), ("so3lr-tauri-m-2602", 1.0, False),
    ("so3lr-tauri-l-2602", 1.2, False), ("so3lr-tauri-s-2606", 1.0, False),
    ("so3lr-tauri-m-2606", 1.0, False), ("so3lr-tauri-l-2606", 1.0, False),
    ("so3lr", 1.2, True)])
def test_error_estimates_take_the_models_pair_settings(model, disp_scale, legacy):
    """The error estimates evaluate the model's own pair functions, so they take its
    electrostatic and dispersion widths (the dispersion width differs between models,
    even within one Tauri generation) and the legacy so3lr's free-atom tables."""
    from so3lr.cli.tune_ewald import model_pair_settings
    assert model_pair_settings(model) == dict(electrostatic_energy_scale=4.0,
                                              dispersion_energy_scale=disp_scale, legacy=legacy)


# --- Fast mocked / unit coverage for tune_ewald.py -------------------------

def test_cell_is_present_and_error_bound_edge_guards():
    from so3lr.cli.tune_ewald import PMEErrorBounds, cell_is_present, pme_mesh_spacing

    assert not cell_is_present(None)
    assert not cell_is_present(np.zeros((3, 3)))
    assert cell_is_present(np.diag([10.0, 12.0, 14.0]))
    assert cell_is_present(np.array([[10.0, 1.0, 2.0], [1.0, 10.0, 1.0], [2.0, 1.0, 10.0]]))

    with pytest.raises(ValueError, match="m >= 2"):
        pme_mesh_spacing(20.0, 1)

    pme = PMEErrorBounds(**_neutral_box())
    with pytest.raises(ValueError, match="interpolation orders"):
        pme.err_kspace(smearing=2.0, spacing=1.5, interpolation_nodes=99)


def test_dispersion_vdw_qdo_energy_switching_and_legacy_modes():
    from so3lr.cli.tune_ewald import dispersion_vdw_QDO_energy

    ratios = jnp.array([1.0, 1.0], dtype=jnp.float32)
    c6 = jnp.array([1.15, 0.95], dtype=jnp.float32)
    z = jnp.array([1, 8], dtype=jnp.int32)
    idx_i = jnp.array([0, 1], dtype=jnp.int32)
    idx_j = jnp.array([1, 0], dtype=jnp.int32)

    r_near = jnp.array([3.0, 3.0], dtype=jnp.float32)
    e_raw = dispersion_vdw_QDO_energy(ratios, r_near, idx_i, idx_j, z, 1.0, None, None, c6_ratios=c6, legacy=False)
    assert np.all(np.isfinite(e_raw)) and np.all(np.asarray(e_raw) < 0.0)

    # Inside the damping window (cutoff_lr=5.0, damping=2.0 -> x_on=3.0, x_off=5.0)
    r_mid = jnp.array([4.0, 4.0], dtype=jnp.float32)
    e_mid_raw = dispersion_vdw_QDO_energy(ratios, r_mid, idx_i, idx_j, z, 1.0, None, None, c6_ratios=c6, legacy=False)
    e_mid_sw = dispersion_vdw_QDO_energy(ratios, r_mid, idx_i, idx_j, z, 1.0, 5.0, 2.0, c6_ratios=c6, legacy=False)
    assert np.all(np.abs(np.asarray(e_mid_sw)) < np.abs(np.asarray(e_mid_raw)))

    # Past cutoff_lr, switching function zeroes dispersion energy
    r_far = jnp.array([5.5, 6.0], dtype=jnp.float32)
    e_far = dispersion_vdw_QDO_energy(ratios, r_far, idx_i, idx_j, z, 1.0, 5.0, 2.0, c6_ratios=c6, legacy=False)
    np.testing.assert_allclose(e_far, 0.0, atol=1e-7)

    # Legacy table branch
    e_legacy = dispersion_vdw_QDO_energy(ratios, r_near, idx_i, idx_j, z, 1.2, None, None, c6_ratios=ratios, legacy=True)
    assert np.all(np.isfinite(e_legacy)) and np.all(np.asarray(e_legacy) < 0.0)


def test_grid_search_validates_accuracy_and_skips_timing_infeasible_candidates():
    from so3lr.cli.tune_ewald import grid_search

    candidates = [{"cutoff": 8.0}, {"cutoff": 10.0}, {"cutoff": 12.0}]
    err_map = {8.0: 5e-2, 10.0: 1e-3, 12.0: 2e-4}
    timed = []

    def time_fn(cutoff, **_):
        timed.append(cutoff)
        return 0.01 * cutoff

    with pytest.raises(ValueError, match="not a float"):
        grid_search(candidates, lambda cutoff: err_map[cutoff], time_fn, accuracy=1)

    out_cands, errors, timings = grid_search(
        candidates, lambda cutoff: err_map[cutoff], time_fn, accuracy=2e-3
    )
    assert out_cands == candidates
    assert errors == pytest.approx([5e-2, 1e-3, 2e-4])
    assert timings[0] == float("inf")
    assert timings[1:] == pytest.approx([0.10, 0.12])
    assert timed == [10.0, 12.0]


def test_force_call_timer_caches_by_cutoff_and_grid_shape():
    from so3lr.cli.tune_ewald import force_call_timer

    calls = []

    def fake_force_fn(pos, *, neighbor_lr, k_grid, k_smearing):
        calls.append((neighbor_lr.shape, None if k_grid is None else k_grid.shape))
        return pos

    cell = jnp.eye(3) * 20.0
    pos = jnp.zeros((3, 3))
    nbrs = jnp.array([[0, 1], [1, 0]])
    dists = jnp.array([2.0, 2.0])
    timer = force_call_timer(
        cell, pos, nbrs, dists, fake_force_fn, kspace_electrostatics="pme", n_warmup=1, n_repeat=2
    )
    # Two spacings that produce the same power-of-two PME mesh reuse the cached timing
    t1 = timer(cutoff=10.0, smearing=2.0, spacing=1.55)
    t2 = timer(cutoff=10.0, smearing=3.0, spacing=1.56)
    assert t1 == t2
    assert len(calls) == 3  # 1 warmup + 2 repeat, not 6


def test_native_error_bounds_electrostatics_and_dispersion_with_caching(monkeypatch):
    import math
    from so3lr.cli import tune_ewald as te

    class _FakePairs:
        def __init__(self):
            self.calls = []

        def forces(self, energy, q, r_max, **params):
            self.calls.append((energy.__name__, r_max, params))
            if r_max == math.inf:
                return jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
            if energy.__name__ == "coulomb_erf":
                return jnp.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
            return jnp.array([[1.0, 2.0, 0.0], [1.0, 2.0, 0.0]])

    fake_pairs = _FakePairs()
    bounds = te.NativeErrorBounds(
        charges=jnp.array([0.5, -0.5]), pairs=fake_pairs, electrostatic_energy_scale=4.0
    )
    err = bounds(cutoff=10.0)
    # rspace_sr RMS = 2.0, rspace_lr RMS = 1.0 -> sqrt(5.0)
    assert err == pytest.approx(math.sqrt(5.0))
    assert fake_pairs.calls[-1][2]["cuton"] == pytest.approx(4.5)
    assert fake_pairs.calls[-1][2]["cutoff"] == pytest.approx(10.0)

    # Dispersion bounds: truncated forces cached per cutoff across damping widths
    disp_calls = []

    def fake_get_forces_rs(energy_partial, positions, h, disp, idx_i, idx_j):
        kw = energy_partial.keywords
        disp_calls.append((kw.get("cutoff_lr"), kw.get("cutoff_lr_damping")))
        if kw.get("cutoff_lr") is None:
            return jnp.zeros((2, 3))
        if kw.get("cutoff_lr_damping") is None:
            return jnp.ones((2, 3)) * 0.5
        return jnp.ones((2, 3)) * (0.5 + 0.1 * kw["cutoff_lr_damping"])

    monkeypatch.setattr(te, "get_forces_rs", fake_get_forces_rs)
    d_bounds = te.NativeErrorBounds_Dispersion(
        hirshfeld_ratios=jnp.ones(2),
        positions=jnp.zeros((2, 3)),
        displacement=lambda a, b: a - b,
        nbrs_lr=jnp.array([[0, 1], [1, 0]]),
        nbrs_lr_distances=jnp.array([3.0, 3.0]),
        atomic_numbers=np.array([1, 1]),
        dispersion_energy_scale=1.0,
        c6_ratios=jnp.ones(2),
        legacy=False,
    )
    e1 = d_bounds(cutoff=10.0, cutoff_lr_damping=2.0)
    e2 = d_bounds(cutoff=10.0, cutoff_lr_damping=3.0)
    assert e2 > e1 > 0.0
    # 1 reference + 1 cached truncated(10.0) + 2 switched calls = 4 total
    assert disp_calls == [(None, None), (10.0, None), (10.0, 2.0), (10.0, 3.0)]


def test_tune_helpers_build_expected_candidate_grids(monkeypatch):
    from so3lr.cli import tune_ewald as te

    captured_kwargs = {}

    class _StubBounds:
        def __init__(self, **kwargs):
            captured_kwargs.clear()
            captured_kwargs.update(kwargs)

        def __call__(self, **cand):
            return 1e-4

    cell = jnp.diag(jnp.array([20.0, 24.0, 28.0]))
    pos = jnp.zeros((4, 3))
    q = jnp.zeros((4, 1))
    time_fn = lambda **_: 0.01

    monkeypatch.setattr(te, "EwaldErrorBounds_SR", _StubBounds)
    cands, errs, times = te.tune_ewald(
        charges=q, cell=cell, positions=pos, pairs=None, time_fn=time_fn,
        cutoff_lo=8.0, cutoff_hi=10.0, cutoff_it=2.0,
        smear_lo=2.0, smear_hi=4.0, smear_it=2.0,
        ns_lo=4, ns_hi=5, accuracy=1e-2,
        model_kwargs={"cutoff_sr": 4.5, "electrostatic_energy_scale": 4.0},
    )
    assert len(cands) == 2 * 2 * 2
    assert sorted({c["spacing"] for c in cands}) == pytest.approx(sorted([20.0 / 4, 20.0 / 5]))
    assert all(t == 0.01 for t in times) and all(e == 1e-4 for e in errs)
    assert captured_kwargs["electrostatic_energy_scale"] == 4.0

    monkeypatch.setattr(te, "PMEErrorBounds_SR", _StubBounds)
    cands_pme, _, _ = te.tune_pme(
        charges=q, cell=cell, positions=pos, pairs=None, time_fn=time_fn,
        cutoff_lo=8.0, cutoff_hi=10.0, cutoff_it=2.0,
        smear_lo=2.0, smear_hi=2.0, smear_it=2.0,
        nodes_lo=4, nodes_hi=4, mesh_lo=5, mesh_hi=6, accuracy=1e-2,
        model_kwargs={"cutoff_sr": 4.5, "electrostatic_energy_scale": 4.0},
    )
    assert len(cands_pme) == 4
    assert sorted({c["spacing"] for c in cands_pme}) == pytest.approx(
        sorted([te.pme_mesh_spacing(20.0, 5), te.pme_mesh_spacing(20.0, 6)])
    )
    assert all(c["interpolation_nodes"] == 4 for c in cands_pme)

    monkeypatch.setattr(te, "NativeErrorBounds", _StubBounds)
    cands_sr, _, _ = te.tune_sr(
        charges=q, cell=cell, positions=pos, pairs=None, time_fn=time_fn,
        cutoff_lo=10.0, cutoff_hi=14.0, cutoff_it=2.0, accuracy=1e-2,
        model_kwargs={"cutoff_sr": 4.5, "electrostatic_energy_scale": 4.0},
    )
    assert [c["cutoff"] for c in cands_sr] == pytest.approx([14.0, 12.0, 10.0])

    monkeypatch.setattr(te, "NativeErrorBounds_Dispersion", _StubBounds)
    cands_disp, _, _ = te.tune_dispersion_sr(
        hirshfeld_ratios=jnp.ones(4), cell=cell, positions=pos,
        displacement=lambda a, b: a - b, nbrs_lr=jnp.zeros((2, 1), dtype=jnp.int32),
        nbrs_lr_distances=jnp.ones(1), time_fn=time_fn,
        cutoff_lo=10.0, cutoff_hi=12.0, cutoff_it=2.0,
        damp_lo=2.0, damp_hi=3.0, damp_it=1.0, accuracy=1e-2,
        model_kwargs={"dispersion_energy_scale": 1.0, "legacy": False, "atomic_numbers": np.ones(4, int)},
        c6_ratios=jnp.ones(4),
    )
    assert len(cands_disp) == 4
    assert sorted({c["cutoff_lr_damping"] for c in cands_disp}) == pytest.approx([2.0, 3.0])
    assert captured_kwargs["c6_ratios"] is not None


def test_tune_validation_and_input_errors(tmp_path, monkeypatch):
    from ase import Atoms
    from ase.io import write
    from so3lr.cli import so3lr_md, tune_ewald as te

    monkeypatch.setattr(so3lr_md, "setup_jax_globals", lambda **_: None)
    monkeypatch.setattr(te, "setup_logger", lambda *_: None)

    with pytest.raises(ValueError, match="Unknown kspace_electrostatics type"):
        te.tune({"kspace_electrostatics": "bogus", "lr_cutoff": 10.0, "precision": "float32"})

    with pytest.raises(ValueError, match="Unknown kspace_electrostatics type"):
        te.tune({"kspace_electrostatics": None, "kspace_dispersion": None, "lr_cutoff": 10.0, "precision": "float32"})

    with pytest.raises(ValueError, match="Initial geometry file path must be provided"):
        te.tune({"kspace_electrostatics": "ewald", "lr_cutoff": 10.0, "precision": "float32"})

    with pytest.raises(FileNotFoundError, match="Cannot find initial geometry file"):
        te.tune({
            "kspace_electrostatics": "ewald",
            "lr_cutoff": 10.0,
            "precision": "float32",
            "input_file": str(tmp_path / "missing.xyz"),
        })

    # Unreadable geometry raises RuntimeError
    bad_file = tmp_path / "corrupt.xyz"
    bad_file.write_text("not a valid xyz\n")
    with pytest.raises(RuntimeError, match="Failed to read geometry file"):
        te.tune({
            "kspace_electrostatics": "ewald",
            "lr_cutoff": 10.0,
            "precision": "float32",
            "input_file": str(bad_file),
        })

    # Cell smaller than 2 * max(lr_cutoff, cutoff_hi) trips minimum_image_problem
    small_box = tmp_path / "small.extxyz"
    write(small_box, Atoms("H2", positions=[[0, 0, 0], [0, 0, 1]], cell=[10.0, 10.0, 10.0], pbc=True))
    with pytest.raises(ValueError, match="tune-ewald:.*at least twice"):
        te.tune({
            "kspace_electrostatics": "ewald",
            "lr_cutoff": 8.0,
            "cutoff_hi": 10.0,
            "precision": "float32",
            "input_file": str(small_box),
        })


@pytest.mark.parametrize(
    "mode_settings, use_flash, helper_name, fake_result, expect_met",
    [
        (
            {"kspace_electrostatics": "ewald", "accuracy": 1e-2},
            False,
            "tune_ewald",
            ([{"cutoff": 10.0, "smearing": 2.0, "spacing": 4.0}], [5e-4], [0.02]),
            True,
        ),
        (
            {"kspace_electrostatics": "pme", "accuracy": 1e-2},
            True,
            "tune_pme",
            ([{"cutoff": 10.0, "smearing": 2.0, "spacing": 1.5, "interpolation_nodes": 4}], [5e-4], [0.01]),
            True,
        ),
        (
            {"kspace_electrostatics": "p3m", "nodes_lo": 4, "nodes_hi": 5, "accuracy": 1e-5},
            False,
            "tune_pme",
            (
                [
                    {"cutoff": 10.0, "smearing": 2.0, "spacing": 1.5, "interpolation_nodes": 4},
                    {"cutoff": 12.0, "smearing": 2.0, "spacing": 1.5, "interpolation_nodes": 5},
                ],
                [5e-3, 1e-3],
                [float("inf"), float("inf")],
            ),
            False,
        ),
        (
            {"kspace_electrostatics": "cutoff", "accuracy": 1.0},
            False,
            "tune_sr",
            ([{"cutoff": 12.0}], [0.1], [0.005]),
            True,
        ),
        (
            {"kspace_electrostatics": None, "kspace_dispersion": "cutoff", "accuracy": 1e-2},
            False,
            "tune_dispersion_sr",
            ([{"cutoff": 12.0, "cutoff_lr_damping": 2.0}], [5e-4], [0.006]),
            True,
        ),
    ],
)
def test_tune_orchestration_modes_and_infeasible_fallback(
    tmp_path, monkeypatch, mode_settings, use_flash, helper_name, fake_result, expect_met
):
    from types import SimpleNamespace
    from unittest import mock
    from ase import Atoms
    from ase.io import write
    from so3lr.cli import so3lr_md, tune_ewald as te

    monkeypatch.setattr(so3lr_md, "setup_jax_globals", lambda **_: None)
    monkeypatch.setattr(te, "setup_logger", lambda *_: None)
    monkeypatch.setattr(
        te, "model_pair_settings",
        lambda *_: {"electrostatic_energy_scale": 4.0, "dispersion_energy_scale": 1.0, "legacy": False},
    )

    geom_path = tmp_path / "box.extxyz"
    write(geom_path, Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]], cell=[30.0, 30.0, 30.0], pbc=True))

    if use_flash:
        monkeypatch.setattr(te, "_flash_setup", lambda *a, **k: (jnp.zeros((2, 1)), lambda **_: 0.01))
        monkeypatch.setattr(
            te, "_neighbour_list_setup",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("should use flash setup")),
        )
    else:
        monkeypatch.setattr(te, "_flash_setup", lambda *a, **k: None)
        nl = SimpleNamespace(
            charges=jnp.zeros((2, 1)),
            hirshfeld_ratios=jnp.ones(2),
            c6_ratios=jnp.ones(2),
            time_fn=lambda **_: 0.02,
            cutoff_sr=4.5,
            nbrs_lr_idx=jnp.array([[0, 1], [1, 0]]),
            nbrs_lr_distances=jnp.array([1.0, 1.0]),
        )
        monkeypatch.setattr(te, "_neighbour_list_setup", lambda *a, **k: nl)

    monkeypatch.setattr(te, "SamplePairs", lambda *a, **k: SimpleNamespace(n=2, r=jnp.ones(2)))
    monkeypatch.setattr(te, helper_name, lambda *a, **k: fake_result)

    reported = {}
    orig_report = te._report_recommendation

    def capture_report(rec, error, timing, accuracy, *, met, kspace, command):
        reported.update(rec=rec, error=error, timing=timing, met=met, kspace=kspace, command=command)
        orig_report(rec, error, timing, accuracy, met=met, kspace=kspace, command=command)

    monkeypatch.setattr(te, "_report_recommendation", capture_report)

    warnings = []
    with mock.patch.object(te.logger, "warning", side_effect=lambda msg, *a, **k: warnings.append(msg)):
        te.tune({
            "input_file": str(geom_path),
            "lr_cutoff": 10.0,
            "cutoff_hi": 12.0,
            "precision": "float32",
            **mode_settings,
        })

    assert reported["met"] is expect_met
    if not expect_met:
        assert any("No parameter meets the accuracy requirement" in w for w in warnings)
        assert any("Timings use 4 interpolation nodes" in w for w in warnings)
        assert reported["rec"]["cutoff"] == 12.0  # smallest-error fallback
    else:
        assert reported["command"] is not None


@pytest.mark.parametrize("shape_kind", ["3x3", "3", "1", "invalid"])
def test_tune_box_shape_handling(tmp_path, monkeypatch, shape_kind):
    from types import SimpleNamespace
    from ase import Atoms
    from so3lr.cli import so3lr_md, tune_ewald as te

    monkeypatch.setattr(so3lr_md, "setup_jax_globals", lambda **_: None)
    monkeypatch.setattr(te, "setup_logger", lambda *_: None)
    monkeypatch.setattr(
        te, "model_pair_settings",
        lambda *_: {"electrostatic_energy_scale": 4.0, "dispersion_energy_scale": 1.0, "legacy": False},
    )
    monkeypatch.setattr(te, "_flash_setup", lambda *a, **k: None)
    monkeypatch.setattr(te, "SamplePairs", lambda *a, **k: SimpleNamespace(n=2, r=jnp.ones(2)))

    if shape_kind == "3x3":
        raw_cell = np.array([[30.0, 2.0, 1.0], [0.0, 30.0, 1.0], [0.0, 0.0, 30.0]])
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]], cell=raw_cell, pbc=True)
        monkeypatch.setattr(te, "read", lambda _: atoms)
        expected_cell = raw_cell
    elif shape_kind == "3":
        raw_cell = np.diag([30.0, 32.0, 34.0])
        atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]], cell=raw_cell, pbc=True)
        monkeypatch.setattr(te, "read", lambda _: atoms)
        expected_cell = raw_cell
    else:
        # Exercise the (1,) and invalid box-shape branches in tune()
        class _FakeCellArray:
            def __init__(self, arr):
                self.T = arr

        fake_atoms = Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]])
        arr = np.array([30.0]) if shape_kind == "1" else np.eye(2) * 30.0
        monkeypatch.setattr(fake_atoms, "get_cell", lambda: _FakeCellArray(arr))
        monkeypatch.setattr(te, "read", lambda _: fake_atoms)
        monkeypatch.setattr(te, "minimum_image_problem", lambda *a, **k: None)
        expected_cell = np.diag([30.0, 30.0, 30.0])

    seen_cell = {}

    def fake_nl_setup(settings, geometry, box, cell, *a, **k):
        seen_cell["cell"] = np.asarray(cell)
        return SimpleNamespace(
            charges=jnp.zeros((2, 1)), hirshfeld_ratios=jnp.ones(2), c6_ratios=jnp.ones(2),
            time_fn=lambda **_: 0.01, cutoff_sr=4.5,
            nbrs_lr_idx=jnp.array([[0, 1], [1, 0]]), nbrs_lr_distances=jnp.array([1.0, 1.0]),
        )

    monkeypatch.setattr(te, "_neighbour_list_setup", fake_nl_setup)
    monkeypatch.setattr(te, "tune_sr", lambda **k: ([{"cutoff": 10.0}], [0.05], [0.01]))

    settings = {
        "input_file": str(tmp_path / "dummy.xyz"),
        "kspace_electrostatics": "cutoff",
        "lr_cutoff": 10.0,
        "cutoff_hi": 10.0,
        "precision": "float32",
    }
    if shape_kind == "invalid":
        with pytest.raises(ValueError, match="Invalid box shape"):
            te.tune(settings)
    else:
        te.tune(settings)
        np.testing.assert_allclose(seen_cell["cell"], expected_cell, atol=1e-5)
