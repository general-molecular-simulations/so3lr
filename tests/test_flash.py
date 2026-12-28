"""SO3LR-Flash (``so3lr/flash``): the parts that run without a GPU here, and on a GPU it runs on
(NVIDIA, AMD Instinct) the engine against the neighbour-list potential.

Without a GPU: PME's mesh part and its strain derivative against jaxpme, the real-space
tables against so3lr's pair functions, the reasons the engine choice gives (every
settings key and model hyperparameter classified), the box free space runs in,
``so3lr nvt`` logging the engine it picked and, falling back to the neighbour-list
potential, why, and the MD driver around a stand-in for the engine (PySAGES runs as
perform_md's, the repeat of a cycle that overflowed). With one: ``python -m
so3lr.flash.verify`` on 12,288 waters (energy, forces, dE/d(strain), with and without
PME); ``so3lr opt``, ``so3lr eval``, MD and the ASE calculator against the neighbour-list
potential, periodic and with no box (12 and 1000 A cutoffs); PySAGES on flash against the
neighbour-list engine. With two or more: the same on several GPUs as on one, and MD on two.
"""
import functools
import itertools
import json
import pathlib
import subprocess
import sys

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)     # as setup_jax_globals does for every MD run
import jax.numpy as jnp  # noqa: E402

from so3lr.flash import check  # noqa: E402

try:
    from so3lr.flash import engine as E
except Exception as exc:                       # a JAX without Pallas-Triton
    pytest.skip(f"so3lr.flash does not import: {exc}", allow_module_level=True)

DATA = pathlib.Path(__file__).parent / "test_data"
KE = 14.399645351950548


def _cloud(n=300, seed=0):
    rng = np.random.default_rng(seed)
    L = np.array([13.1, 11.7, 14.9])
    R = rng.random((n, 3)) * L - 0.2 * L       # some outside the box, as in MD
    return rng, L, R


def _check(name, a, b, tol=1e-10):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    scale = max(float(np.abs(b).max()), 1e-30)
    assert float(np.abs(a - b).max()) <= tol * scale, f"{name}: max|diff| {np.abs(a - b).max():.2e} of {scale:.2e}"


@pytest.mark.parametrize("bspline", [False, True], ids=["pme", "p3m"])
@pytest.mark.parametrize("smearing,spacing,chunk", [(2.0, 1.55, 23), (4.0, 2.0, 1 << 20)])
def test_pme_electrostatics_matches_jaxpme(smearing, spacing, chunk, bspline):
    """Energy per atom, dE/dq, forces and dE/d(strain) of the mesh part (PME and P3M), float64."""
    import jaxpme
    rng, L, R = _cloud(n=64)
    q = rng.normal(size=len(R))
    mesh = E.pme_mesh_shape(list(L), spacing)
    pbc = jnp.array([True, True, True])
    kgrid = jaxpme.kspace.get_kgrid_mesh(jnp.diag(jnp.asarray(L)), mesh_spacing=jnp.array([spacing]))
    assert tuple(kgrid.shape) == mesh
    solver_cls = jaxpme.solvers.p3m if bspline else jaxpme.solvers.pme

    def e_ref(R, q, s=1.0):
        # box and positions scaled by s together, as jax-md's NPT strain (s per axis or one)
        cell = jnp.diag(jnp.asarray(L)) * s
        recip = jaxpme.kspace.get_reciprocal(cell)
        kvec = jaxpme.kspace.generate_kvectors(recip, kgrid.shape, dtype=jnp.float64, for_ewald=False)
        solver = solver_cls(jaxpme.potentials.potential(), interpolation_nodes=4)
        pot = solver.kspace(jnp.array([smearing]), q, recip, kgrid, kvec, R * s, jnp.prod(jnp.asarray(L) * s),
                            cell, pbc)
        return KE * q * pot

    @jax.jit
    def eval_both(R, q):
        er = e_ref(R, q)
        gR, gq = jax.grad(lambda r, c: e_ref(r, c).sum(), argnums=(0, 1))(R, q)
        # per axis: side a and positions along a scaled by s_a (semi-isotropic NPT); the sum is
        # the isotropic strain derivative
        w_r = jax.grad(lambda s: e_ref(R, q, s).sum())(jnp.ones(3))
        out = E.pme_electrostatics(tuple(R[:, a] for a in range(3)), q, list(L), mesh, smearing, KE,
                                   jnp.float64, chunk, bspline=bspline)
        return er, gR, gq, w_r, out

    er, gR, gq, w_ref, (e, g, f, w) = eval_both(jnp.asarray(R), jnp.asarray(q))
    _check("energy", e, er)
    _check("dE/dq", g, gq)
    _check("forces", jnp.stack(f, -1), -gR)
    _check("dE/dstrain", w, w_ref, 1e-9)


def test_pme_dispersion_matches_jaxpme():
    import jaxpme
    from ase.units import Bohr, Hartree
    from so3lr.mlff.nn.observable.observable_sparse import c6_raw_potential
    rng, L, R = _cloud(n=64, seed=1)
    qd = np.abs(rng.normal(size=len(R))) * 3.0 + 0.5
    smearing, spacing = 2.0, 1.55
    mesh = E.pme_mesh_shape(list(L), spacing)
    pbc = jnp.array([True, True, True])
    kgrid = jaxpme.kspace.get_kgrid_mesh(jnp.diag(jnp.asarray(L)), mesh_spacing=jnp.array([spacing]))

    def e_ref(R, qd, s=1.0):
        cell_b = jnp.diag(jnp.asarray(L)) * s / Bohr
        recip = jaxpme.kspace.get_reciprocal(cell_b)
        kvec = jaxpme.kspace.generate_kvectors(recip, kgrid.shape, dtype=jnp.float64, for_ewald=False)
        solver = jaxpme.solvers.pme(jaxpme.potentials.potential(custom_potential=c6_raw_potential()),
                                    interpolation_nodes=4)
        pot = solver.kspace(jnp.array([smearing / Bohr]), qd, recip, kgrid, kvec, R * s / Bohr,
                            jnp.prod(jnp.asarray(L) * s / Bohr), cell_b, pbc)
        return -qd * pot * Hartree

    @jax.jit
    def eval_both(R, qd):
        er = e_ref(R, qd)
        gR, gq = jax.grad(lambda r, c: e_ref(r, c).sum(), argnums=(0, 1))(R, qd)
        w_r = jax.grad(lambda s: e_ref(R, qd, s).sum())(jnp.ones(3))
        out = E.pme_dispersion(tuple(R[:, a] for a in range(3)), qd, list(L), mesh, smearing, Bohr,
                               Hartree, jnp.float64, 23)
        return er, gR, gq, w_r, out

    er, gR, gq, w_ref, (e, g, f, w) = eval_both(jnp.asarray(R), jnp.asarray(qd))
    _check("energy", e, er)
    _check("dE/dqd", g, gq)
    _check("forces", jnp.stack(f, -1), -gR)
    _check("dE/dstrain", w, w_ref, 1e-9)


@pytest.mark.parametrize("smearing", [None, 2.0])
def test_electrostatic_table(smearing):
    """The tabulated pair function against so3lr's, with and without PME."""
    from so3lr.mlff.nn.observable import observable_sparse as O
    rc, sigma = 10.0, 4.0
    phi, dphi, _ = E._phi_table(rc, sigma, 16384, smearing=smearing)
    grid = np.linspace(0.0, rc, 16385)
    r = np.linspace(0.3, rc - 1e-6, 2001)
    kw = dict(ke=1.0, sigma=sigma, cutoff=rc, cuton=0.45 * rc, neighborlist_format="ordered_sparse")
    one, i0, i1 = jnp.ones(2), jnp.zeros(len(r), int), jnp.ones(len(r), int)
    if smearing is None:
        ref = O.coulomb_erf_shifted_force_smooth(one, jnp.asarray(r), i0, i1, **kw)
    else:
        ref = O.coulomb_erf_shifted_force_smooth_pme(one, jnp.asarray(r), i0, i1, smearing=smearing, **kw)
    _check("phi", np.interp(r, grid, phi), ref, 1e-6)
    _check("dphi", dphi[2:-2], np.gradient(phi, grid)[2:-2], 1e-5)


def test_electrostatic_far_field():
    """A 1000 A cutoff (the gas phase's): the table out to 8 sigma, and past it the closed
    form the long-range kernel takes (_far_field), give so3lr's pair function and its
    derivative, and meet at the table's end; below 0.45 rc the closed form without its
    switching function is the same."""
    from so3lr.mlff.nn.observable import observable_sparse as O
    rc, sigma = 1000.0, 4.0
    end = 8.0 * sigma
    phi, dphi, h = E._phi_table(rc, sigma, 16384, end=end)
    assert h == end / 16384
    r = np.linspace(end, rc - 1e-6, 4001)
    far, dfar = (np.asarray(v) for v in E._far_field(jnp.asarray(r), rc))
    below = r < 0.45 * rc
    for a, b in zip(E._far_field(jnp.asarray(r[below]), rc, switch=False), (far[below], dfar[below])):
        _check("unswitched", a, b, 1e-15)
    kw = dict(ke=1.0, sigma=sigma, cutoff=rc, cuton=0.45 * rc, neighborlist_format="ordered_sparse")

    def ref(x):
        i0, i1 = jnp.zeros(x.shape, int), jnp.ones(x.shape, int)
        return O.coulomb_erf_shifted_force_smooth(jnp.ones(2), x, i0, i1, **kw)
    _check("phi", far, ref(jnp.asarray(r)), 1e-12)
    _check("dphi", dfar, jax.vmap(jax.grad(lambda x: ref(x[None])[0]))(jnp.asarray(r)), 1e-10)
    assert abs(far[0] - phi[-1]) < 1e-15 and abs(dfar[0] - dphi[-1]) < 1e-15


def test_c6_mesh_table():
    """lr(R) of the dispersion residual: the series and the closed form agree."""
    from ase.units import Bohr
    s = 2.0 / Bohr
    lr6, dlr6 = E._c6_lr_table(10.0, s, 16384, Bohr)
    grid = np.linspace(0.0, 10.0, 16385)
    R = grid[1:] / Bohr
    x = R ** 2 / (2.0 * s * s)
    ref = (1.0 - np.exp(-x) * (1.0 + x + 0.5 * x * x)) / R ** 6
    far = grid[1:] > 1.0
    _check("lr", lr6[1:][far], ref[far], 1e-9)
    _check("dlr/dr", dlr6[2:-2], np.gradient(lr6, grid)[2:-2], 1e-5)
    assert np.isclose(lr6[0], 1.0 / (6.0 * (2.0 * s * s) ** 3))


def test_legacy_pieces_match_so3lr():
    """The legacy so3lr's own pieces against the current so3lr modules (float64): LayerNorm, the
    Hirshfeld-ratio head, and the learnable ZBL repulsion from the repulsion kernel's tables."""
    import flax.linen as nn
    from so3lr.flash import blocks
    from so3lr.flash.loader import load_params
    from so3lr.mlff.nn.observable.observable_sparse import HirshfeldSparse, ZBLRepulsionSparse
    params, statics = load_params("so3lr", precision="float64")
    assert statics["legacy"] and not (statics["rms_norm"] or statics["qk_norm"])
    rng = np.random.default_rng(0)
    n = 40
    x = jnp.asarray(rng.normal(size=(n, 128)) * 2.0 + 0.5)
    z = jnp.asarray(rng.choice([1, 6, 7, 8, 9, 15, 16, 17], size=n))
    mask = jnp.ones(n)
    p = params["layers_1"]["layer_normalization_2"]
    _check("LayerNorm", blocks.layer_norm(p, x), nn.LayerNorm().apply({"params": p}, x), 1e-12)
    head = HirshfeldSparse(prop_keys=None, regression_dim=128, activation_fn=jax.nn.silu,
                           output_is_zero_at_init=False, legacy=True)
    ref = head.apply({"params": params["observables_2"]}, dict(x=x, atomic_numbers=z, node_mask=mask))
    _check("hirshfeld ratios", blocks.legacy_hirshfeld_head(params["observables_2"], x, z),
           ref["hirshfeld_ratios"], 1e-12)
    # ZBL, a pair per atom (float64 parameters, as the neighbour-list potential casts them)
    i, j = jnp.arange(n), jnp.asarray((np.arange(n) + rng.integers(1, n, n)) % n)
    d = jnp.asarray(rng.uniform(0.3, 1.6, n))
    cut = jnp.asarray(rng.uniform(0.1, 1.0, n))
    inputs = dict(atomic_numbers=z.astype(jnp.int32), node_mask=mask, cut=cut, idx_i=i, idx_j=j, d_ij=d)
    ref = ZBLRepulsionSparse(prop_keys=None).apply({"params": params["observables_0"]["zbl_repulsion"]},
                                                   inputs)["zbl_repulsion"]
    # as _sr_kernel takes the tables: [min(Z) - 1, max(Z) - 1]
    lo, hi = jnp.minimum(z[i], z[j]) - 1, jnp.maximum(z[i], z[j]) - 1
    y = (params["repulsion_a"][lo, hi] * jnp.exp(-params["repulsion_b"][lo, hi] * d[:, None])).sum(-1)
    e_pair = E._switch(d, 0.0, 1.5)[0] * cut * KE * z[i] * z[j] / d * y / 2.0
    np.testing.assert_allclose(e_pair, ref, rtol=1e-12)


def _water(reps):
    from ase.io import read
    return read(DATA / "water_64.xyz").repeat(reps)


SETTINGS = dict(ensemble="nvt", model_path=None, lr_cutoff=12.0)


@pytest.mark.parametrize("change,reason", [
    (dict(), None),
    (dict(ensemble="npt"), None),
    (dict(ensemble="npt", npt_coupling="semi-isotropic"), None),
    (dict(ensemble="npt", npt_coupling="semi_isotropic"), None),
    (dict(ensemble="npt", npt_coupling="anisotropic"), "not anisotropic"),
    (dict(ensemble="npt", dispersion_tail_correction=True), "tail correction"),
    (dict(kspace_electrostatics="pme"), None),
    (dict(kspace_electrostatics="p3m"), None),
    (dict(kspace_electrostatics="p3m", kspace_interp_nodes=6), "4 nodes"),
    (dict(kspace_electrostatics="ewald"), "PME and P3M, not ewald"),
    (dict(kspace_dispersion="p3m"), "not p3m"),
    (dict(kspace_dispersion="pme", kspace_dispersion_interp_nodes=6), "4 nodes"),
    (dict(observables=["dipole"]), "observables"),
    (dict(observables=[]), None),
    (dict(fixed_atom_indices=[0, 1]), "relax_before_run"),
    (dict(fixed_atom_indices=[0, 1], relax_before_run=False), None),
    (dict(fixed_atom_indices=[0, 1], relax_before_run=False, fixed_atom_constraint="Cartesian-Anchor"), None),
    (dict(fixed_atom_indices=[0, 1], relax_before_run=False, fixed_atom_constraint="cartesain"),
     "fixed_atom_constraint"),
    (dict(ensemble="npt", fixed_atom_indices=[0, 1], relax_before_run=False), "NPT box moves them"),
    (dict(mobile_atom_indices=[0, 1]), "mobile_atom_indices"),
    (dict(kspace_npt_cycles=10), None),
    (dict(ensemble="npt", kspace_npt_cycles=10), None),
    (dict(ensemble="npt", kspace_npt_cycles=10, kspace_electrostatics="pme"), "kspace_npt_cycles"),
    (dict(fixed_atom_constraint="cartesian_anchor", pysages_input="p.yaml"), None),
    (dict(cylinder_restraint_enabled=True, cylinder_restraint_radius=5.0), "cylindrical restraint"),
    (dict(cylinder_restraint_enabled=False, cylinder_restraint_axis=[0.0, 0.0, 1.0]), None),
    (dict(do_enhanced_sampling=True), None),
    (dict(do_enhanced_sampling=True, ensemble="nve", flash_mode="fast"), None),
    (dict(do_enhanced_sampling=True, ensemble="npt"), "enhanced sampling runs nvt and nve, not npt"),
    (dict(do_enhanced_sampling=True, ensemble="nvt-langevin"), "enhanced sampling runs nvt and nve"),
    (dict(do_enhanced_sampling=True, flash_mode="lean"), "enhanced sampling runs flash_mode fast"),
    (dict(do_enhanced_sampling=True, flash_devices=2), "enhanced sampling runs on one GPU"),
    (dict(do_enhanced_sampling=False, ensemble="npt"), None),
    (dict(buffer_size_multiplier_sr=1.5), None),
    (dict(some_new_setting=True), "does not know the setting 'some_new_setting'"),
    (dict(some_new_setting=None), None),
    (dict(model_path="so3lr-tauri-s-2602"), None),
    (dict(model_path="so3lr-tauri-l-2606"), None),
    (dict(model_path="so3lr-tauri-l-2602"), None),
    (dict(model_path="so3lr"), None),
    (dict(model_path="so3lr", kspace_electrostatics="pme", kspace_dispersion="pme"), None),
])
def test_engine_choice(monkeypatch, change, reason):
    """What auto picks for a GPU, given the settings (37 A of water)."""
    monkeypatch.setattr(check, "device_problem", lambda: None)
    problem = check.flash_problem(dict(SETTINGS, **change), _water((3, 3, 3)))
    assert (problem is None) if reason is None else (reason in problem), problem


def test_fixed_atoms_after_a_restart():
    """A restart skips the relaxation before MD, so flash then takes fixed atoms with the default relax_before_run."""
    assert check.settings_problem(dict(SETTINGS, fixed_atom_indices=[0, 1], restart_load_path="r.npz")) is None


def test_p3m_electrostatics_check_and_md_plumbing(monkeypatch):
    """flash_problem and cpu_problem accept 4-node kspace_electrostatics='p3m' and decline
    kspace_dispersion='p3m'; flash.md plumbs pme_bspline for electrostatics only."""
    from so3lr.flash import cpp, md as flash_md

    monkeypatch.setattr(check, "device_problem", lambda: None)
    monkeypatch.setattr(cpp, "problem", lambda: None)
    atoms = _water((3, 3, 3))
    base = dict(SETTINGS, kspace_electrostatics="p3m", kspace_interp_nodes=4)
    for problem_fn in (check.flash_problem, check.cpu_problem):
        assert problem_fn(base, atoms) is None
        assert problem_fn(dict(base, kspace_dispersion="pme"), atoms) is None
        bad_disp = problem_fn(dict(base, kspace_dispersion="p3m"), atoms)
        assert bad_disp is not None and "p3m" in bad_disp and "kspace_dispersion" in bad_disp
        bad_nodes = problem_fn(dict(base, kspace_interp_nodes=6), atoms)
        assert bad_nodes is not None and "4 nodes" in bad_nodes

    el, disp = flash_md._pme(base)
    assert el is not None and disp is None
    assert flash_md._pme_bspline(base) is True
    assert flash_md._pme_bspline(dict(SETTINGS, kspace_electrostatics="pme")) is False
    el_d, disp_d = flash_md._pme(dict(SETTINGS, kspace_dispersion="p3m"))
    assert el_d is None and disp_d is None and flash_md._pme_bspline(dict(SETTINGS, kspace_dispersion="p3m")) is False


@pytest.mark.parametrize("kspace,extra,reason", [
    ("pme", {}, None),
    ("p3m", {}, None),
    ("p3m", {"nodes_lo": 3, "nodes_hi": 4}, "its P3M tunes with 4 nodes"),
    ("ewald", {}, "it tunes PME/P3M, not ewald"),
    ("cutoff", {}, "it tunes PME/P3M, not cutoff"),
    (None, {}, "it tunes PME/P3M, not cutoff dispersion"),
])
def test_tune_task_takes_pme_and_p3m_only(kspace, extra, reason):
    """so3lr tune-ewald runs on flash for 4-node PME and P3M electrostatics; of the tuning
    ranges flash reads only the interpolation orders (it times 4 nodes)."""
    s = dict(model_path=None, lr_cutoff=10.0, kspace_electrostatics=kspace, accuracy=1e-3, smear_lo=2.0,
             mesh_hi=7, cutoff_lo=6.0, engine="auto", jit_compile=True, **extra)
    assert check.settings_problem(s, task="tune") == reason


def test_engine_choice_small_box(monkeypatch):
    """A box under 2 x the cutoffs runs on flash (over the periodic images); one a
    long-range cutoff far beyond it would make the images' walk too long for does not."""
    monkeypatch.setattr(check, "device_problem", lambda: None)
    tiny = _water((1, 1, 1))[:3]
    tiny.set_cell(np.eye(3) * 4.0)
    assert check.flash_problem(SETTINGS, tiny) is None
    assert "too small for its cutoffs" in check.flash_problem(dict(SETTINGS, lr_cutoff=1000.0), _water((1, 1, 1)))


@pytest.mark.parametrize("task,change,reason", [
    ("opt", dict(), None),
    ("ase", dict(kspace_electrostatics="pme", kspace_dispersion="pme"), None),
    ("ase", dict(kspace_electrostatics="p3m"), None),
    ("eval", dict(targets="energy,forces"), None),
    ("eval", dict(targets=["forces"]), None),
    ("eval", dict(targets="forces,dipole_vec,hirshfeld_ratios"), "not dipole_vec, hirshfeld_ratios"),
    ("eval", dict(targets="energy", kspace_electrostatics="ewald"), "PME and P3M, not ewald"),
    ("opt", dict(lr_cutoff=None), "long-range cutoff"),
    ("opt", dict(model_path="so3lr"), None),
    ("opt", dict(fixed_atom_indices=[0]), "only in MD"),
    # enhanced sampling is an MD setting: the other tasks decline it whatever the MD rules
    ("opt", dict(do_enhanced_sampling=True, ensemble="nvt"), "it has no enhanced sampling"),
    ("opt", dict(do_enhanced_sampling=True, ensemble="npt"), "it has no enhanced sampling"),
    ("eval", dict(targets="energy", do_enhanced_sampling=True), "it has no enhanced sampling"),
    ("opt", dict(do_enhanced_sampling=False, pysages_input="p.yaml"), None),
])
def test_engine_choice_other_tasks(monkeypatch, task, change, reason):
    """so3lr opt, so3lr eval and the ASE calculator take what MD takes, with no ensemble;
    eval only for energies and forces; none of them enhanced sampling."""
    monkeypatch.setattr(check, "device_problem", lambda: None)
    problem = check.flash_problem(dict(dict(model_path=None, lr_cutoff=12.0), **change), _water((3, 3, 3)), task=task)
    assert (problem is None) if reason is None else (reason in problem), problem


def test_engine_choice_every_structure(monkeypatch):
    """so3lr eval: flash takes a dataset only if it takes every structure, and names the
    first it cannot take."""
    monkeypatch.setattr(check, "device_problem", lambda: None)
    settings = dict(model_path=None, lr_cutoff=12.0, targets="energy,forces")
    water = _water((3, 3, 3))
    slab = water.copy()
    slab.pbc = [True, True, False]
    assert check.flash_problem(settings, [water, water.copy()], task="eval") is None
    problem = check.flash_problem(settings, [water, water, slab], task="eval")
    assert problem.startswith("structure 2: it needs a box periodic"), problem


def test_eval_auto_takes_a_few_engines(monkeypatch):
    """so3lr eval builds an engine per set of atoms: auto declines more than
    EVAL_AUTO_ENGINES of them, engine flash takes any number."""
    monkeypatch.setattr(check, "device_problem", lambda: None)
    water = _water((3, 3, 3))
    frames = []
    for k in range(check.EVAL_AUTO_ENGINES + 1):
        a = water.copy()
        a.numbers[3 * k + 1] = 9                # a different hydrogen each time
        frames.append(a)
    settings = dict(model_path=None, lr_cutoff=12.0, targets="energy,forces")
    assert check.flash_problem(settings, frames[:-1], task="eval") is None
    assert "different sets of atoms" in check.flash_problem(settings, frames, task="eval")
    assert check.flash_problem(dict(settings, engine="flash"), frames, task="eval") is None


def test_every_settings_key_classified():
    """A settings key added to the CLI must be sorted into what flash handles, ignores
    or declines; until then auto declines whenever it is set."""
    from so3lr.cli.so3lr_cli import known_yaml_keys
    known = check.HANDLED | check.IRRELEVANT | set(check.UNSUPPORTED)
    assert not known_yaml_keys() - known, sorted(known_yaml_keys() - known)


@pytest.mark.parametrize("model,edit,reason", [
    ("so3lr-tauri-m-2606", None, None),
    ("so3lr-tauri-m-2606", ("num_heads", 8), "degrees, heads and features"),
    ("so3lr-tauri-m-2606", ("degrees", [1, 2, 3, 5]), "degrees, heads and features"),
    ("so3lr-tauri-m-2606", ("activation_fn", "gelu"), "activation_fn"),
    ("so3lr-tauri-m-2606", ("some_new_hyperparameter", True), "does not know the model hyperparameter"),
    ("so3lr-tauri-m-2606", ("qk_norm", None), "does not set 'qk_norm'"),
    ("so3lr-tauri-m-2606", ("legacy_so3lr_bool", False), None),
    ("so3lr-tauri-m-2606", ("dispersion_ref", "ts"), None),
    ("so3lr-tauri-m-2606", ("ev_cap", None), None),
    ("so3lr", ("ev_cap", {"pre": [2.0] * 3, "post": [1.0] * 3, "width": 0.15}), None),
    ("so3lr-tauri-m-2606", ("dispersion_ref", "vv"), None),
    ("so3lr-tauri-m-2606", ("dispersion_ref", "bogus"), "dispersion_ref"),
    # declined (the first mismatch it names follows the file's key order)
    ("so3lr-tauri-m-2606", ("legacy_so3lr_bool", True), ""),
    ("so3lr", None, None),
    ("so3lr", ("qk_norm", False), None),
    ("so3lr", ("use_rms_norm", True), "use_rms_norm = False"),
    ("so3lr", ("layer_normalization_2", False), "layer_normalization_2 = True"),
    # use_final_bias_bool (like legacy_so3lr_bool) is read from the checkpoint when the
    # config leaves it out (so3lr.model_config), so removing it changes nothing here
    ("so3lr", ("use_final_bias_bool", None), None),
    ("so3lr", ("layer_normalization_2", None), "does not set 'layer_normalization_2'"),
    ("so3lr", ("electrostatic_energy_kspace_do_ewald_bool", False), "does not know the model hyperparameter"),
])
def test_model_architecture_check(tmp_path, model, edit, reason):
    """A model with one hyperparameter changed (None: removed) is declined."""
    from so3lr.model_registry import resolve_model
    src = resolve_model(model).dir
    for f in src.iterdir():
        if f.name != "hyperparameters.json":
            (tmp_path / f.name).symlink_to(f)
    cfg = json.loads((src / "hyperparameters.json").read_text())
    if edit is not None:
        key, value = edit
        if value is None:
            del cfg["model"][key]
        else:
            cfg["model"][key] = value
    (tmp_path / "hyperparameters.json").write_text(json.dumps(cfg))
    problem = check.model_problem(str(tmp_path))
    assert (problem is None) if reason is None else (problem is not None and reason in problem), problem


def test_cell_grid_takes_every_box_from_the_smallest():
    """Every cubic box from the smallest the minimum image's grid takes on is accepted
    there (cells rc wide where they leave enough per side, wider ones where not); a large
    box keeps rc-wide cells. Below it the periodic images' grid takes every box, the short
    range over the images too under 2 rc, and only where the minimum image's has none."""
    for rc, lr, smallest in [(4.5, 10.0, 25.0), (4.5, 12.0, 30.0), (5.0, 12.0, 30.0)]:
        assert check.box_problem([smallest - 0.1] * 3, rc, lr, images=False) is not None
        for L in np.arange(smallest, 60.0, 0.1):
            assert check.box_problem([L] * 3, rc, lr, images=False) is None, (rc, lr, L)
            assert check.layout([L] * 3, rc, lr)[2:] == (False, 0)
        for L in np.arange(1.0, smallest, 0.1):
            assert check.box_problem([L] * 3, rc, lr) is None, (rc, lr, L)
            nc, kc, images, ks = check.layout([L] * 3, rc, lr)
            w = L / nc[0]
            assert images and kc * w >= lr and (ks * w >= rc if ks else min(nc) >= 2), (rc, lr, L, nc, kc, ks)
            assert (ks > 0) == (L < 2 * rc), (rc, lr, L, ks)
    assert check.cell_grid([49.6] * 3, 4.5, 12.0) == ([11, 11, 11], 3)
    assert check.layout([12.4] * 3, 4.5, 12.0) == ([2, 2, 2], 2, True, 0)
    # a slab: the thin side alone takes the images
    assert check.layout([49.6, 49.6, 12.4], 4.5, 12.0) == ([11, 11, 2], 3, True, 0)
    assert check.layout([3.567, 3.567, 7.134], 4.5, 12.0) == ([1, 1, 1], 4, True, 2)
    # ks 2: each atom has 125 packed entries, which must fit an int32
    assert "int32" in check.grid_problem([3.567, 3.567, 7.134], 4.5, 12.0, n=2 ** 31 // 125 + 1)
    # the images' walk is bounded: a 1000 A cutoff needs a box of the minimum image
    assert check.box_problem([12.4] * 3, 4.5, 1000.0) is not None


def test_restart_box_is_checked(tmp_path, monkeypatch):
    """A restart starts in its checkpoint's box, so that is the box auto checks."""
    monkeypatch.setattr(check, "device_problem", lambda: None)
    atoms = _water((3, 3, 3))
    np.savez(tmp_path / "small.npz", box=np.array([0.5, 0.5, 0.5]))
    np.savez(tmp_path / "same.npz", box=np.diag(atoms.cell[:]).copy())
    problem = check.flash_problem(dict(SETTINGS, restart_load_path=str(tmp_path / "small.npz")), atoms)
    assert "too small for its cutoffs" in problem, problem
    assert check.flash_problem(dict(SETTINGS, restart_load_path=str(tmp_path / "same.npz")), atoms) is None


def _acetone():
    from ase.io import read
    return read(DATA / "acetone.xyz")


@pytest.mark.parametrize("task,change,reason", [
    ("md", dict(), None),
    ("md", dict(lr_cutoff=1000.0), None),
    ("md", dict(ensemble="nvt-langevin"), None),
    ("md", dict(ensemble="nve"), None),
    ("md", dict(ensemble="npt"), "NPT needs a box"),
    ("md", dict(kspace_electrostatics="pme"), "k-space (kspace_electrostatics) needs a box"),
    ("md", dict(kspace_dispersion="pme"), "k-space (kspace_dispersion) needs a box"),
    ("md", dict(do_enhanced_sampling=True), "its enhanced sampling needs a box"),
    ("opt", dict(lr_cutoff=1000.0), None),
    ("eval", dict(targets="energy,forces", lr_cutoff=1000.0), None),
    ("ase", dict(model_path="so3lr"), None),
])
def test_engine_choice_in_free_space(monkeypatch, task, change, reason):
    """A structure with no box (acetone) runs on flash at any long-range cutoff, but not in
    NPT, with k-space or with enhanced sampling."""
    monkeypatch.setattr(check, "device_problem", lambda: None)
    settings = {"model_path": None, "lr_cutoff": 12.0, **({"ensemble": "nvt"} if task == "md" else {}), **change}
    problem = check.flash_problem(settings, _acetone(), task=task)
    assert (problem is None) if reason is None else (reason in problem), problem


def test_free_space_structures(tmp_path, monkeypatch):
    """No box as perform_md takes it: not periodic, or periodic with no cell; a slab (some
    directions periodic) is neither; a restart with a box cannot continue in free space."""
    monkeypatch.setattr(check, "device_problem", lambda: None)
    atoms = _acetone()
    assert check.in_vacuum(atoms)
    atoms.pbc = True
    assert check.in_vacuum(atoms) and check.flash_problem(SETTINGS, atoms) is None
    atoms.pbc = [True, True, False]
    assert not check.in_vacuum(atoms)
    assert "periodic in all three directions, or no box" in check.flash_problem(SETTINGS, atoms)
    np.savez(tmp_path / "box.npz", box=np.array([30.0, 30.0, 30.0]))
    np.savez(tmp_path / "none.npz", box=np.array([0.0]))
    problem = check.flash_problem(dict(SETTINGS, restart_load_path=str(tmp_path / "box.npz")), _acetone())
    assert "the restart has a box" in problem, problem
    assert check.flash_problem(dict(SETTINGS, restart_load_path=str(tmp_path / "none.npz")), _acetone()) is None


def _dimer(dx=0.0):
    """Two acetones 7 A apart, the second moved dx A further out (as binding benchmarks move
    a monomer away for the interaction energy)."""
    a, b = _acetone(), _acetone()
    b.translate([7.0 + dx, 0.0, 0.0])
    return a + b


def test_free_space_too_spread_out(monkeypatch):
    """A monomer moved 1 um away: the box free space lays out around the dimer is too large
    for the cell grid (MAX_CELLS), so auto runs the neighbour-list potential and names the
    structure (rather than the engine raising), and engine flash raises."""
    from so3lr.cli import so3lr_md
    monkeypatch.setattr(check, "device_problem", lambda: None)
    lines = []
    monkeypatch.setattr(so3lr_md.logger, "info", lines.append)
    settings = dict(model_path=None, lr_cutoff=1000.0, targets="energy")
    near, far = _dimer(), _dimer(1e4)
    assert check.flash_problem(settings, [near, near.copy()], task="eval") is None
    problem = check.flash_problem(settings, [near, far, near.copy()], task="eval")
    assert problem.startswith("structure 1: its atoms span") and "too large for the cell grid" in problem, problem

    def start(flash_md):
        raise AssertionError("flash started")
    assert so3lr_md.run_on_flash(dict(settings, engine="auto"), [near, far], "eval", start) == (False, None)
    assert lines[-1] == f"Engine: neighbour-list potential (flash cannot: {problem})", lines
    with pytest.raises(ValueError, match="--engine flash: structure 1: .* too large for the cell grid"):
        so3lr_md.run_on_flash(dict(settings, engine="flash"), [near, far], "eval", start)
    # a dimer spanning 1501 A still fits (free space's box: 2876 A, 639^3 cells)
    assert check.flash_problem(settings, _dimer(1490.0), task="eval") is None


def test_free_space_not_finite_or_empty(monkeypatch):
    """A free-space structure with a position not finite, or with no atoms: flash declines it,
    rather than the check raising when it measures the atoms."""
    from ase import Atoms
    monkeypatch.setattr(check, "device_problem", lambda: None)
    bad = _acetone()
    bad.positions[0, 0] = np.nan
    assert check.flash_problem(SETTINGS, [_acetone(), bad]) == "structure 1: its positions are not all finite"
    assert check.flash_problem(SETTINGS, Atoms()) == "it has no atoms"


def test_engine_choice_large_box(monkeypatch):
    """A periodic box wider than the cell grid holds (MAX_CELLS cells at 4.5 A each)."""
    monkeypatch.setattr(check, "device_problem", lambda: None)
    atoms = _acetone()
    atoms.pbc, atoms.cell = True, [3000.0] * 3
    assert "too large for the cell grid (666 x 666 x 666 cells" in check.flash_problem(SETTINGS, atoms)
    atoms.cell = [2900.0] * 3
    assert check.flash_problem(SETTINGS, atoms) is None


@pytest.mark.parametrize("rc_lr", [3.0, 12.0, 100.0, 1000.0])
def test_free_space_box_has_no_images_within_reach(rc_lr):
    """The box free space runs in (vacuum_box), for atoms as laid out and grown into all of
    its room: every pair within the cutoff is within the long range's reach (never past the
    cutoff, also one below the model's) and is its own minimum image, and no periodic image
    of an atom is within either cutoff of another; vacuum_fits says when the atoms grew past
    that."""
    rng = np.random.default_rng(0)
    rc = 4.5
    for n, spread in ((30, 2.0), (60, 8.0)):
        R = rng.normal(size=(n, 3)) * spread
        size = check.vacuum_size(R)
        L, reach = check.vacuum_box(size, rc, rc_lr)
        assert check.box_problem([L] * 3, rc, reach, images=False) is None
        assert reach <= rc_lr
        c = R.mean(0)
        room = min(L - max(rc, reach), reach if reach < rc_lr else np.inf)      # the size vacuum_fits takes
        for grown in (R, c + (R - c) * 0.999 * room / size):
            assert check.vacuum_fits(check.vacuum_size(grown), L, rc, rc_lr, reach)
            d = grown[None] - grown[:, None]
            r = np.linalg.norm(d, axis=-1)
            assert (r[(r > 0) & (r < rc_lr)] < reach).all()
            near = r < reach
            assert np.allclose(np.asarray(E._min_image(d, L))[near], d[near])
            for k in itertools.product((-1, 0, 1), repeat=3):
                if any(k):
                    assert np.linalg.norm(d + L * np.asarray(k), axis=-1).min() >= max(rc, reach), k
        assert not check.vacuum_fits(check.vacuum_size(c + (R - c) * L / size), L, rc, rc_lr, reach)


@pytest.mark.parametrize("bad", [dict(engine="Flash"), dict(engine="neighbour-list"), dict(flash_mode="Fast"),
                                 dict(flash_kernels="CUDA"), dict(flash_devices=0), dict(flash_devices="2"),
                                 dict(flash_devices=2, flash_mode="lean"), dict(flash_devices=4096)])
def test_bad_engine_options_raise(bad):
    """Settings files bypass the CLI's choices: a value flash does not take is an error."""
    with pytest.raises(ValueError):
        check.validate_options(bad)
    check.validate_options(dict(engine="flash", flash_mode="lean"))
    check.validate_options(dict(engine="standard", flash_mode="lean", flash_devices=4096))


def test_rocm_launches(monkeypatch):
    """The launches measured on the MI355X on ROCm, the NVIDIA ones elsewhere."""
    from types import SimpleNamespace

    def rows(n, warps):
        return E.FlashSO3LR._row_grid(SimpleNamespace(nl=n, atoms_per_program=None), warps)
    monkeypatch.setattr(E, "is_rocm", lambda: True)
    assert E._att_launch(32) == {"fwd": (16, 1), "bwd_heads": (16, 1), "bwd_degrees": (8, 1)}
    assert E._att_launch(64) == {"fwd": (16, 2), "bwd_heads": (32, 2), "bwd_degrees": (16, 2)}
    assert E._warps(E.NUM_WARPS) == 1
    assert rows(12_288, 1) == (12_288, 1)
    assert rows(84_283_392, 1) == (42_141_696, 2)
    assert rows(84_283_392, 2) == (28_094_464, 3)
    monkeypatch.setattr(E, "is_rocm", lambda: False)
    assert E._att_launch(32) == E.ATT_LAUNCH[32] and E._att_launch(64) == E.ATT_LAUNCH[64]
    assert E._warps(E.NUM_WARPS) == E.NUM_WARPS
    assert rows(84_283_392, 1) == (84_283_392, 1)


@pytest.mark.parametrize("rocm,cc,flags,reason", [
    (True, "gfx950", "--xla_gpu_enable_command_buffer=", None),
    (True, "gfx950", "", "XLA_FLAGS"),
    (True, "gfx942", "--xla_gpu_enable_command_buffer=", "tested on gfx950"),
    (False, "9.0", "", None),
    (False, "7.5", "", "compute capability 8.0"),
    (False, "gfx950", "", "does not know this GPU"),
])
def test_device_check(monkeypatch, rocm, cc, flags, reason):
    """NVIDIA from compute capability 8.0; on ROCm the MI355X with XLA's command buffers off."""
    from types import SimpleNamespace
    monkeypatch.setattr(check, "is_rocm", lambda: rocm)
    monkeypatch.setattr(jax, "devices", lambda *args: [SimpleNamespace(platform="gpu", compute_capability=cc)])
    monkeypatch.setenv("XLA_FLAGS", flags)
    problem = check.device_problem()
    assert (problem is None) if reason is None else (reason in problem), problem


def test_flash_modes_match_the_engine():
    assert tuple(E.MODES) == check.FLASH_MODES[1:]


@pytest.mark.parametrize("engine,line", [
    ("standard", "Engine: neighbour-list potential (--engine standard)"),
    # a 1000 A long-range cutoff makes 64 waters' 12.4 A box's walk over the periodic
    # images too long for flash, so auto runs the neighbour-list potential on any machine
    ("auto", "Engine: neighbour-list potential (flash cannot:"),
])
def test_md_logs_its_engine(tmp_path, monkeypatch, engine, line):
    """`so3lr nvt` names the engine in the log, and when auto runs the neighbour-list
    potential it says why (the line comes before perform_md, so no MD runs)."""
    from click.testing import CliRunner
    from so3lr.cli import so3lr_cli, so3lr_md
    monkeypatch.setattr(so3lr_md, "setup_jax_globals", lambda **kwargs: None)
    monkeypatch.setattr(so3lr_md, "perform_md", lambda *args, **kwargs: None)
    # auto would set XLA_PYTHON_CLIENT_MEM_FRACTION in this process, and so in every
    # subprocess the session starts after this test
    monkeypatch.setattr(so3lr_cli, "reserve_gpu", lambda *args, **kwargs: None)
    log = tmp_path / "out.log"
    result = CliRunner().invoke(so3lr_cli.cli, ["nvt", "--input", str(DATA / "water_64.xyz"), "--no-relax",
                                                "--output", str(tmp_path / "out.hdf5"), "--log-file", str(log),
                                                "--lr-cutoff", "1000", "--engine", engine])
    assert result.exit_code == 0, result.output
    assert line in log.read_text(), log.read_text()[-2000:]


def test_flash_refuses_untrained_elements(monkeypatch):
    """Flash runs the neighbour-list engine's element check before anything else (so no
    GPU is needed here): Rn is past what so3lr-tauri-m was trained on, an error rather than a
    value gathered from another element's row of the reference tables."""
    from so3lr.cli import so3lr_md
    from so3lr.flash import md as flash_md
    monkeypatch.setattr(so3lr_md, "setup_jax_globals", lambda **kwargs: None)  # via setup_run
    atoms = _water((3, 3, 3))
    atoms.numbers[0] = 86
    with pytest.raises(ValueError, match="Z=86"):
        flash_md.perform_md_flash(SETTINGS, atoms=atoms)


class _StandInEngine:
    """FlashSO3LR as perform_md_flash uses it, around the neighbour-list potential set up as
    perform_md sets it up for PySAGES (Cartesian positions, dense lists; positions and pair
    vectors in the MD state's precision, the model in the model's: run_dtypes), so the flash
    MD driver runs without a GPU. A table overflow, until the engine has been widened
    ``overflows`` times: the force traced into a jitted loop is NaN, and once a loop has
    overflowed, the engine's own call (energy_forces, the step-at-a-time path) widens the
    tables first, as FlashSO3LR rebuilds them after an overflow."""
    P, device_mesh, K, maxh, vacuum = 1, None, 0, 0, False

    def __init__(self, atoms, settings, overflows=0):
        from functools import partial
        from so3lr.cli import so3lr_md as M
        model_dtype, dtype = M.run_dtypes(settings)
        geo = M.atoms_to_jnp(atoms, precision=dtype)
        R, box, disp, _, _ = M.handle_box("periodic_cart", geo["positions"], np.asarray(atoms.cell[:]),
                                          precision=dtype)
        pot = M.load_model(settings["model_path"], precision=model_dtype, lr_cutoff=settings["lr_cutoff"])
        nfn, nfn_lr, efn = M.process_model(pot, geo["species"], disp, box, precision=model_dtype,
                                           buffer_size_multiplier_sr=settings["buffer_size_multiplier_sr"],
                                           buffer_size_multiplier_lr=settings["buffer_size_multiplier_lr"])
        nb, nb_lr = nfn.allocate(R, box=box), nfn_lr.allocate(R, box=box)
        energy = partial(efn, k_smearing=None, k_smearing_disp=None, has_aux=False)

        def ef(R):
            n = nb.update(R, neighbor=nb.idx, box=box)
            n_lr = nb_lr.update(R, neighbor=nb_lr.idx, box=box)
            e, g = jax.value_and_grad(energy)(R, neighbor=n.idx, neighbor_lr=n_lr.idx, box=box,
                                              k_grid=None, k_grid_disp=None)
            return e, -g
        self._ef, self._jit = ef, jax.jit(ef)
        self.rc, self.loops, self.overflows, self._overflowed = float(pot.cutoff), {}, overflows, False

    def _energy_forces(self, R, L=None, perm=None):
        e, f = self._ef(R)
        # traced when a jitted loop compiles: that loop overflows
        self._overflowed |= self.overflows > 0
        return e, f, jnp.asarray(self.overflows > 0), jnp.zeros((), R.dtype)

    def widen(self):
        self.overflows -= 1
        self._overflowed = False
        self.loops = {}

    def energy_forces_strain(self, R, diag=False):
        if self._overflowed and self.overflows > 0:
            self.widen()
        return (*self._jit(R), jnp.zeros((), R.dtype))

    def energy_forces(self, R):
        return self.energy_forces_strain(R)[:2]


PYSAGES_ABF = {"method": "abf", "cv": [
    {"type": "coordinationnumber", "indices": [4, 7], "cn_exps": [6, 30], "species": 1,
     "grid_min": 0.0, "grid_max": 1.5, "grid_stride": 32, "periodic": False},
    {"type": "distance", "grp1": [4], "grp2": [7], "grid_min": 1.0, "grid_max": 4.0,
     "grid_stride": 24, "periodic": False}]}


PYSAGES_HARMONIC = {"method": "harmonic", "cv": [PYSAGES_ABF["cv"][1]],
                    "method_args": {"kspring": 10.0, "center": [2.3]}}


def _toy_load_model(model_path=None, precision=jnp.float64, lr_cutoff=12.0, **kwargs):
    """Fast deterministic C^2 short-range pair PotentialSparse matching PotentialSparse's
    dtype contract (compute in ``precision``, returning per-atom energies in ``precision`` so
    ``float32``, ``mixed``, and ``float64`` MD paths cast identically)."""
    from so3lr.mlff.calculators.potential import PotentialSparse, cast_float_params
    cutoff = 4.5
    dtype = jnp.dtype(precision)
    rc = jnp.asarray(cutoff, dtype=dtype)
    r0 = jnp.asarray(1.05, dtype=dtype)
    alpha = jnp.asarray(1.2, dtype=dtype)
    depth = jnp.asarray(0.25, dtype=dtype)
    z_scale = jnp.asarray(0.05, dtype=dtype)

    def potential_fn(graph, has_aux=False):
        g = cast_float_params(graph, dtype)
        n = g.nodes.shape[0]
        idx_i, idx_j = g.centers, g.others
        r2 = jnp.sum(g.edges ** 2, axis=-1)
        valid = (idx_i < n) & (idx_j < n) & (r2 > dtype.type(0.0)) & (r2 < rc * rc)
        r = jnp.sqrt(jnp.where(valid, r2, dtype.type(1.0)))
        u = jnp.where(valid, dtype.type(1.0) - r / rc, dtype.type(0.0))
        zi = g.nodes[jnp.minimum(idx_i, n - 1)].astype(dtype)
        zj = g.nodes[jnp.minimum(idx_j, n - 1)].astype(dtype)
        w_ij = dtype.type(1.0) + z_scale * (zi + zj)
        morse = (dtype.type(1.0) - jnp.exp(-alpha * (r - r0))) ** 2 - dtype.type(1.0)
        e_pair = jnp.where(valid, dtype.type(0.5) * w_ij * depth * (u ** 3) * morse, dtype.type(0.0))
        per_atom = jax.ops.segment_sum(e_pair, idx_i, num_segments=n).astype(dtype)
        if has_aux:
            return per_atom, {"energy": per_atom}
        return per_atom

    return PotentialSparse(
        cutoff=cutoff,
        long_range_bool=False,
        long_range_cutoff=None,
        potential_fn=potential_fn,
        dtype=dtype,
        supported_atomic_numbers=None,
    )


def _pysages_run(tmp_path, name, engine, monkeypatch, overflows=0, pysages=PYSAGES_ABF,
                 input_file=DATA / "benzoic_acid_aq_1.xyz", staged=False, toy=True, **change):
    """A PySAGES run (by default ABF of benzoic acid, 2 cycles of 5 steps, float64) in its
    own directory (PySAGES writes cv_vs_timestep.txt there) by perform_md, by
    perform_md_flash, or (engine "run") by so3lr_md.run with flash allowed. By default uses
    a fast analytic pair potential via ``so3lr_md.load_model`` so both engines exercise the
    exact same MD/PySAGES driver without recompiling a full ML model; pass ``toy=False`` to
    run a real bundled model."""
    import yaml
    from so3lr.cli import so3lr_md
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import md as flash_md
    d = tmp_path / name
    d.mkdir()
    (d / "pysages.yaml").write_text(yaml.safe_dump(pysages))
    s = dict(YAML_DEFAULTS, input_file=str(input_file), output_file=str(d / "out.hdf5"),
             output_format="hdf5", log_file=str(d / "out.log"), ensemble="nvt", precision="float64",
             model_path="so3lr-tauri-s-2606", lr_cutoff=12.0, relax_before_run=False,
             md_cycles=2, md_steps=5, save_buffer=1, do_enhanced_sampling=True,
             pysages_input=str(d / "pysages.yaml"), restart_save_path=str(d / "r.npz"),
             restart_pysages_save_path=str(d / "r.pkl"))
    s.update(change)
    monkeypatch.chdir(d)
    if toy:
        monkeypatch.setattr(so3lr_md, "load_model", _toy_load_model)
    if engine == "standard":
        so3lr_md.perform_md(s, restart=s.get("restart_load_path") is not None)
        return d
    monkeypatch.setattr(flash_md, "flash_problem", lambda settings, atoms, task="md": None)
    monkeypatch.setattr(flash_md, "build_engine",
                        lambda atoms, settings, dtype, **kw: (_StandInEngine(atoms, settings, overflows), staged))
    if engine == "run":
        monkeypatch.setattr(check, "flash_problem", lambda settings, atoms, task="md": None)
        so3lr_md.run(s)
    else:
        flash_md.perform_md_flash(s, restart=s.get("restart_load_path") is not None)
    return d


def _pysages_outputs(d):
    import pickle
    import h5py
    with h5py.File(d / "out.hdf5") as f:
        traj = {k: f[k][:] for k in ("positions", "momenta")}
    with open(d / "r.pkl", "rb") as f:
        method_state = pickle.load(f).states[0]
    state = np.load(d / "r.npz") if (d / "r.npz").exists() else None
    return traj, state, method_state, np.loadtxt(d / "cv_vs_timestep.txt")


def _same_run(out, ref, tol):
    """Per-step CVs, trajectory, final MD state and every array of the method's state."""
    (traj, state, method_state, cv), (traj_ref, state_ref, method_ref, cv_ref) = out, ref
    _check("CVs", cv, cv_ref, tol)
    for k in ("positions", "momenta"):
        _check(k, traj[k], traj_ref[k], tol)
    if state_ref is not None:
        for k in ("position", "momentum", "force"):
            _check(f"final {k}", state[k], state_ref[k], tol)
    for k in method_ref._fields:
        if getattr(method_ref, k) is not None:
            _check(f"method state {k}", getattr(method_state, k), getattr(method_ref, k), 10 * tol)


@pytest.mark.pysages
def test_flash_runs_pysages_as_perform_md(tmp_path, monkeypatch):
    """perform_md_flash's PySAGES path (here around the real bundled SO3LR potential) gives
    perform_md's ABF run: per-step CVs, trajectory, final state, the ABF accumulators, and
    across the cycle boundary. A table overflow in the first cycle repeats it from the last
    accepted state and PySAGES result, with PySAGES' loop compiled again; the discarded
    attempt's CV rows go to cv_vs_timestep_discarded.txt."""
    pytest.importorskip("pysages")
    ref = _pysages_outputs(_pysages_run(tmp_path, "standard", "standard", monkeypatch, toy=False))
    for overflows in (0, 1):
        d = _pysages_run(tmp_path, f"flash{overflows}", "flash", monkeypatch, overflows, toy=False)
        out = _pysages_outputs(d)
        log = (d / "out.log").read_text()
        assert ("cycle repeated" in log) == bool(overflows)
        (traj, state, abf, cv), (traj_ref, state_ref, abf_ref, cv_ref) = out, ref
        _check("CVs", cv, cv_ref, 1e-9)
        discarded = d / "cv_vs_timestep_discarded.txt"
        assert discarded.exists() == bool(overflows)
        if overflows:
            assert discarded.read_text().startswith(
                "# 5 steps from step 0, attempt 1: discarded (non-finite forces)\n")
            assert np.loadtxt(discarded).shape == (5, cv_ref.shape[1])
        for k in ("positions", "momenta"):
            _check(k, traj[k], traj_ref[k], 1e-9)
        for k in ("position", "momentum", "force"):
            _check(f"final {k}", state[k], state_ref[k], 1e-9)
        assert not state["fractional_coordinates"] and not state_ref["fractional_coordinates"]
        np.testing.assert_array_equal(np.asarray(abf.hist), np.asarray(abf_ref.hist))
        for k in ("Fsum", "force", "bias"):
            _check(f"ABF {k}", getattr(abf, k), getattr(abf_ref, k), 1e-8)


@pytest.mark.pysages
def test_perform_md_repeats_an_overflowed_pysages_cycle(tmp_path, monkeypatch):
    """A neighbour-list overflow in perform_md's first PySAGES cycle repeats it from the last
    accepted state and PySAGES result: the same run as without one. The discarded attempt's
    CV rows go to cv_vs_timestep_discarded.txt, so cv_vs_timestep.txt keeps one row per step."""
    pytest.importorskip("pysages")
    from so3lr.cli import so3lr_md
    ref = _pysages_outputs(_pysages_run(tmp_path, "ref", "standard", monkeypatch))
    real, calls = so3lr_md.check_overflow, []

    def overflow_once(*args, **kwargs):
        nbrs, nbrs_lr, sr, lr = real(*args, **kwargs)
        calls.append(sr)
        return nbrs, nbrs_lr, sr or len(calls) == 1, lr

    monkeypatch.setattr(so3lr_md, "check_overflow", overflow_once)
    d = _pysages_run(tmp_path, "repeat", "standard", monkeypatch)
    assert len(calls) == 3
    _same_run(_pysages_outputs(d), ref, 1e-9)
    discarded = d / "cv_vs_timestep_discarded.txt"
    assert discarded.read_text().startswith(
        "# 5 steps from step 0, attempt 1: discarded (neighbour lists overflowed)\n")
    _check("discarded CVs", np.loadtxt(discarded), ref[3][:5], 1e-9)


@pytest.mark.pysages
def test_flash_continues_a_perform_md_pysages_run(tmp_path, monkeypatch):
    """A PySAGES restart of perform_md continued by perform_md_flash, and by perform_md:
    the same run (the ABF state and the MD state carry over between the engines)."""
    pytest.importorskip("pysages")
    first = _pysages_run(tmp_path, "first", "standard", monkeypatch, md_cycles=1)
    restart = dict(restart_load_path=str(first / "r.npz"), restart_pysages_load_path=str(first / "r.pkl"))
    ref = _pysages_outputs(_pysages_run(tmp_path, "standard", "standard", monkeypatch, **restart))
    out = _pysages_outputs(_pysages_run(tmp_path, "flash", "flash", monkeypatch, **restart))
    (traj, state, abf, cv), (traj_ref, state_ref, abf_ref, cv_ref) = out, ref
    _check("CVs", cv, cv_ref, 1e-9)
    _check("positions", traj["positions"], traj_ref["positions"], 1e-9)
    _check("final momentum", state["momentum"], state_ref["momentum"], 1e-9)
    assert int(np.asarray(abf.hist).sum()) == int(np.asarray(abf_ref.hist).sum()) == 15
    np.testing.assert_array_equal(np.asarray(abf.hist), np.asarray(abf_ref.hist))
    _check("ABF Fsum", abf.Fsum, abf_ref.Fsum, 1e-8)


@pytest.mark.pysages
def test_flash_runs_pysages_in_nve(tmp_path, monkeypatch):
    """A harmonic bias in NVE on flash (the NVE state rebuilt after each cycle) gives
    perform_md's run."""
    pytest.importorskip("pysages")
    kw = dict(pysages=PYSAGES_HARMONIC, ensemble="nve")
    ref = _pysages_outputs(_pysages_run(tmp_path, "standard", "standard", monkeypatch, **kw))
    out = _pysages_outputs(_pysages_run(tmp_path, "flash", "flash", monkeypatch, **kw))
    _same_run(out, ref, 1e-9)


@pytest.mark.pysages
def test_flash_runs_pysages_in_float32_and_mixed(tmp_path, monkeypatch):
    """float32: flash gives perform_md's run. mixed (a float64 MD state around a float32 model,
    the default precision): both engines continue a float32 PySAGES restart of perform_md
    the same way, the restart carried into the float64 state; perform_md continues flash's
    mixed PySAGES restart in float32."""
    pytest.importorskip("pysages")
    f32 = dict(precision="float32")
    first = _pysages_run(tmp_path, "standard", "standard", monkeypatch, **f32)
    ref = _pysages_outputs(first)
    out = _pysages_outputs(_pysages_run(tmp_path, "flash", "flash", monkeypatch, **f32))
    assert out[1]["momentum"].dtype == ref[1]["momentum"].dtype == np.float32
    _same_run(out, ref, 1e-4)
    restart = dict(restart_load_path=str(first / "r.npz"), restart_pysages_load_path=str(first / "r.pkl"),
                   precision="mixed")
    ref = _pysages_outputs(_pysages_run(tmp_path, "standard_mixed", "standard", monkeypatch, **restart))
    mixed = _pysages_run(tmp_path, "flash_mixed", "flash", monkeypatch, **restart)
    out = _pysages_outputs(mixed)
    assert out[1]["momentum"].dtype == ref[1]["momentum"].dtype == np.float64
    assert int(np.asarray(out[2].hist).sum()) == int(np.asarray(ref[2].hist).sum()) == 20
    _same_run(out, ref, 1e-6)
    back = dict(restart_load_path=str(mixed / "r.npz"), restart_pysages_load_path=str(mixed / "r.pkl"), **f32)
    _, state, method_state, cv = _pysages_outputs(_pysages_run(tmp_path, "back", "standard", monkeypatch, **back))
    assert state["momentum"].dtype == np.float32
    assert len(cv) == 10 and int(np.asarray(method_state.hist).sum()) == 30


@pytest.mark.pysages
def test_flash_runs_pysages_without_a_coordination_number(tmp_path, monkeypatch):
    """CVs that need no neighbour list (ionsitedistance finds the waters in the starting
    positions; distance_pbc) on 64 waters: flash gives perform_md's run."""
    pytest.importorskip("pysages")
    from ase.io import write
    write(tmp_path / "w.xyz", _water((1, 1, 1)))
    pysages = {"method": "abf", "cv": [
        {"type": "ionsitedistance", "indices": [0], "mode": "acid", "grid_min": 1.875, "grid_max": 6.125,
         "grid_stride": 17, "periodic": False},
        {"type": "distance_pbc", "grp1": [0], "grp2": [3], "grid_min": 1.0, "grid_max": 9.0,
         "grid_stride": 32, "periodic": False}]}
    # no MD checkpoint: its force is one step's, where the lag below shows in full
    kw = dict(pysages=pysages, input_file=tmp_path / "w.xyz", md_steps=3, restart_save_path=None)
    ref = _pysages_outputs(_pysages_run(tmp_path, "standard", "standard", monkeypatch, **kw))
    out = _pysages_outputs(_pysages_run(tmp_path, "flash", "flash", monkeypatch, **kw))
    assert int(np.asarray(ref[2].hist).sum()) == 6
    # perform_md's step takes the force with the neighbour lists of the step before (a pair
    # entering the cutoff joins a step late), flash's with those of the step: here ~1e-5 in
    # the forces and momenta, ~1e-8 in the CVs (a wrong set of waters moves them by Angstroms)
    _same_run(out, ref, 1e-4)


@pytest.mark.pysages
def test_flash_pysages_falls_back_from_a_staged_mode(tmp_path, monkeypatch):
    """A system that only a staged memory mode fits: auto runs the PySAGES run on the
    neighbour-list potential, having written nothing on flash."""
    pytest.importorskip("pysages")
    d = _pysages_run(tmp_path, "run", "run", monkeypatch, staged=True)
    log = (d / "out.log").read_text()
    assert "flash cannot: it failed to start: ValueError: enhanced sampling runs the jitted fast mode" in log
    assert "Starting MD simulation (flash engine)" not in log
    _, _, method_state, cv = _pysages_outputs(d)
    assert len(cv) == 10 and int(np.asarray(method_state.hist).sum()) == 10


@pytest.mark.pysages
def test_flash_runs_chargeseparation_charge_sites_as_perform_md(tmp_path, monkeypatch):
    """chargeseparation with charge_sites: both engines take the neutral H counts from the
    input structure (same CVs); a PySAGES restart whose pysages_input differs from the
    restart file's method (here charge_sites) warns in both engines."""
    pytest.importorskip("pysages")
    from ase import Atoms
    from ase.io import read, write
    # benzoic_acid_aq_1.xyz has only the solute; add an H-bonded neutral water next to the
    # carboxyl group so chargeseparation has a solvent water oxygen and a non-tiny CV signal.
    solute = read(DATA / "benzoic_acid_aq_1.xyz")
    water = Atoms("OH2", positions=[[13.80, 17.55, 12.30], [14.56, 18.14, 12.30], [13.04, 18.14, 12.30]])
    solvated = solute + water
    solvated.set_cell(solute.cell)
    solvated.set_pbc(True)
    xyz = tmp_path / "benzoic_acid_wat.xyz"
    write(xyz, solvated)
    cv = {"type": "chargeseparation", "reference": [4, 7], "charge_sites": "all",
          "grid_min": -1.0, "grid_max": 1.0, "grid_stride": 20, "periodic": False}
    kw = dict(pysages={"method": "unbiased", "cv": [cv]}, input_file=xyz)
    ref = _pysages_run(tmp_path, "standard", "standard", monkeypatch, **kw)
    out = _pysages_run(tmp_path, "flash", "flash", monkeypatch, **kw)
    for d in (ref, out):
        assert "neutral H counts from the input structure" in (d / "out.log").read_text()
    np.testing.assert_allclose(_pysages_outputs(out)[3], _pysages_outputs(ref)[3], rtol=1e-9, atol=1e-12)
    restart = dict(restart_load_path=str(ref / "r.npz"), restart_pysages_load_path=str(ref / "r.pkl"),
                   pysages={"method": "unbiased", "cv": [dict(cv, charge_sites="water")]}, input_file=xyz)
    for engine in ("standard", "flash"):
        log = (_pysages_run(tmp_path, f"restart_{engine}", engine, monkeypatch, **restart) / "out.log").read_text()
        assert "PySAGES restart: cv[0].charge_sites in pysages_input is None" in log


@pytest.mark.pysages
def test_flash_saves_pysages_state_without_an_md_checkpoint(tmp_path, monkeypatch):
    """restart_pysages_save_path without restart_save_path: flash saves the PySAGES state
    alone, as perform_md does."""
    pytest.importorskip("pysages")
    ref = _pysages_outputs(_pysages_run(tmp_path, "standard", "standard", monkeypatch, restart_save_path=None))
    out = _pysages_outputs(_pysages_run(tmp_path, "flash", "flash", monkeypatch, restart_save_path=None))
    assert out[1] is None and ref[1] is None
    assert int(np.asarray(out[2].hist).sum()) == 10
    _same_run(out, ref, 1e-9)


def test_flash_repeats_an_overflowed_jitted_cycle_a_step_at_a_time(tmp_path, monkeypatch):
    """A table overflow in the jitted mode, without PySAGES (on a CPU, around the stand-in;
    test_md_loop_widens_its_tables does it on a GPU): the first cycle is repeated a step at a
    time, where the engine widens its tables, the next cycle runs in a jitted loop made
    again on the wider tables (jax-md's step is jitted, and jit keeps the trace of the old
    ones), and the run is the run without an overflow."""
    import h5py
    out = []
    for overflows in (0, 1):
        d = _pysages_run(tmp_path, f"plain{overflows}", "flash", monkeypatch, overflows, md_cycles=3,
                         do_enhanced_sampling=False, restart_pysages_save_path=None)
        # once: the loop made after the widening does not overflow again
        assert (d / "out.log").read_text().count("cycle repeated a step at a time") == overflows
        with h5py.File(d / "out.hdf5") as f:
            out.append({k: f[k][:] for k in ("positions", "momenta")})
    for k in ("positions", "momenta"):
        _check(k, out[1][k], out[0][k], 1e-12)


def test_flash_declines_pysages_with_no_box(monkeypatch):
    """Free space: flash runs MD with no box, but not PySAGES (a cycle runs inside PySAGES'
    loop, where the box laid out for the atoms cannot be laid out again, and the
    coordinationnumber CV's list needs a periodic box): auto runs the neighbour-list engine,
    as before flash took free space."""
    from so3lr.cli import so3lr_md
    monkeypatch.setattr(check, "device_problem", lambda: None)
    atoms = _water((1, 1, 1))
    atoms.pbc = False                                # no box, as _cluster
    assert check.flash_problem(dict(SETTINGS), atoms) is None
    s = dict(SETTINGS, do_enhanced_sampling=True)
    assert check.flash_problem(s, atoms) == "its enhanced sampling needs a box"
    ran, _ = so3lr_md.run_on_flash(s, atoms, "md", lambda flash_md: pytest.fail("flash ran"))
    assert not ran
    with pytest.raises(ValueError, match="--engine flash: its enhanced sampling needs a box"):
        so3lr_md.run_on_flash(dict(s, engine="flash"), atoms, "md", lambda flash_md: pytest.fail("flash ran"))


GPU = pytest.mark.skipif(check.device_problem() is not None, reason="SO3LR-Flash needs an NVIDIA or AMD Instinct GPU")


@GPU
@pytest.mark.parametrize("model,pme", [("so3lr-tauri-m-2606", ""), ("so3lr-tauri-m-2606", "electrostatics,dispersion"),
                                       ("so3lr-tauri-s-2606", "electrostatics,dispersion"), ("so3lr", ""),
                                       ("so3lr", "electrostatics,dispersion")])
def test_flash_matches_neighbour_lists(tmp_path, model, pme):
    """Energy, forces and dE/d(strain) on 12,288 waters (49.6 A), float64."""
    from ase.io import write
    from so3lr.flash.verify import main
    write(tmp_path / "water.xyz", _water((4, 4, 4)))
    assert main(["--input", str(tmp_path / "water.xyz"), "--model", model, "--precision", "float64",
                 "--lr-cutoff", "10", "--pme", pme])


@GPU
@pytest.mark.parametrize("model", ["so3lr-tauri-m-2606", "so3lr-tauri-l-2606", "so3lr"])
def test_float32_follows_float64(model):
    """float32 (each model's attention launch; the backward's filter products as TF32x3 on
    tensor cores, which float64 never runs; plain float32 on ROCm) gives float64's energy and
    forces to float32 accuracy."""
    from so3lr.flash.loader import load_params
    atoms = _water((3, 3, 3))
    out = {}
    for precision in ("float64", "float32"):
        params, statics = load_params(model, precision=precision, lr_cutoff=12.0)
        eng = E.FlashSO3LR(params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]))
        out[precision] = eng.energy_forces(jnp.asarray(atoms.get_positions(), statics["dtype"]))
    (e, f), (e_ref, f_ref) = out["float32"], out["float64"]
    _check("energy", e, e_ref, 1e-6)
    _check("forces", f, f_ref, 1e-4)


@GPU
def test_atoms_in_any_order():
    """Each call runs with the atoms sorted in space: shuffled atoms give the energy, the
    dE/d(strain) per axis and each atom's force (in the input's order) of the atoms in their
    own order without the sort, jitted and staged (float64, PME)."""
    atoms = _water((3, 3, 3))
    perm = np.random.default_rng(0).permutation(len(atoms))
    pme = dict(pme_electrostatics=(2.0, 1.55))
    e0, f0, w0 = _engine(None, atoms, "float64", sort_atoms=False, **pme).energy_forces_strain(
        jnp.asarray(atoms.get_positions(), jnp.float64), diag=True)
    shuffled = atoms[perm]
    R = jnp.asarray(shuffled.get_positions(), jnp.float64)
    eng = _engine(None, shuffled, "float64", **pme)
    for call in (eng.energy_forces_strain, eng.energy_forces_strain_staged):
        e, f, w = call(R, diag=True)
        _check("energy", e, e0, 1e-10)
        _check("forces", f, np.asarray(f0)[perm], 1e-9)
        _check("dE/d(strain) per axis", w, w0, 1e-9)


@GPU
def test_narrow_neighbour_rows_widen():
    """Neighbour rows too short for water: the engine widens them and gives what wide ones
    give, jitted and staged (the kernels never read past a row that overflowed)."""
    from so3lr.flash.loader import load_params
    atoms = _water((3, 3, 3))
    params, statics = load_params(None, precision="float64", lr_cutoff=12.0)
    args = (params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]))
    R = jnp.asarray(atoms.get_positions())
    e_ref, f_ref = E.FlashSO3LR(*args).energy_forces(R)
    for staged in (False, True):
        eng = E.FlashSO3LR(*args, max_neighbours=16)
        e, f = (eng.energy_forces_staged if staged else eng.energy_forces)(R)
        assert eng.K > 16
        _check("energy", e, e_ref, 1e-12)
        _check("forces", f, f_ref, 1e-10)


@GPU
@pytest.mark.parametrize("app", [2, 5])
def test_atoms_per_program(app):
    """Several atoms per program, as on HIP for the largest systems (5 leaves a tail), give one
    atom per program's energy and forces (float64)."""
    from so3lr.flash.loader import load_params
    atoms = _water((3, 3, 3))
    params, statics = load_params(None, precision="float64", lr_cutoff=12.0)
    args = (params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]))
    R = jnp.asarray(atoms.get_positions())
    e_ref, f_ref = E.FlashSO3LR(*args).energy_forces(R)
    e, f = E.FlashSO3LR(*args, atoms_per_program=app).energy_forces(R)
    _check("energy", e, e_ref, 1e-13)
    _check("forces", f, f_ref, 1e-12)


@GPU
def test_box_shrinks_to_the_smallest_grid():
    """NPT near the smallest box: a box that leaves the margin downwards is laid out again
    with no room left to shrink rather than refused, and gives what an engine built for it
    gives."""
    from so3lr.flash.loader import load_params
    atoms = _water((3, 3, 3))
    atoms.set_cell(atoms.cell[:] * (31.0 / atoms.cell[0, 0]), scale_atoms=True)
    params, statics = load_params(None, precision="float64", lr_cutoff=12.0)
    z = atoms.get_atomic_numbers()
    eng = E.FlashSO3LR(params, statics, z, np.asarray(atoms.cell[:]), box_margin=0.03)
    L = 30.05
    R = jnp.asarray(atoms.get_positions() * (L / 31.0))
    eng.set_box([L, L, L])
    e, f = eng.energy_forces(R)
    e_ref, f_ref = E.FlashSO3LR(params, statics, z, np.eye(3) * L).energy_forces(R)
    _check("energy", e, e_ref, 1e-12)
    _check("forces", f, f_ref, 1e-10)


def _scaled(atoms, f):
    out = atoms.copy()
    out.set_cell(atoms.cell[:] * f, scale_atoms=True)
    return out


@GPU
@pytest.mark.parametrize("pme", [None, "pme"])
def test_ase_calculator_matches_neighbour_lists(pme):
    """FlashCalculator gives So3lrCalculator's energy and forces (float64, 37 A of water,
    with and without PME electrostatics), again after the cell grows (the engine's box
    moves) and after a water is removed (a new engine)."""
    from so3lr import FlashCalculator, So3lrCalculator
    from so3lr.mlff.utils.kspace_utils import DEFAULT_KSPACE_SMEARING, DEFAULT_KSPACE_SPACING
    kspace = dict(kspace_electrostatics=pme, kspace_smearing=DEFAULT_KSPACE_SMEARING,
                  kspace_spacing=DEFAULT_KSPACE_SPACING)
    calc = FlashCalculator(model="so3lr-tauri-m-2606", lr_cutoff=12.0, precision="float64", **kspace)
    flash = _water((3, 3, 3))
    flash.calc = calc
    for step in ("first", "cell", "atoms"):
        if step == "cell":
            flash.set_cell(flash.cell[:] * 1.01, scale_atoms=True)
        elif step == "atoms":
            del flash[[0, 1, 2]]
        other = flash.copy()
        # a new reference each time: So3lrCalculator does not take other atoms after its first
        other.calc = So3lrCalculator(model="so3lr-tauri-m-2606", lr_cutoff=12.0, dtype=np.float64, **kspace)
        e_ref, f_ref = other.get_potential_energy(), other.get_forces()
        e, f = flash.get_potential_energy(), flash.get_forces()
        assert abs(e - e_ref) / len(flash) < 1e-9, (step, e, e_ref)
        assert np.abs(f - f_ref).max() < 1e-5, (step, np.abs(f - f_ref).max())


def test_ase_calculator_refuses_what_flash_cannot_take(monkeypatch):
    from so3lr import FlashCalculator
    monkeypatch.setattr(check, "device_problem", lambda: None)
    atoms = _water((3, 3, 3))
    atoms.pbc = [True, True, False]
    atoms.calc = FlashCalculator(precision="float64")
    with pytest.raises(ValueError, match="periodic"):
        atoms.get_potential_energy()


def test_flash_calculator_metadata_spin_and_array_info_check_state(monkeypatch, caplog):
    """FlashCalculator handles charge=None, reads OMol25 spin as 2S+1 with its log note,
    never passes negative unpaired electrons on spin=0/multiplicity=0, invalidates cache
    on metadata changes, and handles array-valued atoms.info in check_state."""
    import logging
    from ase.build import molecule
    import so3lr.flash.calculator as fc_mod
    import so3lr.flash.md as flash_md

    calls = []

    class _FakePoints:
        def __init__(self, *args, **kwargs):
            pass

        def __call__(self, atoms, charge=0.0, spin=0.0):
            calls.append((charge, spin))
            e = -10.0 + charge + 0.25 * spin
            return e, np.zeros((len(atoms), 3), dtype=np.float64), False

    monkeypatch.setattr(fc_mod, "validate_options", lambda s: None)
    monkeypatch.setattr(flash_md, "SinglePoints", _FakePoints)

    calc = fc_mod.FlashCalculator(model="so3lr-tauri-s-2606", precision="float32")
    o2 = molecule("O2")
    o2.calc = calc

    with caplog.at_level(logging.INFO, logger="SO3LR"):
        o2.info = {"charge": None, "spin": 3}
        e1 = o2.get_potential_energy()
    assert calls[-1] == (0.0, 2.0)
    assert e1 == pytest.approx(-9.5)
    assert "spin=3 in the file is read as 2S+1" in caplog.text

    # In-place spin mutation invalidates the cache.
    o2.info["spin"] = 1
    e2 = o2.get_potential_energy()
    assert calls[-1] == (0.0, 0.0)
    assert e2 == pytest.approx(-10.0)

    # spin=0 and multiplicity=0 must not produce -1 unpaired electrons.
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="SO3LR"):
        o2.info = {"charge": 0, "spin": 0}
        _ = o2.get_potential_energy()
        assert calls[-1] == (0.0, 0.0)
        o2.info = {"charge": 0, "multiplicity": 0}
        _ = o2.get_potential_energy()
        assert calls[-1] == (0.0, 0.0)
    assert "read as 2S+1" not in caplog.text

    # Canonical multiplicity takes precedence over spin.
    o2.info = {"charge": 1, "multiplicity": 2, "spin": 5}
    e3 = o2.get_potential_energy()
    assert calls[-1] == (1.0, 1.0)
    assert e3 == pytest.approx(-8.75)

    # Array-valued atoms.info does not raise ValueError in check_state.
    other = o2.copy()
    other.info = {"charge": np.array([1, 2]), "multiplicity": 2}
    assert "charge" in calc.check_state(other)
    assert "multiplicity" not in calc.check_state(other)


@GPU
@pytest.mark.parametrize("pme", [None, "pme"])
def test_eval_on_flash_matches_neighbour_lists(tmp_path, pme):
    """so3lr eval on flash (float64): three labelled structures, the second in a larger box
    (the engine's box moves), the third with a water fewer and a charge of +1 (a new engine;
    the charge embedding, made of parameters alone, in float64 on both engines). The energies are
    So3lrCalculator's in float64 and the force metrics and forces so3lr eval's on the
    neighbour-list model."""
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import read, write
    from so3lr import So3lrCalculator
    from so3lr.cli.so3lr_eval import evaluate_so3lr_on
    from so3lr.mlff.utils.kspace_utils import DEFAULT_KSPACE_SMEARING, DEFAULT_KSPACE_SPACING
    rng = np.random.default_rng(0)
    water = _water((3, 3, 3))
    frames = [water, _scaled(water, 1.01), water[3:]]
    frames[2].info["charge"] = 1
    for a in frames:
        a.calc = SinglePointCalculator(a, energy=float(rng.normal()), forces=rng.normal(size=(len(a), 3)))
    write(tmp_path / "data.extxyz", frames)
    out = {}
    for engine in ("flash", "standard"):
        out[engine] = evaluate_so3lr_on(
            str(tmp_path / "data.extxyz"), targets="energy,forces", precision="float64",
            model_path="so3lr-tauri-m-2606", kspace_electrostatics=pme, engine=engine,
            save_to=str(tmp_path / f"{engine}.extxyz"), log_file=str(tmp_path / f"{engine}.log"))
    assert "Engine: flash" in (tmp_path / "flash.log").read_text()
    # the forces agree to 1e-5 eV/A (verify's bound): a force metric moves by at most the mean
    # |difference|
    for key in ("forces_mae", "forces_rmse"):
        assert abs(out["flash"][key] - out["standard"][key]) <= 1e-6, (key, out["flash"][key], out["standard"][key])
    kspace = dict(kspace_electrostatics=pme, kspace_smearing=DEFAULT_KSPACE_SMEARING,
                  kspace_spacing=DEFAULT_KSPACE_SPACING)
    for a, b in zip(read(tmp_path / "flash.extxyz", ":"), read(tmp_path / "standard.extxyz", ":")):
        ref = a.copy()
        ref.calc = So3lrCalculator(model="so3lr-tauri-m-2606", lr_cutoff=12.0, dtype=np.float64, **kspace)
        assert abs(a.info["energy_so3lr"] - ref.get_potential_energy()) / len(a) < 1e-9
        assert np.abs(a.arrays["forces_so3lr"] - b.arrays["forces_so3lr"]).max() < 1e-5
        assert np.allclose(a.positions, b.positions)


def test_eval_falls_back_for_other_targets(tmp_path):
    """The default targets include dipoles and ratios, which flash does not compute: auto
    runs the neighbour-list model and says why."""
    from so3lr.cli.so3lr_eval import evaluate_so3lr_on
    from ase.io import write
    write(tmp_path / "data.extxyz", [_acetone()])
    evaluate_so3lr_on(str(tmp_path / "data.extxyz"), log_file=str(tmp_path / "o.log"))
    log = (tmp_path / "o.log").read_text()
    assert "flash cannot: it evaluates energy and forces, not dipole_vec, hirshfeld_ratios" in log, log[-2000:]


def _so3lr(args, cwd):
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from subprocess_env import so3lr_subprocess_env
    # this process holds most of each GPU (its own tests): the runs allocate as they go,
    # leaving them room on smaller GPUs, and NCCL and cuSolver room
    result = subprocess.run(["so3lr", *args], cwd=cwd, capture_output=True, text=True,
                            env=so3lr_subprocess_env({"XLA_PYTHON_CLIENT_PREALLOCATE": "false"}))
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]


@GPU
def test_md_restarts_on_flash(tmp_path):
    """A float32 NVT checkpoint of the neighbour-list potential continued as NVE on flash in
    the jitted mode (an ensemble change: masses and momenta come from the checkpoint);
    NPT with a restart file, continued from it."""
    from ase.io import write
    write(tmp_path / "w.xyz", _water((3, 3, 3)))
    run = ["--input", "w.xyz", "--no-relax", "--md-cycles", "2", "--md-steps", "5"]
    _so3lr(["nvt", *run, "--engine", "standard", "--output", "a.hdf5", "--restart-save", "a.npz"], tmp_path)
    _so3lr(["nve", *run, "--flash-mode", "fast", "--output", "b.hdf5", "--restart-load", "a.npz"], tmp_path)
    _so3lr(["npt", *run, "--pressure", "1", "--output", "c.hdf5", "--restart-save", "c.npz"], tmp_path)
    _so3lr(["npt", *run, "--pressure", "1", "--output", "d.hdf5", "--restart-load", "c.npz"], tmp_path)
    for name in "bcd":
        log = (tmp_path / f"{name}.log").read_text()
        assert "Engine: flash" in log, log[-2000:]



@GPU
def test_semi_isotropic_npt_on_flash(tmp_path):
    """Semi-isotropic NPT on flash (npt_coupling: semi-isotropic, jax-md's flexible cell, the
    engine's per-axis dE/d(strain)): it runs, x and y stay equal, the log has the pressure
    tensor's diagonal, and a restart file continues it."""
    import yaml
    from ase.io import write
    write(tmp_path / "w.xyz", _water((3, 3, 3)))
    base = dict(input_file="w.xyz", ensemble="npt", npt_coupling="semi-isotropic", md_P=1.0, md_T=300.0,
                md_dt=0.5, md_cycles=2, md_steps=5, relax_before_run=False)
    for name, extra in (("a", dict(restart_save_path="a.npz")), ("b", dict(restart_load_path="a.npz"))):
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(
            dict(base, output_file=f"{name}.hdf5", log_file=f"{name}.log", **extra)))
        _so3lr(["--settings", f"{name}.yaml"], tmp_path)
        log = (tmp_path / f"{name}.log").read_text()
        assert "Engine: flash" in log and "P [bar] (xx,yy,zz)" in log, log[-2000:]
        rows = [r.split(" - ")[-1].split("\t") for r in log.splitlines()]
        rows = [r for r in rows if len(r) > 6 and r[0].isdigit()]
        sides = [float(v) for v in rows[-1][-2].strip("()").split(",")]
        assert sides[0] == sides[1] and np.isfinite(sides).all(), rows[-1]


def test_surrogate_takes_the_strain_derivative_per_axis():
    """The NPT step's surrogate energy (CPU): its gradient by a flexible-cell perturbation
    (1 + diag(strain)) is the per-axis dE/d(strain) given, by the isotropic one (1 + strain)
    the number given; a per-axis W needs three numbers."""
    from so3lr.flash.md import _surrogate
    R = jnp.zeros((2, 3))
    W3 = jnp.asarray([1.0, 2.0, 3.0])
    g = jax.grad(lambda e: _surrogate(R, perturbation=jnp.eye(3) + jnp.diag(e), W=W3))(jnp.zeros(3))
    np.testing.assert_allclose(np.asarray(g), np.asarray(W3))
    assert float(jax.grad(lambda e: _surrogate(R, perturbation=1.0 + e, W=6.0))(0.0)) == 6.0
    with pytest.raises(ValueError, match="per axis"):
        _surrogate(R, perturbation=jnp.eye(3), W=6.0)


def test_npt_start_motion():
    """The NPT init's starting motion (CPU): momenta for the isotropic state, velocities
    (momenta / masses) for the flexible cell, None where none are given."""
    from so3lr.cli.so3lr_md import npt_start_motion
    p, m = jnp.ones((2, 3)), jnp.asarray([2.0, 4.0])
    assert npt_start_motion(p, m, "isotropic")["momenta"] is p
    v = npt_start_motion(p, m, "semi_isotropic")["velocities"]
    np.testing.assert_allclose(np.asarray(v), np.asarray(p / m[:, None]))
    assert npt_start_motion(None, m, "semi-isotropic") == dict(velocities=None)

@GPU
@pytest.mark.parametrize("ensemble", ["nvt-langevin", "nvt"])
def test_md_holds_fixed_atoms_on_flash(tmp_path, ensemble):
    """fixed_atom_indices on flash (Langevin and Nose-Hoover): the held atoms end exactly where
    they started, with zero momentum, while the rest of the box moves."""
    import h5py
    import yaml
    from ase.io import write
    atoms = _water((3, 3, 3))
    atoms.wrap()
    write(tmp_path / "w.xyz", atoms)
    held = [0, 1, 2, 3, 4, 5]
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(dict(
        input_file="w.xyz", output_file="a.hdf5", log_file="a.log", ensemble=ensemble, engine="flash",
        md_cycles=2, md_steps=10, md_dt=0.5, md_T=300.0, langevin_thermo=200.0, relax_before_run=False,
        output_cartesian_positions=True, fixed_atom_indices=held, save_buffer=1)))
    _so3lr(["--settings", "s.yaml"], tmp_path)
    assert "Engine: flash" in (tmp_path / "a.log").read_text()
    L = np.diag(atoms.cell[:])
    with h5py.File(tmp_path / "a.hdf5") as f:
        x = np.asarray(f["positions"]).reshape(-1, len(atoms), 3)
        p = np.asarray(f["momenta"]).reshape(-1, len(atoms), 3)
    d = x - atoms.positions[None]
    d -= L * np.round(d / L)
    assert np.abs(d[:, held]).max() < 1e-5, np.abs(d[:, held]).max()
    assert np.abs(p[:, held]).max() == 0.0
    free = np.setdiff1d(np.arange(len(atoms)), held)
    assert np.abs(d[:, free]).max() > 1e-3


@GPU
@pytest.mark.parametrize("model", [None, "so3lr"])
def test_opt_on_flash_follows_neighbour_lists(tmp_path, model):
    """`so3lr opt` on flash (auto) follows the neighbour-list potential's FIRE trajectory
    (float64, PME; the default model and the legacy so3lr), and writes the same trajectory
    file."""
    from ase.io import read, write
    write(tmp_path / "w.xyz", _water((3, 3, 3)))
    run = ["opt", "--input", "w.xyz", "--precision", "float64", "--min-cycles", "3", "--min-steps", "5",
           "--kspace-electrostatics", "pme"] + ([] if model is None else ["--model", model])
    _so3lr([*run, "--output", "a.xyz"], tmp_path)
    _so3lr([*run, "--engine", "standard", "--output", "b.xyz"], tmp_path)
    assert "Engine: flash (auto)" in (tmp_path / "a.log").read_text()
    a, b = read(tmp_path / "a.xyz", ":"), read(tmp_path / "b.xyz", ":")
    assert len(a) == len(b) == 4
    for fa, fb in zip(a, b):
        d = fa.positions - fb.positions
        d -= np.round(d / np.diag(fa.cell[:])) * np.diag(fa.cell[:])
        assert np.abs(d).max() < 1e-6, np.abs(d).max()


def test_auto_falls_back_when_flash_fails_to_start(tmp_path, monkeypatch):
    """A flash engine that cannot be built (say, a kernel that does not compile on this
    GPU): auto runs the neighbour-list potential and says why."""
    from ase.io import write
    from so3lr.cli import so3lr_md
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import md as flash_md

    def broken(*args, **kwargs):
        raise RuntimeError("no kernels here")

    fell_back = []
    monkeypatch.setattr(check, "device_problem", lambda: None)
    monkeypatch.setattr(flash_md, "build_engine", broken)
    monkeypatch.setattr(so3lr_md, "perform_md", lambda *args, **kwargs: fell_back.append(True))
    write(tmp_path / "w.xyz", _water((1, 1, 1)))
    so3lr_md.run(dict(YAML_DEFAULTS, input_file=str(tmp_path / "w.xyz"), output_file=str(tmp_path / "o.hdf5"),
                      output_format="hdf5", log_file=str(tmp_path / "o.log"), ensemble="nvt", relax_before_run=False,
                      md_cycles=1, md_steps=2, save_buffer=1))
    assert fell_back == [True]
    log = (tmp_path / "o.log").read_text()
    assert "flash cannot: it failed to start: RuntimeError: no kernels here" in log, log[-2000:]


@GPU
@pytest.mark.pysages
def test_flash_runs_pysages(tmp_path):
    """ABF (a coordination number and a distance) on 5,184 waters, continued from one
    checkpoint, both engines in the default precision (mixed: a float64 MD state around a
    float32 model): auto picks flash, which follows --engine standard to float32 accuracy in
    the per-step CVs, the trajectory and the samples."""
    import h5py
    import pickle
    import yaml
    from ase.io import write
    write(tmp_path / "w.xyz", _water((3, 3, 3)))
    _so3lr(["nvt", "--input", "w.xyz", "--no-relax", "--md-cycles", "1", "--md-steps", "2", "--engine",
            "standard", "--output", "eq.hdf5", "--restart-save", "eq.npz"], tmp_path)
    (tmp_path / "pysages.yaml").write_text(yaml.safe_dump({"method": "abf", "cv": [
        {"type": "coordinationnumber", "indices": [0, 3], "cn_exps": [6, 24], "species": 1,
         "grid_min": 0.0, "grid_max": 6.0, "grid_stride": 30, "periodic": False},
        {"type": "distance_pbc", "grp1": [0], "grp2": [3], "grid_min": 1.0, "grid_max": 9.0,
         "grid_stride": 32, "periodic": False}]}))
    for engine in ("standard", "auto"):
        d = tmp_path / engine
        d.mkdir()
        (d / "md.yaml").write_text(yaml.safe_dump(dict(
            input_file="../w.xyz", output_file="out.hdf5", log_file="out.log", ensemble="nvt", md_cycles=2,
            md_steps=10, relax_before_run=False, engine=engine, do_enhanced_sampling=True, pysages_input="../pysages.yaml",
            restart_load_path="../eq.npz", restart_pysages_save_path="r.pkl")))
        _so3lr(["--settings", "md.yaml"], d)
    assert "Engine: flash (auto)" in (tmp_path / "auto" / "out.log").read_text()
    cv, cv_ref = (np.loadtxt(tmp_path / e / "cv_vs_timestep.txt") for e in ("auto", "standard"))
    assert cv.shape == cv_ref.shape == (20, 2)
    np.testing.assert_allclose(cv, cv_ref, atol=1e-3)
    with h5py.File(tmp_path / "auto" / "out.hdf5") as a, h5py.File(tmp_path / "standard" / "out.hdf5") as b:
        np.testing.assert_allclose(a["positions"][:], b["positions"][:], atol=1e-3)
    hist = []
    for e in ("auto", "standard"):
        with open(tmp_path / e / "r.pkl", "rb") as f:
            hist.append(np.asarray(pickle.load(f).states[0].hist))
    assert hist[0].sum() == hist[1].sum() == 20


def _cluster():
    """1536 waters with no box (43 A across)."""
    from ase.io import read
    atoms = read(DATA / "water_1536.xyz")
    atoms.pbc = False
    atoms.cell = np.zeros((3, 3))
    return atoms


def _moved(atoms, dx=60.0):
    """atoms with the first three (a water) moved dx A out: past the room their box has."""
    out = atoms.copy()
    p = out.get_positions()
    p[:3, 0] += dx
    out.set_positions(p)
    return out


_F64_GPU_XFAIL = pytest.mark.xfail(
    strict=False,
    reason="So3lrCalculator float64 on GPU hits a non-deterministic XLA:GPU race in jaxlib 0.10.x "
           "at N >= ~1k atoms (general-molecular-simulations/so3lr#39)",
)


@GPU
@pytest.mark.parametrize("model,lr_cutoff,charge", [
    pytest.param("so3lr-tauri-m-2606", 12.0, 0, marks=_F64_GPU_XFAIL),
    pytest.param("so3lr-tauri-m-2606", 1000.0, 0, marks=_F64_GPU_XFAIL),
    ("so3lr-tauri-m-2606", 1000.0, -1),
    ("so3lr", 1000.0, 0)])
def test_free_space_matches_neighbour_lists(model, lr_cutoff, charge):
    """FlashCalculator gives So3lrCalculator's energy and forces (float64) for 1536 waters
    with no box, at the 12 A cutoff and at 1000 A (every pair; the electrostatics past the
    table in closed form), neutral and as OH- (a hydrogen fewer), the default model and the
    legacy so3lr; and again after a water moves 60 A out (the engine's box laid out again)."""
    from so3lr import FlashCalculator, So3lrCalculator
    atoms = _cluster()
    if charge:
        del atoms[-1]
        atoms.info["charge"] = charge
    calc = FlashCalculator(model=model, lr_cutoff=lr_cutoff, precision="float64")
    for step in ("first", "moved"):
        flash = atoms if step == "first" else _moved(atoms)
        flash.calc = calc
        e, f = flash.get_potential_energy(), flash.get_forces()
        other = flash.copy()
        other.calc = So3lrCalculator(model=model, lr_cutoff=lr_cutoff, dtype=np.float64)
        e_ref, f_ref = other.get_potential_energy(), other.get_forces()
        assert abs(e - e_ref) / len(flash) < 1e-9, (step, e, e_ref)
        assert np.abs(f - f_ref).max() < 1e-5, (step, np.abs(f - f_ref).max())
    assert calc.points.engine.L[0] > 100.0          # laid out again for the moved water


@GPU
@pytest.mark.parametrize("lr_cutoff", [12.0, 1000.0])
def test_free_space_lays_out_again(lr_cutoff):
    """An engine laid out for the cluster, given it with a water moved out past its room,
    lays out its box again and gives what an engine laid out for that gives, jitted and
    staged (float64)."""
    from so3lr.flash.loader import load_params
    params, statics = load_params(None, precision="float64", lr_cutoff=lr_cutoff)
    atoms = _cluster()
    z, R0, R1 = atoms.get_atomic_numbers(), atoms.get_positions(), _moved(atoms).get_positions()
    e_ref, f_ref = E.FlashSO3LR(params, statics, z, None, size=check.vacuum_size(R1)).energy_forces(jnp.asarray(R1))
    for staged in (False, True):
        eng = E.FlashSO3LR(params, statics, z, None, size=check.vacuum_size(R0))
        L0 = eng.L[0]
        e, f = (eng.energy_forces_staged if staged else eng.energy_forces)(jnp.asarray(R1))
        assert eng.L[0] > L0
        _check("energy", e, e_ref, 1e-12)
        _check("forces", f, f_ref, 1e-10)


def _peptide():
    from ase.io import read
    atoms = read(DATA / "ac.xyz")
    atoms.calc = None
    return atoms


def _verlet(atoms, calc, steps, dt_fs):
    """Positions of `steps` velocity-Verlet steps (dt_fs) from atoms' positions and momenta,
    on calc's forces: the reference NVE trajectory."""
    from ase import units
    b = atoms.copy()
    b.calc = calc
    m = b.get_masses()[:, None]
    R, P, F = b.get_positions(), atoms.get_momenta(), b.get_forces()
    h = dt_fs * units.fs
    out = []
    for _ in range(steps):
        P = P + 0.5 * h * F
        R = R + h * P / m
        b.set_positions(R)
        F = b.get_forces()
        P = P + 0.5 * h * F
        out.append(R)
    return np.asarray(out)


def _nve_no_box(tmp_path, atoms, cycles, steps, lr_cutoff, *args):
    """`so3lr nve` with no box (float64, 0.5 fs steps) from atoms' positions and momenta (whose
    centre-of-mass momentum perform_md takes out, so it should be zero), on flash (auto):
    (its log, its trajectory's positions, velocity Verlet on So3lrCalculator's forces at the
    same steps). Its trajectory has no box: [0]."""
    import h5py
    from ase.io import write
    from so3lr import So3lrCalculator
    write(tmp_path / "p.xyz", atoms)
    _so3lr(["nve", "--input", "p.xyz", "--no-relax", "--md-cycles", str(cycles), "--md-steps", str(steps),
            "--dt", "0.5", "--precision", "float64", "--lr-cutoff", str(lr_cutoff), "--output", "a.hdf5", *args],
           tmp_path)
    log = (tmp_path / "a.log").read_text()
    assert "Engine: flash (auto)" in log and "no box: computed in a" in log, log[-2000:]
    ref = _verlet(atoms, So3lrCalculator(lr_cutoff=float(lr_cutoff), dtype=np.float64), cycles * steps, 0.5)
    with h5py.File(tmp_path / "a.hdf5") as a:
        assert a["box"].shape[1:] == (1,) and not np.any(a["box"][:])
        return log, a["positions"][:], ref[steps - 1::steps]


@GPU
@pytest.mark.parametrize("lr_cutoff", [12.0, 1000.0])
def test_md_in_free_space_is_velocity_verlet(tmp_path, lr_cutoff):
    """`so3lr nve` with no box on flash (a 42-atom peptide at 300 K, 12 and 1000 A cutoffs)
    is velocity Verlet on So3lrCalculator's forces, step by step, and its restart has
    Cartesian positions and no box. (perform_md's own trajectory parts from it by ~1e-6 A in
    10 steps.)"""
    from ase import units
    atoms = _peptide()
    m = atoms.get_masses()
    p = np.random.default_rng(3).normal(size=(len(atoms), 3)) * np.sqrt(300.0 * units.kB * m)[:, None]
    atoms.set_momenta(p - p.mean(0))
    _, x, ref = _nve_no_box(tmp_path, atoms, 10, 1, lr_cutoff, "--restart-save", "a.npz")
    assert np.abs(x - ref).max() < 1e-7, np.abs(x - ref).max(axis=(1, 2))
    with np.load(tmp_path / "a.npz") as a:
        assert not np.any(a["box"]) and not bool(a["fractional_coordinates"])
        assert np.abs(a["position"] - ref[-1]).max() < 1e-7


@GPU
def test_md_in_free_space_lays_out_again(tmp_path):
    """NVE with no box and a hydrogen leaving at 0.6 A/fs: a step inside the jitted loop
    outgrows the engine's box, the cycle is repeated a step at a time in a box laid out
    again, and the trajectory is velocity Verlet on So3lrCalculator's forces."""
    from ase import units
    atoms = _peptide()
    out = atoms.positions[0] - atoms.positions.mean(0)
    p = np.zeros((len(atoms), 3))
    p[0] = atoms.get_masses()[0] * 0.6 / units.fs * out / np.linalg.norm(out)
    atoms.set_momenta(p - p.mean(0))
    log, x, ref = _nve_no_box(tmp_path, atoms, 3, 20, 12.0)
    assert "cycle repeated" in log, log[-2000:]
    assert np.linalg.norm(x[-1, 0] - x[-1, 1:].mean(0)) > 12.0
    assert np.abs(x - ref).max() < 1e-6, np.abs(x - ref).max(axis=(1, 2))


@GPU
@pytest.mark.parametrize("integrator", ["nve", "fire"])
def test_md_loop_widens_its_tables(integrator):
    """A jitted loop of MD (NVE) or FIRE steps whose neighbour rows overflow runs again a
    step at a time on wider ones, and the jitted loop made after that takes the wider rows
    (jax-md jits its steps, FIRE's through its NVE step: the integrator is made again):
    both give the loop on wide rows (float64, periodic water)."""
    import jax_md
    from so3lr.flash import md as flash_md
    from so3lr.flash.loader import load_params
    atoms = _water((3, 3, 3))
    params, statics = load_params(None, precision="float64", lr_cutoff=12.0)
    args = (params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]))
    R, mass = jnp.asarray(atoms.get_positions()), jnp.asarray(atoms.get_masses())
    _, shift = jax_md.space.periodic(jnp.asarray(np.diag(atoms.cell[:])))
    F0 = E.FlashSO3LR(*args).energy_forces(R)[1]
    out = []
    for kw in (dict(), dict(max_neighbours=16)):
        eng = E.FlashSO3LR(*args, **kw)

        def make(eng=eng):
            if integrator == "nve":
                return jax_md.simulate.nve(flash_md._force_fn(eng), shift, 1e-2)
            return jax_md.minimize.fire_descent(flash_md._force_fn(eng), shift, dt_start=0.05, dt_max=0.1)
        init, step = make()
        predict, finish = flash_md._two_call_step(step)
        state = (init(jax.random.PRNGKey(0), R, kT=0.025, mass=mass, F=F0) if integrator == "nve"
                 else init(R, F=F0))
        state = flash_md._run_jitted(eng, make, state, 5, predict, finish)
        out.append(flash_md._run_jitted(eng, make, state, 5, predict, finish))
        assert flash_md._finite(eng.loops[make, 5](state))        # the jitted loop, on the rows it has now
    assert eng.K > 16
    _check("positions", out[1].position, out[0].position, 1e-12)
    _check("forces", out[1].force, out[0].force, 1e-10)


@GPU
def test_opt_in_free_space_follows_neighbour_lists(tmp_path):
    """`so3lr opt` with no box on flash (auto, 1000 A cutoff) follows the neighbour-list
    potential's FIRE trajectory (float64)."""
    from ase.io import read, write
    write(tmp_path / "p.xyz", _peptide())
    run = ["opt", "--input", "p.xyz", "--precision", "float64", "--min-cycles", "3", "--min-steps", "5",
           "--lr-cutoff", "1000"]
    _so3lr([*run, "--output", "a.xyz"], tmp_path)
    _so3lr([*run, "--engine", "standard", "--output", "b.xyz"], tmp_path)
    assert "Engine: flash (auto)" in (tmp_path / "a.log").read_text()
    a, b = read(tmp_path / "a.xyz", ":"), read(tmp_path / "b.xyz", ":")
    assert len(a) == len(b) == 4
    for fa, fb in zip(a, b):
        assert not fa.pbc.any() and not fb.pbc.any()
        assert np.abs(fa.positions - fb.positions).max() < 1e-6, np.abs(fa.positions - fb.positions).max()


@GPU
def test_eval_in_free_space_matches_neighbour_lists(tmp_path):
    """so3lr eval on flash with no box (float64, 1000 A): the peptide, a rattled copy (the
    same engine) and a cation (+1, a doublet: an engine of its own) give so3lr eval's force
    metrics and forces on the neighbour-list model, and So3lrCalculator's energies (as in
    test_eval_on_flash_matches_neighbour_lists)."""
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import read, write
    from so3lr import So3lrCalculator
    from so3lr.cli.so3lr_eval import evaluate_so3lr_on
    rng = np.random.default_rng(0)
    frames = [_peptide(), _peptide(), _peptide()]
    frames[1].rattle(0.05, seed=1)
    frames[2].info.update(charge=1, multiplicity=2)
    for a in frames:
        a.calc = SinglePointCalculator(a, energy=float(rng.normal()), forces=rng.normal(size=(len(a), 3)))
    write(tmp_path / "data.extxyz", frames)
    out = {}
    for engine in ("flash", "standard"):
        out[engine] = evaluate_so3lr_on(
            str(tmp_path / "data.extxyz"), targets="energy,forces", precision="float64", lr_cutoff=1000.0,
            model_path="so3lr-tauri-m-2606", engine=engine, save_to=str(tmp_path / f"{engine}.extxyz"),
            log_file=str(tmp_path / f"{engine}.log"))
    assert "Engine: flash" in (tmp_path / "flash.log").read_text()
    for key in ("forces_mae", "forces_rmse"):
        assert abs(out["flash"][key] - out["standard"][key]) <= 1e-6, (key, out["flash"][key], out["standard"][key])
    for frame, a, b in zip(frames, read(tmp_path / "flash.extxyz", ":"), read(tmp_path / "standard.extxyz", ":")):
        ref = a.copy()
        ref.info = dict(frame.info)                  # the doublet's multiplicity too
        ref.calc = So3lrCalculator(model="so3lr-tauri-m-2606", lr_cutoff=1000.0, dtype=np.float64)
        assert abs(a.info["energy_so3lr"] - ref.get_potential_energy()) / len(a) < 1e-9
        assert np.abs(a.arrays["forces_so3lr"] - b.arrays["forces_so3lr"]).max() < 1e-5


def test_eval_falls_back_for_a_monomer_moved_away(tmp_path, monkeypatch):
    """so3lr eval (auto, 1000 A) on a dimer and on the dimer with a monomer moved 1 um away, as
    binding benchmarks lay them out: free space's box around the second is too large for the
    cell grid, so auto falls back to the neighbour-list potential and logs why."""
    from ase.calculators.singlepoint import SinglePointCalculator
    from ase.io import read, write
    from so3lr.cli.so3lr_eval import evaluate_so3lr_on
    monkeypatch.setattr(check, "device_problem", lambda: None)
    frames = [_dimer(), _dimer(1e4)]
    for a in frames:
        a.calc = SinglePointCalculator(a, energy=0.0, forces=np.zeros((len(a), 3)))
    write(tmp_path / "data.extxyz", frames)
    evaluate_so3lr_on(str(tmp_path / "data.extxyz"), targets="energy", lr_cutoff=1000.0,
                      save_to=str(tmp_path / "out.extxyz"), log_file=str(tmp_path / "o.log"))
    log = (tmp_path / "o.log").read_text()
    assert "flash cannot: structure 1: its atoms span" in log, log[-2000:]
    energies = [a.info["energy_so3lr"] for a in read(tmp_path / "out.extxyz", ":")]
    assert len(energies) == 2 and np.isfinite(energies).all(), energies


GPUS = pytest.mark.skipif(check.device_problem() is not None or len(jax.local_devices()) < 2,
                          reason="several GPUs: needs two GPUs flash runs on or more")


@GPUS
@pytest.mark.parametrize("precision,kprec,tol,tile", [
    ("float64", "strict", 1e-10, 4096),
    ("float32", "strict", 1e-5, 4096),
    ("float32", "strict", 1e-5, 512),
    ("float32", "fast", 2e-4, 4096),
    ("float32", "fast", 2e-4, 512),
])
def test_several_gpus_give_one_gpus_forces(precision, kprec, tol, tile):
    """Energy, forces and dE/d(strain) per axis on two and on all visible GPUs as on one: PME
    for both, an atom count the GPUs do not divide (the last one shares rows), nl > tile when
    tile < nl, heads VJP cache reuse on CUDA, and widening neighbour rows on overflow."""
    from so3lr.flash.loader import load_params
    atoms = _water((3, 3, 3))[:-3]
    params, statics = load_params(None, precision=precision, lr_cutoff=10.0)
    args = (params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]))
    kw = dict(pme_electrostatics=(2.0, 1.55), pme_dispersion=(2.0, 1.55), kernel_precision=kprec, **E.MODES["fast"][0])
    R = jnp.asarray(atoms.get_positions(), statics["dtype"])
    e_ref, f_ref, w_ref = E.FlashSO3LR(*args, **kw).energy_forces_strain(R, diag=True)
    for P in sorted({2, len(jax.local_devices())}):
        eng = E.FlashSO3LR(*args, devices=P, tile=tile, **kw)
        e, f, w = eng.energy_forces_strain(R, diag=True)
        if eng.cuda_kernels is not None:
            assert eng.cuda_kernels._heads_vjp_hits > 0 or eng.cuda_kernels._fused_heads_hits > 0
        _check(f"energy on {P} GPUs", e, e_ref, tol / 100)
        _check(f"forces on {P} GPUs", f, f_ref, tol)
        _check(f"dE/d(strain) per axis on {P} GPUs", w, w_ref, tol)
    if precision == "float64":
        eng = E.FlashSO3LR(*args, devices=2, max_neighbours=16, **kw)
        e, f, w = eng.energy_forces_strain(R)
        assert eng.K > 16
        _check("energy, rows widened on 2 GPUs", e, e_ref, 1e-12)
        _check("forces, rows widened on 2 GPUs", f, f_ref, 1e-10)


@GPUS
def test_ase_calculator_on_two_gpus():
    """FlashCalculator(flash_devices=2) gives one GPU's energy and forces (float64)."""
    from so3lr import FlashCalculator
    out = []
    for devices in (1, 2):
        atoms = _water((3, 3, 3))
        atoms.calc = FlashCalculator(precision="float64", flash_devices=devices)
        out.append((atoms.get_potential_energy(), atoms.get_forces()))
    _check("energy on 2 GPUs", out[1][0], out[0][0], 1e-12)
    _check("forces on 2 GPUs", out[1][1], out[0][1], 1e-10)


@GPUS
def test_md_on_two_gpus(tmp_path):
    """`so3lr nvt --flash-devices 2` follows the one-GPU trajectory (float64, PME)."""
    import h5py
    from ase.io import write
    write(tmp_path / "w.xyz", _water((3, 3, 3)))
    run = ["--input", "w.xyz", "--no-relax", "--md-cycles", "2", "--md-steps", "5", "--precision", "float64",
           "--lr-cutoff", "10", "--kspace-electrostatics", "pme"]
    _so3lr(["nvt", *run, "--output", "a.hdf5"], tmp_path)
    _so3lr(["nvt", *run, "--flash-devices", "2", "--output", "b.hdf5"], tmp_path)
    assert "Flash: 2 GPUs" in (tmp_path / "b.log").read_text()
    with h5py.File(tmp_path / "a.hdf5") as a, h5py.File(tmp_path / "b.hdf5") as b:
        _check("positions", b["positions"][:], a["positions"][:], 1e-9)


def _domain_inputs(model=None, precision="float64"):
    """8,000 waters (24,000 atoms, 62 A) with a 10 A long-range cutoff: (args of
    FlashSO3LR, positions)."""
    from so3lr.flash.loader import load_params
    atoms = _water((5, 5, 5))
    params, statics = load_params(model, precision=precision, lr_cutoff=10.0)
    args = (params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]))
    return args, jnp.asarray(atoms.get_positions())


@GPU
@pytest.mark.parametrize("model", [None, "so3lr"])
def test_domains_match_one_call(model):
    """A domain at a time (domains.py) gives one call's energy and forces in float64, in
    2x2x2 and 3x2x1 domains."""
    from so3lr.flash.domains import FlashDomains
    args, R = _domain_inputs(model)
    e_ref, f_ref = E.FlashSO3LR(*args).energy_forces(R)
    for splits in ((2, 2, 2), (3, 2, 1)):
        e, f = FlashDomains(*args, splits=splits).energy_forces(R)
        _check(f"energy, {splits}", e, e_ref, 1e-12)
        _check(f"forces, {splits}", f, f_ref, 1e-10)


@GPU
def test_domains_match_one_call_in_float32():
    """In float32 too, at the matmul precision FlashDomains sets (with TF32 the energy
    would depend on the split)."""
    from so3lr.flash.domains import FlashDomains
    args, R = _domain_inputs(precision="float32")
    with jax.default_matmul_precision("highest"):
        e_ref, f_ref = E.FlashSO3LR(*args).energy_forces(R)
    e, f = FlashDomains(*args, splits=(2, 2, 2)).energy_forces(R)
    _check("energy", e, e_ref, 1e-6)
    _check("forces", f, f_ref, 1e-4)


@GPUS
@pytest.mark.parametrize("precision,tol_e,tol_f", [("float64", 1e-12, 1e-10), ("float32", 1e-6, 1e-4)])
def test_domains_on_several_gpus(precision, tol_e, tol_f):
    """Domains dealt over two GPUs give one call's energy and forces, 3x2x1 (in float32
    at the matmul precision FlashDomains sets, also in its worker threads)."""
    from so3lr.flash.domains import FlashDomains
    args, R = _domain_inputs(precision=precision)
    with jax.default_matmul_precision("highest"):
        e_ref, f_ref = E.FlashSO3LR(*args).energy_forces(R)
    e, f = FlashDomains(*args, splits=(3, 2, 1), devices=2).energy_forces(R)
    _check("energy", e, e_ref, tol_e)
    _check("forces", f, f_ref, tol_f)


def test_pick_splits_takes_only_allowed_splits():
    """pick_splits returns (1, 1, 1) when the system fits and otherwise only splits
    FlashDomains accepts (domains at least the larger halo wide, not overlapping
    themselves), or raises."""
    from so3lr.flash.domains import pick_splits
    statics = dict(num_layers=3, cutoff=4.5, long_range_cutoff=12.0, num_features=128, degrees=[1, 2, 3, 4])
    assert pick_splits(10 ** 5, np.diag([100.0] * 3), statics, 64 << 30) == (1, 1, 1)
    k = pick_splits(10 ** 9, np.diag([2160.0] * 3), statics, 64 << 30)[0]
    assert k > 1 and 2160.0 / k >= 12.1 and 2160.0 / k + 2 * 12.1 + 0.1 <= 2160.0
    with pytest.raises(ValueError, match="no domain split fits"):
        pick_splits(10 ** 9, np.diag([40.0] * 3), statics, 4 << 30)


# ---- the CUDA kernels (so3lr/flash/cuda) -----------------------------------------------
def _cuda_kernels_problem():
    """Why the CUDA kernels cannot run here (None: they can): no GPU, one of compute capability
    below 8.0, no nvcc."""
    from so3lr.flash.cuda import build
    return build.problem()


CUDA = pytest.mark.skipif(_cuda_kernels_problem() is not None,
                          reason="the CUDA kernels need a GPU of compute capability 8.0 or newer and nvcc")


# shared memory in bytes: per block (opt-in), per SM, reserved per block
SMEM_227K, SMEM_163K, SMEM_99K = (232448, 233472, 1024), (166912, 167936, 1024), (101376, 102400, 1024)
SMEM_208K, SMEM_205K, SMEM_200K = (208896, 209920, 1024), (204800, 205824, 1024), (200704, 201728, 1024)
SMEM_95K, SMEM_80K, SMEM_48K = (97280, 98304, 1024), (81920, 82944, 1024), (49152, 50176, 1024)
# the kernels' build variants of so3lr-tauri-m and -l (cuda.variant)
M_VARIANT, L_VARIANT = (128, 4, 24, 32, 0x4321, 48), (256, 8, 48, 64, 0x44332211, 64)


@pytest.mark.parametrize("limits,m,l", [
    (SMEM_227K, ((64, 2, True, 2), (32, 2, False, 1)), ((64, 2, True, 1), (32, 2, True, 1))),
    (SMEM_163K, ((32, 2, True, 2), (32, 2, False, 1)), ((16, 2, True, 1), (16, 1, True, 1))),
    (SMEM_99K, ((64, 2, True, 1), (32, 2, True, 1)), None),
])
def test_cuda_kernel_tiles(monkeypatch, limits, m, l):
    """The attention kernels' tiles (pairs, stages, a CTA per channel, CTAs per SM) follow the
    GPU's shared memory per block and per SM: the largest that fit, two CTAs of four heads on an
    SM where they fit; none for so3lr-tauri-l where a block has less than its 16-pair tiles'."""
    from so3lr.flash.cuda import build
    monkeypatch.setattr(build, "smem", lambda: limits)
    for var, want in ((M_VARIANT, m), (L_VARIANT, l)):
        t = build.tiles(var)
        assert (None if t is None else (t["fwd"][:4], t["bwd"][:4])) == want
        assert t is None or max(t["fwd"].smem, t["bwd"].smem) <= limits[0]


@pytest.mark.parametrize("limits,var,expect_fit,expect_split,expect_v4", [
    (SMEM_227K, M_VARIANT, True, False, True),
    (SMEM_163K, M_VARIANT, True, False, True),
    (SMEM_99K, M_VARIANT, True, False, True),
    (SMEM_95K, M_VARIANT, True, False, False),
    (SMEM_80K, M_VARIANT, True, True, False),
    (SMEM_48K, M_VARIANT, False, None, False),
    (SMEM_227K, L_VARIANT, True, False, True),
    (SMEM_208K, L_VARIANT, True, False, False),
    (SMEM_205K, L_VARIANT, True, False, False),
    (SMEM_200K, L_VARIANT, True, True, False),
    (SMEM_163K, L_VARIANT, True, True, False),
    (SMEM_99K, L_VARIANT, False, None, False),
    (SMEM_227K, (128, 4, 16, 32, 0x2211, 48), True, False, False),
])
def test_cuda_fast_tiles_smem_budget(monkeypatch, limits, var, expect_fit, expect_split, expect_v4):
    """Fast-mode tile selection and kernel flags stay within total (dynamic + static) shared
    memory across hardware tiers and gate -DUSE_BWD_V4 accurately."""
    from so3lr.flash.cuda import build
    monkeypatch.setattr(build, "smem", lambda: limits)
    lim = min(limits[0], limits[1] - limits[2])
    t = build.fast_tiles(var)
    if not expect_fit:
        assert t is None
        return
    assert t is not None
    assert t["fwd"].smem <= lim and t["bwd"].smem <= lim
    assert t["bwd"].split is expect_split
    flags = build.kernel_flags(var, precision="fast")
    assert ("-DUSE_BWD_V4" in flags["bwd"][1]) is expect_v4
    if expect_v4:
        want_du16 = 0 if limits in (SMEM_227K, SMEM_163K) else 1
        assert f"-DBWD_DU16={want_du16}" in flags["bwd"][1]
    assert f"-DSMEM={t['bwd'].smem}" in flags["bwd"][1]
    assert f"-DSMEM={t['fwd'].smem}" in flags["fwd"][1]
    assert f"-DVF={var[0]}" in flags["post"][1]      # the kernels of this width alone


def test_cuda_build_preserves_umask_mode(tmp_path, monkeypatch):
    """build._build installs compiled libraries with 0o777 & ~umask rather than mkstemp's 0o600."""
    import os
    from so3lr.flash.cuda import build

    class _OkProc:
        returncode = 0

        def communicate(self):
            return "", ""

        def poll(self):
            return 0

    monkeypatch.setattr(jax.ffi, "include_dir", lambda: str(tmp_path))
    monkeypatch.setattr(build.subprocess, "Popen", lambda cmd, **kw: _OkProc())
    out = str(tmp_path / "lib_test.so")
    build._build({"test": (out, "test.cu", [])}, "nvcc", "sm_90")
    assert (os.stat(out).st_mode & 0o777) == (0o777 & ~build._UMASK)


@functools.cache
def _load_params_cached(model, precision, lr_cutoff=12.0):
    from so3lr.flash.loader import load_params
    return load_params(model, precision=precision, lr_cutoff=lr_cutoff)


def _engine(model, atoms, precision, **kw):
    params, statics = _load_params_cached(model, precision, 12.0)
    return E.FlashSO3LR(params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]), **kw)


def _skip_without_tiles(model):
    """Skip on a GPU whose shared memory per block so3lr-tauri-l's kernels do not fit."""
    from so3lr.flash.cuda import build
    if "tauri-l" in model and build.tiles(L_VARIANT) is None:
        pytest.skip("so3lr-tauri-l's CUDA kernels need more shared memory per block than this GPU has")


@functools.cache
def _cuda_ref(model):
    """Energy, forces and dE/d(strain) per axis of 27 water boxes on the CUDA kernels as built for
    this GPU, every layer's per-pair data kept: the reference of the kernels' other paths."""
    _skip_without_tiles(model)
    atoms = _water((3, 3, 3))
    eng = _engine(model, atoms, "float32", keep_attention=True, kernels="cuda")
    assert eng.cuda_kernels is not None and eng.cuda_kernels.chunk is None
    return tuple(np.asarray(x) for x in eng.energy_forces_strain(jnp.asarray(atoms.get_positions(), jnp.float32),
                                                                   diag=True))


@CUDA
@pytest.mark.parametrize("model", ["so3lr-tauri-m-2606", "so3lr-tauri-s-2606", "so3lr-tauri-l-2606", "so3lr"])
def test_cuda_kernels_follow_float64(model):
    """The CUDA kernels (asked for explicitly, in the fast memory mode they serve) give the
    float64 engine's energy, forces and dE/d(strain) per axis (the angular forces' part, which
    cancels in the isotropic sum) to float32 accuracy, in the jitted program and in the
    staged one."""
    _skip_without_tiles(model)
    atoms = _water((4, 4, 4))
    R = atoms.get_positions()
    e_ref, f_ref, w_ref = _engine(model, atoms, "float64").energy_forces_strain(jnp.asarray(R, jnp.float64), diag=True)
    eng = _engine(model, atoms, "float32", keep_attention=True, kernels="cuda")
    e, f, w = eng.energy_forces_strain(jnp.asarray(R, jnp.float32), diag=True)
    assert eng.cuda_kernels is not None and eng.kernel_precision == "strict"
    assert eng.cuda_kernels._fused_post_kind is None
    _check("energy", e, e_ref, 1e-6)
    _check("forces", f, f_ref, 1e-4)
    _check("dE/d(strain) per axis", w, w_ref, 1e-4)
    e2, f2, w2 = eng.energy_forces_strain_staged(jnp.asarray(R, jnp.float32), diag=True)
    _check("staged energy", e2, e, 1e-6)
    _check("staged forces", f2, f, 1e-5)
    _check("staged dE/d(strain) per axis", w2, w, 1e-5)


@CUDA
def test_cuda_kernels_fall_back_where_they_do_not_apply():
    """auto takes the Pallas kernels for a float64 model and for the memory modes that split
    the attention into passes (the Pallas kernels' own); cuda asked for explicitly raises
    there instead."""
    atoms = _water((3, 3, 3))
    for precision, kw in (("float64", dict(keep_attention=True)),
                          ("float32", dict(keep_layer_inputs=False, split_channels=True))):
        R = jnp.asarray(atoms.get_positions(), jnp.float64 if precision == "float64" else jnp.float32)
        eng = _engine("so3lr-tauri-m-2606", atoms, precision, **kw)
        eng.energy_forces(R)
        assert eng.cuda_kernels is None
        with pytest.raises(RuntimeError, match="do not serve"):
            _engine("so3lr-tauri-m-2606", atoms, precision, kernels="cuda", **kw).energy_forces(R)


@CUDA
def test_cuda_kernels_widen_rows(monkeypatch):
    """Neighbour rows too short for water on the CUDA kernels: the engine widens them (its
    pair records and filters sized for the wider rows at the next program) and gives what
    wide ones give, jitted and staged; where the wider rows' per-pair data no longer fits the
    memory the kernels were planned in, a chunk of rows at a time."""
    from so3lr.flash import cuda
    from so3lr.flash import md as flash_md
    atoms = _water((3, 3, 3))
    R = jnp.asarray(atoms.get_positions(), jnp.float32)
    e_ref, f_ref, _ = _cuda_ref("so3lr-tauri-m-2606")

    def widened(staged):
        eng = _engine("so3lr-tauri-m-2606", atoms, "float32", keep_attention=True, kernels="cuda", max_neighbours=16)
        e, f = (eng.energy_forces_staged if staged else eng.energy_forces)(R)
        assert eng.K > 16
        _check("energy", e, e_ref, 1e-6)
        _check("forces", f, f_ref, 1e-5)
        return eng

    for staged in (False, True):
        eng = widened(staged)
        assert eng.cuda_kernels.chunk is None
    need = cuda.kept_bytes(eng)          # the wider rows' per-pair data, kept
    monkeypatch.setattr(flash_md, "_free_bytes", lambda: need - 1)
    assert widened(False).cuda_kernels.chunk is not None


@CUDA
@pytest.mark.parametrize("model,kw", [
    ("so3lr-tauri-m-2606", dict(keep_attention=True)),
    ("so3lr-tauri-m-2606", dict()),                              # the attention outputs made again
    ("so3lr-tauri-m-2606", dict(keep_layer_inputs=False)),       # the layer inputs too
    ("so3lr-tauri-s-2606", dict(keep_attention=True)),
    ("so3lr-tauri-l-2606", dict(keep_attention=True)),
    ("so3lr-tauri-l-2606", dict(keep_layer_inputs=False)),
])
def test_cuda_kernels_in_chunks(model, kw):
    """The CUDA kernels a chunk of rows at a time (each chunk's per-pair data made in the
    forward and again in the backward; chunks forced small: several, the last one shifted back
    over the one before it), in the engine's memory modes, give what the kernels keeping every
    layer's per-pair data give: energy, forces and dE/d(strain) per axis, jitted and staged,
    and on two GPUs."""
    from so3lr.flash import cuda
    atoms = _water((3, 3, 3))
    R = jnp.asarray(atoms.get_positions(), jnp.float32)
    e_ref, f_ref, w_ref = _cuda_ref(model)
    runs = [(1, False, 1100), (1, True, 1100)]
    if len(jax.local_devices()) >= 2 and kw.get("keep_attention"):
        runs.append((2, False, 550))                               # several GPUs run the jitted fast mode
    for devices, staged, rows in runs:
        eng = _engine(model, atoms, "float32", kernels="pallas", devices=devices, **kw)
        ck = cuda.attach(eng, strict=True, chunk=rows)
        nchunks = -(-eng.nl // ck.chunk)
        assert nchunks > 1 and nchunks * ck.chunk > eng.nl          # the last chunk shifted back
        e, f, w = (eng.energy_forces_strain_staged if staged else eng.energy_forces_strain)(R, diag=True)
        _check("energy", e, e_ref, 1e-6)
        _check("forces", f, f_ref, 1e-5)
        _check("dE/d(strain) per axis", w, w_ref, 1e-5)


@CUDA
@pytest.mark.parametrize("limits,fits,declines", [
    (SMEM_163K, ["so3lr-tauri-m-2606", "so3lr-tauri-l-2606"], []),
    (SMEM_99K, ["so3lr-tauri-m-2606"], ["so3lr-tauri-l-2606"]),
])
def test_cuda_kernels_for_less_shared_memory(monkeypatch, limits, fits, declines):
    """The kernels as built for compute capability 8.0 (this GPU's driver compiles their PTX)
    and a GPU of less shared memory (smaller tiles, one stage, a CTA per channel) give what this
    GPU's build gives, the per-pair data kept and in chunks; a model whose kernels need more
    shared memory than a block has takes the Pallas kernels."""
    from so3lr.flash import cuda
    from so3lr.flash.cuda import build
    if build.smem()[0] < limits[0]:
        pytest.skip(f"this GPU has less shared memory ({build.smem()[0]} B) than simulated {limits[0]} B")
    if build.arch() == "sm_80" and build.smem() == limits:
        pytest.skip("this GPU's own build")
    atoms = _water((3, 3, 3))
    R = jnp.asarray(atoms.get_positions(), jnp.float32)
    refs = {m: _cuda_ref(m) for m in fits}                         # this GPU's build, before the patch
    monkeypatch.setattr(build, "arch", lambda: "sm_80")
    monkeypatch.setattr(build, "smem", lambda: limits)
    for m in fits:
        e_ref, f_ref, w_ref = refs[m]
        for chunk in (None, 1100):
            eng = _engine(m, atoms, "float32", keep_attention=True, kernels="pallas")
            assert "_sm_80_" in cuda.attach(eng, strict=True, chunk=chunk).prefix
            e, f, w = eng.energy_forces_strain(R, diag=True)
            _check("energy", e, e_ref, 1e-6)
            _check("forces", f, f_ref, 1e-5)
            _check("dE/d(strain) per axis", w, w_ref, 1e-5)
    for m in declines:
        eng = _engine(m, atoms, "float32", keep_attention=True, kernels="pallas")
        assert cuda.attach(eng) is None
        with pytest.raises(RuntimeError, match="shared memory"):
            cuda.attach(eng, strict=True)


def test_cuda_kernels_asked_for_say_why_they_do_not_fit(monkeypatch):
    """flash_kernels cuda where the CUDA kernels fit none of their modes and the mode that fits
    is one they do not serve (the attention in passes): the MD's engine says so, with the memory
    they need."""
    from so3lr.flash import cuda, md as flash_md
    from so3lr.flash.cuda import build
    monkeypatch.setattr(cuda, "problem", lambda: None)
    monkeypatch.setattr(build, "smem", lambda: SMEM_163K)
    monkeypatch.setattr(flash_md, "_free_bytes", lambda: 1 << 29)
    with pytest.raises(RuntimeError, match="flash_kernels cuda.*GiB of the 0 free.*minimal"):
        flash_md.build_engine(_water((3, 3, 3)), dict(model_path="so3lr-tauri-m-2606", flash_kernels="cuda"),
                              jnp.float32)


def test_auto_memory_mode_says_why_the_cuda_kernels_are_not_used(monkeypatch, caplog):
    """--flash-mode auto where the CUDA kernels serve no mode (here: a stand-in reason): the log
    names the reason, as with a memory mode given, and the engine is built on the Pallas kernels."""
    import logging
    from so3lr.flash import cuda
    from so3lr.flash import md as flash_md

    class Built(Exception):
        pass

    def stop(*args, kernels, **kwargs):
        raise Built(kernels)

    monkeypatch.setattr(cuda, "pick_mode", lambda *args, **kwargs: (None, "nvcc not found (a stand-in)"))
    monkeypatch.setattr(flash_md, "FlashSO3LR", stop)
    with caplog.at_level(logging.INFO, logger="SO3LR"), pytest.raises(Built, match="pallas"):
        flash_md.build_engine(_water((1, 1, 1)), dict(SETTINGS, model_path="so3lr-tauri-m-2606"), jnp.float32)
    assert "Flash: CUDA kernels not used (nvcc not found (a stand-in)); Pallas kernels" in caplog.text


# ---- boxes under 2 x a cutoff: that range over the periodic images ----
SMALL_PME = dict(pme_electrostatics=(2.0, 1.55), pme_dispersion=(2.0, 1.55))


def _diamond():
    """Rattled diamond in a 3.57 x 3.57 x 7.13 A box: every side under the short-range cutoff."""
    from ase.build import bulk
    atoms = bulk("C", "diamond", a=3.567, cubic=True).repeat((1, 1, 2))
    atoms.rattle(0.05, seed=0)
    return atoms


# 64 waters' 12.4 A box (two cells a side; PME meshes that scale with the box) and diamond
SMALL_BOXES = pytest.mark.parametrize("make,reps,kw", [(lambda: _water((1, 1, 1)), (4, 4, 4), SMALL_PME),
                                                       (_diamond, (9, 9, 5), {})],
                                      ids=["water-12A-pme", "diamond-3.6A"])


@GPU
@SMALL_BOXES
def test_small_box_follows_its_supercell(make, reps, kw):
    """A box under 2 x the cutoffs gives per copy what its supercell, wide enough for the
    minimum image, gives: the energy per atom, each atom's force and dE/d(strain) per axis
    (float64)."""
    atoms = make()
    big = atoms.repeat(reps)
    n = int(np.prod(reps))
    eng = _engine("so3lr-tauri-m-2606", atoms, "float64", **kw)
    ref = _engine("so3lr-tauri-m-2606", big, "float64", **kw)
    assert eng.images and not ref.images
    if kw:
        for m, m_ref in ((eng.mesh_el, ref.mesh_el), (eng.mesh_disp, ref.mesh_disp)):
            assert [a * r for a, r in zip(m, reps)] == list(m_ref), (m, m_ref)
    e, f, w = eng.energy_forces_strain(jnp.asarray(atoms.get_positions(), jnp.float64), diag=True)
    e_ref, f_ref, w_ref = ref.energy_forces_strain(jnp.asarray(big.get_positions(), jnp.float64), diag=True)
    _check("energy", float(e) * n, e_ref, 1e-10)
    _check("forces", f, np.asarray(f_ref)[:len(atoms)], 1e-9)       # ase's repeat: the unit cell first
    _check("dE/d(strain) per axis", np.asarray(w) * n, w_ref, 1e-9)


@CUDA
@SMALL_BOXES
def test_cuda_small_box(make, reps, kw):
    """The CUDA kernels in a box under 2 x the cutoffs give the float64 engine's energy,
    forces and dE/d(strain) per axis to float32 accuracy."""
    atoms = make()
    R = atoms.get_positions()
    e_ref, f_ref, w_ref = _engine("so3lr-tauri-m-2606", atoms, "float64", **kw).energy_forces_strain(
        jnp.asarray(R, jnp.float64), diag=True)
    eng = _engine("so3lr-tauri-m-2606", atoms, "float32", keep_attention=True, kernels="cuda", **kw)
    assert eng.cuda_kernels is not None and eng.images
    e, f, w = eng.energy_forces_strain(jnp.asarray(R, jnp.float32), diag=True)
    _check("energy", e, e_ref, 1e-6)
    _check("forces", f, f_ref, 1e-4)
    _check("dE/d(strain) per axis", w, w_ref, 1e-4)


@GPU
def test_md_in_a_small_box_on_flash(tmp_path):
    """`so3lr npt` on 64 waters (12.4 A, under 2 x the 12 A cutoff: the neighbour-list
    engine refuses the box) runs on flash."""
    from ase.io import write
    write(tmp_path / "w.xyz", _water((1, 1, 1)))
    _so3lr(["npt", "--input", "w.xyz", "--no-relax", "--md-cycles", "2", "--md-steps", "5", "--pressure", "1",
            "--output", "a.hdf5"], tmp_path)
    log = (tmp_path / "a.log").read_text()
    assert "Engine: flash" in log, log[-2000:]


@GPU
@pytest.mark.parametrize("model", ["so3lr-tauri-m-2606", "so3lr"])
def test_observables_match_neighbour_lists(model):
    """The charges flash's heads give (``FlashSO3LR.observables``: no long range, no
    backward; what tune-ewald takes) are the neighbour-list model's (float64, 37 A of
    water), and the force call after them on the same engine runs."""
    from jax_md.space import periodic_general
    from so3lr.cli import tune_ewald as T
    from so3lr.cli.so3lr_md import atoms_to_jnp
    from so3lr.flash.md import build_engine
    atoms = _water((3, 3, 3))
    settings = dict(model_path=model, lr_cutoff=12.0, dispersion_damping=2.0, precision="float64", total_charge=0)
    box = jnp.asarray(np.diag(atoms.cell[:]), jnp.float64)
    displacement, _ = periodic_general(box=box, fractional_coordinates=False)
    q_ref = T._neighbour_list_setup(settings, atoms_to_jnp(atoms, precision=jnp.float64), box, jnp.diag(box),
                                    displacement, jnp.float64, "pme", 4).charges
    eng, _ = build_engine(atoms, dict(settings, kspace_electrostatics="pme", kspace_remove_net_force=False),
                          jnp.float64, box_margin=0.0)
    R = jnp.asarray(atoms.get_positions(), jnp.float64)
    q, a0, c6 = (np.asarray(v) for v in eng.observables(R))
    assert q.shape == a0.shape == c6.shape == (len(atoms),)
    assert abs(q.sum()) < 1e-9
    np.testing.assert_allclose(q, np.asarray(q_ref).reshape(-1), rtol=0, atol=1e-9)
    e, f = eng.energy_forces(R)
    assert np.isfinite(float(e)) and np.isfinite(np.asarray(f)).all()


def _tune_log(tmp_path, name, engine):
    import yaml
    (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(dict(
        precision="mixed", lr_cutoff=12.0, cutoff_lo=12.0, cutoff_hi=12.0, cutoff_it=2.0, smear_lo=2.0,
        smear_hi=4.0, smear_it=1.0, mesh_lo=5, mesh_hi=6, accuracy=1e-3)))
    _so3lr(["tune-ewald", "--input", "w.xyz", "--settings", f"{name}.yaml", "--kspace-electrostatics", "pme",
            "--engine", engine], tmp_path)
    return (tmp_path / f"{name}.log").read_text()


@GPU
def test_tune_ewald_on_flash(tmp_path):
    """`so3lr tune-ewald --engine flash` (PME, 37 A of water) gives the neighbour-list run's
    error estimates (the same charges), builds and times one engine per cutoff and mesh
    shape (2 here, for 6 candidates), and recommends parameters."""
    import re
    from ase.io import write
    write(tmp_path / "w.xyz", _water((3, 3, 3)))
    flash, lists = _tune_log(tmp_path, "flash", "flash"), _tune_log(tmp_path, "lists", "standard")
    assert "Engine: flash (--engine flash)" in flash, flash[-3000:]
    assert "Engine: neighbour-list potential (--engine standard)" in lists, lists[-3000:]

    def totals(log):
        return [float(v) for v in re.findall(r"Error estimates: .*total=([0-9.eE+-]+)", log)]
    assert len(totals(flash)) == 6
    np.testing.assert_allclose(totals(flash), totals(lists), rtol=1e-3)
    timed = re.findall(r"flash, lr_cutoff ([0-9.]+), PME mesh (\([0-9, ]+\))", flash)
    assert len(timed) == len(set(timed)) <= 2, timed
    assert "Optimally timed PME parameters" in flash, flash[-3000:]


# ---- layer 0 on element-pair tables (layer0.py) ----------------------------------------
# The tables are on by default, so the tests above run them: against the neighbour-list
# engine (float64), in small boxes, in float32, on the CUDA kernels in chunks, on several GPUs
# and in domains, all on water or diamond. These add several elements (the per-element sums,
# the CUDA kernels built for eight), so3lr-tauri-l's shapes in float64 and the passes of a
# split backward, against layer 0 off. so3lr-tauri-s and the legacy so3lr have so3lr-tauri-m's
# layer 0.
def _mixed():
    """27 water boxes (5184 atoms) with a few oxygens and hydrogens made S, F, N and Cl: six
    elements."""
    atoms = _water((3, 3, 3))
    z = atoms.get_atomic_numbers()
    o, h = np.flatnonzero(z == 8), np.flatnonzero(z == 1)
    for i, el in enumerate([16, 9, 7, 17]):
        z[(o if el in (16, 7) else h)[i::17][:12]] = el
    atoms.set_atomic_numbers(z)
    return atoms


@GPU
@pytest.mark.parametrize("model,kw", [
    ("so3lr-tauri-m-2606", dict(keep_layer_inputs=False, split_blocks=True)),
    ("so3lr-tauri-l-2606", {}),
])
def test_layer0_tables_match_the_attention(model, kw):
    """Layer 0 on element-pair tables gives the attention kernels' energy, forces and
    dE/d(strain) per axis to rounding (float64, six elements), jitted and staged."""
    atoms = _mixed()
    R = jnp.asarray(atoms.get_positions(), jnp.float64)
    e_ref, f_ref, w_ref = _engine(model, atoms, "float64", layer0_tables=False, **kw).energy_forces_strain(
        R, diag=True)
    eng = _engine(model, atoms, "float64", layer0_tables=True, **kw)     # explicit: off by default on ROCm
    for call in (eng.energy_forces_strain, eng.energy_forces_strain_staged):
        e, f, w = call(R, diag=True)
        _check("energy", e, e_ref, 1e-12)
        _check("forces", f, f_ref, 1e-10)
        _check("dE/d(strain) per axis", w, w_ref, 1e-10)


@CUDA
def test_cuda_layer0_tables():
    """Layer 0 on the CUDA table kernels (layer0.cu, built for eight elements) gives the float64
    engine's energy, forces and dE/d(strain) per axis without the tables to float32 accuracy,
    jitted and staged; and forces as close as the attention kernels' own layer 0."""
    model, atoms = "so3lr-tauri-m-2606", _mixed()
    R = atoms.get_positions()
    e_ref, f_ref, w_ref = (np.asarray(x) for x in _engine(model, atoms, "float64", layer0_tables=False)
                           .energy_forces_strain(jnp.asarray(R, jnp.float64), diag=True))
    R32 = jnp.asarray(R, jnp.float32)
    base = _engine(model, atoms, "float32", keep_attention=True, kernels="cuda", layer0_tables=False)
    f_base = np.asarray(base.energy_forces_strain(R32, diag=True)[1])
    eng = _engine(model, atoms, "float32", keep_attention=True, kernels="cuda")
    assert eng.cuda_kernels.l0_prefix is not None
    rms = lambda f: float(np.sqrt(np.mean((np.asarray(f, np.float64) - f_ref) ** 2)))  # noqa: E731
    for call in (eng.energy_forces_strain, eng.energy_forces_strain_staged):
        e, f, w = call(R32, diag=True)
        _check("energy", e, e_ref, 1e-6)
        _check("forces", f, f_ref, 1e-4)
        _check("dE/d(strain) per axis", w, w_ref, 1e-4)
        assert rms(f) <= 1.5 * rms(f_base) + 1e-6, (rms(f), rms(f_base))


def test_flash_precision_routing(monkeypatch):
    """Single canonical precision resolver and build_engine routing: thermostatted MD
    (nvt/nvt-langevin/npt) defaults to fast; nve, opt, eval, verify, tune-ewald, float64,
    and direct library calls default to strict; per-backend env vars never alter the other
    backend's default; invalid values raise ValueError."""
    from so3lr.flash import cuda
    from so3lr.flash import md as flash_md
    env_vars = ("SO3LR_CUDA_PRECISION", "SO3LR_PALLAS_PRECISION", "SO3LR_FLASH_PRECISION")
    for var in env_vars:
        monkeypatch.delenv(var, raising=False)

    # Direct resolver unit tests
    assert E.resolve_kernel_precision(None, jnp.float32) == ("strict", "strict")
    assert E.resolve_kernel_precision(None, jnp.float32, default="fast") == ("fast", "fast")
    assert E.resolve_kernel_precision("fast", jnp.float32, default="strict") == ("fast", "fast")
    assert E.resolve_kernel_precision("strict", jnp.float32, default="fast") == ("strict", "strict")
    assert E.resolve_kernel_precision("fast", jnp.float64, default="fast") == ("strict", "strict")

    # Per-backend env var does not alter the other backend's default
    monkeypatch.setenv("SO3LR_PALLAS_PRECISION", "fast")
    assert E.resolve_kernel_precision(None, jnp.float32, default="strict") == ("strict", "fast")
    monkeypatch.setenv("SO3LR_PALLAS_PRECISION", "strict")
    assert E.resolve_kernel_precision(None, jnp.float32, default="fast") == ("fast", "strict")
    monkeypatch.delenv("SO3LR_PALLAS_PRECISION")
    monkeypatch.setenv("SO3LR_CUDA_PRECISION", "fast")
    assert E.resolve_kernel_precision(None, jnp.float32, default="strict") == ("fast", "strict")
    monkeypatch.setenv("SO3LR_FLASH_PRECISION", "strict")
    assert E.resolve_kernel_precision(None, jnp.float32, default="fast") == ("fast", "strict")
    monkeypatch.delenv("SO3LR_CUDA_PRECISION")
    assert E.resolve_kernel_precision(None, jnp.float32, default="fast") == ("strict", "strict")
    monkeypatch.delenv("SO3LR_FLASH_PRECISION")

    # Invalid aliases / typos raise ValueError naming the source
    for bad in ("fp16", "1", "fastt"):
        with pytest.raises(ValueError, match="kernel_precision"):
            E.resolve_kernel_precision(bad, jnp.float32)
        for var in env_vars:
            monkeypatch.setenv(var, bad)
            with pytest.raises(ValueError, match=var):
                E.resolve_kernel_precision(None, jnp.float32)
            monkeypatch.delenv(var)

    # build_engine end-to-end routing (checks resolved CUDA + Pallas precisions)
    seen = []

    class Stop(Exception):
        pass

    def fake_pick(*args, precision=None, **kwargs):
        seen.append(("pick", precision))
        return None, "stand-in"

    def capture(*args, kernel_precision=None, _default_precision="strict", **kwargs):
        dtype = args[1]["dtype"]
        seen.append(("eng", E.resolve_kernel_precision(kernel_precision, dtype, default=_default_precision)))
        raise Stop()

    monkeypatch.setattr(cuda, "pick_mode", fake_pick)
    monkeypatch.setattr(flash_md, "FlashSO3LR", capture)
    atoms = _water((1, 1, 1))
    base = dict(SETTINGS, model_path="so3lr-tauri-m-2606")
    cases = [
        ({}, "nvt", jnp.float32, ("fast", "fast")),
        ({}, "nvt-langevin", jnp.float32, ("fast", "fast")),
        ({}, "npt", jnp.float32, ("fast", "fast")),
        ({}, "nve", jnp.float32, ("strict", "strict")),
        ({}, None, jnp.float32, ("strict", "strict")),   # opt / eval / verify / tune-ewald
        ({}, "nvt", jnp.float64, ("strict", "strict")),
        ({"SO3LR_FLASH_PRECISION": "fast"}, "nve", jnp.float32, ("fast", "fast")),
        ({"SO3LR_FLASH_PRECISION": "strict"}, "nvt", jnp.float32, ("strict", "strict")),
        ({"SO3LR_PALLAS_PRECISION": "fast"}, "nve", jnp.float32, ("strict", "fast")),
        ({"SO3LR_PALLAS_PRECISION": "strict"}, "nvt", jnp.float32, ("fast", "strict")),
        ({"SO3LR_CUDA_PRECISION": "strict"}, "nvt", jnp.float32, ("strict", "fast")),
    ]
    for env, ens, dtype, want in cases:
        for var in env_vars:
            monkeypatch.delenv(var, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        seen.clear()
        s = {k: v for k, v in base.items() if k != "ensemble"} if ens is None else dict(base, ensemble=ens)
        with pytest.raises(Stop):
            flash_md.build_engine(atoms, s, dtype)
        assert seen == [("pick", want[0]), ("eng", want)], (env, ens, dtype, seen)
    # NPT with the Monte Carlo barostat (constraints, or npt_barostat mc): its MD steps on the
    # thermostatted default (fast); its volume moves' energy engine asks for strict kernels, which
    # the environment does not override
    for extra in ({"constraints": "water"}, {"npt_barostat": "mc"}):
        for env, asked, want in (({}, None, ("fast", "fast")), ({}, "strict", ("strict", "strict")),
                                 ({"SO3LR_FLASH_PRECISION": "fast"}, "strict", ("strict", "strict")),
                                 ({"SO3LR_FLASH_PRECISION": "strict"}, None, ("strict", "strict"))):
            for var in env_vars:
                monkeypatch.delenv(var, raising=False)
            for k, v in env.items():
                monkeypatch.setenv(k, v)
            seen.clear()
            with pytest.raises(Stop):
                flash_md.build_engine(atoms, dict(base, ensemble="npt", **extra), jnp.float32, kernel_precision=asked)
            assert seen == [("pick", want[0]), ("eng", want)], (extra, env, asked, seen)


def test_jitted_npt_overflow_fallback_cpu(monkeypatch, tmp_path):
    """Jitted NPT loop (_run_jitted_pe) matches two-call NPT steps, syncs set_box after each
    successful jitted cycle, and falls back cleanly to step-at-a-time execution on overflow."""
    from ase.io import read, write
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import md as flash_md

    class _HarmonicNptEngine:
        P, device_mesh, K, maxh, vacuum = 1, None, 32, 32, False
        kernel_precision = "strict"

        def __init__(self, atoms, L0, overflows=0, box_margin=0.05):
            self.n = len(atoms)
            self.L = np.asarray(L0, np.float64)
            self.v0 = float(np.prod(self.L))
            self.box_margin = box_margin
            self.L_lo = (1.0 - box_margin) * self.L
            self.R0 = jnp.asarray(atoms.get_positions(), jnp.float64)
            self.loops = {}
            self.overflows = overflows
            self._overflowed = False
            self.set_box_calls = 0

        def set_box(self, L):
            self.set_box_calls += 1
            self.L = np.asarray(L, np.float64)
            if self._overflowed and self.overflows > 0:
                self.overflows -= 1
                self._overflowed = False
                self.loops = {}

        def _ef(self, R, L):
            d = R - self.R0
            e_pos = 0.05 * jnp.sum(d * d)
            vr = (L[0] * L[1] * L[2]) / self.v0
            e_box = 10.0 * (vr - 1.0) ** 2
            e = e_pos + e_box
            f = -0.1 * d
            w3 = jnp.full((3,), 20.0 * (vr - 1.0) * vr, jnp.float64)
            return e, f, w3

        def _energy_forces(self, R, L=None, perm=None):
            L = jnp.asarray(self.L, jnp.float64) if L is None else L
            e, f, w3 = self._ef(R, L)
            self._overflowed |= self.overflows > 0
            return e, f, jnp.asarray(self.overflows > 0, jnp.int32), w3

        def energy_forces_strain(self, R, diag=False):
            e, f, w3 = self._ef(R, jnp.asarray(self.L, jnp.float64))
            return e, f, (w3 if diag else w3.sum())

        def energy_forces(self, R):
            return self.energy_forces_strain(R)[:2]

        energy_forces_staged = energy_forces
        energy_forces_strain_staged = energy_forces_strain

    atoms = _water((1, 1, 1))
    atoms.arrays.pop("momenta", None)
    atoms.arrays.pop("velocities", None)
    L0 = np.diag(np.asarray(atoms.cell[:]))
    write(tmp_path / "w.xyz", atoms)
    monkeypatch.setattr(flash_md, "flash_problem", lambda *a, **kw: None)
    results = {}
    for label, staged, overflows in (("two_call", True, 0), ("jitted", False, 0), ("jitted_overflow", False, 1)):
        d = tmp_path / label
        d.mkdir()
        eng = _HarmonicNptEngine(atoms, L0, overflows=overflows)
        monkeypatch.setattr(flash_md, "build_engine", lambda *a, e=eng, st=staged, **kw: (e, st))
        s = dict(YAML_DEFAULTS, input_file=str(tmp_path / "w.xyz"), output_file=str(d / "out.extxyz"),
                 output_format="extxyz", log_file=str(d / "out.log"), ensemble="npt", precision="float64",
                 md_P=1.0, md_T=300.0, md_dt=0.0005, md_cycles=2, md_steps=5, save_buffer=1,
                 relax_before_run=False, seed=0, output_cartesian_positions=True)
        flash_md.perform_md_flash(s, atoms=atoms.copy())
        traj = read(str(d / "out.extxyz"), index=":")
        results[label] = (np.asarray([fr.get_positions() for fr in traj]),
                          np.asarray([np.diag(fr.cell[:]) for fr in traj]),
                          (d / "out.log").read_text(), eng)
    pos_ref, box_ref, _, _ = results["two_call"]
    for label in ("jitted", "jitted_overflow"):
        pos, box, log, eng = results[label]
        _check(f"{label} positions", pos, pos_ref, 1e-12)
        _check(f"{label} box", box, box_ref, 1e-12)
    assert "cycle repeated a step at a time" in results["jitted_overflow"][2]
    assert results["jitted_overflow"][3].overflows == 0
    assert results["jitted"][3].set_box_calls == 2
    assert results["jitted"][3].set_box_calls < results["two_call"][3].set_box_calls
    np.testing.assert_allclose(results["jitted"][3].L, box_ref[-1], rtol=0, atol=1e-12)


@GPU
@pytest.mark.parametrize("coupling", ["isotropic", "semi-isotropic"])
def test_jitted_npt_matches_two_call_gpu(tmp_path, coupling):
    """Real FlashSO3LR jitted NPT loop matches two-call (staged) NPT over k=5 steps for both
    isotropic and semi-isotropic coupling (float64)."""
    from ase.io import read, write
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import md as flash_md
    atoms = _water((3, 3, 3))
    write(tmp_path / "w.xyz", atoms)
    out = {}
    for label, mode in (("staged", "default"), ("jitted", "fast")):
        d = tmp_path / f"{coupling}_{label}"
        d.mkdir()
        s = dict(YAML_DEFAULTS, input_file=str(tmp_path / "w.xyz"), output_file=str(d / "out.extxyz"),
                 output_format="extxyz", log_file=str(d / "out.log"), ensemble="npt", npt_coupling=coupling,
                 precision="float64", model_path="so3lr-tauri-s-2606", flash_mode=mode,
                 md_P=1.0, md_T=300.0, md_dt=0.0005, md_cycles=1, md_steps=5, save_buffer=1,
                 relax_before_run=False, seed=0, output_cartesian_positions=True)
        flash_md.perform_md_flash(s, atoms=atoms.copy())
        fr = read(str(d / "out.extxyz"), index="-1")
        out[label] = (fr.get_positions(), np.diag(fr.cell[:]))
    _check("positions", out["jitted"][0], out["staged"][0], 1e-11)
    _check("box", out["jitted"][1], out["staged"][1], 1e-11)


@CUDA
@pytest.mark.parametrize("verlet_skin", [None, 0.8])
def test_jitted_npt_mixed_no_spurious_overflow_gpu(tmp_path, verlet_skin):
    """Mixed-precision CUDA NPT with P3M+PME stays on the jitted fast path without spurious
    overflow fallback (regression guard for XLA:GPU 0.10.x multi-output fusion)."""
    from ase.io import write
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import md as flash_md
    atoms = _water((3, 3, 3))
    write(tmp_path / "w.xyz", atoms)
    log_file = tmp_path / "md.log"
    s = dict(YAML_DEFAULTS, input_file=str(tmp_path / "w.xyz"), output_file=str(tmp_path / "out.extxyz"),
             output_format="extxyz", log_file=str(log_file), ensemble="npt", npt_coupling="isotropic",
             precision="mixed", model_path="so3lr-tauri-s-2606", flash_mode="fast",
             lr_cutoff=10.0, kspace_electrostatics="p3m", kspace_dispersion="pme",
             verlet_skin=verlet_skin, md_P=1.0, md_T=300.0, md_dt=0.0005, md_cycles=2, md_steps=10,
             save_buffer=1, relax_before_run=False, seed=0, output_cartesian_positions=True)
    flash_md.perform_md_flash(s, atoms=atoms.copy())
    log_text = log_file.read_text()
    assert "cycle repeated a step at a time" not in log_text, f"Spurious NPT overflow fallback:\n{log_text}"


@CUDA
@pytest.mark.parametrize("model", ["so3lr-tauri-s-2606", "so3lr-tauri-m-2606", "so3lr-tauri-l-2606", "so3lr"])
def test_cuda_fast_precision(model, monkeypatch):
    """CUDA fast precision (FP16 attention + 22-bit per-atom MLPs) matches float64 energy,
    forces (relative max and RMS), and per-axis strain across all bundled models (including
    non-multiple-of-4 atom counts), jitted and staged."""
    from so3lr.flash.cuda import build
    if "tauri-l" in model and build.fast_tiles(L_VARIANT) is None:
        pytest.skip("the CUDA fast kernels for so3lr-tauri-l need more shared memory than this GPU has")
    for var in ("SO3LR_CUDA_PRECISION", "SO3LR_PALLAS_PRECISION", "SO3LR_FLASH_PRECISION"):
        monkeypatch.delenv(var, raising=False)
    atoms = _water((3, 3, 3))[:-3]  # N=5181 (odd atom count tests 16-byte vector alignment)
    R = atoms.get_positions()
    e_ref, f_ref, w_ref = _engine(model, atoms, "float64").energy_forces_strain(
        jnp.asarray(R, jnp.float64), diag=True)
    eng = _engine(model, atoms, "float32", keep_attention=True, kernels="cuda", kernel_precision="fast")
    assert eng.cuda_kernels is not None and eng.kernel_precision == "fast"
    e, f, w = eng.energy_forces_strain(jnp.asarray(R, jnp.float32), diag=True)
    _check("energy", e, e_ref, 5e-4)
    _check("forces", f, f_ref, 2e-2)
    _check("dE/d(strain) per axis", w, w_ref, 2e-2)
    f_rms = float(np.sqrt(np.mean((np.asarray(f, np.float64) - np.asarray(f_ref, np.float64)) ** 2)))
    legacy_lim = 0.9e-3 if build.fast_tiles(eng.cuda_kernels.variant)["bwd"].du16 else 0.6e-3
    max_rms = {"so3lr-tauri-s-2606": 2.0e-3, "so3lr-tauri-m-2606": 1.0e-3,
               "so3lr-tauri-l-2606": 0.8e-3, "so3lr": legacy_lim}[model]
    assert f_rms <= max_rms, f"CUDA fast RMS force error {f_rms:.4e} eV/A > {max_rms:.1e}"
    e2, f2, w2 = eng.energy_forces_strain_staged(jnp.asarray(R, jnp.float32), diag=True)
    _check("staged energy", e2, e, 1e-5)
    _check("staged forces", f2, f, 1e-4)
    _check("staged dE/d(strain) per axis", w2, w, 1e-4)


@CUDA
@pytest.mark.parametrize("limits,fits,declines", [
    (SMEM_163K, ["so3lr-tauri-m-2606", "so3lr-tauri-l-2606"], []),
    (SMEM_99K, ["so3lr", "so3lr-tauri-m-2606"], ["so3lr-tauri-l-2606"]),
    (SMEM_80K, ["so3lr-tauri-m-2606"], ["so3lr-tauri-l-2606"]),
])
def test_cuda_fast_kernels_for_less_shared_memory(monkeypatch, limits, fits, declines):
    """Fast-mode CUDA kernels under reduced shared memory (split-channel / non-v4 tiles for
    smaller-smem GPUs) match float64 both kept and chunked, and decline models whose fast
    tiles do not fit."""
    from so3lr.flash import cuda
    from so3lr.flash.cuda import build
    if build.smem()[0] < limits[0]:
        pytest.skip(f"this GPU has less shared memory ({build.smem()[0]} B) than simulated {limits[0]} B")
    atoms = _water((3, 3, 3))
    R = atoms.get_positions()
    refs = {m: _engine(m, atoms, "float64").energy_forces_strain(jnp.asarray(R, jnp.float64), diag=True)
            for m in fits}
    monkeypatch.setattr(build, "arch", lambda: "sm_80")
    monkeypatch.setattr(build, "smem", lambda: limits)
    R32 = jnp.asarray(R, jnp.float32)
    for m in fits:
        e_ref, f_ref, w_ref = refs[m]
        for chunk in (None, 1100):
            eng = _engine(m, atoms, "float32", keep_attention=True, kernels="pallas", kernel_precision="fast")
            ck = cuda.attach(eng, strict=True, chunk=chunk, precision="fast")
            assert "_sm_80_fast_" in ck.prefix
            e, f, w = eng.energy_forces_strain(R32, diag=True)
            _check("energy", e, e_ref, 5e-4)
            _check("forces", f, f_ref, 2e-2)
            _check("dE/d(strain) per axis", w, w_ref, 2e-2)
            f_rms = float(np.sqrt(np.mean((np.asarray(f, np.float64) - np.asarray(f_ref, np.float64)) ** 2)))
            assert f_rms <= 1.2e-3, f"CUDA fast ({limits[0] // 1024}K, chunk={chunk}) RMS {f_rms:.4e} > 1.2e-3"
    for m in declines:
        eng = _engine(m, atoms, "float32", keep_attention=True, kernels="pallas", kernel_precision="fast")
        assert cuda.attach(eng, precision="fast") is None
        with pytest.raises(RuntimeError, match="shared memory"):
            cuda.attach(eng, strict=True, precision="fast")


@GPU
@pytest.mark.parametrize("model", ["so3lr-tauri-s-2606", "so3lr-tauri-m-2606", "so3lr-tauri-l-2606"])
def test_pallas_fast_precision(model, monkeypatch):
    """Portable Pallas fast precision (FP16 pair-tiled attention + TF32x3 per-atom MLPs)
    matches float64 energy, forces (relative max and RMS), and per-axis strain across S/M/L
    (including 8-head gather)."""
    for var in ("SO3LR_CUDA_PRECISION", "SO3LR_PALLAS_PRECISION", "SO3LR_FLASH_PRECISION"):
        monkeypatch.delenv(var, raising=False)
    atoms = _water((3, 3, 3))
    R = atoms.get_positions()
    e_ref, f_ref, w_ref = _engine(model, atoms, "float64").energy_forces_strain(
        jnp.asarray(R, jnp.float64), diag=True)
    eng = _engine(model, atoms, "float32", keep_attention=True, kernels="pallas", kernel_precision="fast")
    assert eng.cuda_kernels is None and eng.kernel_precision == "fast"
    e, f, w = eng.energy_forces_strain(jnp.asarray(R, jnp.float32), diag=True)
    _check("energy", e, e_ref, 5e-4)
    _check("forces", f, f_ref, 1e-2)
    _check("dE/d(strain) per axis", w, w_ref, 1e-2)
    f_rms = float(np.sqrt(np.mean((np.asarray(f, np.float64) - np.asarray(f_ref, np.float64)) ** 2)))
    assert f_rms <= 5e-3, f"Pallas fast RMS force error {f_rms:.4e} eV/A > 5e-3"


def test_flash_factored_cutoff_stays_positive_near_rc():
    """The factored quintic cutoff in engine._cutoff stays strictly positive for every float32
    distance r < rc (down to 1 ULP below rc), matches float64 in both value and derivative, and
    vanishes identically for r >= rc."""
    for rc_val in (4.5, 5.0, 6.0):
        rc32 = np.float32(rc_val)
        r_ulps = (rc32.view(np.uint32) - np.arange(1, 50001, dtype=np.uint32)).view(np.float32)
        r32 = np.concatenate([r_ulps, np.array([rc32, rc32 + np.float32(0.1)], np.float32)])
        cut32, dcut32 = E._cutoff(jnp.asarray(r32), jnp.asarray(rc32))
        cut64, dcut64 = E._cutoff(jnp.asarray(r32, jnp.float64), jnp.asarray(float(rc32), jnp.float64))
        c32, d32 = np.asarray(cut32), np.asarray(dcut32)
        c64, d64 = np.asarray(cut64), np.asarray(dcut64)
        inside = r32 < rc32
        assert (c32[inside] > 0).all() and (d32[inside] < 0).all()
        assert (c32[~inside] == 0).all() and (d32[~inside] == 0).all()
        assert np.abs(c32 - c64).max() < 1e-6 and np.abs(d32 - d64).max() < 1e-5


@functools.cache
def _cutoff_boundary_ref():
    from ase import Atoms
    rc = check.model_cutoff(None)
    grid = np.array([(20.0 * ix, 20.0 * iy, 20.0 * iz)
                     for ix in range(4) for iy in range(5) for iz in range(2)], np.float64)
    gaps = np.geomspace(0.03, 1e-4, len(grid))
    R = np.zeros((2 * len(gaps), 3), np.float64)
    R[0::2] = grid + 5.0
    R[1::2] = R[0::2]
    R[1::2, 0] += rc - gaps
    atoms = Atoms(numbers=np.tile([8, 1], len(gaps)), positions=R, cell=[80.0, 100.0, 40.0], pbc=True)
    e64, f64 = _engine(None, atoms, "float64").energy_forces(jnp.asarray(R, jnp.float64))
    return atoms, float(e64), np.asarray(f64, np.float64)


@GPU
@pytest.mark.parametrize("kernels", ["pallas", pytest.param("cuda", marks=CUDA)])
def test_flash_cutoff_boundary_forces_match_float64(kernels):
    """Pairs 0.03 A to 1e-4 A inside the short-range cutoff keep non-dropped radial force
    derivatives in float32 on both Pallas and CUDA kernels, matching float64 forces (the force
    tolerance <= 5e-5 eV/A carries the regression check against the old expanded polynomial)."""
    atoms, e64, f64 = _cutoff_boundary_ref()
    e32, f32 = _engine(None, atoms, "float32", kernels=kernels).energy_forces(
        jnp.asarray(atoms.positions, jnp.float32))
    assert abs(float(e32) - e64) / len(atoms) < 5e-6
    assert float(np.abs(np.asarray(f32, np.float64) - f64).max()) <= 5e-5


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_canonical_periodic_wrap_and_grid_agree(dtype):
    """_wrap, cuda._wrap_order, and build_grid wrap strictly into [0, L) and agree on cell indices
    at negative subnormals and -1e-16 / -1e-7."""
    from ase import Atoms
    from so3lr.flash.cuda import _wrap_order

    L = 200.0
    np_dt = np.float64 if dtype == jnp.float64 else np.float32
    sub = np_dt(-5e-324) if dtype == jnp.float64 else np_dt(-1.4e-45)
    tiny = np_dt(-1e-16) if dtype == jnp.float64 else np_dt(-1e-7)
    near_L = np.nextafter(np_dt(L), np_dt(0.0))
    xs = jnp.asarray([sub, tiny, -0.0, 0.0, -tiny, 1.25, near_L, np_dt(L), np_dt(2.0 * L) + tiny, -np_dt(L) + tiny],
                     dtype=dtype)
    zeros = jnp.zeros_like(xs)
    box_d = jnp.asarray([L, L, L], dtype=dtype)

    w = E._wrap(xs, box_d[0])
    assert bool(jnp.all((w >= 0.0) & (w < box_d[0]))), f"wrap out of [0, L): {w}"
    assert float(w[0]) == 0.0 and float(w[1]) == 0.0

    order = jnp.arange(xs.shape[0], dtype=jnp.int32)
    wx_o, _, _ = _wrap_order((xs, zeros, zeros), order, box_d)
    np.testing.assert_array_equal(np.asarray(wx_o), np.asarray(w))

    atoms = Atoms(numbers=[8] * xs.shape[0], positions=np.zeros((xs.shape[0], 3)), cell=[L, L, L], pbc=True)
    eng = _engine("so3lr-tauri-s-2606", atoms, "float32", kernels="pallas")
    eng.box = box_d
    _, _, cell_of = eng.build_grid((xs, zeros, zeros))
    nx = eng.nc[0]
    cx = np.asarray(cell_of) % nx
    expected_cx = np.clip(np.floor(np.asarray(w) * (np_dt(nx) / np_dt(L))).astype(np.int32), 0, nx - 1)
    np.testing.assert_array_equal(cx, expected_cx)
    assert cx[0] == 0 and cx[1] == 0 and cx[2] == 0 and cx[3] == 0
    assert cx[6] == nx - 1


@pytest.mark.parametrize("n", [1, 2, 3, 4, 32, 64])
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_pme_lag4_triton_boundary_wrap(n, dtype):
    """_pme_lag4_triton places 100% weight at node 0 for tiny negative u and matches _lagrange4."""
    from so3lr.flash.pallas_pair import _pme_lag4_triton

    np_dt = np.float64 if dtype == jnp.float64 else np.float32
    tiny = np_dt(-1e-16) if dtype == jnp.float64 else np_dt(-1e-7)
    sub = np_dt(-5e-324) if dtype == jnp.float64 else np_dt(-1.4e-45)
    u = jnp.asarray([sub, tiny, -0.0, 0.0, -tiny, 0.37, n - 0.25, float(n) + tiny, float(n), 2.5 * n + 0.13],
                    dtype=dtype)

    idx_t, w_t, dw_t = _pme_lag4_triton(u, n)
    idx_arr = np.stack([np.asarray(v) for v in idx_t], axis=0)
    w_arr = np.stack([np.asarray(v) for v in w_t], axis=0)
    dw_arr = np.stack([np.asarray(v) for v in dw_t], axis=0)

    assert np.all((idx_arr >= 0) & (idx_arr < n))
    np.testing.assert_allclose(w_arr.sum(axis=0), 1.0, atol=1e-6)
    np.testing.assert_allclose(dw_arr.sum(axis=0), 0.0, atol=1e-5)

    for col in (0, 1, 2, 3, 7, 8):
        node_weights = np.zeros(n, dtype=np.float64)
        for k in range(4):
            node_weights[idx_arr[k, col]] += w_arr[k, col]
        assert abs(node_weights[0] - 1.0) < 1e-6, f"n={n} dtype={dtype} col={col}: {node_weights}"

    if n >= 4:
        grid = np.sin(2.0 * np.pi * np.arange(n) / n)
        idx_r, w_r, _ = E._lagrange4(u, n, jnp.float32)
        val_t = sum(w_arr[k] * grid[idx_arr[k]] for k in range(4))
        val_r = sum(np.asarray(w_r[k]) * grid[np.asarray(idx_r[k])] for k in range(4))
        np.testing.assert_allclose(val_t, val_r, atol=1e-5)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 32, 64])
@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_pme_bspline4_triton_boundary_wrap(n, dtype):
    """_pme_bspline4_triton keeps indices in [0, n), sums weights to 1 and d/du to 0, wraps
    seamlessly across 0 and n, and matches engine._bspline4."""
    from so3lr.flash.pallas_pair import _pme_bspline4_triton

    np_dt = np.float64 if dtype == jnp.float64 else np.float32
    tiny = np_dt(-1e-16) if dtype == jnp.float64 else np_dt(-1e-7)
    sub = np_dt(-5e-324) if dtype == jnp.float64 else np_dt(-1.4e-45)
    u = jnp.asarray([sub, tiny, -0.0, 0.0, -tiny, 0.5, n - 0.5, n - 0.25, float(n) + tiny, float(n), 2.5 * n + 0.13],
                    dtype=dtype)

    idx_t, w_t, dw_t = _pme_bspline4_triton(u, n)
    idx_arr = np.stack([np.asarray(v) for v in idx_t], axis=0)
    w_arr = np.stack([np.asarray(v) for v in w_t], axis=0)
    dw_arr = np.stack([np.asarray(v) for v in dw_t], axis=0)

    assert np.all((idx_arr >= 0) & (idx_arr < n))
    np.testing.assert_allclose(w_arr.sum(axis=0), 1.0, atol=1e-6)
    np.testing.assert_allclose(dw_arr.sum(axis=0), 0.0, atol=1e-5)

    # Periodic continuity around u = 0 / u = n (all columns 0, 1, 2, 3, 4, 8, 9 map to u ~ 0 mod n)
    ref_w = np.zeros(n, dtype=np.float64)
    for k in range(4):
        ref_w[idx_arr[k, 3]] += w_arr[k, 3]
    for col in (0, 1, 2, 4, 8, 9):
        cur_w = np.zeros(n, dtype=np.float64)
        for k in range(4):
            cur_w[idx_arr[k, col]] += w_arr[k, col]
        np.testing.assert_allclose(cur_w, ref_w, atol=1e-6)

    if n >= 4:
        grid = np.sin(2.0 * np.pi * np.arange(n) / n)
        idx_r, w_r, dw_r = E._bspline4(u, n, jnp.float32)
        val_t = sum(w_arr[k] * grid[idx_arr[k]] for k in range(4))
        val_r = sum(np.asarray(w_r[k]) * grid[np.asarray(idx_r[k])] for k in range(4))
        dval_t = sum(dw_arr[k] * grid[idx_arr[k]] for k in range(4))
        dval_r = sum(np.asarray(dw_r[k]) * grid[np.asarray(idx_r[k])] for k in range(4))
        np.testing.assert_allclose(val_t, val_r, atol=1e-5)
        np.testing.assert_allclose(dval_t, dval_r, atol=1e-5)


def test_switch_finite_at_boundaries():
    """engine._switch produces finite values and analytic derivatives near on/off."""
    for dt in (jnp.float32, jnp.float64):
        np_dt = np.float32 if dt == jnp.float32 else np.float64
        on, off = np_dt(0.0), np_dt(1.5)
        xs = jnp.asarray([0.0, 1e-30, 1e-20, 1e-10, 0.5, 1.0, np.nextafter(off, np_dt(0.0)), off, 2.0], dtype=dt)
        f, df = E._switch(xs, on, off)
        assert bool(jnp.all(jnp.isfinite(f))) and bool(jnp.all(jnp.isfinite(df)))
        assert float(f[0]) == 1.0 and float(df[0]) == 0.0
        assert float(f[2]) == 1.0 and float(df[2]) == 0.0
        assert float(f[-2]) == 0.0 and float(df[-2]) == 0.0
        interior = jnp.asarray([0.5, 1.0], dtype=dt)
        g_int = jax.vmap(jax.grad(lambda x: E._switch(x, on, off)[0]))(interior)
        np.testing.assert_allclose(np.asarray(df[4:6]), np.asarray(g_int), rtol=1e-5, atol=1e-5)

        rc = np_dt(58.35)
        on2 = np_dt(0.45) * rc
        x2 = jnp.asarray([on2, np.nextafter(on2, rc), np.nextafter(rc, np_dt(0.0)), rc], dtype=dt)
        f2, df2 = E._switch(x2, on2, rc)
        assert bool(jnp.all(jnp.isfinite(f2))) and bool(jnp.all(jnp.isfinite(df2)))


def test_invalid_boxes_rejected():
    """box_problem, _periodic_problem, FlashSO3LR, and So3lrEngine reject negative, zero, and
    non-finite boxes (including off-diagonal NaNs)."""
    import math
    from ase import Atoms
    from so3lr.engine import So3lrEngine
    from so3lr.flash.loader import load_params

    params, statics = load_params("so3lr-tauri-s-2606", precision="float32", lr_cutoff=12.0)
    z = np.array([8, 1, 1], dtype=np.int32)
    bad_sides = [
        [-20.0, 20.0, 20.0],
        [0.0, 20.0, 20.0],
        [math.nan, 20.0, 20.0],
        [math.inf, 20.0, 20.0],
        [-math.inf, 20.0, 20.0],
    ]
    for bad_L in bad_sides:
        assert check.box_problem(bad_L, 4.5, 12.0, images=True) is not None
        assert check.box_problem(bad_L, 4.5, 12.0, images=False) is not None
        with pytest.raises(ValueError):
            E.FlashSO3LR(params, statics, z, np.diag(bad_L), kernels="pallas")

    offdiag_nan = np.diag([30.0, 30.0, 30.0])
    offdiag_nan[0, 1] = np.nan
    atoms_nan = Atoms(numbers=z, positions=np.zeros((3, 3)), cell=offdiag_nan, pbc=True)
    assert check._periodic_problem(atoms_nan) is not None
    with pytest.raises(ValueError, match="non-finite"):
        E.FlashSO3LR(params, statics, z, offdiag_nan, kernels="pallas")

    eng = So3lrEngine(z, engine="standard")
    for bad_box in (np.diag([np.nan, 30.0, 30.0]), offdiag_nan):
        with pytest.raises(ValueError, match="non-finite"):
            eng(np.zeros((3, 3)), box=bad_box)
    assert not eng._minimum_image_works(np.diag([-30.0, 30.0, 30.0]))
    assert not eng._minimum_image_works(np.diag([0.0, 30.0, 30.0]))
    assert eng._minimum_image_works(np.diag([30.0, 30.0, 30.0]))


def test_set_box_toggles_pallas_pair():
    """set_box disables _pallas_pair when shrinking into images=True and re-enables it when the
    box grows back to images=False."""
    from ase import Atoms
    from so3lr.flash.pallas_pair import PallasPair

    atoms = Atoms(numbers=[8, 1, 1, 8, 1, 1], positions=np.zeros((6, 3)), cell=[30.0, 30.0, 30.0], pbc=True)
    eng = _engine("so3lr-tauri-s-2606", atoms, "float32", keep_attention=True, kernels="pallas")
    assert eng.images is False and isinstance(eng._pallas_pair, PallasPair)

    eng.set_box([8.0, 8.0, 8.0])
    assert eng.images is True and eng._pallas_pair is None

    eng.set_box([30.0, 30.0, 30.0])
    assert eng.images is False and isinstance(eng._pallas_pair, PallasPair)


@pytest.mark.parametrize("n,nl,tile,r0", [
    (20, 10, 4, 0),
    (20, 10, 4, 10),
    (19, 10, 4, 0),
    (19, 10, 4, 9),
])
def test_multigpu_map_rows_and_heads_vjp_cache(n, nl, tile, r0):
    """_map_rows indexes local (nl, ...) and global (n, ...) arrays consistently on P > 1, and
    CudaKernels.head_backward hits the cached VJP for both local and global x."""
    from so3lr.flash.cuda import CudaKernels

    fake_cls = type("_FakeMultiGpuEng", (E.FlashSO3LR,), {"_r0": property(lambda self: jnp.int32(r0))})
    eng = object.__new__(fake_cls)
    eng.P, eng.n, eng.nl, eng.tile, eng.disp = 2, n, nl, tile, True

    x_local = jnp.arange(r0, r0 + nl, dtype=jnp.float32)[:, None] * jnp.ones((1, 8), jnp.float32)
    x_global = jnp.arange(n, dtype=jnp.float32)[:, None] * jnp.ones((1, 8), jnp.float32)
    g_global = jnp.arange(n, dtype=jnp.float32) + 100.0
    w_local = jnp.full((nl,), 2.0, jnp.float32)

    assert eng._mine(x_local) is x_local
    np.testing.assert_allclose(eng._mine(g_global), g_global[r0:r0 + nl])

    (out,) = eng._map_rows(
        lambda start, x_t, g_t, w_t: (x_t * 10.0 + g_t[:, None] + w_t[:, None],),
        [x_local, g_global, w_local], [x_local],
    )
    assert out.shape == (nl, 8)
    np.testing.assert_allclose(out, x_local * 10.0 + g_global[r0:r0 + nl, None] + w_local[:, None], rtol=0, atol=0)

    ck = object.__new__(CudaKernels)
    ck.eng, ck._heads_prec, ck._heads_vjp, ck._heads_vjp_hits = eng, "highest", None, 0
    ck._orig_heads = lambda xx, zz: (xx.sum(-1) * zz.astype(jnp.float32), xx[:, 0] * 2.0, xx[:, 1] * 3.0, xx[:, 2] * 4.0)
    ck._orig_head_backward = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("expected VJP cache hit"))

    z_global = jnp.arange(1, n + 1, dtype=jnp.int32)
    z_local = eng._mine(z_global)
    g_raw = jnp.arange(n, dtype=jnp.float32)
    ga0 = jnp.arange(n, dtype=jnp.float32) * 0.5
    gc6 = jnp.arange(n, dtype=jnp.float32) * 0.25
    w_e = jnp.linspace(1.0, 2.0, n, dtype=jnp.float32)
    expected = (w_e[r0:r0 + nl] * z_local.astype(jnp.float32))[:, None] * jnp.ones((1, 8), jnp.float32)
    expected = expected.at[:, 0].add(2.0 * g_raw[r0:r0 + nl])
    expected = expected.at[:, 1].add(3.0 * ga0[r0:r0 + nl])
    expected = expected.at[:, 2].add(4.0 * gc6[r0:r0 + nl])

    for i, x_arg in enumerate((x_local, x_global), start=1):
        ck.heads(x_arg, z_global)
        assert ck._heads_vjp is not None and ck._heads_vjp[0] is x_arg
        gx = ck.head_backward(x_arg, g_raw, ga0, gc6, w_e=w_e)
        assert ck._heads_vjp_hits == i and gx.shape == (nl, 8)
        np.testing.assert_allclose(gx, expected, rtol=1e-5, atol=1e-5)


@CUDA
def test_cuda_boundary_wrap_large_box():
    """CUDA energy and forces are continuous across x = +1e-16, -1e-16, and -5e-324 in a 200 A box
    (ncells > 65536)."""
    from so3lr.flash.loader import load_params

    params, statics = load_params("so3lr-tauri-s-2606", precision="float32", lr_cutoff=12.0)
    z = np.array([8, 1, 1, 8, 1, 1], dtype=np.int32)
    box = np.diag([200.0, 200.0, 200.0])
    R0 = np.array([
        [0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0],
        [2.9, 0.0, 0.0], [3.657, 0.586, 0.0], [2.143, 0.586, 0.0],
    ], dtype=np.float64)
    eng = E.FlashSO3LR(params, statics, z, box, keep_attention=True, kernels="cuda")

    R_pos = R0.copy()
    R_pos[0, 0] = 1e-16
    e_pos, f_pos = eng.energy_forces(jnp.asarray(R_pos, jnp.float64))
    for x_neg in (-1e-16, -5e-324):
        R_neg = R0.copy()
        R_neg[0, 0] = x_neg
        e_neg, f_neg = eng.energy_forces(jnp.asarray(R_neg, jnp.float64))
        assert abs(float(e_neg) - float(e_pos)) < 1e-4
        assert float(np.max(np.abs(np.asarray(f_neg) - np.asarray(f_pos)))) < 1e-4


@GPU
def test_gpu_set_box_toggles_pallas_pair():
    """On GPU, shrinking a Pallas engine into images=True disables _pallas_pair and growing back
    re-enables it with matching energy and forces."""
    from so3lr.flash.loader import load_params
    from so3lr.flash.pallas_pair import PallasPair

    params, statics = load_params("so3lr-tauri-s-2606", precision="float32", lr_cutoff=12.0)
    z = np.array([8, 1, 1, 8, 1, 1], dtype=np.int32)
    R = jnp.asarray([
        [1.0, 1.0, 1.0], [1.757, 1.586, 1.0], [0.243, 1.586, 1.0],
        [4.0, 1.0, 1.0], [4.757, 1.586, 1.0], [3.243, 1.586, 1.0],
    ], jnp.float64)
    eng = E.FlashSO3LR(params, statics, z, np.diag([30.0, 30.0, 30.0]), keep_attention=True, kernels="pallas")
    e0, f0 = eng.energy_forces(R)
    assert isinstance(eng._pallas_pair, PallasPair)

    eng.set_box([8.0, 8.0, 8.0])
    assert eng.images is True and eng._pallas_pair is None
    e_sm, f_sm = eng.energy_forces(R)
    assert np.isfinite(float(e_sm)) and np.all(np.isfinite(np.asarray(f_sm)))

    eng.set_box([30.0, 30.0, 30.0])
    assert eng.images is False and isinstance(eng._pallas_pair, PallasPair)
    e1, f1 = eng.energy_forces(R)
    _check("energy after growing box back", e1, e0, 1e-5)
    _check("forces after growing box back", f1, f0, 1e-4)


@CUDA
def test_cuda_switching_boundary_and_long_range_dispersion():
    """CUDA switching stays finite and accurate near rc_lr (nextafter(rc_lr, 0)) and long-distance
    dispersion at r >= 299 A avoids float32 batch-reciprocal overflow."""
    from so3lr.flash.loader import load_params

    params, statics = load_params("so3lr-tauri-s-2606", precision="float32", lr_cutoff=58.35)
    z = np.array([8, 1, 1, 8, 1, 1], dtype=np.int32)
    r_edge = float(np.nextafter(np.float32(58.35), np.float32(0.0)))
    R = jnp.asarray([
        [0.0, 0.0, 0.0], [0.757, 0.586, 0.0], [-0.757, 0.586, 0.0],
        [r_edge, 0.0, 0.0], [r_edge + 0.757, 0.586, 0.0], [r_edge - 0.757, 0.586, 0.0],
    ], jnp.float64)
    box = np.diag([150.0, 150.0, 150.0])
    e, f = E.FlashSO3LR(params, statics, z, box, keep_attention=True, kernels="cuda").energy_forces(R)
    assert np.isfinite(float(e)) and np.all(np.isfinite(np.asarray(f)))
    params64, statics64 = load_params("so3lr-tauri-s-2606", precision="float64", lr_cutoff=58.35)
    e_ref, f_ref = E.FlashSO3LR(params64, statics64, z, box, kernels="pallas").energy_forces(R)
    _check("switching boundary energy", e, e_ref, 5e-4)
    _check("switching boundary forces", f, f_ref, 1e-3)

    params_d, statics_d = load_params("so3lr-tauri-s-2606", precision="float32", lr_cutoff=400.0)
    statics_d = dict(statics_d, electrostatic_energy_scale=0.0)
    zc = np.array([6, 6], dtype=np.int32)
    Rc = jnp.asarray([[0.0, 0.0, 0.0], [305.0, 0.0, 0.0]], jnp.float64)
    box_c = np.diag([900.0, 900.0, 900.0])
    _, fc = E.FlashSO3LR(params_d, statics_d, zc, box_c, keep_attention=True, kernels="cuda").energy_forces(Rc)
    _, fp = E.FlashSO3LR(params_d, statics_d, zc, box_c, keep_attention=True, kernels="pallas").energy_forces(Rc)
    assert float(fc[0, 0]) != 0.0
    np.testing.assert_allclose(np.asarray(fc[0, 0]), np.asarray(fp[0, 0]), rtol=1e-2)


@GPU
def test_pallas_lr_newton_symmetric_per_atom_energy():
    """The fallback Newton LR Pallas kernel splits each pair's electrostatic and dispersion energy
    symmetrically (0.5 each) between both atoms, matching the float64 reference kernel."""
    from so3lr.flash import pallas_pair
    from so3lr.flash.loader import load_params

    params32, statics32 = load_params("so3lr-tauri-s-2606", precision="float32", lr_cutoff=12.0)
    params64, statics64 = load_params("so3lr-tauri-s-2606", precision="float64", lr_cutoff=12.0)
    z = np.array([6, 6], dtype=np.int32)
    box = np.diag([300.0, 300.0, 300.0])  # 66^3 = 287496 cells > 262144 -> _lr_newton_kernel
    R = jnp.asarray([[0.0, 0.0, 0.0], [6.0, 0.0, 0.0]], jnp.float64)
    eng32 = E.FlashSO3LR(params32, statics32, z, box, keep_attention=True, kernels="pallas")
    eng64 = E.FlashSO3LR(params64, statics64, z, box, kernels="pallas")
    assert eng32.nc[0] * eng32.nc[1] * eng32.nc[2] > 262144

    pos3_32 = eng32._pos3(R)
    grid32 = eng32.build_grid(pos3_32)
    q32 = jnp.asarray([0.5, -0.5], jnp.float32)
    ones32 = jnp.ones((2,), jnp.float32)
    e_out, *_ = pallas_pair.lr_newton(
        eng32, pos3_32, grid32, q32, ones32, ones32, jnp.zeros((2,), jnp.float32), eng32._fw_zeros()
    )
    pos3_64 = eng64._pos3(R)
    grid64 = eng64.build_grid(pos3_64)
    q64 = jnp.asarray([0.5, -0.5], jnp.float64)
    ones64 = jnp.ones((2,), jnp.float64)
    e_ref, *_ = eng64._long_range(
        pos3_64, grid64, q64, ones64, ones64, jnp.zeros((2,), jnp.float64), eng64._fw_zeros()
    )
    e_out_np = np.asarray(e_out, np.float64)
    e_ref_np = np.asarray(e_ref, np.float64)
    assert e_out_np[0] != 0.0 and e_out_np[1] != 0.0
    np.testing.assert_allclose(e_out_np[0], e_out_np[1], rtol=1e-6)
    np.testing.assert_allclose(e_out_np, e_ref_np, rtol=1e-4)


@pytest.mark.parametrize("sort_atoms", [False, True])
def test_run_jitted_pe_cycle_parity_and_overflow_fallback(sort_atoms):
    """_run_jitted_pe matches k single-step integrations (state and carried potential energy)
    with and without once-per-cycle Morton sorting, and recovers identically on overflow."""
    import jax_md
    from so3lr.flash import md as flash_md

    n = 12
    box = jnp.asarray([10.0, 10.0, 10.0], jnp.float64)
    rng = np.random.default_rng(7)
    R0 = jnp.asarray(rng.uniform(0.5, 9.5, (n, 3)), jnp.float64)
    V0 = jnp.asarray(rng.normal(0.0, 0.05, (n, 3)), jnp.float64)
    masses = jnp.full((n,), 12.0, jnp.float64)
    R_eq = R0 + jnp.asarray(rng.normal(0.0, 0.1, (n, 3)), jnp.float64)
    seen_perms = []

    class _HarmonicEng:
        P, K, maxh, vacuum = 1, 16, 16, False
        _rot = None                      # an orthorhombic box

        def __init__(self, sort_flag, overflow_once=False):
            self.box = box
            self.sort_atoms = sort_flag
            self.loops = {}
            self.overflow_once = overflow_once

        def _ef(self, R):
            d = R - R_eq
            return 0.5 * jnp.sum(d * d), -d

        def _energy_forces(self, R, L=None, perm=None):
            seen_perms.append(perm)
            if perm is not None:
                # Verify round-trip through perm/unperm gives exact same energy and forces
                Rp = R[perm]
                ep, fp = 0.5 * jnp.sum((Rp - R_eq[perm]) ** 2), -(Rp - R_eq[perm])
                f = jnp.empty_like(fp).at[perm].set(fp)
                e = ep
            else:
                e, f = self._ef(R)
            over = jnp.asarray(1 if self.overflow_once else 0, jnp.int32)
            return e, f, over, jnp.zeros((3,), R.dtype)

        def energy_forces(self, R):
            self.overflow_once = False
            self.loops = {}
            return self._ef(R)

    _, shift = jax_md.space.free()
    dt = jnp.float64(0.02)

    def make_pair(eng):
        init_fn, apply_fn = jax_md.simulate.nve(lambda R, F=None, **kw: F, shift, dt)

        def make_step_pe():
            def step_pe(st, perm):
                R1 = apply_fn(st, F=jnp.zeros_like(st.position)).position
                e1, F1, over, _ = eng._energy_forces(R1, perm=perm)
                ok = (over == 0)
                return apply_fn(st, F=jnp.where(ok, F1, jnp.nan)), jnp.where(ok, e1, jnp.nan)
            return step_pe

        def fallback(st):
            R1 = apply_fn(st, F=jnp.zeros_like(st.position)).position
            e, F = eng.energy_forces(R1)
            return apply_fn(st, F=F), e, True

        return init_fn, apply_fn, make_step_pe, fallback

    eng_ref = _HarmonicEng(False)
    init_fn, apply_fn, _, fallback = make_pair(eng_ref)
    _, F0 = eng_ref._ef(R0)
    st0 = init_fn(jax.random.PRNGKey(0), R0, kT=jnp.float64(0.01), mass=masses, F=F0)
    st0 = st0.set(momentum=masses[:, None] * V0)

    k = 5
    st_ref, pe_ref = st0, jnp.float64(0.0)
    for _ in range(k):
        st_ref, pe_ref, _ = fallback(st_ref)

    for overflow_once in (False, True):
        seen_perms.clear()
        eng = _HarmonicEng(sort_atoms, overflow_once=overflow_once)
        _, _, make_step_pe, fb = make_pair(eng)
        st_out, pe_out = flash_md._run_jitted_pe(eng, make_step_pe, st0, k, fb)
        np.testing.assert_allclose(np.asarray(st_out.position), np.asarray(st_ref.position), rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.asarray(st_out.momentum), np.asarray(st_ref.momentum), rtol=0, atol=1e-12)
        np.testing.assert_allclose(float(pe_out), float(pe_ref), rtol=0, atol=1e-12)
        if sort_atoms:
            assert seen_perms and seen_perms[0] is not None and seen_perms[0].shape == (n,)
        else:
            assert seen_perms == [None]


def test_equilibrated_float64_charge_neutrality():
    """_equilibrated sums float32 raw charges in float64 when x64 is enabled, preserving
    neutrality when large opposite-sign charges cancel."""
    atoms = _water((1, 1, 1))
    eng = _engine("so3lr-tauri-s-2606", atoms, "float32", kernels="pallas")
    raw_q = np.full(eng.n, 1e-4, dtype=np.float32)
    raw_q[0] = np.float32(1e6)
    raw_q[-1] = np.float32(-1e6)
    raw_q_j = jnp.asarray(raw_q, jnp.float32)
    true_sum = float(raw_q.astype(np.float64).sum())

    q_eq = eng._equilibrated(raw_q_j)
    assert q_eq.dtype == jnp.float32
    expected_shift = (eng.total_charge - true_sum) / eng.n
    np.testing.assert_allclose(float(q_eq[2] - raw_q_j[2]), expected_shift, rtol=1e-5, atol=0)
    residual_f64 = abs(float(np.asarray(q_eq, np.float64).sum()) - eng.total_charge)
    # Naive float32 sum loses the O(1e-2) tail against +/-1e6 cancellation:
    naive_sum = float(raw_q_j.sum())
    naive_q = raw_q_j + np.float32((eng.total_charge - naive_sum) / eng.n)
    residual_f32 = abs(float(np.asarray(naive_q, np.float64).sum()) - eng.total_charge)
    assert residual_f64 < 5e-4
    assert residual_f64 < residual_f32 * 0.05


def test_qkv_fusion_layer0_subsampling_smem_and_batched_gather_rows(monkeypatch):
    """Fused _W_qkv matches unfused _project (and falls back when non-uniform), Layer0Tables
    subsamples float32 once while keeping float64 full, bwd_smem accounts for GFV_STR padding,
    should_use_pair budgets gfv buffers, and _gather_rows packs same-dtype tuples cleanly."""
    from so3lr.flash import layer0, pallas_pair
    from so3lr.flash.cuda import build

    atoms = _water((1, 1, 1))
    eng32 = _engine("so3lr-tauri-s-2606", atoms, "float32", keep_attention=True, kernels="pallas")
    eng64 = _engine("so3lr-tauri-s-2606", atoms, "float64", kernels="pallas")

    # 1. Fused _W_qkv matches unfused fallback (highest matmul precision avoids GPU TF32 rounding)
    assert eng32._W_qkv is not None and len(eng32._W_qkv) == eng32.statics["num_layers"]
    x_in = eng32._x_in(0, None, eng32.elem)
    with jax.default_matmul_precision("highest"):
        fused_out = eng32._project(0, x_in)
        saved_w = eng32._W_qkv
        eng32._W_qkv = None
        try:
            unfused_out = eng32._project(0, x_in)
        finally:
            eng32._W_qkv = saved_w
    for a, b in zip(fused_out, unfused_out):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-3)
    # layout=False (used by CpuSO3LR) also initializes _W_qkv cleanly so _project works
    eng_nolayout = _engine("so3lr-tauri-s-2606", atoms, "float32", layout=False)
    assert eng_nolayout._W_qkv is not None
    with jax.default_matmul_precision("highest"):
        nl_out = eng_nolayout._project(0, x_in)
    for a, b in zip(nl_out, fused_out):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-4, atol=1e-3)

    # 2. Layer0Tables subsamples once in float32 (TABLE_SUB=8) and keeps full resolution in float64
    assert eng32._l0.sub == layer0.TABLE_SUB == 8
    assert eng32._l0.nodes == (eng32.table_grid.size - 1) // 8 + 1 == 513
    np.testing.assert_allclose(float(eng32._l0.scal[1]), float(eng32.scal[1]) * 8.0, rtol=1e-6)
    assert eng64._l0.sub == 1 and eng64._l0.nodes == eng64.table_grid.size == 4097

    # 3. bwd_smem uses compact SC_STR=6 and exact GFVS alignment; bwd_fast_smem fits split < unsplit
    for var in (M_VARIANT, L_VARIANT):
        _, nh, m, sh, _, r = var
        gfvs = ((m + 6 + 31) // 32) * 32
        expected = (4 * 2 * (32 * nh * (r + 4) + sh * (32 * nh + 4))
                    + 2 * 32 * (4 * 2 * (sh + r + 12) + 32 * nh + 48)
                    + ((4 * 32 * (2 * nh * nh + 4 * nh + 6 * nh + gfvs) + 15) // 16) * 16
                    + 4 * 2 * (nh + 1) * sh)
        assert build.bwd_smem(var, 32, 2, False) == expected
        assert build.bwd_fast_smem(var, 32, 2, True, v4=False) < build.bwd_fast_smem(var, 32, 2, False, v4=False)
        assert build.bwd_fast_smem(var, 32, 2, False, v4=True) > 0

    # 4. should_use_pair budget includes gfv_ev + gfv_f (use >= 2*rc_lr box so images=False)
    eng32.set_box([30.0, 30.0, 30.0])
    assert eng32.images is False
    n_att = eng32.statics["num_layers"] - 1
    pmax = max(1, eng32.n * eng32.K // 2)
    need = pmax * (n_att * (2 * eng32.F + 4 * eng32.nh) + eng32.MP + 16) * 4
    assert pallas_pair.should_use_pair(eng32, avail=int(need / 0.35) + 4096) is True
    assert pallas_pair.should_use_pair(eng32, avail=int(need / 0.35) - 4096) is False

    # 5. _gather_rows batches same-dtype 1D/2D arrays into a single all_gather and preserves values
    for n_rows, nl in ((10, 5), (9, 5)):
        gather_calls = []

        def fake_all_gather(x, axis_name, axis=0, tiled=True):
            gather_calls.append(x.shape)
            return jnp.concatenate([x, x + 100], axis=0)

        monkeypatch.setattr(E.lax, "all_gather", fake_all_gather)
        eng_g = object.__new__(E.FlashSO3LR)
        eng_g.P, eng_g.n, eng_g.nl = 2, n_rows, nl
        a = jnp.arange(nl, dtype=jnp.float32)
        b = jnp.arange(nl * 3, dtype=jnp.float32).reshape(nl, 3)
        c = jnp.arange(nl, dtype=jnp.float32) * 2.0
        ga, gb, gc = eng_g._gather_rows(a, b, c)
        assert len(gather_calls) == 1 and gather_calls[0] == (nl, 5)
        assert ga.shape == (n_rows,) and gb.shape == (n_rows, 3) and gc.shape == (n_rows,)
        extra = 2 * nl - n_rows
        np.testing.assert_array_equal(np.asarray(ga), np.concatenate([np.asarray(a), np.asarray(a + 100)[extra:]]))
        np.testing.assert_array_equal(np.asarray(gb), np.concatenate([np.asarray(b), np.asarray(b + 100)[extra:]]))
        np.testing.assert_array_equal(np.asarray(gc), np.concatenate([np.asarray(c), np.asarray(c + 100)[extra:]]))
        # Mixed dtypes fall back cleanly without packing
        gather_calls.clear()
        gd, ge = eng_g._gather_rows(a, b.astype(jnp.float64))
        assert len(gather_calls) == 2 and gd.dtype == jnp.float32 and ge.dtype == jnp.float64


@GPU
@pytest.mark.parametrize("pme", [False, True], ids=["cutoff", "pme"])
def test_pallas_perf_kernels_parity_and_determinism(pme):
    """Pallas pair-tiled engine (PAIR_SUB=64, BT=16 direct-virial LR, TABLE_SUB=8 layer-0
    tables with coalesced 2D gdev load, bounded rev-pidx scan, and atomic-free deterministic
    gfv backward) matches float64 reference and runs deterministically in attention_backward."""
    atoms = _water((3, 3, 3))
    R = atoms.get_positions()
    kw = dict(pme_electrostatics=(2.0, 1.55)) if pme else {}
    e_ref, f_ref, w_ref = _engine("so3lr-tauri-m-2606", atoms, "float64", **kw).energy_forces_strain(
        jnp.asarray(R, jnp.float64), diag=True)
    eng = _engine("so3lr-tauri-m-2606", atoms, "float32", keep_attention=True, kernels="pallas", **kw)
    assert eng._pallas_pair is not None and eng._l0 is not None and eng._l0.sub == 8
    R32 = jnp.asarray(R, jnp.float32)
    e, f, w = eng.energy_forces_strain(R32, diag=True)
    _check("pallas energy", e, e_ref, 1e-5)
    _check("pallas forces", f, f_ref, 2e-4)
    _check("pallas dE/d(strain)", w, w_ref, 2e-4)

    # Layer-0 subsampled float32 tables closely match layer0_tables=False
    eng_nol0 = _engine("so3lr-tauri-m-2606", atoms, "float32", keep_attention=True, kernels="pallas",
                       layer0_tables=False, **kw)
    e2, f2, w2 = eng_nol0.energy_forces_strain(R32, diag=True)
    _check("l0 vs attention energy", e, e2, 1e-5)
    _check("l0 vs attention forces", f, f2, 2e-4)

    # Atomic-free attention_backward produces bit-identical g_ev and force/virial sums across calls
    if not pme:
        pos3 = eng._pos3(R32)
        nb = eng.build(pos3)
        pp = eng._pallas_pair.prep(pos3, nb[3], nb[4])
        x0, ev0 = eng._layer_forward(0, None, jnp.zeros((eng.n, eng.M), jnp.float32), pos3, nb[3], nb[4])[:2]
        x1, ev1, wst = eng._pallas_pair.attend(1, x0, ev0, pos3, nb[3], nb[4], pp)
        gdx, gdev = jnp.ones_like(x1), jnp.ones_like(ev1)
        out_a = eng._pallas_pair.attention_backward(
            1, x0, ev0, pos3, nb[3], nb[4], gdx, gdev, jnp.zeros_like(ev0), eng._fw_zeros(), pp, wst)
        out_b = eng._pallas_pair.attention_backward(
            1, x0, ev0, pos3, nb[3], nb[4], gdx, gdev, jnp.zeros_like(ev0), eng._fw_zeros(), pp, wst)
        for a, b in zip(out_a, out_b):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@CUDA
@pytest.mark.parametrize("prec", ["strict", "fast"])
def test_cuda_perf_kernels_parity_and_shared_tables(prec):
    """CUDA kernels with GFV_STR/PF_STR padding, 4-way post ev norm/store, fused lr3_pack_atoms/
    lr3_scatter, branchless PME stencil wrap, and idle-CTA early exit share layer-0 and QKV
    tables with FlashSO3LR and match float64 reference on both regular and small-N boxes."""
    atoms = _water((3, 3, 3))
    R = atoms.get_positions()
    kw = dict(pme_electrostatics=(2.0, 1.55))
    e_ref, f_ref, w_ref = _engine("so3lr-tauri-m-2606", atoms, "float64", **kw).energy_forces_strain(
        jnp.asarray(R, jnp.float64), diag=True)
    eng = _engine("so3lr-tauri-m-2606", atoms, "float32", keep_attention=True, kernels="cuda",
                  kernel_precision=prec, **kw)
    assert eng.cuda_kernels is not None
    assert eng.cuda_kernels.l0_tab is eng._l0.tab
    assert eng.cuda_kernels._W_qkv is eng._W_qkv
    e, f, w = eng.energy_forces_strain(jnp.asarray(R, jnp.float32), diag=True)
    etol, ftol = (1e-6, 1e-4) if prec == "strict" else (5e-4, 2e-2)
    _check(f"cuda {prec} energy", e, e_ref, etol)
    _check(f"cuda {prec} forces", f, f_ref, ftol)
    _check(f"cuda {prec} dE/d(strain)", w, w_ref, ftol)

    # Small-N box exercises idle-CTA early exit in att_pair_v3 / bwd7_v3 / bwd7_v4
    small = _water((1, 1, 1))
    Rs = small.get_positions()
    es_ref, fs_ref = _engine("so3lr-tauri-m-2606", small, "float64").energy_forces(jnp.asarray(Rs, jnp.float64))
    es, fs = _engine("so3lr-tauri-m-2606", small, "float32", keep_attention=True, kernels="cuda",
                     kernel_precision=prec).energy_forces(jnp.asarray(Rs, jnp.float32))
    _check(f"cuda small-N {prec} energy", es, es_ref, etol)
    _check(f"cuda small-N {prec} forces", fs, fs_ref, ftol)


def _harmonic_flash_engine(R_eq, force_offset=0.0):
    """Minimal CPU fake Flash engine with a smooth harmonic potential for MD unit tests."""
    R_eq = jnp.asarray(R_eq, dtype=jnp.float64)

    class _FakeEngine:
        device_mesh = None
        vacuum = True
        K = 8
        maxh = 8
        L = np.array([20.0, 20.0, 20.0])
        reach = 12.0
        kernel_precision = "strict"
        cuda_kernels = None

        def __init__(self):
            self.loops = {}

        def _energy_forces(self, R, L=None, perm=None):
            d = R - R_eq
            e = 0.5 * jnp.sum(d ** 2)
            F = -(d + force_offset)
            return e, F, jnp.int32(0), jnp.zeros(3, dtype=R.dtype)

        def energy_forces(self, R):
            e, F, _, _ = self._energy_forces(R)
            return e, F

        def energy_forces_strain(self, R, diag=False):
            e, F, _, w = self._energy_forces(R)
            return e, F, w if diag else w.sum()

        energy_forces_staged = energy_forces
        energy_forces_strain_staged = energy_forces_strain

    return _FakeEngine()


def test_flash_md_fixed_atoms_thermostat_dof_and_step0_temp(tmp_path, monkeypatch, x64):
    """perform_md_flash with fixed_atom_indices sets thermostat DOF = 3*n_mobile,
    zeros frozen forces inside the integrator, and reports mobile temperature from step 0."""
    from ase import Atoms
    from ase.io import write
    from jax_md import units
    import so3lr.flash.md as flash_md

    atoms = Atoms(
        numbers=[6] * 6,
        positions=np.array([
            [1.0, 1.0, 1.0],
            [3.0, 1.0, 1.0],
            [5.0, 1.0, 1.0],
            [1.0, 3.0, 1.0],
            [3.0, 3.0, 1.0],
            [5.0, 3.0, 1.0],
        ]),
        pbc=False,
    )
    xyz = tmp_path / "atoms.xyz"
    write(xyz, atoms)

    fake_eng = _harmonic_flash_engine(atoms.positions, force_offset=0.25)
    monkeypatch.setattr(flash_md, "_problem", lambda *a, **k: None)
    monkeypatch.setattr(flash_md, "build_engine", lambda *a, **k: (fake_eng, False))

    recorded = []
    orig_report = flash_md.report_md_row

    def spy_report(reporter, step, ke, pe, h, temp, per_step, **kw):
        recorded.append((step, float(ke), float(temp)))
        return orig_report(reporter, step, ke, pe, h, temp, per_step, **kw)

    monkeypatch.setattr(flash_md, "report_md_row", spy_report)

    restart_out = tmp_path / "restart.npz"
    settings = dict(
        input_file=str(xyz),
        output_file=str(tmp_path / "traj.xyz"),
        output_format="extxyz",
        log_file=str(tmp_path / "run.log"),
        ensemble="nvt",
        engine="flash",
        precision="float64",
        md_cycles=2,
        md_steps=5,
        md_dt=0.0005,
        md_T=300.0,
        nhc_chain_length=3,
        nhc_steps=2,
        nhc_sy_steps=3,
        nhc_thermo=50.0,
        relax_before_run=False,
        save_buffer=1,
        seed=7,
        fixed_atom_indices=[0, 1, 2, 3],
        restart_save_path=str(restart_out),
    )
    flash_md.perform_md_flash(settings, restart=False, atoms=atoms)

    data = np.load(restart_out)
    assert int(data["thermostat_degrees_of_freedom"]) == 6  # 3 * (6 - 4)
    np.testing.assert_allclose(data["position"][:4], atoms.positions[:4], atol=0.0)
    np.testing.assert_array_equal(data["momentum"][:4], 0.0)
    np.testing.assert_array_equal(data["force"][:4], 0.0)

    kB = units.metal_unit_system()["temperature"]
    assert len(recorded) == 3  # step 0, step 5, step 10
    for _, ke, temp in recorded:
        assert temp == pytest.approx((2.0 * ke / 6.0) / kB, rel=1e-6)


def test_flash_md_langevin_fix_center_of_mass_and_temperature(tmp_path, monkeypatch, x64):
    """perform_md_flash wires fix_center_of_mass (not center_velocity) to nvt_langevin
    and load_state on restart, and reports temperature using 3*N - 3 active DOF when
    COM removal is active."""
    import dataclasses
    from ase.build import molecule
    from ase.io import write
    import jax_md
    from jax_md import units
    import so3lr.cli.so3lr_md as so3lr_md
    import so3lr.flash.md as flash_md

    atoms = molecule("H2O")
    xyz = tmp_path / "h2o.xyz"
    write(xyz, atoms)
    kB = units.metal_unit_system()["temperature"]
    native_fix_com = so3lr_md._langevin_state_supports_fix_com()

    seen_langevin = []
    orig_nvt_langevin = jax_md.simulate.nvt_langevin

    def spy_nvt_langevin(*a, **kw):
        seen_langevin.append(dict(kw))
        return orig_nvt_langevin(*a, **kw)

    seen_load_state = []
    orig_load_state = flash_md.load_state

    def spy_load_state(*a, **kw):
        seen_load_state.append(dict(kw))
        return orig_load_state(*a, **kw)

    recorded = []
    orig_report = flash_md.report_md_row

    def spy_report(reporter, step, ke, pe, h, temp, per_step, **kw):
        recorded.append((step, float(ke), float(temp)))
        return orig_report(reporter, step, ke, pe, h, temp, per_step, **kw)

    monkeypatch.setattr(flash_md, "_problem", lambda *a, **k: None)
    monkeypatch.setattr(flash_md, "build_engine", lambda *a, **k: (_harmonic_flash_engine(atoms.positions), False))
    monkeypatch.setattr(jax_md.simulate, "nvt_langevin", spy_nvt_langevin)
    monkeypatch.setattr(flash_md, "load_state", spy_load_state)
    monkeypatch.setattr(flash_md, "report_md_row", spy_report)

    for flag in (True, False):
        seen_langevin.clear()
        seen_load_state.clear()
        recorded.clear()
        ckpt1 = tmp_path / f"ckpt_{flag}_1.npz"
        ckpt2 = tmp_path / f"ckpt_{flag}_2.npz"
        base = dict(
            input_file=str(xyz),
            output_file=str(tmp_path / f"out_{flag}_1.xyz"),
            output_format="extxyz",
            log_file=str(tmp_path / f"run_{flag}_1.log"),
            ensemble="nvt-langevin",
            engine="flash",
            precision="float64",
            md_cycles=1,
            md_steps=3,
            md_dt=0.0005,
            md_T=300.0,
            langevin_thermo=10.0,
            langevin_removecmmotion=flag,
            relax_before_run=False,
            save_buffer=1,
            seed=1,
            restart_save_path=str(ckpt1),
        )
        flash_md.perform_md_flash(base, restart=False, atoms=atoms)
        assert seen_langevin
        assert "center_velocity" not in seen_langevin[0]
        assert seen_langevin[0]["fix_center_of_mass"] is flag

        expected_dof = 6.0 if (flag and native_fix_com) else 9.0
        assert len(recorded) == 2
        for _, ke, temp in recorded:
            assert temp == pytest.approx((2.0 * ke / expected_dof) / kB, rel=1e-6)

        # Restart preserves fix_center_of_mass=flag via load_state and temperature DOF.
        recorded.clear()
        flash_md.perform_md_flash(
            dict(
                base,
                output_file=str(tmp_path / f"out_{flag}_2.xyz"),
                log_file=str(tmp_path / f"run_{flag}_2.log"),
                restart_load_path=str(ckpt1),
                restart_save_path=str(ckpt2),
            ),
            restart=True,
            atoms=atoms,
        )
        assert seen_load_state and seen_load_state[-1]["fix_center_of_mass"] is flag
        for _, ke, temp in recorded:
            assert temp == pytest.approx((2.0 * ke / expected_dof) / kB, rel=1e-6)
        if flag and native_fix_com:
            post = np.load(ckpt2)
            np.testing.assert_allclose(np.asarray(post["momentum"]).sum(axis=0), 0.0, atol=1e-10)

    # On older jax-md without NVTLangevinState.fix_center_of_mass, also verify Flash's
    # quantities() divides by 3*N - 3 when a state carries fix_center_of_mass=True.
    if not native_fix_com:
        @jax.tree_util.register_pytree_node_class
        @dataclasses.dataclass
        class _ComLangevinState:
            position: object
            momentum: object
            force: object
            mass: object
            rng: object
            fix_center_of_mass: bool = True

            def set(self, **kw):
                return dataclasses.replace(self, **kw)

            def tree_flatten(self):
                return (self.position, self.momentum, self.force, self.mass, self.rng), (self.fix_center_of_mass,)

            @classmethod
            def tree_unflatten(cls, aux, children):
                return cls(*children, fix_center_of_mass=aux[0])

        def _wrap_com_langevin(*a, **kw):
            init_f, apply_f = orig_nvt_langevin(*a, **kw)
            flag = bool(kw.get("fix_center_of_mass", False))

            def init_w(*ia, **ikw):
                s = init_f(*ia, **ikw)
                return _ComLangevinState(s.position, s.momentum, s.force, s.mass, s.rng, flag)

            def apply_w(s, **akw):
                raw = jax_md.simulate.NVTLangevinState(s.position, s.momentum, s.force, s.mass, s.rng)
                out = apply_f(raw, **akw)
                return _ComLangevinState(out.position, out.momentum, out.force, out.mass, out.rng, s.fix_center_of_mass)

            return init_w, apply_w

        recorded.clear()
        with monkeypatch.context() as mp:
            mp.setattr(jax_md.simulate, "nvt_langevin", _wrap_com_langevin)
            flash_md.perform_md_flash(
                dict(
                    input_file=str(xyz),
                    output_file=str(tmp_path / "out_com_dof.xyz"),
                    output_format="extxyz",
                    log_file=str(tmp_path / "run_com_dof.log"),
                    ensemble="nvt-langevin",
                    engine="flash",
                    precision="float64",
                    md_cycles=1,
                    md_steps=2,
                    md_dt=0.0005,
                    md_T=300.0,
                    langevin_thermo=10.0,
                    langevin_removecmmotion=True,
                    relax_before_run=False,
                    save_buffer=1,
                    seed=1,
                ),
                restart=False,
                atoms=atoms,
            )
        assert len(recorded) == 2
        for _, ke, temp in recorded:
            assert temp == pytest.approx((2.0 * ke / 6.0) / kB, rel=1e-6)


@GPU
def test_pallas_p3m_matches_jax_p3m():
    """Pallas-Triton B-spline4 P3M electrostatics (mesh spread/gather and full FlashSO3LR)
    matches float64 JAX P3M on energy, forces, and per-axis virial/strain."""
    from so3lr.flash import pallas_pair

    rng, L, R = _cloud(seed=3)
    q = rng.normal(size=len(R))
    q -= q.mean()
    mesh = E.pme_mesh_shape(list(L), 1.55)
    pos3_64 = tuple(jnp.asarray(R[:, a], jnp.float64) for a in range(3))
    e_ref, g_ref, f_ref, w_ref = E.pme_electrostatics(
        pos3_64, jnp.asarray(q, jnp.float64), list(L), mesh, 2.0, KE, jnp.float64, bspline=True)
    e_pl, g_pl, f_pl, w_pl = E.pme_electrostatics(
        pos3_64, jnp.asarray(q, jnp.float32), list(L), mesh, 2.0, KE, jnp.float32, bspline=True,
        spread_fn=pallas_pair.pme_spread_pallas, gather_fn=pallas_pair.pme_gather_pallas)
    _check("pallas p3m energy", e_pl.sum(), e_ref.sum(), 5e-5)
    _check("pallas p3m dE/dq", g_pl, g_ref, 5e-4)
    _check("pallas p3m forces", jnp.stack(f_pl, -1), jnp.stack(f_ref, -1), 5e-4)
    _check("pallas p3m virial", w_pl, w_ref, 5e-4)

    atoms = _water((3, 3, 3))
    Rw = atoms.get_positions()
    kw = dict(pme_electrostatics=(2.0, 1.55), pme_bspline=True, kernels="pallas")
    e64, f64, w64 = _engine("so3lr-tauri-s-2606", atoms, "float64", **kw).energy_forces_strain(
        jnp.asarray(Rw, jnp.float64), diag=True)
    e32, f32, w32 = _engine("so3lr-tauri-s-2606", atoms, "float32", keep_attention=True, **kw).energy_forces_strain(
        jnp.asarray(Rw, jnp.float64), diag=True)
    _check("full pallas p3m energy", e32, e64, 1e-5)
    _check("full pallas p3m forces", f32, f64, 5e-4)
    _check("full pallas p3m virial", w32, w64, 5e-4)


@CUDA
def test_cuda_p3m_matches_jax_p3m():
    """CUDA B-spline4 P3M electrostatics (mesh spread/gather and full FlashSO3LR)
    matches float64 JAX P3M on energy, forces, and per-axis virial/strain."""
    atoms = _water((3, 3, 3))
    Rw = atoms.get_positions()
    kw = dict(pme_electrostatics=(2.0, 1.55), pme_bspline=True)
    eng64 = _engine("so3lr-tauri-s-2606", atoms, "float64", kernels="pallas", **kw)
    e64, f64, w64 = eng64.energy_forces_strain(jnp.asarray(Rw, jnp.float64), diag=True)
    eng_cu = _engine("so3lr-tauri-s-2606", atoms, "float32", keep_attention=True, kernels="cuda", **kw)
    assert eng_cu.cuda_kernels is not None
    e_cu, f_cu, w_cu = eng_cu.energy_forces_strain(jnp.asarray(Rw, jnp.float64), diag=True)
    _check("cuda p3m energy", e_cu, e64, 1e-5)
    _check("cuda p3m forces", f_cu, f64, 5e-4)
    _check("cuda p3m virial", w_cu, w64, 5e-4)

    rng, L, R = _cloud(seed=5)
    q = rng.normal(size=len(R))
    q -= q.mean()
    mesh = E.pme_mesh_shape(list(L), 1.55)
    pos3_64 = tuple(jnp.asarray(R[:, a], jnp.float64) for a in range(3))
    e_ref, g_ref, f_ref, w_ref = E.pme_electrostatics(
        pos3_64, jnp.asarray(q, jnp.float64), list(L), mesh, 2.0, KE, jnp.float64, bspline=True)
    e_ck, g_ck, f_ck, w_ck = E.pme_electrostatics(
        pos3_64, jnp.asarray(q, jnp.float32), list(L), mesh, 2.0, KE, jnp.float32, bspline=True,
        spread_fn=eng_cu.cuda_kernels.pme_spread, gather_fn=eng_cu.cuda_kernels.pme_gather)
    _check("cuda p3m mesh energy", e_ck.sum(), e_ref.sum(), 5e-5)
    _check("cuda p3m mesh dE/dq", g_ck, g_ref, 5e-4)
    _check("cuda p3m mesh forces", jnp.stack(f_ck, -1), jnp.stack(f_ref, -1), 5e-4)
    _check("cuda p3m mesh virial", w_ck, w_ref, 5e-4)


@CUDA
@pytest.mark.parametrize("model", ["so3lr-tauri-m-2606", "so3lr-tauri-l-2606"])
def test_cuda_fused_heads_post256_and_fp32_proj(model):
    """FP32 FusedProject activates in both strict and fast modes, while 22-bit FP16x3
    FusedPost (F=128/256) and FusedHeads (F=128/256) activate only in fast mode when
    opt-in shared memory is >= 225 KB and match Python highest-precision heads across odd
    atom counts, binary w_e masks, and extreme gradient scales."""
    _skip_without_tiles(model)
    from so3lr.flash.cuda import build
    atoms = _water((2, 2, 2))[:-1]  # N=1535 (odd atom count)
    if build.smem()[0] < 225000:
        pytest.skip("FusedHeads/FusedPost256 require >= 225 KB opt-in shared memory")

    eng_s = _engine(model, atoms, "float32", keep_attention=True, kernels="cuda", kernel_precision="strict")
    ck_s = eng_s.cuda_kernels
    assert ck_s is not None and not ck_s.is_fp16
    assert ck_s._use_fused_proj
    assert ck_s._fused_post_kind is None
    assert ck_s._fused_heads_kind is None

    eng = _engine(model, atoms, "float32", keep_attention=True, kernels="cuda", kernel_precision="fast")
    ck = eng.cuda_kernels
    assert ck is not None and ck.is_fp16
    assert ck._use_fused_proj
    assert ck._fused_post_kind == eng.F
    assert ck._fused_heads_kind == eng.F

    rng = np.random.default_rng(17)
    n = eng.n
    x = jnp.asarray(rng.normal(0.0, 1.5, (n, eng.F)), jnp.float32)
    z = eng.z
    gq = jnp.asarray(rng.normal(0.0, 4.0, (n,)), jnp.float32)
    ga = jnp.asarray(rng.normal(0.0, 0.5, (n,)), jnp.float32)
    gc = jnp.asarray(rng.normal(0.0, 0.5, (n,)), jnp.float32)
    we = jnp.asarray(rng.integers(0, 2, (n,)), jnp.float32)

    heads_fn = jax.jit(lambda xx, zz: ck.heads(xx, zz))
    bwd_fn = jax.jit(lambda xx, gr, g_a, g_c, w: ck.head_backward(xx, gr, g_a, g_c, w_e=w))
    out_f = heads_fn(x, z)
    gx_f = bwd_fn(x, gq, ga, gc, we)
    gx_tiny = bwd_fn(x, gq * 1e-10, ga * 1e-10, gc * 1e-10, we * 1e-10)
    gx_big = bwd_fn(x, gq * 1e6, ga * 1e6, gc * 1e6, we * 1e6)

    saved = ck._fused_heads_kind
    saved_prec = ck._heads_prec
    ck._fused_heads_kind = None
    ck._heads_prec = "highest"
    try:
        out_r = jax.jit(lambda xx, zz: ck.heads(xx, zz))(x, z)
        ck._heads_vjp = None
        gx_r = jax.jit(lambda xx, gr, g_a, g_c, w: ck.head_backward(xx, gr, g_a, g_c, w_e=w))(x, gq, ga, gc, we)
    finally:
        ck._fused_heads_kind = saved
        ck._heads_prec = saved_prec
        ck._heads_vjp = None

    for name, a, b in zip(("e_loc", "raw_q", "a0", "c6"), out_f, out_r):
        _check(f"heads {name}", a, b, 1e-5)
    _check("heads bwd", gx_f, gx_r, 1e-5)
    _check("heads bwd 1e-10", gx_tiny, gx_r * 1e-10, 1e-5)
    _check("heads bwd 1e+6", gx_big, gx_r * 1e6, 1e-5)

    # Direct numeric verification of FusedPost (both F=128 saved and F=256) fwd + bwd vs Python highest.
    ev = jnp.asarray(rng.normal(0.0, 0.8, (n, eng.M)), jnp.float32)
    gx_in = jnp.asarray(rng.normal(0.0, 1.0, (n, eng.F)), jnp.float32)
    gev_in = jnp.asarray(rng.normal(0.0, 1.0, (n, eng.M)), jnp.float32)

    def _post_f(xx, ee, gxx, gee):
        yx, yev, ps = ck._fused_post_fwd(0, xx, ee)
        dx, dev = ck._fused_post_bwd(0, xx, ee, gxx, gee, saved=ps)
        return yx, yev, dx, dev

    def _post_r(xx, ee, gxx, gee):
        with jax.default_matmul_precision("highest"):
            (yx, yev), vjp = jax.vjp(lambda a, b: ck._orig_post(0, a, b), xx, ee)
            dx, dev = vjp((gxx, gee))
        return yx, yev, dx, dev

    pf = jax.jit(_post_f)(x, ev, gx_in, gev_in)
    pr = jax.jit(_post_r)(x, ev, gx_in, gev_in)
    # y_ev's limit is wider: these inputs reach the cap, which holds y_ev below 1 (230 without it),
    # but the rounding in W_ex stays the same (7e-5).
    for name, a, b, tol in zip(("post y_x", "post y_ev", "post gx", "post gev"), pf, pr, (5e-5, 2e-4, 5e-5, 5e-5)):
        _check(name, a, b, tol)


@CUDA
def test_cuda_build_grid_over_65536_cells():
    """BuildGridFast handles > 65,536 cells (multi-tile bg_scan_top prefix scan) identically
    to the JAX reference build_grid."""
    atoms = _water((2, 2, 2))
    eng = _engine("so3lr-tauri-m-2606", atoms, "float32", keep_attention=True, kernels="cuda",
                  kernel_precision="strict")
    pos3 = eng._pos3(jnp.asarray(atoms.get_positions(), jnp.float64))
    eng.nc = [42, 42, 42]  # 74,088 > 65,536 cells -> 290 scan blocks > 256
    order_c, start_c, cell_c = jax.jit(eng.cuda_kernels.build_grid)(pos3)
    order_r, start_r, cell_r = jax.jit(eng.cuda_kernels._orig_build_grid)(pos3)
    np.testing.assert_array_equal(np.asarray(cell_c), np.asarray(cell_r))
    np.testing.assert_array_equal(np.asarray(start_c), np.asarray(start_r))
    sc, oc = np.asarray(start_c), np.asarray(order_c)
    sr, or_ = np.asarray(start_r), np.asarray(order_r)
    for c in np.flatnonzero(np.diff(sc) > 0):
        np.testing.assert_array_equal(np.sort(oc[sc[c]:sc[c + 1]]), np.sort(or_[sr[c]:sr[c + 1]]))


@GPUS
@CUDA
@pytest.mark.parametrize("devices", [2, 4, 8])
def test_cuda_mgpu_slab_halo_odd_and_overflow_recovery(devices):
    """Multi-GPU CUDA 1D-slab halo (P=2 coalesced ppermute, P=4 all_to_all, P=8 two-ppermute
    ring) + rank-split PME + pencil-direct LongRangeFast3M match single-GPU energy, forces,
    and per-axis strain for odd N (N % P != 0) in both strict and fast modes, and automatically
    widen and recover when a deliberately small halo overflows."""
    if len(jax.local_devices()) < devices:
        pytest.skip(f"requires >= {devices} GPUs")
    pme_kw = dict(pme_electrostatics=(2.0, 1.55), pme_dispersion=(4.0, 1.55), remove_net_force=True)
    nx = max(4, devices)  # keeps L_lo[0] / devices >= rc + 2.0 even at P=8
    atoms = _water((nx, 3, 3))[:-1]  # odd N, rectangular box -> halo_axis=0
    R = jnp.asarray(atoms.get_positions(), jnp.float64)
    for prec, tol_e, tol_f in (("strict", 2e-6, 5e-5), ("fast", 5e-5, 2e-3)):
        ref = _engine("so3lr-tauri-m-2606", atoms, "float32", keep_attention=True, kernels="cuda",
                      kernel_precision=prec, **pme_kw)
        e_ref, f_ref, w_ref = ref.energy_forces_strain(R, diag=True)
        eng = _engine("so3lr-tauri-m-2606", atoms, "float32", devices=devices, keep_attention=True, kernels="cuda",
                      kernel_precision=prec, **pme_kw)
        assert eng.halo_axis == 0 and eng.halo_H > 0
        if prec == "strict":
            # Force a deliberately tiny halo_H to exercise halo-overflow detection & auto-recovery
            eng.halo_H = 64
            eng._build_jit()
            e, f, w = eng.energy_forces_strain(R, diag=True)
            assert eng.halo_H > 64 or eng._no_halo
        else:
            e, f, w = eng.energy_forces_strain(R, diag=True)
        _check(f"P={devices} {prec} energy", e, e_ref, tol_e)
        _check(f"P={devices} {prec} forces", f, f_ref, tol_f)
        _check(f"P={devices} {prec} strain", w, w_ref, tol_f)


@GPUS
@CUDA
def test_cuda_mgpu_pme_slab_sharded(monkeypatch):
    """Slab-sharded 3D PME on P >= 4 (both halo-aligned local-window PmeGather2Win and
    all_gather fallback, plus fused PmeKspaceVirial) matches unsharded rank-split PME on
    energy, charges/c6 gradients, forces, and virials."""
    if len(jax.local_devices()) < 4:
        pytest.skip("slab-sharded 3D PME requires >= 4 GPUs")
    from jax.sharding import NamedSharding, PartitionSpec
    from so3lr.flash.engine import AXIS
    atoms = _water((2, 2, 2))
    L = np.array([200.0, 200.0, 200.0])
    atoms.set_cell(np.diag(L))  # mesh=(256,256,256) with tiny N=1536 -> runs in <1s
    pme_kw = dict(pme_electrostatics=(2.0, 1.6), pme_dispersion=(4.0, 1.6), remove_net_force=True)
    rng = np.random.default_rng(31)
    N = len(atoms)
    q_np = rng.normal(0.0, 0.4, (N,)).astype(np.float32)
    q_np -= q_np.mean()
    c6_np = rng.uniform(0.5, 1.5, (N,)).astype(np.float32)
    # Spread atoms uniformly across the box and sort along axis 2 (as SlabSort does)
    R_np = rng.uniform(0.0, 200.0, (N, 3))
    R_np = R_np[np.argsort(R_np[:, 2])]

    results = {}
    for label, slab_flag, win_flag in (("rank_split", "0", "0"), ("slab_ag", "1", "0"), ("slab_win", "1", "1")):
        monkeypatch.setenv("SO3LR_PME_SLAB", slab_flag)
        monkeypatch.setenv("SO3LR_PME_WIN", win_flag)
        eng = _engine("so3lr-tauri-m-2606", atoms, "float32", devices=4, keep_attention=True,
                      kernels="cuda", kernel_precision="strict", **pme_kw)
        assert eng.mesh_el == eng.mesh_disp == (256, 256, 256)
        sh = NamedSharding(eng.device_mesh, PartitionSpec())
        R = jax.device_put(jnp.asarray(R_np, jnp.float64), sh)
        q = jax.device_put(jnp.asarray(q_np, jnp.float32), sh)
        c6 = jax.device_put(jnp.asarray(c6_np, jnp.float32), sh)

        def _run(R_, q_, c6_):
            pos3 = eng._pos3(R_)
            e0 = jnp.zeros((N,), jnp.float32)
            f0 = tuple(jnp.zeros((N,), jnp.float32) for _ in range(6))
            e, gq, gc6, f3 = eng._pme_terms(pos3, q_, c6_, e0, e0, e0, f0)
            over = eng.cuda_kernels._pme_over if eng.cuda_kernels._pme_over is not None else jnp.int32(0)
            return (
                jax.lax.psum(eng._mine(e).astype(jnp.float64).sum(), AXIS),
                jax.lax.psum(gq, AXIS),
                jax.lax.psum(gc6, AXIS),
                jax.lax.psum(jnp.stack(f3[:3], -1), AXIS),
                jax.lax.psum(jnp.stack([f3[3][0], f3[4][0], f3[5][0]]), AXIS),
                jax.lax.psum(over, AXIS),
            )

        fn = jax.jit(jax.shard_map(_run, mesh=eng.device_mesh,
                                   in_specs=(PartitionSpec(),) * 3, out_specs=(PartitionSpec(),) * 6,
                                   check_vma=False))
        out = fn(R, q, c6)
        out2 = fn(R, q, c6)
        results[label] = [np.asarray(o.addressable_shards[0].data) for o in out]
        assert int(results[label][5]) == 0, f"{label} overflowed"
        # Deterministic PmeKspaceVirial reduction: identical virial across repeated calls.
        np.testing.assert_array_equal(results[label][4], np.asarray(out2[4].addressable_shards[0].data))

    for label in ("slab_ag", "slab_win"):
        for name, a, b in zip(("energy", "gq", "gc6", "forces", "virial"), results[label][:5], results["rank_split"][:5]):
            _check(f"{label} {name}", a, b, 2e-5)


@GPUS
@CUDA
def test_domains_shard_map_multistep():
    """FlashDomains fused shard_map path handles both all_nbrs=True (splits=(2,1,1)) and
    all_nbrs=False (splits=(4,1,1)) across consecutive displaced positions, matching FlashSO3LR."""
    from so3lr.flash.domains import FlashDomains
    atoms = _water((6, 3, 3))  # Lx=74.6 A (> 4*18.1), N=10368
    params, statics = _load_params_cached("so3lr-tauri-m-2606", "float32", 10.0)
    args = (params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]))
    R0 = atoms.get_positions()
    rng = np.random.default_rng(5)
    R1 = (R0 + rng.uniform(-0.12, 0.12, R0.shape)) % np.diag(atoms.cell[:])
    ref = E.FlashSO3LR(*args, keep_attention=True, kernel_precision="strict")
    ref._in_spmd = True  # match HIGHEST-only matmul precision used inside shard_map
    ref._build_jit()
    er0, fr0 = ref.energy_forces(jnp.asarray(R0, jnp.float64))
    er1, fr1 = ref.energy_forces(jnp.asarray(R1, jnp.float64))

    for splits, want_all in (((2, 1, 1), True), ((4, 1, 1), False)):
        dom = FlashDomains(*args, splits=splits, devices=2, keep_attention=True, kernel_precision="strict")
        assert dom._all_nbrs is want_all
        e0, f0 = dom.energy_forces(jnp.asarray(R0, jnp.float64))
        assert dom._sm is not None
        e1, f1 = dom.energy_forces(jnp.asarray(R1, jnp.float64))
        _check(f"{splits} step0 energy", e0, er0, 2e-6)
        _check(f"{splits} step0 forces", f0, fr0, 5e-5)
        _check(f"{splits} step1 energy", e1, er1, 2e-6)
        _check(f"{splits} step1 forces", f1, fr1, 5e-5)
        dom.close()


@GPUS
@CUDA
def test_pme_win_overflow_recovery(monkeypatch):
    """Overflow code 8 (PME window too narrow): real PmeGather2Win kernel overflow on P >= 4
    with clustered atoms triggers over_out == 1, disables PmeGather2Win, rebuilds cleanly, and
    matches 1-GPU energy/forces/strain (plus 2-GPU _recover unit check when fewer than 4 GPUs)."""
    params, statics = _load_params_cached("so3lr-tauri-m-2606", "float32", 12.0)
    if len(jax.local_devices()) >= 4:
        # Water slab occupying z in [0, 50) inside a 200 A box (mesh 256^3, halo_axis=2):
        # ranks 2 & 3 own slab 1 (grid [112, 272)), so atoms at iz in [32, 64) overflow PmeGather2Win.
        atoms = _water((2, 2, 4))
        atoms.set_cell(np.diag([200.0, 200.0, 200.0]))
        R = jnp.asarray(atoms.get_positions(), jnp.float64)
        pme_kw = dict(pme_electrostatics=(2.0, 1.6), pme_dispersion=(4.0, 1.6), remove_net_force=True)
        ref = E.FlashSO3LR(
            params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]),
            keep_attention=True, kernels="cuda", kernel_precision="strict", **pme_kw)
        e_ref, f_ref, w_ref = ref.energy_forces_strain(R, diag=True)

        monkeypatch.setenv("SO3LR_PME_SLAB", "1")
        monkeypatch.setenv("SO3LR_PME_WIN", "1")
        eng = E.FlashSO3LR(
            params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]),
            devices=4, keep_attention=True, kernels="cuda", kernel_precision="strict", **pme_kw)
        assert eng.mesh_el == eng.mesh_disp == (256, 256, 256)
        assert eng.halo_axis == 2 and eng.halo_H > 0 and not eng._no_pme_win
        _, _, over0, _ = eng._jit(R, eng.box)
        assert int(over0) & 8, f"expected PmeGather2Win overflow bit 8, got {int(over0)}"
        builds0 = eng.builds
        e, f, w = eng.energy_forces_strain(R, diag=True)
        assert eng._no_pme_win is True
        assert eng.builds > builds0
        _check("pme_win recovered energy", e, e_ref, 2e-6)
        _check("pme_win recovered forces", f, f_ref, 5e-5)
        _check("pme_win recovered strain", w, w_ref, 5e-5)
        return

    atoms = _water((4, 4, 4))
    R = jnp.asarray(atoms.get_positions(), jnp.float64)
    eng = E.FlashSO3LR(
        params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]),
        devices=2, keep_attention=True, kernels="cuda", kernel_precision="fast",
        pme_electrostatics=(2.0, 1.55), pme_dispersion=(4.0, 1.55))
    assert not eng._no_pme_win
    builds0 = eng.builds
    assert eng._recover(R, 8) is True
    assert eng._no_pme_win is True
    assert eng.builds == builds0 + 1
    e, f = eng.energy_forces(R)
    assert np.isfinite(float(e)) and np.all(np.isfinite(np.asarray(f)))


@GPUS
@CUDA
def test_mgpu_jitted_md_state_replicated(tmp_path, monkeypatch):
    """Multi-GPU jitted MD replicates initial state so Cycle 2+ does not recompile."""
    from ase.io import write
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import md as fmd
    atoms = _water((4, 4, 4))
    inp = tmp_path / "water.xyz"
    out = tmp_path / "traj.hdf5"
    log = tmp_path / "md.log"
    write(inp, atoms)
    captured = []
    orig_build = fmd.build_engine

    def _spy_build(*a, **kw):
        res = orig_build(*a, **kw)
        captured.append(res[0])
        return res

    monkeypatch.setattr(fmd, "build_engine", _spy_build)
    settings = dict(
        YAML_DEFAULTS,
        input_file=str(inp), output_file=str(out), output_format="hdf5", log_file=str(log),
        model_path="so3lr-tauri-m-2606", ensemble="nvt", precision="mixed",
        md_dt=0.0005, md_T=300.0, md_cycles=3, md_steps=4, save_buffer=3,
        relax_before_run=False, flash_devices=2, flash_kernels="cuda",
        kspace_electrostatics="pme", kspace_dispersion="pme",
        lr_cutoff=12.0, seed=0, overwrite=True,
    )
    fmd.perform_md_flash(settings)
    assert out.exists() and len(captured) == 1
    eng = captured[0]
    assert eng.halo_H > 0 and eng._net_weights is not None
    assert eng.builds == 1
    assert len(eng.loops) == 1
    loop_fn = next(iter(eng.loops.values()))
    assert loop_fn._cache_size() == 1


@GPUS
@CUDA
def test_domains_widen_during_sweep1_and_oom_fallback(monkeypatch):
    """FlashDomains threaded Sweep-1 caching safely invalidates earlier saved states when a
    later domain widens K mid-sweep (A1), and disables Sweep-1 caching when k_dom == 1 falls
    back from shard_map due to tight memory (A2)."""
    from so3lr.flash import domains as domains_mod
    from so3lr.flash.domains import FlashDomains

    atoms = _water((6, 3, 3))  # Lx=74.6 A, N=10368 (3456 rigid water molecules)
    params, statics = _load_params_cached("so3lr-tauri-m-2606", "float32", 10.0)
    box = np.asarray(atoms.cell[:])
    # Compress rigid water molecule centers inside domain 2 (x in [41, 52]) so domain 2 has
    # >48 neighbours while domain 0 stays <=48, forcing K to widen mid-Sweep-1 after domain 0
    # was cached on device 0.
    R_np = atoms.get_positions().copy().reshape(-1, 3, 3)
    cx = R_np[:, 0, 0]
    mask = (cx > 41.0) & (cx < 52.0)
    R_np[mask, :, 0] += (46.5 + 0.65 * (cx[mask] - 46.5) - cx[mask])[:, None]
    R_np = R_np.reshape(-1, 3)
    R = jnp.asarray(R_np, jnp.float64)
    args = (params, statics, atoms.get_atomic_numbers(), box)

    ref = E.FlashSO3LR(*args, keep_attention=True, kernel_precision="strict")
    e_ref, f_ref = ref.energy_forces(R)

    monkeypatch.setenv("SO3LR_DOMAINS_SHARD_MAP", "0")
    dom = FlashDomains(*args, splits=(4, 1, 1), devices=2, keep_attention=True,
                       kernel_precision="strict", max_neighbours=48)
    seen_K = []
    orig_lfk = dom._local_forward_keep

    def _spy_lfk(eng, pos):
        out = orig_lfk(eng, pos)
        seen_K.append(eng.K)
        return out

    monkeypatch.setattr(dom, "_local_forward_keep", _spy_lfk)
    try:
        e_dom, f_dom = dom.energy_forces(R)
        eng0 = dom._engines[(0, 1)][1]
        assert 48 in seen_K and eng0.K > 48, f"expected mid-sweep widen from 48, seen_K={seen_K}, final={eng0.K}"
        _check("domains A1 energy", e_dom, e_ref, 2e-6)
        _check("domains A1 forces", f_dom, f_ref, 5e-5)
    finally:
        dom.close()

    # A2: nd == P == 2 (k_dom == 1) with tight state memory budget -> shard_map rejected for OOM
    # and threaded fallback skips Sweep-1 caching rather than holding activations across Sweep 2.
    monkeypatch.setenv("SO3LR_DOMAINS_SHARD_MAP", "1")
    monkeypatch.setattr(domains_mod, "_DOMAINS_STATE_MEM_FRAC", 1e-6)
    dom2 = FlashDomains(*args, splits=(2, 1, 1), devices=2, keep_attention=True, kernel_precision="strict")
    saved_calls = []
    orig_saved = dom2._local_forces_from_saved

    def _spy_saved(*a, **kw):
        saved_calls.append(1)
        return orig_saved(*a, **kw)

    monkeypatch.setattr(dom2, "_local_forces_from_saved", _spy_saved)
    try:
        e2, f2 = dom2.energy_forces(R)
        assert dom2._sm is None and dom2._sm_oom is True
        assert not saved_calls, "k_dom == 1 OOM fallback must not cache Sweep-1 state"
        _check("domains A2 energy", e2, e_ref, 2e-6)
        _check("domains A2 forces", f2, f_ref, 5e-5)
    finally:
        dom2.close()


@GPUS
@CUDA
def test_halo_replan_pmax_unknown_overflow_and_l0_fallback(monkeypatch):
    """Covers A3 (halo disable triggers cuda_kernels.replan to chunks), A4 (unknown-overflow
    recovery widens halo/pmax/K), A5 (halo disabled when layer-0 CUDA kernels fail to build),
    and A11 (pair-capacity code 16 scales pmax without widening K)."""
    from so3lr.flash import cuda as fcuda
    from so3lr.flash.cuda import build as fbuild, kept_bytes

    atoms = _water((4, 3, 3))[:-1]
    R = jnp.asarray(atoms.get_positions(), jnp.float64)
    ref = _engine("so3lr-tauri-m-2606", atoms, "float32", keep_attention=True, kernels="cuda",
                  kernel_precision="strict")
    e_ref, f_ref, w_ref = ref.energy_forces_strain(R, diag=True)

    # A11 + A4: code 16 grows _pmax_scale without widening K; recover_unknown_overflow grows all.
    eng = _engine("so3lr-tauri-m-2606", atoms, "float32", devices=2, keep_attention=True, kernels="cuda",
                  kernel_precision="strict")
    assert eng.halo_H > 0 and eng._pmax_scale == 1.0
    K0, H0, b0 = eng.K, eng.halo_H, eng.builds
    assert eng._recover(R, 16) is True
    assert eng.K == K0 and eng._pmax_scale > 1.0 and eng.builds == b0 + 1
    eng.recover_unknown_overflow()
    assert eng.K > K0 and (eng.halo_H > H0 or eng._no_halo)
    e, f, w = eng.energy_forces_strain(R, diag=True)
    _check("A4/A11 energy", e, e_ref, 2e-6)
    _check("A4/A11 forces", f, f_ref, 5e-5)
    _check("A4/A11 strain", w, w_ref, 5e-5)

    # A3: disabling halo under tight _free triggers replan() into chunked mode instead of OOM.
    eng3 = _engine("so3lr-tauri-m-2606", atoms, "float32", devices=2, keep_attention=True, kernels="cuda",
                   kernel_precision="strict")
    ck3 = eng3.cuda_kernels
    assert eng3.halo_H > 0 and ck3.chunk is None
    b_halo = kept_bytes(eng3, ck3.precision)
    saved_H = eng3.halo_H
    eng3.halo_H = 0
    b_full = kept_bytes(eng3, ck3.precision)
    eng3.halo_H = saved_H
    assert b_full > b_halo
    ck3._free = 0.5 * (b_halo + b_full)
    eng3._halo_H_min = eng3.n  # next _plan_halo() cannot satisfy nl + 2*H < 0.85*n -> _no_halo=True
    assert eng3._recover(R, 4) is True
    assert eng3._no_halo is True and eng3.halo_H == 0
    assert ck3.chunk is not None
    e3, f3 = eng3.energy_forces(R)
    _check("A3 energy", e3, e_ref, 2e-6)
    _check("A3 forces", f3, f_ref, 5e-5)

    # A5: when layer-0 CUDA kernels fail to build, _plan_halo keeps halo off so fallback works.
    monkeypatch.setattr(fcuda, "layer0_prefix", lambda *a, **kw: (_ for _ in ()).throw(fbuild.BuildError("no l0")))
    eng5 = _engine("so3lr-tauri-m-2606", atoms, "float32", devices=2, keep_attention=True, kernels="cuda",
                   kernel_precision="strict")
    assert eng5._l0 is not None and eng5.cuda_kernels is not None
    assert eng5.cuda_kernels.l0_prefix is None
    assert eng5.halo_H == 0
    e5, f5, w5 = eng5.energy_forces_strain(R, diag=True)
    _check("A5 energy", e5, e_ref, 2e-6)
    _check("A5 forces", f5, f_ref, 5e-5)
    _check("A5 strain", w5, w_ref, 5e-5)


@CUDA
def test_cuda_mass_weighted_net_force_and_perm_parity():
    """CUDA UnsortF3 + dual-mesh PME preserve exact mass-weighted net-force removal
    (non-uniform masses, unsorted atom order) and caller-supplied 3D Morton perm across
    single- and multi-GPU runs."""
    from so3lr.mlff.utils.kspace_utils import net_force_weights, remove_net_force_array

    atoms = _water((4, 3, 3))[:-1]
    R = jnp.asarray(atoms.get_positions(), jnp.float64)
    masses = atoms.get_masses()
    params, statics = _load_params_cached("so3lr-tauri-m-2606", "float32", 12.0)
    pme_kw = dict(pme_electrostatics=(2.0, 1.55), pme_dispersion=(4.0, 1.55))

    eng_raw = E.FlashSO3LR(
        params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]),
        keep_attention=True, kernels="cuda", kernel_precision="strict",
        remove_net_force=False, **pme_kw)
    e_raw, f_raw, w_raw = eng_raw.energy_forces_strain(R, diag=True)
    f_ref_mw = remove_net_force_array(f_raw, net_force_weights(len(atoms), masses))

    eng_mw = E.FlashSO3LR(
        params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]),
        keep_attention=True, kernels="cuda", kernel_precision="strict",
        remove_net_force=True, masses=masses, **pme_kw)
    e1, f1, w1 = eng_mw.energy_forces_strain(R, diag=True)
    assert np.abs(np.asarray(f1, np.float64).sum(axis=0)).max() < 1e-4
    _check("1GPU mass-weighted energy", e1, e_raw, 1e-6)
    _check("1GPU mass-weighted forces", f1, f_ref_mw, 5e-5)
    _check("1GPU mass-weighted strain", w1, w_raw, 5e-5)

    # Precomputed 3D Morton perm passed into _energy_forces (as _run_jitted_pe does on 1 GPU).
    perm = E.spatial_order(R, eng_mw.box.astype(R.dtype))
    ep, fp, overp, wp = jax.jit(lambda pos, L, p: eng_mw._energy_forces(pos, L, perm=p))(R, eng_mw.box, perm)
    assert int(overp) == 0
    _check("perm energy", ep, e1, 1e-6)
    _check("perm forces", fp, f1, 5e-5)
    _check("perm strain", wp, w1, 5e-5)

    if len(jax.local_devices()) >= 2:
        eng_m = E.FlashSO3LR(
            params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]),
            devices=2, keep_attention=True, kernels="cuda", kernel_precision="strict",
            remove_net_force=True, masses=masses, **pme_kw)
        assert eng_m.halo_H > 0 and eng_m._net_weights is not None
        em, fm, wm = eng_m.energy_forces_strain(R, diag=True)
        assert np.abs(np.asarray(fm, np.float64).sum(axis=0)).max() < 1e-4
        _check("2GPU mass-weighted energy", em, e1, 2e-6)
        _check("2GPU mass-weighted forces", fm, f1, 5e-5)
        _check("2GPU mass-weighted strain", wm, w1, 5e-5)


@CUDA
def test_cuda_dual_mesh_p3m_bspline_parity():
    """All dual-mesh and slab CUDA PME kernels support 4-node cubic B-spline P3M
    electrostatics (with Lagrange dispersion) matching a pure-JAX P3M reference."""
    atoms = _water((4, 3, 3))
    R = jnp.asarray(atoms.get_positions(), jnp.float64)
    L = jnp.asarray(np.diag(np.asarray(atoms.cell[:])), jnp.float64)
    params, statics = _load_params_cached("so3lr-tauri-m-2606", "float32", 12.0)
    pme_kw = dict(pme_electrostatics=(2.0, 1.55), pme_dispersion=(4.0, 1.55))

    eng = E.FlashSO3LR(
        params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]),
        keep_attention=True, kernels="cuda", kernel_precision="strict", **pme_kw)
    ck = eng.cuda_kernels
    assert ck is not None and eng.mesh_el == eng.mesh_disp
    shape = eng.mesh_el
    n0, n1, n2 = shape
    pos3 = (R[:, 0], R[:, 1], R[:, 2])
    rng = np.random.default_rng(7)
    q = jnp.asarray(rng.normal(0.0, 0.4, (eng.n,)), jnp.float32)
    q = q - q.mean()
    qd = jnp.asarray(np.abs(rng.normal(0.5, 0.2, (eng.n,))), jnp.float32)
    bohr = E.ASE_UNITS["bohr"]
    sm_el, sm_dp = eng.pme_el[0], eng.pme_disp[0] / bohr

    # Pure-JAX 4-node cardinal cubic B-spline reference (matching jaxpme p3m).
    def _bspline4_ref(u, nn):
        m = jnp.floor(u + 0.5)
        t = (u - m).astype(jnp.float32)
        t2, t3 = t * t, t * t * t
        w = jnp.stack([1.0 - 6.0 * t + 12.0 * t2 - 8.0 * t3,
                       23.0 - 30.0 * t - 12.0 * t2 + 24.0 * t3,
                       23.0 + 30.0 * t - 12.0 * t2 - 24.0 * t3,
                       1.0 + 6.0 * t + 12.0 * t2 + 8.0 * t3]) / 48.0
        dw = jnp.stack([-6.0 + 24.0 * t - 24.0 * t2,
                        -30.0 - 24.0 * t + 72.0 * t2,
                        30.0 - 24.0 * t - 72.0 * t2,
                        6.0 + 24.0 * t + 24.0 * t2]) / 48.0
        idx = jnp.remainder(m.astype(jnp.int32)[None, :] + jnp.arange(-2, 2, dtype=jnp.int32)[:, None], nn)
        return idx, w, dw

    def _p3m_ref_el():
        (ix, wx, dx), (iy, wy, dy), (iz, wz, dz) = [_bspline4_ref(pos3[a] * (shape[a] / L[a]), shape[a])
                                                    for a in range(3)]
        flat = ((ix[:, None, None] * n1 + iy[None, :, None]) * n2 + iz[None, None, :]).reshape(-1)
        vals = (q * wx[:, None, None] * wy[None, :, None] * wz[None, None, :]).reshape(-1)
        rho = jnp.zeros((n0 * n1 * n2,), jnp.float32).at[flat].add(vals)
        k2a = E._k2_axes(shape, L, jnp.float32)
        k2 = k2a[0] + k2a[1] + k2a[2]
        pot_fn, _ = E._pme_potential("coulomb")
        K, dK = jax.jvp(functools.partial(pot_fn.lr, sm_el), (k2,), (jnp.ones_like(k2),))
        def _sinc8(nn, half=False):
            f = np.fft.rfftfreq(nn) if half else np.fft.fftfreq(nn)
            return jnp.asarray(np.sinc(f) ** (-8), jnp.float32)
        inf = _sinc8(n0)[:, None, None] * _sinc8(n1)[None, :, None] * _sinc8(n2, half=True)[None, None, :]
        K, dK = K * inf, dK * inf
        rh = jnp.fft.rfftn(rho.reshape(shape))
        inv_v = (1.0 / (L[0] * L[1] * L[2])).astype(jnp.float32)
        wz_k = jnp.asarray(np.where((np.arange(n2 // 2 + 1) == 0) | (np.arange(n2 // 2 + 1) * 2 == n2), 1.0, 2.0),
                           jnp.float32)
        s2 = wz_k * (rh.real ** 2 + rh.imag ** 2)
        vir = (-2.0 * jnp.stack([(s2 * dK * ka2).sum() for ka2 in k2a]) - (s2 * K).sum()) * inv_v
        pot = jnp.fft.irfftn(rh * K, s=shape, norm="forward").reshape(-1)
        g = pot[(ix[:, None, None] * n1 + iy[None, :, None]) * n2 + iz[None, None, :]]
        sc = [jnp.asarray((shape[a] / L[a]) * inv_v, jnp.float32) for a in range(3)]
        phi = (wx[:, None, None] * wy[None, :, None] * wz[None, None, :] * g).sum((0, 1, 2)) * inv_v
        gx = (dx[:, None, None] * wy[None, :, None] * wz[None, None, :] * g).sum((0, 1, 2)) * sc[0]
        gy = (wx[:, None, None] * dy[None, :, None] * wz[None, None, :] * g).sum((0, 1, 2)) * sc[1]
        gz = (wx[:, None, None] * wy[None, :, None] * dz[None, None, :] * g).sum((0, 1, 2)) * sc[2]
        return rho, phi, gx, gy, gz, vir

    rho_el_ref, phi_e_ref, gxe_ref, gye_ref, gze_ref, vir_e_ref = _p3m_ref_el()
    pot_dp_fn, _ = E._pme_potential("c6")
    phi_d_ref, gxd_ref, gyd_ref, gzd_ref, vir_d_ref, _ = E._pme_mesh(
        pos3, qd, L, shape, [v / bohr for v in L], functools.partial(pot_dp_fn.lr, sm_dp),
        jnp.float32, E.PME_CHUNK)

    # 1) PmeSpread2 + PmeKspaceVirial + PmeGather2 with bspline=True
    rho_el, rho_dp = ck.pme_spread2(pos3, q, qd, L, shape, bspline=True)
    _check("pme_spread2 bspline rho_el", rho_el, rho_el_ref, 5e-5)

    # 2) PmeSpreadSlab full-mesh and 2-slab split with runtime bspline=True / False
    rho_full = ck.pme_spread_slab(pos3, q, L, shape, 0, n0, bspline=True)
    _check("pme_spread_slab full bspline", rho_full, rho_el_ref, 5e-5)
    ns = n0 // 2
    s0 = ck.pme_spread_slab(pos3, q, L, shape, 0, ns, bspline=True)
    s1 = ck.pme_spread_slab(pos3, q, L, shape, ns, ns, bspline=True)
    _check("pme_spread_slab 2-slab bspline", jnp.concatenate([s0, s1]), rho_el_ref, 5e-5)
    d0 = ck.pme_spread_slab(pos3, qd, L, shape, 0, ns, bspline=False)
    d1 = ck.pme_spread_slab(pos3, qd, L, shape, ns, ns, bspline=False)
    _check("pme_spread_slab 2-slab lagrange", jnp.concatenate([d0, d1]), rho_dp, 5e-5)

    # 3) PmeKspaceVirial (el=P3M B-spline, disp=Lagrange unchanged)
    inv_v_el = (1.0 / (L[0] * L[1] * L[2])).astype(jnp.float32)
    inv_v_dp = (1.0 / ((L[0] / bohr) * (L[1] / bohr) * (L[2] / bohr))).astype(jnp.float32)
    mscale = jnp.asarray(float(n0 * n1 * n2), jnp.float32)
    rh_e, vir_e = ck.pme_kspace_virial(jnp.fft.rfftn(rho_el.reshape(shape)), L, sm_el, shape, 0, False, bspline=True)
    rh_d, vir_d = ck.pme_kspace_virial(jnp.fft.rfftn(rho_dp.reshape(shape)), L / bohr, sm_dp, shape, 0, True, bspline=True)
    _check("pme_kspace_virial bspline el", vir_e, vir_e_ref, 5e-5)
    _check("pme_kspace_virial lagrange dp", vir_d, vir_d_ref, 5e-5)
    rh_ex, vir_ex = ck.pme_kspace_virial(
        jnp.transpose(jnp.fft.rfftn(rho_el.reshape(shape)), (1, 2, 0)),
        L, sm_el, shape, 0, False, xlast=True, bspline=True)
    _check("pme_kspace_virial xlast bspline el", vir_ex, vir_e, 1e-6)
    _check("pme_kspace_virial xlast rh", jnp.transpose(rh_ex, (2, 0, 1)).real, rh_e.real, 1e-6)
    pot_e = jnp.fft.irfftn(rh_e, s=shape, norm="backward").reshape(-1)
    pot_d = jnp.fft.irfftn(rh_d, s=shape, norm="backward").reshape(-1)

    # 4) PmeGather2 (swap=False and swap=True) + PmeGather2Win with bspline=True
    pe, gxe, gye, gze, pd, gxd, gyd, gzd = ck.pme_gather2(
        pos3, pot_e, pot_d, L, shape, inv_v_el * mscale, inv_v_dp * mscale, swap=False, bspline=True)
    for name, got, want in [("phi_e", pe, phi_e_ref), ("gxe", gxe, gxe_ref), ("gye", gye, gye_ref),
                            ("gze", gze, gze_ref), ("phi_d", pd, phi_d_ref), ("gxd", gxd, gxd_ref),
                            ("gyd", gyd, gyd_ref), ("gzd", gzd, gzd_ref)]:
        _check(f"pme_gather2 bspline {name}", got, want, 5e-5)
    pe_s, gxe_s, _, _, pd_s, gxd_s, _, _ = ck.pme_gather2(
        pos3, pot_d, pot_e, L, shape, inv_v_el * mscale, inv_v_dp * mscale, swap=True, bspline=True)
    _check("pme_gather2 swap phi_e", pe_s, pe, 1e-6)
    _check("pme_gather2 swap phi_d", pd_s, pd, 1e-6)
    _check("pme_gather2 swap gxe", gxe_s, gxe, 1e-6)
    _check("pme_gather2 swap gxd", gxd_s, gxd, 1e-6)

    # PmeGather2Win on slab [0, ns) with B=8 ghost planes
    B = min(8, ns // 2)
    pe3, pd3 = pot_e.reshape(shape), pot_d.reshape(shape)
    win_e = jnp.concatenate([pe3[n0 - B:], pe3[:ns], pe3[ns:ns + B]], axis=0).reshape(-1)
    win_d = jnp.concatenate([pd3[n0 - B:], pd3[:ns], pd3[ns:ns + B]], axis=0).reshape(-1)
    x_w = np.mod(np.asarray(pos3[0]), float(L[0]))
    mask0 = (x_w >= 0.0) & (x_w < 0.45 * float(L[0]))
    sub3 = tuple(p[mask0] for p in pos3)
    pw_e, gwx_e, _, _, pw_d, gwx_d, _, _ = ck.pme_gather2_win(
        sub3, win_e, win_d, L, shape, inv_v_el * mscale, inv_v_dp * mscale, False, 0, ns, B, bspline=True)
    assert int(ck._pme_over) == 0
    _check("pme_gather2_win bspline phi_e", pw_e, phi_e_ref[mask0], 5e-5)
    _check("pme_gather2_win bspline gxe", gwx_e, gxe_ref[mask0], 5e-5)
    _check("pme_gather2_win bspline phi_d", pw_d, phi_d_ref[mask0], 5e-5)
    _check("pme_gather2_win bspline gxd", gwx_d, gxd_ref[mask0], 5e-5)

    # 5) End-to-end pme_bspline=True 1-GPU & 2-GPU dual-mesh CUDA vs float64 JAX P3M + Lagrange dispersion
    eng_p3m = E.FlashSO3LR(
        params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]),
        keep_attention=True, kernels="cuda", kernel_precision="strict", pme_bspline=True, **pme_kw)
    e1, f1, w1 = eng_p3m.energy_forces_strain(R, diag=True)
    params64, statics64 = _load_params_cached("so3lr-tauri-m-2606", "float64", 12.0)
    eng64 = E.FlashSO3LR(
        params64, statics64, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]),
        kernels="pallas", pme_bspline=True, **pme_kw)
    e64, f64, w64 = eng64.energy_forces_strain(R, diag=True)
    _check("1GPU dual-mesh p3m energy", e1, e64, 1e-5)
    _check("1GPU dual-mesh p3m forces", f1, f64, 5e-4)
    _check("1GPU dual-mesh p3m strain", w1, w64, 5e-4)
    if len(jax.local_devices()) >= 2:
        eng2 = E.FlashSO3LR(
            params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]),
            devices=2, keep_attention=True, kernels="cuda", kernel_precision="strict",
            pme_bspline=True, **pme_kw)
        e2, f2, w2 = eng2.energy_forces_strain(R, diag=True)
        _check("2GPU dual-mesh p3m energy", e2, e1, 2e-6)
        _check("2GPU dual-mesh p3m forces", f2, f1, 5e-5)
        _check("2GPU dual-mesh p3m strain", w2, w1, 5e-5)


def test_flash_evaluate_helpers_and_evaluate_flash(monkeypatch):
    """CPU unit coverage for so3lr.flash.evaluate: charge_and_spin, _order, and
    evaluate_flash (unsupported elements, first-frame FlashUnavailable vs later raw
    re-raise, box_margin selection, and keep_predictions with finite/NaN/missing labels)."""
    from ase.calculators.singlepoint import SinglePointCalculator
    from so3lr.flash import evaluate as ev
    from so3lr.flash.md import FlashUnavailable

    a0 = _acetone()
    assert ev.charge_and_spin(a0) == (0.0, 0.0)
    a0.info = {"charge": -1, "multiplicity": 3}
    assert ev.charge_and_spin(a0) == (-1.0, 2.0)
    assert ev.charge_and_spin(a0, total_charge=2, num_unpaired_electrons=1) == (2.0, 1.0)
    a0.info = {"charge": None, "spin": 3}
    assert ev.charge_and_spin(a0) == (0.0, 2.0)

    w1 = _water((1, 1, 1))
    w2 = _scaled(w1, 1.1)
    w3 = w1.copy()
    ac = _acetone()
    frames = [w1, ac, w2, w3]
    systems = [(0.0, 0.0)] * 4
    order, boxes_move = ev._order(frames, systems, dict(kspace_electrostatics="pme"))
    assert boxes_move is True
    # Group 0 (periodic water: frames 0, 2, 3) comes before group 1 (free-space acetone: frame 1),
    # with identical-box frames 0 and 3 adjacent before the larger-box frame 2.
    assert order == [0, 3, 2, 1]
    order_static, boxes_static = ev._order([w1, w3, ac], [(0.0, 0.0)] * 3, {})
    assert boxes_static is False
    assert order_static == [0, 1, 2]

    # Unsupported elements fail before SinglePoints is constructed.
    bad = _acetone()
    bad.numbers[0] = 86
    monkeypatch.setattr(ev, "SinglePoints", lambda *a, **kw: pytest.fail("SinglePoints must not be called"))
    with pytest.raises(ValueError, match="Z=86"):
        ev.evaluate_flash([bad], {"model_path": "so3lr-tauri-s-2606"}, ("energy", "forces"))

    # First-frame error wraps in FlashUnavailable; later-frame error propagates raw.
    class _FailOn:
        def __init__(self, fail_at):
            self.fail_at = fail_at
            self.calls = 0

        def __call__(self, atoms, charge, spin):
            idx = self.calls
            self.calls += 1
            if idx == self.fail_at:
                raise RuntimeError(f"boom {idx}")
            return -1.0, np.zeros((len(atoms), 3), np.float64), idx == 0

    monkeypatch.setattr(ev, "SinglePoints", lambda *a, **kw: _FailOn(0))
    with pytest.raises(FlashUnavailable, match="RuntimeError: boom 0") as exc_info:
        ev.evaluate_flash([_acetone(), _acetone()], {"model_path": "so3lr-tauri-s-2606"}, ("energy",))
    assert isinstance(exc_info.value.__cause__, RuntimeError)

    monkeypatch.setattr(ev, "SinglePoints", lambda *a, **kw: _FailOn(1))
    with pytest.raises(RuntimeError, match="boom 1"):
        ev.evaluate_flash([_acetone(), _acetone()], {"model_path": "so3lr-tauri-s-2606"}, ("energy",))

    # Happy path with keep_predictions, finite/NaN/missing labels, and box_margin plumbing.
    seen_margins = []

    class _MockPoints:
        def __init__(self, settings, task="eval", box_margin=0.0):
            seen_margins.append((task, box_margin))
            self.calls = 0

        def __call__(self, atoms, charge, spin):
            self.calls += 1
            pred_e = -10.0 + float(charge)
            pred_f = np.ones((len(atoms), 3), np.float64) * 0.5
            return pred_e, pred_f, self.calls == 1

    monkeypatch.setattr(ev, "SinglePoints", _MockPoints)
    f0 = _water((1, 1, 1))[:3]
    f0.set_cell(np.diag([30.0, 30.0, 30.0]))
    f0.pbc = True
    f0.info["charge"] = 1
    f0.calc = SinglePointCalculator(f0, energy=-8.0, forces=np.zeros((3, 3), np.float64))
    f1 = f0.copy()
    f1.set_cell(np.diag([31.0, 31.0, 31.0]))
    f1_forces = np.full((3, 3), 0.5, np.float64)
    f1_forces[0, 0] = np.nan  # ignored by finite_label_errors
    f1.calc = SinglePointCalculator(f1, forces=f1_forces)  # energy label absent

    (tot_abs, tot_sq, tot_n), (t_first, t_rest, n_rest) = ev.evaluate_flash(
        [f0, f1], {"model_path": "so3lr-tauri-s-2606"}, ("energy", "forces"), keep_predictions=True)
    assert seen_margins == [("eval", check.NPT_BOX_MARGIN)]
    assert n_rest == 1 and t_first >= 0.0 and t_rest >= 0.0
    assert tot_n["energy"] == 1 and tot_abs["energy"] == pytest.approx(1.0) and tot_sq["energy"] == pytest.approx(1.0)
    assert tot_n["forces"] == 9 + 8
    assert tot_abs["forces"] == pytest.approx(9 * 0.5)
    assert tot_sq["forces"] == pytest.approx(9 * 0.25)
    assert f0.calc is None and f1.calc is None
    assert f0.info["energy_so3lr"] == pytest.approx(-9.0)
    assert f0.info["energy"] == pytest.approx(-8.0)
    assert "energy" not in f1.info
    assert f0.info["charge"] == 1
    np.testing.assert_allclose(f0.arrays["forces_so3lr"], 0.5)
    np.testing.assert_allclose(f0.arrays["forces"], 0.0)


def test_flash_domains_init_validation_and_helpers():
    """CPU unit coverage for so3lr.flash.domains: FlashDomains.__init__ guards,
    pick_splits with devices > 1 / custom kib_per_row, and pure geometry helpers."""
    from so3lr.flash import domains as D

    statics = dict(num_layers=3, cutoff=4.5, long_range_cutoff=12.0,
                   num_features=128, degrees=[1, 2, 3, 4], dtype=jnp.float32)
    z = np.array([8, 1, 1, 8, 1, 1], np.int32)
    box = np.diag([60.0, 60.0, 60.0])

    # Validation guards (split out from GPU test_domains_match_one_call + remaining branches)
    with pytest.raises(NotImplementedError, match="PME with domains"):
        D.FlashDomains({}, statics, z, box, splits=(2, 2, 2), pme_electrostatics=(2.0, 1.55))
    with pytest.raises(NotImplementedError, match="PME with domains"):
        D.FlashDomains({}, statics, z, box, splits=(2, 2, 2), pme_dispersion=(2.0, 1.55))
    with pytest.raises(ValueError, match="devices="):
        D.FlashDomains({}, statics, z, box, splits=(2, 2, 2), devices=0)
    with pytest.raises(ValueError, match="devices="):
        D.FlashDomains({}, statics, z, box, splits=(2, 2, 2), devices=len(jax.local_devices()) + 1)
    with pytest.raises(ValueError, match="at least one above 1"):
        D.FlashDomains({}, statics, z, box, splits=(1, 1, 1))
    with pytest.raises(ValueError, match="three positive counts"):
        D.FlashDomains({}, statics, z, box, splits=(2, 2))
    with pytest.raises(ValueError, match="three positive counts"):
        D.FlashDomains({}, statics, z, box, splits=(2, 0, 1))
    skew = box.copy()
    skew[0, 1] = 1.0
    with pytest.raises(ValueError, match="orthorhombic"):
        D.FlashDomains({}, statics, z, skew, splits=(2, 2, 2))
    with pytest.raises(ValueError, match="narrower than the halo"):
        D.FlashDomains({}, statics, z, box, splits=(6, 1, 1))
    with pytest.raises(ValueError, match="overlaps itself"):
        D.FlashDomains({}, statics, z, np.diag([40.0, 40.0, 40.0]), splits=(2, 1, 1))

    # Pure helpers: _halo, _pad, _domain_of, _inside, _dummies
    assert D._halo(statics) == pytest.approx(3 * 4.5 + 0.1)
    assert D._pad(1000) == 1024 and D._pad(1024) == 2048
    dom = D.FlashDomains({}, statics, z, box, splits=(2, 2, 1))
    assert dom.nd == 4
    R = jnp.asarray([
        [1.0, 1.0, 5.0],     # domain (0, 0, 0) -> 0
        [35.0, 1.0, 5.0],    # domain (1, 0, 0) -> 2
        [1.0, 35.0, 5.0],    # domain (0, 1, 0) -> 1
        [59.0, 59.0, 5.0],   # domain (1, 1, 0) -> 3 (in halo of (0,0,0) across periodic seam)
        [-1.0, 31.0, 5.0],   # wraps to (59, 31, 5) -> domain (1, 1, 0) -> 3
        [45.0, 45.0, 5.0],   # deep inside (1, 1, 0), outside h=2 halo of (0, 0, 0)
    ], jnp.float64)
    np.testing.assert_array_equal(np.asarray(dom._domain_of(R)), [0, 2, 1, 3, 3, 3])
    inside = np.asarray(dom._inside(R, (0, 0, 0), h=2.0))
    np.testing.assert_array_equal(inside, [True, False, False, True, True, False])
    dummies = dom._dummies([60.0, 60.0, 60.0], h=2.0, count=5)
    assert dummies.shape == (5, 3)
    assert np.all(dummies[:, 0] >= 30.0 + 2.0 * 2.0 + dom.rc + 0.5)

    # pick_splits: devices > 1 balancing actually changes k vs devices=1, plus custom kib_per_row
    big_box = np.diag([400.0] * 3)
    assert D.pick_splits(20_000_000, big_box, statics, 16 << 30, devices=1) == (3, 3, 3)
    assert D.pick_splits(20_000_000, big_box, statics, 16 << 30, devices=8) == (4, 4, 4)
    assert D.pick_splits(10 ** 5, np.diag([200.0] * 3), statics, 64 << 30, kib_per_row=1.0) == (1, 1, 1)
    assert D.pick_splits(10 ** 7, np.diag([200.0] * 3), statics, 8 << 30, kib_per_row=10.0)[0] > 1


def _fake_cuda_eng(**kw):
    from types import SimpleNamespace
    statics = dict(num_layers=3, cutoff=4.5, long_range_cutoff=12.0, num_features=128,
                   num_heads=4, degrees=[1, 2, 3, 4], dtype=jnp.float32)
    base = dict(n=100_000, nl=100_000, statics=statics, dtype=jnp.float32,
                F=128, nh=4, G=32, M=24, sh=32, K=64, split=False, blocks=False,
                keep=True, keep_attention=True, staged=False)
    base.update(kw)
    return SimpleNamespace(**base)


def test_cuda_variant_unsupported_and_planning(monkeypatch):
    """CPU unit coverage for cuda.variant, cuda.unsupported, cuda.plan, and cuda.pick_mode."""
    from so3lr.flash import cuda
    from so3lr.flash.cuda import build

    # variant: valid M / L and invalid shapes
    assert cuda.variant(_fake_cuda_eng()) == M_VARIANT
    l_statics = dict(num_layers=3, cutoff=4.5, long_range_cutoff=12.0, num_features=256,
                     num_heads=8, degrees=[1, 1, 2, 2, 3, 3, 4, 4], dtype=jnp.float32)
    assert cuda.variant(_fake_cuda_eng(F=256, nh=8, M=48, sh=64, statics=l_statics)) == L_VARIANT
    assert cuda.variant(_fake_cuda_eng(G=16)) is None
    assert cuda.variant(_fake_cuda_eng(nh=6)) is None
    assert cuda.variant(_fake_cuda_eng(sh=30)) is None
    assert cuda.variant(_fake_cuda_eng(statics=dict(_fake_cuda_eng().statics, degrees=[1, 2, 3, 5]))) is None

    # unsupported: every guard branch
    monkeypatch.setattr(cuda, "problem", lambda: "no nvcc (stub)")
    assert cuda.unsupported(_fake_cuda_eng()) == "no nvcc (stub)"
    monkeypatch.setattr(cuda, "problem", lambda: None)
    monkeypatch.setattr(build, "smem", lambda: SMEM_163K)
    assert cuda.unsupported(_fake_cuda_eng(dtype=jnp.float64)) == "float64"
    assert "32 features per head" in cuda.unsupported(_fake_cuda_eng(G=16))
    assert "Pallas kernels" in cuda.unsupported(_fake_cuda_eng(split=True))
    assert "Pallas kernels" in cuda.unsupported(_fake_cuda_eng(blocks=True))
    assert cuda.unsupported(_fake_cuda_eng(), precision="strict") is None
    monkeypatch.setattr(build, "smem", lambda: SMEM_48K)
    assert "more shared memory" in cuda.unsupported(_fake_cuda_eng(), precision="fast")

    # plan: kept, chunked, staged cap, and too-small
    monkeypatch.setattr(build, "smem", lambda: SMEM_163K)
    eng = _fake_cuda_eng(n=100_000, nl=100_000)
    assert cuda.plan(eng, 64 * cuda.GIB, "strict") == (None, None)
    kept = cuda.kept_bytes(eng, "strict")
    budget, why = cuda.plan(eng, kept - cuda.GIB, "strict")
    assert why is None and budget is not None and budget >= cuda.MIN_CHUNK
    eng_staged = _fake_cuda_eng(n=2_000_000, nl=2_000_000, staged=True)
    b_staged, why_s = cuda.plan(eng_staged, 40 * cuda.GIB, "strict")
    assert why_s is None and b_staged <= cuda.STAGE_SHARE * 40 * cuda.GIB
    assert cuda.plan(eng, 1 << 28, "strict")[0] is None
    assert "chunk of rows" in cuda.plan(eng, 1 << 28, "strict")[1]

    # pick_mode: fast, too-small, unsupported, and fallback from fast -> default
    fake_params = {
        "feature_embeddings_0": {"Embed_0": {"embedding": np.zeros((1, 128), np.float32)}},
        "layers_0": {"attention_block": {"spherical_filter1_layer_1": {"kernel": np.zeros((1, 32), np.float32)}}},
    }
    statics = _fake_cuda_eng().statics
    assert cuda.pick_mode(10_000, 32 * cuda.GIB, fake_params, statics, "strict") == ("fast", None)
    assert cuda.pick_mode(10_000, 1 << 20, fake_params, statics, "strict")[0] is None
    assert cuda.pick_mode(10_000, 32 * cuda.GIB, fake_params, dict(statics, dtype=jnp.float64), "strict") == (None, "float64")
    monkeypatch.setattr(
        cuda, "plan",
        lambda e, free, prec: (None, "fast does not fit") if not e.staged else (cuda.MIN_CHUNK, None),
    )
    assert cuda.pick_mode(10_000, 16 * cuda.GIB, fake_params, statics, "strict") == ("default", None)


def test_cuda_replan_and_build_helpers(monkeypatch):
    """CPU unit coverage for CudaKernels.replan, build.bwd_copies, build.arch, and build.problem."""
    from types import SimpleNamespace
    from so3lr.flash import cuda
    from so3lr.flash.cuda import build

    monkeypatch.setattr(cuda, "problem", lambda: None)
    monkeypatch.setattr(build, "smem", lambda: SMEM_163K)

    def _bare_ck(eng_obj, chunk, free, budget):
        ck = object.__new__(cuda.CudaKernels)
        ck.eng, ck.precision = eng_obj, "strict"
        ck._chunk, ck._free, ck._budget = chunk, free, budget
        ck._pp = ck._pord = ck._heads_vjp = None
        ck._post_vjp, ck._proj = {}, {}
        wired = []
        ck.wire = lambda: wired.append(True)
        return ck, wired

    ck_fixed, wired = _bare_ck(_fake_cuda_eng(n=10_000, nl=10_000), chunk=512, free=None, budget=None)
    ck_fixed.replan()
    # Balanced chunking over nl=10_000: 20 equal chunks of 500 rows (ceil(10_000 / ceil(10_000 / 512))).
    assert not wired and ck_fixed._chunk == 512 and ck_fixed.chunk == 500

    e_rep = _fake_cuda_eng(n=50_000, nl=50_000, K=64)
    ck_kept, wired = _bare_ck(e_rep, chunk=None, free=64 * cuda.GIB, budget=None)
    ck_kept.replan()
    assert not wired and ck_kept._budget is None and ck_kept.chunk is None

    need_before = cuda.kept_bytes(e_rep, "strict")
    e_rep.K = 192
    ck_switch, wired = _bare_ck(e_rep, chunk=None, free=need_before + cuda.GIB, budget=None)
    ck_switch.replan()
    assert wired == [True] and ck_switch._budget is not None
    assert 1 <= ck_switch.chunk <= e_rep.nl and ck_switch.kib > 0.0

    ck_tiny, wired = _bare_ck(_fake_cuda_eng(n=500_000, nl=500_000, K=256), chunk=None, free=1 << 28, budget=None)
    ck_tiny.replan()
    assert wired == [True] and ck_tiny._budget == cuda.MIN_CHUNK

    # build.kernel_flags user flag passthrough, layer0_flags, bwd_copies, arch
    monkeypatch.setenv("SO3LR_CUDA_FLAGS", "-lineinfo")
    monkeypatch.setattr(build, "smem", lambda: SMEM_227K)
    sf = build.kernel_flags(M_VARIANT, precision="strict")
    assert sf["fwd"][0] == "attn_pair7.cu" and "-lineinfo" in sf["fwd"][1]
    assert build.layer0_flags(M_VARIANT, 8)[0] == "layer0.cu" and "-DVT=8" in build.layer0_flags(M_VARIANT, 8)[1]
    assert build.bwd_copies(M_VARIANT, "strict") == 1
    assert build.bwd_copies(L_VARIANT, "strict") == 2
    monkeypatch.setattr(build, "smem", lambda: SMEM_80K)
    assert build.bwd_copies(M_VARIANT, "fast") == 2

    for cc, expected_arch in (("8.0", "sm_80"), ("9.0", "sm_90a"), ("10.0", "sm_100")):
        monkeypatch.setattr(jax, "local_devices", lambda cc=cc: [SimpleNamespace(compute_capability=cc)])
        assert build.arch() == expected_arch
        # machine code alone where every GPU is this one; PTX too for another kind beside it
        assert build.target(expected_arch) == [f"--gpu-architecture={expected_arch.replace('sm_', 'compute_')}",
                                               f"--gpu-code={expected_arch}"]
        monkeypatch.setattr(jax, "local_devices", lambda cc=cc: [SimpleNamespace(compute_capability=c)
                                                                 for c in (cc, "12.0")])
        assert build.target(expected_arch) == [f"-arch={expected_arch}"]

    # build.problem: every branch (clearing @cache before & after)
    try:
        build.problem.cache_clear()
        monkeypatch.setattr(jax, "local_devices", lambda: (_ for _ in ()).throw(RuntimeError("no init")))
        assert "no JAX device" in build.problem()

        build.problem.cache_clear()
        monkeypatch.setattr(jax, "local_devices", lambda: [SimpleNamespace(platform="cpu")])
        assert "no GPU" in build.problem()

        build.problem.cache_clear()
        monkeypatch.setattr(jax, "local_devices", lambda: [SimpleNamespace(platform="gpu", compute_capability="9.0")])
        monkeypatch.setattr(build, "is_rocm", lambda: True)
        assert build.problem() == "an AMD GPU"

        build.problem.cache_clear()
        monkeypatch.setattr(build, "is_rocm", lambda: False)
        monkeypatch.setattr(jax, "local_devices", lambda: [SimpleNamespace(platform="gpu", compute_capability="7.5")])
        assert "compute capability 7.5" in build.problem()

        build.problem.cache_clear()
        monkeypatch.setattr(jax, "local_devices", lambda: [SimpleNamespace(platform="gpu", compute_capability="9.0")])
        monkeypatch.setattr(build, "smem", lambda: (_ for _ in ()).throw(build.BuildError("driver err")))
        assert "shared memory unknown" in build.problem()

        build.problem.cache_clear()
        monkeypatch.setattr(build, "smem", lambda: SMEM_163K)
        monkeypatch.setattr(build, "nvcc_path", lambda: (_ for _ in ()).throw(RuntimeError("nvcc not found")))
        assert "nvcc not found" in build.problem()

        build.problem.cache_clear()
        monkeypatch.setattr(build, "nvcc_path", lambda: "/usr/bin/nvcc")
        assert build.problem() is None
    finally:
        build.problem.cache_clear()


def test_check_reserve_gpu_validate_and_settings_edge_cases(monkeypatch):
    """CPU unit coverage for check.reserve_gpu, check.validate_options, and
    check.settings_problem edge branches."""
    import os
    from unittest import mock

    # Isolate os.environ so reserve_gpu's untracked writes never leak across tests or workers.
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
        check.reserve_gpu(dict(SETTINGS, engine="auto"))
        assert os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.97"

        os.environ.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
        check.reserve_gpu(dict(SETTINGS, engine="flash", flash_devices=2))
        assert os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.90"

        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.55"
        check.reserve_gpu(dict(SETTINGS, engine="auto"))
        assert os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.55"

        os.environ.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
        check.reserve_gpu(dict(SETTINGS, engine="standard"))
        assert "XLA_PYTHON_CLIENT_MEM_FRACTION" not in os.environ

        check.reserve_gpu(dict(SETTINGS, observables=["dipole"]))
        assert "XLA_PYTHON_CLIENT_MEM_FRACTION" not in os.environ

    # validate_options: bool and negative flash_devices
    for bad in (dict(flash_devices=True), dict(flash_devices=-1)):
        with pytest.raises(ValueError, match="flash_devices"):
            check.validate_options(bad)

    # settings_problem: atom_mask_path, kspace_interp_nodes != 4, bad task, bad ensemble
    assert "mask file" in check.settings_problem(dict(SETTINGS, atom_mask_path="mask.txt"))
    assert "4 nodes" in check.settings_problem(dict(SETTINGS, kspace_electrostatics="pme", kspace_interp_nodes=6))
    assert "not nph" in check.settings_problem(dict(SETTINGS, ensemble="nph"))
    with pytest.raises(ValueError, match="task must be one of"):
        check.settings_problem(SETTINGS, task="bogus")


def test_layer0_helpers():
    """CPU unit coverage for so3lr.flash.layer0 pure helpers: problem, padded, ev_columns."""
    from types import SimpleNamespace
    from so3lr.flash import layer0

    assert layer0.problem(SimpleNamespace(x0_table=np.zeros((16, 128)))) is None
    why = layer0.problem(SimpleNamespace(x0_table=np.zeros((17, 128))))
    assert why is not None and "17 elements" in why

    for t_in, expected in ((1, 2), (2, 2), (3, 4), (4, 4), (5, 8), (9, 16), (16, 16)):
        assert layer0.padded(t_in) == expected

    cols = layer0.ev_columns([1, 2], [(0, 0), (3, 3)])
    assert len(cols) == 3 + 5
    assert cols[:3] == ((0, 0, 0, -1.0), (0, 1, 1, -1.0), (0, 2, 2, -1.0))
    assert cols[3:] == ((1, 3, 3, 1.0), (1, 4, 4, 1.0), (1, 5, 5, 1.0), (1, 6, 6, 1.0), (1, 7, 7, 1.0))


def test_cuda_wire_chunked_keeps_engine_per_atom_methods_and_wave4_flags(monkeypatch):
    """Chunked CUDA mode leaves _project/_post/_heads/_head_backward on the engine's memory-safe
    tiled implementations, fast kernel_flags enable Wave 4 packing, and radial-SVD rmin_idx uses
    all system species (eng.zu) even when eng.z is a single-species placeholder (FlashDomains)."""
    from so3lr.flash import cuda as fcuda
    from so3lr.flash.cuda import build as fbuild

    monkeypatch.setattr(fbuild, "smem", lambda: SMEM_227K)
    flags_m = fbuild.kernel_flags(M_VARIANT, precision="fast")
    for flag in ("-DQK16=1", "-DV16=1", "-DG16=1", "-DRAD16_F=2", "-DRAD16_D=2"):
        assert flag in flags_m["fwd"][1] and flag in flags_m["bwd"][1]
    assert "-DGSPLIT=1" in flags_m["bwd"][1]
    assert "-DUSE_BWD_V4" in flags_m["bwd"][1]

    atoms = _water((1, 1, 1))
    eng = _engine("so3lr-tauri-s-2606", atoms, "float32", keep_attention=True, kernels="pallas")
    ck = object.__new__(fcuda.CudaKernels)
    ck.eng = eng
    ck._chunk = 32
    ck._budget = None
    ck.wire()
    for name in ("_project", "_post", "_heads", "_head_backward"):
        assert name not in eng.__dict__, f"chunked wire() must not override eng.{name}"
    assert "_attend" in eng.__dict__ and "_attention_backward_pass" in eng.__dict__

    ck._chunk = None
    ck.wire()
    for name in ("_project", "_post", "_heads", "_head_backward", "_layer_forward", "_layer_backward", "_head_local"):
        assert name in eng.__dict__, f"kept wire() must bind eng.{name}"
    assert "_attend" not in eng.__dict__ and "_attention_backward_pass" not in eng.__dict__

    # FlashDomains constructs engines with placeholder z and full species list elements=(zu, counts).
    # _system_rmin_idx must inspect eng.zu (e.g. H+O with O placeholder, or C+N where rmin(N,N)<rmin(C,C)).
    params, statics = _load_params_cached("so3lr-tauri-s-2606", "float32")
    eng_dom = E.FlashSO3LR(params, statics, np.full(4, 8, np.int32), np.asarray(atoms.cell[:]),
                           elements=(np.array([1, 8], np.int32), np.array([2, 2], np.int32)),
                           kernels="pallas")
    eng_o_only = E.FlashSO3LR(params, statics, np.full(4, 8, np.int32), np.asarray(atoms.cell[:]),
                              kernels="pallas")
    assert fcuda._system_rmin_idx(eng_dom) < fcuda._system_rmin_idx(eng_o_only)


@CUDA
def test_cuda_wave4_fast_paths_and_batched_p3m():
    """Single-GPU fast mode activates Wave 4 kernels (bwd_gather_proj, FusedPostV2, folded
    FusedHeads, QK16/V16/G16, mixed-FP16 radial tables, contiguous f3) and batched P3M (equal
    and unequal electrostatics/dispersion meshes) matching float64 references."""
    _skip_without_tiles("so3lr-tauri-m-2606")
    from so3lr.flash.cuda import build as fbuild
    atoms = _water((2, 2, 2))
    R = atoms.get_positions()
    R64, R32 = jnp.asarray(R, jnp.float64), jnp.asarray(R, jnp.float32)

    for label, kw in (
        ("pme-equal", dict(pme_electrostatics=(2.0, 1.55), pme_dispersion=(2.0, 1.55), pme_bspline=False)),
        ("p3m-equal", dict(pme_electrostatics=(2.0, 1.55), pme_dispersion=(2.0, 1.55), pme_bspline=True)),
        ("p3m-unequal", dict(pme_electrostatics=(2.0, 1.55), pme_dispersion=(2.0, 3.0), pme_bspline=True)),
    ):
        ref = _engine("so3lr-tauri-m-2606", atoms, "float64", kernels="pallas", **kw)
        e_ref, f_ref, w_ref = ref.energy_forces_strain(R64, diag=True)

        eng = _engine("so3lr-tauri-m-2606", atoms, "float32", keep_attention=True,
                      kernels="cuda", kernel_precision="fast", **kw)
        ck = eng.cuda_kernels
        assert ck is not None and ck.is_fp16
        assert ck.use_qk16 and ck.use_v16 and ck.use_g16 and ck.rad16
        if fbuild.smem()[0] >= 225000:
            assert ck._use_post_v2 and ck._use_folded_heads and ck._use_gather_proj
        e, f, w = eng.energy_forces_strain(R32, diag=True)
        _check(f"{label} energy", e, e_ref, 5e-4)
        _check(f"{label} forces", f, f_ref, 2e-2)
        _check(f"{label} strain", w, w_ref, 2e-2)
        f_rms = float(np.sqrt(np.mean((np.asarray(f, np.float64) - np.asarray(f_ref, np.float64)) ** 2)))
        assert f_rms <= 1.0e-3, f"Wave4 CUDA fast ({label}) RMS {f_rms:.4e} > 1.0e-3"


@CUDA
def test_cuda_wave4_large_n_8warp_tail():
    """Systems with n > 16384 and non-multiple-of-128 atom count exercise the 8-warp
    FusedPostV2 / folded FusedHeads dispatch and tail masking."""
    _skip_without_tiles("so3lr-tauri-s-2606")
    from so3lr.flash.cuda import build as fbuild
    atoms = _water((4, 5, 5))[:-3]  # 19197 atoms (> 16384, 19197 % 128 == 125)
    assert len(atoms) > 16384 and len(atoms) % 128 != 0
    R32 = jnp.asarray(atoms.get_positions(), jnp.float32)
    ref = _engine("so3lr-tauri-s-2606", atoms, "float32", keep_attention=True,
                  kernels="cuda", kernel_precision="strict")
    e_ref, f_ref, w_ref = ref.energy_forces_strain(R32, diag=True)
    eng = _engine("so3lr-tauri-s-2606", atoms, "float32", keep_attention=True,
                  kernels="cuda", kernel_precision="fast")
    ck = eng.cuda_kernels
    if fbuild.smem()[0] >= 225000:
        assert ck._use_post_v2 and ck._use_folded_heads
    e, f, w = eng.energy_forces_strain(R32, diag=True)
    assert ck._fused_heads_hits > 0 or ck._heads_vjp_hits > 0
    _check("large-n energy", e, e_ref, 5e-4)
    _check("large-n forces", f, f_ref, 2e-2)
    _check("large-n strain", w, w_ref, 2e-2)
    f_rms = float(np.sqrt(np.mean((np.asarray(f, np.float64) - np.asarray(f_ref, np.float64)) ** 2)))
    assert f_rms <= 2.0e-3, f"Large-n CUDA fast RMS {f_rms:.4e} > 2.0e-3"


@CUDA
@pytest.mark.parametrize("kprec,pme_bspline", [("strict", False), ("fast", False), ("strict", True)])
def test_respa_single_vjp_identities(kprec, pme_bspline):
    """Single-VJP symplectic r-RESPA-n matches exact energy/forces at n=1, satisfies
    F_comb == F_fast + n * (F_exact - F_fast) at n=4 in one backward pass (for both PME and
    P3M electrostatics), and cuts slow force RMS by >5x via Ewald self/bg + mean-field splitting."""
    atoms = _water((2, 2, 2))
    R = jnp.asarray(atoms.get_positions(), jnp.float64)
    pme = dict(pme_electrostatics=(2.0, 1.55), pme_dispersion=(2.0, 1.55), pme_bspline=pme_bspline)
    eng = _engine("so3lr-tauri-m-2606", atoms, "float32", keep_attention=True,
                  kernels="cuda", kernel_precision=kprec, **pme)
    e_ex, f_ex, o_ex, _ = eng._jit(R, eng.box)
    assert int(o_ex) == 0
    mf = eng.respa_mean_field(R)
    z0_mf = tuple(jnp.zeros_like(a) for a in mf)

    _, ec1 = eng.respa_fns(n_respa=1, move_self_bg=True)
    e1, f1, o1, _ = ec1(R, eng.box, mf)
    assert int(o1) == 0
    _check("respa n=1 energy", e1, e_ex, 1e-6)
    f1_rms = float(np.sqrt(np.mean((np.asarray(f1, np.float64) - np.asarray(f_ex, np.float64)) ** 2)))
    assert f1_rms < 1e-4, f"RESPA n=1 dF_rms {f1_rms:.3e} eV/A"

    ef4, ec4 = eng.respa_fns(n_respa=4, move_self_bg=True)
    _, ff4, of4, _ = ef4(R, eng.box, mf)
    e4, fc4, oc4, _ = ec4(R, eng.box, mf)
    assert int(of4) == 0 and int(oc4) == 0
    _check("respa n=4 energy", e4, e_ex, 1e-6)
    f_ref4 = np.asarray(ff4, np.float64) + 4.0 * (np.asarray(f_ex, np.float64) - np.asarray(ff4, np.float64))
    f4_rms = float(np.sqrt(np.mean((np.asarray(fc4, np.float64) - f_ref4) ** 2)))
    tol_f4 = 2e-4 if kprec == "strict" else 1e-3
    assert f4_rms < tol_f4, f"RESPA n=4 single-VJP identity dF_rms {f4_rms:.3e} eV/A"

    ef_naive, _ = eng.respa_fns(n_respa=4, move_self_bg=False)
    _, f_naive, _, _ = ef_naive(R, eng.box, z0_mf)
    slow_naive = float(np.sqrt(np.mean((np.asarray(f_ex, np.float64) - np.asarray(f_naive, np.float64)) ** 2)))
    slow_mf = float(np.sqrt(np.mean((np.asarray(f_ex, np.float64) - np.asarray(ff4, np.float64)) ** 2)))
    assert slow_naive / slow_mf > 5.0, f"slow force reduction {slow_naive / slow_mf:.2f}x <= 5x"


@CUDA
def test_cuda_verlet_skin_exact_nvt_npt():
    """Exact Verlet neighbor-list skin (verlet_fn and respa_verlet_fns) reproduces exact
    fresh-grid energy/forces across automatic cache hits and rebuilds under both NVT motion
    and NPT (affine and non-affine) box scaling, and rejects unsupported small boxes."""
    atoms = _water((2, 2, 2))
    R0 = jnp.asarray(atoms.get_positions(), jnp.float64)
    pme = dict(pme_electrostatics=(2.0, 1.55), pme_dispersion=(2.0, 1.55))
    eng = _engine("so3lr-tauri-m-2606", atoms, "float32", keep_attention=True,
                  kernels="cuda", kernel_precision="strict", **pme)
    L0 = eng.box.astype(jnp.float64)
    skin = 0.8
    eval_vl = eng.verlet_fn(skin=skin)
    ef_std, ec_std = eng.respa_fns(4)
    ef_vl, ec_vl = eng.respa_verlet_fns(4, skin=skin)
    mf = eng.respa_mean_field(R0, L0)

    def _check_exact_neighbor_set(R_cur, L_cur, vl_cur):
        _, perm_v, z_v, el_v, nbr_s, cnt_s, _ = vl_cur
        Rs_v = R_cur[perm_v] if eng.sort_atoms else R_cur
        with eng._atoms(z_v, el_v, L_cur):
            nb_v = jax.jit(lambda x: eng.cuda_kernels.build_from_skin(
                eng._pos3(x), nbr_s, cnt_s, need_lr=False))(Rs_v)
            eng.cuda_kernels.clear()
        nbr_got, cnt_got = np.asarray(nb_v[3]), np.asarray(nb_v[4])
        Rp = np.asarray(Rs_v, np.float64)
        Lp = np.asarray(L_cur, np.float64)
        d = Rp[:, None, :] - Rp[None, :, :]
        d -= Lp * np.floor(d / Lp + 0.5)
        r2 = np.sum(d * d, axis=-1)
        np.fill_diagonal(r2, np.inf)
        mask = r2 < float(eng.rc) ** 2
        cnt_exp = mask.sum(axis=1)
        np.testing.assert_array_equal(cnt_got, cnt_exp)
        for i in range(len(Rp)):
            np.testing.assert_array_equal(nbr_got[i, :cnt_exp[i]], np.flatnonzero(mask[i]))

    rng = np.random.default_rng(7)
    vl = eng.verlet_init(R0, L0, skin=skin)
    R = R0
    rebuilds = 0
    for step in range(12):
        # Cumulative ~0.07 A/step random displacement -> exercises both cache hits and rebuilds
        R = R + jnp.asarray(rng.normal(0.0, 0.05, size=R0.shape), jnp.float64)
        e_ref, f_ref, o_ref, _ = eng._jit(R, L0)
        prev_ref = vl[0]
        e_vl, f_vl, o_vl, _, vl = eval_vl(R, L0, vl)
        if not bool(jnp.array_equal(prev_ref, vl[0])):
            rebuilds += 1
        assert int(o_ref) == 0 and int(o_vl) == 0
        assert abs(float(e_vl - e_ref)) * 1000.0 / len(atoms) < 1e-3
        assert float(jnp.max(jnp.abs(f_vl - f_ref))) * 1000.0 < 1.0
        if step in (0, 2, 5, 11):
            _check_exact_neighbor_set(R, L0, vl)
        if step in (0, 5, 11):
            _, ff_ref, _, _ = ef_std(R, L0, mf)
            _, ff_vl, _, _, _ = ef_vl(R, L0, mf, vl)
            _, fc_ref, _, _ = ec_std(R, L0, mf)
            _, fc_vl, _, _, _ = ec_vl(R, L0, mf, vl)
            assert float(jnp.max(jnp.abs(ff_vl - ff_ref))) * 1000.0 < 1.0
            assert float(jnp.max(jnp.abs(fc_vl - fc_ref))) * 1000.0 < 1.0
    assert 0 < rebuilds < 12, f"expected both hits and rebuilds, got {rebuilds}/12"

    # NPT affine and non-affine box scaling (exact FP64 fractional rebuild check)
    for mode in ("affine", "non_affine"):
        vl = eng.verlet_init(R0, L0, skin=skin)
        for step in range(6):
            scale = jnp.asarray(1.0 + 0.008 * np.sin(0.9 * (step + 1)), jnp.float64)
            Ln = L0 * scale
            noise = jnp.asarray(rng.normal(0.0, 0.04, size=R0.shape), jnp.float64)
            Rn = (R0 * scale + noise) if mode == "affine" else (R0 + noise)
            e_ref, f_ref, o_ref, _ = eng._jit(Rn, Ln)
            e_vl, f_vl, o_vl, _, vl = eval_vl(Rn, Ln, vl)
            assert int(o_ref) == 0 and int(o_vl) == 0
            assert abs(float(e_vl - e_ref)) * 1000.0 / len(atoms) < 1e-3
            assert float(jnp.max(jnp.abs(f_vl - f_ref))) * 1000.0 < 1.0
            if step in (1, 4):
                _check_exact_neighbor_set(Rn, Ln, vl)

    # Reject small boxes (ks > 0 or box < 3*(rc + skin))
    small = _water((1, 1, 1))
    eng_small = _engine("so3lr-tauri-m-2606", small, "float32", keep_attention=True, kernels="cuda")
    with pytest.raises(ValueError):
        eng_small.verlet_fn(skin=skin)
    with pytest.raises(ValueError):
        eng.verlet_fn(skin=10.0)


@GPUS
@CUDA
def test_cuda_mgpu_slab_pme_mismatched_and_batched(monkeypatch):
    """All-rank slab PME/P3M handles mismatched meshes (single-mesh slab), matched meshes
    (batched 2-mesh slab on P >= 4), and dual-slab (slab_el + slab_dp), exercising both
    windowed local+ghost gather (SO3LR_PME_WIN=auto) and full all_gather (SO3LR_PME_WIN=0)
    without window overflow or rebuilds."""
    ndev = len(jax.local_devices())
    if ndev < 2:
        pytest.skip("requires >= 2 GPUs")
    atoms = _water((4, 4, 4))  # 12,288 atoms in uniform 49.6 A box -> halo on, no window overflow
    R = jnp.asarray(atoms.get_positions(), jnp.float64)
    monkeypatch.setattr(E, "_PME_SLAB_MIN_ELEMS", 64 ** 3)
    P_test = 4 if ndev >= 4 else 2
    cases = [
        ("mismatched_p3m", (2.0, 1.55), (2.0, 3.0), True),    # 128^3 / 64^3: slab_el + non-slab dp
        ("both_slab_pme",  (2.0, 0.7),  (2.0, 1.55), False),  # 256^3 / 128^3: slab_el + slab_dp
    ]
    if P_test >= 4:
        cases.append(("matched_p3m", (2.0, 1.55), (2.0, 1.55), True))  # 128^3 / 128^3: batched 2-mesh slab
    for label, pel, pdp, bs in cases:
        pme_kw = dict(pme_electrostatics=pel, pme_dispersion=pdp,
                      pme_bspline=bs, remove_net_force=True)
        ref = _engine("so3lr-tauri-m-2606", atoms, "float32", devices=1, keep_attention=True,
                      kernels="cuda", kernel_precision="strict", **pme_kw)
        e_ref, f_ref, w_ref = ref.energy_forces_strain(R, diag=True)
        for win_flag in ("auto", "0"):
            monkeypatch.setenv("SO3LR_PME_WIN", win_flag)
            eng = _engine("so3lr-tauri-m-2606", atoms, "float32", devices=P_test, keep_attention=True,
                          kernels="cuda", kernel_precision="strict", **pme_kw)
            assert eng.halo_H > 0, f"{label}: expected slab halo active"
            builds_before = eng.builds
            e, f, w = eng.energy_forces_strain(R, diag=True)
            assert eng.builds == builds_before, f"{label} win={win_flag}: unexpected overflow rebuild"
            if win_flag == "auto":
                assert not eng._no_pme_win, f"{label}: windowed slab-PME gather overflowed"
            _check(f"{label} win={win_flag} E", e, e_ref, 2e-6)
            _check(f"{label} win={win_flag} F", f, f_ref, 5e-5)
            _check(f"{label} win={win_flag} W", w, w_ref, 5e-5)


@GPUS
@CUDA
def test_cuda_mgpu_fast_kernels_and_fp16_halo():
    """Multi-GPU fast CUDA path with slab halo active enables FusedPostV2, FusedHeadsFolded,
    BwdGatherProj, and FP16 backward gdx halo exchange (both F=128 tauri-m with odd N and
    F=256 tauri-l), matching 1-GPU fast accuracy bounds."""
    if len(jax.local_devices()) < 2:
        pytest.skip("requires >= 2 GPUs")
    pme_kw = dict(pme_electrostatics=(2.0, 1.55), pme_dispersion=(2.0, 3.0),
                  pme_bspline=True, remove_net_force=True)
    # Long axis 74.4 A ensures halo_H > 0 at P=2 for both tauri-m and tauri-l cutoffs; odd N.
    atoms = _water((6, 3, 3))[:-3]
    R = jnp.asarray(atoms.get_positions(), jnp.float64)
    from so3lr.flash.cuda import build as fbuild
    expect_v2 = fbuild.smem()[0] >= 65536
    for model in ("so3lr-tauri-m-2606", "so3lr-tauri-l-2606"):
        _skip_without_tiles(model)
        ref = _engine(model, atoms, "float32", devices=1, keep_attention=True,
                      kernels="cuda", kernel_precision="fast", **pme_kw)
        e_ref, f_ref, w_ref = ref.energy_forces_strain(R, diag=True)
        eng = _engine(model, atoms, "float32", devices=2, keep_attention=True,
                      kernels="cuda", kernel_precision="fast", **pme_kw)
        assert eng.halo_H > 0, f"{model}: expected slab halo active in fast P=2 test"
        ck = eng.cuda_kernels
        assert ck.use_g16 is True
        assert ck._use_post_v2 is expect_v2
        assert ck._use_folded_heads is expect_v2
        assert ck._use_gather_proj is expect_v2
        e, f, w = eng.energy_forces_strain(R, diag=True)
        _check(f"{model} fast P=2 E", e, e_ref, 2e-5)
        f_rms = float(np.sqrt(np.mean((np.asarray(f, np.float64) - np.asarray(f_ref, np.float64)) ** 2)))
        assert f_rms < 5e-4, f"{model} fast P=2 dF_rms={f_rms:.2e}"
        _check(f"{model} fast P=2 W", w, w_ref, 5e-4)


@GPUS
@CUDA
def test_cuda_mgpu_verlet_skin_and_respa():
    """Multi-GPU exact Verlet neighbor-list skin (compact P-sharded skin table, reuse +
    rebuild + box scaling, halo active) and multi-GPU single-VJP symplectic r-RESPA-4 (both
    strict and fast, odd N) match fresh-grid multi-GPU forces and exact single-VJP identities."""
    ndev = len(jax.local_devices())
    if ndev < 2:
        pytest.skip("requires >= 2 GPUs")
    P_test = 4 if ndev >= 4 else 2
    atoms = _water((max(6, 2 * P_test), 3, 3))[:-5]  # odd N with halo active at P=2 and P=4
    R0 = jnp.asarray(atoms.get_positions(), jnp.float64)
    pme_kw = dict(pme_electrostatics=(2.0, 1.55), pme_dispersion=(2.0, 3.0),
                  pme_bspline=True, remove_net_force=True)
    rng = np.random.default_rng(19)
    for prec in ("strict", "fast"):
        eng = _engine("so3lr-tauri-m-2606", atoms, "float32", devices=P_test, keep_attention=True,
                      kernels="cuda", kernel_precision=prec, box_margin=0.03, **pme_kw)
        assert eng.halo_H > 0, "expected slab halo active in multi-GPU Verlet/r-RESPA test"
        L0 = eng.box.astype(jnp.float64)
        R_r, L_r = eng._rep(R0), eng._rep(L0)
        vl = eng.verlet_init(R_r, L_r, skin=0.8)
        assert eng.halo_H > 0
        assert vl[4].addressable_shards[0].data.shape[0] == eng.nl
        assert vl[5].addressable_shards[0].data.shape == (eng.nl,)
        eval_vl = eng.verlet_fn(skin=0.8)

        # Cache hit + box scale + forced rebuild
        R_cur, L_cur = R0, L0
        for amp, sc, want_reb in ((0.0, 1.0, False), (0.04, 1.004, False), (0.35, 1.0, True)):
            if amp > 0:
                R_cur = jnp.mod(R_cur + jnp.asarray(rng.uniform(-amp, amp, R0.shape), jnp.float64), L_cur)
            if sc != 1.0:
                R_cur, L_cur = R_cur * sc, L_cur * sc
            Rr, Lr = eng._rep(R_cur), eng._rep(L_cur)
            e_ref, f_ref, o_ref, _ = eng._jit(Rr, Lr)
            e_vl, f_vl, o_vl, _, vl_new = eval_vl(Rr, Lr, vl)
            assert int(o_ref) == 0 and int(o_vl) == 0
            assert (not bool(jnp.array_equal(vl[0], vl_new[0]))) is want_reb
            vl = vl_new
            tol_rms = 2e-5 if prec == "strict" else 5e-4
            f_rms = float(np.sqrt(np.mean((np.asarray(f_vl, np.float64) - np.asarray(f_ref, np.float64)) ** 2)))
            assert f_rms < tol_rms, f"mgpu skin {prec} dF_rms={f_rms:.2e}"

        # Multi-GPU single-VJP r-RESPA-4 identity (with Verlet skin)
        mf = eng.respa_mean_field(R_r, L_r, move_self_bg=True)
        e_ex, f_ex, _, _ = eng._jit(R_r, L_r)
        vl0 = eng.verlet_init(R_r, L_r, skin=0.8)
        ef, ec = eng.respa_verlet_fns(n_respa=4, skin=0.8, move_self_bg=True)
        _, f_f, ov_f, _, vl1 = ef(R_r, L_r, mf, vl0)
        e_c, f_c, ov_c, _, _ = ec(R_r, L_r, mf, vl1)
        assert int(ov_f) == 0 and int(ov_c) == 0
        _check(f"mgpu respa {prec} E", e_c, e_ex, 2e-6 if prec == "strict" else 5e-5)
        f_exp = np.asarray(f_f, np.float64) + 4.0 * (np.asarray(f_ex, np.float64) - np.asarray(f_f, np.float64))
        id_rms = float(np.sqrt(np.mean((np.asarray(f_c, np.float64) - f_exp) ** 2)))
        assert id_rms < (5e-5 if prec == "strict" else 1e-3), f"mgpu respa {prec} id_rms={id_rms:.2e}"


@GPUS
@CUDA
def test_domains_lean_shard_map_parity_and_budget(monkeypatch):
    """FlashDomains lean recompute-in-Sweep-3 shard_map (forced via SO3LR_DOMAINS_LEAN=1,
    auto-selected when k_dom saved states exceed memory budget while 1 domain fits, and
    runtime OOM fallback from kept to lean) matches FlashSO3LR in both strict and fast modes."""
    from so3lr.flash import domains as domains_mod
    from so3lr.flash.domains import FlashDomains
    if len(jax.local_devices()) < 2:
        pytest.skip("requires >= 2 GPUs")
    atoms = _water((6, 3, 3))
    params, statics = _load_params_cached("so3lr-tauri-m-2606", "float32", 10.0)
    args = (params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]))
    R = jnp.asarray(atoms.get_positions(), jnp.float64)
    ref_K, ref_l0 = 64, True
    er_strict = fr_strict = None
    for prec in ("strict", "fast"):
        ref = E.FlashSO3LR(*args, keep_attention=True, kernel_precision=prec)
        er, fr = ref.energy_forces(R)
        if prec == "strict":
            ref_K, ref_l0 = max(ref.K, 64), (ref._l0 is not None)
            er_strict, fr_strict = er, fr
        monkeypatch.setenv("SO3LR_DOMAINS_SHARD_MAP", "1")
        monkeypatch.setenv("SO3LR_DOMAINS_LEAN", "1")
        dom = FlashDomains(*args, splits=(4, 1, 1), devices=2, keep_attention=True, kernel_precision=prec)
        try:
            e, f = dom.energy_forces(R)
            assert dom._sm is not None and dom._sm["mode"] == "lean"
            _check(f"domains lean {prec} E", e, er, 2e-6 if prec == "strict" else 5e-5)
            f_rms = float(np.sqrt(np.mean((np.asarray(f, np.float64) - np.asarray(fr, np.float64)) ** 2)))
            assert f_rms < (5e-5 if prec == "strict" else 5e-4)
        finally:
            dom.close()

    # Auto budget switch: k_dom=2 doesn't fit kept (2.33 * one_state) but fits lean (1.33 * one_state).
    # Pin _free_bytes() to a fixed constant so the budget does not shift after eng1 is built.
    monkeypatch.setenv("SO3LR_DOMAINS_LEAN", "auto")
    from so3lr.flash.cuda import saved_state_bytes
    from so3lr.flash import md as flash_md
    fixed_free = flash_md._free_bytes()
    monkeypatch.setattr(flash_md, "_free_bytes", lambda: fixed_free)
    dom_auto = FlashDomains(*args, splits=(4, 1, 1), devices=2, keep_attention=True, kernel_precision="strict")
    counts_loc, _ = dom_auto._measure_counts_on_dev0(R)
    n_pad1 = domains_mod._pad(max(counts_loc))
    one_s = saved_state_bytes(n_pad1, ref_K, statics, "strict", ref_l0)
    monkeypatch.setattr(domains_mod, "_DOMAINS_STATE_MEM_FRAC", (1.8 * one_s) / fixed_free)
    try:
        e_a, f_a = dom_auto.energy_forces(R)
        assert dom_auto._sm is not None and dom_auto._sm["mode"] == "lean"
    finally:
        dom_auto.close()

    # Runtime OOM fallback: kept shard_map hitting RESOURCE_EXHAUSTED rebuilds in lean mode.
    monkeypatch.setattr(domains_mod, "_DOMAINS_STATE_MEM_FRAC", 0.60)
    dom_oom = FlashDomains(*args, splits=(4, 1, 1), devices=2, keep_attention=True, kernel_precision="strict")
    try:
        counts_loc, counts_lr = dom_oom._measure_counts_on_dev0(R)
        sm0 = dom_oom._build_shard_map(R, counts_loc, counts_lr)
        assert sm0 is not None and sm0["mode"] == "kept"

        def _boom(*_a, **_kw):
            raise RuntimeError("RESOURCE_EXHAUSTED: Out of memory")

        dom_oom._sm["fn"] = _boom
        e_o, f_o = dom_oom.energy_forces(R)
        assert dom_oom._sm is not None and dom_oom._sm["mode"] == "lean"
        _check("domains oom->lean E", e_o, er_strict, 2e-6)
        f_rms = float(np.sqrt(np.mean((np.asarray(f_o, np.float64) - np.asarray(fr_strict, np.float64)) ** 2)))
        assert f_rms < 5e-5
    finally:
        dom_oom.close()


@GPUS
@CUDA
def test_mgpu_md_verlet_skin_and_respa_driver(tmp_path, monkeypatch):
    """End-to-end perform_md_flash on flash_devices=2 with verlet_skin + respa_lr (NVT +
    checkpoint restart) and NPT + verlet_skin compiles the cycle loop once (cache_size == 1)."""
    from ase.io import write
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import md as fmd
    atoms = _water((6, 3, 3))  # 74.4 A long axis keeps halo_H > 0 with rc + skin at P=2
    inp = tmp_path / "water.xyz"
    write(inp, atoms)
    base = dict(
        YAML_DEFAULTS,
        input_file=str(inp), output_format="hdf5",
        model_path="so3lr-tauri-m-2606", precision="mixed",
        md_dt=0.0005, md_T=300.0, md_cycles=2, md_steps=4, save_buffer=2,
        relax_before_run=False, flash_devices=2, flash_kernels="cuda",
        kspace_electrostatics="p3m", kspace_dispersion="pme",
        lr_cutoff=12.0, seed=3, overwrite=True,
    )
    # 1) NVT + verlet_skin + respa_lr=2 + checkpoint restart
    ckpt = tmp_path / "respa_ckpt.npz"
    captured = []
    orig_build = fmd.build_engine
    monkeypatch.setattr(fmd, "build_engine", lambda *a, **kw: (captured.append(orig_build(*a, **kw)[0]) or (captured[-1], False)))
    fmd.perform_md_flash(dict(
        base, ensemble="nvt", verlet_skin=0.8, respa_lr=2,
        output_file=str(tmp_path / "nvt1.hdf5"), log_file=str(tmp_path / "nvt1.log"),
        restart_save_path=str(ckpt),
    ))
    assert ckpt.exists() and len(captured) == 1
    loop_key = (("respa", True), 2)
    assert loop_key in captured[0].loops and captured[0].loops[loop_key]._cache_size() == 1
    # Restart from checkpoint on flash_devices=2
    fmd.perform_md_flash(dict(
        base, ensemble="nvt", verlet_skin=0.8, respa_lr=2, md_cycles=1,
        output_file=str(tmp_path / "nvt2.hdf5"), log_file=str(tmp_path / "nvt2.log"),
        restart_load_path=str(ckpt),
    ), restart=True)
    # 2) NPT + verlet_skin=0.8 on flash_devices=2
    fmd.perform_md_flash(dict(
        base, ensemble="npt", md_P=1.0, verlet_skin=0.8,
        output_file=str(tmp_path / "npt.hdf5"), log_file=str(tmp_path / "npt.log"),
    ))
    npt_key = (("npt", True), 4)
    assert npt_key in captured[-1].loops and captured[-1].loops[npt_key]._cache_size() == 1


@functools.cache
def _cuda_fused_ref64(model, shape, drop_tail, l0_tab):
    atoms = _water(shape)[:-drop_tail] if drop_tail else _water(shape)
    R = atoms.get_positions()
    kw = {} if model == "so3lr" else dict(pme_electrostatics=(2.0, 1.55))
    ref = _engine(model, atoms, "float64", kernels="pallas", layer0_tables=l0_tab, **kw)
    e_ref, f_ref, w_ref = ref.energy_forces_strain(jnp.asarray(R, jnp.float64), diag=True)
    return tuple(np.asarray(x, np.float64) for x in (e_ref, f_ref, w_ref))


@CUDA
@pytest.mark.parametrize("model,kprec,tol_e,tol_f,rms_lim", [
    ("so3lr-tauri-m-2606", "fast",   5e-4, 2e-2, 1.2e-3),
    ("so3lr-tauri-m-2606", "strict", 1e-5, 5e-4, 5e-5),
    ("so3lr-tauri-l-2606", "fast",   5e-4, 2e-2, 1.2e-3),
    ("so3lr-tauri-l-2606", "strict", 1e-5, 5e-4, 5e-5),
])
def test_cuda_post_v2_and_gather_proj_f128_f256(model, kprec, tol_e, tol_f, rms_lim):
    """FusedPostV2 and folded FusedHeads in fast mode (FP16x3, SMEM-pinned for n > 2048)
    and BwdGatherProj in both fast (FP16x3) and strict (TF32x3) modes match float64 across
    F=128 and F=256, including odd tail atom counts."""
    _skip_without_tiles(model)
    from so3lr.flash.cuda import build as fbuild
    atoms = _water((2, 3, 2))[:-3]  # 2301 atoms (> 2048, odd tail for 48/96-row tiles)
    assert len(atoms) > 2048 and len(atoms) % 16 != 0
    R32 = jnp.asarray(atoms.get_positions(), jnp.float32)
    e_ref, f_ref, w_ref = _cuda_fused_ref64(model, (2, 3, 2), 3, True)

    eng = _engine(model, atoms, "float32", keep_attention=True,
                  kernels="cuda", kernel_precision=kprec, pme_electrostatics=(2.0, 1.55))
    ck = eng.cuda_kernels
    assert ck is not None and ck.precision == kprec
    max_optin = fbuild.smem()[0]
    req_proj, _, _, _, _, req_pv2 = ck._smem_reqs
    assert ck._use_gather_proj == (max_optin >= req_proj and (kprec == "strict" or ck.copies == 1))
    want_v2 = (kprec == "fast" and max_optin >= req_pv2)
    assert ck._use_post_v2 is want_v2 and ck._use_folded_heads is want_v2
    e, f, w = eng.energy_forces_strain(R32, diag=True)
    _check(f"{model}-{kprec} energy", e, e_ref, tol_e)
    _check(f"{model}-{kprec} forces", f, f_ref, tol_f)
    _check(f"{model}-{kprec} strain", w, w_ref, max(tol_f, 2e-4))
    f_rms = float(np.sqrt(np.mean((np.asarray(f, np.float64) - f_ref) ** 2)))
    assert f_rms <= rms_lim, f"{model} ({kprec}) dF_rms {f_rms:.4e} > {rms_lim:.4e}"
    if model == "so3lr-tauri-m-2606" and kprec == "fast" and want_v2:
        try:
            ck._heads_prec = "highest"
            e_ov, f_ov, _ = eng.energy_forces_strain(R32, diag=True)
            _check(f"{model}-heads-ov energy", e_ov, e_ref, tol_e)
            _check(f"{model}-heads-ov forces", f_ov, f_ref, tol_f)
        finally:
            ck._heads_prec_ov = None
            ck.clear()


@CUDA
@pytest.mark.parametrize("sort_atoms", [True, False])
def test_cuda_verlet_step_unsorted_and_anisotropic_npt(sort_atoms):
    """Fused device-only VerletStep reproduces fresh-grid evaluations across cache hits,
    displacement rebuilds, and anisotropic orthorhombic box scaling with sort_atoms on or off."""
    atoms = _water((2, 2, 2))
    R0 = jnp.asarray(atoms.get_positions(), jnp.float64)
    pme = dict(pme_electrostatics=(2.0, 1.55))
    eng = _engine("so3lr-tauri-s-2606", atoms, "float32", keep_attention=True,
                  kernels="cuda", kernel_precision="fast", sort_atoms=sort_atoms, **pme)
    L0 = eng.box.astype(jnp.float64)
    skin = 0.8
    eval_vl = eng.verlet_fn(skin=skin)
    vl = eng.verlet_init(R0, L0, skin=skin)
    rng = np.random.default_rng(19)
    R = R0
    rebuilds = 0
    for step in range(8):
        aniso = jnp.asarray([1.0 + 0.006 * np.sin(step), 1.0 - 0.005 * np.cos(step), 1.0 + 0.004 * (step % 3)],
                            jnp.float64)
        Ln = L0 * (aniso if step >= 4 else 1.0)
        R = R + jnp.asarray(rng.normal(0.0, 0.06, size=R0.shape), jnp.float64)
        e_ref, f_ref, o_ref, w_ref = eng._jit(R, Ln)
        prev_ref = vl[0]
        e_vl, f_vl, o_vl, w_vl, vl = eval_vl(R, Ln, vl)
        if not bool(jnp.array_equal(prev_ref, vl[0])):
            rebuilds += 1
        assert int(o_ref) == 0 and int(o_vl) == 0
        assert abs(float(e_vl - e_ref)) * 1000.0 / len(atoms) < 2e-2
        assert float(jnp.max(jnp.abs(f_vl - f_ref))) * 1000.0 < 3.0
        assert float(jnp.max(jnp.abs(w_vl - w_ref))) * 1000.0 / len(atoms) < 5e-2
    assert 0 < rebuilds < 8, f"expected both cache hits and rebuilds (sort_atoms={sort_atoms}), got {rebuilds}/8"


@CUDA
@pytest.mark.parametrize("model,kprec,l0_tab,tol_e,tol_f,rms_lim", [
    ("so3lr",              "fast",   True,  5e-4, 2e-2, 6.0e-4),
    ("so3lr",              "strict", True,  1e-5, 5e-4, 5.0e-5),
    ("so3lr",              "fast",   False, 5e-4, 2e-2, 6.0e-4),
    ("so3lr-tauri-m-2606", "fast",   False, 5e-4, 2e-2, 1.5e-3),
    ("so3lr-tauri-l-2606", "strict", False, 1e-5, 5e-4, 5.0e-5),
])
def test_cuda_legacy_so3lr_fast_and_gather_gfv(model, kprec, l0_tab, tol_e, tol_f, rms_lim):
    """CUDA fast mode keeps FP32 Q/K on legacy so3lr while enabling FP16x3 saved-activation
    post-attention, FP16x3 QK32/V16 projections, and BwdGatherProj, and routes layer-0 backward
    through BwdGatherGFV whenever layer-0 element-pair tables are disabled."""
    _skip_without_tiles(model)
    from so3lr.flash.cuda import build as fbuild
    atoms = _water((2, 2, 2))[:-3]  # 1533 atoms (odd tail, neutral H2O stoichiometry)
    R32 = jnp.asarray(atoms.get_positions(), jnp.float32)
    kw = {} if model == "so3lr" else dict(pme_electrostatics=(2.0, 1.55))
    e_ref, f_ref, w_ref = _cuda_fused_ref64(model, (2, 2, 2), 3, l0_tab)

    eng = _engine(model, atoms, "float32", keep_attention=True,
                  kernels="cuda", kernel_precision=kprec, layer0_tables=l0_tab, **kw)
    ck = eng.cuda_kernels
    assert ck is not None and ck.precision == kprec
    if not l0_tab:
        assert eng._l0 is None and ck.l0_prefix is None
    if model == "so3lr" and kprec == "fast":
        assert ck.is_fp16 and not ck.use_qk16 and ck.use_v16 and ck.use_g16
        max_optin = fbuild.smem()[0]
        req_proj, req_p128, *_ = ck._smem_reqs
        assert ck._fused_post_kind == (128 if max_optin >= req_p128 else None) and not ck._use_post_v2
        assert ck._use_proj_fp16x3 == (max_optin >= req_proj)
        assert ck._use_gather_proj == (max_optin >= req_proj and ck.copies == 1)
    e, f, w = eng.energy_forces_strain(R32, diag=True)
    _check(f"{model}-{kprec}-l0={int(l0_tab)} energy", e, e_ref, tol_e)
    _check(f"{model}-{kprec}-l0={int(l0_tab)} forces", f, f_ref, tol_f)
    _check(f"{model}-{kprec}-l0={int(l0_tab)} strain", w, w_ref, max(tol_f, 2e-4))
    f_rms = float(np.sqrt(np.mean((np.asarray(f, np.float64) - f_ref) ** 2)))
    if model == "so3lr" and kprec == "fast" and fbuild.fast_tiles(ck.variant)["bwd"].du16:
        rms_lim = 9.0e-4
    assert f_rms <= rms_lim, f"{model} ({kprec}, l0={l0_tab}) dF_rms {f_rms:.4e} > {rms_lim:.4e}"
