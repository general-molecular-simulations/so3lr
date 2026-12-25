"""CPU and GPU tests for exact Verlet neighbor-list skin (--verlet-skin) and single-VJP
symplectic r-RESPA (--respa-lr) in SO3LR-Flash MD."""
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import jax_md
import numpy as np
import pytest
from ase.io import read

from so3lr.flash import respa as R_int
from so3lr.flash.engine import SkinLayoutError

jax.config.update("jax_enable_x64", True)
DATA = Path(__file__).parent / "test_data"


def _water64():
    return read(DATA / "water_64.xyz")


class _HarmonicWaterToy:
    """Lightweight differentiable potential for water_64.xyz (harmonic O-H/H-H + soft repulsion)."""

    def __init__(self, atoms):
        R = np.asarray(atoms.get_positions(), np.float64)
        L = np.diag(np.asarray(atoms.cell[:], np.float64))
        n_mol = len(atoms) // 3
        O = np.arange(0, 3 * n_mol, 3)
        H1, H2 = O + 1, O + 2
        self.ia = jnp.asarray(np.concatenate([O, O, H1]), jnp.int32)
        self.ib = jnp.asarray(np.concatenate([H1, H2, H2]), jnp.int32)
        d = R[np.asarray(self.ia)] - R[np.asarray(self.ib)]
        d = d - L * np.round(d / L)
        self.r0 = jnp.asarray(np.linalg.norm(d, axis=-1), jnp.float64)
        self.O = jnp.asarray(O, jnp.int32)
        self.n_mol = n_mol

    def energy(self, R, L):
        d = R[self.ia] - R[self.ib]
        d = d - L * jnp.round(d / L)
        r = jnp.sqrt(jnp.sum(d * d, axis=-1) + 1e-12)
        e_bond = 15.0 * jnp.sum((r - self.r0) ** 2)
        Ro = R[self.O]
        diff = Ro[:, None, :] - Ro[None, :, :]
        diff = diff - L * jnp.round(diff / L)
        r2 = jnp.sum(diff * diff, axis=-1) + jnp.eye(self.n_mol, dtype=R.dtype) * 100.0
        # Soft intermolecular pair interaction (smooth at large r, gives non-zero virial)
        e_nb = 0.05 * jnp.sum((3.0 ** 2 / (r2 + 2.0)) ** 3)
        return e_bond + e_nb


class _RespaSkinToyEngine:
    """Minimal FlashSO3LR stand-in exposing verlet_init, verlet_fn, respa_mean_field,
    respa_fns, and respa_verlet_fns around _HarmonicWaterToy."""
    P, device_mesh, K, maxh, vacuum, cuda_kernels, kernel_precision, box_margin = \
        1, None, 0, 0, False, None, "strict", 0.03
    _rot, per_axis = None, staticmethod(lambda w: w)          # an orthorhombic box

    def __init__(self, atoms, overflows=0, reference=None, fail_skin_after_widen=False,
                 respa_fast_overflows=0, bad_verlet_init_error=False):
        self.toy = _HarmonicWaterToy(atoms if reference is None else reference)
        self.loops, self.overflows, self._overflowed, self.builds, self._own = {}, overflows, False, 0, False
        self.vl_inits = 0
        self.ef_calls = 0
        self.fail_skin_after_widen = fail_skin_after_widen
        self.respa_fast_overflows = respa_fast_overflows
        self.bad_verlet_init_error = bad_verlet_init_error
        self._layout(np.diag(atoms.cell[:]))
        self._jit = jax.jit(self._energy_forces)

    def _layout(self, L):
        self.L = [float(v) for v in L]
        self.L_lo = [v * (1.0 - self.box_margin) for v in self.L]
        self.box = jnp.asarray(self.L)

    def _energy_forces(self, R, L=None, perm=None):
        L = self.box if L is None else L

        def strained(eps):
            return self.toy.energy(R * (1.0 + eps), L * (1.0 + eps))
        e, g = jax.value_and_grad(self.toy.energy)(R, L)
        w = jax.grad(strained)(jnp.zeros(3, R.dtype))
        over = self.overflows > 0 and not self._own
        self._overflowed |= over
        return e, -g, jnp.asarray(int(over)), w

    def widen(self):
        self.overflows = max(0, self.overflows - 1)
        self.respa_fast_overflows = max(0, self.respa_fast_overflows - 1)
        self._overflowed = False
        self.loops = {}
        self.builds += 1

    def energy_forces_strain(self, R, diag=False):
        self.ef_calls += 1
        if self._overflowed and self.overflows > 0:
            self.widen()
        self._own = True
        try:
            e, f, _, w = self._jit(R, self.box)
        finally:
            self._own = False
        return e, f, (w if diag else w.sum())

    def energy_forces(self, R):
        return self.energy_forces_strain(R)[:2]

    def set_box(self, L, exact_mesh=False):
        L = [float(v) for v in np.asarray(L, np.float64).reshape(-1)[:3]]
        if all(lo <= v <= (1.0 + self.box_margin) * b for v, lo, b in zip(L, self.L_lo, self.L)):
            self.box = jnp.asarray(L)
            return
        self._layout(L)
        self.loops, self.builds = {}, self.builds + 1

    def _skin_layout(self, skin):
        if skin <= 0:
            raise SkinLayoutError("skin must be > 0")
        if self.fail_skin_after_widen and self.builds > 0:
            raise SkinLayoutError("K_skin=544 exceeds EllSort 512 SMEM limit; reduce skin")
        return 4.5 + float(skin), 64, (3, 3, 3)

    def verlet_init(self, R, L=None, skin=0.8):
        self._skin_layout(skin)
        if self.bad_verlet_init_error:
            raise ValueError("unrelated bug inside verlet_init")
        self.vl_inits += 1
        L_arr = self.box if L is None else jnp.asarray(L, jnp.float64)
        return (jnp.asarray(R, jnp.float64), L_arr.astype(jnp.float64), jnp.zeros((), jnp.int32))

    def verlet_fn(self, skin=0.8):
        self._skin_layout(skin)

        @jax.jit
        def eval_vl(R, L, vl):
            e, f, over, w = self._energy_forces(R, L)
            return e, f, over, w, (vl[0], vl[1], vl[2] + 1)
        return eval_vl

    def respa_mean_field(self, R, L=None, move_self_bg=True):
        # Position-dependent split so restart reproducibility genuinely requires checkpointed mf.
        w = 0.70 + 0.08 * jnp.sin(jnp.sum(jnp.asarray(R, jnp.float64)))
        return (w, 1.0 - w)

    def respa_fns(self, n_respa=4, move_self_bg=True):
        @jax.jit
        def eval_fast(R, L, mf, perm=None):
            e, f, over, w = self._energy_forces(R, L, perm=perm)
            if self.respa_fast_overflows > 0:
                over = jnp.asarray(1)
            return mf[0] * e, mf[0] * f, over, mf[0] * w

        @jax.jit
        def eval_comb(R, L, mf, perm=None):
            e, f, over, w = self._energy_forces(R, L, perm=perm)
            scale = mf[0] + float(n_respa) * mf[1]
            return e, scale * f, over, scale * w
        return eval_fast, eval_comb

    def respa_verlet_fns(self, n_respa=4, skin=0.8, move_self_bg=True):
        self._skin_layout(skin)
        ef_r, ec_r = self.respa_fns(n_respa=n_respa, move_self_bg=move_self_bg)

        @jax.jit
        def eval_fast(R, L, mf, vl):
            e, f, over, w = ef_r(R, L, mf)
            return e, f, over, w, (vl[0], vl[1], vl[2] + 1)

        @jax.jit
        def eval_comb(R, L, mf, vl):
            e, f, over, w = ec_r(R, L, mf)
            return e, f, over, w, (vl[0], vl[1], vl[2] + 1)
        return eval_fast, eval_comb


def _run_md(tmp_path, name, monkeypatch, atoms, factory, **change):
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import md as flash_md
    d = tmp_path / name
    d.mkdir()
    s = dict(
        YAML_DEFAULTS,
        input_file=str(DATA / "water_64.xyz"),
        output_file=str(d / "out.hdf5"),
        output_format="hdf5",
        log_file=str(d / "out.log"),
        ensemble="nvt",
        precision="mixed",
        model_path="so3lr-tauri-m-2606",
        lr_cutoff=12.0,
        relax_before_run=False,
        md_dt=0.0005,
        md_cycles=4,
        md_steps=8,
        save_buffer=2,
        restart_save_path=str(d / "r.npz"),
        md_T=300.0,
        seed=7,
    )
    s.update(change)
    monkeypatch.chdir(d)
    engines = []

    def build(a, settings, dtype, **kw):
        engines.append(factory(a))
        return engines[-1], False

    monkeypatch.setattr(flash_md, "flash_problem", lambda settings, atoms, task="md": None)
    monkeypatch.setattr(flash_md, "build_engine", build)
    flash_md.perform_md_flash(s, restart=s.get("restart_load_path") is not None, atoms=atoms.copy())
    return d, (d / "out.log").read_text(), engines


def _final(d):
    with np.load(d / "r.npz") as f:
        return {k: f[k] for k in f.files}


def test_verlet_skin_and_respa_settings_and_cli(tmp_path, monkeypatch):
    """Settings normalisation, check.HANDLED classification, refusals, and CLI flags for
    verlet_skin and respa_lr."""
    from click.testing import CliRunner
    from so3lr.cli import so3lr_cli, so3lr_md
    from so3lr.cli.so3lr_cli import known_yaml_keys
    from so3lr.flash import check
    from so3lr.md_settings_validation import (
        flash_only_md, normalize_respa_lr, normalize_verlet_skin, validate_md_counts)

    for key in ("verlet_skin", "respa_lr"):
        assert key in known_yaml_keys() and key in check.HANDLED

    assert normalize_verlet_skin(None) is None
    assert normalize_verlet_skin(False) is None
    assert normalize_verlet_skin(0.0) is None
    assert normalize_verlet_skin(0.8) == 0.8
    for bad in (-0.5, float("nan"), float("inf"), True, "0.8"):
        with pytest.raises(ValueError):
            normalize_verlet_skin(bad)

    assert normalize_respa_lr(None) == 1
    assert normalize_respa_lr(1) == 1
    assert normalize_respa_lr(4) == 4
    for bad in (0, -2, True, 2.5, "2"):
        with pytest.raises(ValueError):
            normalize_respa_lr(bad)

    validate_md_counts(dict(md_steps=100, respa_lr=4))
    with pytest.raises(ValueError, match="multiple of respa_lr"):
        validate_md_counts(dict(md_steps=25, respa_lr=4))

    assert flash_only_md(dict(verlet_skin=0.8)) == "verlet_skin 0.8"
    assert flash_only_md(dict(respa_lr=2)) == "respa_lr 2"

    base = dict(ensemble="nvt", lr_cutoff=12.0, md_steps=100)
    assert check.settings_problem(dict(base, verlet_skin=0.8)) is None
    assert check.settings_problem(dict(base, respa_lr=2)) is None
    assert "CUDA" in check.settings_problem(dict(base, verlet_skin=0.8, flash_kernels="pallas"))
    assert check.settings_problem(dict(base, verlet_skin=0.8, flash_devices=2)) is None
    assert check.settings_problem(dict(base, respa_lr=2, flash_devices=2)) is None
    assert "CUDA" in check.settings_problem(dict(base, respa_lr=2, flash_devices=2, flash_kernels="pallas"))
    assert "enhanced sampling" in check.settings_problem(dict(base, verlet_skin=0.8, do_enhanced_sampling=True))
    assert "flash_mode fast" in check.settings_problem(dict(base, verlet_skin=0.8, flash_mode="lean"))
    assert "MTK" in check.settings_problem(dict(base, ensemble="npt", respa_lr=2))
    assert "fixed atoms" in check.settings_problem(dict(base, respa_lr=2, fixed_atom_indices=[0]))
    assert check.settings_problem(dict(base, verlet_skin=0.8, fixed_atom_indices=[0], relax_before_run=False)) is None

    atoms = _water64()
    assert "verlet_skin" in check.cpu_problem(dict(base, verlet_skin=0.8), atoms)
    assert "respa_lr" in check.cpu_problem(dict(base, respa_lr=2), atoms)
    assert "3 * (rc + skin)" in check.structure_problem(dict(base, verlet_skin=0.8), atoms, 4.5)

    # Standard engine refuses both
    with pytest.raises(ValueError, match="flash engine only"):
        so3lr_md.perform_md(dict(base, engine="standard", verlet_skin=0.8))
    with pytest.raises(ValueError, match="flash engine only"):
        so3lr_md.perform_md(dict(base, engine="standard", respa_lr=2))

    # CLI flags reach settings (and are absent when omitted)
    shutil.copy(DATA / "water_64.xyz", tmp_path / "water.xyz")
    calls = []
    monkeypatch.setattr(so3lr_cli, "_execute_md", lambda settings, **kw: calls.append(settings))
    res = CliRunner().invoke(
        so3lr_cli.cli,
        ["nvt", "--input", str(tmp_path / "water.xyz"), "--verlet-skin", "0.8", "--respa-lr", "2", "--md-steps", "20"])
    assert res.exit_code == 0, res.output
    assert calls[-1]["verlet_skin"] == 0.8 and calls[-1]["respa_lr"] == 2
    res0 = CliRunner().invoke(so3lr_cli.cli, ["nvt", "--input", str(tmp_path / "water.xyz"), "--md-steps", "20"])
    assert res0.exit_code == 0, res0.output
    assert "verlet_skin" not in calls[-1] and "respa_lr" not in calls[-1]


def test_respa_nve_reversibility_and_second_order():
    """Single-VJP r-RESPA-n is time-reversible to ~1e-10 and second-order O(dt^2) in energy."""
    atoms = _water64()
    toy = _HarmonicWaterToy(atoms)
    box = jnp.asarray(np.diag(atoms.cell[:]), jnp.float64)
    mass = jnp.asarray(atoms.get_masses(), jnp.float64)[:, None]
    R0 = jnp.asarray(atoms.get_positions(), jnp.float64)

    g_fast = jax.grad(lambda R: 0.75 * toy.energy(R, box))
    g_slow = jax.grad(lambda R: 0.25 * toy.energy(R, box))

    def eval_fast(R, car):
        return -g_fast(R), car

    def eval_comb(R, car):
        return toy.energy(R, box), -g_fast(R) - 3.0 * g_slow(R), car

    dt = jnp.asarray(0.005, jnp.float64)
    kT = jnp.asarray(0.02585, jnp.float64)
    P0 = jnp.sqrt(mass * kT) * jax.random.normal(jax.random.PRNGKey(3), R0.shape, dtype=jnp.float64)
    P0 = P0 - mass * (jnp.sum(P0, 0) / jnp.sum(mass))
    _, F_comb0, _ = eval_comb(R0, None)
    st0 = jax_md.simulate.NVEState(R0, P0, F_comb0, mass)

    macro = R_int.respa_nve(eval_fast, eval_comb, dt, 3, box)
    run_n = jax.jit(lambda s, n: jax.lax.fori_loop(0, n, lambda _, c: macro(c[0], c[2]), (s, jnp.zeros(()), None)))
    st_mid, _, _ = run_n(st0, 5)
    st_back, _, _ = run_n(st_mid.set(momentum=-st_mid.momentum), 5)
    diff = st_back.position - st0.position
    diff = diff - box * jnp.round(diff / box)
    np.testing.assert_allclose(diff, 0.0, atol=1e-10)
    np.testing.assert_allclose(-st_back.momentum, st0.momentum, atol=1e-10)

    def energy_std(dt_val, n_macro):
        m_step = R_int.respa_nve(eval_fast, eval_comb, dt_val, 3, box)

        def body(st, _):
            st1, pe, _ = m_step(st, None)
            ke = jax_md.quantity.kinetic_energy(momentum=st1.momentum, mass=st1.mass)
            return st1, pe + ke
        _, Etot = jax.jit(lambda s: jax.lax.scan(body, s, None, length=n_macro))(st0)
        return float(np.std(np.asarray(Etot)))

    ratio = energy_std(dt, 15) / energy_std(0.5 * dt, 30)
    assert ratio > 3.2, f"expected ~4x O(dt^2) reduction, got {ratio:.2f}"


@pytest.mark.parametrize("ensemble,extra", [
    ("nve", dict()),
    ("nvt", dict()),
    ("nvt-langevin", dict()),
    ("npt", dict(md_P=1.0)),
    ("npt", dict(md_P=1.0, npt_coupling="semi-isotropic")),
])
def test_md_driver_verlet_skin_exact_and_overflow(tmp_path, monkeypatch, ensemble, extra):
    """Exact Verlet skin in perform_md_flash matches the non-skin trajectory across NVE, NVT,
    NVT-Langevin, and isotropic/semi-isotropic MTK NPT, and recovers cleanly from overflows."""
    atoms = _water64()
    atoms.set_momenta(None)
    factory = lambda a: _RespaSkinToyEngine(a, reference=atoms)                          # noqa: E731
    d0, _, _ = _run_md(tmp_path, "ref", monkeypatch, atoms, factory, ensemble=ensemble, **extra)
    d1, log1, e1 = _run_md(tmp_path, "skin", monkeypatch, atoms, factory, ensemble=ensemble,
                           verlet_skin=0.8, **extra)
    assert "exact Verlet neighbor-list skin 0.8 A" in log1 and e1[0].vl_inits >= 1
    a, b = _final(d0), _final(d1)
    for k in ("position", "momentum", "force", "box"):
        np.testing.assert_allclose(b[k], a[k], atol=1e-10, err_msg=f"{ensemble} {k}")

    factory_ov = lambda a: _RespaSkinToyEngine(a, overflows=1, reference=atoms)          # noqa: E731
    d2, log2, _ = _run_md(tmp_path, "skin_ov", monkeypatch, atoms, factory_ov, ensemble=ensemble,
                          verlet_skin=0.8, **extra)
    assert "a step overflowed" in log2
    c = _final(d2)
    for k in ("position", "momentum", "force", "box"):
        np.testing.assert_allclose(c[k], a[k], atol=1e-10, err_msg=f"{ensemble} overflow {k}")


@pytest.mark.parametrize("ensemble", ["nve", "nvt", "nvt-langevin"])
def test_md_driver_respa_skin_checkpoint_and_restart(tmp_path, monkeypatch, ensemble):
    """Single-VJP r-RESPA + Verlet skin through perform_md_flash: checkpoints store true physical
    F_total (not F_comb) and respa_mf, so 2+2 restarted cycles match 4 continuous cycles even
    with a position-dependent mean-field split."""
    atoms = _water64()
    atoms.set_momenta(None)
    factory = lambda a: _RespaSkinToyEngine(a, reference=atoms)                          # noqa: E731
    cfg = dict(ensemble=ensemble, respa_lr=2, verlet_skin=0.8, md_cycles=4, md_steps=8)
    d4, log4, _ = _run_md(tmp_path, "four", monkeypatch, atoms, factory, **cfg)
    assert "single-VJP symplectic r-RESPA" in log4 and "exact Verlet neighbor-list skin 0.8 A" in log4
    a = _final(d4)
    assert "respa_mf" in a
    toy = _HarmonicWaterToy(atoms)
    _, g_phys = jax.value_and_grad(toy.energy)(jnp.asarray(a["position"]), jnp.asarray(a["box"]))
    np.testing.assert_allclose(a["force"], -g_phys, atol=1e-10)
    d2, _, _ = _run_md(tmp_path, "two", monkeypatch, atoms, factory, **dict(cfg, md_cycles=2))
    d22, _, _ = _run_md(tmp_path, "two_more", monkeypatch, atoms, factory,
                        **dict(cfg, md_cycles=2, restart_load_path=str(d2 / "r.npz")))
    b = _final(d22)
    for k in ("position", "momentum", "force", "box", "respa_mf"):
        np.testing.assert_allclose(b[k], a[k], atol=1e-9, err_msg=f"{ensemble} restart {k}")


def test_md_driver_midrun_skin_disable_and_chunked_respa_refusal(tmp_path, monkeypatch):
    """Mid-run _skin_layout ValueError (e.g. K_skin > 512 after widen) disables Verlet skin with
    a warning instead of crashing; r-RESPA overflows widen via carried over_code; chunked CUDA
    refuses r-RESPA."""
    from types import SimpleNamespace
    from so3lr.flash import engine as E

    atoms = _water64()
    atoms.set_momenta(None)
    d_ref, _, _ = _run_md(
        tmp_path, "ref", monkeypatch, atoms, lambda a: _RespaSkinToyEngine(a, reference=atoms),
        ensemble="nvt", md_cycles=4, md_steps=8)
    d_dis, log_dis, eng_dis = _run_md(
        tmp_path, "dis", monkeypatch, atoms,
        lambda a: _RespaSkinToyEngine(a, overflows=1, reference=atoms, fail_skin_after_widen=True),
        ensemble="nvt", verlet_skin=0.8, md_cycles=4, md_steps=8)
    assert "disabling verlet_skin mid-run" in log_dis and eng_dis[0].builds == 1
    a, b = _final(d_ref), _final(d_dis)
    for k in ("position", "momentum", "force", "box"):
        np.testing.assert_allclose(b[k], a[k], atol=1e-10, err_msg=f"midrun skin disable {k}")

    # Non-skin and skin r-RESPA fast-substep overflow recovery: only eval_fast overflows (never ef
    # or eval_comb_now), so carried over_code widens on cycle 1 and replays the cycle as jitted
    # r-RESPA (matching an already-widened continuous r-RESPA run with 0 plain-VV fallback steps).
    d_r_ref, _, eng_r_ref = _run_md(
        tmp_path, "respa_ref", monkeypatch, atoms,
        lambda a: _RespaSkinToyEngine(a, reference=atoms),
        ensemble="nve", respa_lr=2, md_cycles=4, md_steps=8)
    r_ref = _final(d_r_ref)
    for tag, kw in (
        ("respa_ov", dict(respa_fast_overflows=1)),
        ("respa_ov_skin_dis", dict(respa_fast_overflows=1, fail_skin_after_widen=True)),
    ):
        skin_arg = dict(verlet_skin=0.8) if "skin" in tag else dict()
        d_r, log_r, eng_r = _run_md(
            tmp_path, tag, monkeypatch, atoms,
            lambda a, kw=kw: _RespaSkinToyEngine(a, reference=atoms, **kw),
            ensemble="nve", respa_lr=2, md_cycles=4, md_steps=8, **skin_arg)
        assert log_r.count("r-RESPA cycle repeated after rebuild") == 1 and eng_r[0].builds == 1
        assert "step at a time" not in log_r
        assert eng_r[0].ef_calls == eng_r_ref[0].ef_calls
        if "skin" in tag:
            assert "disabling verlet_skin mid-run" in log_r
        r_ov = _final(d_r)
        for k in ("position", "momentum", "force", "box"):
            np.testing.assert_allclose(r_ov[k], r_ref[k], atol=1e-10, err_msg=f"{tag} {k}")

    # N3: SkinLayoutError subclasses ValueError, while unrelated ValueError in verlet_init propagates.
    assert issubclass(SkinLayoutError, ValueError)
    with pytest.raises(ValueError, match="unrelated bug inside verlet_init"):
        _run_md(
            tmp_path, "bad_vl_err", monkeypatch, atoms,
            lambda a: _RespaSkinToyEngine(a, reference=atoms, bad_verlet_init_error=True),
            ensemble="nvt", verlet_skin=0.8, md_cycles=2, md_steps=4)

    # R1: Multi-GPU halo capacity errors in FlashSO3LR.verlet_init raise SkinLayoutError (not bare
    # ValueError) and leave the engine unmutated, so MD disables verlet_skin cleanly instead of crashing.
    def _mgpu_stub(nl, n, L_side, chunk_on_widen=False):
        eng = object.__new__(E.FlashSO3LR)
        eng.P, eng.nl, eng.n = 2, nl, n
        eng.rc, eng.K, eng.ks = 4.5, 64, 0
        eng.halo_H, eng.halo_axis, eng._halo_H_min = 256, 0, 0
        eng.L_lo = np.array([L_side, L_side, L_side], dtype=np.float64)
        eng.box = jnp.asarray(eng.L_lo)
        eng._plan_halo = lambda: None
        ck = SimpleNamespace(chunk=None)
        ck.replan = lambda: setattr(ck, "chunk", 32 if (chunk_on_widen and eng._halo_H_min > 0) else None)
        eng.cuda_kernels = ck
        return eng

    stub_slab = _mgpu_stub(nl=2000, n=4000, L_side=25.0)
    with pytest.raises(SkinLayoutError, match="exceeds slab limit"):
        stub_slab.verlet_init(np.zeros((1, 3)), skin=0.8)

    stub_mem = _mgpu_stub(nl=5000, n=10000, L_side=60.0, chunk_on_widen=True)
    with pytest.raises(SkinLayoutError, match="exceeds non-chunked memory"):
        stub_mem.verlet_init(np.zeros((1, 3)), skin=0.8)
    assert stub_mem._halo_H_min == 0 and stub_mem.cuda_kernels.chunk is None

    class _MgpuHaloSkinFailToy(_RespaSkinToyEngine):
        def verlet_init(self, R, L=None, skin=0.8):
            stub_slab.verlet_init(R, L=L, skin=skin)

    d_mh_ref, _, _ = _run_md(
        tmp_path, "mgpu_halo_ref", monkeypatch, atoms,
        lambda a: _RespaSkinToyEngine(a, reference=atoms),
        ensemble="nvt", md_cycles=2, md_steps=4)
    d_mh, log_mh, _ = _run_md(
        tmp_path, "mgpu_halo_dis", monkeypatch, atoms,
        lambda a: _MgpuHaloSkinFailToy(a, reference=atoms),
        ensemble="nvt", verlet_skin=0.8, md_cycles=2, md_steps=4)
    assert "disabling verlet_skin mid-run" in log_mh and "exceeds slab limit" in log_mh
    mh_ref, mh_dis = _final(d_mh_ref), _final(d_mh)
    for k in ("position", "momentum", "force", "box"):
        np.testing.assert_allclose(mh_dis[k], mh_ref[k], atol=1e-10, err_msg=f"mgpu halo disable {k}")

    # Chunked CUDA refuses r-RESPA
    eng_mock = object.__new__(E.FlashSO3LR)
    eng_mock.P = 1
    eng_mock.cuda_kernels = SimpleNamespace(chunk=32)
    with pytest.raises(ValueError, match="non-chunked"):
        eng_mock._check_respa_supported()


def test_jitted_loop_keeps_first_overflow_code_only(tmp_path, monkeypatch):
    """N1 (first code only): when step 1 in a jitted cycle overflows a table (code 1) and later
    NaN steps emit a non-bit-2 code (e.g. 4), _acc_over preserves only the first code [1]."""
    from so3lr.flash import md as flash_md
    assert int(flash_md._acc_over(jnp.int32(1), 4, jnp.bool_(True))) == 1
    atoms = _water64()
    atoms.set_momenta(None)
    recover_codes = []

    class _FirstCodeOverflowToy(_RespaSkinToyEngine):
        def _energy_forces(self, R, L=None, perm=None):
            e, f, over, w = super()._energy_forces(R, L=L, perm=perm)
            # Subsequent steps see NaN positions after step 1 overflows -> emit non-bit-2 code 4.
            nan_in = ~jnp.all(jnp.isfinite(R))
            over = jnp.where(nan_in, jnp.asarray(4, jnp.int32), jnp.asarray(over, jnp.int32))
            return e, f, over, w

        def _recover(self, R, over):
            recover_codes.append(int(over))
            self.widen()
            return True

    _run_md(
        tmp_path, "first_ov", monkeypatch, atoms,
        lambda a: _FirstCodeOverflowToy(a, overflows=1, reference=atoms),
        ensemble="nve", md_cycles=2, md_steps=8)
    assert recover_codes == [1], f"expected only first overflow code [1], got {recover_codes}"


def test_jitted_loop_strips_midcycle_outgrown_bit_when_start_fits(tmp_path, monkeypatch):
    """N1 (bit-2 strip): when bit 2 (free-space outgrown) fires at a finite mid-cycle position
    while the cycle-start position still fits, recover_overflow strips bit 2 so _fit is NOT
    called with the cycle-start position and instead runs at the outgrown geometry on replay."""
    atoms = _water64()
    atoms.set_momenta(None)
    R_start = atoms.get_positions().copy()
    fit_calls = []

    class _MidCycleOutgrownToy(_RespaSkinToyEngine):
        vacuum = True
        reach = 12.0

        def __init__(self, a):
            super().__init__(a, reference=a)
            self._r0 = jnp.asarray(R_start, jnp.float64)
            self._thresh = 1e-4

        def _outgrown(self, R):
            dr = jnp.max(jnp.linalg.norm(R - self._r0, axis=-1))
            return (~jnp.all(jnp.isfinite(R))) | (dr > self._thresh)

        def _fit(self, R):
            fit_calls.append((
                bool(self._outgrown(R)),
                float(np.max(np.linalg.norm(np.asarray(R) - R_start, axis=-1))),
            ))
            self._thresh = 1e9
            self.loops = {}
            self._jit = jax.jit(self._energy_forces)
            self.builds += 1

        def _energy_forces(self, R, L=None, perm=None):
            e, f, over, w = super()._energy_forces(R, L=L, perm=perm)
            over = jnp.where(self._outgrown(R), jnp.asarray(2, jnp.int32), jnp.asarray(over, jnp.int32))
            return e, f, over, w

        def _recover(self, R, over):
            if not over or not bool(jnp.isfinite(jnp.asarray(R)).all()):
                return False
            if int(over) & 2:
                self._fit(R)
                return True
            return False

        def energy_forces_strain(self, R, diag=False):
            self.ef_calls += 1
            for _ in range(4):
                e, f, over, w = self._jit(R, self.box)
                if not self._recover(R, int(over)):
                    return e, f, (w if diag else w.sum())
            raise RuntimeError("too many rebuilds")

    _run_md(
        tmp_path, "mid_outgrown", monkeypatch, atoms,
        _MidCycleOutgrownToy, ensemble="nve", md_cycles=2, md_steps=8)
    assert len(fit_calls) == 1, f"expected one mid-cycle _fit call on replay, got {fit_calls}"
    outgrown_at_fit, dr_at_fit = fit_calls[0]
    assert outgrown_at_fit is True and dr_at_fit > 1e-4, f"_fit called on non-outgrown geometry: {fit_calls}"


def test_jitted_loop_ignores_overflow_after_nonfinite_divergence(tmp_path, monkeypatch):
    """S2: when a step produces non-finite forces with over=0 (dynamics diverged without overflow)
    and later NaN-input steps emit a spurious overflow code, _acc_over ignores it so _recover/widen
    does not fire before raising the divergence RuntimeError."""
    atoms = _water64()
    atoms.set_momenta(None)
    R_start = atoms.get_positions().copy()
    recover_calls = []

    class _NonOverflowDivergeToy(_RespaSkinToyEngine):
        def __init__(self, a):
            super().__init__(a, reference=a)
            self._r0 = jnp.asarray(R_start, jnp.float64)

        def _energy_forces(self, R, L=None, perm=None):
            e, f, over, w = super()._energy_forces(R, L=L, perm=perm)
            # Once atoms move past R_start, return NaN forces with over=0 (non-overflow divergence).
            # Subsequent steps see NaN R and emit garbage over=1.
            nan_in = ~jnp.all(jnp.isfinite(R))
            moved = jnp.max(jnp.linalg.norm(R - self._r0, axis=-1)) > 1e-4
            f_bad = jnp.where(moved | nan_in, jnp.full_like(f, jnp.nan), f)
            over = jnp.where(nan_in, jnp.asarray(1, jnp.int32), jnp.asarray(0, jnp.int32))
            return e, f_bad, over, w

        def _recover(self, R, over):
            recover_calls.append(int(over))
            self.widen()
            return True

    with pytest.raises(RuntimeError, match="dynamics diverged"):
        _run_md(
            tmp_path, "nan_div", monkeypatch, atoms,
            _NonOverflowDivergeToy, ensemble="nve", md_cycles=1, md_steps=4)
    assert recover_calls == [], f"unexpected _recover on non-overflow divergence: {recover_calls}"


@pytest.mark.parametrize("dtype,tol", [(jnp.float64, 1e-12), (jnp.float32, 2e-5)])
@pytest.mark.parametrize("chain", [(3, 2, 3), (1, 2, 3), (2, 1, 5), (10, 3, 5)])     # the last keeps a loop
def test_nose_hoover_chain_matches_jaxmd(chain, dtype, tol):
    """The written-out Nose-Hoover chain gives jax-md's momenta and chain state (round-off), in
    jax-md's dtypes and shapes."""
    P0 = jnp.asarray(np.random.default_rng(0).normal(size=(300, 3)), dtype) * 0.2
    dt, kT = dtype(0.0982), dtype(0.02585)

    def run(make):
        fns = make(dt, *chain, dt * 100)
        half_step = jax.jit(lambda P, state: fns.half_step(P, fns.update_mass(state, kT), kT))
        P, state = P0, fns.initialize(P0.size, 0.5 * jnp.sum(P0 ** 2), kT)
        for _ in range(100):
            P, state = half_step(P, state)
        return jax.tree.leaves((P, state))

    for new, ref in zip(run(R_int.nose_hoover_chain), run(jax_md.simulate.nose_hoover_chain), strict=True):
        assert ref.dtype == new.dtype and ref.shape == new.shape
        np.testing.assert_allclose(new, ref, rtol=0, atol=tol * float(jnp.abs(ref).max()))


@pytest.mark.parametrize("integrator", ["nvt", "isotropic", "semi-isotropic"])
def test_unrolled_chains_reach_jaxmd_integrators(integrator):
    """jax-md's integrators made inside unrolled_chains() have no chain loops (the slow part of a
    small system's step), and those made after it are jax-md's own again."""
    from so3lr.cli.so3lr_md import npt_nose_hoover_for
    box, R = jnp.full(3, 10.0), jnp.asarray(np.random.default_rng(0).random((8, 3)))

    def energy(R, box=None, perturbation=1.0, **kwargs):
        return jnp.sum(R ** 2) * jnp.sum(jnp.asarray(perturbation))

    def loops(f, x):
        return jax.jit(f).lower(x).as_text().count("stablehlo.while")

    def step():
        if integrator == "nvt":
            shift = jax_md.space.periodic(box)[1]
            init, apply = jax_md.simulate.nvt_nose_hoover(energy, shift, 0.01, 0.1, chain_length=3)
            return apply, init(jax.random.PRNGKey(0), R)
        shift = jax_md.space.periodic_general(box, fractional_coordinates=True)[1]
        init, apply = npt_nose_hoover_for(integrator)[0](energy, shift, 0.01, pressure=0.0, kT=0.1)
        return apply, init(jax.random.PRNGKey(0), R, box=box)

    # the semi-isotropic step inverts its cell, a loop of its own on some backends
    others = loops(jnp.linalg.inv, jnp.eye(3)) if integrator == "semi-isotropic" else 0
    with R_int.unrolled_chains():
        fast = step()
    assert loops(*fast) == others                    # traced after it, as flash's steps are
    assert loops(*step()) > others
