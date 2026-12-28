"""``so3lr md`` and ``so3lr opt`` on the CPU engine (``--engine cpu``: ``so3lr.flash.md.CpuEngine``,
the C++ kernels behind the flash engine's MD and FIRE loops), on the CPU.

Short float64 runs through the command line: NVE with PME and in free space against velocity
Verlet on the neighbour-list potential's forces (So3lrEngine, engine standard), isotropic and
semi-isotropic NPT and FIRE against the same runs on it (``--engine standard``). Then what the
engine declines, with its message, before anything is built; that ``auto`` stays on the
neighbour-list potential without a GPU and says ``--engine cpu`` could run; and the CLI's
pre-JAX setup. In a tilted box: NVE against the exact images' forces, NPT and its restart."""
import logging
import os
import pathlib

import numpy as np
import pytest

DATA = pathlib.Path(__file__).parent / "test_data"
# 2-layer S model shares the default M model's C++ kernel library with fewer layers.
MODEL = "so3lr-tauri-s-2606"
# water_64's 12.4 A box takes the CPU engine's minimum image up to 6.2 A (6.0 in NPT's 3% margin)
KSPACE = dict(kspace_electrostatics="pme", kspace_smearing=1.0, kspace_spacing=1.0, kspace_dispersion="pme",
              kspace_dispersion_smearing=1.0, kspace_dispersion_spacing=1.0)
PME = ["--lr-cutoff", "6"] + [a for k, v in KSPACE.items() for a in ("--" + k.replace("_", "-"), str(v))]
RUN = ["--model", MODEL, "--precision", "float64", "--no-relax", "--md-cycles", "2", "--md-steps", "3", "--dt", "0.5"]


def _engine_runs():
    import jax
    from so3lr.flash import cpp
    if jax.default_backend() != "cpu":
        return "the CPU engine runs on JAX's CPU backend"
    return cpp.problem()


_WHY = _engine_runs()
RUNS = pytest.mark.skipif(_WHY is not None, reason=str(_WHY))


def _cli(args, monkeypatch, cwd):
    """`so3lr <args>` in this process (cwd: its directory), the CPU platform kept as it is."""
    from click.testing import CliRunner
    from so3lr.cli import so3lr_cli
    monkeypatch.setenv("JAX_PLATFORMS", "cpu")          # prepare_cpu_engine's setdefault, undone after
    monkeypatch.chdir(cwd)
    result = CliRunner().invoke(so3lr_cli.cli, [str(a) for a in args])
    assert result.exit_code == 0, (result.output[-3000:], result.exception)
    return result


def _rows(log):
    """The MD log's rows (step, E, KE, PE, H, T, ...) as floats."""
    rows = [r.split(" - ")[-1].split("\t") for r in log.splitlines()]
    return np.asarray([[float(v) for v in r[:6]] for r in rows if len(r) > 6 and r[0].strip().isdigit()])


def _md(tmp_path, monkeypatch, name, ensemble, structure, engine, *args):
    """A run of `so3lr <ensemble>` on engine in tmp_path/name, a frame every step: (log, positions in
    A, momenta, boxes, final forces) of its HDF5 trajectory and restart file."""
    import h5py
    d = tmp_path / name
    d.mkdir()
    _cli([ensemble, "--input", structure, *RUN, *args, "--engine", engine, "--output", "a.hdf5",
          "--restart-save", "a.npz"], monkeypatch, d)
    log = (d / "a.log").read_text()
    with h5py.File(d / "a.hdf5") as f:
        x, p, b = (np.asarray(f[k]) for k in ("positions", "momenta", "box"))
        if f.attrs.get("fractional_coordinates", False):
            x = x * b[:, None, :] if b.ndim == 2 else x @ b
    with np.load(d / "a.npz") as r:
        force = np.asarray(r["force"])
    return log, x, p, b, force


def _verlet(atoms, steps, lr, kspace=None):
    """Velocity Verlet (0.5 fs) on the neighbour-list potential's forces (So3lrEngine, engine
    standard, float64; mass-weighted net force removed with PME, as the CLI's) from atoms'
    positions and momenta minus their mean (as the CLI loads them): positions, momenta and
    energies after each step."""
    from ase import units
    from so3lr import So3lrEngine
    kspace = kspace or {}
    eng = So3lrEngine(atoms.numbers, model=MODEL, precision="float64", lr_cutoff=lr, engine="standard", **kspace)
    box = np.asarray(atoms.cell[:]) if atoms.pbc.any() else None
    m = atoms.get_masses()[:, None]
    w = m / m.sum()

    def ef(R):
        e, F = eng(R, box)
        return e, (F - w * F.sum(0, keepdims=True) if kspace else F)
    R, P = atoms.get_positions().copy(), atoms.get_momenta() - atoms.get_momenta().mean(0)
    e, F = ef(R)
    h = 0.5 * units.fs
    out = [(R.copy(), P.copy(), e, F)]
    for _ in range(steps):
        P = P + 0.5 * h * F
        R = R + h * P / m
        e, F = ef(R)
        P = P + 0.5 * h * F
        out.append((R.copy(), P.copy(), e, F))
    return out


@RUNS
@pytest.mark.parametrize("case", ["pme", "free", "tilted"])
def test_nve_on_the_cpu_engine_is_verlet_on_neighbour_list_forces(tmp_path, monkeypatch, case):
    """`so3lr nve --engine cpu`, float64, 6 steps: 64 waters with PME (mass-weighted net force
    removed, as on the neighbour-list potential), a 42-atom molecule in free space (12 A cutoff) and
    the waters in a turned, tilted box (5.5 A and PME electrostatics, the potential on exact images). The
    trajectory, momenta, logged energies and final forces are velocity Verlet's on the
    neighbour-list potential's forces (So3lrEngine, engine standard)."""
    from ase import units
    from ase.io import read, write
    if case == "pme":
        atoms, extra, kspace = read(DATA / "water_64.xyz"), PME, KSPACE
    elif case == "tilted":
        atoms, kspace = _tilted(), {k: v for k, v in KSPACE.items() if "dispersion" not in k}
        extra = ["--lr-cutoff", "5.5", "--kspace-electrostatics", "pme", "--kspace-smearing", "1", "--kspace-spacing",
                 "1", "--kspace-dispersion", "none"]
        write(tmp_path / "in.xyz", atoms)
        atoms = read(tmp_path / "in.xyz")
    else:
        atoms = read(DATA / "ac.xyz", index=0)
        m = atoms.get_masses()
        p = np.random.default_rng(3).normal(size=(len(atoms), 3)) * np.sqrt(300.0 * units.kB * m)[:, None]
        atoms.set_momenta(p - p.mean(0))
        extra, kspace = ["--lr-cutoff", "12"], None
    write(tmp_path / "in.xyz", atoms)
    log, x, p, b, force = _md(tmp_path, monkeypatch, "cpu", "nve", tmp_path / "in.xyz", "cpu", *extra)
    assert "Engine: CPU (--engine cpu)" in log and "Starting MD simulation (CPU engine)" in log, log[-2000:]
    ref = _verlet(atoms, 6, {"pme": 6.0, "free": 12.0, "tilted": 5.5}[case], kspace)
    assert x.shape[0] == 2                                      # a frame each cycle of 3 steps
    for k, frame in ((0, 3), (1, 6)):
        d = x[k] - ref[frame][0]
        if case == "pme":
            d -= b[k] * np.round(d / b[k])
        elif case == "tilted":
            np.testing.assert_allclose(b[k], atoms.cell[:], atol=1e-10)
            d -= np.round(np.linalg.solve(b[k].T, d.T).T) @ b[k]
        assert np.abs(d).max() < (3e-8 if case == "tilted" else 1e-8), (frame, float(np.abs(d).max()))    # (larger forces)
        assert np.abs(p[k] - ref[frame][1]).max() < 1e-7 * np.abs(ref[frame][1]).max(), frame
    assert np.abs(force - ref[6][3]).max() < 1e-7 * np.abs(ref[6][3]).max()
    rows = _rows(log)
    np.testing.assert_allclose(rows[:, 3], [ref[k][2] for k in (0, 3, 6)], rtol=0, atol=2e-3)   # PE, as logged
    if case == "pme":
        assert "CPU engine: PME electrostatics, smearing 1.0 A" in log
    elif case == "free":
        assert "CPU engine: no box" in log and not np.any(b)


def _same_npt(cpu, ref, L0):
    """Two NPT runs: positions within 1e-4 A, momenta and final forces within 1e-2 of the largest,
    the box's change from L0 within 1% of the reference's, and their logged E, KE, PE and H."""
    (log, x, p, b, f), (log_ref, x_ref, p_ref, b_ref, f_ref) = cpu, ref
    # the boxes as their sides (perform_md writes NPT boxes as matrices, the flash driver as sides)
    b, b_ref = (np.stack([np.diagonal(v) if v.ndim == 2 else v for v in boxes]) for boxes in (b, b_ref))
    assert "Engine: CPU (--engine cpu)" in log and "Engine: neighbour-list potential (--engine standard)" in log_ref
    for name, a, r in (("positions", x, x_ref), ("momenta", p, p_ref), ("boxes", b, b_ref), ("forces", f, f_ref)):
        assert a.shape == r.shape, (name, a.shape, r.shape)
    assert np.abs(x - x_ref).max() < 1e-4, float(np.abs(x - x_ref).max())
    assert np.abs(p - p_ref).max() < 1e-2 * np.abs(p_ref).max(), float(np.abs(p - p_ref).max())
    assert np.abs(f - f_ref).max() < 1e-2 * np.abs(f_ref).max(), float(np.abs(f - f_ref).max())
    moved, moved_ref = b - L0, b_ref - L0
    assert np.abs(moved_ref).max() > 0 and np.abs(moved - moved_ref).max() <= 1e-2 * np.abs(moved_ref).max(), \
        (moved, moved_ref)
    rows, rows_ref = _rows(log), _rows(log_ref)
    assert rows.shape == rows_ref.shape and len(rows) == 3, (rows, rows_ref)
    np.testing.assert_allclose(rows[:, 1:5], rows_ref[:, 1:5], rtol=0, atol=2e-3)     # as logged


@RUNS
@pytest.mark.parametrize("coupling", ["isotropic", "semi-isotropic"])
def test_npt_on_the_cpu_engine_follows_neighbour_lists(tmp_path, monkeypatch, coupling):
    """`so3lr npt --engine cpu` (PME, float64, 6 steps of 0.5 fs): the barostat takes the engine's
    dE/d(strain), summed (isotropic) or per axis (semi-isotropic), so positions, momenta and box
    follow the neighbour-list potential's NPT, and the box moves as its box does. (perform_md's
    trajectory leaves velocity Verlet on its own potential's single-point forces from the first
    step on, where the CPU engine follows the single points (the NVE test): the runs part by ~1e-5
    A in 6 steps here, hence 1e-4 A.)"""
    import h5py
    import yaml
    from ase.io import read
    out = []
    for name, engine in (("cpu", "cpu"), ("ref", "standard")):
        d = tmp_path / name
        d.mkdir()
        (d / "s.yaml").write_text(yaml.safe_dump(dict(
            input_file=str(DATA / "water_64.xyz"), output_file="a.hdf5", log_file="a.log", restart_save_path="a.npz",
            model_path=MODEL, ensemble="npt", npt_coupling=coupling, md_P=1.0, md_T=300.0, md_dt=0.5, md_cycles=2,
            md_steps=3, precision="float64", relax_before_run=False, engine=engine, output_cartesian_positions=True,
            lr_cutoff=6.0, **KSPACE)))
        _cli(["--settings", d / "s.yaml"], monkeypatch, d)
        with h5py.File(d / "a.hdf5") as f:
            arrays = [np.asarray(f[k]) for k in ("positions", "momenta", "box")]
        with np.load(d / "a.npz") as r:
            arrays.append(np.asarray(r["force"]))
        out.append(((d / "a.log").read_text(), *arrays))
    _same_npt(*out, L0=np.diag(read(DATA / "water_64.xyz").cell[:]))
    if coupling == "semi-isotropic":
        assert np.all(out[0][3][:, 0] == out[0][3][:, 1]), out[0][3]           # x and y coupled


@RUNS
@pytest.mark.parametrize("coupling", ["isotropic", "semi-isotropic"])
def test_npt_and_restart_in_a_tilted_box_on_the_cpu_engine(tmp_path, monkeypatch, coupling):
    """NPT (PME) in a tilted box keeps its shape (semi-isotropic: that of a and b), and its restart
    goes on as if it had not stopped; `so3lr opt` takes such a box too."""
    import yaml
    from ase.io import read, write
    atoms = _tilted((1, 1, 1), None if coupling == "isotropic" else 0.7)
    write(tmp_path / "w.xyz", atoms)
    base = dict(input_file="w.xyz", ensemble="npt", npt_coupling=coupling, md_P=1.0, md_T=300.0, md_dt=0.5, md_steps=3,
                precision="float64", relax_before_run=False, model_path=MODEL, engine="cpu", output_format="extxyz",
                **dict(KSPACE, lr_cutoff=5.4))
    for name, extra in dict(a=dict(md_cycles=2), b=dict(md_cycles=1, restart_save_path="b.npz"),
                            c=dict(md_cycles=1, restart_load_path="b.npz")).items():
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(
            dict(base, output_file=f"{name}.xyz", log_file=f"{name}.log", **extra)))
        _cli(["--settings", f"{name}.yaml"], monkeypatch, tmp_path)
        assert "Engine: CPU (--engine cpu)" in (tmp_path / f"{name}.log").read_text()
    last, resumed = read(tmp_path / "a.xyz"), read(tmp_path / "c.xyz")
    strain = np.linalg.solve(atoms.cell[:], last.cell[:])
    assert abs(strain[0, 0] - 1.0) > 1e-7
    np.testing.assert_allclose(strain, np.diag(np.diag(strain)), atol=1e-7)
    np.testing.assert_allclose(np.diag(strain)[:2 if coupling == "semi-isotropic" else 3], strain[0, 0], atol=1e-7)
    np.testing.assert_allclose(resumed.cell[:], last.cell[:], atol=1e-7)
    d = np.linalg.solve(last.cell[:].T, (resumed.positions - last.positions).T).T
    assert np.abs((d - np.round(d)) @ last.cell[:]).max() < 1e-6
    if coupling == "isotropic":
        _cli(["opt", "--input", "w.xyz", "--model", MODEL, "--precision", "float64", "--min-cycles", "1", "--min-steps",
              "3", *PME, "--lr-cutoff", "5.4", "--engine", "cpu", "--output", "o.xyz"], monkeypatch, tmp_path)
        np.testing.assert_allclose(read(tmp_path / "o.xyz").cell[:], atoms.cell[:], atol=1e-6)


@RUNS
def test_opt_on_the_cpu_engine_follows_neighbour_lists(tmp_path, monkeypatch):
    """`so3lr opt --engine cpu` (PME, float64) takes the neighbour-list potential's FIRE steps and
    writes the same trajectory (to 1e-5 A: perform_min's steps part from the potential's single
    points as perform_md's do, see the NPT test)."""
    from ase.io import read
    for name, engine in (("cpu", "cpu"), ("ref", "standard")):
        d = tmp_path / name
        d.mkdir()
        _cli(["opt", "--input", DATA / "water_64.xyz", "--model", MODEL, "--precision", "float64",
              "--min-cycles", "2", "--min-steps", "3", *PME, "--engine", engine, "--output", "a.xyz"], monkeypatch, d)
    assert "Starting minimization (CPU engine)" in (tmp_path / "cpu" / "a.log").read_text()
    a, b = read(tmp_path / "cpu" / "a.xyz", ":"), read(tmp_path / "ref" / "a.xyz", ":")
    assert len(a) == len(b) == 3
    for fa, fb in zip(a, b):
        d = fa.positions - fb.positions
        d -= np.round(d / np.diag(fa.cell[:])) * np.diag(fa.cell[:])
        assert np.abs(d).max() < 1e-5, np.abs(d).max()      # ~1e-6 A apart here


@RUNS
def test_cpu_engine_float32_run_and_restart(tmp_path, monkeypatch):
    """--precision float32 on the CPU engine (float32 MD state), its restart file, and a run
    continued from it: the continued run starts where the first ended."""
    run = ["nvt", "--input", DATA / "water_64.xyz", "--model", MODEL, "--precision", "float32", "--no-relax",
           "--md-cycles", "2", "--md-steps", "2", *PME, "--engine", "cpu"]
    _cli([*run, "--output", "a.hdf5", "--restart-save", "a.npz"], monkeypatch, tmp_path)
    _cli([*run, "--output", "b.hdf5", "--restart-load", "a.npz"], monkeypatch, tmp_path)
    a, b = (tmp_path / "a.log").read_text(), (tmp_path / "b.log").read_text()
    assert "CPU engine precision: float32 (model float32, MD state float32)" in a, a[-2000:]
    assert "Engine: CPU (--engine cpu)" in b and "Loading state from" in b, b[-2000:]
    rows_a, rows_b = _rows(a), _rows(b)
    assert np.isfinite(rows_a).all() and np.isfinite(rows_b).all()
    assert rows_b[0, 0] == rows_a[-1, 0] == 4 and abs(rows_b[0, 3] - rows_a[-1, 3]) < 2e-3, (rows_a, rows_b)


@RUNS
def test_cpu_engine_box_change_rebuilds_its_meshes():
    """CpuEngine.set_box (NPT): within NPT_BOX_MARGIN the engine and its PME meshes stay; a box whose
    meshes differ builds the engine again, and its energy and forces are a fresh engine's there."""
    import jax.numpy as jnp
    from ase.io import read
    from so3lr.cli import so3lr_md
    from so3lr.flash import md as flash_md
    a = read(DATA / "water_64.xyz")
    s = so3lr_md.setup_run(_settings(precision="float64", model_path=MODEL))
    eng = flash_md.build_engine(a, s, jnp.float64)[0]
    L0, R = np.diag(a.cell[:]).copy(), a.get_positions()
    builds, inner = eng.builds, eng.cpu
    if eng._meshes(L0 * 1.02) == eng._meshes(L0):
        eng.set_box(L0 * 1.02)
        assert eng.builds == builds and np.allclose(eng.box, L0 * 1.02)
    f = next(f for f in np.arange(1.03, 2.0, 0.01) if eng._meshes(L0 * f) != eng._meshes(L0))
    eng.set_box(L0 * f)
    assert eng.builds == builds + 1 and eng.cpu is inner
    e, F = eng.energy_forces_staged(R * f)
    b = a.copy()
    b.set_cell(np.diag(L0 * f))
    b.positions = R * f
    e_ref, F_ref = flash_md.build_engine(b, s, jnp.float64)[0].energy_forces_staged(R * f)
    assert abs(e - e_ref) < 1e-9 * len(a) and np.abs(np.asarray(F) - np.asarray(F_ref)).max() < 1e-9


# ---- what it declines -----------------------------------------------------------------------
def _settings(**change):
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    s = dict(YAML_DEFAULTS, ensemble="nvt", engine="cpu", lr_cutoff=6.0, relax_before_run=False,
             kspace_electrostatics="pme", kspace_smearing=1.0, kspace_spacing=1.0, kspace_dispersion="pme",
             kspace_dispersion_smearing=1.0, kspace_dispersion_spacing=1.0)
    s.update(change)
    return s


def _water(cell=None):
    from ase.io import read
    a = read(DATA / "water_64.xyz")
    if cell is not None:
        a.set_cell(cell)
    return a


def _tilted(reps=(1, 1, 1), about_z=None):
    """water_64's waters, each rigid, in a sheared box (10% longer: no close contacts), turned by about_z
    or (None) off every axis."""
    a = _water().repeat(reps)
    sides, R = np.diag(a.cell[:]), a.positions.reshape(-1, 3, 3)
    R = R - 12.4 * np.round((R - R[:, :1]) / 12.4)
    cell = np.array([[1.0, 0.0, 0.0], [-0.2, 1.0, 0.0], [-0.2, 0.2, 1.0]]) * 1.1 * sides
    if about_z is None:
        Q = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))[0]
        Q *= np.linalg.det(Q)
    else:
        Q = np.array([[np.cos(about_z), -np.sin(about_z), 0.0], [np.sin(about_z), np.cos(about_z), 0.0], [0, 0, 1.0]])
    a.set_cell(cell @ Q.T)
    a.positions = ((R[:, 0] / sides @ cell)[:, None] + R - R[:, :1]).reshape(-1, 3) @ Q.T
    a.set_momenta(a.get_momenta() @ Q.T)
    return a


@pytest.mark.parametrize("atoms,change,reason", [
    (None, {}, None),
    ([[12.4, 0, 0], [1.0, 12.4, 0], [0, 0, 12.4]], {}, None),
    ([[12.4, 0, 0], [6.0, 12.4, 0], [0, 0, 12.4]], {}, "between its faces) is under twice the long-range cutoff (6 A)"),
    # the CLI's default for periodic structures: k-space with a 10 A real-space cutoff
    (None, dict(lr_cutoff=10.0), "under twice the long-range cutoff (10 A)"),
    (None, dict(do_enhanced_sampling=True, pysages_input="p.yaml"), "it has no enhanced sampling"),
    (None, dict(flash_devices=2), "one node"),
    (None, dict(ensemble="npt", md_P=1.0, lr_cutoff=6.15), "under twice"),     # 6.15 fits, not in NPT's margin
    (None, dict(ensemble="nvt", lr_cutoff=6.15), None),
    ("free", dict(kspace_electrostatics=None, kspace_dispersion=None, lr_cutoff=12.0), None),
    ("free", dict(lr_cutoff=12.0), "its k-space (kspace_electrostatics) needs a box"),
])
def test_cpu_engine_says_what_it_cannot_run(atoms, change, reason):
    """check.cpu_problem: the settings, model and structure, before anything is built (the
    settings it shares with flash: test_flash's test_engine_choice)."""
    from so3lr.flash import check
    if atoms == "free":
        from ase.io import read
        atoms = read(DATA / "ac.xyz", index=0)
    else:
        atoms = _water(atoms)
    problem = check.cpu_problem(_settings(**change), atoms, task="md")
    if reason is None:
        from so3lr.flash import cpp
        assert problem == cpp.problem(), problem
    else:
        assert problem is not None and reason in problem, problem


def test_engine_cpu_raises_where_it_cannot_run():
    """run_on_flash with engine cpu: a request the CPU engine cannot run is an error, never a
    fall back to another engine; so3lr eval and tune-ewald are not its tasks."""
    from so3lr.cli import so3lr_md

    def never(flash_md):
        pytest.fail("an engine started")
    with pytest.raises(ValueError, match="--engine cpu: it has no observables"):
        so3lr_md.run_on_flash(_settings(observables=["dipole_vec"]), _water(), "md", never)
    for task, name in (("eval", "so3lr eval"), ("tune", "so3lr tune-ewald")):
        with pytest.raises(ValueError, match=f"--engine cpu: it runs so3lr md .* not {name}"):
            so3lr_md.run_on_flash(_settings(), [_water()], task, never)


@RUNS
def test_engine_cpu_goes_between_box_shapes():
    """One So3lrEngine(engine="cpu") over boxes of three shapes gives what a new one gives for each,
    and in a tilted one the exact images' energy and forces."""
    from so3lr import So3lrEngine
    kw = dict(model=MODEL, precision="float64", lr_cutoff=5.5, kspace_electrostatics="pme", kspace_smearing=1.0,
              kspace_spacing=1.0)
    frames = [_water(), _tilted(), _tilted(about_z=0.4), _water()]
    eng = So3lrEngine(frames[0].numbers, engine="cpu", **kw)
    for atoms in frames:
        R, box = atoms.positions, np.asarray(atoms.cell[:])
        e, f = eng(R, box)
        e_ref, f_ref = So3lrEngine(atoms.numbers, engine="cpu", **kw)(R, box)
        assert eng.backend == "cpu" and abs(e - e_ref) < 1e-9 and np.abs(f - f_ref).max() < 1e-9
    e, f = eng(frames[1].positions, np.asarray(frames[1].cell[:]))
    e_ref, f_ref = So3lrEngine(frames[1].numbers, engine="standard", **kw)(frames[1].positions, np.asarray(frames[1].cell[:]))
    assert abs(e - e_ref) < 1e-8 and np.abs(f - f_ref).max() < 2e-7


@pytest.mark.parametrize("cmd,flag", [
    ("tune-ewald", "--input"),
    ("eval", "--datafile"),
])
def test_unsupported_commands_do_not_offer_engine_cpu(cmd, flag):
    from click.testing import CliRunner
    from so3lr.cli import so3lr_cli
    result = CliRunner().invoke(so3lr_cli.cli, [cmd, flag, str(DATA / "water_64.xyz"), "--engine", "cpu"])
    assert result.exit_code == 2 and "'cpu' is not one of" in result.output, result.output


def test_cpu_problem_checks_jax_backend_for_ase(monkeypatch):
    """So3lrEngine(engine='cpu') (task='ase') rejects a non-CPU JAX backend at routing."""
    import jax
    from so3lr.flash import check
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    why = check.cpu_problem(_settings(), _water(), task="ase")
    assert why is not None and "JAX_PLATFORMS=cpu" in why, why


def test_npt_box_limit_error_saves_restart_checkpoint(tmp_path, monkeypatch):
    """When the CPU engine's minimum-image box limit is hit mid-NPT, perform_md_flash flushes
    buffered frames, saves a restart checkpoint at the last accepted cycle, and raises cleanly."""
    from ase.io import write
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import check, md as flash_md
    atoms = _water()
    write(tmp_path / "in.xyz", atoms)
    restart = tmp_path / "r.npz"

    class ShrinkingCpu:
        P = 1
        device_mesh = None
        calls = 0

        def energy_forces_staged(self, R):
            import jax.numpy as jnp
            return jnp.zeros((), R.dtype), jnp.zeros_like(R)

        def energy_forces_strain_staged(self, R, diag=False):
            import jax.numpy as jnp
            self.calls += 1
            if self.calls > 3:
                raise check.CpuBoxLimitError("CPU engine: the box shrank under twice the cutoff")
            w = jnp.zeros((3,) if diag else (), R.dtype)
            return jnp.zeros((), R.dtype), jnp.zeros_like(R), w

        def set_box(self, box):
            pass

    monkeypatch.setattr(flash_md, "cpu_problem", lambda *a, **k: None)
    monkeypatch.setattr(flash_md, "build_engine", lambda *a, **k: (ShrinkingCpu(), True))
    s = dict(YAML_DEFAULTS, input_file=str(tmp_path / "in.xyz"), output_file=str(tmp_path / "out.extxyz"),
             output_format="extxyz", log_file=str(tmp_path / "out.log"), restart_save_path=str(restart),
             ensemble="npt", npt_coupling="isotropic", md_P=1.0, md_T=300.0, md_dt=0.5, md_cycles=4, md_steps=2,
             save_buffer=10, precision="float64", relax_before_run=False, engine="cpu", lr_cutoff=6.0, **KSPACE)
    with pytest.raises(check.CpuBoxLimitError, match="shrank under twice"):
        flash_md.perform_md_flash(s)
    assert restart.is_file()
    with np.load(restart, allow_pickle=False) as ckpt:
        assert int(ckpt["step"]) == 1
    assert (tmp_path / "out.extxyz").is_file()


def test_auto_stays_on_neighbour_lists_and_says_cpu_could_run(monkeypatch, caplog):
    """Without a GPU, auto keeps the neighbour-list potential (as before the CPU engine) and logs
    that --engine cpu could run the request; with a request the CPU engine declines, no hint."""
    from so3lr.cli import so3lr_md
    from so3lr.flash import check, cpp
    monkeypatch.setattr(check, "device_problem", lambda: "no GPU here")
    monkeypatch.setattr(cpp, "problem", lambda: None)
    monkeypatch.setattr(logging.getLogger("SO3LR"), "propagate", True)
    with caplog.at_level(logging.INFO, logger="SO3LR"):
        for change, hint in ((dict(engine="auto"), True), (dict(engine="auto", observables=["dipole_vec"]), False)):
            caplog.clear()
            ran, _ = so3lr_md.run_on_flash(_settings(**change), _water(), "md", lambda m: pytest.fail("flash ran"))
            assert not ran
            lines = [r.getMessage() for r in caplog.records if r.name == "SO3LR"]
            assert any("Engine: neighbour-list potential (flash cannot:" in ln for ln in lines), lines
            assert any("--engine cpu would run this" in ln for ln in lines) == hint, lines


def test_prepare_cpu_engine(monkeypatch):
    """Engine cpu: JAX's CPU platform unless one is set, one malloc arena (asked for; JAX has
    started in this process, so it reports too late) and the compile cache as asked; other
    engines: nothing."""
    from so3lr.flash import check, cpp
    calls = []
    monkeypatch.setattr(cpp, "single_arena", lambda: calls.append("arena"))
    monkeypatch.setattr(cpp, "numa_interleave", lambda n: calls.append(("numa", n() if callable(n) else n)))
    monkeypatch.setattr(cpp, "compile_cache", lambda: calls.append("cache"))
    monkeypatch.delenv("JAX_PLATFORMS", raising=False)
    check.prepare_cpu_engine(dict(engine="auto"))
    assert calls == [] and "JAX_PLATFORMS" not in os.environ
    check.prepare_cpu_engine(dict(engine="cpu"))
    assert calls == ["arena", ("numa", None), "cache"] and os.environ["JAX_PLATFORMS"] == "cpu"
    monkeypatch.setenv("JAX_PLATFORMS", "cpu,cuda")
    calls.clear()
    check.prepare_cpu_engine(dict(engine="cpu", input_file=str(DATA / "water_64.xyz")))
    assert os.environ["JAX_PLATFORMS"] == "cpu,cuda" and ("numa", 192) in calls


def test_numa_interleave_policy(monkeypatch):
    """cpp.numa_interleave on a made-up node: two sockets of 32 cores, four NUMA nodes each.
    Below 64 atoms per core of all the sockets the first socket's nodes, up to INTERLEAVE_ATOMS
    all of them, from there none; socket / all / 0 and $SO3LR_CPU_SOCKETS as documented; one node,
    a shared node ($SO3LR_CPU_THREADS) or a JAX that has started: none."""
    from jax._src import xla_bridge
    from so3lr.flash import cpp
    topo = {c: ((c // 32) % 2, c % 32, ((c // 32) % 2) * 4 + (c % 32) // 8) for c in range(128)}
    set_to = []
    monkeypatch.setattr(cpp.sys, "platform", "linux")
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(topo), raising=False)
    monkeypatch.setattr(cpp, "_cpu_topology", lambda cpus: {c: topo[c] for c in cpus})
    monkeypatch.setattr(cpp, "_set_interleave", lambda nodes: set_to.append(list(nodes)) or True)
    monkeypatch.setattr(xla_bridge, "backends_are_initialized", lambda: False)
    for k in ("SO3LR_CPU_INTERLEAVE", "SO3LR_CPU_SOCKETS", "SO3LR_CPU_THREADS", "SO3LR_CPU_PIN"):
        monkeypatch.delenv(k, raising=False)

    def run(n):
        cpp._INTERLEAVE.clear()
        set_to.clear()
        out = cpp.numa_interleave(n)
        assert (out is None) == (not set_to) and (out is None or set_to == [out])
        return out

    try:
        socket0, every = [0, 1, 2, 3], list(range(8))
        assert run(1536) == socket0 and cpp.numa_interleave_nodes() == socket0
        assert run(64 * 64 - 1) == socket0 and run(64 * 64) == every
        assert run(cpp.INTERLEAVE_ATOMS - 1) == every and run(cpp.INTERLEAVE_ATOMS) is None
        monkeypatch.setenv("SO3LR_CPU_SOCKETS", "1")
        assert run(20000) == socket0
        monkeypatch.setenv("SO3LR_CPU_SOCKETS", "all")
        assert run(1536) == every
        monkeypatch.delenv("SO3LR_CPU_SOCKETS")
        monkeypatch.setenv("SO3LR_CPU_INTERLEAVE", "socket")
        assert run(10 ** 6) == socket0
        monkeypatch.setenv("SO3LR_CPU_INTERLEAVE", "all")
        assert run(10 ** 6) == every
        monkeypatch.setenv("SO3LR_CPU_INTERLEAVE", "0")
        assert run(1536) is None
        monkeypatch.setenv("SO3LR_CPU_INTERLEAVE", "auto")
        monkeypatch.setenv("SO3LR_CPU_THREADS", "8")
        assert run(1536) is None
        monkeypatch.delenv("SO3LR_CPU_THREADS")
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)), raising=False)
        assert run(1536) is None                                    # one node
        monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(topo), raising=False)
        monkeypatch.setattr(xla_bridge, "backends_are_initialized", lambda: True)
        assert run(1536) is None
        monkeypatch.setattr(xla_bridge, "backends_are_initialized", lambda: False)
        assert run(20000) == every and cpp.numa_interleave_wide()
        assert run(1536) == socket0 and not cpp.numa_interleave_wide()
        nps1 = {c: (s_, core, s_) for c, (s_, core, _) in topo.items()}   # one node a socket: auto does nothing
        monkeypatch.setattr(cpp, "_cpu_topology", lambda cpus: {c: nps1[c] for c in cpus})
        assert run(1536) is None and run(20000) is None
        nps2 = {c: (s_, core, 2 * s_ + core // 16) for c, (s_, core, _) in topo.items()}   # two a socket: nothing
        monkeypatch.setattr(cpp, "_cpu_topology", lambda cpus: {c: nps2[c] for c in cpus})
        assert run(1536) is None and run(20000) is None
        monkeypatch.setattr(cpp, "_cpu_topology", lambda cpus: {c: nps1[c] for c in cpus})
        monkeypatch.setenv("SO3LR_CPU_INTERLEAVE", "all")
        assert run(20000) == [0, 1]
        # Lazy callable is not invoked when cheap gates exit early (or in socket/all modes), only in auto on NPS4.
        counted = []

        def count():
            counted.append(1)
            return 1536

        assert run(count) == [0, 1] and not counted
        monkeypatch.setenv("SO3LR_CPU_INTERLEAVE", "auto")
        assert run(count) is None and not counted   # NPS1 exits before calling
        monkeypatch.setattr(cpp, "_cpu_topology", lambda cpus: {c: topo[c] for c in cpus})
        assert run(count) == socket0 and len(counted) == 1
        monkeypatch.setattr(cpp.sys, "platform", "darwin")
        assert run(count) is None and len(counted) == 1
    finally:
        cpp._INTERLEAVE.clear()


def test_team_starts_on_both_sockets_when_pages_are_interleaved_over_both(monkeypatch):
    """cpu.team: 12k atoms on 2 x 64 cores start on one socket, timing both; with the pages
    interleaved over both sockets' nodes (cpp.numa_interleave_wide) on both, timing one."""
    from so3lr.flash import cpp, cpu
    monkeypatch.setattr(cpu, "_sockets", lambda: [64, 64])
    monkeypatch.setattr(cpu, "_workers", lambda n=0: 128)
    for k in ("SO3LR_CPU_SOCKETS", "SO3LR_CPU_THREADS", "SO3LR_CPU_PIN", "SO3LR_CPU_ATOMS_PER_THREAD"):
        monkeypatch.delenv(k, raising=False)
    try:
        cpp._INTERLEAVE.clear()
        assert cpu.team(12288) == (128, 64, 128, True)
        cpp._INTERLEAVE.update(nodes=list(range(8)), sockets=2)
        assert cpu.team(12288) == (128, 128, 64, True)
        cpp._INTERLEAVE.update(nodes=[0, 1, 2, 3], sockets=1)
        assert cpu.team(12288) == (128, 64, 128, True)
    finally:
        cpp._INTERLEAVE.clear()


def test_cli_sets_the_malloc_arena_before_jax_starts(tmp_path):
    """A new `so3lr nvt --engine cpu` process (the MD itself stubbed out, JAX_PLATFORMS unset):
    prepare_cpu_engine runs before anything starts JAX's client (the display's logger imports
    jax_md), so the single malloc arena takes (cpp.single_arena: True, not False = too late) and
    JAX runs on its CPU backend."""
    import subprocess
    import sys
    script = f"""
import sys
from so3lr.cli import so3lr_cli
from so3lr.flash import cpp
seen = {{}}
prepare = so3lr_cli.prepare_cpu_engine
def spy(settings):
    from jax._src import xla_bridge
    seen["started"] = xla_bridge.backends_are_initialized()
    prepare(settings)
    seen["arena"] = cpp.single_arena()
    import jax
    seen["platforms"] = jax.config.jax_platforms
so3lr_cli.prepare_cpu_engine = spy
so3lr_cli.run = lambda settings: None
sys.argv = ["so3lr", "nvt", "--input", {str(DATA / "water_64.xyz")!r}, "--no-relax", "--engine", "cpu",
            "--output", {str(tmp_path / "a.hdf5")!r}, "--lr-cutoff", "6", "--kspace-electrostatics", "pme"]
try:
    so3lr_cli.main()
except SystemExit:
    pass
import jax
print("SEEN", seen["started"], seen["arena"], seen["platforms"], jax.default_backend())
"""
    env = {k: v for k, v in os.environ.items()
           if k not in ("MALLOC_ARENA_MAX", "GLIBC_TUNABLES", "SO3LR_CPU_KEEP_MEMORY", "JAX_PLATFORMS")}
    out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, cwd=tmp_path)
    expected_arena = "True" if sys.platform.startswith("linux") else "None"
    assert f"SEEN False {expected_arena} cpu cpu" in out.stdout, (out.stdout[-2000:], out.stderr[-2000:])
