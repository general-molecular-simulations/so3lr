"""SO3LR-Flash in cells that are not orthorhombic (``so3lr/flash/cell.py``).

Without a GPU: the cell's standard form, its tilts' reduction, the PME meshes against jaxpme
in a tilted cell, what the engine choice takes and refuses. With one: energy and forces
against the exact neighbour lists, the same crystal described in other ways (sheared lattice
vectors, turned, as a supercell), finite differences, and what is built on them: the ASE
calculator, ``so3lr nve`` and ``so3lr npt`` and their restarts, ``so3lr opt``, ``so3lr eval``.
"""
import functools
import pathlib
import subprocess

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)     # as setup_jax_globals does for every MD run
import jax.numpy as jnp  # noqa: E402

from so3lr.flash import cell as C  # noqa: E402
from so3lr.flash import check  # noqa: E402
from so3lr.pbc import cell_heights  # noqa: E402

try:
    from so3lr.flash import engine as E
except Exception as exc:                       # a JAX without Pallas-Triton
    pytest.skip(f"so3lr.flash does not import: {exc}", allow_module_level=True)

DATA = pathlib.Path(__file__).parent / "test_data"
MODEL = "so3lr-tauri-m-2606"
PME = dict(pme_electrostatics=(2.0, 1.55), pme_dispersion=(2.0, 1.55))
GPU = pytest.mark.skipif(check.device_problem() is not None, reason="SO3LR-Flash needs an NVIDIA or AMD Instinct GPU")


def _cuda_problem():
    if check.device_problem():
        return check.device_problem()
    from so3lr.flash.cuda import build
    return build.problem()


CUDA = pytest.mark.skipif(_cuda_problem() is not None, reason=f"no CUDA kernels here ({_cuda_problem()})")


def _check(name, a, b, tol):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    worst, scale = float(np.abs(a - b).max()), max(float(np.abs(b).max()), 1e-30)
    assert worst <= tol * scale, f"{name}: max|diff| {worst:.2e} of {scale:.2e}"


def _rotation(seed):
    w, x, y, z = (q := np.random.default_rng(seed).normal(size=4)) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _about_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _with(atoms, cell, positions):
    out = atoms.copy()
    out.set_cell(cell)
    out.set_positions(positions)
    return out


def _apart(R, S, cell):
    """The displacements from S to R, each to the nearest image along the lattice vectors."""
    d = np.linalg.solve(cell.T, (R - S).T).T
    return (d - np.round(d)) @ cell


def _turned(atoms, Q):
    return _with(atoms, atoms.cell[:] @ Q.T, atoms.positions @ Q.T)


def _water(reps, tilts=(0.0, 0.0, 0.0)):
    """12.4 A boxes of 64 waters, their cell sheared by xy, xz, yz (per side), each water rigid."""
    from ase.io import read
    atoms = read(DATA / "water_64.xyz")
    R = atoms.positions.reshape(-1, 3, 3)
    d = R - R[:, :1]
    atoms.positions = (R[:, :1] + d - 12.4 * np.round(d / 12.4)).reshape(-1, 3)     # whole, then repeated
    atoms = atoms.repeat(reps)
    R, sides = atoms.positions.reshape(-1, 3, 3), np.diag(atoms.cell[:])
    shear = np.array([[1.0, 0.0, 0.0], [tilts[0], 1.0, 0.0], [tilts[1], tilts[2], 1.0]])
    cell = shear @ np.diag(sides)
    return _with(atoms, cell, ((R[:, 0] / sides @ cell)[:, None] + R - R[:, :1]).reshape(-1, 3))


def _diamond(reps=(1, 1, 1)):
    from ase.build import bulk
    atoms = bulk("C", "diamond", a=3.567).repeat(reps)
    atoms.rattle(0.05, seed=1)
    return atoms


@functools.cache
def _params(precision):
    from so3lr.flash.loader import load_params
    return load_params(MODEL, precision=precision, lr_cutoff=12.0)


def _engine(atoms, precision="float64", **kw):
    params, statics = _params(precision)
    return E.FlashSO3LR(params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]), **kw)


def _run(eng, atoms, **kw):
    e, f, w = eng.energy_forces_strain(jnp.asarray(atoms.get_positions(), jnp.float64), **kw)
    return float(e), np.asarray(f, np.float64), np.asarray(w, np.float64)


# ---- without a GPU --------------------------------------------------------------------------
CELLS = {
    "hexagonal": np.array([[8.0, 0.0, 0.0], [-4.0, 4.0 * np.sqrt(3.0), 0.0], [0.0, 0.0, 9.0]]),
    "fcc": np.array([[0.0, 5.0, 5.0], [5.0, 0.0, 5.0], [5.0, 5.0, 0.0]]),
    "left-handed": np.array([[5.0, 0.0, 5.0], [0.0, 5.0, 5.0], [5.0, 5.0, 0.0]]),
    "long tilts": np.array([[7.0, 0.0, 0.0], [23.0, 8.0, 0.0], [-19.0, 30.0, 9.0]]),
    "turned box": np.diag([6.0, 7.0, 8.0]) @ _rotation(5).T,
    "turned in the plane, left-handed":
        np.array([[4.0, 7.0, 0.0], [8.0, 0.0, 0.0], [1.0, -2.0, 9.0]]) @ _about_z(0.7).T,
}


@pytest.mark.parametrize("name", CELLS)
def test_standard_form_is_the_same_lattice(name):
    """standard_cell turns the cell and reduced takes other vectors of the same lattice; the
    numbers' box has the cell's volume, and each width is at most the least side."""
    cell = CELLS[name]
    H, Q = C.standard_cell(cell)
    if Q is not None:
        np.testing.assert_allclose(Q @ Q.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(Q) == pytest.approx(1.0)
        np.testing.assert_allclose(np.abs(np.linalg.solve(H.T, (cell @ Q).T)), np.eye(3), atol=1e-12)
    L = C.numbers_of(cell)
    M = C.box_matrix(L)
    steps = np.linalg.solve(H.T, M.T).T
    np.testing.assert_allclose(steps, np.round(steps), atol=1e-12)
    assert np.linalg.det(steps) == pytest.approx(1.0)
    assert np.prod(L[:3]) == pytest.approx(abs(np.linalg.det(cell)))
    assert len(L) == (3 if name == "turned box" else 6)
    if len(L) == 6:
        assert abs(L[3]) <= 0.51 * L[0] and abs(L[4]) <= 0.51 * L[0] and abs(L[5]) <= 0.51 * L[1]
        assert min(C.widths(L)) <= min(np.linalg.norm(M, axis=1)) + 1e-12


def test_an_orthorhombic_box_stays_three_numbers():
    cell = np.diag([6.0, 7.0, 8.0])
    assert C.numbers_of(cell) == [6.0, 7.0, 8.0] and C.standard_cell(cell)[1] is None
    assert C.is_orthorhombic(cell) and not C.is_orthorhombic(cell[[1, 0, 2]])
    with pytest.raises(ValueError, match="positive"):
        C.numbers_of(np.diag([-6.0, 7.0, 8.0]))


@pytest.mark.parametrize("name", CELLS)
def test_wrapping_and_minimum_images(name):
    """The traced helpers against a search over the images: wrapped points lie in the cell and
    stay where they are when wrapped again, and _min_images finds the nearest image wherever
    one is within half of the least width."""
    L = C.numbers_of(CELLS[name])
    H = C.box_matrix(L)
    rng = np.random.default_rng(0)
    R = rng.normal(size=(4000, 3)) * 20.0
    box = tuple(jnp.asarray(v) for v in L)
    for dtype in (jnp.float64, jnp.float32):
        p = tuple(jnp.asarray(R[:, k], dtype) for k in range(3))
        w = E._wrapped(p, box=tuple(b.astype(dtype) for b in box))
        frac = np.linalg.solve(H.T, np.stack(w).astype(np.float64)).T
        assert frac.min() > -3e-5 and frac.max() < 1.0 + 3e-5
        if len(L) == 6:
            for v, again in zip(w, E._wrapped(w, tuple(b.astype(dtype) for b in box))):
                np.testing.assert_array_equal(v, again)
    images = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), -1).reshape(-1, 3) @ H
    inside = np.stack(E._wrapped(tuple(jnp.asarray(R[:, k]) for k in range(3)), box), -1)
    d = inside[:2000] - inside[2000:]
    nearest = np.linalg.norm(d[:, None] + images[None], axis=-1).min(1)
    got = np.linalg.norm(np.stack(E._min_images(tuple(jnp.asarray(d[:, k]) for k in range(3)), box), -1), axis=1)
    near = nearest < 0.5 * min(C.widths(L))
    assert near.sum() > 100
    np.testing.assert_allclose(got[near], nearest[near], atol=1e-10)


@pytest.mark.parametrize("part", ["pme", "p3m", "dispersion"])
def test_pme_in_a_tilted_cell_matches_jaxpme(part):
    """Energy per atom, dE/dq, forces and dE/d(strain) per axis of the mesh part, float64."""
    import jaxpme
    from ase.units import Bohr, Hartree
    from so3lr.mlff.nn.observable.observable_sparse import c6_raw_potential
    L = [13.1, 11.7, 14.9, 4.2, -5.0, 3.3]
    H = jnp.asarray(C.box_matrix(L))
    rng = np.random.default_rng(0)
    R = jnp.asarray((rng.random((64, 3)) * 1.6 - 0.3) @ np.asarray(H))
    q = rng.normal(size=64)
    disp = part == "dispersion"
    q = jnp.asarray(np.abs(q) + 0.5 if disp else q)
    smearing, spacing, ke = 2.0, 1.55, 14.399645351950548
    mesh = E.pme_mesh_shape(L, spacing)
    kgrid = jaxpme.kspace.get_kgrid_mesh(H, mesh_spacing=jnp.array([spacing]))
    assert tuple(kgrid.shape) == mesh
    unit = Bohr if disp else 1.0

    def e_ref(R, q, s=jnp.ones(3)):
        cell = H * s / unit                             # the cell and the positions scaled along x, y, z
        recip = jaxpme.kspace.get_reciprocal(cell)
        kvec = jaxpme.kspace.generate_kvectors(recip, kgrid.shape, dtype=jnp.float64, for_ewald=False)
        potential = jaxpme.potentials.potential(custom_potential=c6_raw_potential()) if disp \
            else jaxpme.potentials.potential()
        solver = (jaxpme.solvers.p3m if part == "p3m" else jaxpme.solvers.pme)(potential, interpolation_nodes=4)
        pot = solver.kspace(jnp.array([smearing / unit]), q, recip, kgrid, kvec, R * s / unit,
                            jnp.abs(jnp.linalg.det(cell)), cell, jnp.array([True, True, True]))
        return (-Hartree if disp else ke) * q * pot

    @jax.jit
    def both(R, q):
        pos3 = tuple(R[:, a] for a in range(3))
        out = (E.pme_dispersion(pos3, q, L, mesh, smearing, Bohr, Hartree, jnp.float64, 23) if disp else
               E.pme_electrostatics(pos3, q, L, mesh, smearing, ke, jnp.float64, 23, bspline=part == "p3m"))
        return (e_ref(R, q), *jax.grad(lambda r, c: e_ref(r, c).sum(), argnums=(0, 1))(R, q), out)

    e_r, gR, gq, (e, g, f, w) = both(R, q)
    # not jitted: in a tilted cell jaxpme's P3M influence function has a strain derivative that is
    # rounding noise, large once compiled (observable_sparse.p3m_influence)
    w_r = jax.grad(lambda s: e_ref(R, q, s).sum())(jnp.ones(3))
    _check("energy", e, e_r, 1e-10)
    _check("dE/dq", g, gq, 1e-10)
    _check("forces", jnp.stack(f, -1), -gR, 1e-10)
    _check("dE/d(strain)", w, w_r, 1e-9)


@pytest.mark.parametrize("settings,task,reason", [
    (dict(ensemble="nvt"), "md", None), (dict(ensemble="nve"), "md", None), ({}, "opt", None),
    ({}, "eval", None), ({}, "ase", None),
    (dict(ensemble="npt", md_P=1.0), "md", None),
    (dict(ensemble="nvt", hydrogen_mass=3.024), "md", None),
    (dict(ensemble="nvt", constraints="water"), "md", "constraints water needs an orthorhombic box"),
    (dict(ensemble="npt", md_P=1.0, npt_barostat="mc"), "md", "npt_barostat mc needs an orthorhombic box"),
    (dict(ensemble="nvt", flash_devices=2), "md", "flash_devices"),
    (dict(ensemble="nvt", verlet_skin=0.8), "md", None),
    (dict(ensemble="npt", md_P=1.0, verlet_skin=4.0), "md", "box widths of at least 3 * (rc + skin)"),
    (dict(ensemble="nvt", respa_lr=2), "md", None),
    (dict(kspace_electrostatics="pme"), "tune", "tune-ewald needs an orthorhombic box"),
])
def test_what_runs_in_a_tilted_cell(settings, task, reason, monkeypatch):
    monkeypatch.setattr(check, "device_problem", lambda: None)
    monkeypatch.setattr(jax, "local_devices", lambda *a, **k: [None, None])
    for atoms in (_water((2, 2, 2), (0.3, 0.2, -0.1)), _turned(_water((2, 2, 2)), _rotation(1))):
        problem = check.flash_problem(settings, atoms, task=task)
        assert (problem is None) if reason is None else (reason in problem), problem


def test_semi_isotropic_npt_needs_a_and_b_in_the_xy_plane(monkeypatch):
    monkeypatch.setattr(check, "device_problem", lambda: None)
    settings = dict(ensemble="npt", md_P=1.0, npt_coupling="semi-isotropic")
    atoms = _water((2, 2, 2), (0.3, 0.2, -0.1))
    for turn in (np.eye(3), _about_z(0.7), np.diag([1.0, -1.0, -1.0]) @ _about_z(0.4)):
        assert check.flash_problem(settings, _turned(atoms, turn), task="md") is None
    assert "xy plane" in check.flash_problem(settings, _turned(atoms, _rotation(1)), task="md")


@pytest.mark.parametrize("name", CELLS)
def test_strained_box_keeps_the_basis(name):
    """The numbers a jitted NPT step gives the kernels (strained_box, widths) are those of the
    strained cell taken anew, for the strains NPT makes; per_axis is given in the box's frame."""
    cell = CELLS[name]
    strains = [0.97, 1.02] + ([np.array([1.02, 1.02, 0.97])] if C.spans_xy(cell) else [])
    eng = E.FlashSO3LR.__new__(E.FlashSO3LR)
    eng.L, (eng._rot, eng._basis) = eng._oriented(cell)
    back = np.eye(3) if eng._rot is None else eng._rot.T
    for strain in strains:
        now = cell * strain
        got = np.asarray(jax.jit(eng.strained_box)(jnp.asarray(now)))
        np.testing.assert_allclose(got, C.numbers_of(now), atol=1e-10)
        np.testing.assert_allclose(jax.jit(C.widths)(jnp.asarray(got)), cell_heights(C.box_matrix(got)), rtol=1e-12)
        at = np.linalg.solve(now.T, (C.box_matrix(got) @ back).T).T         # in units of now's vectors
        np.testing.assert_allclose(at, np.round(at), atol=1e-10)
        assert abs(np.linalg.det(at)) == pytest.approx(1.0)
    if C.spans_xy(cell):
        eng._check_axes(True)
        w = np.asarray(eng.per_axis(jnp.asarray([1.0, 3.0, 5.0])))
        np.testing.assert_allclose(w, [1.0, 3.0, 5.0] if eng._rot is None else [2.0, 2.0, 5.0])
    else:
        with pytest.raises(ValueError, match="xy plane"):
            eng._check_axes(True)


def test_npt_checkpoint_and_log_row_of_a_tilted_cell():
    """A sheared checkpoint resumes on flash and only there; the log row gives the lengths of the
    lattice vectors."""
    from types import SimpleNamespace
    from so3lr.cli import so3lr_md
    box = jnp.asarray((np.diag([10.0, 11.0, 12.0]) @ _rotation(4).T).T)
    so3lr_md.validate_npt_restart_coupling(SimpleNamespace(), box, "isotropic", any_shape=True)
    with pytest.raises(ValueError, match="sheared"):
        so3lr_md.validate_npt_restart_coupling(SimpleNamespace(), box, "isotropic")
    row = so3lr_md.format_md_row(1, 1.0, -2.0, -1.0, 300.0, 0.1, npt_state=SimpleNamespace(), box=box)
    assert "(10.000,11.000,12.000)" in row


def test_shifts_in_a_tilted_cell():
    """In A an atom moves by lattice vectors only, where it leaves the cell; NPT's shift, of
    fractional positions in the box given as an argument, takes it to the same place."""
    from so3lr.flash.md import _fractional_shift, _from_fractional, _periodic_shift, _to_fractional
    cell = C.box_matrix([9.0, 8.0, 10.0, 3.0, -4.0, 2.0]) @ _rotation(2).T
    box = jnp.asarray(cell.T)
    rng = np.random.default_rng(1)
    R, dR = rng.random((500, 3)) @ cell, rng.normal(size=(500, 3))
    new = np.asarray(_periodic_shift(box)(jnp.asarray(R), jnp.asarray(dR)))
    frac = _to_fractional(new, box)
    assert frac.min() > -1e-12 and frac.max() < 1.0 + 1e-12
    moved = np.linalg.solve(cell.T, (new - R - dR).T).T
    np.testing.assert_allclose(moved, np.round(moved), atol=1e-12)
    stayed = np.abs(moved).max(1) < 0.5
    np.testing.assert_array_equal(new[stayed], (R + dR)[stayed])
    for now in (box, box[:, jnp.array([1, 0, 2])]):                # (left-handed)
        s = jax.jit(_fractional_shift(1.1 * box))(jnp.asarray(_to_fractional(R, now)), jnp.asarray(dR), box=now, F=None)
        np.testing.assert_allclose(np.asarray(_from_fractional(s, now)), new, atol=1e-12)


def test_what_the_cpu_engine_takes_in_a_tilted_cell(tmp_path):
    """The CPU engine runs tilted cells wide enough for the minimum image, also the box of a
    restart; what flash needs an orthorhombic box for, it does too."""
    atoms, npt = _water((3, 3, 3)), dict(ensemble="npt", md_P=1.0)

    def tilted(xy, turn=np.eye(3)):
        return _with(atoms, C.box_matrix([37.2, 37.2, 37.2, xy, 0.0, 0.0]) @ turn.T, atoms.positions)
    np.savez(tmp_path / "r.npz", box=np.asarray(tilted(18.0).cell[:]).T)
    restart = dict(ensemble="nvt", restart_load_path=str(tmp_path / "r.npz"))
    for structure, settings, reason in (
            (atoms, dict(ensemble="nvt"), None), (tilted(5.0), dict(ensemble="nvt"), None), (tilted(18.0), npt, None),
            (tilted(18.0, _rotation(1)), npt, None), (atoms, restart, None),
            (atoms, dict(restart, lr_cutoff=17.0), "between its faces) is under twice the long-range cutoff"),
            (tilted(18.0, _rotation(1)), dict(npt, npt_coupling="semi-isotropic"), "xy plane"),
            (tilted(5.0), dict(npt, npt_barostat="mc"), "npt_barostat mc needs an orthorhombic box")):
        problem = check.cpu_structure_problem(settings, structure, 4.5)
        assert (problem is None) if reason is None else (reason in problem), (settings, problem)


@pytest.mark.parametrize("to_tilted", [True, False], ids=["to tilted", "to orthorhombic"])
def test_failed_kernel_build_leaves_the_engine_as_it_was(to_tilted, monkeypatch):
    """The first box of the other kind builds other CUDA kernels. Where that fails (a full disk) or is
    interrupted (Ctrl-C), the engine and its kernels stay as they were and the same box again builds
    them: the kernels for boxes of one kind never run on the other."""
    from so3lr.flash import cuda
    fails = {}

    def prefix(kernels, tilted):
        if kernels in fails:
            raise fails.pop(kernels)
        return f"{kernels}, {'tilted' if tilted else 'orthorhombic'}"
    monkeypatch.setattr(cuda, "ffi_prefix", lambda var, prec, qk16, tilted: prefix("all", tilted))
    monkeypatch.setattr(cuda, "layer0_prefix", lambda var, elements, tilted: prefix("layer 0", tilted))
    monkeypatch.setattr(cuda.CudaKernels, "replan", lambda self: None)
    cells = [np.eye(3) * 26.0, C.box_matrix([28.0, 29.0, 30.0, 13.0, 6.0, 5.0]) @ _rotation(3).T]
    old, new = cells if to_tilted else cells[::-1]
    eng = E.FlashSO3LR(*_params("float32"), np.full(300, 8), old, kernels="pallas", layer0_tables=True, **PME)
    ck = eng.cuda_kernels = cuda.CudaKernels.__new__(cuda.CudaKernels)
    vars(ck).update(eng=eng, variant=None, precision="strict", use_qk16=False, _chunk=32)
    ck.use_box(eng.tilted)
    was = {**vars(eng), **vars(ck)}
    for kernels, error in (("all", cuda.BuildError), ("all", KeyboardInterrupt), ("layer 0", KeyboardInterrupt)):
        fails[kernels] = error
        with pytest.raises(error):
            eng.set_box(new, exact_mesh=True)
        now = {**vars(eng), **vars(ck)}
        assert now.keys() == was.keys() and [k for k in now if now[k] is not was[k]] == []
    eng.set_box(new, exact_mesh=True)
    kind = "tilted" if to_tilted else "orthorhombic"
    assert (ck.prefix, ck.l0_prefix) == (f"all, {kind}", f"layer 0, {kind}")
    assert eng.tilted == ck.tilted == to_tilted and eng.builds == was["builds"] + 1


def test_long_range_walk_reads_within_its_tables(monkeypatch):
    """The Pallas long range (engine._lr_kernel) run by numpy, in a long cell with the largest tilts,
    where a row's range of cells may lie past the row: it finds every partner and reads nothing past
    the end of a table (which on a GPU goes unnoticed)."""
    from types import SimpleNamespace

    class At:
        def __init__(self, table):
            self.table = table

        def __getitem__(self, i):
            return self.table, i if isinstance(i, tuple) else (i,)

    class Table(np.ndarray):
        at = property(At)

    def load(ref, mask, other):
        return np.where(mask, ref[0][tuple(np.where(mask, i, 0) for i in ref[1])], other)

    def store(ref, values, mask):
        ref[0][tuple(np.broadcast_to(i, mask.shape)[mask] for i in ref[1])] = values[mask]

    def fori_loop(lo, hi, body, value):
        for k in range(lo, hi):
            value = body(np.int32(k), value)
        return value
    monkeypatch.setattr(E, "jnp", np)
    monkeypatch.setattr(E, "lax", SimpleNamespace(rem=np.fmod, div=np.floor_divide, fori_loop=fori_loop))
    monkeypatch.setattr(E, "pl", SimpleNamespace(program_id=lambda _: 0, num_programs=lambda _: 1))
    monkeypatch.setattr(E, "plgpu", SimpleNamespace(load=load, store=store, debug_barrier=lambda: None))

    n, reach, L = 100, 12.0, [110.0, 33.0, 33.0, 55.0, 55.0, 0.0]
    (NX, NY, NZ), kc, images, _ = check.layout(L, 4.5, reach)
    assert not images
    frac, H = np.random.default_rng(0).random((n, 3)), C.box_matrix(L)
    cx, cy, cz = (frac * [NX, NY, NZ]).astype(int).T
    cell_of = (cz * NY + cy) * NX + cx
    order = np.argsort(cell_of)
    start = np.searchsorted(cell_of[order], np.arange(NX * NY * NZ + 1))

    def table(values, dtype=np.float32):
        return np.array(values, dtype).view(Table)
    zeros, one = lambda *shape: table(np.zeros(shape)), table(np.ones(n))
    index = lambda values: table(values, np.int32)
    most, partners, sums = index([0]), zeros(n), [zeros(n) for _ in range(E.NFW)]
    # with unit charges and phi(r) = 1, dE/dq is the number of partners
    E._lr_kernel(*table((frac @ H).T, np.float64), index(one), one, one, one, table([1.0]), table([1.0]),
                 index(order), index(start), index(cell_of), table(np.ones(65)), zeros(65),
                 table([reach, reach / 64, 64, 1, 1, 1, 1, 1, 1, reach, reach]), zeros(n), sums, None,
                 table(L, np.float64), None, None, index([0]), None, zeros(n), partners, zeros(n), zeros(n), sums,
                 index(np.zeros((1, n))), most, None, N=n, NX=NX, NY=NY, NZ=NZ, KC=kc, MAXH=n, ELEC=True,
                 DISP=False, DPME=False, FAR=False, EL_SWITCH=False, DISP_SWITCH=False)
    shifts = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), -1).reshape(-1, 3)
    d = (frac[:, None, None] - frac[None, :, None] + shifts) @ H
    count = (np.linalg.norm(d, axis=-1) < reach).sum((1, 2)) - 1             # (without the atom itself)
    np.testing.assert_allclose(partners, count, rtol=1e-6)
    assert most[0] == count.max()


# ---- on a GPU -------------------------------------------------------------------------------
STRUCTURES = {
    "water": lambda: _water((3, 3, 3), (0.31, -0.22, 0.17)),                       # minimum images
    "water, half tilts": lambda: _water((3, 3, 3), (0.5, 0.5, 0.5)),
    "water, turned": lambda: _turned(_water((3, 3, 3), (-0.4, 0.45, -0.35)), _rotation(3)),
    "small water": lambda: _water((2, 1, 1), (0.3, 0.2, -0.35)),                   # images, long range
    "diamond": lambda: _diamond((2, 2, 3)),                                        # images, both ranges
    "two atoms": lambda: _diamond(),
}


@functools.cache
def _reference(name, kspace):
    """Energy and forces on the exact neighbour lists (float64)."""
    from so3lr import So3lrCalculator
    k = dict(kspace_electrostatics=kspace, kspace_smearing=2.0, kspace_spacing=1.55) if kspace else {}
    atoms = STRUCTURES[name]()
    atoms.calc = So3lrCalculator(model=MODEL, lr_cutoff=12.0, dtype=np.float64, neighbor_backend="exact", **k)
    return atoms.get_potential_energy(), atoms.get_forces()


@GPU
@pytest.mark.parametrize("name", STRUCTURES)
def test_tilted_cell_matches_exact_neighbour_lists(name):
    """The float64 engine gives the exact neighbour lists' energy and forces."""
    atoms = STRUCTURES[name]()
    eng = _engine(atoms)
    assert eng.tilted
    e, f, _ = _run(eng, atoms)
    e_ref, f_ref = _reference(name, None)
    assert abs(e - e_ref) / len(atoms) < 1e-9
    assert np.abs(f - f_ref).max() < 1e-6 * max(1.0, np.abs(f_ref).max())


@CUDA
@pytest.mark.parametrize("name,kspace,staged", [
    ("water", None, False), ("water", "pme", False), ("water, half tilts", "p3m", False),
    ("water, turned", "p3m", False), ("water, turned", "pme", True), ("small water", None, True),
    ("small water", "p3m", False), ("diamond", "pme", False), ("two atoms", None, False)])
def test_cuda_kernels_in_a_tilted_cell(name, kspace, staged):
    """The CUDA kernels give the float64 engine's energy, forces and dE/d(strain) to float32
    accuracy, with and without PME for both parts."""
    atoms = STRUCTURES[name]()
    kw = dict(PME, pme_bspline=kspace == "p3m") if kspace else {}
    e_ref, f_ref, w_ref = _run(_engine(atoms, **kw), atoms)
    eng = _engine(atoms, "float32", keep_attention=True, kernels="cuda", staged=staged, **kw)
    assert eng.cuda_kernels is not None and eng.cuda_kernels.tilted
    e, f, w = (eng.energy_forces_strain_staged if staged else eng.energy_forces_strain)(
        jnp.asarray(atoms.get_positions(), jnp.float64))
    _check("energy", e, e_ref, 2e-6)
    _check("forces", f, f_ref, 1e-4)
    assert abs(float(w) - w_ref) < 1e-5 * len(atoms) + 1e-4 * abs(w_ref)


@GPU
@pytest.mark.parametrize("kernels", ["float64", pytest.param("cuda", marks=CUDA)])
def test_sheared_lattice_vectors_give_the_same_crystal(kernels, monkeypatch):
    """An orthorhombic box described by a, b + a, c + a + b, its tilts not reduced: energy,
    forces and dE/d(strain) per axis are the box's (three numbers), in the minimum image and
    over the images."""
    precision, kw = ("float64", {}) if kernels == "float64" else \
        ("float32", dict(keep_attention=True, kernels="cuda"))
    for reps in ((4, 4, 4), (1, 1, 1)):
        atoms = _water(reps)
        box = np.asarray(atoms.cell[:])
        e_ref, f_ref, w_ref = _run(_engine(atoms, precision, **kw), atoms, diag=True)
        with monkeypatch.context() as m:
            m.setattr(C, "reduced", lambda H: np.array(H))
            eng = _engine(_with(atoms, np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]]) @ box, atoms.positions),
                          precision, **kw)
        assert eng.tilted and eng.images == (reps == (1, 1, 1))
        e, f, w = _run(eng, atoms, diag=True)
        exact = kernels == "float64"
        _check("energy", e, e_ref, 1e-12 if exact else 1e-6)
        _check("forces", f, f_ref, 1e-9 if exact else 1e-4)
        _check("dE/d(strain) per axis", w, w_ref, 1e-9 if exact else 3e-4)


@GPU
@pytest.mark.parametrize("kw", [{}, dict(PME, pme_bspline=True)], ids=["cutoff", "p3m"])
def test_turned_crystal_has_turned_forces(kw):
    """The same energy and dE/d(strain), and the forces turned with it, for a tilted cell, a
    box turned off its axes (three numbers) and vectors in a left-handed order."""
    Q = _rotation(7)
    for atoms in (_water((2, 2, 1), (0.3, 0.2, -0.35)), _water((2, 2, 1))):
        e_ref, f_ref, w_ref = _run(_engine(atoms, **kw), atoms)
        turned = _turned(atoms, Q)
        eng = _engine(turned, **kw)
        assert eng.tilted == (abs(atoms.cell[1, 0]) > 0)
        e, f, w = _run(eng, turned)
        _check("energy", e, e_ref, 1e-12)
        _check("forces", f, f_ref @ Q.T, 1e-9)
        _check("dE/d(strain)", w, w_ref, 1e-9)
        with pytest.raises(ValueError, match="per axis"):
            eng.energy_forces_strain(jnp.asarray(turned.positions), diag=True)
        if not kw:                                    # (another mesh along other vectors)
            swapped = _with(turned, np.asarray(turned.cell[:])[[1, 0, 2]], turned.positions)
            e, f, _ = _run(_engine(swapped), swapped)
            _check("energy, left-handed", e, e_ref, 1e-12)
            _check("forces, left-handed", f, f_ref @ Q.T, 1e-9)


@GPU
@pytest.mark.parametrize("kw", [{}, PME, dict(PME, pme_bspline=True)], ids=["cutoff", "pme", "p3m"])
def test_small_tilted_cell_follows_its_supercell(kw):
    """A tilted cell under twice the cutoff across gives per copy what its supercell gives, the
    meshes commensurate."""
    atoms = _water((1, 1, 1), (0.3, 0.2, -0.35))
    big = atoms.repeat((3, 3, 3)) if not kw else atoms.repeat((2, 2, 2))
    n = len(big) // len(atoms)
    eng, ref = _engine(atoms, **kw), _engine(big, **kw)
    assert eng.images and eng.tilted and ref.tilted and (kw or not ref.images)
    if kw:
        assert [2 * m for m in eng.mesh_el] == list(ref.mesh_el) and eng.mesh_disp == eng.mesh_el
    e, f, w = _run(eng, atoms, diag=True)
    e_ref, f_ref, w_ref = _run(ref, big, diag=True)
    _check("energy", e * n, e_ref, 1e-10)
    _check("forces", f, f_ref[:len(atoms)], 1e-9)
    _check("dE/d(strain) per axis", w * n, w_ref, 1e-9)


@GPU
@pytest.mark.parametrize("bspline", [False, True], ids=["pme", "p3m"])
def test_forces_and_strain_are_the_energys_derivatives(bspline):
    """Finite differences in a small tilted cell with PME (or P3M) and dispersion PME, float64."""
    atoms = _water((1, 1, 1), (0.3, 0.2, -0.35))
    eng = _engine(atoms, **PME, pme_bspline=bspline)
    _, f, w = _run(eng, atoms, diag=True)
    h = 1e-4

    def energy(R, cell):
        eng.set_box(cell)
        return float(eng.energy_forces(jnp.asarray(R))[0])
    R, cell = atoms.positions, np.asarray(atoms.cell[:])
    meshes, tol = (eng.mesh_el, eng.mesh_disp), 1e-5
    for i, k in ((0, 0), (17, 1), (101, 2)):
        d = np.zeros_like(R)
        d[i, k] = h
        assert -(energy(R + d, cell) - energy(R - d, cell)) / (2 * h) == pytest.approx(f[i, k], abs=tol)
    for k in range(3):
        s = np.ones(3)
        s[k] += h
        up, down = energy(R * s, cell * s), energy(R * (2 - s), cell * (2 - s))
        assert (up - down) / (2 * h) == pytest.approx(w[k], abs=1e-4 * max(1.0, abs(w[k])))
    assert (eng.mesh_el, eng.mesh_disp) == meshes


@GPU
@pytest.mark.parametrize("kernels,reps", [("float64", 1), pytest.param("cuda", 1, marks=CUDA),
                                          pytest.param("cuda", 3, marks=CUDA)])      # images, images, minimum image
def test_box_moves_as_in_npt(kernels, reps):
    """A cell laid out with NPT's margin, then strained (isotropically, and a and b apart from the
    height) as the box of a jitted step and by set_box: nothing is laid out again within the margin,
    and energy, forces and dE/d(strain) are those of an engine made for the cell."""
    precision, kw = ("float64", {}) if kernels == "float64" else \
        ("float32", dict(keep_attention=True, kernels="cuda"))
    kw = dict(kw, **PME, pme_bspline=True)
    turn = np.diag([1.0, -1.0, -1.0]) @ _about_z(0.4)
    start = _turned(_water((reps,) * 3, (-0.5, 0.2, -0.35)), turn)
    eng = _engine(start, precision, box_margin=check.NPT_BOX_MARGIN, **kw)
    assert eng.tilted and eng.images == (reps == 1)
    builds, exact = eng.builds, kernels == "float64"

    def compare(result, atoms):
        ref = _engine(atoms, precision, **kw)
        assert (ref.mesh_el, ref.mesh_disp) == (eng.mesh_el, eng.mesh_disp)
        for name, a, b in zip(("energy", "forces", "dE/d(strain)"), result, _run(ref, atoms, diag=True)):
            _check(name, a, b, 1e-9 if exact else {"energy": 1e-6, "forces": 2e-4}.get(name, 3e-4))
    for strain in (0.98, np.array([0.99, 0.99, 0.975])):
        atoms = _with(start, start.cell[:] * strain, start.positions * strain)
        R, H = jnp.asarray(atoms.positions), jnp.asarray(np.asarray(atoms.cell[:]))
        e, f, over, w = jax.jit(lambda R, H: eng._energy_forces(R, eng.strained_box(H)))(R, H)
        assert int(over) == 0
        compare((e, f, eng.per_axis(w)), atoms)
        eng.set_box(H)
        compare(_run(eng, atoms, diag=True), atoms)
        assert eng.builds == builds
    atoms = _with(start, start.cell[:] * 0.95, start.positions * 0.95)
    eng.set_box(np.asarray(atoms.cell[:]))
    assert eng.builds == builds + 1
    compare(_run(eng, atoms, diag=True), atoms)


@GPU
@pytest.mark.parametrize("precision", ["float64", pytest.param("mixed", marks=CUDA)])      # (mixed: CUDA kernels)
def test_calculator_goes_between_cell_shapes(precision):
    """One FlashCalculator over boxes of three shapes gives what a new one gives for each, and
    So3lrEngine takes flash for a tilted cell."""
    from so3lr import FlashCalculator
    from so3lr.engine import So3lrEngine
    exact = precision == "float64"
    kw = dict(model=MODEL, precision=precision, kspace_electrostatics="pme")
    calc = FlashCalculator(**kw)
    tilted = _water((2, 2, 2), (0.3, 0.2, -0.1))        # (then only turned: nothing is laid out again)
    frames = [_water((2, 2, 2)), tilted, _turned(tilted, _rotation(8)),
              _turned(_water((2, 2, 2), (-0.2, 0.1, 0.4)), _rotation(4)), _water((2, 2, 2))]
    for atoms in frames:
        atoms.positions += 5.0 * np.random.default_rng(0).integers(-1, 2, (len(atoms), 3)) @ atoms.cell[:]
        ref = atoms.copy()
        atoms.calc, ref.calc = calc, FlashCalculator(**kw)
        assert atoms.get_potential_energy() == pytest.approx(ref.get_potential_energy(), abs=1e-7 if exact else 2e-3)
        np.testing.assert_allclose(atoms.get_forces(), ref.get_forces(), atol=1e-6 if exact else 5e-4)
    if not exact:
        return
    atoms = STRUCTURES["small water"]()
    engine = So3lrEngine(atoms.numbers, MODEL, precision="float64")
    e, f = engine(atoms.positions, np.asarray(atoms.cell[:]))
    e_ref, f_ref = _reference("small water", None)
    assert engine.backend == "flash" and abs(e - e_ref) < 1e-6 and np.abs(f - f_ref).max() < 1e-5


@CUDA
def test_verlet_skin_in_a_tilted_cell():
    """The Verlet skin's list, filtered while the atoms move and the cell is strained in every way
    (sides, tilts), has exactly the pairs within the cutoff and gives a new list's energy, forces
    and strain. The cache is made again only now and then, also where the tilts alone change."""
    atoms = _turned(_water((2, 2, 2), (0.45, -0.3, 0.4)), _rotation(2))
    eng = _engine(atoms, "float32", keep_attention=True, kernels="cuda", kernel_precision="strict", **PME)
    assert eng.tilted and eng._rot is not None
    skin, rng = 0.8, np.random.default_rng(11)
    R0, L0 = np.asarray(atoms.positions, np.float64), np.asarray(eng.box, np.float64)
    H0 = C.box_matrix(L0)
    images = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3, indexing="ij"), -1).reshape(-1, 3)

    def pairs(R, H):
        d = R[:, None] - R[None]
        d -= np.round(np.linalg.solve(H.T, d.reshape(-1, 3).T).T).reshape(d.shape) @ H
        r2 = np.min([((d + image @ H) ** 2).sum(-1) for image in images], axis=0)
        np.fill_diagonal(r2, np.inf)
        return r2 < float(eng.rc) ** 2

    eval_vl, evaluate = eng.verlet_fn(skin=skin), jax.jit(eng._energy_forces)
    every, tilts = np.array([[1.0, 0, 0], [0.7, -0.6, 0], [-0.5, 0.8, -1.0]]), np.array([[0, 0, 0], [1.0, 0, 0], [1.0, -1.0, 0]])
    for step_A, strain in [(0.05, lambda i: 0.0 * every), (0.02, lambda i: 0.03 * np.sin(0.8 * i) * every),
                           (0.0, lambda i: 0.02 * i * tilts)]:
        vl, R, made = eng.verlet_init(R0, L0, skin=skin), R0, 0
        for step in range(10):
            R = R + rng.normal(0.0, step_A, R.shape)
            grow = np.eye(3) + strain(step)
            H = H0 @ grow                                       # a stays along x, b in the xy plane
            L = jnp.asarray([H[0, 0], H[1, 1], H[2, 2], H[1, 0], H[2, 0], H[2, 1]])
            Rs = R @ eng._rot @ grow @ eng._rot.T               # the atoms go along with the cell
            before = vl[0]
            e_vl, f_vl, over_vl, w_vl, vl = eval_vl(jnp.asarray(Rs), L, vl)
            made += not bool(jnp.array_equal(before, vl[0]))
            if step_A:                                          # (the last strain leaves the long range's layout)
                e, f, over, w = evaluate(jnp.asarray(Rs), L)
                assert int(over) == int(over_vl) == 0
                assert abs(float(e_vl - e)) < 1e-6 * len(atoms)
                assert float(jnp.abs(f_vl - f).max()) < 1e-3 and float(jnp.abs(w_vl - w).max()) < 2e-2
            _, perm, z, elem, nbr, cnt, _ = vl
            with eng._atoms(z, elem, L):
                nb = eng.cuda_kernels.build_from_skin(eng._pos3(jnp.asarray(Rs @ eng._rot)[perm]), nbr, cnt, need_lr=False)
                eng.cuda_kernels.clear()
            expected = pairs((Rs @ eng._rot)[np.asarray(perm)], H)
            np.testing.assert_array_equal(np.asarray(nb[4]), expected.sum(1))
            for row, want in zip(np.asarray(nb[3]), expected):
                np.testing.assert_array_equal(row[:want.sum()], np.flatnonzero(want))
        assert 0 < made < 5, made


@GPU
@pytest.mark.parametrize("kernels,tilts", [
    pytest.param("cuda", (0.45, -0.3, 0.4), marks=CUDA), pytest.param("cuda", (0.0, 0.0, 0.0), marks=CUDA),
    ("pallas", (0.45, -0.3, 0.4))], ids=["cuda-tilted", "cuda-orthorhombic", "pallas-tilted"])
def test_respa_split_in_a_turned_cell(kernels, tilts):
    """r-RESPA in a turned cell: the same mean field and fast forces as before the turn; its combined
    forces, with a Verlet skin too (CUDA), are the fast ones and n times the rest of the exact ones."""
    before, Q = _water((2, 2, 2), tilts), _rotation(2)
    kw = dict(keep_attention=True, kernels=kernels, kernel_precision="strict", **PME)
    parts = []
    for atoms in (before, _turned(before, Q)):
        eng, R = _engine(atoms, "float32", **kw), jnp.asarray(atoms.positions, jnp.float64)
        e, f, over, _ = eng._jit(R, eng.box, rot=eng._rot)
        mean_field = eng.respa_mean_field(R)
        fast, combined = eng.respa_fns(n_respa=4)
        _, f_fast, over_fast, _ = fast(R, eng.box, mean_field)
        assert int(over) == int(over_fast) == 0
        results = [combined(R, eng.box, mean_field)]
        if kernels == "cuda":
            results.append(eng.respa_fns(n_respa=4, skin=0.8)[1](R, eng.box, mean_field, eng.verlet_init(R, skin=0.8)))
        for e_n, f_n, over_n, *_ in results:
            assert int(over_n) == 0 and abs(float(e_n - e)) < 1e-6 * len(atoms)
            assert float(jnp.abs(f_n - (f_fast + 4.0 * (f - f_fast))).max()) < 2e-3
        parts.append((np.concatenate([np.asarray(m) for m in mean_field]), np.asarray(f_fast, np.float64)))
    (mean_field, f_fast), (mean_field_turned, f_turned) = parts
    assert eng._rot is not None and eng.tilted == any(tilts)
    _check("mean field", mean_field_turned, mean_field, 1e-4)
    np.testing.assert_allclose(f_turned, f_fast @ Q.T, atol=1e-3)


NO_KSPACE = ["--kspace-electrostatics", "none", "--kspace-dispersion", "none"]     # (auto: PME in a box)


def _so3lr(args, cwd):
    result = subprocess.run(["so3lr", *args], cwd=cwd, capture_output=True, text=True)
    assert result.returncode == 0, (result.stdout + result.stderr)[-3000:]
    return result.stdout + result.stderr


@GPU
def test_md_in_a_tilted_cell(tmp_path):
    """`so3lr nve` in a turned, tilted cell on flash: velocity Verlet on the exact neighbour
    lists' forces; its restart goes on as if it had not stopped; both trajectory formats
    carry the cell."""
    import h5py
    from ase import units
    from ase.io import read, write
    from so3lr import So3lrCalculator
    atoms = _turned(_water((1, 1, 1), (0.3, 0.2, -0.35)), _rotation(6))
    m = atoms.get_masses()[:, None]
    p = np.random.default_rng(3).normal(size=(len(atoms), 3)) * np.sqrt(300.0 * units.kB * m)
    atoms.set_momenta(p - m * p.sum(0) / m.sum())
    write(tmp_path / "w.xyz", atoms)
    atoms = read(tmp_path / "w.xyz")
    run = ["nve", "--input", "w.xyz", "--no-relax", "--md-steps", "4", "--dt", "0.5", "--precision", "float64",
           "--model", MODEL, *NO_KSPACE]
    _so3lr([*run, "--md-cycles", "2", "--output", "a.hdf5"], tmp_path)
    _so3lr([*run, "--md-cycles", "1", "--output", "b.xyz", "--restart-save", "b.npz"], tmp_path)
    _so3lr([*run, "--md-cycles", "1", "--output", "c.xyz", "--restart-load", "b.npz"], tmp_path)
    assert "Engine: flash" in (tmp_path / "a.log").read_text()

    calc = So3lrCalculator(model=MODEL, lr_cutoff=12.0, dtype=np.float64, neighbor_backend="exact")
    ref, dt = atoms.copy(), 0.5 * units.fs
    ref.calc = calc
    mom = ref.get_momenta()
    for _ in range(8):
        mom = mom + 0.5 * dt * ref.get_forces()
        ref.positions += dt * mom / m
        mom = mom + 0.5 * dt * ref.get_forces()

    with h5py.File(tmp_path / "a.hdf5") as h:
        np.testing.assert_allclose(h["box"][-1], atoms.cell[:], atol=1e-6)
        np.testing.assert_allclose(h.attrs["cell_a0"], atoms.cell[:], atol=1e-6)
        end = h["positions"][-1] @ np.asarray(atoms.cell[:])
    assert np.abs(_apart(end, ref.positions, atoms.cell[:])).max() < 1e-5
    c = read(tmp_path / "c.xyz")
    np.testing.assert_allclose(c.cell[:], atoms.cell[:], atol=1e-6)
    assert np.abs(_apart(c.positions, end, atoms.cell[:])).max() < 1e-6


@GPU
@pytest.mark.parametrize("coupling", ["isotropic", "semi-isotropic"])
def test_npt_does_not_depend_on_the_lattice_vectors(tmp_path, coupling, monkeypatch):
    """NPT at 10 kbar of one crystal given in other ways: a, b + a, c + a + b with the tilts not
    reduced (six numbers), turned, a left-handed order of the vectors. The same volumes,
    positions, momenta and conserved quantity, as the box given by its three sides."""
    import h5py
    from ase import units
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import md
    base = _water((1, 1, 1))
    m = base.get_masses()[:, None]
    p = np.random.default_rng(3).normal(size=(len(base), 3)) * np.sqrt(300.0 * units.kB * m)
    p -= m * p.sum(0) / m.sum()
    turn = _rotation(3) if coupling == "isotropic" else np.diag([1.0, -1.0, -1.0]) @ _about_z(0.4)
    sheared, swapped = np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]]), np.eye(3)[[1, 0, 2]]
    out = []
    ways = [(np.eye(3), turn), (sheared, np.eye(3)), (swapped, turn), (np.eye(3), np.eye(3))]
    for i, (vectors, Q) in enumerate(ways):
        atoms = _turned(_with(base, vectors @ base.cell[:], base.positions), Q)
        atoms.set_momenta(p @ Q.T)
        s = dict(YAML_DEFAULTS, input_file=str(tmp_path / "w.xyz"), output_file=str(tmp_path / f"{i}.hdf5"),
                 output_format="hdf5", log_file=str(tmp_path / f"{i}.log"), ensemble="npt", npt_coupling=coupling,
                 precision="float64", model_path="so3lr-tauri-s-2606", md_P=10000.0, md_T=300.0,
                 md_dt=0.0005, md_cycles=2, md_steps=5, nhc_baro=100, relax_before_run=False, restart_save_path=None)
        with monkeypatch.context() as mp:
            if i == 1:
                mp.setattr(C, "reduced", lambda H: np.array(H, np.float64))
            md.perform_md_flash(s, atoms=atoms)
        with h5py.File(tmp_path / f"{i}.hdf5") as h:
            cells = np.asarray(h["box"])
            cells = (cells if cells.ndim == 3 else cells[:, None] * np.eye(3)) @ Q
            out.append((cells, np.asarray(h["positions"]) @ cells, np.asarray(h["momenta"]) @ Q))
        log = (tmp_path / f"{i}.log").read_text()
        assert "a step at a time" not in log
        out[-1] += ([float(r.split("\t")[4]) for r in log.splitlines() if r.count("\t") > 6 and "KE" not in r],)
    cells, R, P, H = out[1]
    volume = np.abs(np.linalg.det(cells))
    assert volume[-1] < 0.999 * base.get_volume() and len(H) == 3
    for cells_i, R_i, P_i, H_i in out[:1] + out[2:]:
        np.testing.assert_allclose(np.abs(np.linalg.det(cells_i)), volume, rtol=1e-9)
        np.testing.assert_allclose(P_i, P, atol=1e-6)
        np.testing.assert_allclose(H_i, H, atol=2e-3)
        for cell, new, old in zip(cells, R_i, R):
            np.testing.assert_allclose(_apart(new, old, cell), 0.0, atol=1e-6)


@GPU
@pytest.mark.parametrize("coupling", ["isotropic", "semi-isotropic"])
def test_npt_run_and_restart_in_a_tilted_cell(tmp_path, coupling):
    """`so3lr` NPT in a tilted cell with the default settings (mixed precision, PME) stays in the
    jitted loop, keeps the cell's shape (semi-isotropic: that of a and b), and its restart goes on
    as if it had not stopped; an NVT run takes the checkpoint too."""
    import yaml
    from ase.io import read, write
    atoms = _turned(_water((2, 2, 2), (-0.5, 0.2, -0.3)), _rotation(6) if coupling == "isotropic" else _about_z(0.7))
    atoms.arrays.pop("momenta", None)
    write(tmp_path / "w.xyz", atoms)
    base = dict(input_file="w.xyz", ensemble="npt", npt_coupling=coupling, md_P=1.0, md_T=300.0, md_dt=0.5,
                md_steps=5, nhc_baro=300, relax_before_run=False, model=MODEL, output_format="extxyz")
    runs = dict(a=dict(md_cycles=2), b=dict(md_cycles=1, restart_save_path="b.npz"),
                c=dict(md_cycles=1, restart_load_path="b.npz"),
                d=dict(md_cycles=1, restart_load_path="b.npz", restart_reset=True, ensemble="nvt"))
    for name, extra in runs.items():
        (tmp_path / f"{name}.yaml").write_text(yaml.safe_dump(
            dict(base, output_file=f"{name}.xyz", log_file=f"{name}.log", **extra)))
        _so3lr(["--settings", f"{name}.yaml"], tmp_path)
        log = (tmp_path / f"{name}.log").read_text()
        assert "Engine: flash" in log and "a step at a time" not in log, log[-2000:]
    first, last = read(tmp_path / "a.xyz", ":")
    resumed, fixed = read(tmp_path / "c.xyz"), read(tmp_path / "d.xyz")
    ratio = np.linalg.norm(last.cell[:], axis=1) / np.linalg.norm(atoms.cell[:], axis=1)
    assert abs(ratio[0] - 1.0) > 1e-4 and ratio[1] == pytest.approx(ratio[0], abs=1e-6)
    assert last.cell.angles()[2] == pytest.approx(atoms.cell.angles()[2], abs=1e-3)
    if coupling == "isotropic":
        np.testing.assert_allclose(last.cell[:], ratio[0] * atoms.cell[:], atol=1e-4)
    np.testing.assert_allclose(resumed.cell[:], last.cell[:], atol=1e-5)
    np.testing.assert_allclose(fixed.cell[:], first.cell[:], atol=1e-5)
    assert np.abs(_apart(resumed.positions, last.positions, last.cell[:])).max() < 1e-4


@CUDA
@pytest.mark.parametrize("ensemble,tilts", [("nve", (-0.5, 0.2, -0.3)), ("npt", (-0.5, 0.2, -0.3)), ("npt", (0.0, 0.0, 0.0))])
def test_md_with_a_verlet_skin_in_a_tilted_cell(tmp_path, ensemble, tilts):
    """MD in a turned cell, tilted or orthorhombic, takes the same path with verlet_skin as without it, in the jitted
    loop and past the list's rebuilds."""
    import h5py
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import md
    atoms = _turned(_water((2, 2, 2), tilts), _rotation(6))
    atoms.arrays.pop("momenta", None)
    out = []
    for skin in (None, 0.3):
        s = dict(YAML_DEFAULTS, input_file=str(tmp_path / "w.xyz"), output_file=str(tmp_path / f"{skin}.hdf5"),
                 output_format="hdf5", log_file=str(tmp_path / f"{skin}.log"), ensemble=ensemble, verlet_skin=skin,
                 model_path=MODEL, md_T=300.0, init_T=300.0, md_dt=0.0005, md_cycles=4, md_steps=20, seed=3,
                 relax_before_run=False, restart_save_path=None, **(dict(md_P=2000.0) if ensemble == "npt" else {}))
        md.perform_md_flash(s, atoms=atoms)
        log = (tmp_path / f"{skin}.log").read_text()
        assert "a step at a time" not in log and ("Verlet neighbor-list skin" in log) == (skin is not None)
        with h5py.File(tmp_path / f"{skin}.hdf5") as h:
            cells = np.asarray(h["box"])
            cells = np.broadcast_to(cells if cells.ndim == 3 else cells[:, None] * np.eye(3), (len(h["positions"]), 3, 3))
            out.append((cells, np.asarray(h["positions"])))
    (cells, a), (cells_skin, b) = out
    np.testing.assert_allclose(cells_skin, cells, atol=1e-5)
    assert (abs(cells[-1] - cells[0]).max() > 5e-3) == (ensemble == "npt")
    moved = [np.linalg.norm(((d := s - s0) - np.round(d)) @ H, axis=-1).max()
             for s, s0, H in ((b[-1], a[-1], cells[-1]), (a[-1], a[0], cells[-1]))]
    assert moved[0] < 1e-3 and moved[1] > 0.3


@CUDA
@pytest.mark.parametrize("ensemble,tilts", [("nve", (-0.5, 0.2, -0.3)), ("nvt", (0.0, 0.0, 0.0)), ("nvt-langevin", (-0.5, 0.2, -0.3))])
def test_respa_md_in_a_turned_cell(tmp_path, ensemble, tilts):
    """MD with respa_lr in a turned cell takes the turned path of MD in the cell before the turn,
    also when a restart goes on with a Verlet skin. (Langevin's random kicks do not turn: there the
    restart alone.)"""
    from ase.io import read
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import md
    before, Q = _water((2, 2, 2), tilts), _rotation(6)
    momenta = np.random.default_rng(1).normal(size=(len(before), 3)) * np.sqrt(before.get_masses() * 0.025)[:, None]
    before.set_momenta(momenta - momenta.mean(0))
    after = _turned(before, Q)
    after.set_momenta(before.get_momenta() @ Q.T)
    runs = dict(before=dict(md_cycles=2), whole=dict(md_cycles=2), half=dict(md_cycles=1, restart_save_path=str(tmp_path / "r.npz")),
                rest=dict(md_cycles=1, restart_load_path=str(tmp_path / "r.npz"), verlet_skin=0.3))
    last = {}
    for name, extra in runs.items():
        s = dict(YAML_DEFAULTS, input_file=str(tmp_path / "w.xyz"), output_file=str(tmp_path / f"{name}.xyz"),
                 output_format="extxyz", log_file=str(tmp_path / f"{name}.log"), ensemble=ensemble, respa_lr=2, md_T=300.0,
                 model_path=MODEL, md_dt=0.0005, md_steps=20, seed=3, relax_before_run=False, **{"restart_save_path": None, **extra})
        md.perform_md_flash(s, restart=name == "rest", atoms=before if name == "before" else after)
        log = (tmp_path / f"{name}.log").read_text()
        assert "every 2 steps" in log and "a step at a time" not in log and "repeated" not in log
        last[name] = read(tmp_path / f"{name}.xyz", -1)
    cell, R = after.cell[:], last["whole"].positions
    others = dict(rest=last["rest"].positions)
    if ensemble != "nvt-langevin":
        others["before"] = last["before"].positions @ Q.T
    for name, other in others.items():
        assert np.linalg.norm(_apart(other, R, cell), axis=-1).max() < 2e-3, name
    np.testing.assert_allclose(last["whole"].cell[:], cell, atol=1e-5)
    assert np.linalg.norm(_apart(R, after.positions, cell), axis=-1).max() > 0.1


@GPU
def test_opt_and_eval_in_a_tilted_cell(tmp_path):
    """`so3lr opt` lowers the energy there, and `so3lr eval` gives the exact lists' energies
    for tilted and orthorhombic structures of one file."""
    from ase.io import read, write
    write(tmp_path / "o.xyz", STRUCTURES["diamond"]())
    _so3lr(["opt", "--input", "o.xyz", "--output", "r.xyz", "--min-cycles", "5", "--min-steps", "10", "--model", MODEL,
            *NO_KSPACE], tmp_path)
    frames = [STRUCTURES["diamond"](), read(tmp_path / "r.xyz", -1), STRUCTURES["small water"](), _water((2, 1, 1))]
    for atoms in frames:
        atoms.calc = None
        atoms.info.clear()
    write(tmp_path / "f.xyz", frames)
    out = _so3lr(["eval", "--datafile", "f.xyz", "--save-to", "p.xyz", "--targets", "energy,forces", "--model", MODEL,
                  "--lr-cutoff", "12", "--precision", "float64", *NO_KSPACE], tmp_path)
    assert "Engine: flash" in out, out[-2000:]
    e = [a.info["energy_so3lr"] for a in read(tmp_path / "p.xyz", ":")]
    assert e[1] < e[0] - 0.1
    assert e[0] == pytest.approx(_reference("diamond", None)[0], abs=1e-5)
    assert e[2] == pytest.approx(_reference("small water", None)[0], abs=1e-5)
