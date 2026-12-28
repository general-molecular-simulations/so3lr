"""The CPU engine (``so3lr.flash.cpu``) against the neighbour-list model (So3lrEngine's standard
way), float64 on the CPU: energy, forces and dE/d(strain) for the default, large and legacy
models (the small one: the default's widths and C++ kernels, one layer fewer), periodic (real
space and PME; boxes of other shapes against the exact images) and in free space (12 and 1000 A),
mixed elements with a charge, contacts at the descriptor floor, and rows that widen."""
import functools
import pathlib

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("x64")

DATA = pathlib.Path(__file__).parent / "test_data"
LR = 6.0                    # water_64's 12.4 A box takes the minimum image up to 6.2 A
PME = dict(kspace_electrostatics="pme", kspace_smearing=1.0, kspace_spacing=1.0,
           kspace_dispersion="pme", kspace_dispersion_smearing=1.0, kspace_dispersion_spacing=1.0)


def _water():
    from ase.io import read
    a = read(DATA / "water_64.xyz")
    a.positions += np.random.default_rng(0).normal(0, 0.02, a.positions.shape)
    return a


def _tilted(reps=(1, 1, 1), tilts=(-0.2, -0.2, 0.2), Q=np.eye(3)):
    """Copies of the 12.4 A box of waters, sheared by xy, xz, yz (per side, each water rigid) and
    turned by Q, some atoms in another cell than their molecule's."""
    a = _water()
    R = a.positions.reshape(-1, 3, 3)
    R -= 12.4 * np.round((R - R[:, :1]) / 12.4)                    # whole, then repeated
    a.positions = R.reshape(-1, 3)
    a = a.repeat(reps)
    R, sides = a.positions.reshape(-1, 3, 3), np.diag(a.cell[:])
    cell = np.array([[1.0, 0.0, 0.0], [tilts[0], 1.0, 0.0], [tilts[1], tilts[2], 1.0]]) * sides
    R = ((R[:, 0] / sides @ cell)[:, None] + R - R[:, :1]).reshape(-1, 3)
    a.set_cell(cell @ Q.T)
    a.positions = (R + np.random.default_rng(1).integers(-1, 2, (len(a), 3)) @ cell) @ Q.T
    return a


TURN = np.linalg.qr(np.random.default_rng(5).normal(size=(3, 3)))[0]
TURN *= np.linalg.det(TURN)


def _molecule():
    from ase.io import read
    a = read(DATA / "ac.xyz", index=0)
    a.pbc = False
    a.cell = np.zeros((3, 3))
    return a


@functools.cache
def _params(model, precision, lr):
    from so3lr.flash.loader import load_params
    return load_params(model, precision=precision, lr_cutoff=lr)


def _cpu(atoms, model=None, lr=LR, charge=0.0, pme=False, kernels="jax"):
    from so3lr.flash.cpu import CpuSO3LR
    params, statics = _params(model, "float64", lr)
    box = np.asarray(atoms.cell[:]) if atoms.pbc.any() else None
    kw = dict(pme_electrostatics=(1.0, 1.0), pme_dispersion=(1.0, 1.0)) if pme else {}
    eng = CpuSO3LR(params, statics, atoms.get_atomic_numbers(), box, total_charge=charge, kernels=kernels, **kw)
    assert eng.kernels == kernels
    return eng


def _need_cpp():
    from so3lr.flash import cpp
    why = cpp.problem()
    return pytest.mark.skipif(why is not None, reason=str(why))


NEED_CPP = _need_cpp()
CPU_ARCH = pytest.mark.cpu_arch
KERNELS = ["jax", pytest.param("cpp", marks=(NEED_CPP, CPU_ARCH))]


def _standard(atoms, model=None, lr=LR, charge=0.0, pme=False):
    """So3lrEngine's standard way (neighbour lists): (energy, forces), evaluated once per geometry
    and settings (a test's jax and cpp cases share it; the forces read-only)."""
    box = np.asarray(atoms.cell[:]) if atoms.pbc.any() else None
    return _standard_once(tuple(int(v) for v in atoms.get_atomic_numbers()), atoms.get_positions().tobytes(),
                          None if box is None else box.tobytes(), model, lr, charge, pme)


@functools.cache
def _standard_engine(z, periodic, model, lr, charge, pme):
    from so3lr import So3lrEngine
    return So3lrEngine(np.asarray(z), model=model, charge=charge, precision="float64",
                       lr_cutoff=lr, engine="standard", **(PME if pme else {}))


@functools.cache
def _standard_once(z, R, box, model, lr, charge, pme):
    eng = _standard_engine(z, box is not None, model, lr, charge, pme)
    e, f = eng(np.frombuffer(R, np.float64).reshape(-1, 3).copy(),
               None if box is None else np.frombuffer(box, np.float64).reshape(3, 3).copy())
    f = np.array(f, np.float64)
    f.flags.writeable = False
    return float(e), f


def _close(atoms, cpu, ref, f_tol=1e-8):
    """Energy per atom to 1e-10 eV, forces to f_tol of the largest."""
    e, f = cpu
    e_ref, f_ref = ref
    assert abs(e - e_ref) / len(atoms) < 1e-10, (e, e_ref)
    assert np.abs(f - f_ref).max() <= f_tol * np.abs(f_ref).max(), (np.abs(f - f_ref).max(), np.abs(f_ref).max())


# so3lr-tauri-s has so3lr-tauri-m's kernel build but two layers: on the C++ kernels only
# (run on x86_64; ARM64/macOS cover the 3 distinct C++ kernel widths via cpu_arch).
@pytest.mark.parametrize("model,kernels", [(m, "jax") for m in (None, "so3lr-tauri-l-2606", "so3lr")]
                         + [pytest.param(m, "cpp", marks=(NEED_CPP, CPU_ARCH))
                            for m in (None, "so3lr-tauri-l-2606", "so3lr")]
                         + [pytest.param("so3lr-tauri-s-2606", "cpp", marks=NEED_CPP)])
def test_cpu_engine_matches_neighbour_lists(model, kernels):
    """Periodic water, real-space long range: so3lr's energy and forces (float64)."""
    atoms = _water()
    eng = _cpu(atoms, model, kernels=kernels)
    _close(atoms, eng.energy_forces(atoms.get_positions()), _standard(atoms, model))


@pytest.mark.parametrize("kernels", KERNELS)
def test_cpu_engine_with_pme(kernels):
    """PME electrostatics and dispersion: the real-space parts on the rows, the meshes'."""
    atoms = _water()
    _close(atoms, _cpu(atoms, pme=True, kernels=kernels).energy_forces(atoms.get_positions()), _standard(atoms, pme=True))


@pytest.mark.parametrize("shape,kernels", [
    ("left-handed", "jax"), ("P3M", "jax"),
    *(pytest.param(s, "cpp", marks=(NEED_CPP, CPU_ARCH)) for s in ("left-handed", "cells", "P3M"))])
def test_cpu_engine_in_boxes_of_other_shapes(shape, kernels):
    """Tilted boxes, as given, turned, or their vectors in a left-handed order, small ones and ones
    with cells of the pair search in them: the exact images' energy and forces."""
    from so3lr.flash.cpu import CpuSO3LR
    atoms = {"left-handed": lambda: _tilted(),
             "cells": lambda: _tilted((3, 2, 2), (-0.4, 0.45, -0.35), TURN),
             "P3M": lambda: _tilted((2, 1, 1), (0.3, 0.2, -0.35), TURN)}[shape]()
    lr, kw, kspace = 5.5, {}, {}
    if shape == "left-handed":
        atoms.set_cell(np.asarray(atoms.cell[:])[[1, 0, 2]])
    if shape == "P3M":
        kw = dict(pme_electrostatics=(1.0, 0.8), pme_bspline=True)
        kspace = dict(kspace_electrostatics="p3m", kspace_smearing=1.0, kspace_spacing=0.8)
    from so3lr import So3lrEngine
    R, box = atoms.get_positions(), np.asarray(atoms.cell[:])
    params, statics = _params("so3lr-tauri-s-2606", "float64", lr)
    eng = CpuSO3LR(params, statics, atoms.numbers, box, positions=R, kernels=kernels, **kw)
    ref = So3lrEngine(atoms.numbers, model="so3lr-tauri-s-2606", precision="float64", lr_cutoff=lr, engine="standard",
                      **kspace)
    _close(atoms, eng.energy_forces(R), ref(R, box), f_tol=2e-8)       # (closer contacts than _water's)


@NEED_CPP
@CPU_ARCH
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_cpu_engine_same_crystal_by_other_lattice_vectors(precision, monkeypatch):
    """An orthorhombic box described by a, b + a, c + a + b, its tilts not reduced (six numbers):
    energy, forces and dE/d(strain) per axis are the box's."""
    from so3lr.flash import cell
    from so3lr.flash.cpu import CpuSO3LR
    atoms = _tilted((2, 2, 2), (0.0, 0.0, 0.0))
    R, box = atoms.get_positions(), np.asarray(atoms.cell[:])
    params, statics = _params("so3lr-tauri-s-2606", precision, 5.5)
    ref = CpuSO3LR(params, statics, atoms.numbers, box, positions=R, kernels="cpp")
    monkeypatch.setattr(cell, "reduced", lambda H: np.array(H))
    eng = CpuSO3LR(params, statics, atoms.numbers, np.array([[1, 0, 0], [1, 1, 0], [1, 1, 1]]) @ box, positions=R,
                   kernels="cpp")
    assert ref.box.size == 3 and eng.box.size == 6
    exact = precision == "float64"
    for a, b, tol in zip(eng.energy_forces_strain(R), ref.energy_forces_strain(R),
                         (1e-12, 1e-9, 1e-9) if exact else (1e-6, 1e-4, 3e-4)):
        assert np.abs(a - b).max() <= tol * np.abs(b).max(), (np.abs(a - b).max(), np.abs(b).max())


@NEED_CPP
@CPU_ARCH
@pytest.mark.parametrize("sides,cut", [((9.5, 11.0, 10.0), 4.5), ((30.0, 13.0, 21.0), 4.5), ((34.0, 36.0, 31.0), 4.5)])
def test_cpu_engine_rows_in_a_tilted_box(sides, cut):
    """rows.cc's partners in a tilted box, by the minimum image and over its cells, are those whose
    nearest image is within the cutoff."""
    from so3lr.flash import cpp
    _, lib = cpp.load((128, 4, 24, 32))
    rng = np.random.default_rng(2)
    n = int(0.03 * np.prod(sides))
    for tilts in ((0.35, -0.3, 0.25), (-0.5, 0.5, 0.5), (0.0, 0.0, 0.2)):
        numbers = np.array([*sides, tilts[0] * sides[0], tilts[1] * sides[0], tilts[2] * sides[1]])
        H = np.array([[sides[0], 0, 0], [numbers[3], sides[1], 0], [numbers[4], numbers[5], sides[2]]])
        if 1.0 / np.linalg.norm(np.linalg.inv(H), axis=0).max() < 2 * cut:
            continue
        R = np.ascontiguousarray(rng.uniform(-1.0, 2.0, (n, 3)) @ H)
        d = np.linalg.solve(H.T, (R[None] - R[:, None]).reshape(-1, 3).T).T
        d = (d - np.round(d)).reshape(n, n, 3) @ H
        r = np.min([np.linalg.norm(d + s @ H, axis=-1) for s in np.array(list(np.ndindex(3, 3, 3))) - 1], axis=0)
        np.fill_diagonal(r, np.inf)
        want, K = r < cut, 64
        nbr, cnt, rev = np.empty((n, K), np.int32), np.empty(n, np.int32), np.empty((n, K), np.int32)
        most = lib.so3lr_rows(R.ctypes.data, n, numbers.ctypes.data, cut, K, 2, nbr.ctypes.data, cnt.ctypes.data,
                              rev.ctypes.data, None)
        assert most == want.sum(1).max() <= K
        np.testing.assert_array_equal(cnt, want.sum(1))
        for i in range(n):
            np.testing.assert_array_equal(nbr[i, :cnt[i]], np.flatnonzero(want[i]))
            assert (nbr[nbr[i, :cnt[i]], rev[i, :cnt[i]] % K] == i).all()


@pytest.mark.parametrize("kernels", KERNELS)
@pytest.mark.parametrize("pme", [False, True, "tilted"])
def test_cpu_engine_strain_follows_the_energy(pme, kernels):
    """dE/d(strain) per axis (positions and box scaled together) against finite differences
    of the engine's energy. With the C++ kernels energy_forces runs its own compiled call, which
    does not differentiate by the strain (the PME meshes skip their virial sums): the same energy
    and forces as energy_forces_strain's call, on the engine's box and on a strained one, and the jnp
    path's. In a tilted box (PME) the axes are its standard form's, here the box as given."""
    atoms = _tilted() if pme == "tilted" else _water()
    eng = _cpu(atoms, lr=5.5 if pme == "tilted" else LR, pme=bool(pme), kernels=kernels)
    assert eng.box.size == (6 if pme == "tilted" else 3) and eng.rotation() is None
    R, box = atoms.get_positions(), np.asarray(atoms.cell[:])
    _, _, strain = eng.energy_forces_strain(R)
    h = 1e-5
    for a in range(3):
        s = np.ones(3)
        s[a] += h
        ep = eng.energy_forces(R * s, box * s)[0]
        s[a] -= 2 * h
        em = eng.energy_forces(R * s, box * s)[0]
        assert abs(strain[a] - (ep - em) / (2 * h)) < 1e-5 * max(1.0, abs(strain[a])), (a, strain[a], (ep - em) / (2 * h))
    if kernels == "cpp":
        for s in (np.ones(3), np.array([1.01, 0.99, 1.02])):
            e0, f0, st = eng.energy_forces_strain(R * s, box * s)
            e1, f1 = eng.energy_forces(R * s, box * s)
            assert abs(e1 - e0) <= 1e-13 * abs(e0), (e1, e0)
            assert np.abs(f1 - f0).max() <= 1e-13 * np.abs(f0).max()
            assert np.abs(st).max() > 0
        e1, f1, st1 = _cpu(atoms, lr=eng.rc_lr, pme=bool(pme)).energy_forces_strain(R * s, box * s)
        assert abs(e1 - e0) <= 1e-12 * abs(e0)
        assert np.abs(f1 - f0).max() <= 1e-10 * np.abs(f0).max() and np.abs(st1 - st).max() <= 1e-10 * np.abs(st).max()
        K = eng.K["sr"]
        assert (K, True, eng.meshes) in eng._calls and (K, False, eng.meshes) in eng._calls     # each compiled apart


@pytest.mark.parametrize("kernels", KERNELS)
def test_cpu_engine_mixed_elements_and_charge(kernels):
    """Five elements and a charge of -1: the layer-0 element-pair tables, the charge embedding
    and equilibration."""
    atoms = _water()[:24].copy()
    z = atoms.get_atomic_numbers()
    o, h = np.flatnonzero(z == 8), np.flatnonzero(z == 1)
    z[o[:2]] = 16
    z[o[2:4]] = 7
    z[h[:3]] = 9
    atoms.set_atomic_numbers(z)
    _close(atoms, _cpu(atoms, charge=-1.0, kernels=kernels).energy_forces(atoms.get_positions()), _standard(atoms, charge=-1.0))


@pytest.mark.parametrize("kernels", KERNELS)
@pytest.mark.parametrize("lr", [12.0, 1000.0])
def test_cpu_engine_in_free_space(lr, kernels):
    """A molecule with no box, at the 12 A cutoff and at 1000 A (every pair; the electrostatics
    past the table in closed form)."""
    atoms = _molecule()
    _close(atoms, _cpu(atoms, lr=lr, kernels=kernels).energy_forces(atoms.get_positions()), _standard(atoms, lr=lr))


@pytest.mark.parametrize("kernels", KERNELS)
def test_cpu_engine_at_the_descriptor_floor(kernels):
    """Hydrogens pushed into contact with oxygens: the radial filters see the floor's distance."""
    atoms = _water()
    R = atoms.get_positions()
    z = atoms.get_atomic_numbers()
    o, h = np.flatnonzero(z == 8), np.flatnonzero(z == 1)
    for i, j in zip(h[::17][:4], o[5::17][:4]):
        v = R[i] - R[j]
        R[i] = R[j] + 0.55 * v / np.linalg.norm(v)
    atoms.set_positions(R)
    _close(atoms, _cpu(atoms, kernels=kernels).energy_forces(R), _standard(atoms))


@pytest.mark.parametrize("kernels,scale,attn_mode", [
    ("jax", 0.9, None),
    pytest.param("cpp", 0.9, "gather", marks=(NEED_CPP, CPU_ARCH)),
    pytest.param("cpp", 3.0, "gather", marks=(NEED_CPP, CPU_ARCH)),
    pytest.param("cpp", 3.0, "hybrid", marks=(NEED_CPP, CPU_ARCH)),
])
def test_cpu_engine_rows_widen(kernels, scale, attn_mode, monkeypatch):
    """Rows sized at one density, then evaluated at higher density (10% compression or a
    sparse-to-dense jump where most >> K under gather and hybrid attention): rows widen cleanly
    and match so3lr's standard reference."""
    if attn_mode is not None:
        monkeypatch.setenv("SO3LR_CPU_ATTN", attn_mode)
        if attn_mode == "hybrid":
            monkeypatch.setenv("SO3LR_ATTN_RANGES", "4")
    atoms = _water()
    R0, box0 = atoms.get_positions(), np.asarray(atoms.cell[:])
    if scale > 1.0:
        init = atoms.copy()
        init.set_cell(box0 * scale)
        init.set_positions(R0 * scale)
        eng = _cpu(init, lr=5.5, kernels=kernels)
        eng.energy_forces(init.get_positions())
        builds, K = eng.builds, dict(eng.K)
        assert (K["sr"] or 0) <= 8
        R, box, dense = R0, box0, atoms
    else:
        eng = _cpu(atoms, lr=5.5, kernels=kernels)
        eng.energy_forces(R0)
        builds, K = eng.builds, dict(eng.K)
        R, box = R0 * scale, box0 * scale
        dense = atoms.copy()
        dense.set_cell(box)
        dense.set_positions(R)
    e, f = eng.energy_forces(R, box)
    assert eng.builds > builds and any((eng.K[w] or 0) > (K[w] or 0) for w in ("sr", "lr"))
    if kernels == "cpp":
        assert all(k[0] == eng.K["sr"] for k in eng._calls)     # old-K compiled programs dropped on widen
    _close(dense, (e, f), _standard(dense, lr=5.5))


@pytest.mark.parametrize("kernels", [pytest.param("cpp", marks=NEED_CPP)])
def test_cpu_engine_atoms_in_spatial_order(kernels):
    """Atoms shuffled, the engine keeping them in its own order: the same energy, forces (in the
    caller's order) and strain as without the reordering (float64, to rounding)."""
    from so3lr.flash.cpu import CpuSO3LR
    atoms = _water()
    order = np.random.default_rng(3).permutation(len(atoms))
    atoms = atoms[order]
    params, statics = _params(None, "float64", LR)
    box, z, R = np.asarray(atoms.cell[:]), atoms.get_atomic_numbers(), atoms.get_positions()
    plain = CpuSO3LR(params, statics, z, box, kernels=kernels)
    sorted_ = CpuSO3LR(params, statics, z, box, kernels=kernels, positions=R)
    assert sorted_.perm is not None and (sorted_.perm != np.arange(len(atoms))).any()
    e0, f0, s0 = plain.energy_forces_strain(R)
    e1, f1, s1 = sorted_.energy_forces_strain(R)
    assert abs(e1 - e0) / len(atoms) < 1e-12
    assert np.abs(f1 - f0).max() < 1e-10 * np.abs(f0).max()
    assert np.abs(s1 - s0).max() < 1e-10 * np.abs(s0).max()


def _boxed_cluster(nmol, side=None):
    """The nmol waters nearest the middle of water_1536, in free space or a cubic box of side."""
    from ase.io import read
    w = read(DATA / "water_1536.xyz")
    R = w.get_positions().reshape(-1, 3, 3)
    keep = sorted(np.argsort(((R[:, 0] - R[:, 0].mean(0)) ** 2).sum(-1))[:nmol])
    a = w[[3 * m + k for m in keep for k in range(3)]]
    if side is None:
        a.pbc = False
        a.cell = np.zeros((3, 3))
    else:
        a.positions += side / 2 - a.positions.mean(0)
        a.cell = np.eye(3) * side
    return a


@NEED_CPP
@CPU_ARCH
@pytest.mark.parametrize("case", ["cells", "mixed", "sparse", "free", "tilted cells", "tilted mixed"])
def test_cpu_engine_cpp_long_range_cell_grid(case):
    """The C++ long range finds its own pairs on a cell grid (cells half the cutoff wide, each
    pair once by the half shell; a box side under 2.5 cutoffs by the minimum image; few atoms in
    a large box: wider cells): on each kind of geometry its energy and its gradients (positions,
    strain, charges, alpha and C6 ratios) are the jnp long range's on the k-d tree's rows."""
    import jax
    import jax.numpy as jnp
    from ase.io import read
    from so3lr.flash.cell import numbers_of
    from so3lr.flash.cpu import CpuSO3LR
    from so3lr.flash.engine import strained_numbers
    atoms, lr = {"cells": (read(DATA / "water_64.xyz"), 4.0),
                 "tilted cells": (_tilted((2, 2, 2)), 5.0),
                 "tilted mixed": (_tilted((1, 1, 2), (-0.3, 0.3, 0.1)), 5.5),
                 "mixed": (read(DATA / "water_64.xyz").repeat((1, 1, 2)), 6.0),
                 "sparse": (_boxed_cluster(100, 150.0), 10.0),
                 "free": (_boxed_cluster(100), 12.0)}[case]
    rng = np.random.default_rng(1)
    n = len(atoms)
    R = atoms.get_positions() + rng.normal(0, 0.02, (n, 3))
    periodic = case != "free"
    if periodic:                       # some atoms outside the box (MD does not wrap)
        R[::5] += rng.integers(-1, 2, (len(R[::5]), 3)) @ np.asarray(atoms.cell[:])
    params, statics = _params(None, "float64", lr)
    box = np.asarray(atoms.cell[:]) if periodic else None
    ej = CpuSO3LR(params, statics, atoms.get_atomic_numbers(), box, kernels="jax")
    ec = CpuSO3LR(params, statics, atoms.get_atomic_numbers(), box, kernels="cpp")
    L = None if box is None else np.array(numbers_of(box))
    _, rows = ej.rows(R, L)
    Lj = None if L is None else jnp.asarray(L)

    def e_jnp(R, eps, q, a0, c6):
        _, r, ok = ej._geometry(R * (1 + eps), *rows, None if Lj is None else strained_numbers(Lj, eps), ej.rc_lr)
        return ej._long_range(r, ok, rows[0], q, a0, c6)

    def e_cpp(R, eps, q, a0, c6):
        m = ec.m
        return ec._cpp_lr(R, eps, jnp.zeros(3) if Lj is None else Lj, q, m.alphas[ec.z - 1] * a0,
                          m.c6tab[ec.z - 1] * c6, ec._state["lr"])
    args = (jnp.asarray(R), jnp.zeros(3), jnp.asarray(rng.normal(0, 0.3, n)), jnp.asarray(rng.uniform(0.8, 1.2, n)),
            jnp.asarray(rng.uniform(0.8, 1.2, n)))
    ej_, gj = jax.jit(jax.value_and_grad(e_jnp, argnums=range(5)))(*args)
    ec_, gc = jax.jit(jax.value_and_grad(e_cpp, argnums=range(5)))(*args)
    assert abs(float(ec_) - float(ej_)) <= 1e-12 * abs(float(ej_)), (float(ec_), float(ej_))
    for name, a, b in zip(("R", "strain", "q", "alpha", "C6"), gc, gj):
        a, b = np.asarray(a), np.asarray(b)
        assert np.abs(a - b).max() <= 1e-11 * np.abs(b).max(), (name, np.abs(a - b).max(), np.abs(b).max())


@NEED_CPP
@CPU_ARCH
@pytest.mark.parametrize("case", ["periodic", "small", "free"])
def test_cpu_engine_cpp_attention_halo_schedule(case, monkeypatch):
    """The halo attention's schedule (rows.cc, sched.h) for any number of threads and ranges per
    thread: every pair once, from its lower atom, the partner's halo row (partner in another range)
    one of the computing range's, added up by the partner's range; each thread's run of ranges
    the gather path's run of chunks."""
    from ase.io import read
    from so3lr.flash import check, cpp, cpu
    atoms = {"periodic": lambda: read(DATA / "water_1536.xyz"), "small": _water,
             "free": lambda: _boxed_cluster(200)}[case]()
    _, lib = cpp.load((128, 4, 24, 32))
    rc = check.model_cutoff(None)
    Rd = np.ascontiguousarray(atoms.get_positions(), np.float64)
    n = len(atoms)
    box = np.concatenate([np.diag(atoms.cell[:]), np.zeros(3)]) if atoms.pbc.any() else None      # (no tilts)
    box_ptr = None if box is None else box.ctypes.data
    nbr1, cnt1 = np.empty((n, 1), np.int32), np.empty(n, np.int32)
    most = lib.so3lr_rows(Rd.ctypes.data, n, box_ptr, rc, 1, 1, nbr1.ctypes.data, cnt1.ctypes.data, None, None)
    K = int(np.ceil(max(most, 1) * cpu.ROW_HEADROOM / cpu.ROW_MULTIPLE) * cpu.ROW_MULTIPLE)
    nbr, cnt, rev = np.empty((n, K), np.int32), np.empty(n, np.int32), np.empty((n, K), np.int32)
    lib.so3lr_rows(Rd.ctypes.data, n, box_ptr, rc, K, 1, nbr.ctypes.data, cnt.ctypes.data, rev.ctypes.data, None)
    S = int(lib.so3lr_sched_size(n, K))
    rows = set()
    for threads, rpt in ((1, "1"), (1, ""), (3, ""), (8, "2"), (48, ""), (48, "3")):
        monkeypatch.setenv("SO3LR_ATTN_RPT", rpt)
        s = np.full(S, -7, np.int32)
        npairs = lib.so3lr_sched(Rd.ctypes.data, n, box_ptr, rc, nbr.ctypes.data, cnt.ctypes.data, rev.ctypes.data, K,
                                 threads, s.ctypes.data, S)
        assert npairs == int(((nbr > np.arange(n)[:, None]) & (np.arange(K)[None] < cnt[:, None])).sum())
        runs = min(threads, -(-n // 8))                   # whole chunks of 8 atoms a run (sched.h)
        assert s[0] == 0x53434832 and s[1] % runs == 0 and s[1] // s[5] == runs, s[:6]
        assert lib.so3lr_sched_check(s.ctypes.data, S, n, K, nbr.ctypes.data, cnt.ctypes.data,
                                     rev.ctypes.data) == 0, (threads, rpt)
        rows.add(int(s[2]))
    assert min(rows) == 0 and max(rows) > 0               # one range: no halo rows; more: some
    if case == "small":
        # Extreme threads (> TMAX) and large SO3LR_ATTN_RPT on tiny n clamp cleanly to 1 <= T <= n.
        ntiny, Kt = 5, 4
        Rt = np.ascontiguousarray(np.arange(ntiny * 3, dtype=np.float64).reshape(ntiny, 3) * 0.5)
        nb, cn, rv = np.empty((ntiny, Kt), np.int32), np.empty(ntiny, np.int32), np.empty((ntiny, Kt), np.int32)
        lib.so3lr_rows(Rt.ctypes.data, ntiny, None, 4.5, Kt, 1, nb.ctypes.data, cn.ctypes.data, rv.ctypes.data, None)
        St = int(lib.so3lr_sched_size(ntiny, Kt))
        monkeypatch.setenv("SO3LR_ATTN_RPT", "16")
        monkeypatch.delenv("SO3LR_ATTN_RANGES", raising=False)
        for t_hi in (1, 8, 2000):
            st = np.full(St, -7, np.int32)
            assert lib.so3lr_sched(Rt.ctypes.data, ntiny, None, 4.5, nb.ctypes.data, cn.ctypes.data, rv.ctypes.data,
                                   Kt, t_hi, st.ctypes.data, St) >= 0
            assert 1 <= int(st[1]) <= ntiny
            assert lib.so3lr_sched_check(st.ctypes.data, St, ntiny, Kt, nb.ctypes.data, cn.ctypes.data,
                                         rv.ctypes.data) == 0


@NEED_CPP
@CPU_ARCH
def test_cpu_engine_cpp_attention_paths_agree(monkeypatch):
    """The gather and hybrid attention kernels (including hybrid with multiple atom ranges per
    thread so pairs traverse halo rows) give identical energy, forces and strain to rounding."""
    atoms = _water()
    R = atoms.get_positions()
    out = {}
    for mode, ranges in (("gather", ""), ("hybrid", ""), ("hybrid", "5")):
        monkeypatch.setenv("SO3LR_CPU_ATTN", mode)
        monkeypatch.setenv("SO3LR_ATTN_RANGES", ranges)
        eng = _cpu(atoms, kernels="cpp")
        assert eng.hybrid == (mode == "hybrid")
        out[mode + ranges] = eng.energy_forces_strain(R)
    e0, f0, s0 = out["gather"]
    for mode in ("hybrid", "hybrid5"):
        e, f, s = out[mode]
        assert abs(e - e0) < 1e-12
        assert np.max(np.abs(f - f0)) < 1e-12
        assert np.max(np.abs(s - s0)) < 1e-12


@NEED_CPP
@CPU_ARCH
def test_cpu_engine_cpp_team_tuning(monkeypatch):
    """When two candidate teams are timed (_tune), the engine settles on one and keeps exact forces."""
    from so3lr.flash import cpu
    atoms = _water()
    R = atoms.get_positions()
    monkeypatch.setenv("SO3LR_CPU_ATOMS_PER_THREAD", "1")
    monkeypatch.setenv("SO3LR_CPU_SOCKETS", "auto")
    full = max(2, min(4, cpu._workers()))
    k = max(1, full // 2)
    monkeypatch.setattr(cpu, "team", lambda n: (full, full, k, False))
    eng = _cpu(atoms, kernels="cpp")
    assert eng._tuning is not None and eng._cands == [full, k]
    e0, f0 = eng.energy_forces(R)
    for _ in range(25):
        e1, f1 = eng.energy_forces(R)
        assert abs(e1 - e0) < 1e-12 and np.max(np.abs(f1 - f0)) < 1e-11
        if eng._tuning is None:
            break
    assert eng._tuning is None and eng.team in (full, k) and set(eng.team_times) == {full, k}


def test_cpu_engine_team_tuner_recovers_after_kind_switch(monkeypatch):
    """If the call kind switches mid-tuning (e.g. FIRE strain=False ends after switching to cands[1]
    and NPT strain=True starts), _tune restarts cleanly for the new kind and chooses a team."""
    from so3lr.flash import cpp, cpu
    monkeypatch.setattr(cpp, "release_memory", lambda: False)
    eng = object.__new__(cpu.CpuSO3LR)
    eng.n = 12000
    eng.workers = 128
    eng.team = 64
    eng._other = 128
    eng._cands = [64, 128]
    eng._tuning = {"calls": 0, "times": {}, "i": 0}
    eng.team_times = None
    eng.kernels = "jax"
    # Warm-up + 3 timed calls on strain=False switches team to trial cands[1]=128 with settle=True.
    for _ in range(cpu.TUNE_WARM + cpu.TUNE_CALLS):
        eng._tune(0.050, strain=False, clean=True)
    assert eng.team == 128 and eng._tuning is not None and eng._tuning.get("settle") is True
    # Now strain=True (NPT) takes over: make 128t clearly faster than 64t on NPT.
    for _ in range(20):
        if eng._tuning is None:
            break
        eng._tune(0.040 if eng.team == 128 else 0.060, strain=True, clean=True)
    assert eng._tuning is None and eng.team == 128 and set(eng.team_times) == {64, 128}


@NEED_CPP
@CPU_ARCH
def test_cpu_engine_cpp_kernel_server(monkeypatch):
    """The kernels on the library's own thread (serial.cc's server, SO3LR_CPU_SERIAL=server; the
    default for large systems on Linux) give the energy, forces and strain of the kernels called
    directly, PME's mesh included; auto takes the server from cpp.SERVER_ATOMS on Linux and stays
    off on non-Linux."""
    from so3lr.flash import cpp
    monkeypatch.delenv("SO3LR_CPU_SERIAL", raising=False)
    monkeypatch.setattr(cpp.sys, "platform", "linux")
    assert not cpp.use_server(cpp.SERVER_ATOMS - 1, 8) and cpp.use_server(cpp.SERVER_ATOMS, 8)
    assert not cpp.use_server(cpp.SERVER_ATOMS, 1)
    assert cpp.use_server(cpp.SUBSET_SERVER_ATOMS, 8, True) and not cpp.use_server(cpp.SUBSET_SERVER_ATOMS - 1, 8, True)
    monkeypatch.setattr(cpp.sys, "platform", "darwin")
    assert not cpp.use_server(cpp.SERVER_ATOMS, 8) and not cpp.use_server(cpp.SUBSET_SERVER_ATOMS, 8, True)
    monkeypatch.setenv("SO3LR_CPU_SERIAL", "server")
    assert cpp.use_server(cpp.SERVER_ATOMS, 8)
    atoms = _water()
    out = {}
    for mode in ("off", "server"):
        monkeypatch.setenv("SO3LR_CPU_SERIAL", mode)
        eng = _cpu(atoms, pme=True, kernels="cpp")
        assert eng.server == (mode == "server" and eng.workers > 1)
        out[mode] = eng.energy_forces_strain(atoms.get_positions()) + eng.energy_forces(atoms.get_positions())
    (e0, f0, s0, e0b, f0b), (e1, f1, s1, e1b, f1b) = out["off"], out["server"]
    for a, b in ((e0, e1), (e0b, e1b)):
        assert abs(b - a) / len(atoms) < 1e-12, (a, b)
    for a, b in ((f0, f1), (s0, s1), (f0b, f1b)):
        assert np.abs(b - a).max() <= 1e-11 * np.abs(a).max()


@NEED_CPP
@pytest.mark.parametrize("pme", [False, pytest.param(True, marks=CPU_ARCH)])
def test_so3lr_engine_on_the_cpu_engine(pme):
    """So3lrEngine(engine="cpu") gives the standard way's energy and forces, and keeps its CPU
    engine across calls in the same box (mixed precision: to float32 rounding)."""
    from so3lr import So3lrEngine
    atoms = _water()
    kw = dict(lr_cutoff=LR, **(PME if pme else {}))
    cpu = So3lrEngine(atoms.get_atomic_numbers(), engine="cpu", **kw)
    std = So3lrEngine(atoms.get_atomic_numbers(), engine="standard", **kw)
    box = np.asarray(atoms.cell[:])
    for shift in (0.0, 0.01):
        R = atoms.get_positions() + shift
        e, f = cpu(R, box)
        e_ref, f_ref = std(R, box)
        assert cpu.backend == "cpu"
        assert abs(e - e_ref) / len(atoms) < 1e-6 and np.abs(f - f_ref).max() < 5e-3
    # short-range rows sized once, no rebuild
    inner = cpu._flash.engine.cpu           # SinglePoints' CpuEngine's CpuSO3LR
    assert inner.builds == 1


@NEED_CPP
def test_so3lr_engine_cpu_box_changes():
    """So3lrEngine(engine="cpu") caches compiled programs by PME mesh: crossing to a new mesh
    reuses the same CpuSO3LR (tables, weights, K and team intact), and returning to an earlier
    mesh does zero new compiles; each call matches a fresh engine."""
    from so3lr import So3lrEngine
    from so3lr.flash.engine import pme_mesh_shape
    atoms = _water()
    z, R0, box0 = atoms.get_atomic_numbers(), atoms.get_positions(), np.asarray(atoms.cell[:])
    kw = dict(lr_cutoff=LR, precision="float64", **PME)
    meshes = {s: pme_mesh_shape(np.diag(box0) * s, PME["kspace_spacing"]) for s in (1.0, 1.002, 1.4)}
    assert meshes[1.0] == meshes[1.002] and meshes[1.4] != meshes[1.0]
    eng = So3lrEngine(z, engine="cpu", **kw)
    built = []
    ref1 = So3lrEngine(z, engine="cpu", **kw)(R0, box0)
    for s in (1.0, 1.002, 1.4, 1.0):
        e, f = eng(R0 * s, box0 * s)
        built.append(eng._flash.engine.cpu)
        e_ref, f_ref = ref1 if s == 1.0 else So3lrEngine(z, engine="cpu", **kw)(R0 * s, box0 * s)
        assert abs(e - e_ref) <= 1e-10 * abs(e_ref), (s, e, e_ref)
        assert np.abs(f - f_ref).max() <= 1e-10 * np.abs(f_ref).max(), s
    assert built[0] is built[1] is built[2] is built[3]
    assert eng._flash.engine.builds == 2 and len(built[0]._calls) == 2


def test_so3lr_engine_cpu_refuses_ewald():
    from so3lr import So3lrEngine
    atoms = _water()
    eng = So3lrEngine(atoms.get_atomic_numbers(), engine="cpu", lr_cutoff=LR, kspace_electrostatics="ewald")
    with pytest.raises(ValueError, match="CPU engine cannot run"):
        eng(atoms.get_positions(), np.asarray(atoms.cell[:]))


@NEED_CPP
@CPU_ARCH
def test_cpu_engine_cpp_cutoff_weight_inside_the_cutoff():
    """Pairs just inside the short-range cutoff keep a positive cutoff weight in float32 (the
    kernels take a zero weight for an absent pair, without gradient): the expanded polynomial
    cancels there, to zero or below without fused multiply-adds (-mno-avx, 1e-3 eV/A of force lost
    on ala4) and closer in with them; and float32 forces of such pairs follow float64's."""
    import jax.numpy as jnp
    from so3lr.flash.cpu import CpuSO3LR
    # isolated O-H pairs (100 A apart: no other partners), distances from 0.03 A to 1e-4 A inside
    rc = float(_params(None, "float32", 12.0)[1]["cutoff"])
    gaps = np.geomspace(0.03, 1e-4, 40)
    R = np.zeros((2 * len(gaps), 3))
    R[0::2, 0] = 100.0 * np.arange(len(gaps))
    R[1::2] = R[0::2]
    R[1::2, 0] += rc - gaps
    z = np.tile([8, 1], len(gaps))
    out = {}
    for prec in ("float32", "float64"):
        params, statics = _params(None, prec, 12.0)
        eng = CpuSO3LR(params, statics, z, None, kernels="cpp")
        sr, _ = eng.rows(R, None)
        geo = eng._cpp_geol0(jnp.asarray(R), jnp.zeros(3), sr[0], sr[4], sr[2],
                             (eng._state["geol0"], eng._state["common"]))
        ce, rr = np.asarray(geo[0]), np.asarray(geo[-3])
        inside = (rr > 0) & (rr < rc)
        assert inside.sum() == 2 * len(gaps)                  # both slots of every pair
        assert (ce[inside] > 0).all(), (prec, rr[inside][ce[inside] <= 0])
        out[prec] = eng.energy_forces(R)[1]
    f32, f64 = out["float32"], out["float64"]          # (3e-4 eV/A here, with or without FMA)
    assert np.abs(f32 - f64).max() <= 1e-3, np.abs(f32 - f64).max()


@CPU_ARCH
def test_cpu_engine_process_setup(tmp_path):
    """Imported before JAX starts its CPU client, so3lr.flash.cpu caps glibc's malloc arenas at
    one (each call's scratch then stays in the main arena, not mmapped and munmapped every
    call), as does So3lrEngine(engine="cpu") in a script's usual order; later it is too late,
    and says so (None where malloc is not glibc's). $SO3LR_CPU_COMPILE_CACHE turns on JAX's
    persistent compilation cache in a directory per CPU model and JAX version (and every compile
    cached); without it, or where the process has its own cache directory, JAX's settings are left
    alone. Three processes: so3lr.flash.cpu imported first with the cache asked for (early),
    So3lrEngine without it (engine), and JAX started first with a cache directory of its own
    (late)."""
    import os
    import subprocess
    import sys
    code = ("import sys, jax\n"
            "jax.config.update('jax_enable_x64', True)\n"
            "if sys.argv[1] == 'late':\n    jax.numpy.zeros(1).block_until_ready()\n"
            "if sys.argv[1] == 'engine':\n    from so3lr import So3lrEngine\n"
            "    from jax._src import xla_bridge\n"
            "    assert not xla_bridge.backends_are_initialized(), 'importing So3lrEngine started JAX'\n"
            "    So3lrEngine([8, 1, 1], engine='cpu')\n"
            "else:\n    import so3lr.flash.cpu\n"
            "from so3lr.flash.cpp import single_arena\n"
            "print(single_arena(), jax.config.jax_compilation_cache_dir,\n"
            "      jax.config.jax_persistent_cache_min_compile_time_secs)\n")
    unset = ("MALLOC_ARENA_MAX", "GLIBC_TUNABLES", "SO3LR_CPU_KEEP_MEMORY", "SO3LR_CPU_COMPILE_CACHE",
             "JAX_COMPILATION_CACHE", "JAX_PERSISTENT_CACHE")
    base = {k: v for k, v in os.environ.items() if not k.startswith(unset)}
    base["JAX_PLATFORMS"] = "cpu"
    runs = {"early": {"SO3LR_CPU_COMPILE_CACHE": str(tmp_path)}, "engine": {},
            "late": {"SO3LR_CPU_COMPILE_CACHE": str(tmp_path), "JAX_COMPILATION_CACHE_DIR": str(tmp_path / "mine")}}
    out = {}
    for when, extra in runs.items():
        run = subprocess.run([sys.executable, "-c", code, when], capture_output=True, text=True, env={**base, **extra})
        assert run.returncode == 0, run.stderr[-2000:]
        out[when] = run.stdout.split()[-3:]
    arena = {when: o[0] for when, o in out.items()}
    if sys.platform.startswith("linux"):
        assert arena == {"early": "True", "engine": "True", "late": "False"}
    else:
        assert arena == {"early": "None", "engine": "None", "late": "None"}
    assert os.path.dirname(out["early"][1]) == str(tmp_path) and float(out["early"][2]) == 0.0    # asked for
    assert out["engine"][1] == "None"                                                               # not asked for
    assert out["late"][1] == str(tmp_path / "mine")                                                 # the process's own


def test_cpu_engine_team_rule(monkeypatch):
    """The kernels' teams (cpu.team): the atoms' cap, one socket (the larger) or all with the
    other timed after a few calls, the overrides, and a user's thread count below the cores
    taken as shared CPUs (no socket choice, not pinned unless SO3LR_CPU_PIN=compact)."""
    from so3lr.flash import cpu
    for k in ("SO3LR_CPU_THREADS", "SO3LR_CPU_ATOMS_PER_THREAD", "SO3LR_CPU_SOCKETS", "SO3LR_CPU_PIN"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(cpu, "_sockets", lambda: [64, 64])
    monkeypatch.setattr(cpu, "_workers", lambda n=0: 128)
    small, large = 1536, cpu.TWO_SOCKET_ATOMS * 128
    assert cpu.team(42) == (3, 3, None, True)
    assert cpu.team(small) == (96, 64, 96, True)                 # starts on one socket, times all
    assert cpu.team(large) == (128, 128, 64, True)
    assert cpu.team(cpu.TUNE_ATOMS + 1) == (128, 128, None, True)
    monkeypatch.setattr(cpu, "_sockets", lambda: [46, 21])
    monkeypatch.setattr(cpu, "_workers", lambda n=0: 67)
    assert cpu.team(small) == (67, 46, 67, True)
    monkeypatch.setattr(cpu, "_sockets", lambda: [30, 30])             # sockets under COMPACT_MIN cores: no choice
    monkeypatch.setattr(cpu, "_workers", lambda n=0: 60)
    assert cpu.team(small) == (60, 60, None, True)
    monkeypatch.setattr(cpu, "_sockets", lambda: [64])
    monkeypatch.setattr(cpu, "_workers", lambda n=0: 64)
    assert cpu.team(small) == (64, 64, None, True)
    monkeypatch.setattr(cpu, "_sockets", lambda: [64, 64])
    monkeypatch.setattr(cpu, "_workers", lambda n=0: 128)
    for mode, want in (("1", (64, 64, None, True)), ("all", (96, 96, None, True)), ("rule", (96, 64, None, True))):
        monkeypatch.setenv("SO3LR_CPU_SOCKETS", mode)
        assert cpu.team(small) == want, mode
    monkeypatch.setenv("SO3LR_CPU_SOCKETS", "two")
    with pytest.raises(ValueError):
        cpu.team(small)
    monkeypatch.delenv("SO3LR_CPU_SOCKETS")
    monkeypatch.setenv("SO3LR_CPU_ATOMS_PER_THREAD", "48")
    assert cpu.team(small) == (32, 32, None, True)
    monkeypatch.delenv("SO3LR_CPU_ATOMS_PER_THREAD")
    monkeypatch.setenv("SO3LR_CPU_THREADS", "32")
    monkeypatch.setattr(cpu, "_workers", lambda n=0: 32)
    assert cpu.team(large) == (32, 32, None, False)
    monkeypatch.setenv("SO3LR_CPU_PIN", "compact")
    assert cpu.team(large) == (32, 32, None, True)
    monkeypatch.delenv("SO3LR_CPU_THREADS")
    monkeypatch.setattr(cpu, "_workers", lambda n=0: 128)
    monkeypatch.setenv("SO3LR_CPU_PIN", "0")
    assert cpu.team(large)[3] is False


@NEED_CPP
@CPU_ARCH
@pytest.mark.parametrize("serial", ["off", "server"])
def test_cpu_engine_run_time_team(serial, monkeypatch):
    """Calls on a run-time team (serial.cc's: the kernels traced with more threads) give an
    engine traced with that team's energy, forces and strain, forces only and with the strain,
    and after the team goes down and up again; the halo attention too. To rounding: in float64
    the same engine's calls already differ in the last bits from call to call, before this test's
    run-time teams too (water_64 with PME: forces up to ~5e-15 eV/A, strain ~1e-13 eV apart),
    the float32 model's 1.5k water not (the same bits on 96, 48 and 24 threads)."""
    import os
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if cores < 2:
        pytest.skip("one CPU")
    atoms = _water()
    R = atoms.get_positions()
    monkeypatch.setenv("SO3LR_CPU_SERIAL", serial)
    monkeypatch.setenv("SO3LR_CPU_ATOMS_PER_THREAD", "1")
    monkeypatch.setenv("SO3LR_CPU_SOCKETS", "all")
    b_k_cache = {}
    for attn in ("auto", "hybrid"):
        monkeypatch.setenv("SO3LR_CPU_ATTN", attn)
        monkeypatch.delenv("SO3LR_CPU_THREADS", raising=False)
        eng = _cpu(atoms, pme=True, kernels="cpp")
        full, k = eng.workers, max(1, eng.workers // 2)
        a_full = eng.energy_forces_strain(R) + eng.energy_forces(R)
        n0 = eng._lib.so3lr_team_calls()
        eng._set_team(k)
        a_k = eng.energy_forces_strain(R) + eng.energy_forces(R)
        n1 = eng._lib.so3lr_team_calls()
        eng._set_team(full)
        a_back = eng.energy_forces_strain(R) + eng.energy_forces(R)
        assert n1 > n0 + 10 and eng._lib.so3lr_team_calls() == n1, (n0, n1)      # the kernels ran on k
        if k not in b_k_cache:
            monkeypatch.setenv("SO3LR_CPU_THREADS", str(k))
            ref = _cpu(atoms, pme=True, kernels="cpp")
            assert ref.workers == k
            b_k_cache[k] = ref.energy_forces_strain(R) + ref.energy_forces(R)
        b_k = b_k_cache[k]
        for x, y in ((a_k, b_k), (a_back, a_full)):
            (e1, f1, s1, e1b, f1b), (e2, f2, s2, e2b, f2b) = x, y
            for a, b in ((e1, e2), (e1b, e2b)):
                assert abs(a - b) / len(atoms) < 1e-12, (attn, full, k, a, b)
            for a, b in ((f1, f2), (f1b, f2b), (s1, s2)):
                assert np.abs(a - b).max() <= 1e-11 * np.abs(b).max(), (attn, full, k)


def test_cpu_engine_f32_table_intervals(monkeypatch):
    """Float32 CpuSO3LR uses 512/2048 Hermite intervals by default (overridable via env), while
    float64 keeps FlashSO3LR's 4096/16384."""
    from so3lr.flash import cpu, engine as E
    atoms = _water()
    box = np.asarray(atoms.cell[:])
    p32, s32 = _params(None, "float32", LR)
    e32 = cpu.CpuSO3LR(p32, s32, atoms.get_atomic_numbers(), box, kernels="jax")
    assert e32.m.tables[0][0].shape[0] == cpu.TABLE_INTERVALS_F32 + 1
    assert e32.m.phi_v.shape[0] == cpu.PAIR_INTERVALS_F32 + 1
    monkeypatch.setenv("SO3LR_CPU_TABLE_INTERVALS", "256")
    monkeypatch.setenv("SO3LR_CPU_PAIR_INTERVALS", "1024")
    e32_ov = cpu.CpuSO3LR(p32, s32, atoms.get_atomic_numbers(), box, kernels="jax")
    assert e32_ov.m.tables[0][0].shape[0] == 257
    assert e32_ov.m.phi_v.shape[0] == 1025
    monkeypatch.delenv("SO3LR_CPU_TABLE_INTERVALS")
    monkeypatch.delenv("SO3LR_CPU_PAIR_INTERVALS")
    p64, s64 = _params(None, "float64", LR)
    e64 = cpu.CpuSO3LR(p64, s64, atoms.get_atomic_numbers(), box, kernels="jax")
    assert e64.m.tables[0][0].shape[0] == E.TABLE_INTERVALS + 1
    assert e64.m.phi_v.shape[0] == E.PAIR_INTERVALS + 1


@NEED_CPP
@CPU_ARCH
@pytest.mark.parametrize("model,mode,attn", [
    (None, "pme", "gather"),
    (None, "pme", "hybrid"),
    ("so3lr-tauri-l-2606", "real", "gather"),
    ("so3lr", "real", "gather"),
    (None, "free", "gather"),
])
def test_cpu_engine_float32_matches_float64(model, mode, attn, monkeypatch):
    """Float32 C++ engine (512/2048 Hermite tables, gather and hybrid attention, PME and free
    space, T-M, T-L and legacy so3lr) matches the float64 neighbour-list reference within float32
    rounding."""
    from so3lr.flash.cpu import CpuSO3LR
    monkeypatch.setenv("SO3LR_CPU_ATTN", attn)
    if attn == "hybrid":
        monkeypatch.setenv("SO3LR_ATTN_RANGES", "5")
    atoms = _molecule() if mode == "free" else _water()
    lr = 1000.0 if mode == "free" else LR
    pme = mode == "pme"
    params, statics = _params(model, "float32", lr)
    box = np.asarray(atoms.cell[:]) if atoms.pbc.any() else None
    kw = dict(pme_electrostatics=(1.0, 1.0), pme_dispersion=(1.0, 1.0)) if pme else {}
    eng = CpuSO3LR(params, statics, atoms.get_atomic_numbers(), box, kernels="cpp", **kw)
    e, f = eng.energy_forces(atoms.get_positions())
    e_ref, f_ref = _standard(atoms, model=model, lr=lr, pme=pme)
    assert abs(e - e_ref) / len(atoms) < 2e-5, (model, mode, attn, abs(e - e_ref) / len(atoms))
    assert np.abs(f - f_ref).max() < 5e-3, (model, mode, attn, float(np.abs(f - f_ref).max()))


@NEED_CPP
@CPU_ARCH
@pytest.mark.parametrize("sep", [1000.0, 1.0e12])
def test_cpu_engine_free_space_sparse_cell_cap(sep):
    """Widely separated free-space fragments cap the short-range cell grid cleanly (no 512^3
    allocation blowup or int overflow when ext / cut > INT_MAX) while keeping exact float64
    energy and forces."""
    from ase import Atoms
    w = _water()[:6].copy()
    R = w.get_positions().copy()
    R[3:] += np.array([sep, sep if sep < 1e6 else 0.0, sep if sep < 1e6 else 0.0])
    sparse = Atoms(numbers=w.get_atomic_numbers(), positions=R, pbc=False)
    eng = _cpu(sparse, lr=12.0, kernels="cpp")
    expected = _cpu(sparse, lr=12.0, kernels="jax").energy_forces(R) if sep >= 1e6 else _standard(sparse, lr=12.0)
    _close(sparse, eng.energy_forces(R), expected)


def test_cpp_compiler_resolves_so3lr_cxx_on_path(tmp_path, monkeypatch):
    """SO3LR_CXX resolves bare executable names on PATH, and a missing SO3LR_CXX reports an error
    instead of silently falling back to g++."""
    import os
    from so3lr.flash import cpp
    fake = tmp_path / "fake-so3lr-cxx"
    fake.write_text("#!/bin/sh\necho 'fake-cxx 13.0.0'\n")
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ.get('PATH', '')}")
    monkeypatch.setenv("SO3LR_CXX", "fake-so3lr-cxx")
    assert cpp.compiler() == str(fake)
    monkeypatch.setenv("SO3LR_CXX", "definitely-nonexistent-so3lr-cxx-999")
    assert cpp.compiler() is None
    why = cpp.problem()
    assert why is not None and "SO3LR_CXX" in why and "definitely-nonexistent-so3lr-cxx-999" in why


@NEED_CPP
def test_cpp_unwritable_cache_falls_back_under_auto(tmp_path, monkeypatch):
    """An unwritable kernel cache directory raises BuildError from cpp.load and falls back cleanly
    to jnp under CpuSO3LR(kernels='auto')."""
    from so3lr.flash import cpp
    from so3lr.flash.cpu import CpuSO3LR
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("x")
    monkeypatch.setenv("SO3LR_CPU_CACHE", str(blocker / "cache"))
    cpp._load.cache_clear()
    try:
        with pytest.raises(cpp.BuildError, match="cannot write cache"):
            cpp.load((128, 4, 24, 32))
        atoms = _water()
        params, statics = _params(None, "float64", LR)
        eng = CpuSO3LR(params, statics, atoms.get_atomic_numbers(), np.asarray(atoms.cell[:]), kernels="auto")
        assert eng.kernels == "jax"
    finally:
        cpp._load.cache_clear()


def test_cpu_engine_macos_small_system_perflevel0_cap(monkeypatch):
    """On macOS (no os.sched_getaffinity), small systems (0 < n <= 256) cap workers at
    perflevel0's physical core count, larger systems use all cores, and SO3LR_CPU_THREADS wins."""
    import os
    from so3lr.flash import cpu
    monkeypatch.delenv("SO3LR_CPU_THREADS", raising=False)
    monkeypatch.setattr(cpu, "_sockets", lambda: [])
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 15)
    monkeypatch.setattr(cpu, "_mac_perf0_cores", lambda: 5)
    assert cpu._workers(192) == 5
    assert cpu._workers(256) == 5
    assert cpu._workers(257) == 15
    assert cpu._workers(0) == 15
    monkeypatch.setenv("SO3LR_CPU_THREADS", "8")
    assert cpu._workers(192) == 8


@NEED_CPP
@CPU_ARCH
def test_cpp_sme_env_parsing(tmp_path, monkeypatch):
    """SO3LR_CPU_SME disables +sme2/-DSO3LR_SME2_F64 for 0/false/off/no values."""
    from so3lr.flash import cpp
    monkeypatch.setenv("SO3LR_CPU_CACHE", str(tmp_path))
    for val in ("0", "false", "OFF", "no"):
        monkeypatch.setenv("SO3LR_CPU_SME", val)
        cpp._platform_flags.cache_clear()
        try:
            flags = cpp.platform_flags(cpp.compiler())
            assert not any("sme" in f.lower() for f in flags), (val, flags)
        finally:
            cpp._platform_flags.cache_clear()


@NEED_CPP
@CPU_ARCH
def test_cpp_sme_vs_neon_parity(monkeypatch):
    """On SME2-capable hardware, SME2 and NEON-only builds match in float64 (<= 1e-12) and
    float32 (<= 5e-5) across gather and hybrid attention paths."""
    from so3lr.flash import cpp
    from so3lr.flash.cpu import CpuSO3LR

    cxx = cpp.compiler()
    monkeypatch.setenv("SO3LR_CPU_SME", "1")
    cpp._platform_flags.cache_clear()
    sme_flags = cpp.platform_flags(cxx)
    if not any("sme2" in f.lower() for f in sme_flags):
        pytest.skip("host/compiler does not support SME2")

    atoms = _water()
    R = atoms.get_positions()
    box = np.asarray(atoms.cell[:])
    z = atoms.get_atomic_numbers()
    kw = dict(pme_electrostatics=(1.0, 1.0), pme_dispersion=(1.0, 1.0))

    def eval_build(sme_val, precision, attn_mode):
        monkeypatch.setenv("SO3LR_CPU_SME", sme_val)
        monkeypatch.setenv("SO3LR_CPU_ATTN", attn_mode)
        cpp._platform_flags.cache_clear()
        cpp._load.cache_clear()
        params, statics = _params(None, precision, LR)
        eng = CpuSO3LR(params, statics, z, box, kernels="cpp", **kw)
        e, f = eng.energy_forces(R)
        return float(e), np.asarray(f)

    try:
        for precision, etol, ftol in (("float64", 1e-12, 1e-12), ("float32", 1e-5, 5e-5)):
            for mode in ("gather", "hybrid"):
                e_sme, f_sme = eval_build("1", precision, mode)
                e_neon, f_neon = eval_build("0", precision, mode)
                assert abs(e_sme - e_neon) / len(atoms) <= etol, (precision, mode, e_sme, e_neon)
                assert np.abs(f_sme - f_neon).max() <= ftol, (precision, mode, np.abs(f_sme - f_neon).max())
    finally:
        cpp._platform_flags.cache_clear()
        cpp._load.cache_clear()


@NEED_CPP
@CPU_ARCH
def test_cpp_parpool_stress(tmp_path):
    """Native C++ thread pool (serial.cc without _OPENMP): alternating team sizes, named-lambda
    dispatch, barriers, dynamic/static loops, requested QoS class preservation on macOS, and
    safe re-initialization after fork()."""
    import os
    import subprocess
    import jax.ffi
    from so3lr.flash import cpp

    src = tmp_path / "pool_stress.cc"
    exe = tmp_path / "pool_stress"
    pin_h = os.path.join(cpp.HERE, "pin.h").replace("\\", "/")
    max_nt = min(8, max(2, os.cpu_count() or 2))
    src.write_text(f"""\
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/wait.h>
#include <unistd.h>
#endif
#if defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#endif
#include "{pin_h}"
extern "C" int so3lr_rows(const double*, int, const double*, double, int, int, int32_t*, int32_t*, int32_t*, int32_t*) {{ return 0; }}
extern "C" int64_t so3lr_sched(const double*, int, const double*, double, const int32_t*, const int32_t*, const int32_t*, int, int, int32_t*, int64_t) {{ return 0; }}
int main(int argc, char** argv) {{
  const int iters = argc > 1 ? std::atoi(argv[1]) : 2000;
  const int cap = argc > 2 ? std::max(2, std::atoi(argv[2])) : 4;
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
  qos_class_t before = QOS_CLASS_UNSPECIFIED, after = QOS_CLASS_UNSPECIFIED;
  int rel = 0;
  pthread_get_qos_class_np(pthread_self(), &before, &rel);
#endif
  const int raw_seq[] = {{8, 2, 5, 1, 8, 3, 6, 2}};
  const int nseq = (int)(sizeof(raw_seq) / sizeof(raw_seq[0]));
  for (int it = 0; it < iters; ++it) {{
    const int nt = std::min(raw_seq[it % nseq], cap);
    std::atomic<int> hits[16], live{{0}};
    for (auto& h : hits) h.store(0, std::memory_order_relaxed);
    auto body = [&](int t, int n) {{
      live.fetch_add(1, std::memory_order_relaxed);
      if (n == nt && t >= 0 && t < 16) hits[t].fetch_add(1, std::memory_order_relaxed);
      live.fetch_sub(1, std::memory_order_relaxed);
    }};
    par::run(nt, body);
    if (live.load(std::memory_order_relaxed) != 0) return 2;
    for (int t = 0; t < 16; ++t)
      if (hits[t].load(std::memory_order_relaxed) != (t < nt ? 1 : 0)) return 3;
  }}
#if defined(__APPLE__)
  pthread_get_qos_class_np(pthread_self(), &after, &rel);
  if (before != after) return 4;
#endif
  const int bnt = std::min(6, cap);
  for (int it = 0; it < 200; ++it) {{
    int buf[128], sum = 0;
    cpupin::Barrier bar;
    std::atomic<int> cur{{0}};
    par::run(bnt, [&](int tid, int nth) {{
      par::for_static_nowait(128, tid, nth, [&](int i) {{ buf[i] = i + it; }});
      par::barrier(bar, nth);
      par::single(tid, bar, nth, [&] {{ int s = 0; for (int i = 0; i < 128; ++i) s += buf[i]; sum = s; }});
      par::for_dynamic<4>(128, cur, bar, nth, [&](int i) {{ buf[i] = sum - i; }});
    }});
    if (sum != 128 * it + 127 * 64 || buf[0] != sum || buf[127] != sum - 127) return 5;
  }}
#if defined(__unix__) || defined(__APPLE__)
  pid_t pid = fork();
  if (pid < 0) return 6;
  if (pid == 0) {{
    std::atomic<int> sum{{0}};
    par::run(cap, [&](int tid, int nth) {{ if (nth == cap) sum.fetch_add(tid + 1, std::memory_order_relaxed); }});
    _exit(sum.load(std::memory_order_relaxed) == cap * (cap + 1) / 2 ? 0 : 7);
  }}
  int status = 0;
  if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status) || WEXITSTATUS(status) != 0) return 8;
#endif
  return 0;
}}
""")
    cxx = cpp.compiler()
    # Do not pass -I{cpp.HERE}: so3lr/flash/cpp/sched.h would shadow Linux's <sched.h>.
    cmd = [cxx, "-O2", "-std=c++17", "-pthread", f"-I{jax.ffi.include_dir()}",
           str(src), os.path.join(cpp.HERE, "serial.cc"), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert subprocess.run([str(exe), "2000", str(max_nt)], capture_output=True, timeout=30).returncode == 0
    env = dict(os.environ, SO3LR_MAC_SPIN_US="0")
    assert subprocess.run([str(exe), "500", str(max_nt)], env=env, capture_output=True, timeout=30).returncode == 0


@NEED_CPP
@CPU_ARCH
def test_cpp_per_source_object_cache_shares_objects(tmp_path):
    """Derived per-source defines cover every width macro referenced in each source and its
    transitive local headers, sharing width-independent objects (rows, pme, serial) across all
    variants and terms.o across variants with the same (nh, M)."""
    import os
    import re
    from so3lr.flash import cpp
    cxx = cpp.compiler()
    pflags = cpp.platform_flags(cxx)
    variants = {
        "tm": (128, 4, 24, 32),
        "tl": (256, 8, 48, 64),
        "wide_f": (256, 4, 24, 32),
    }
    plans = {}
    for k, v in variants.items():
        raw = cpp._object_plan(v, cxx, pflags, [], str(tmp_path))[0]
        plans[k] = {os.path.basename(s): (cflags, obj) for s, cflags, obj in raw}
    # Every object's -D defines must cover all width macros referenced in its source + headers.
    for name in cpp.SOURCES:
        src = os.path.join(cpp.HERE, name)
        used = set()
        for path in cpp._local_deps(src):
            used.update(re.findall(r"\b(?:VF|VNH|VM|VSH)\b", pathlib.Path(path).read_text()))
        defs = {f.split("=", 1)[0][2:] for f in plans["tm"][name][0] if f.startswith("-D")}
        assert used <= defs, (name, used, defs)
    for src in ("rows.cc", "pme.cc", "serial.cc"):
        assert plans["tm"][src][1] == plans["tl"][src][1] == plans["wide_f"][src][1], src
    assert plans["tm"]["terms.cc"][1] == plans["wide_f"]["terms.cc"][1]
    assert plans["tm"]["terms.cc"][1] != plans["tl"]["terms.cc"][1]


@NEED_CPP
def test_cpu_engine_compile_cache_hits_across_different_geometries():
    """Weights, tables, z, elem and Hilbert permutation are passed as explicit call inputs, so
    two engines with different jittered coordinates and Hilbert permutations (at the same K) lower
    to identical HLO text (guaranteeing SO3LR_CPU_COMPILE_CACHE hits with zero baked constants)."""
    import jax.numpy as jnp
    from so3lr.flash.cpu import CpuSO3LR
    atoms = _water()
    box = np.asarray(atoms.cell[:])
    R1 = atoms.get_positions()
    R2 = R1 + np.array([3.7, 5.1, 2.3]) + np.random.default_rng(7).normal(0, 0.05, R1.shape)
    p, s = _params(None, "float32", LR)
    z = atoms.get_atomic_numbers()
    e1 = CpuSO3LR(p, s, z, box, positions=R1, kernels="cpp")
    e2 = CpuSO3LR(p, s, z, box, positions=R2, kernels="cpp")
    assert not np.array_equal(e1.perm, e2.perm)
    K = 48
    pd = e1.position_dtype
    L = jnp.asarray(np.diag(box), pd)
    eps = jnp.zeros(3, pd)
    hlo1 = e1._call_cpp(K, False, e1.meshes).lower(
        np.ascontiguousarray(R1, pd), L, eps, (None, None), e1._state).as_text()
    hlo2 = e2._call_cpp(K, False, e2.meshes).lower(
        np.ascontiguousarray(R2, pd), L, eps, (None, None), e2._state).as_text()
    assert hlo1 == hlo2


@NEED_CPP
def test_cpu_engine_remove_net_force_inside_jit():
    """CpuSO3LR(remove_net_force=True) removes net force inside the jitted program for both
    uniform (masses=None) and mass-weighted (masses=...) modes, preserves float32 dtype and
    HLO compile-cache invariance, and is wired with atoms.get_masses() by flash_md.build_engine."""
    import jax.numpy as jnp
    from so3lr import kspace_defaults as KS
    from so3lr.cli import so3lr_md
    from so3lr.cli.so3lr_cli import YAML_DEFAULTS
    from so3lr.flash import md as flash_md
    from so3lr.flash.cpu import CpuSO3LR

    atoms = _water()
    R, box = atoms.get_positions(), np.asarray(atoms.cell[:])
    L = np.diag(box).copy()
    z = atoms.get_atomic_numbers()
    masses = atoms.get_masses()
    w = masses[:, None] / masses.sum()
    params, statics = _params("so3lr-tauri-s-2606", "float64", LR)
    pme_el = (KS.DEFAULT_KSPACE_SMEARING, KS.DEFAULT_KSPACE_SPACING)
    pme_disp = (KS.DEFAULT_KSPACE_DISPERSION_SMEARING, KS.DEFAULT_KSPACE_DISPERSION_SPACING)

    base_kw = dict(pme_electrostatics=pme_el, pme_dispersion=pme_disp, kernels="cpp")
    e0, f0 = CpuSO3LR(params, statics, z, box, positions=None, remove_net_force=False, **base_kw).energy_forces(R)
    f_unif_exp = f0 - f0.mean(0, keepdims=True)
    f_mw_exp = f0 - w * f0.sum(0, keepdims=True)
    assert np.abs(f_mw_exp - f_unif_exp).max() > 1e-6

    for pos in (R, None):
        e_u, f_u = CpuSO3LR(params, statics, z, box, positions=pos, remove_net_force=True, **base_kw).energy_forces(R)
        assert abs(e_u - e0) < 1e-12
        assert np.abs(f_u.mean(0)).max() < 1e-13
        assert np.abs(f_u - f_unif_exp).max() < 1e-12

        e_m, f_m = CpuSO3LR(
            params, statics, z, box, positions=pos, remove_net_force=True, masses=masses, **base_kw
        ).energy_forces(R)
        assert abs(e_m - e0) < 1e-12
        assert np.abs(f_m.sum(0)).max() < 1e-12
        assert np.abs(f_m - f_mw_exp).max() < 1e-12
        da = (f_m - f0) / masses[:, None]
        np.testing.assert_allclose(da, np.broadcast_to(-f0.sum(0) / masses.sum(), da.shape), atol=1e-12)

    # Float32 C++ engine keeps float32 forces and identical HLO across starting coordinates.
    params32, statics32 = _params("so3lr-tauri-s-2606", "float32", LR)
    eng32 = CpuSO3LR(
        params32, statics32, z, box, position_dtype=np.float32, positions=R,
        remove_net_force=True, masses=masses, **base_kw,
    )
    _, f32 = eng32.energy_forces(R.astype(np.float32), as_arrays=True)
    assert f32.dtype == jnp.float32
    R2 = R + np.array([3.7, 5.1, 2.3]) + np.random.default_rng(7).normal(0, 0.05, R.shape)
    eng32_b = CpuSO3LR(
        params32, statics32, z, box, position_dtype=np.float32, positions=R2,
        remove_net_force=True, masses=masses, **base_kw,
    )
    K = 48
    L32, eps32 = jnp.asarray(L, jnp.float32), jnp.zeros(3, jnp.float32)
    hlo1 = eng32._call_cpp(K, False, eng32.meshes).lower(
        np.ascontiguousarray(R, np.float32), L32, eps32, eng32.pme_kernels(L), eng32._state).as_text()
    hlo2 = eng32_b._call_cpp(K, False, eng32_b.meshes).lower(
        np.ascontiguousarray(R2, np.float32), L32, eps32, eng32_b.pme_kernels(L), eng32_b._state).as_text()
    assert hlo1 == hlo2

    # flash.md.build_engine wires atoms.get_masses() into CpuEngine.
    s = so3lr_md.setup_run(dict(
        YAML_DEFAULTS, engine="cpu", ensemble="nvt", precision="float64", lr_cutoff=LR,
        kspace_electrostatics="pme", kspace_dispersion="pme",
        kspace_smearing=pme_el[0], kspace_spacing=pme_el[1],
        kspace_dispersion_smearing=pme_disp[0], kspace_dispersion_spacing=pme_disp[1],
    ))
    ce, _ = flash_md.build_engine(atoms, s, jnp.float64)
    np.testing.assert_allclose(np.asarray(ce.cpu._net_weights), w, rtol=0, atol=1e-15)


def test_cpu_engine_set_meshes_guard_jnp_and_eviction():
    """set_meshes enforces the 2^31-point PME guard, updates the jnp path's compiled mesh, and
    CpuEngine.builds reflects re-compiles when returning to a mesh evicted by row widening."""
    import jax.numpy as jnp
    from so3lr.cli import so3lr_md
    from so3lr.flash import md as flash_md
    atoms = _water()[:6].copy()
    R, box = atoms.get_positions(), np.asarray(atoms.cell[:])
    eng_j = _cpu(atoms, pme=True, kernels="jax")
    with pytest.raises(ValueError, match="2\\^31"):
        eng_j.set_meshes(((2048, 2048, 2048), None))
    # jnp path switches PME meshes cleanly and matches a fresh engine evaluated on that mesh.
    eng_j.energy_forces(R)
    alt = ((12, 12, 12), (12, 12, 12))
    eng_j.set_meshes(alt)
    e1, f1 = eng_j.energy_forces(R)
    fresh = _cpu(atoms, pme=True, kernels="jax")
    fresh.set_meshes(alt)
    e0, f0 = fresh.energy_forces(R)
    assert abs(e1 - e0) / len(atoms) < 1e-12 and np.abs(f1 - f0).max() < 1e-11
    # CpuEngine.builds counts re-compiles after row widening evicts an earlier mesh.
    from so3lr.flash import cpp
    if cpp.problem() is not None:
        return
    s = so3lr_md.setup_run(dict(engine="cpu", lr_cutoff=LR, precision="float64", **PME))
    ce, _ = flash_md.build_engine(atoms, s, jnp.float64)
    L0 = np.diag(box).copy()
    L1 = L0 * 1.4
    ce.energy_forces_staged(jnp.asarray(R, jnp.float64))
    ce.set_box(L1, exact_mesh=True)
    assert ce.builds == 2
    ce.cpu._widen("sr", ce.cpu.K["sr"] + 4)          # evicts L0's compiled program
    ce.set_box(L0, exact_mesh=True)
    assert ce.builds == 3


@NEED_CPP
@CPU_ARCH
@pytest.mark.parametrize("n_atoms", [19, 35])
def test_cpu_engine_partial_tail_blocks_exact(n_atoms, monkeypatch):
    """Non-multiple-of-block atom counts (19 exercises the 17..24-row SME2 FP64 8-tile tail with
    mr3 == 0 on SME2-F64 hosts; 35 exercises a 3-atom partial second block) match CpuSO3LR
    JAX kernels (<= 1e-12 E/atom, <= 1e-12 forces) in float64 across gather and hybrid attention."""
    atoms = _water()[:n_atoms].copy()
    R = atoms.get_positions()
    ref_jax = _cpu(atoms, pme=True, kernels="jax").energy_forces(R)
    for mode in ("gather", "hybrid"):
        monkeypatch.setenv("SO3LR_CPU_ATTN", mode)
        out = _cpu(atoms, pme=True, kernels="cpp").energy_forces(R)
        assert abs(out[0] - ref_jax[0]) / len(atoms) < 1e-12, (out[0], ref_jax[0])
        _close(atoms, out, ref_jax, f_tol=1e-12)


def test_cpu_engine_layout_false_1d_box_and_describe():
    """CpuSO3LR builds FlashSO3LR with layout=False (skipping GPU cell-grid limits and Pallas
    setup while guarding GPU-only methods), accepts 1D orthorhombic box sides directly, rejects
    invalid/non-finite boxes, and exposes describe()."""
    from so3lr.flash.check import CpuBoxLimitError
    from so3lr.flash.cpu import CpuSO3LR
    atoms = _water()
    R, box = atoms.get_positions(), np.asarray(atoms.cell[:])
    L = np.diag(box)
    params, statics = _params(None, "float64", LR)
    # Huge box exceeds FlashSO3LR's GPU MAX_CELLS (2^28) if _layout ran, but layout=False succeeds.
    huge = CpuSO3LR(params, statics, atoms.get_atomic_numbers(), np.array([4000.0, 4000.0, 4000.0]), kernels="jax")
    assert not hasattr(huge.m, "nc") and not hasattr(huge.m, "_pallas_pair") and huge.m._fused_heads is not None
    assert "jnp kernels" in huge.describe()
    with pytest.raises(RuntimeError, match="layout=False"):
        huge.m.energy_forces(R)
    with pytest.raises(RuntimeError, match="layout=False"):
        huge.m.set_box(L)
    # 1D box sides match 3x3 matrix on the same engine, and reject too-small / non-finite boxes.
    e1 = CpuSO3LR(params, statics, atoms.get_atomic_numbers(), L, kernels="jax")
    en3, f3 = e1.energy_forces(R, box)
    en1, f1 = e1.energy_forces(R, L)
    assert abs(en1 - en3) <= 1e-12 * max(abs(en3), 1.0)
    assert np.abs(f1 - f3).max() <= 1e-12 * max(float(np.abs(f3).max()), 1.0)
    for bad in (np.array([5.0, 5.0, 5.0]), np.array([np.nan, 12.4, 12.4]), np.array([np.inf, 12.4, 12.4])):
        with pytest.raises(CpuBoxLimitError):
            e1.energy_forces(R, bad)
    from so3lr.flash import cpp
    if cpp.problem() is None:
        ec = CpuSO3LR(params, statics, atoms.get_atomic_numbers(), L, kernels="cpp")
        assert "C++ kernels on" in ec.describe()


def test_cpu_engine_sockets_cached_by_affinity(tmp_path, monkeypatch):
    """cpu._sockets caches valid sysfs topology per affinity mask, does not cache failed reads,
    protects cached values from caller mutation, and updates when affinity changes."""
    import os
    from so3lr.flash import cpu
    monkeypatch.setattr(cpu, "_SYSFS_CPU", str(tmp_path))
    monkeypatch.setattr(cpu, "_SOCKETS_CACHE", {})
    mask = {0, 1, 2}
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(mask), raising=False)
    # Unreadable sysfs returns [] and is NOT cached.
    assert cpu._sockets() == [] and not cpu._SOCKETS_CACHE
    # Populate fake sysfs: socket 0 has 2 cores (cpus 0, 1), socket 1 has 1 core (cpu 2).
    for c, pkg, core in ((0, 0, 0), (1, 0, 1), (2, 1, 0)):
        d = tmp_path / f"cpu{c}" / "topology"
        d.mkdir(parents=True)
        (d / "physical_package_id").write_text(f"{pkg}\n")
        (d / "core_id").write_text(f"{core}\n")
    a = cpu._sockets()
    assert a == [2, 1] and (0, 1, 2) in cpu._SOCKETS_CACHE
    a.append(99)
    # Cached result is reused (even if files vanish) and unaffected by mutating `a`.
    (tmp_path / "cpu0" / "topology" / "core_id").unlink()
    assert cpu._sockets() == [2, 1]
    # Changing affinity queries the new mask directly (cpu 1 only -> [1]).
    mask = {1}
    assert cpu._sockets() == [1] and len(cpu._SOCKETS_CACHE) == 2


@NEED_CPP
@CPU_ARCH
@pytest.mark.parametrize("hybrid", [False, True])
def test_cpu_engine_rows_ffi_overflow_returns_empty_valid_outputs(hybrid):
    """RowsF64 clears cnt/rev/pidx (and emits a valid empty schedule in hybrid mode) on most > K."""
    import jax
    import jax.numpy as jnp
    from so3lr.flash import cpp

    prefix, lib = cpp.load((128, 4, 24, 32))
    n, K = 32, 4
    R = jnp.asarray(np.random.default_rng(7).uniform(0.0, 2.0, (n, 3)), jnp.float64)
    box = jnp.zeros(3, jnp.float64)
    S = int(lib.so3lr_sched_size(n, K)) if hybrid else None
    sds = jax.ShapeDtypeStruct
    call = jax.ffi.ffi_call(
        f"{prefix}_rows_F64",
        (sds((n, K), jnp.int32), sds((n,), jnp.int32), sds((n, K), jnp.int32),
         sds((n, K) if S is None else (S,), jnp.int32), sds((1,), jnp.int32)),
    )
    nbr, cnt, rev, pidx, most = jax.jit(lambda r, b: call(r, b, cut=np.float64(4.5), threads=np.int64(2)))(R, box)
    assert int(most[0]) > K
    assert np.all(np.asarray(cnt) == 0)
    assert np.all(np.asarray(rev) == -1)
    p = np.ascontiguousarray(pidx, np.int32)
    if not hybrid:
        assert np.all(p == -1)
    else:
        nbr_c = np.ascontiguousarray(nbr, np.int32)
        cnt_c = np.ascontiguousarray(cnt, np.int32)
        rev_c = np.ascontiguousarray(rev, np.int32)
        assert lib.so3lr_sched_check(
            p.ctypes.data, S, n, K, nbr_c.ctypes.data, cnt_c.ctypes.data, rev_c.ctypes.data
        ) == 0


@NEED_CPP
@CPU_ARCH
@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_cpu_engine_lr_disabled_matches_jax(prec):
    """With electrostatics and dispersion both off, CpuSO3LR matches kernels='jax' and LrImpl
    zeroes all outputs for any flags with (flags & 3) == 0."""
    import jax
    import jax.numpy as jnp
    from so3lr.flash.cpu import CpuSO3LR

    atoms = _water()[:6].copy()
    R = atoms.get_positions()
    box = np.asarray(atoms.cell[:])
    params, statics = _params(None, prec, LR)
    statics = dict(statics, electrostatic_energy_scale=0.0, dispersion_energy_scale=0.0)
    ec = CpuSO3LR(params, statics, atoms.get_atomic_numbers(), box, kernels="cpp")
    ej = CpuSO3LR(params, statics, atoms.get_atomic_numbers(), box, kernels="jax")
    assert not ec.m.elec and not ec.m.disp

    e_c, f_c, s_c = ec.energy_forces_strain(R)
    e_j, f_j, s_j = ej.energy_forces_strain(R)
    tol = 1e-10 if prec == "float64" else 1e-4
    assert abs(e_c - e_j) < tol, (prec, e_c, e_j)
    assert np.abs(f_c - f_j).max() < tol, (prec, np.abs(f_c - f_j).max())
    assert np.abs(s_c - s_j).max() < tol, (prec, np.abs(s_c - s_j).max())

    # Direct FFI call with flags=0 and flags=8 (far bit only): all output buffers must be exact zero.
    n = len(atoms)
    dt, pdt, sds = ec.dtype, ec.position_dtype, jax.ShapeDtypeStruct
    outs = (sds((), dt), sds((n, 3), dt), sds((3,), dt)) + (sds((n,), dt),) * 3
    Rj = jnp.asarray(R, pdt)
    Lj = jnp.asarray(np.diag(box), pdt)
    ones = jnp.ones(n, dt)
    for fl in (0, 8):
        res = jax.jit(lambda r_, b_, o_, st_: ec._call(
            "lr", outs, r_, b_, o_, o_, o_, *st_, pdt=pdt, flags=np.int64(fl)
        ))(Rj, Lj, ones, ec._state["lr"])
        for arr in res:
            assert np.all(np.asarray(arr) == 0.0), (prec, fl, arr)


@NEED_CPP
@CPU_ARCH
@pytest.mark.parametrize("prec", ["float64", "float32"])
def test_cpu_engine_pme_mesh_side_two_matches_jax(prec):
    """PME meshes with side == 2 wrap all 4 Lagrange stencil indices cleanly and match kernels='jax'."""
    import jax
    import jax.numpy as jnp
    from so3lr.flash.cpu import CpuSO3LR

    atoms = _water()[:6].copy()
    R = atoms.get_positions()
    box = np.asarray(atoms.cell[:])
    params, statics = _params(None, prec, LR)
    kw = dict(pme_electrostatics=(1.0, 1.0), pme_dispersion=(1.0, 1.0))
    ec = CpuSO3LR(params, statics, atoms.get_atomic_numbers(), box, kernels="cpp", **kw)
    ej = CpuSO3LR(params, statics, atoms.get_atomic_numbers(), box, kernels="jax", **kw)

    pdt, dt = ec.position_dtype, ec.dtype
    L = np.diag(box).copy()
    Lj, Rj, epsj = jnp.asarray(L, pdt), jnp.asarray(R, pdt), jnp.zeros(3, pdt)
    q = jnp.asarray([-0.8, 0.4, 0.4, -0.8, 0.4, 0.4], dt)
    w_disp = jnp.asarray([1.5, 0.7, 0.7, 1.5, 0.7, 0.7], dt)
    mtol = 1e-12 if prec == "float64" else 1e-6
    for mesh in ((2, 2, 2), (2, 4, 2)):
        ec.set_meshes((mesh, mesh))
        ej.set_meshes((mesh, mesh))
        kerns = ec.pme_kernels(L)
        e_mc, g_mc = jax.jit(jax.value_and_grad(
            lambda r_, e_, q_, wd_: ec._mesh_cpp(r_, Lj, e_, q_, wd_, kerns, True, ec.meshes, ec._state["pme"]),
            argnums=(0, 1, 2, 3),
        ))(Rj, epsj, q, w_disp)
        e_mj, g_mj = jax.jit(jax.value_and_grad(
            lambda r_, e_, q_, wd_: ej._mesh(r_, Lj, e_, q_, None, w_disp=wd_, meshes=ej.meshes),
            argnums=(0, 1, 2, 3),
        ))(Rj, epsj, q, w_disp)
        assert abs(float(e_mc) - float(e_mj)) < mtol, (prec, mesh, float(e_mc), float(e_mj))
        for name, a, b in zip(("R", "strain", "q", "w_disp"), g_mc, g_mj):
            diff = float(np.abs(np.asarray(a) - np.asarray(b)).max())
            assert diff < mtol, (prec, mesh, name, diff)


@NEED_CPP
@CPU_ARCH
@pytest.mark.parametrize("periodic,pme", [(True, True), (False, False)])
def test_cpu_engine_nonfinite_positions_return_nan(periodic, pme):
    """Non-finite positions (NaN, +/-Inf) return NaN energy, forces and strain cleanly, and
    subsequent finite evaluations on the same engine still succeed."""
    atoms = _water()[:6].copy() if periodic else _molecule()[:6].copy()
    eng = _cpu(atoms, lr=LR, pme=pme, kernels="cpp")
    R0 = atoms.get_positions()
    for bad_val in (np.nan, np.inf, -np.inf):
        R_bad = R0.copy()
        R_bad[3, 0] = bad_val
        e, F = eng.energy_forces(R_bad)
        assert np.isnan(e) and np.isnan(F).all(), (bad_val, periodic, pme)
        e2, F2, s2 = eng.energy_forces_strain(R_bad)
        assert np.isnan(e2) and np.isnan(F2).all() and np.isnan(s2).all()
    e_ok, F_ok = eng.energy_forces(R0)
    assert np.isfinite(e_ok) and np.isfinite(F_ok).all()


@NEED_CPP
@CPU_ARCH
def test_cpu_engine_lr_subnormal_pair_distance_is_finite(monkeypatch):
    """Subnormal float32 pair separation (dx=4e-23 A -> r2=1.4e-45f) hits lsqrt_ir without
    crashing or producing NaNs across 4 threads."""
    import jax
    import jax.numpy as jnp
    from so3lr.flash.cpu import CpuSO3LR

    monkeypatch.setenv("SO3LR_CPU_THREADS", "4")
    monkeypatch.setenv("SO3LR_CPU_ATOMS_PER_THREAD", "1")
    atoms = _water()[:64].copy()
    z = atoms.get_atomic_numbers()
    box = np.asarray(atoms.cell[:], dtype=np.float64)
    R = atoms.get_positions().copy()
    # Place atom 0 at origin and atom 1 at dx=4e-23 A so float32 r^2 = 1.401e-45f (smallest positive subnormal).
    R[0] = np.array([0.0, 0.0, 0.0])
    R[1] = np.array([4.0e-23, 0.0, 0.0])
    d32 = np.float32(R[1, 0]) - np.float32(R[0, 0])
    r2_32 = np.float32(d32 * d32)
    assert r2_32 > 0.0 and r2_32 < np.finfo(np.float32).tiny

    params, statics = _params(None, "float32", LR)
    ec = CpuSO3LR(params, statics, z, box, position_dtype=np.float32, kernels="cpp")

    n = len(z)
    rng = np.random.default_rng(11)
    L = jnp.asarray(np.diag(box), jnp.float32)
    args = (
        jnp.asarray(R, jnp.float32),
        jnp.zeros(3, jnp.float32),
        jnp.asarray(rng.normal(0.0, 0.3, n), jnp.float32),
        jnp.asarray(rng.uniform(0.8, 1.2, n), jnp.float32),
        jnp.asarray(rng.uniform(0.8, 1.2, n), jnp.float32),
    )
    e_lr, grads = jax.jit(jax.value_and_grad(
        lambda R_, eps_, q_, al_, c6_: ec._cpp_lr(R_, eps_, L, q_, al_, c6_, ec._state["lr"]),
        argnums=range(5),
    ))(*args)
    assert np.isfinite(float(e_lr)), e_lr
    for name, g in zip(("R", "strain", "q", "al", "c6"), grads):
        arr = np.asarray(g)
        assert np.isfinite(arr).all(), (name, arr)


@NEED_CPP
@CPU_ARCH
@pytest.mark.parametrize("prec", ["float32", "float64"])
def test_cpu_engine_lr_grid_unwrapped_boundary_matches_wrapped(prec):
    """Unwrapped coordinates at 20 * L - eps in a box where 1/L rounds up in float32 (L=30 A)
    wrap into cell nc - 1 cleanly and match wrapped coordinates and kernels='jax'."""
    import jax
    import jax.numpy as jnp
    from so3lr.flash.cpu import CpuSO3LR

    L_val = 30.0
    box = np.eye(3) * L_val
    eps = 1e-4 if prec == "float32" else 1e-12
    R_wrap = np.array([
        [L_val - eps, 15.0, 15.0],
        [19.9995, 15.0, 15.0],
        [20.5, 18.0, 15.0],
        [1.0, 15.0, 15.0],
        [L_val - eps, 18.0, 15.0],
        [19.9995, 18.0, 15.0],
    ], dtype=np.float64)
    R_unwrap = R_wrap.copy()
    R_unwrap[[0, 4], 0] += 20.0 * L_val
    R_unwrap[[0, 4], 1] -= 17.0 * L_val

    z = np.array([8, 8, 8, 1, 1, 1], dtype=np.int32)
    params, statics = _params(None, prec, 10.0)
    pos_dt = np.float32 if prec == "float32" else np.float64
    ec = CpuSO3LR(params, statics, z, box, position_dtype=pos_dt, kernels="cpp")
    ej = CpuSO3LR(params, statics, z, box, position_dtype=pos_dt, kernels="jax")

    q = jnp.asarray([0.5, -0.5, 0.4, -0.4, 0.3, -0.3], ec.dtype)
    al = jnp.asarray([1.1, 1.0, 1.2, 0.9, 1.0, 1.1], ec.dtype)
    c6 = jnp.asarray([1.0, 1.1, 0.9, 1.2, 1.0, 0.8], ec.dtype)
    Lj = jnp.asarray(np.diag(box), pos_dt)
    fn = jax.jit(jax.value_and_grad(
        lambda R_: ec._cpp_lr(R_, jnp.zeros(3, pos_dt), Lj, q, al, c6, ec._state["lr"])
    ))
    e_w, g_w = fn(jnp.asarray(R_wrap, pos_dt))
    e_u, g_u = fn(jnp.asarray(R_unwrap, pos_dt))
    tol = 1e-4 if prec == "float32" else 1e-12
    assert abs(float(e_u) - float(e_w)) < tol, (prec, float(e_u), float(e_w))
    assert np.abs(np.asarray(g_u) - np.asarray(g_w)).max() < tol

    e_c, f_c = ec.energy_forces(R_unwrap)
    e_j, f_j = ej.energy_forces(R_wrap)
    ftol = 2e-3 if prec == "float32" else 1e-10
    assert abs(e_c - e_j) < ftol, (prec, e_c, e_j)
    assert np.abs(f_c - f_j).max() < ftol, (prec, float(np.abs(f_c - f_j).max()))


def test_cpp_gcc_major_and_compiler_version(monkeypatch):
    """gcc_major parses conda-forge lowercase gcc, SUSE, Ubuntu/Debian, clang, and missing binaries."""
    from so3lr.flash import cpp

    assert cpp.compiler_version("/nonexistent/compiler/path/definitely_missing") == ""
    assert cpp.gcc_major("/nonexistent/compiler/path/definitely_missing") is None
    for banner, expected in (
        ("g++ (GCC) 11.5.0", 11),
        ("g++ (Ubuntu 11.4.0-1ubuntu1~22.04) 11.4.0", 11),
        ("g++ (Debian 12.2.0-14) 12.2.0", 12),
        ("x86_64-conda-linux-gnu-c++ (conda-forge gcc 12.3.0-0) 12.3.0", 12),
        ("c++ (SUSE Linux) 7.5.0", 7),
        ("g++ (SUSE Linux) 13.2.1 20240206", 13),
        ("Apple clang version 16.0.0 (clang-1600.0.26.6)", None),
        ("Ubuntu clang version 18.1.3 (1ubuntu1)", None),
        ("fake-cxx 13.0.0", None),
        ("", None),
    ):
        monkeypatch.setattr(cpp, "compiler_version", lambda _cxx, b=banner: b)
        assert cpp.gcc_major("/usr/bin/c++") == expected, (banner, expected)


def test_cpp_produce_respects_umask_permissions(tmp_path):
    """_produce stages via mkstemp and chmods outputs to standard umask permissions before replace."""
    import os
    import stat
    import sys
    from so3lr.flash import cpp

    if not sys.platform.startswith(("linux", "darwin")):
        pytest.skip("POSIX file modes only")
    cmd = [sys.executable, "-c", "import sys; open(sys.argv[2], 'w').write('ok')"]
    for name, base_mode in (("out.o", 0o666), ("lib.so", 0o777)):
        target = str(tmp_path / name)
        cpp._produce(target, f"{target}.lock", cmd, "test")
        assert stat.S_IMODE(os.stat(target).st_mode) == (base_mode & ~cpp._UMASK)


def test_cpu_box_problem_and_empty_structure_guards():
    """cpu_box_problem rejects NaN, Inf, negative and zero boxes; CpuSO3LR rejects empty atoms."""
    from so3lr.flash.check import cpu_box_problem
    from so3lr.flash.cpu import CpuSO3LR

    assert cpu_box_problem(None, 4.5, 12.0) is None
    assert cpu_box_problem(np.diag([25.0, 25.0, 25.0]), 4.5, 12.0) is None
    for bad in (
        np.diag([np.nan, 25.0, 25.0]),
        np.diag([np.inf, 25.0, 25.0]),
        np.array([[25.0, np.nan, 0.0], [0.0, 25.0, 0.0], [0.0, 0.0, 25.0]]),
        np.diag([-25.0, 25.0, 25.0]),
        np.diag([0.0, 25.0, 25.0]),
    ):
        assert cpu_box_problem(bad, 4.5, 12.0) is not None, bad
    assert cpu_box_problem(np.diag([0.0, 25.0, 25.0]), 0.0, 0.0) is not None
    # tilted: the distances between opposite faces count, not the sides
    tilted = np.array([[25.0, 0.0, 0.0], [xy := 12.0, 25.0, 0.0], [0.0, 0.0, 25.0]])
    assert cpu_box_problem(tilted, 4.5, 11.0) is None
    assert "between its faces) is under twice the long-range cutoff (12 A)" in cpu_box_problem(tilted, 4.5, 12.0)
    assert "three dimensions" in cpu_box_problem(np.array([[25.0, 0, 0], [xy, 25.0, 0], [25.0 + xy, 25.0, 0]]), 4.5, 12.0)

    params, statics = _params(None, "float64", LR)
    with pytest.raises(ValueError, match="no atoms"):
        CpuSO3LR(params, statics, [], None, kernels="jax")


@NEED_CPP
@CPU_ARCH
def test_cpp_pin_restores_master_affinity_on_unpinned(tmp_path):
    """On Linux with OpenMP, workers transitioning from a pinned plan to an unpinned plan restore
    the master thread's affinity mask instead of staying pinned to a single CPU."""
    import os
    import subprocess
    import sys
    from so3lr.flash import cpp

    if not sys.platform.startswith("linux"):
        pytest.skip("Linux OpenMP affinity pinning only")
    cxx = cpp.compiler()
    pflags = cpp.platform_flags(cxx)
    if "-fopenmp" not in pflags:
        pytest.skip("OpenMP required")
    cpus = len(os.sched_getaffinity(0))
    if cpus < 2:
        pytest.skip("need at least 2 CPUs")

    src = tmp_path / "pin_restore.cc"
    exe = tmp_path / "pin_restore"
    pin_h = os.path.join(cpp.HERE, "pin.h").replace("\\", "/")
    src.write_text(f"""\
#include <atomic>
#include <cstdio>
#include <pthread.h>
#include <sched.h>
#include "{pin_h}"
int main() {{
  cpu_set_t master;
  CPU_ZERO(&master);
  if (sched_getaffinity(0, sizeof(master), &master) != 0) return 1;
  const int ncpu = CPU_COUNT(&master);
  if (ncpu < 2) return 0;
  std::vector<int> ordered;
  int cores = 0;
  cpupin::ordered_cpus(master, ordered, cores);
  const int nt = std::max(2, cores);
  const cpupin::Plan& pl_on = cpupin::plan(nt);
  if (!pl_on.on) return 2;
  std::atomic<int> bad_on{{0}};
#pragma omp parallel num_threads(nt)
  {{
    const int t = omp_get_thread_num();
    cpupin::pin(pl_on, t);
    if (t > 0) {{
      cpu_set_t cur;
      CPU_ZERO(&cur);
      if (pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) != 0 || CPU_COUNT(&cur) != 1)
        bad_on.fetch_add(1);
    }}
  }}
  if (bad_on.load() != 0) return 3;
  cpupin::compact().store(0);
  cpupin::Plan fallback;
  fallback.on = false;
  fallback.master_mask = master;
  const cpupin::Plan& pl_off = (cores > 2) ? cpupin::plan(2) : fallback;
  if (pl_off.on) return 4;
  std::atomic<int> bad_off{{0}};
#pragma omp parallel num_threads(nt)
  {{
    const int t = omp_get_thread_num();
    cpupin::pin(pl_off, t);
    if (t > 0) {{
      cpu_set_t cur;
      CPU_ZERO(&cur);
      if (pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) != 0 || !CPU_EQUAL(&cur, &master))
        bad_off.fetch_add(1);
    }}
  }}
  return bad_off.load() == 0 ? 0 : 5;
}}
""")
    res = subprocess.run([cxx, "-O2", "-std=c++17", "-fopenmp", "-pthread", str(src), "-o", str(exe)],
                         capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    env = dict(os.environ, SO3LR_CPU_PIN="1")
    run = subprocess.run([str(exe)], env=env, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, (run.returncode, run.stderr)


@functools.cache
def _p3m_calculator_ref():
    from so3lr import So3lrCalculator
    atoms = _water()
    atoms.calc = So3lrCalculator(
        model="so3lr-tauri-s-2606", lr_cutoff=LR, dtype=np.float64,
        kspace_electrostatics="p3m", kspace_smearing=1.0, kspace_spacing=1.0,
    )
    e = float(atoms.get_potential_energy())
    f = np.array(atoms.get_forces(), np.float64)
    f.flags.writeable = False
    return e, f


@pytest.mark.parametrize("kernels", KERNELS)
def test_cpu_engine_with_p3m_electrostatics(kernels):
    """P3M electrostatics (4-node cubic B-spline) on CpuSO3LR matches So3lrCalculator
    (jaxpme.solvers.p3m) in float64, and its strain derivative matches finite differences."""
    from so3lr.flash.cpu import CpuSO3LR

    atoms = _water()
    R, box, z = atoms.get_positions(), np.asarray(atoms.cell[:]), atoms.get_atomic_numbers()
    params, statics = _params("so3lr-tauri-s-2606", "float64", LR)
    eng = CpuSO3LR(params, statics, z, box, kernels=kernels,
                   pme_electrostatics=(1.0, 1.0), pme_bspline=True)
    assert eng.kernels == kernels
    assert all(v > 1 and (v & (v - 1)) == 0 for v in eng.meshes[0])

    e, f, strain = eng.energy_forces_strain(R)
    _close(atoms, (e, f), _p3m_calculator_ref())

    # Strain derivative matches finite difference of energy along axis 0
    h = 1e-5
    s_p, s_m = np.array([1.0 + h, 1.0, 1.0]), np.array([1.0 - h, 1.0, 1.0])
    ep = eng.energy_forces(R * s_p, box * s_p[:, None])[0]
    em = eng.energy_forces(R * s_m, box * s_m[:, None])[0]
    assert abs(strain[0] - (ep - em) / (2 * h)) < 1e-5 * max(1.0, abs(strain[0]))


@NEED_CPP
@CPU_ARCH
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_cpu_engine_cpp_p3m_matches_jax(precision):
    """CPU C++ pme.cc B-spline4 P3M electrostatics (+ Lagrange-4 PME dispersion) matches JAX
    on energy, forces, and per-axis strain in both float64 and float32, and differs from PME."""
    from so3lr.flash.cpu import CpuSO3LR

    atoms = _water()
    R, box, z = atoms.get_positions(), np.asarray(atoms.cell[:]), atoms.get_atomic_numbers()
    params, statics = _params("so3lr-tauri-s-2606", precision, LR)
    kw = dict(pme_electrostatics=(1.5, 1.0), pme_dispersion=(1.5, 1.0), pme_bspline=True)
    eng_j = CpuSO3LR(params, statics, z, box, kernels="jax", **kw)
    eng_c = CpuSO3LR(params, statics, z, box, kernels="cpp", **kw)
    assert eng_c.kernels == "cpp"
    assert all(v > 1 and (v & (v - 1)) == 0 for v in eng_c.meshes[0])

    ej, fj, wj = eng_j.energy_forces_strain(R)
    ec, fc, wc = eng_c.energy_forces_strain(R)
    ec_ns, fc_ns = eng_c.energy_forces(R)
    if precision == "float64":
        assert abs(ec - ej) < 1e-10
        np.testing.assert_allclose(fc, fj, rtol=0, atol=1e-10)
        np.testing.assert_allclose(wc, wj, rtol=0, atol=1e-10)
        assert abs(ec_ns - ec) < 1e-12
        np.testing.assert_allclose(fc_ns, fc, rtol=0, atol=1e-12)
    else:
        assert abs(ec - ej) / len(atoms) < 1e-5
        np.testing.assert_allclose(fc, fj, rtol=1e-4, atol=5e-4)
        np.testing.assert_allclose(wc, wj, rtol=5e-4, atol=5e-3)
        assert abs(ec_ns - ec) / len(atoms) < 1e-6
        np.testing.assert_allclose(fc_ns, fc, rtol=1e-5, atol=1e-5)

    # Confirm bspline=True actually switches electrostatics away from Lagrange-4 PME in C++
    eng_pme = CpuSO3LR(params, statics, z, box, kernels="cpp",
                       pme_electrostatics=(1.5, 1.0), pme_dispersion=(1.5, 1.0), pme_bspline=False)
    e_pme, _ = eng_pme.energy_forces(R)
    assert abs(ec - e_pme) > 1e-5


@NEED_CPP
@CPU_ARCH
@pytest.mark.parametrize("pme_bspline", [False, True], ids=["pme", "p3m"])
def test_cpu_engine_cpp_multithreaded_pme(pme_bspline, monkeypatch):
    """Multi-threaded C++ PME/P3M (32^3 >= PME_FFT_SERIAL on 4 threads: bucketed spread,
    work-stealing Team FFT passes with plane fusion, and blocked gather) matches kernels='jax'
    on energy, forces, and per-axis strain."""
    import math
    from so3lr.flash.cpu import CpuSO3LR

    monkeypatch.setenv("SO3LR_CPU_THREADS", "4")
    monkeypatch.setenv("SO3LR_CPU_ATOMS_PER_THREAD", "1")
    monkeypatch.setenv("SO3LR_CPU_SOCKETS", "all")

    atoms = _water()
    R, box, z = atoms.get_positions(), np.asarray(atoms.cell[:]), atoms.get_atomic_numbers()
    params, statics = _params("so3lr-tauri-s-2606", "float64", LR)
    # 12.4 A / 0.4 A = 31 -> 32^3 = 32768 == PME_FFT_SERIAL -> multi-threaded FFT path (nt=4, fk=4)
    kw = dict(pme_electrostatics=(1.0, 0.4), pme_bspline=pme_bspline)
    eng_c = CpuSO3LR(params, statics, z, box, kernels="cpp", **kw)
    eng_j = CpuSO3LR(params, statics, z, box, kernels="jax", **kw)
    assert eng_c.team == 4 and math.prod(eng_c.meshes[0]) >= 32768

    ec, fc, wc = eng_c.energy_forces_strain(R)
    ej, fj, wj = eng_j.energy_forces_strain(R)
    assert abs(ec - ej) / len(atoms) < 1e-12, (ec, ej)
    np.testing.assert_allclose(fc, fj, rtol=0, atol=1e-10)
    np.testing.assert_allclose(wc, wj, rtol=0, atol=1e-10)

    ec_ns, fc_ns = eng_c.energy_forces(R)
    assert abs(ec_ns - ec) / len(atoms) < 1e-12
    np.testing.assert_allclose(fc_ns, fc, rtol=0, atol=1e-12)


@NEED_CPP
@CPU_ARCH
def test_cpu_engine_cpp_mixed_d32(monkeypatch):
    """Mixed-precision D32 C++ kernels (float32 model + float64 positions: GeoL0FwdD32,
    GeoXBwdD32, LrD32, PmeMeshD32, RowsF64) match float64 C++ references across PME, hybrid
    attention, and free-space far-field (FAR=true), match JAX on P3M mesh VJP, and satisfy
    strain finite differences."""
    import jax
    import jax.numpy as jnp
    from ase.io import read
    from so3lr.flash.cpu import CpuSO3LR

    atoms = _water()
    R, box, z = atoms.get_positions(), np.asarray(atoms.cell[:]), atoms.get_atomic_numbers()
    params32, statics32 = _params("so3lr-tauri-s-2606", "float32", LR)
    params64, statics64 = _params("so3lr-tauri-s-2606", "float64", LR)

    # 1. PME (Lagrange-4) in D32 vs float64 C++ reference + strain finite difference along axis 0
    monkeypatch.setenv("SO3LR_CPU_ATTN", "gather")
    pme_kw = dict(pme_electrostatics=(1.0, 1.0), pme_dispersion=(1.0, 1.0), position_dtype=np.float64)
    eng_c = CpuSO3LR(params32, statics32, z, box, kernels="cpp", **pme_kw)
    eng_64 = CpuSO3LR(params64, statics64, z, box, kernels="cpp", **pme_kw)
    assert eng_c.dtype == np.float32 and eng_c.position_dtype == np.float64

    ec, fc, wc = eng_c.energy_forces_strain(R)
    e64, f64, w64 = eng_64.energy_forces_strain(R)
    assert abs(ec - e64) / len(atoms) < 1e-4, (ec, e64)
    np.testing.assert_allclose(fc, f64, rtol=1e-3, atol=2e-3)
    np.testing.assert_allclose(wc, w64, rtol=2e-3, atol=2e-2)

    ec_ns, fc_ns = eng_c.energy_forces(R)
    assert abs(ec_ns - ec) / len(atoms) < 1e-6
    np.testing.assert_allclose(fc_ns, fc, rtol=1e-5, atol=1e-5)

    h = 1e-3
    sp, sm = np.array([1.0 + h, 1.0, 1.0]), np.array([1.0 - h, 1.0, 1.0])
    ep = eng_c.energy_forces(R * sp, box * sp[:, None])[0]
    em = eng_c.energy_forces(R * sm, box * sm[:, None])[0]
    fd0 = (ep - em) / (2.0 * h)
    assert abs(wc[0] - fd0) < 2e-2 * max(1.0, abs(fd0)), (wc[0], fd0)

    # 2. P3M (B-spline4) in D32: direct mesh + VJP parity against JAX (avoids redundant full-model JAX compile)
    p3m_kw = dict(pme_kw, pme_bspline=True)
    eng_p3m_c = CpuSO3LR(params32, statics32, z, box, kernels="cpp", **p3m_kw)
    eng_p3m_j = CpuSO3LR(params32, statics32, z, box, kernels="jax", **p3m_kw)
    L = np.diag(box).copy()
    Rj, Lj, epsj = jnp.asarray(R, jnp.float64), jnp.asarray(L, jnp.float64), jnp.zeros(3, jnp.float64)
    rng = np.random.default_rng(2)
    q = jnp.asarray(rng.normal(0.0, 0.3, len(atoms)), jnp.float32)
    wd = jnp.asarray(rng.uniform(0.5, 1.5, len(atoms)), jnp.float32)
    kerns = eng_p3m_c.pme_kernels(L)
    e3_c, g3_c = jax.jit(jax.value_and_grad(
        lambda r_, e_, q_, w_: eng_p3m_c._mesh_cpp(r_, Lj, e_, q_, w_, kerns, True, eng_p3m_c.meshes, eng_p3m_c._state["pme"]),
        argnums=(0, 1, 2, 3),
    ))(Rj, epsj, q, wd)
    e3_j, g3_j = jax.jit(jax.value_and_grad(
        lambda r_, e_, q_, w_: eng_p3m_j._mesh(r_, Lj, e_, q_, None, w_disp=w_, meshes=eng_p3m_j.meshes),
        argnums=(0, 1, 2, 3),
    ))(Rj, epsj, q, wd)
    assert abs(float(e3_c) - float(e3_j)) < 5e-5
    for name, a, b in zip(("R", "strain", "q", "w_disp"), g3_c, g3_j):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=5e-4, atol=5e-4, err_msg=name)

    # 3. Hybrid attention in D32 matches gather
    monkeypatch.setenv("SO3LR_CPU_ATTN", "hybrid")
    monkeypatch.setenv("SO3LR_ATTN_RANGES", "5")
    eng_h = CpuSO3LR(params32, statics32, z, box, kernels="cpp", **pme_kw)
    assert eng_h.hybrid is True
    eh, fh, wh = eng_h.energy_forces_strain(R)
    assert abs(eh - ec) / len(atoms) < 1e-5
    np.testing.assert_allclose(fh, fc, rtol=1e-4, atol=2e-4)
    np.testing.assert_allclose(wh, wc, rtol=5e-4, atol=2e-3)

    # 4. Free-space far-field (FAR=true, box=None, lr=1000.0) in D32 vs float64 C++ on 10-atom acetone
    monkeypatch.setenv("SO3LR_CPU_ATTN", "gather")
    acetone = read(DATA / "acetone.xyz")
    Ra, za = acetone.get_positions(), acetone.get_atomic_numbers()
    pf32, sf32 = _params("so3lr-tauri-s-2606", "float32", 1000.0)
    pf64, sf64 = _params("so3lr-tauri-s-2606", "float64", 1000.0)
    eng_fc = CpuSO3LR(pf32, sf32, za, None, position_dtype=np.float64, kernels="cpp")
    eng_f64 = CpuSO3LR(pf64, sf64, za, None, position_dtype=np.float64, kernels="cpp")
    assert eng_fc.far is True
    efc, ffc = eng_fc.energy_forces(Ra)
    ef64, ff64 = eng_f64.energy_forces(Ra)
    assert abs(efc - ef64) / len(acetone) < 1e-4
    np.testing.assert_allclose(ffc, ff64, rtol=1e-3, atol=2e-3)


def test_cpu_engine_spin_and_decoupled_equilibration_charge():
    """CpuSO3LR handles total_spin != 0 and decoupled equilibration_charge != total_charge,
    matching So3lrCalculator in float64."""
    from ase.io import read
    from so3lr import So3lrCalculator
    from so3lr.flash import cpp
    from so3lr.flash.cpu import CpuSO3LR

    atoms = read(DATA / "acetone.xyz")
    R, z = atoms.get_positions(), atoms.get_atomic_numbers()
    params, statics = _params("so3lr-tauri-s-2606", "float64", 12.0)

    # Single So3lrCalculator reference combining spin (multiplicity=2 -> total_spin=1)
    # and decoupled charge embedding (0.0) vs equilibration target (+1.0).
    ref = atoms.copy()
    ref.info = {"charge": 0, "multiplicity": 2}
    ref.calc = So3lrCalculator(
        model="so3lr-tauri-s-2606", lr_cutoff=12.0, dtype=np.float64,
        charge_embed_total_charge=0.0, charge_equilibration_total_charge=1.0,
    )
    e_ref, f_ref = ref.get_potential_energy(), ref.get_forces()

    fast_k = "cpp" if cpp.problem() is None else "jax"
    eng_both = CpuSO3LR(params, statics, z, None, total_charge=0.0, total_spin=1.0,
                        equilibration_charge=1.0, kernels=fast_k)
    _close(atoms, eng_both.energy_forces(R), (e_ref, f_ref))

    # Confirm both spin and equilibration_charge independently affect the result.
    e_no_spin, _ = CpuSO3LR(params, statics, z, None, total_charge=0.0, total_spin=0.0,
                            equilibration_charge=1.0, kernels=fast_k).energy_forces(R)
    e_no_eq, _ = CpuSO3LR(params, statics, z, None, total_charge=0.0, total_spin=1.0,
                          equilibration_charge=0.0, kernels=fast_k).energy_forces(R)
    assert abs(e_ref - e_no_spin) > 1e-4
    assert abs(e_ref - e_no_eq) > 1e-4


@NEED_CPP
def test_cpu_engine_cpp_non_pow2_pme_fallback(monkeypatch):
    """Non-power-of-two PME meshes on kernels='cpp' fall back cleanly to XLA FFTs and
    match kernels='jax' on energy, forces, and per-axis strain."""
    from so3lr.flash.cpu import CpuSO3LR

    atoms = _water()[:6].copy()
    R, box, z = atoms.get_positions(), np.asarray(atoms.cell[:]), atoms.get_atomic_numbers()
    params, statics = _params("so3lr-tauri-s-2606", "float64", LR)
    kw = dict(pme_electrostatics=(1.0, 1.0), pme_dispersion=(1.0, 1.0))
    eng_c = CpuSO3LR(params, statics, z, box, kernels="cpp", **kw)
    eng_j = CpuSO3LR(params, statics, z, box, kernels="jax", **kw)

    fallback_calls = []
    orig_mesh = eng_c._mesh

    def spy_mesh(*args, **kwargs):
        fallback_calls.append(kwargs.get("meshes"))
        return orig_mesh(*args, **kwargs)

    monkeypatch.setattr(eng_c, "_mesh", spy_mesh)
    eng_c.set_meshes(((6, 6, 6), (6, 6, 6)))
    eng_j.set_meshes(((6, 6, 6), (6, 6, 6)))

    ec, fc, wc = eng_c.energy_forces_strain(R)
    assert len(fallback_calls) >= 1, "expected XLA _mesh fallback for non-power-of-two mesh"
    ej, fj, wj = eng_j.energy_forces_strain(R)
    assert abs(ec - ej) / len(atoms) < 1e-12
    np.testing.assert_allclose(fc, fj, rtol=0, atol=1e-10)
    np.testing.assert_allclose(wc, wj, rtol=0, atol=1e-10)


def test_cpu_engine_validation_guards(monkeypatch):
    """CpuSO3LR validates position_dtype=float64 without x64, bad kernels, bad SO3LR_CPU_ATTN,
    and passing a box to a free-space engine."""
    import jax
    from so3lr.flash import cpp
    from so3lr.flash.cpu import CpuSO3LR

    atoms = _water()[:6].copy()
    R, box, z = atoms.get_positions(), np.asarray(atoms.cell[:]), atoms.get_atomic_numbers()
    params, statics = _params("so3lr-tauri-s-2606", "float32", LR)

    # position_dtype=float64 without JAX x64
    with jax.enable_x64(False):
        with pytest.raises(ValueError, match="requires JAX x64"):
            CpuSO3LR(params, statics, z, box, position_dtype=np.float64, kernels="jax")

    # bad kernels string
    with pytest.raises(ValueError, match="kernels must be auto, cpp or jax"):
        CpuSO3LR(params, statics, z, box, kernels="invalid")

    # bad SO3LR_CPU_ATTN (only checked on C++ path)
    if cpp.problem() is None:
        monkeypatch.setenv("SO3LR_CPU_ATTN", "bogus")
        with pytest.raises(ValueError, match="SO3LR_CPU_ATTN"):
            CpuSO3LR(params, statics, z, box, kernels="cpp")
        monkeypatch.delenv("SO3LR_CPU_ATTN")

    # box passed to a free-space engine
    free_eng = CpuSO3LR(params, statics, z, None, kernels="jax")
    with pytest.raises(ValueError, match="free space"):
        free_eng.energy_forces(R, box=box)
