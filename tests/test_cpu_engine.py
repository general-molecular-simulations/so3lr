"""The CPU engine (``so3lr.flash.cpu``) against the neighbour-list model (So3lrEngine's standard
way), float64 on the CPU: energy, forces and dE/d(strain) for the default, large and legacy
models (the small one: the default's widths and C++ kernels, one layer fewer), periodic (real
space and PME) and in free space (12 and 1000 A), mixed elements with a charge, contacts at
the descriptor floor, and rows that widen."""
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


def _molecule():
    from ase.io import read
    a = read(DATA / "ac.xyz", index=0)
    a.pbc = False
    a.cell = np.zeros((3, 3))
    return a


def _cpu(atoms, model=None, lr=LR, charge=0.0, pme=False, kernels="jax"):
    from so3lr.flash.cpu import CpuSO3LR
    from so3lr.flash.loader import load_params
    params, statics = load_params(model, precision="float64", lr_cutoff=lr)
    box = np.asarray(atoms.cell[:]) if atoms.pbc.any() else None
    kw = dict(pme_electrostatics=(1.0, 1.0), pme_dispersion=(1.0, 1.0)) if pme else {}
    eng = CpuSO3LR(params, statics, atoms.get_atomic_numbers(), box, total_charge=charge, kernels=kernels, **kw)
    assert eng.kernels == kernels
    return eng


def _kernels():
    """The CPU engine's kernels to test: jnp, and the C++ ones where they build."""
    from so3lr.flash import cpp
    return ["jax", pytest.param("cpp", marks=pytest.mark.skipif(cpp.problem() is not None, reason=str(cpp.problem())))]


KERNELS = _kernels()


def _standard(atoms, model=None, lr=LR, charge=0.0, pme=False):
    """So3lrEngine's standard way (neighbour lists): (energy, forces), evaluated once per geometry
    and settings (a test's jax and cpp cases share it; the forces read-only)."""
    box = np.asarray(atoms.cell[:]) if atoms.pbc.any() else None
    return _standard_once(tuple(int(v) for v in atoms.get_atomic_numbers()), atoms.get_positions().tobytes(),
                          None if box is None else box.tobytes(), model, lr, charge, pme)


@functools.cache
def _standard_once(z, R, box, model, lr, charge, pme):
    from so3lr import So3lrEngine
    eng = So3lrEngine(np.asarray(z), model=model, charge=charge, precision="float64",
                      lr_cutoff=lr, engine="standard", **(PME if pme else {}))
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
@pytest.mark.parametrize("model,kernels", [(m, "jax") for m in (None, "so3lr-tauri-l-2606", "so3lr")]
                         + [pytest.param(m, "cpp", marks=KERNELS[1].marks)
                            for m in (None, "so3lr-tauri-l-2606", "so3lr", "so3lr-tauri-s-2606")])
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


@pytest.mark.parametrize("kernels", KERNELS)
@pytest.mark.parametrize("pme", [False, True])
def test_cpu_engine_strain_follows_the_energy(pme, kernels):
    """dE/d(strain) per axis (positions and box scaled together) against finite differences
    of the engine's energy. With the C++ kernels energy_forces runs its own compiled call, which
    does not differentiate by the strain (the PME meshes skip their virial sums): the same energy
    and forces as energy_forces_strain's call, on the engine's box and on a strained one."""
    atoms = _water()
    eng = _cpu(atoms, pme=pme, kernels=kernels)
    R, box = atoms.get_positions(), np.asarray(atoms.cell[:])
    _, _, strain = eng.energy_forces_strain(R)
    h = 1e-5
    for a in range(3):
        s = np.ones(3)
        s[a] += h
        ep = eng.energy_forces(R * s, box * s[:, None])[0]
        s[a] -= 2 * h
        em = eng.energy_forces(R * s, box * s[:, None])[0]
        assert abs(strain[a] - (ep - em) / (2 * h)) < 1e-5 * max(1.0, abs(strain[a])), (a, strain[a], (ep - em) / (2 * h))
    if kernels == "cpp":
        for s in (np.ones(3), np.array([1.01, 0.99, 1.02])):
            e0, f0, st = eng.energy_forces_strain(R * s, box * s[:, None])
            e1, f1 = eng.energy_forces(R * s, box * s[:, None])
            assert abs(e1 - e0) <= 1e-13 * abs(e0), (e1, e0)
            assert np.abs(f1 - f0).max() <= 1e-13 * np.abs(f0).max()
            assert np.abs(st).max() > 0
        K = eng.K["sr"]
        assert K in eng._calls and (K, False) in eng._calls     # each call compiled once, apart


@pytest.mark.parametrize("kernels", KERNELS)
def test_cpu_engine_mixed_elements_and_charge(kernels):
    """Five elements and a charge of -1: the layer-0 element-pair tables, the charge embedding
    and equilibration."""
    atoms = _water()
    z = atoms.get_atomic_numbers()
    o, h = np.flatnonzero(z == 8), np.flatnonzero(z == 1)
    z[o[::9][:5]] = 16
    z[o[4::9][:4]] = 7
    z[h[::23][:5]] = 9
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


@pytest.mark.parametrize("kernels", KERNELS)
def test_cpu_engine_rows_widen(kernels):
    """Rows sized at one density, then the box and atoms 10% closer together: the rows widen
    (one more build) and the result is still so3lr's."""
    atoms = _water()
    eng = _cpu(atoms, lr=5.5, kernels=kernels)
    eng.energy_forces(atoms.get_positions())
    builds, K = eng.builds, dict(eng.K)
    box, R = np.asarray(atoms.cell[:]) * 0.9, atoms.get_positions() * 0.9
    e, f = eng.energy_forces(R, box)
    assert eng.builds > builds and any((eng.K[w] or 0) > (K[w] or 0) for w in ("sr", "lr"))
    dense = atoms.copy()
    dense.set_cell(box)
    dense.set_positions(R)
    _close(dense, (e, f), _standard(dense, lr=5.5))


@pytest.mark.parametrize("kernels", KERNELS[1:])
def test_cpu_engine_atoms_in_spatial_order(kernels):
    """Atoms shuffled, the engine keeping them in its own order: the same energy, forces (in the
    caller's order) and strain as without the reordering (float64, to rounding)."""
    from so3lr.flash.cpu import CpuSO3LR
    from so3lr.flash.loader import load_params
    atoms = _water()
    order = np.random.default_rng(3).permutation(len(atoms))
    atoms = atoms[order]
    params, statics = load_params(None, precision="float64", lr_cutoff=LR)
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


@pytest.mark.parametrize("case", ["cells", "mixed", "sparse", "free"])
def test_cpu_engine_cpp_long_range_cell_grid(case):
    """The C++ long range finds its own pairs on a cell grid (cells half the cutoff wide, each
    pair once by the half shell; a box side under 2.5 cutoffs by the minimum image; few atoms in
    a large box: wider cells): on each kind of geometry its energy and its gradients (positions,
    strain, charges, alpha and C6 ratios) are the jnp long range's on the k-d tree's rows."""
    import jax
    import jax.numpy as jnp
    from ase.io import read
    from so3lr.flash import cpp
    from so3lr.flash.cpu import CpuSO3LR
    from so3lr.flash.loader import load_params
    if cpp.problem() is not None:
        pytest.skip(str(cpp.problem()))
    atoms, lr = {"cells": (read(DATA / "water_1536.xyz"), 6.0),
                 "mixed": (read(DATA / "water_1536.xyz").repeat((1, 1, 2)), 10.0),
                 "sparse": (_boxed_cluster(100, 150.0), 10.0),
                 "free": (_boxed_cluster(100), 12.0)}[case]
    rng = np.random.default_rng(1)
    n = len(atoms)
    R = atoms.get_positions() + rng.normal(0, 0.02, (n, 3))
    periodic = case != "free"
    if periodic:                       # some atoms outside the box (MD does not wrap)
        R[::5] += np.diag(atoms.cell[:]) * rng.integers(-1, 2, (len(R[::5]), 3))
    params, statics = load_params(None, precision="float64", lr_cutoff=lr)
    box = np.asarray(atoms.cell[:]) if periodic else None
    ej = CpuSO3LR(params, statics, atoms.get_atomic_numbers(), box, kernels="jax")
    ec = CpuSO3LR(params, statics, atoms.get_atomic_numbers(), box, kernels="cpp")
    L = None if box is None else np.diag(box).copy()
    _, rows = ej.rows(R, L)
    Lj = None if L is None else jnp.asarray(L)

    def e_jnp(R, eps, q, a0, c6):
        _, r, ok = ej._geometry(R * (1 + eps), *rows, None if Lj is None else Lj * (1 + eps), ej.rc_lr)
        return ej._long_range(r, ok, rows[0], q, a0, c6)

    def e_cpp(R, eps, q, a0, c6):
        m = ec.m
        return ec._cpp_lr(R, eps, jnp.zeros(3) if Lj is None else Lj, q, m.alphas[ec.z - 1] * a0, m.c6tab[ec.z - 1] * c6)
    args = (jnp.asarray(R), jnp.zeros(3), jnp.asarray(rng.normal(0, 0.3, n)), jnp.asarray(rng.uniform(0.8, 1.2, n)),
            jnp.asarray(rng.uniform(0.8, 1.2, n)))
    ej_, gj = jax.jit(jax.value_and_grad(e_jnp, argnums=range(5)))(*args)
    ec_, gc = jax.jit(jax.value_and_grad(e_cpp, argnums=range(5)))(*args)
    assert abs(float(ec_) - float(ej_)) <= 1e-12 * abs(float(ej_)), (float(ec_), float(ej_))
    for name, a, b in zip(("R", "strain", "q", "alpha", "C6"), gc, gj):
        a, b = np.asarray(a), np.asarray(b)
        assert np.abs(a - b).max() <= 1e-11 * np.abs(b).max(), (name, np.abs(a - b).max(), np.abs(b).max())


@pytest.mark.parametrize("case", ["periodic", "small", "free"])
def test_cpu_engine_cpp_attention_schedule(case, monkeypatch):
    """The colour attention's pair schedule (rows.cc, sched.h) for any thread count and colours per
    axis: every pair of the rows exactly once, as its lower atom's slot, and no atom written by two
    blocks of one colour (what lets the threads write both atoms' sums without atomics)."""
    from so3lr.flash import cpp
    if cpp.problem() is not None:
        pytest.skip(str(cpp.problem()))
    from ase.io import read
    atoms = {"periodic": lambda: read(DATA / "water_1536.xyz"), "small": _water,
             "free": lambda: _boxed_cluster(200)}[case]()
    monkeypatch.setenv("SO3LR_CPU_ATTN", "colour")
    eng = _cpu(atoms, kernels="cpp")
    lib = eng._lib
    R = atoms.get_positions()
    L = np.diag(np.asarray(atoms.cell[:])).copy() if atoms.pbc.any() else None
    nbr, _, rev, _, cnt = (np.ascontiguousarray(v, np.int32) for v in eng.rows(R, L)[0])
    n, K = nbr.shape
    S = int(lib.so3lr_sched_size(n, K))
    Rd = np.ascontiguousarray(R, np.float64)
    box = None if L is None else np.ascontiguousarray(L, np.float64)
    colours = set()
    for threads in (1, 8, 48):
        for k in ("", "1", "2", "3", "4"):
            monkeypatch.setenv("SO3LR_ATTN_K", k)
            s = np.full(S, -7, np.int32)
            npairs = lib.so3lr_sched(Rd.ctypes.data, n, None if box is None else box.ctypes.data, float(eng.rc),
                                     nbr.ctypes.data, cnt.ctypes.data, rev.ctypes.data, K, threads, s.ctypes.data, S)
            assert npairs == int(((nbr > np.arange(n)[:, None]) & (np.arange(K)[None] < cnt[:, None])).sum())
            assert lib.so3lr_sched_check(s.ctypes.data, S, n, K, nbr.ctypes.data, cnt.ctypes.data,
                                         rev.ctypes.data) == 0, (threads, k)
            colours.add(int(s[1]))
    assert max(colours) > 1


@pytest.mark.parametrize("case", ["periodic", "small", "free"])
def test_cpu_engine_cpp_attention_halo_schedule(case, monkeypatch):
    """The halo attention's schedule (rows.cc, sched.h) for any number of threads and ranges per
    thread: every pair once, from its lower atom, the partner's halo row (partner in another range)
    one of the computing range's, added up by the partner's range; each thread's run of ranges
    the gather path's run of chunks."""
    from so3lr.flash import cpp
    if cpp.problem() is not None:
        pytest.skip(str(cpp.problem()))
    from ase.io import read
    atoms = {"periodic": lambda: read(DATA / "water_1536.xyz"), "small": _water,
             "free": lambda: _boxed_cluster(200)}[case]()
    monkeypatch.setenv("SO3LR_CPU_ATTN", "halo")
    eng = _cpu(atoms, kernels="cpp")
    lib = eng._lib
    R = atoms.get_positions()
    L = np.diag(np.asarray(atoms.cell[:])).copy() if atoms.pbc.any() else None
    nbr, _, rev, _, cnt = (np.ascontiguousarray(v, np.int32) for v in eng.rows(R, L)[0])
    n, K = nbr.shape
    S = int(lib.so3lr_sched_size(n, K))
    Rd = np.ascontiguousarray(R, np.float64)
    box = None if L is None else np.ascontiguousarray(L, np.float64)
    rows = set()
    for threads, rpt in ((1, "1"), (1, ""), (3, ""), (8, "2"), (48, ""), (48, "3")):
        monkeypatch.setenv("SO3LR_ATTN_RPT", rpt)
        s = np.full(S, -7, np.int32)
        npairs = lib.so3lr_sched(Rd.ctypes.data, n, None if box is None else box.ctypes.data, float(eng.rc),
                                 nbr.ctypes.data, cnt.ctypes.data, rev.ctypes.data, K, threads, s.ctypes.data, S)
        assert npairs == int(((nbr > np.arange(n)[:, None]) & (np.arange(K)[None] < cnt[:, None])).sum())
        runs = min(threads, -(-n // 8))                   # whole chunks of 8 atoms a run (sched.h)
        assert s[0] == 0x53434832 and s[1] % runs == 0 and s[1] // s[5] == runs, s[:6]
        assert lib.so3lr_sched_check(s.ctypes.data, S, n, K, nbr.ctypes.data, cnt.ctypes.data,
                                     rev.ctypes.data) == 0, (threads, rpt)
        rows.add(int(s[2]))
    assert min(rows) == 0 and max(rows) > 0               # one range: no halo rows; more: some


def test_cpu_engine_cpp_attention_paths_agree(monkeypatch):
    """The gather (keeping the filters for its backward), colour and halo attention kernels
    (forced; each on the engine's threads; the halo path also with more atom ranges than threads,
    so that some pairs go through halo rows), periodic water: the same energy, forces and strain to
    rounding (the order of the sums differs). The gather path building the filters again:
    test_cpu_engine_cpp_attention_keep_none_calls_independent."""
    from so3lr.flash import cpp
    if cpp.problem() is not None:
        pytest.skip(str(cpp.problem()))
    atoms = _water()
    out = {}
    for mode, ranges, keep in (("gather", "", "filters"), ("colour", "", ""), ("halo", "", ""), ("halo", "5", "")):
        monkeypatch.setenv("SO3LR_CPU_ATTN", mode)
        monkeypatch.setenv("SO3LR_ATTN_RANGES", ranges)
        monkeypatch.setenv("SO3LR_ATTN_KEEP", keep)
        eng = _cpu(atoms, kernels="cpp")
        assert eng._attn_colour == (mode != "gather")
        out[mode + ranges] = eng.energy_forces_strain(atoms.get_positions())
    e0, f0, s0 = out["gather"]
    for mode in ("colour", "halo", "halo5"):
        e1, f1, s1 = out[mode]
        assert abs(e1 - e0) / len(atoms) < 1e-12, mode
        assert np.abs(f1 - f0).max() <= 1e-11 * np.abs(f0).max(), mode
        assert np.abs(s1 - s0).max() <= 1e-11 * np.abs(s0).max(), mode


def test_cpu_engine_cpp_attention_keep_none_calls_independent(monkeypatch):
    """The gather path keeping no filters (B2 builds them and keeps a thread's ring of its recent
    builds for B3's sums, attn.cc's b3_qk_chunk): on many threads, a call after calls at other
    positions (and another engine's) gives the jnp engine's energy, forces and strain at its own
    positions (a ring row of an earlier call or layer would give O(1) errors)."""
    from so3lr.flash import cpp
    if cpp.problem() is not None:
        pytest.skip(str(cpp.problem()))
    monkeypatch.setenv("SO3LR_CPU_ATTN", "gather")
    monkeypatch.setenv("SO3LR_ATTN_KEEP", "none")
    monkeypatch.setenv("SO3LR_CPU_ATOMS_PER_THREAD", "1")
    atoms = _water()
    R0 = atoms.get_positions()
    R1 = R0 + np.random.default_rng(5).normal(0, 0.03, R0.shape)
    other = _cpu(_molecule(), kernels="cpp")
    other.energy_forces_strain(_molecule().get_positions())
    eng = _cpu(atoms, kernels="cpp")
    for R in (R0, R1, R0):
        e1, f1, s1 = eng.energy_forces_strain(R)
    e0, f0, s0 = _cpu(atoms, kernels="jax").energy_forces_strain(R0)
    assert abs(e1 - e0) / len(atoms) < 1e-12
    assert np.abs(f1 - f0).max() <= 1e-11 * np.abs(f0).max()
    assert np.abs(s1 - s0).max() <= 1e-11 * np.abs(s0).max()


def _team_and_filters(atoms):
    """What an engine for atoms (the default model) is traced with, without building one: its
    team's threads (cpu.team, the environment as it is now) and the gather path's keep width a
    pair when it keeps the filters (2F, F the features: engine.model_widths)."""
    from so3lr.flash import cpu
    from so3lr.flash.engine import model_widths
    from so3lr.flash.loader import load_params
    params, statics = load_params(None, precision="float64", lr_cutoff=LR)
    return cpu.team(len(atoms))[0], 2 * model_widths(params, statics)[0]


def test_cpu_engine_cpp_attention_keep_at_run_time(monkeypatch):
    """The gather path's keep choice made per call (an engine whose teams differ in it: attn.cc's
    run-time keep buffer, KEEP_RUN): calls on a team that keeps the filters and on one that builds
    them again, from one compiled program, give the fixed choices' energy, forces and strain (to
    rounding), and each ran its team's choice."""
    import os
    from so3lr.flash import cpp
    from so3lr.flash.cpu import CpuSO3LR
    if cpp.problem() is not None:
        pytest.skip(str(cpp.problem()))
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if cores < 2:
        pytest.skip("one CPU")
    atoms = _water()
    R = atoms.get_positions()
    monkeypatch.setenv("SO3LR_CPU_ATTN", "gather")
    monkeypatch.setenv("SO3LR_CPU_ATOMS_PER_THREAD", "1")
    monkeypatch.setenv("SO3LR_CPU_SOCKETS", "all")
    out = {}
    for keep in ("filters", "none"):
        monkeypatch.setenv("SO3LR_ATTN_KEEP", keep)
        out[keep] = _cpu(atoms, kernels="cpp").energy_forces_strain(R)
    monkeypatch.delenv("SO3LR_ATTN_KEEP")
    plan = {}
    monkeypatch.setattr(CpuSO3LR, "_keep_plan", lambda self: plan)
    full, wide = _team_and_filters(atoms)
    k = max(1, full // 2)
    if k == full:
        pytest.skip("one thread")
    plan.update({full: wide, k: 0})          # the full team keeps the filters, k none
    eng = _cpu(atoms, kernels="cpp")
    lib = eng._lib
    calls = lambda: (lib.so3lr_attn_keep_calls(0), lib.so3lr_attn_keep_calls(1))
    for team, keep, ran in ((full, "filters", 0), (k, "none", 1), (full, "filters", 0)):
        eng._set_team(team)
        c0 = calls()
        e1, f1, s1 = eng.energy_forces_strain(R)
        c1 = calls()
        assert c1[ran] > c0[ran] and c1[1 - ran] == c0[1 - ran], (team, c0, c1)
        e0, f0, s0 = out[keep]
        assert abs(e1 - e0) / len(atoms) < 1e-12, (team, keep)
        assert np.abs(f1 - f0).max() <= 1e-11 * np.abs(f0).max(), (team, keep)
        assert np.abs(s1 - s0).max() <= 1e-11 * np.abs(s0).max(), (team, keep)


def test_cpu_engine_cpp_attention_keep_fixed_after_tuning(monkeypatch):
    """An engine whose two timed teams differ in the gather path's keep choice (the run-time keep
    buffer) makes its layers again with the chosen team's fixed buffer once the teams are timed
    (CpuSO3LR._fix_keep): the calls after give the same energy and forces as before, from a new
    compiled program, and run the chosen team's choice."""
    import os
    from so3lr.flash import cpp
    from so3lr.flash import cpu as cpu_mod
    from so3lr.flash.cpu import CpuSO3LR
    if cpp.problem() is not None:
        pytest.skip(str(cpp.problem()))
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if cores < 2:
        pytest.skip("one CPU")
    atoms = _water()
    R = atoms.get_positions()
    monkeypatch.setenv("SO3LR_CPU_ATTN", "gather")
    monkeypatch.setenv("SO3LR_CPU_ATOMS_PER_THREAD", "1")
    monkeypatch.setenv("SO3LR_CPU_SOCKETS", "all")
    full, wide = _team_and_filters(atoms)
    k = max(1, full // 2)
    if k == full:
        pytest.skip("one thread")
    # the full team and k timed against each other (cpu.team's other); timed, the full team keeps
    # the filters, k none; then the team the timing chose
    team0 = cpu_mod.team
    monkeypatch.setattr(cpu_mod, "team", lambda n: (lambda w, t, o, c: (w, t, max(1, w // 2), c))(*team0(n)))
    monkeypatch.setattr(CpuSO3LR, "_keep_plan", lambda self: (
        {full: wide, k: 0} if self._tuning is not None else {self.team: wide if self.team == full else 0}))
    eng = _cpu(atoms, kernels="cpp")
    assert eng._tuning is not None and eng._other == k and eng._keep_mixed
    lib = eng._lib
    e0, f0 = eng.energy_forces(R)
    for _ in range(20):
        if eng._tuning is None:
            break
        eng.energy_forces(R)
    assert eng._tuning is None and eng.team in (full, k) and not eng._keep_mixed
    ran = 0 if eng.team == full else 1
    c0 = (lib.so3lr_attn_keep_calls(0), lib.so3lr_attn_keep_calls(1))
    e1, f1 = eng.energy_forces(R)
    c1 = (lib.so3lr_attn_keep_calls(0), lib.so3lr_attn_keep_calls(1))
    assert c1[ran] > c0[ran] and c1[1 - ran] == c0[1 - ran], (eng.team, c0, c1)
    assert abs(e1 - e0) / len(atoms) < 1e-12
    assert np.abs(f1 - f0).max() <= 1e-11 * np.abs(f0).max()


def test_cpu_engine_cpp_attention_keep_timed(monkeypatch):
    """A team timed with both keep modes (CpuSO3LR._keep_plan's pairs, one team twice; _tune):
    the timed calls run each mode on the run-time buffer, the choice is then fixed, and every call
    gives the same energy and forces to rounding."""
    import os
    from so3lr.flash import cpp
    from so3lr.flash.cpu import CpuSO3LR
    if cpp.problem() is not None:
        pytest.skip(str(cpp.problem()))
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if cores < 2:
        pytest.skip("one CPU")
    atoms = _water()
    R = atoms.get_positions()
    monkeypatch.setenv("SO3LR_CPU_ATTN", "gather")
    monkeypatch.setenv("SO3LR_CPU_ATOMS_PER_THREAD", "1")
    monkeypatch.setenv("SO3LR_CPU_SOCKETS", "all")
    monkeypatch.delenv("SO3LR_ATTN_KEEP", raising=False)
    full, wide = _team_and_filters(atoms)
    monkeypatch.setattr(CpuSO3LR, "_keep_plan", lambda self: (
        [(full, 0), (full, wide)] if self._tuning is not None else [(self.team, self._keep_fixed)]))
    eng = _cpu(atoms, kernels="cpp")
    assert eng._tuning is not None and eng._cands == [(full, 0), (full, wide)] and eng._keep_mixed
    lib = eng._lib
    calls = lambda: (lib.so3lr_attn_keep_calls(0), lib.so3lr_attn_keep_calls(1))
    c0 = calls()
    e0, f0 = eng.energy_forces(R)
    for _ in range(20):
        if eng._tuning is None:
            break
        e1, f1 = eng.energy_forces(R)
        assert abs(e1 - e0) / len(atoms) < 1e-12 and np.abs(f1 - f0).max() <= 1e-11 * np.abs(f0).max()
    c1 = calls()
    assert eng._tuning is None and c1[0] > c0[0] and c1[1] > c0[1], (c0, c1)   # both modes timed
    assert set(eng.team_times) == {(full, "none"), (full, "filters")} and not eng._keep_mixed
    ran = 0 if eng._keep_fixed else 1
    e2, f2 = eng.energy_forces(R)
    c2 = calls()
    assert c2[ran] > c1[ran] and c2[1 - ran] == c1[1 - ran], (eng._keep_fixed, c1, c2)
    assert abs(e2 - e0) / len(atoms) < 1e-12 and np.abs(f2 - f0).max() <= 1e-11 * np.abs(f0).max()


def test_cpu_engine_cpp_kernel_server(monkeypatch):
    """The kernels on the library's own thread (serial.cc's server, SO3LR_CPU_SERIAL=server; the
    default for large systems) give the energy, forces and strain of the kernels called directly,
    PME's mesh included; auto takes the server from cpp.SERVER_ATOMS atoms on."""
    from so3lr.flash import cpp
    if cpp.problem() is not None:
        pytest.skip(str(cpp.problem()))
    assert not cpp.use_server(cpp.SERVER_ATOMS - 1, 8) and cpp.use_server(cpp.SERVER_ATOMS, 8)
    assert not cpp.use_server(cpp.SERVER_ATOMS, 1)
    assert cpp.use_server(cpp.SUBSET_SERVER_ATOMS, 8, True) and not cpp.use_server(cpp.SUBSET_SERVER_ATOMS - 1, 8, True)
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


@pytest.mark.parametrize("pme", [False, True])
def test_so3lr_engine_on_the_cpu_engine(pme):
    """So3lrEngine(engine="cpu") gives the standard way's energy and forces, and keeps its CPU
    engine across calls in the same box (mixed precision: to float32 rounding)."""
    from so3lr import So3lrEngine
    from so3lr.flash import cpp
    if cpp.problem() is not None:           # engine="cpu" runs the C++ kernels, as --engine cpu does
        pytest.skip(str(cpp.problem()))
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
    # the rows sized once each (short and long range; the C++ long range has none), no rebuild
    inner = cpu._flash.engine.cpu           # SinglePoints' CpuEngine's CpuSO3LR
    assert inner.builds == (1 if inner.kernels == "cpp" else 2)


def test_so3lr_engine_cpu_box_changes():
    """So3lrEngine(engine="cpu") works out the PME meshes once per box: a box a little larger with
    the same meshes keeps its CPU engine, one whose meshes differ builds it again (and so does the
    way back); each call gives what a new engine gives for that box."""
    from so3lr import So3lrEngine
    from so3lr.flash import cpp
    from so3lr.flash.engine import pme_mesh_shape
    if cpp.problem() is not None:
        pytest.skip(str(cpp.problem()))
    atoms = _water()
    z, R0, box0 = atoms.get_atomic_numbers(), atoms.get_positions(), np.asarray(atoms.cell[:])
    kw = dict(lr_cutoff=LR, precision="float64", **PME)
    meshes = {s: pme_mesh_shape(np.diag(box0) * s, PME["kspace_spacing"]) for s in (1.0, 1.002, 1.4)}
    assert meshes[1.0] == meshes[1.002] and meshes[1.4] != meshes[1.0]
    eng = So3lrEngine(z, engine="cpu", **kw)
    built = []
    for s in (1.0, 1.002, 1.4, 1.0):
        e, f = eng(R0 * s, box0 * s)
        built.append(eng._flash.engine.cpu)     # (kept: an id could be reused once the engine is freed)
        e_ref, f_ref = So3lrEngine(z, engine="cpu", **kw)(R0 * s, box0 * s)
        assert abs(e - e_ref) <= 1e-10 * abs(e_ref), (s, e, e_ref)
        assert np.abs(f - f_ref).max() <= 1e-10 * np.abs(f_ref).max(), s
    assert built[0] is built[1] and built[2] is not built[1] and built[3] is not built[2]


def test_so3lr_engine_cpu_refuses_ewald():
    from so3lr import So3lrEngine
    atoms = _water()
    eng = So3lrEngine(atoms.get_atomic_numbers(), engine="cpu", lr_cutoff=LR, kspace_electrostatics="ewald")
    with pytest.raises(ValueError, match="CPU engine cannot run"):
        eng(atoms.get_positions(), np.asarray(atoms.cell[:]))


@pytest.mark.parametrize("case", ["water pme", "molecule charge"])
def test_cpu_engine_cpp_glue_kernels(case, monkeypatch):
    """The per-atom glue between the C++ kernels as C++ kernels too (SO3LR_CPU_GLUE: the heads
    with the charge equilibration, the post blocks' folded edges, the layers' slot cotangents
    added in the geometry's backward, each PME mesh whole) gives XLA's glue's energy, forces and
    strain (float64: to rounding)."""
    from so3lr.flash import cpp
    if cpp.problem() is not None:
        pytest.skip(str(cpp.problem()))
    atoms, charge, pme, lr = (_water(), 0.0, True, LR) if case == "water pme" else (_molecule(), -1.0, False, 12.0)
    out = {}
    for glue in ("", "heads,post,geo,pme", "heads,post,geo,pme,fuse"):
        monkeypatch.setenv("SO3LR_CPU_GLUE", glue)
        eng = _cpu(atoms, lr=lr, charge=charge, pme=pme, kernels="cpp")
        if glue:
            assert eng._cpp_heads is not None and eng._cpp_postx is not None and eng._geo_copies > 1
            assert bool(eng._cpp_pme) == pme
            # fuse: the post blocks with the projections and the heads, the geometry with layer 0
            fused = (eng._cpp_postproj, eng._cpp_postheads, eng._cpp_geol0)
            assert all(f is not None for f in fused) if "fuse" in glue else all(f is None for f in fused)
        out[glue] = eng.energy_forces_strain(atoms.get_positions())
    (e0, f0, s0), *rest = out.values()
    for e1, f1, s1 in rest:
        assert abs(e1 - e0) <= 1e-12 * abs(e0), (e1, e0)
        assert np.abs(f1 - f0).max() <= 1e-11 * np.abs(f0).max()
        assert np.abs(s1 - s0).max() <= 1e-11 * np.abs(s0).max()


def test_cpu_engine_cpp_cutoff_weight_inside_the_cutoff():
    """Pairs just inside the short-range cutoff keep a positive cutoff weight in float32 (the
    kernels take a zero weight for an absent pair, without gradient): the expanded polynomial
    cancels there, to zero or below without fused multiply-adds (-mno-avx, 1e-3 eV/A of force lost
    on ala4) and closer in with them; and float32 forces of such pairs follow float64's."""
    import jax.numpy as jnp
    from so3lr.flash import cpp
    from so3lr.flash.cpu import CpuSO3LR
    from so3lr.flash.loader import load_params
    if cpp.problem() is not None:
        pytest.skip(str(cpp.problem()))
    # isolated O-H pairs (100 A apart: no other partners), distances from 0.03 A to 1e-4 A inside
    rc = float(load_params(None, precision="float32", lr_cutoff=12.0)[1]["cutoff"])
    gaps = np.geomspace(0.03, 1e-4, 40)
    R = np.zeros((2 * len(gaps), 3))
    R[0::2, 0] = 100.0 * np.arange(len(gaps))
    R[1::2] = R[0::2]
    R[1::2, 0] += rc - gaps
    z = np.tile([8, 1], len(gaps))
    out = {}
    for prec in ("float32", "float64"):
        params, statics = load_params(None, precision=prec, lr_cutoff=12.0)
        eng = CpuSO3LR(params, statics, z, None, kernels="cpp")
        sr, _ = eng.rows(R, None)
        geo = eng._cpp_geo(jnp.asarray(R), jnp.zeros(3), sr[0], sr[4], sr[2])
        ce, rr = np.asarray(geo[0]), np.asarray(geo[-1])
        inside = (rr > 0) & (rr < rc)
        assert inside.sum() == 2 * len(gaps)                  # both slots of every pair
        assert (ce[inside] > 0).all(), (prec, rr[inside][ce[inside] <= 0])
        out[prec] = eng.energy_forces(R)[1]
    f32, f64 = out["float32"], out["float64"]          # (3e-4 eV/A here, with or without FMA)
    assert np.abs(f32 - f64).max() <= 1e-3, np.abs(f32 - f64).max()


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


@pytest.mark.parametrize("serial", ["off", "server"])
def test_cpu_engine_run_time_team(serial, monkeypatch):
    """Calls on a run-time team (serial.cc's: the kernels traced with more threads) give an
    engine traced with that team's energy, forces and strain, forces only and with the strain,
    and after the team goes down and up again; the halo attention too. To rounding: in float64
    the same engine's calls already differ in the last bits from call to call, before this test's
    run-time teams too (water_64 with PME: forces up to ~5e-15 eV/A, strain ~1e-13 eV apart),
    the float32 model's 1.5k water not (the same bits on 96, 48 and 24 threads)."""
    import os
    from so3lr.flash import cpp
    if cpp.problem() is not None:
        pytest.skip(str(cpp.problem()))
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if cores < 2:
        pytest.skip("one CPU")
    atoms = _water()
    R = atoms.get_positions()
    monkeypatch.setenv("SO3LR_CPU_SERIAL", serial)
    monkeypatch.setenv("SO3LR_CPU_ATOMS_PER_THREAD", "1")
    monkeypatch.setenv("SO3LR_CPU_SOCKETS", "all")
    for attn in ("auto", "halo"):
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
        monkeypatch.setenv("SO3LR_CPU_THREADS", str(k))
        ref = _cpu(atoms, pme=True, kernels="cpp")
        assert ref.workers == k
        b_k = ref.energy_forces_strain(R) + ref.energy_forces(R)
        for x, y in ((a_k, b_k), (a_back, a_full)):
            (e1, f1, s1, e1b, f1b), (e2, f2, s2, e2b, f2b) = x, y
            for a, b in ((e1, e2), (e1b, e2b)):
                assert abs(a - b) / len(atoms) < 1e-12, (attn, full, k, a, b)
            for a, b in ((f1, f2), (f1b, f2b), (s1, s2)):
                assert np.abs(a - b).max() <= 1e-11 * np.abs(b).max(), (attn, full, k)
