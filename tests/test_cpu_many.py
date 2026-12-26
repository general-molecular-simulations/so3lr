"""so3lr.flash.many: the workers' CPU sets, the order structures are given out in, the MD
integrator, a whole run (two pinned worker processes, through the script's entry point)
against the same work done in this process, a failing one through `so3lr many`, and what a run
refuses or survives: structures and settings it cannot run, workers that die, a SIGTERM."""
import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import pytest


def _cores(sockets=2, domains=2, per=4, smt=True):
    """A made-up topology: sockets x cache domains x cores, CPU c's sibling c + 1000."""
    out, cpu = [], 0
    for s in range(sockets):
        for d in range(domains):
            for c in range(per):
                out.append(dict(cpu=cpu, cpus=[cpu, cpu + 1000] if smt else [cpu], socket=s, core=d * per + c,
                                l3=f"s{s}d{d}"))
                cpu += 1
    return out


def test_worker_cpus_spread_and_groups():
    from so3lr.flash.many import worker_cpus
    cores = _cores()
    one = worker_cpus(1, cores=cores)
    assert sorted(c for g in one for c in g) == list(range(16)) and all(len(g) == 1 for g in one)
    # one core a worker, in turn over the sockets and, within each, their cache domains
    assert one[:4] == [[0], [8], [4], [12]]
    assert worker_cpus(1, workers=3, cores=cores) == [[0], [8], [4]]
    # groups of k cores inside a cache domain where they fit
    four = worker_cpus(4, cores=cores)
    assert four == [[0, 1, 2, 3], [8, 9, 10, 11], [4, 5, 6, 7], [12, 13, 14, 15]]
    # k = 3: one group a domain, the domains' leftovers of a socket grouped too
    three = worker_cpus(3, cores=cores)
    assert len(three) == 4 and all(len(g) == 3 for g in three)
    assert {c // 8 for c in three[1]} == {1}                # the second group on the other socket
    # larger than a socket: across the sockets (one engine on all cores)
    assert worker_cpus(16, cores=cores) == [list(range(16))]
    assert [len(g) for g in worker_cpus(12, cores=cores)] == [12]
    # smt: a worker on each CPU of each core
    smt = worker_cpus(1, smt=True, cores=cores)
    assert len(smt) == 32 and sorted(g[0] for g in smt) == sorted(list(range(16)) + list(range(1000, 1016)))


def test_auto_cores_per_worker():
    from so3lr.flash.many import auto_cores_per_worker
    assert auto_cores_per_worker([45] * 200, 128) == 1           # more structures than cores: one each
    assert auto_cores_per_worker([45] * 72, 128) == 1
    assert auto_cores_per_worker([45] * 32, 128) == 3            # the team's cap: a thread per 16 atoms
    assert auto_cores_per_worker([6000] * 16, 128) == 8          # fewer structures than cores: shared out
    assert auto_cores_per_worker([6000] * 64, 128, workers=8) == 16


def test_physical_cores_here():
    from so3lr.flash.many import physical_cores
    cores = physical_cores()
    assert cores and all(c["cpu"] in c["cpus"] for c in cores)
    cpus = [c for core in cores for c in core["cpus"]]
    assert len(cpus) == len(set(cpus))


def test_task_queue_prefers_composition_then_shape():
    from so3lr.flash.many import TaskQueue, composition, shape
    zs = {0: [6, 1, 1, 1, 1], 1: [8, 1, 1], 2: [6, 1, 1, 1, 1], 3: [6, 8, 1, 1, 1, 1], 4: [6, 6, 7, 1, 1, 1, 1, 1, 1],
          5: [1, 6, 7]}
    items = [(i, composition(z), shape(z), len(z)) for i, z in zs.items()]
    q = TaskQueue(items)
    c0, s0 = composition(zs[0]), shape(zs[0])
    assert q.next() == 4                     # the largest first
    assert q.next(c0, s0) == 0               # then the asking worker's composition ...
    assert q.next(c0, s0) == 2
    assert q.next(c0, s0) == 1               # ... its element count (two), before the larger 3 ...
    assert q.next(c0, s0) == 3               # ... then the largest left
    assert q.next(composition(zs[5]), shape(zs[5])) == 5
    assert q.next() is None and len(q) == 0
    # conformers: a worker with nothing of its own takes a composition no other worker is on
    a, b = [6, 8, 1, 1, 1, 1], [7, 8, 1, 1, 1, 1]
    q = TaskQueue([(i, composition(z), shape(z), 6) for i, z in enumerate([a, a, a, b, b, b])])
    first = q.next()
    assert first == 0 and q.next(busy={composition(a)}) == 3
    assert q.next(composition(a), shape(a), busy={composition(b)}) == 1
    assert q.next(busy={composition(a), composition(b)}) == 2     # nothing free: the largest left


class _Harmonic:
    """energy_forces of independent harmonic springs to the start (k in eV/A^2)."""

    def __init__(self, x0, k=5.0):
        self.x0, self.k = np.array(x0, np.float64), k

    def energy_forces(self, x):
        d = np.asarray(x) - self.x0
        return 0.5 * self.k * float((d * d).sum()), -self.k * d


def test_md_velocity_verlet_and_langevin(tmp_path):
    from ase.build import molecule
    from ase.io import read
    from so3lr.flash.many import run_md
    a = molecule("CH4")
    eng = _Harmonic(a.positions)
    out, last = run_md(a, eng, steps=400, dt=0.5, temperature=300.0, friction=0.0, traj_every=100, seed=1,
                       path=str(tmp_path / "nve.extxyz"))
    assert abs(out["total_energy_drift"]) < 1e-2 * 3 * len(a) * 300 * 8.617e-5     # 1% of 3N kT
    frames = read(tmp_path / "nve.extxyz", ":")
    assert [f.info["step"] for f in frames] == [0, 100, 200, 300, 400] and frames[-1].get_velocities() is not None
    assert np.allclose(frames[-1].positions, last.positions)
    hot = run_md(a, eng, steps=4000, dt=0.5, temperature=300.0, friction=0.05, traj_every=4000, seed=2)[0]
    assert 260 < hot["temperature_mean"] < 340     # over all 3N dof: Langevin moves the centre of mass too


def test_md_frames_keep_charge_and_multiplicity(tmp_path):
    from ase.build import molecule
    from ase.io import read
    from so3lr.flash.many import run_md
    a = molecule("CH3")
    a.info.update(charge=1.0, multiplicity=3)
    last = run_md(a, _Harmonic(a.positions), steps=2, traj_every=1, path=str(tmp_path / "md.extxyz"))[1]
    for f in read(tmp_path / "md.extxyz", ":") + [last]:
        assert (f.info["charge"], f.info["multiplicity"]) == (1, 3)


def test_diverged_runs_fail(tmp_path):
    """MD that runs away or meets a force that is not finite, and an optimisation that does, raise
    (a failed row) instead of ending as done."""
    from ase.build import molecule
    from so3lr.flash.many import optimize, run_md
    a = molecule("CH4")
    with pytest.raises(RuntimeError, match="the MD diverged.*timestep"):
        run_md(a, _Harmonic(a.positions), steps=1000, dt=20.0)          # past the springs' stability limit

    class Broken(_Harmonic):
        def energy_forces(self, x):
            e, f = super().energy_forces(x)
            return e, f * (np.nan if np.abs(x - self.x0).max() > 0 else 1.0)
    with pytest.raises(RuntimeError, match="not finite"):
        run_md(a, Broken(a.positions), steps=10)
    b = a.copy()
    b.positions[0] += 0.1
    with pytest.raises(RuntimeError, match="not finite"):
        optimize(b, Broken(a.positions))


@pytest.mark.parametrize("bad", [
    dict(md=dict(dt=0.0)), dict(md=dict(dt=float("nan"))), dict(md=dict(temperature=-300.0)),
    dict(md=dict(friction=-0.01)), dict(opt=dict(fmax=0.0)), dict(opt=dict(optimizer="fire")),
    dict(opt=dict(optimizer="lbfgs")), dict(lr_cutoff=float("inf"))], ids=str)
def test_impossible_settings_are_refused(tmp_path, monkeypatch, bad):
    """Before any worker starts; an optimizer in lower case is one of ase.optimize's modules."""
    from ase.build import molecule
    from so3lr.flash import many
    monkeypatch.setattr(many.subprocess, "Popen", lambda *a, **k: pytest.fail("a worker was started"))
    with pytest.raises(ValueError, match="so3lr many: .*received"):
        many.run_many([molecule("H2O")], str(tmp_path / "out"), workers=1, **bad)
    assert not (tmp_path / "out").exists()


def test_unsupported_model_is_refused(tmp_path, monkeypatch):
    """A model with another cutoff function than the kernels': as `so3lr opt --engine cpu`, not its
    results under the kernels' own function."""
    from pathlib import Path
    import so3lr
    from ase.build import molecule
    from so3lr.flash import many
    model = tmp_path / "model"
    shutil.copytree(Path(so3lr.__file__).parent / "models" / "so3lr-tauri-s-2606", model)
    for name in ("hyperparameters.json", "hyperparameters.yaml"):
        text = (model / name).read_text()
        assert "phys" in text
        (model / name).write_text(text.replace("phys", "cosine"))
    monkeypatch.setattr(many.subprocess, "Popen", lambda *a, **k: pytest.fail("a worker was started"))
    with pytest.raises(ValueError, match="cannot run this model.*cutoff"):
        many.run_many([molecule("H2O")], str(tmp_path / "out"), model=str(model), workers=1)


@pytest.fixture
def fake_workers(tmp_path, monkeypatch):
    """run_many's worker processes with run_structure replaced (no engine): by the structure's name
    they answer with its info, kill themselves, or sleep; with $FAKE_START they exit at their start."""
    (tmp_path / "worker.py").write_text(f"""
import os, sys, time
sys.path.insert(0, {os.getcwd()!r})
from so3lr.flash import many
if os.environ.get("FAKE_START"):
    sys.exit(3)
def run_structure(engines, atoms, index, out, opt=None, md=None):
    if atoms.info["name"] == "kill":
        os.kill(os.getpid(), 9)
    if atoms.info["name"] == "sleep":
        open(os.path.join(out, f"pid_{{os.getpid()}}"), "w").close()
        time.sleep(600)
    return dict(index=index, info=atoms.info, opt=dict(calls=1, converged=True), md=dict(steps=1, calls=1))
many.Engines, many.run_structure = lambda *a: None, run_structure
many._worker(sys.argv[-2], int(sys.argv[-1]))
""")
    python = tmp_path / "python"
    python.write_text(f"#!/bin/sh\nexec {sys.executable} {tmp_path / 'worker.py'} \"$@\"\n")
    python.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(python))
    return python


def _named(*names):
    from ase.build import molecule
    mols = [molecule("H2O") for _ in names]
    for m, name in zip(mols, names):
        m.info["name"] = name
    return mols


def _rows(out):
    return {r["index"]: r for r in map(json.loads, open(os.path.join(out, "results.jsonl")))}


@pytest.mark.parametrize("workers", [1, 2])
def test_dead_worker_is_replaced(tmp_path, fake_workers, workers):
    """A structure that kills its worker is a failed one and is not tried again; the rest are run by a
    new worker, and every structure has its line in results.jsonl."""
    from so3lr.flash.many import run_many
    out = str(tmp_path / "out")
    rows = run_many(_named("a", "kill", "b", "kill", "c"), out, workers=workers, compile_cache=None)
    assert [("error" in r) for r in rows] == [False, True, False, True, False], rows
    assert "exited (-9)" in rows[1]["error"] and rows == [_rows(out)[i] for i in range(5)]


def test_workers_that_cannot_start(tmp_path, fake_workers, monkeypatch):
    from so3lr.flash.many import run_many
    monkeypatch.setenv("FAKE_START", "1")
    out = str(tmp_path / "out")
    rows = run_many(_named("a", "b", "c"), out, workers=2, compile_cache=None)
    assert all("not run" in r["error"] for r in rows) and sorted(_rows(out)) == [0, 1, 2]


def test_structures_many_cannot_run(tmp_path, fake_workers):
    """spin= is read as everywhere (OMol25's multiplicity); a charge that is no integer, fixed atoms, own
    masses or a position that is not finite fail their structure only, and never run as another one."""
    from ase.constraints import FixAtoms
    from so3lr.flash.many import run_many
    mols = _named("spin", "charge", "fixed", "masses", "nan", "ok")
    mols[0].info["spin"] = 3
    mols[1].info["charge"] = "one"
    mols[2].set_constraint(FixAtoms([0]))
    mols[3].set_masses([16.0, 2.014, 2.014])
    mols[4].positions[0, 0] = np.nan
    out = str(tmp_path / "out")
    rows = run_many(mols, out, workers=1, compile_cache=None)
    assert rows[0]["info"]["multiplicity"] == 3 and rows[5]["info"]["multiplicity"] == 1
    for r, why in zip(rows[1:5], ("charge", "fixed atoms", "masses", "finite")):
        assert why in r["error"], r
    assert sorted(_rows(out)) == list(range(6))


def test_earlier_results_need_overwrite(tmp_path, fake_workers):
    from so3lr.flash.many import run_many
    out = tmp_path / "out"
    run_many(_named("a", "b"), str(out), workers=1, compile_cache=None)
    (out / "opt").mkdir()
    (out / "opt" / "00001_b.extxyz").touch()
    (out / "opt" / "mine.extxyz").touch()
    before = (out / "results.jsonl").read_text()
    with pytest.raises(OSError, match="--overwrite"):
        run_many(_named("c"), str(out), workers=1, compile_cache=None)
    assert (out / "results.jsonl").read_text() == before
    run_many(_named("c"), str(out), workers=1, compile_cache=None, overwrite=True)
    assert [r["info"]["name"] for r in _rows(out).values()] == ["c"]
    assert os.listdir(out / "opt") == ["mine.extxyz"]           # the earlier run's files only


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="looks its processes up in /proc: Linux")
def test_sigterm_stops_the_workers(tmp_path, fake_workers):
    """A scheduler's SIGTERM: the workers are stopped and their shared tables' folder on /dev/shm removed."""
    from so3lr.flash.many import physical_cores
    script = f"""
import sys
from ase.build import molecule
from so3lr.flash import many
if __name__ == "__main__":
    sys.executable = {str(fake_workers)!r}
    mols = [molecule("H2O") for _ in range(4)]
    for m in mols:
        m.info["name"] = "sleep"
    many.run_many(mols, {str(tmp_path / "out")!r}, workers=2, compile_cache=None)
"""
    real = fake_workers.read_text().split()[2]
    p = subprocess.Popen([real, "-c", script])
    try:
        until = time.time() + 120
        while len(pids := glob.glob(str(tmp_path / "out" / "pid_*"))) < min(2, len(physical_cores())):
            assert p.poll() is None and time.time() < until
            time.sleep(0.1)
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=60) == -signal.SIGTERM
        running = [pid for pid in (int(name.rsplit("_", 1)[1]) for name in pids) if os.path.exists(f"/proc/{pid}")]
        for pid in running:
            os.kill(pid, signal.SIGKILL)
        tables = glob.glob(f"/dev/shm/so3lr_tab_{p.pid}_*")
        for path in tables:
            shutil.rmtree(path)
        assert not running and not tables
    finally:
        if p.poll() is None:
            p.kill()


@pytest.fixture
def _cpp():
    from so3lr.flash import cpp
    if cpp.problem() is not None:
        pytest.skip(str(cpp.problem()))


def test_run_many_matches_in_process(tmp_path, _cpp, x64):
    """Two structures on two pinned workers (the script's entry point): the optimised energies and the
    last MD frame are the in-process run's (the float64 model: XLA's own threads, off in the workers,
    change a float32 model's last bits; the same seeds)."""
    from ase import Atoms
    from ase.build import molecule
    from ase.io import read, write
    from so3lr.flash.many import Engines, main, run_structure
    nh4 = Atoms("NH4", positions=[[0, 0, 0], [0.6, 0.6, 0.6], [-0.6, -0.6, 0.6], [-0.6, 0.6, -0.6], [0.6, -0.6, -0.6]])
    nh4.info["charge"] = 1                   # read back from the file as numpy.int64: must reach the worker
    mols = [molecule("H2O"), nh4]
    for i, m in enumerate(mols):
        m.positions += np.random.default_rng(i).normal(0, 0.05, m.positions.shape)
        m.info["name"] = m.get_chemical_formula()
    write(tmp_path / "in.extxyz", mols)
    args = ["--opt-steps", "8", "--md-steps", "12", "--traj-every", "6", "--seed", "3", "--compile-cache", "none",
            "--precision", "float64"]
    main([str(tmp_path / "in.extxyz"), "--out", str(tmp_path / "out"), "--workers", "2"] + args)
    rows = {r["index"]: r for r in map(json.loads, open(tmp_path / "out" / "results.jsonl"))}
    assert sorted(rows) == [0, 1] and all("error" not in r for r in rows.values())
    assert {r["threads"] for r in rows.values()} == {1}
    assert [rows[0]["charge"], rows[1]["charge"]] == [0.0, 1.0] and rows[1]["name"] == "H4N"
    summary = json.load(open(tmp_path / "out" / "summary.json"))
    assert summary["done"] == 2 and summary["workers"] == 2
    assert not glob.glob(f"/dev/shm/so3lr_tab_{os.getpid()}_*")      # the workers' shared tables removed
    engines = Engines(precision="float64")
    for i, m in enumerate(mols):
        r = run_structure(engines, m, i, str(tmp_path / "here"), dict(steps=8), dict(steps=12, traj_every=6, seed=3))
        assert r["opt"]["steps"] == rows[i]["opt"]["steps"]
        assert abs(r["energy_opt"] - rows[i]["energy_opt"]) < 1e-9
        assert abs(r["md"]["energy_last"] - rows[i]["md"]["energy_last"]) < 1e-9
        stem = f"{i:05d}_{m.info['name']}.extxyz"
        there, here = read(tmp_path / "out" / "md" / stem, ":"), read(tmp_path / "here" / "md" / stem, ":")
        assert [f.info["step"] for f in there] == [0, 6, 12]
        assert np.abs(there[-1].positions - here[-1].positions).max() < 2e-8      # extxyz keeps 8 decimals
        assert abs(read(tmp_path / "out" / "opt" / stem).get_potential_energy() - rows[i]["energy_opt"]) < 1e-9


def test_conformers_do_not_depend_on_the_engine_kept(tmp_path, _cpp, x64):
    """A conformer on an engine built for another one (one worker) and on a new one (as many workers as
    conformers): the same bits."""
    from pathlib import Path
    import so3lr
    from ase.io import read
    from so3lr.flash.many import Engines, run_structure
    first = read(Path(so3lr.__file__).parent / "cli" / "examples" / "ala4.xyz")
    second = first.copy()
    second.rotate(90, "x")
    kept, new = Engines(), Engines()
    todo = str(tmp_path), dict(steps=0), dict(steps=0)
    run_structure(kept, first, 0, *todo)
    a, b = run_structure(kept, second, 1, *todo), run_structure(new, second, 1, *todo)
    assert (a["built"], b["built"]) == (False, True)
    assert (a["energy_opt"], a["opt"]["fmax"]) == (b["energy_opt"], b["opt"]["fmax"])


def test_run_many_failures_exit_nonzero(tmp_path):
    """`so3lr many` (the command line to a worker process): a structure that fails is recorded with
    its error (an element the model was not trained on: before its engine is built) and the
    command exits 1; an unknown optimizer stops the command before any worker starts."""
    from ase import Atoms
    from ase.io import write
    from click.testing import CliRunner
    from so3lr.cli import so3lr_cli
    write(tmp_path / "in.extxyz", [Atoms(numbers=[118], positions=[[0.0, 0.0, 0.0]])])
    args = ["many", str(tmp_path / "in.extxyz"), "--workers", "1", "--md-steps", "2", "--compile-cache", "none"]
    result = CliRunner().invoke(so3lr_cli.cli, args + ["--out", str(tmp_path / "out")])
    assert result.exit_code == 1, (result.output[-2000:], result.exception)
    rows = [json.loads(line) for line in open(tmp_path / "out" / "results.jsonl")]
    assert len(rows) == 1 and "Z=118" in rows[0]["error"]
    result = CliRunner().invoke(so3lr_cli.cli, args + ["--out", str(tmp_path / "out2"), "--optimizer", "NoSuchOptimizer"])
    assert result.exit_code != 0 and "NoSuchOptimizer" in result.output + str(result.exception)
    assert not (tmp_path / "out2" / "results.jsonl").exists()
