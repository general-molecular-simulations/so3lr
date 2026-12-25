"""Tests for decoupled free-atom dispersion reference selection (`model.dispersion_ref`)."""

import json

import ase
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

from so3lr.cli.tune_ewald import dispersion_vdw_QDO_energy, model_pair_settings
from so3lr.flash import check as flash_check
from so3lr.flash.loader import load_params as load_flash_params
from so3lr import So3lrCalculator
from so3lr.mlff.nn.observable.dispersion_ref_data import (
    C6_coef,
    C6_coef_legacy,
    alphas,
    alphas_legacy,
    get_dispersion_ref_tables,
    resolve_dispersion_ref,
    supported_atomic_numbers_for_config,
)
from so3lr.mlff.nn.observable.observable_sparse import (
    DispersionEnergyKspace,
    DispersionEnergySparse,
    _batched_kspace_dispersion,
    _effective_atomic_c6,
    compute_avg_dispersion_coefficients,
    mixing_rules,
)
from so3lr.model_registry import resolve_model


def _clone_model_with_dispersion_ref(tmp_path, base_model, dispersion_ref):
    src = resolve_model(base_model).dir
    dst = tmp_path / f"{base_model}_{dispersion_ref}"
    dst.mkdir()
    for f in src.iterdir():
        if f.name != "hyperparameters.json":
            (dst / f.name).symlink_to(f)
    cfg = json.loads((src / "hyperparameters.json").read_text())
    if dispersion_ref is None:
        cfg["model"].pop("dispersion_ref", None)
    else:
        cfg["model"]["dispersion_ref"] = dispersion_ref
    (dst / "hyperparameters.json").write_text(json.dumps(cfg))
    return dst


class _OnesC6Head(nn.Module):
    def __call__(self, inputs):
        return {"c6_ratios": jnp.ones_like(inputs["atomic_numbers"], dtype=inputs["positions"].dtype)}


def test_resolve_and_get_dispersion_ref_tables():
    assert resolve_dispersion_ref(None, legacy=False) == "vv"
    assert resolve_dispersion_ref(None, legacy=True) == "ts"
    assert resolve_dispersion_ref("vv", legacy=True) == "vv"
    assert resolve_dispersion_ref("ts", legacy=False) == "ts"

    a_vv, c_vv = get_dispersion_ref_tables("vv", legacy=False)
    a_ts, c_ts = get_dispersion_ref_tables("ts", legacy=False)
    assert a_vv is alphas and c_vv is C6_coef
    assert a_ts is alphas_legacy and c_ts is C6_coef_legacy

    with pytest.raises(ValueError, match="Unknown dispersion_ref"):
        resolve_dispersion_ref("invalid")
    with pytest.raises(ValueError, match="Unknown dispersion_ref"):
        resolve_dispersion_ref(True)
    with pytest.raises(ValueError, match="Unknown dispersion_ref"):
        supported_atomic_numbers_for_config({"dispersion_ref": "invalid"})


def test_mixing_rules_and_tail_coeffs_respect_dispersion_ref():
    z = jnp.array([8, 1, 1], dtype=jnp.int32)
    idx_i = jnp.array([0, 0, 1], dtype=jnp.int32)
    idx_j = jnp.array([1, 2, 2], dtype=jnp.int32)
    hr = jnp.array([0.85, 0.72, 0.72], dtype=jnp.float32)
    c6r = jnp.array([0.74, 0.55, 0.55], dtype=jnp.float32)

    a_ts, c6_ts = mixing_rules(z, idx_i, idx_j, hr, c6r, legacy=False, dispersion_ref="ts")
    a_leg, c6_leg = mixing_rules(z, idx_i, idx_j, hr, c6r, legacy=True)
    a_vv, c6_vv = mixing_rules(z, idx_i, idx_j, hr, c6r, legacy=False, dispersion_ref="vv")

    npt.assert_allclose(np.asarray(a_ts), np.asarray(a_leg), rtol=0.0, atol=0.0)
    npt.assert_allclose(np.asarray(c6_ts), np.asarray(c6_leg), rtol=0.0, atol=0.0)
    assert not np.allclose(np.asarray(c6_ts), np.asarray(c6_vv))

    # Effective atomic C6 and tail-correction averages follow dispersion_ref
    npt.assert_allclose(
        np.asarray(_effective_atomic_c6(z, c6r, legacy=False, dispersion_ref="ts")),
        np.asarray(C6_coef_legacy[np.asarray(z) - 1]) * np.asarray(c6r),
        rtol=1e-6,
    )
    avg_vv = compute_avg_dispersion_coefficients(z, hr, c6r, dispersion_ref="vv")
    avg_ts = compute_avg_dispersion_coefficients(z, hr, c6r, dispersion_ref="ts")
    avg_def = compute_avg_dispersion_coefficients(z, hr, c6r)
    npt.assert_allclose(avg_def, avg_vv, rtol=1e-7)
    assert avg_ts[0] != pytest.approx(avg_vv[0])

    # tune_ewald helper matches dispersion_ref
    r = jnp.array([2.5, 2.5, 3.1], dtype=jnp.float32)
    e_ts = dispersion_vdw_QDO_energy(hr, r, idx_i, idx_j, z, 1.0, 10.0, 2.0, c6_ratios=c6r, legacy=False, dispersion_ref="ts")
    e_leg = dispersion_vdw_QDO_energy(hr, r, idx_i, idx_j, z, 1.0, 10.0, 2.0, c6_ratios=c6r, legacy=True)
    e_vv = dispersion_vdw_QDO_energy(hr, r, idx_i, idx_j, z, 1.0, 10.0, 2.0, c6_ratios=c6r, legacy=False, dispersion_ref="vv")
    npt.assert_allclose(np.asarray(e_ts), np.asarray(e_leg), rtol=1e-6)
    assert not np.allclose(np.asarray(e_ts), np.asarray(e_vv))


def test_dispersion_kspace_and_batched_respect_dispersion_ref():
    """DispersionEnergyKspace (single & batched) scales with C6_coef_legacy when dispersion_ref='ts'."""
    pos = jnp.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=jnp.float32)
    z = jnp.array([8, 8], dtype=jnp.int32)
    cell = jnp.eye(3, dtype=jnp.float32) * 12.0
    k_grid = jnp.zeros((8, 8, 8), dtype=jnp.float32)
    mask = jnp.array([1.0, 1.0], dtype=jnp.float32)
    inputs = {
        "positions": pos,
        "atomic_numbers": z,
        "cell": cell,
        "k_grid_disp": k_grid,
        "k_smearing_disp": jnp.asarray(2.0, dtype=jnp.float32),
        "node_mask": mask,
    }
    mod_vv = DispersionEnergyKspace(prop_keys=None, c6_ratios=_OnesC6Head(), legacy=False, dispersion_ref="vv")
    mod_ts = DispersionEnergyKspace(prop_keys=None, c6_ratios=_OnesC6Head(), legacy=False, dispersion_ref="ts")
    e_vv = mod_vv.apply({}, inputs)["dispersion_energy_kspace"]
    e_ts = mod_ts.apply({}, inputs)["dispersion_energy_kspace"]
    expected_ratio = float(C6_coef_legacy[7] / C6_coef[7])
    npt.assert_allclose(np.asarray(e_ts) / np.asarray(e_vv), expected_ratio, rtol=1e-5)

    batched_inputs = {
        "positions": pos,
        "atomic_numbers": z,
        "cell": cell[None, ...],
        "k_grid_disp": k_grid,
        "k_smearing_disp": jnp.asarray(2.0, dtype=jnp.float32),
        "node_mask": mask,
        "c6_ratios": jnp.ones(2, dtype=jnp.float32),
        "batch_segments": jnp.zeros(2, dtype=jnp.int32),
        "graph_mask": jnp.array([True]),
    }
    b_vv = _batched_kspace_dispersion(mod_vv.bind({}), batched_inputs)["dispersion_energy_kspace"]
    b_ts = _batched_kspace_dispersion(mod_ts.bind({}), batched_inputs)["dispersion_energy_kspace"]
    npt.assert_allclose(np.asarray(b_ts) / np.asarray(b_vv), expected_ratio, rtol=1e-5)


def test_checkpoint_dispersion_ref_ase_and_flash_parity(tmp_path):
    """A v2 checkpoint with dispersion_ref='ts' runs through ASE, Flash, and tune_ewald consistently."""
    ts_dir = _clone_model_with_dispersion_ref(tmp_path, "so3lr-tauri-s-2606", "ts")
    null_dir = _clone_model_with_dispersion_ref(tmp_path, "so3lr-tauri-s-2606", "null_sentinel")
    null_cfg = json.loads((null_dir / "hyperparameters.json").read_text())
    null_cfg["model"]["dispersion_ref"] = None
    (null_dir / "hyperparameters.json").write_text(json.dumps(null_cfg))

    # Flash architecture check and tune_ewald settings both see dispersion_ref='ts' / None
    assert flash_check.model_problem(str(ts_dir)) is None
    assert flash_check.model_problem(str(null_dir)) is None
    pair_cfg = model_pair_settings(str(ts_dir))
    assert pair_cfg["legacy"] is False
    assert pair_cfg["dispersion_ref"] == "ts"

    # Flash loader selects TS tables while keeping legacy=False
    _, statics_ts = load_flash_params(str(ts_dir), precision="float32")
    assert statics_ts["legacy"] is False
    npt.assert_allclose(np.asarray(statics_ts["dispersion_alphas"]), alphas_legacy.astype(np.float32))
    npt.assert_allclose(np.asarray(statics_ts["dispersion_c6"]), C6_coef_legacy.astype(np.float32))

    # ASE calculator on a water dimer: 'ts' differs from default 'vv'
    dimer = ase.Atoms(
        "OHHOHH",
        positions=[
            [0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0],
            [2.90, 0.1, 0.0], [3.40, 0.9, 0.0], [3.50, -0.6, 0.0],
        ],
    )
    calc_vv = So3lrCalculator(model="so3lr-tauri-s-2606", lr_cutoff=12.0, dispersion_energy_cutoff_lr_damping=2.0, dtype=np.float32)
    calc_ts = So3lrCalculator(model=str(ts_dir), lr_cutoff=12.0, dispersion_energy_cutoff_lr_damping=2.0, dtype=np.float32)
    calc_null = So3lrCalculator(model=str(null_dir), lr_cutoff=12.0, dispersion_energy_cutoff_lr_damping=2.0, dtype=np.float32)

    d_vv = dimer.copy()
    d_vv.calc = calc_vv
    e_vv, f_vv = d_vv.get_potential_energy(), d_vv.get_forces()

    d_null = dimer.copy()
    d_null.calc = calc_null
    e_null, f_null = d_null.get_potential_energy(), d_null.get_forces()
    npt.assert_allclose(e_null, e_vv, atol=1e-6, rtol=1e-6)
    npt.assert_allclose(f_null, f_vv, atol=1e-6, rtol=1e-6)

    d_ts = dimer.copy()
    d_ts.calc = calc_ts
    e_ts, f_ts = d_ts.get_potential_energy(), d_ts.get_forces()

    assert abs(e_ts - e_vv) > 1e-4

    # Flash CPU engine (uses flash/loader.py) vs ASE parity on the 'ts' checkpoint (vacuum)
    from so3lr import So3lrEngine

    eng_vac = So3lrEngine(
        dimer.numbers,
        model=str(ts_dir),
        lr_cutoff=12.0,
        dispersion_damping=2.0,
        precision="float32",
        engine="cpu",
    )
    e_fl, f_fl = eng_vac(dimer.positions)
    npt.assert_allclose(float(e_fl), float(e_ts), atol=1e-4, rtol=1e-5)
    npt.assert_allclose(np.asarray(f_fl), np.asarray(f_ts), atol=1e-4, rtol=1e-4)

    # Periodic box with P3M electrostatics + PME dispersion: standard vs flash/cpu parity
    box = np.diag([25.0, 25.0, 25.0])
    eng_std = So3lrEngine(
        dimer.numbers,
        model=str(ts_dir),
        lr_cutoff=10.0,
        dispersion_damping=2.0,
        precision="float32",
        kspace_electrostatics="p3m",
        kspace_dispersion="pme",
        engine="standard",
    )
    eng_cpu = So3lrEngine(
        dimer.numbers,
        model=str(ts_dir),
        lr_cutoff=10.0,
        dispersion_damping=2.0,
        precision="float32",
        kspace_electrostatics="p3m",
        kspace_dispersion="pme",
        engine="cpu",
    )
    e_std_pbc, f_std_pbc = eng_std(dimer.positions, box)
    e_cpu_pbc, f_cpu_pbc = eng_cpu(dimer.positions, box)
    npt.assert_allclose(float(e_cpu_pbc), float(e_std_pbc), atol=1e-3, rtol=1e-4)
    npt.assert_allclose(np.asarray(f_cpu_pbc), np.asarray(f_std_pbc), atol=1e-3, rtol=1e-3)

    if jax.default_backend() == "gpu":
        eng_gpu = So3lrEngine(
            dimer.numbers,
            model=str(ts_dir),
            lr_cutoff=10.0,
            dispersion_damping=2.0,
            precision="float32",
            kspace_electrostatics="p3m",
            kspace_dispersion="pme",
            engine="flash",
        )
        e_gpu_pbc, f_gpu_pbc = eng_gpu(dimer.positions, box)
        npt.assert_allclose(float(e_gpu_pbc), float(e_std_pbc), atol=1e-3, rtol=1e-4)
        npt.assert_allclose(np.asarray(f_gpu_pbc), np.asarray(f_std_pbc), atol=1e-3, rtol=1e-3)
