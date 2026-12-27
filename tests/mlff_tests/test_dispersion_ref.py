"""Tests for decoupled free-atom dispersion reference selection (`model.dispersion_ref`)."""

import json

import ase
from ase.units import Bohr, Hartree
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import numpy.testing as npt
import pytest

from so3lr.cli.tune_ewald import dispersion_vdw_QDO_energy, model_pair_settings
from so3lr.flash import check as flash_check
from so3lr.flash.loader import load_params as load_flash_params
from so3lr import So3lrCalculator, So3lrEngine
from so3lr.mlff.nn.observable.dispersion_ref_data import (
    C6_coef,
    C6_coef_legacy,
    DISPERSION_REF_TABLES,
    alphas,
    alphas_legacy,
    dispersion_ref_for_config,
    get_dispersion_ref_tables,
    resolve_dispersion_ref,
    supported_atomic_numbers_for_config,
)
from so3lr.mlff.nn.observable.observable_sparse import (
    DispersionEnergyKspace,
    _batched_kspace_dispersion,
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
    assert dispersion_ref_for_config({}) == "vv"
    assert dispersion_ref_for_config({"legacy_so3lr_bool": True, "dispersion_ref": None}) == "ts"
    assert dispersion_ref_for_config({"legacy_so3lr_bool": False, "dispersion_ref": "ts"}) == "ts"

    a_vv, c_vv = get_dispersion_ref_tables("vv")
    a_ts, c_ts = get_dispersion_ref_tables("ts")
    assert a_vv is alphas and c_vv is C6_coef
    assert a_ts is alphas_legacy and c_ts is C6_coef_legacy

    for unknown in ("invalid", "TS", True):
        with pytest.raises(ValueError, match="Unknown dispersion_ref"):
            supported_atomic_numbers_for_config({"dispersion_ref": unknown})
    assert set(flash_check.DISPERSION_REFS) == {None, *DISPERSION_REF_TABLES}


@pytest.mark.parametrize("ref,alpha_free,c6_free", [
    ("vv", alphas, C6_coef), ("ts", alphas_legacy, C6_coef_legacy)])
def test_pair_and_tail_coefficients_use_the_table(ref, alpha_free, c6_free):
    """The pair coefficients, the tail correction's averages and tune-ewald's pair energy."""
    z = np.array([8, 1, 1])
    hr = np.array([0.85, 0.72, 0.72], dtype=np.float32)
    c6r = np.array([0.74, 0.55, 0.55], dtype=np.float32)
    alpha, c6 = alpha_free[z - 1] * hr, c6_free[z - 1] * c6r
    alpha_all = (alpha[:, None] + alpha[None]) / 2
    c6_all = 2 * c6[:, None] * c6 * alpha * alpha[:, None] / (alpha[:, None] ** 2 * c6 + alpha ** 2 * c6[:, None])

    idx_i, idx_j = np.array([0, 0, 1]), np.array([1, 2, 2])
    alpha_ij, c6_ij = mixing_rules(z, idx_i, idx_j, jnp.asarray(hr), jnp.asarray(c6r), ref)
    npt.assert_allclose(alpha_ij, alpha_all[idx_i, idx_j], rtol=1e-6)
    npt.assert_allclose(c6_ij, c6_all[idx_i, idx_j], rtol=1e-6)

    c6_avg, _, _ = compute_avg_dispersion_coefficients(z, jnp.asarray(hr), jnp.asarray(c6r), ref)
    npt.assert_allclose(c6_avg, c6_all.mean(), rtol=1e-6)

    # far enough apart that C6/r^6 alone is left (C8 and C10 are below 1e-3 of it)
    r = jnp.full(3, 200.0)
    energy = dispersion_vdw_QDO_energy(jnp.asarray(hr), r, idx_i, idx_j, z, 1.0, None, None,
                                       c6_ratios=jnp.asarray(c6r), dispersion_ref=ref)
    npt.assert_allclose(energy, -c6_all[idx_i, idx_j] * Hartree / (200.0 / Bohr) ** 6, rtol=1e-3)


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
    null_dir = _clone_model_with_dispersion_ref(tmp_path, "so3lr-tauri-s-2606", None)

    for model, ref in ((ts_dir, "ts"), (null_dir, "vv")):
        assert flash_check.model_problem(str(model)) is None
        assert model_pair_settings(str(model))["dispersion_ref"] == ref

    # Flash loader selects TS tables while keeping legacy=False
    _, statics_ts = load_flash_params(str(ts_dir), precision="float32")
    assert statics_ts["legacy"] is False
    npt.assert_allclose(np.asarray(statics_ts["dispersion_alphas"]), alphas_legacy.astype(np.float32))
    npt.assert_allclose(np.asarray(statics_ts["dispersion_c6"]), C6_coef_legacy.astype(np.float32))

    dimer = ase.Atoms(
        "OHHOHH",
        positions=[
            [0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0],
            [2.90, 0.1, 0.0], [3.40, 0.9, 0.0], [3.50, -0.6, 0.0],
        ],
    )

    def ase_energy_forces(model):
        atoms = dimer.copy()
        atoms.calc = So3lrCalculator(model=str(model), lr_cutoff=12.0,
                                     dispersion_energy_cutoff_lr_damping=2.0, dtype=np.float32)
        return atoms.get_potential_energy(), atoms.get_forces()

    e_vv, f_vv = ase_energy_forces("so3lr-tauri-s-2606")
    e_null, f_null = ase_energy_forces(null_dir)
    # the same model twice: on a GPU, float32 forces are within about 1e-5 eV/A of float64, and vary by it
    npt.assert_allclose(e_null, e_vv, atol=2e-5, rtol=0)
    npt.assert_allclose(f_null, f_vv, atol=5e-5, rtol=0)
    e_ts, f_ts = ase_energy_forces(ts_dir)
    assert abs(e_ts - e_vv) > 1e-3

    def engine_energy_forces(engine, lr_cutoff, box=None, **kspace):
        energy_forces = So3lrEngine(dimer.numbers, model=str(ts_dir), lr_cutoff=lr_cutoff, dispersion_damping=2.0,
                                    precision="float32", engine=engine, **kspace)
        energy, forces = energy_forces(dimer.positions, box)
        return float(energy), np.asarray(forces)

    # Flash (its loader picks the tables) on this machine: its CPU engine runs in CPU processes alone
    fast = "flash" if jax.default_backend() == "gpu" else "cpu"
    energy, forces = engine_energy_forces(fast, 12.0)
    npt.assert_allclose(energy, e_ts, atol=1e-4, rtol=1e-5)
    npt.assert_allclose(forces, f_ts, atol=1e-4, rtol=1e-4)

    # Periodic box with P3M electrostatics + PME dispersion, well within the 4.5 meV between the two tables
    periodic = dict(lr_cutoff=10.0, box=np.diag([25.0] * 3), kspace_electrostatics="p3m", kspace_dispersion="pme")
    e_std, f_std = engine_energy_forces("standard", **periodic)
    energy, forces = engine_energy_forces(fast, **periodic)
    npt.assert_allclose(energy, e_std, atol=5e-4, rtol=0)
    npt.assert_allclose(forces, f_std, atol=1e-3, rtol=1e-3)
