import jax
import numpy as np
import pytest


@pytest.mark.parametrize("model", ["so3lr-tauri-s", "so3lr"])
def test_float64_runs_in_float64(x64, monkeypatch, model):
    """A float64 run computes in float64 though the checkpoint's parameters are float32: a
    charged, open-shell molecule (its charge and spin embedding is made of parameters alone,
    as are the legacy so3lr's ZBL coefficients) gives what parameters stored in float64 give."""
    from ase.build import molecule
    from so3lr import So3lrCalculator
    import so3lr.mlff.calculators.potential as P

    def energy_forces():
        atoms = molecule("CH3CH2OH")
        atoms.info.update(charge=1, multiplicity=2)
        atoms.calc = So3lrCalculator(model=model, dtype=np.float64, lr_cutoff=100.0)
        return atoms.get_potential_energy(), atoms.get_forces()
    e, f = energy_forces()
    load = P.load_model_from_workdir

    def load_float64(*args, **kwargs):
        net, params = load(*args, **kwargs)
        return net, jax.tree_util.tree_map(lambda v: np.asarray(v, np.float64), params)
    monkeypatch.setattr(P, "load_model_from_workdir", load_float64)
    e64, f64 = energy_forces()
    np.testing.assert_allclose(e, e64, rtol=1e-14)
    np.testing.assert_allclose(f, f64, rtol=1e-12, atol=1e-12)


def test_float32_potential_has_zero_float64_gemms_under_x64(x64):
    """floor_descriptor_distance and So3lrPotential(dtype=float32) keep all
    dot_general operations in float32 even when jax_enable_x64=True."""
    import jax.numpy as jnp
    from ase.build import molecule
    from so3lr import So3lrPotential
    from so3lr.graph import Graph
    from so3lr.mlff.nn.embed.embed_sparse import floor_descriptor_distance

    d_ij = jnp.array([0.1, 0.5, 1.5], dtype=jnp.float32)
    z = jnp.array([8, 1, 1], dtype=jnp.int32)
    assert floor_descriptor_distance(
        d_ij, z, jnp.array([0, 0, 1]), jnp.array([1, 2, 2])
    ).dtype == jnp.float32

    pot = So3lrPotential(model='so3lr-tauri-s-2606', dtype=jnp.float32, lr_cutoff=12.0)
    water = molecule('H2O')
    pos = jnp.asarray(water.positions, dtype=jnp.float32)
    idx_i = jnp.array([0, 0, 1, 1, 2, 2], dtype=jnp.int32)
    idx_j = jnp.array([1, 2, 0, 2, 0, 1], dtype=jnp.int32)
    edges = pos[idx_j] - pos[idx_i]
    graph = Graph(
        positions=pos,
        edges=edges,
        nodes=jnp.asarray(water.numbers, dtype=jnp.int32),
        centers=idx_i,
        others=idx_j,
        mask=jnp.ones(len(idx_i), dtype=jnp.bool_),
        total_charge=jnp.array([0.0], dtype=jnp.float32),
        num_unpaired_electrons=jnp.array([0.0], dtype=jnp.float32),
        edges_lr=edges,
        idx_i_lr=idx_i,
        idx_j_lr=idx_j,
        cell=None,
        k_grid=None,
        k_smearing=None,
        theory_mask=jnp.eye(16, dtype=jnp.float32)[5].reshape(1, -1),
    )

    jaxpr = jax.make_jaxpr(lambda g: pot(g))(graph)

    def _collect_dot_dtypes(closed_or_jaxpr):
        inner = getattr(closed_or_jaxpr, 'jaxpr', closed_or_jaxpr)
        dtypes = []
        for eqn in inner.eqns:
            if eqn.primitive.name == 'dot_general':
                dtypes.append(eqn.outvars[0].aval.dtype)
            for param in eqn.params.values():
                if hasattr(param, 'eqns') or hasattr(param, 'jaxpr'):
                    dtypes.extend(_collect_dot_dtypes(param))
        return dtypes

    dot_dtypes = _collect_dot_dtypes(jaxpr)
    assert len(dot_dtypes) >= 40
    assert [dt for dt in dot_dtypes if dt == jnp.float64] == []


def test_add_energy_shift_exact_lookup_and_missing_z_gives_nan(x64, monkeypatch):
    """add_energy_shift=True adds exact per-atom energy shifts, and atomic numbers
    absent from energy_shifts (inside or beyond max_z) yield NaN rather than 0 or
    a clamped neighbor."""
    import copy
    import jax.numpy as jnp
    from ase.build import molecule
    from so3lr import So3lrCalculator
    from so3lr.graph import Graph
    import so3lr.mlff.calculators.potential as P
    from so3lr.model_registry import resolve_model

    calc_noshift = So3lrCalculator(model='so3lr', precision='float64', add_energy_shift=False)
    calc_shift = So3lrCalculator(model='so3lr', precision='float64', add_energy_shift=True)
    h2o_a, h2o_b = molecule('H2O'), molecule('H2O')
    h2o_a.calc, h2o_b.calc = calc_noshift, calc_shift
    expected_delta = 3 * (-163.6181213551537)
    assert (h2o_b.get_potential_energy() - h2o_a.get_potential_energy()) == pytest.approx(
        expected_delta, rel=1e-9, abs=1e-9
    )

    workdir = str(resolve_model('so3lr-tauri-s-2606').dir)
    orig_load_hp = P.load_hyperparameters

    def _restricted_hp(*args, **kwargs):
        cfg = copy.deepcopy(orig_load_hp(*args, **kwargs))
        cfg.data.energy_shifts = {'1': -10.0, '8': -50.0}
        return cfg

    monkeypatch.setattr(P, 'load_hyperparameters', _restricted_hp)
    lr_kwargs = dict(cutoff_lr=12.0, dispersion_energy_cutoff_lr_damping=2.0, neighborlist_format_lr='sparse')
    pot_no = P.PotentialSparse.create_from_workdir(
        workdir=workdir, from_file=True, add_shift=False, long_range_kwargs=lr_kwargs, dtype=jnp.float64
    )
    pot_yes = P.PotentialSparse.create_from_workdir(
        workdir=workdir, from_file=True, add_shift=True, long_range_kwargs=lr_kwargs, dtype=jnp.float64
    )

    water = molecule('H2O')
    pos = jnp.asarray(water.positions, dtype=jnp.float64)
    idx_i = jnp.array([0, 0, 1, 1, 2, 2], dtype=jnp.int32)
    idx_j = jnp.array([1, 2, 0, 2, 0, 1], dtype=jnp.int32)
    edges = pos[idx_j] - pos[idx_i]

    def _graph(numbers):
        return Graph(
            positions=pos,
            edges=edges,
            nodes=jnp.asarray(numbers, dtype=jnp.int32),
            centers=idx_i,
            others=idx_j,
            mask=jnp.ones(len(idx_i), dtype=jnp.bool_),
            total_charge=jnp.array([0.0], dtype=jnp.float64),
            num_unpaired_electrons=jnp.array([0.0], dtype=jnp.float64),
            edges_lr=edges,
            idx_i_lr=idx_i,
            idx_j_lr=idx_j,
            cell=None,
            k_grid=None,
            k_smearing=None,
            theory_mask=jnp.eye(16, dtype=jnp.float64)[5].reshape(1, -1),
        )

    pot_no_jit = jax.jit(pot_no)
    pot_yes_jit = jax.jit(pot_yes)
    g_h2o = _graph([8, 1, 1])
    np.testing.assert_allclose(
        np.asarray(pot_yes_jit(g_h2o) - pot_no_jit(g_h2o)),
        np.array([-50.0, -10.0, -10.0]),
        rtol=1e-12,
        atol=1e-12,
    )

    # Missing Z inside [0, max_z] (Z=6) and Z above max_z (Z=9) must yield NaN, not 0 or shift[8].
    for bad_z in (6, 9):
        out = np.asarray(pot_yes_jit(_graph([bad_z, 1, 1])))
        assert np.isnan(out[0]), f'Expected NaN for unshifted Z={bad_z}, got {out}'
        assert np.all(np.isfinite(out[1:]))


@pytest.mark.parametrize('bad_lr_kwargs', [
    dict(cutoff_lr=0.0, dispersion_energy_cutoff_lr_damping=2.0, neighborlist_format_lr='sparse'),
    dict(cutoff_lr=-5.0, dispersion_energy_cutoff_lr_damping=2.0, neighborlist_format_lr='sparse'),
    dict(cutoff_lr=12.0, dispersion_energy_cutoff_lr_damping=0.0, neighborlist_format_lr='sparse'),
    dict(cutoff_lr=12.0, dispersion_energy_cutoff_lr_damping=-1.0, neighborlist_format_lr='sparse'),
    dict(cutoff_lr=10.0, dispersion_energy_cutoff_lr_damping=12.0, neighborlist_format_lr='sparse'),
])
def test_long_range_cutoff_and_damping_validation(x64, bad_lr_kwargs):
    """Non-positive cutoff_lr or out-of-range dispersion damping is rejected at load time."""
    import jax.numpy as jnp
    from so3lr.mlff.calculators.potential import PotentialSparse
    from so3lr.model_registry import resolve_model

    workdir = str(resolve_model('so3lr-tauri-s-2606').dir)
    with pytest.raises(ValueError):
        PotentialSparse.create_from_workdir(
            workdir=workdir,
            from_file=True,
            long_range_kwargs=bad_lr_kwargs,
            dtype=jnp.float64,
        )
