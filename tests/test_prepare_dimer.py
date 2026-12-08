from ase import Atoms
from ase.io import read, write
import jraph
import numpy as np
import pytest

from so3lr.binding_energies import (
    KCAL_PER_EV,
    binding_energy_summary,
    dimer_references,
)
from so3lr.jraph_utils import jraph_to_ase_atoms
from so3lr.prepare_dimer_xyz import (
    add_dimer_properties,
    check_supported_elements,
    create_translated_dimer,
    get_monomer_info,
    parse_selection_range,
    process_dimer_file,
    supported_elements_for_model,
)


def test_default_dimer_coverage_matches_v2_models():
    supported = supported_elements_for_model()
    assert min(supported) == 1
    assert max(supported) == 85
    assert len(supported) == 85

    is_supported, unsupported = check_supported_elements(
        Atoms(numbers=[1, 11, 85]), supported
    )
    assert is_supported
    assert unsupported == set()


def test_legacy_dimer_coverage_remains_available_by_model_name():
    supported = supported_elements_for_model("so3lr")
    is_supported, unsupported = check_supported_elements(
        Atoms(numbers=[1, 11, 17]), supported
    )
    assert not is_supported
    assert unsupported == {11}


def test_custom_model_without_metadata_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError, match="hyperparameters.json"):
        supported_elements_for_model(tmp_path)


# --- prepare_dimer_xyz unit tests ------------------------------------------

@pytest.mark.parametrize(
    "raw, expected",
    [
        ("1-4", (0, 3)),
        ("3-3", (2, 2)),
        ("5", (4, 4)),
        ("", (None, None)),
        (None, (None, None)),
    ],
)
def test_parse_selection_range(raw, expected):
    assert parse_selection_range(raw) == expected


def test_get_monomer_info_valid_and_numeric():
    atoms = Atoms("H4", positions=np.zeros((4, 3)))
    atoms.info.update(selection_a="1-2", selection_b="3-4", charge_a=1, charge_b=-1)
    assert get_monomer_info(atoms) == ([0, 1], [2, 3], 1, -1)

    numeric = Atoms("H2", positions=np.zeros((2, 3)))
    numeric.info.update(selection_a=1, selection_b=2, charge_a=0, charge_b=0)
    assert get_monomer_info(numeric) == ([0], [1], 0, 0)


@pytest.mark.parametrize(
    "info",
    [
        {},
        {"selection_a": "1-2"},
        {"selection_b": "3-4"},
        {"selection_a": "", "selection_b": "3-4", "charge_a": 0, "charge_b": 0},
        {"selection_a": "   ", "selection_b": "   ", "charge_a": 1, "charge_b": -1},
    ],
)
def test_get_monomer_info_missing_or_empty_selections_raises_value_error(info):
    atoms = Atoms("H4", positions=np.zeros((4, 3)))
    atoms.info.update(info)
    with pytest.raises(ValueError, match="selection_a/selection_b"):
        get_monomer_info(atoms)


def test_create_translated_dimer_shifts_only_monomer_b():
    pos = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0], [3.0, 1.0, 0.0], [3.74, 1.0, 0.0]])
    atoms = Atoms("H4", positions=pos)
    translated = create_translated_dimer(atoms, [0, 1], [2, 3], translation_distance=250.0)

    # Original atoms object must stay untouched
    np.testing.assert_allclose(atoms.get_positions(), pos)
    np.testing.assert_allclose(translated.get_positions()[:2], pos[:2])
    np.testing.assert_allclose(translated.get_positions()[2:], pos[2:] + np.array([250.0, 0.0, 0.0]))
    assert translated.info["structure_type"] == "dimer_translated"
    assert translated.info["translation_distance"] == 250.0


def test_add_dimer_properties_populates_metadata():
    atoms = Atoms("H4", positions=np.zeros((4, 3)))
    atoms.info["benchmark_Eint"] = -1.25
    out = add_dimer_properties(atoms, [0, 1], [2, 3], 1, -1, structure_type="dimer_original")
    assert out.info["selection_a"] == "1-2"
    assert out.info["selection_b"] == "3-4"
    assert out.info["charge_a"] == 1
    assert out.info["charge_b"] == -1
    assert out.info["charge"] == 0
    assert out.info["num_a"] == 2
    assert out.info["num_b"] == 2
    assert out.info["energy"] == -1.25
    assert out.info["structure_type"] == "dimer_original"

    fallback = Atoms("H2", positions=np.zeros((2, 3)))
    fallback.info["charge"] = 2
    fallback.info["Energy"] = -0.5
    out2 = add_dimer_properties(fallback, [], [], 0, 0)
    assert out2.info["charge"] == 2
    assert out2.info["num_a"] == 0
    assert out2.info["num_b"] == 0
    assert out2.info["energy"] == -0.5
    assert out2.info["structure_type"] == "dimer"


def test_process_dimer_file_two_frames_and_unsupported_split(tmp_path):
    pos1 = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0], [3.0, 0.0, 0.0], [3.74, 0.0, 0.0]])
    d1 = Atoms("H4", positions=pos1)
    d1.info.update(
        charge=0, charge_a=0, charge_b=0, selection_a="1-2", selection_b="3-4", benchmark_Eint=-0.42
    )
    d2 = Atoms("H4", positions=pos1 + np.array([0.0, 0.5, 0.0]))
    d2.info.update(
        charge=0, charge_a=1, charge_b=-1, selection_a="1-2", selection_b="3-4", benchmark_Eint=-1.75
    )

    src = tmp_path / "dimers.extxyz"
    dst = tmp_path / "prepared.extxyz"
    write(src, [d1, d2], format="extxyz")

    process_dimer_file(src, dst)
    frames = read(dst, index=":")
    assert len(frames) == 4
    assert [f.info["structure_type"] for f in frames] == [
        "dimer_original", "dimer_translated", "dimer_original", "dimer_translated"
    ]
    np.testing.assert_allclose(frames[1].get_positions()[:2], pos1[:2])
    np.testing.assert_allclose(frames[1].get_positions()[2:], pos1[2:] + np.array([10000.0, 0.0, 0.0]))
    assert dimer_references([f.info for f in frames]) == pytest.approx([-0.42, -1.75])

    # Default output filename (<stem>_prepared.xyz) and legacy unsupported split
    mixed = tmp_path / "mixed.extxyz"
    unsupported_frame = Atoms("HNa", positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    unsupported_frame.info.update(charge_a=0, charge_b=0, selection_a="1", selection_b="2")
    write(mixed, [d1, unsupported_frame], format="extxyz")
    process_dimer_file(mixed, model="so3lr")
    assert len(read(tmp_path / "mixed_prepared.xyz", index=":")) == 2
    assert len(read(tmp_path / "mixed_unsupported.xyz", index=":")) == 1

    with pytest.raises(FileNotFoundError, match="Input file not found"):
        process_dimer_file(tmp_path / "missing.xyz")


def test_process_dimer_file_skips_missing_selections(tmp_path):
    """Molecules missing selection_a/selection_b (with or without charges) are
    skipped cleanly instead of writing untranslated zero-binding dimers or
    crashing on int(None)."""
    pos = np.array([[0.0, 0.0, 0.0], [0.74, 0.0, 0.0], [3.0, 0.0, 0.0], [3.74, 0.0, 0.0]])
    valid = Atoms("H4", positions=pos)
    valid.info.update(
        charge=0, charge_a=0, charge_b=0, selection_a="1-2", selection_b="3-4", benchmark_Eint=-0.5
    )
    missing_sel_with_charges = Atoms("H4", positions=pos)
    missing_sel_with_charges.info.update(charge=0, charge_a=0, charge_b=0, selection_a="1-2")
    missing_sel_no_charges = Atoms("H4", positions=pos)

    src = tmp_path / "with_bad.extxyz"
    dst = tmp_path / "with_bad_out.extxyz"
    write(src, [missing_sel_with_charges, valid, missing_sel_no_charges], format="extxyz")

    process_dimer_file(src, dst)
    frames = read(dst, index=":")
    assert len(frames) == 2
    assert [f.info["structure_type"] for f in frames] == ["dimer_original", "dimer_translated"]
    assert frames[0].info["num_a"] == 2 and frames[0].info["num_b"] == 2
    np.testing.assert_allclose(frames[1].get_positions()[2:], pos[2:] + np.array([10000.0, 0.0, 0.0]))


# --- binding_energies unit tests -------------------------------------------

def test_binding_energy_summary_exact_math_and_length_mismatch():
    # Two dimers: predicted bindings are +0.1 eV and -0.2 eV
    energies_eV = [-10.0, -10.1, -20.2, -20.0]
    refs_kcal = [0.1 * KCAL_PER_EV - 1.0, -0.2 * KCAL_PER_EV + 3.0]
    # Errors are +1.0 and -3.0 kcal/mol
    summary = binding_energy_summary(energies_eV, refs_kcal)
    assert summary["n"] == 2
    assert summary["binding_kcal"] == pytest.approx([0.1 * KCAL_PER_EV, -0.2 * KCAL_PER_EV])
    assert summary["mae"] == pytest.approx(2.0)
    assert summary["rmse"] == pytest.approx(np.sqrt((1.0**2 + 3.0**2) / 2.0))
    assert summary["max_abs"] == pytest.approx(3.0)

    with pytest.raises(ValueError, match="one bound and one separated"):
        binding_energy_summary([-10.0, -10.1, -20.0], [-1.0, -2.0])


@pytest.mark.parametrize(
    "infos, expected",
    [
        (
            [
                {"structure_type": "dimer", "benchmark_Eint": -1.5},
                {"structure_type": "dimer_translated"},
                {"structure_type": "dimer_original", "benchmark_Eint": "2.25"},
                {"structure_type": "dimer_translated"},
            ],
            [-1.5, 2.25],
        ),
        ([], None),
        ([{"structure_type": "dimer", "benchmark_Eint": -1.0}], None),
        (
            [
                {"structure_type": "dimer_translated", "benchmark_Eint": -1.0},
                {"structure_type": "dimer", "benchmark_Eint": -1.0},
            ],
            None,
        ),
        (
            [
                {"structure_type": "dimer", "benchmark_Eint": float("nan")},
                {"structure_type": "dimer_translated"},
            ],
            None,
        ),
        (
            [
                {"structure_type": "dimer", "benchmark_Eint": float("inf")},
                {"structure_type": "dimer_translated"},
            ],
            None,
        ),
        (
            [
                {"structure_type": "dimer", "benchmark_Eint": "not_a_number"},
                {"structure_type": "dimer_translated"},
            ],
            None,
        ),
        (
            [
                {"structure_type": "dimer"},
                {"structure_type": "dimer_translated"},
            ],
            None,
        ),
    ],
)
def test_dimer_references_validation(infos, expected):
    assert dimer_references(infos) == expected


# --- jraph_utils unit tests ------------------------------------------------

def _make_graph(*, cell=None, total_charge=np.array([0]), extra_nodes=None, extra_globals=None):
    nodes = {
        "positions": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.74]], dtype=np.float64),
        "atomic_numbers": np.array([1, 1], dtype=np.int64),
        "forces": np.zeros((2, 3), dtype=np.float64),
        "forces_so3lr": np.ones((2, 3), dtype=np.float64),
    }
    if extra_nodes:
        nodes.update(extra_nodes)
    globals_dict = {
        "total_charge": total_charge,
        "energy": np.array([-1.0]),
        "energy_so3lr": np.array([-1.1]),
    }
    if cell is not None:
        globals_dict["cell"] = cell
    if extra_globals:
        globals_dict.update(extra_globals)
    return jraph.GraphsTuple(
        nodes=nodes,
        edges={},
        senders=np.array([], dtype=np.int32),
        receivers=np.array([], dtype=np.int32),
        n_node=np.array([2]),
        n_edge=np.array([0]),
        globals=globals_dict,
    )


def test_jraph_to_ase_atoms_periodic_vs_zero_cell():
    cell = np.diag([10.0, 11.0, 12.0])[None, :, :]
    periodic = jraph_to_ase_atoms(_make_graph(cell=cell))
    assert periodic.pbc.all()
    np.testing.assert_allclose(periodic.cell.array, cell[0])

    zero_cell = jraph_to_ase_atoms(_make_graph(cell=np.zeros((1, 3, 3))))
    assert not zero_cell.pbc.any()
    np.testing.assert_allclose(zero_cell.cell.array, np.zeros((3, 3)))

    no_cell = jraph_to_ase_atoms(_make_graph(cell=None))
    assert not no_cell.pbc.any()


@pytest.mark.parametrize(
    "raw_charge, expected",
    [
        (2, 2),
        (np.array(-1), -1),
        (np.array([3]), 3),
        (np.array([-2, 9]), -2),
    ],
)
def test_jraph_to_ase_atoms_total_charge_shapes(raw_charge, expected):
    atoms = jraph_to_ase_atoms(_make_graph(total_charge=raw_charge))
    assert atoms.info["charge"] == expected
    assert type(atoms.info["charge"]) is int


def test_jraph_to_ase_atoms_c6_ratios_none_regression_and_extra_so3lr_arrays():
    # Regression: c6_ratios_so3lr=None must not crash ASE via the fallback *_so3lr loop
    graph = _make_graph(
        extra_nodes={
            "hirshfeld_ratios": np.array([0.8, 0.9]),
            "hirshfeld_ratios_so3lr": None,
            "c6_ratios": None,
            "c6_ratios_so3lr": None,
            "partial_charges_so3lr": np.array([0.1, -0.1]),
            "a0_ratios_so3lr": np.array([0.85, 0.95]),
            "auxiliary_ignored": np.array([42.0, 43.0]),
        },
        extra_globals={
            "dipole_vec": np.array([[0.1, 0.2, 0.3]]),
            "dipole_vec_so3lr": np.array([[0.4, 0.5, 0.6]]),
        },
    )
    atoms = jraph_to_ase_atoms(graph)
    assert "c6_ratios_so3lr" not in atoms.arrays
    assert "c6_ratios" not in atoms.arrays
    assert "hirshfeld_ratios_so3lr" not in atoms.arrays
    assert "auxiliary_ignored" not in atoms.arrays
    np.testing.assert_allclose(atoms.arrays["hirshfeld_ratios"], [0.8, 0.9])
    np.testing.assert_allclose(atoms.arrays["partial_charges_so3lr"], [0.1, -0.1])
    np.testing.assert_allclose(atoms.arrays["a0_ratios_so3lr"], [0.85, 0.95])
    np.testing.assert_allclose(atoms.info["dipole_vec"], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(atoms.info["dipole_vec_so3lr"], [0.4, 0.5, 0.6])

    # Non-None c6_ratios and c6_ratios_so3lr are preserved, and any other *_so3lr=None is skipped
    graph_with_c6 = _make_graph(
        extra_nodes={
            "c6_ratios": np.array([1.1, 1.2]),
            "c6_ratios_so3lr": np.array([1.05, 1.15]),
            "a0_ratios_so3lr": None,
            "partial_charges_so3lr": None,
        }
    )
    atoms_c6 = jraph_to_ase_atoms(graph_with_c6)
    np.testing.assert_allclose(atoms_c6.arrays["c6_ratios"], [1.1, 1.2])
    np.testing.assert_allclose(atoms_c6.arrays["c6_ratios_so3lr"], [1.05, 1.15])
    assert "a0_ratios_so3lr" not in atoms_c6.arrays
    assert "partial_charges_so3lr" not in atoms_c6.arrays
