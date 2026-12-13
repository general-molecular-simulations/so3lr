import subprocess
import sys

import pytest

from so3lr.cli.setup_physics import long_range_settings, resolve_long_range
from so3lr.model_registry import DEFAULT_MODEL


def test_water64_proposal_fits_cell_and_preserves_both_long_range_terms():
    settings = long_range_settings(True, 12.4, DEFAULT_MODEL)
    assert settings['lr_cutoff'] == 5.5
    assert settings['kspace_electrostatics'] == 'p3m' and settings['kspace_dispersion'] == 'pme'
    assert settings['kspace_smearing'] == settings['kspace_dispersion_smearing'] == 2.0
    assert settings['kspace_spacing'] == 1.0
    assert settings['kspace_dispersion_spacing'] == 3.0
    assert 2 * settings['lr_cutoff'] < 12.4


LARGE_CELL = {'lr_cutoff': 10.0, 'kspace_electrostatics': 'p3m', 'kspace_smearing': 2.0, 'kspace_spacing': 1.55,
              'kspace_dispersion': 'pme', 'kspace_dispersion_smearing': 2.0, 'kspace_dispersion_spacing': 3.0}


def test_periodic_cells_get_kspace_and_isolated_structures_a_long_cutoff():
    assert long_range_settings(False, None, DEFAULT_MODEL) == {
        'lr_cutoff': 100.0, 'kspace_electrostatics': 'none', 'kspace_dispersion': 'none'}
    assert long_range_settings(True, 999.9, DEFAULT_MODEL) == LARGE_CELL


def test_invalid_model_cell_and_cutoff_are_rejected_before_export():
    with pytest.raises(ValueError, match='too small'):
        long_range_settings(True, 5.0, DEFAULT_MODEL)
    with pytest.raises(ValueError, match='at most 6.2'):
        long_range_settings(True, 12.4, DEFAULT_MODEL, 12.0)
    with pytest.raises(ValueError, match='short-range cutoff'):
        long_range_settings(True, 12.4, DEFAULT_MODEL, 3.0)
    for invalid in (float('nan'), float('inf'), 0):
        with pytest.raises(ValueError):
            long_range_settings(True, 12.4, DEFAULT_MODEL, invalid)
    with pytest.raises(ValueError, match='at least 10'):
        long_range_settings(False, None, DEFAULT_MODEL, 5)


@pytest.mark.parametrize('height', [24.0, 24.7])  # 12 Å fits only without the NPT margin
def test_npt_proposal_and_custom_cutoff_leave_backend_contraction_margin(height):
    from so3lr.flash.check import NPT_BOX_MARGIN
    from so3lr.pbc import minimum_image_problem
    settings = long_range_settings(True, height, DEFAULT_MODEL, ensemble='npt')
    contracted = height * (1 - NPT_BOX_MARGIN)
    cell = [[contracted, 0, 0], [0, contracted, 0], [0, 0, contracted]]
    assert minimum_image_problem(cell, settings['lr_cutoff']) is None
    assert settings['kspace_electrostatics'] == 'p3m' and settings['kspace_dispersion'] == 'pme'
    with pytest.raises(ValueError, match='3% NPT contraction margin'):
        long_range_settings(True, height, DEFAULT_MODEL, cutoff=12, ensemble='npt')
    for ensemble in ('nvt', 'nve', 'nvt-langevin'):
        assert long_range_settings(True, height, DEFAULT_MODEL, ensemble=ensemble) == LARGE_CELL


def test_npt_margin_applies_to_short_range_and_half_cell_user_cutoffs():
    from so3lr.flash.check import model_cutoff
    height = 2 * model_cutoff(DEFAULT_MODEL)
    assert long_range_settings(True, height, DEFAULT_MODEL)['lr_cutoff'] == height / 2
    with pytest.raises(ValueError, match='short-range cutoff.*NPT contraction margin'):
        long_range_settings(True, height, DEFAULT_MODEL, ensemble='npt')
    assert long_range_settings(True, 30, DEFAULT_MODEL, cutoff=15) == dict(LARGE_CELL, lr_cutoff=15.0)
    with pytest.raises(ValueError, match='at most 14.55'):
        long_range_settings(True, 30, DEFAULT_MODEL, cutoff=15, ensemble='npt')
    assert long_range_settings(True, 30, DEFAULT_MODEL, ensemble='npt') == LARGE_CELL


def test_proposed_pme_mesh_reduces_reciprocal_discretization_error(x64):
    """An independent neutral charge system checks the mesh, without model weights.

    This measures reciprocal discretization only, not total SO3LR convergence.
    The finer reference keeps the same real-space split and periodic geometry.
    """
    import jax.numpy as jnp
    from jaxpme.kspace import generate_kvectors, get_reciprocal
    from jaxpme.potentials import potential
    from jaxpme.solvers import pme
    from so3lr.kspace_defaults import DEFAULT_KSPACE_SPACING
    from so3lr.mlff.utils.kspace_utils import setup_kspace_grid

    settings = long_range_settings(True, 12.4, DEFAULT_MODEL)
    cell = jnp.eye(3) * 12.4
    positions = jnp.array([[.2, .7, 1.1], [3.3, 2.5, 1.7],
                          [7.1, 6.4, 5.2], [8.5, 10.2, 9.6]])
    charges = jnp.array([.8, -.8, .5, -.5])
    reciprocal = get_reciprocal(cell)
    volume = jnp.linalg.det(cell)
    solver = pme(potential(), interpolation_nodes=4)

    def energy(spacing):
        grid, smearing = setup_kspace_grid('pme', settings['kspace_smearing'], spacing, cell)
        vectors = generate_kvectors(reciprocal, grid.shape, dtype=jnp.float64, for_ewald=False)
        values = solver.kspace(smearing, charges, reciprocal, grid, vectors,
                               positions, volume, cell, jnp.array([True] * 3))
        return float(jnp.sum(charges * values) * 14.399645351950548)

    coarse = energy(DEFAULT_KSPACE_SPACING)
    proposed = energy(settings['kspace_spacing'])
    reference = energy(settings['kspace_spacing'] / 2)
    assert abs(proposed - reference) < 1e-3  # eV for this fixed illustrative system
    assert abs(proposed - reference) < abs(coarse - reference) / 5


def test_proposal_reads_model_metadata_without_initializing_jax():
    subprocess.run([sys.executable, '-c',
                    "from so3lr.cli.setup_physics import long_range_settings; "
                    "from so3lr.model_registry import DEFAULT_MODEL; "
                    "long_range_settings(True, 12.4, DEFAULT_MODEL, ensemble='npt'); long_range_settings(True, 30.0, 'so3lr'); "
                    "import sys; assert 'jax' not in sys.modules; assert 'flax' not in sys.modules"],
                   check=True)


def _water(tmp_path, side=12.4, periodic=True):
    from ase import Atoms
    from ase.io import write
    atoms = Atoms('OH2', positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]],
                  cell=[side] * 3 if periodic else None, pbc=periodic)
    path = tmp_path / 'water.xyz'
    write(path, atoms, format='extxyz')
    return path


def test_unset_kspace_means_p3m_and_pme_for_periodic_structures_with_a_cell_fitting_cutoff(tmp_path):
    settings = {'lr_cutoff': 12.0, 'kspace_smearing': 4.0, 'kspace_spacing': 2.0, 'ensemble': 'npt'}
    note = resolve_long_range(settings, set(), _water(tmp_path))
    assert settings['kspace_electrostatics'] == 'p3m' and settings['kspace_dispersion'] == 'pme'
    assert (settings['lr_cutoff'], settings['kspace_smearing'], settings['kspace_spacing']) == (5.5, 2.0, 1.0)
    assert 'P3M electrostatics and PME dispersion' in note and 'default for periodic structures' in note and '12.4 Å cell' in note


def test_large_cells_get_the_kspace_default_and_gas_phase_stays_real_space(tmp_path):
    settings = {'lr_cutoff': 12.0, 'kspace_smearing': 4.0, 'kspace_spacing': 2.0, 'kspace_electrostatics': 'auto'}
    note = resolve_long_range(settings, set(), _water(tmp_path, side=30.0))
    assert ({key: settings[key] for key in ('kspace_electrostatics', 'lr_cutoff', 'kspace_smearing', 'kspace_spacing')}
            == {'kspace_electrostatics': 'p3m', 'lr_cutoff': 10.0, 'kspace_smearing': 2.0, 'kspace_spacing': 1.55})
    assert note.endswith('10 Å cutoff, 2 Å smearing and 1.55 Å mesh spacing')
    gas = {'lr_cutoff': 12.0}
    assert resolve_long_range(gas, set(), _water(tmp_path, periodic=False)) == ''
    assert gas['kspace_electrostatics'] is None and gas['kspace_dispersion'] is None


def test_explicit_choices_win_over_the_proposal(tmp_path):
    water = _water(tmp_path)
    off = {'lr_cutoff': 12.0, 'kspace_electrostatics': 'none', 'kspace_dispersion': None}
    resolve_long_range(off, {'kspace_dispersion'}, water)   # YAML null is explicit: off
    assert off == {'lr_cutoff': 12.0, 'kspace_electrostatics': None, 'kspace_dispersion': None}
    fixed = {'lr_cutoff': 6.0, 'kspace_smearing': 4.0, 'kspace_spacing': 2.0}
    resolve_long_range(fixed, {'lr_cutoff'}, water)  # the smearing and mesh follow a given cutoff
    assert (fixed['lr_cutoff'], fixed['kspace_smearing'], fixed['kspace_spacing'], fixed['kspace_electrostatics']) \
        == (6.0, 2.0, 1.0, 'p3m')
    fitted = {'lr_cutoff': 12.0, 'kspace_smearing': 3.0, 'kspace_spacing': 2.0, 'kspace_electrostatics': 'ewald'}
    resolve_long_range(fitted, {'kspace_electrostatics', 'kspace_smearing'}, water)
    assert (fitted['kspace_electrostatics'], fitted['lr_cutoff'], fitted['kspace_smearing']) == ('ewald', 5.5, 3.0)
    given = {'lr_cutoff': 12.0, 'kspace_smearing': 4.0, 'kspace_spacing': 2.0}
    resolve_long_range(given, {'lr_cutoff', 'kspace_smearing'}, _water(tmp_path, side=30.0))
    assert (given['lr_cutoff'], given['kspace_smearing'], given['kspace_spacing']) == (12.0, 4.0, pytest.approx(3.1))


def test_evaluation_skips_cell_fitting_and_unreadable_structures_turn_auto_off(tmp_path):
    settings = {'lr_cutoff': 12.0}
    resolve_long_range(settings, set(), _water(tmp_path), fit_cell=False, index=0)
    assert (settings['kspace_electrostatics'], settings['lr_cutoff'], settings['kspace_smearing']) == ('p3m', 10.0, 2.0)
    missing = {'lr_cutoff': 12.0}
    resolve_long_range(missing, set(), tmp_path / 'missing.xyz')
    assert missing['kspace_electrostatics'] is None


def test_the_cell_comes_from_the_comment_line_of_the_frame_md_reads(tmp_path):
    from so3lr.cli.setup_physics import structure_cell
    path = tmp_path / 'traj.extxyz'
    frame = '3\nLattice="{a} 0 0 0 {a} 0 0 0 {a}" Properties=species:S:1:pos:R:3 pbc="T T T"\n' + 'O 0 0 0\nH 1 0 0\nH 0 1 0\n'
    path.write_text(frame.format(a=30.0) + frame.format(a=12.4))
    assert structure_cell(path) == (True, 12.4)
    assert structure_cell(path, index=0) == (True, 30.0)
    (tmp_path / 'gas.xyz').write_text('3\nwater\nO 0 0 0\nH 1 0 0\nH 0 1 0\n')
    assert structure_cell(tmp_path / 'gas.xyz') == (False, None)


def test_dispersion_off_keeps_the_cutoff_and_mixed_datasets_keep_real_space(tmp_path):
    settings = {'lr_cutoff': 12.0, 'kspace_smearing': 4.0, 'kspace_spacing': 2.0, 'kspace_dispersion': 'none'}
    resolve_long_range(settings, {'kspace_dispersion'}, _water(tmp_path))
    assert (settings['kspace_electrostatics'], settings['kspace_dispersion'], settings['lr_cutoff']) == ('p3m', None, 12.0)
    assert (settings['kspace_smearing'], settings['kspace_spacing']) == (2.0, 1.55)
    mixed = tmp_path / 'mixed.extxyz'
    box = '3\nLattice="30 0 0 0 30 0 0 0 30" Properties=species:S:1:pos:R:3 pbc="T T T"\nO 0 0 0\nH 1 0 0\nH 0 1 0\n'
    mixed.write_text(box + '3\nProperties=species:S:1:pos:R:3\nO 0 0 0\nH 1 0 0\nH 0 1 0\n')
    dataset = {'lr_cutoff': 12.0}
    resolve_long_range(dataset, set(), mixed, fit_cell=False, index=None)
    assert dataset['kspace_electrostatics'] is None and dataset['kspace_dispersion'] is None
    unreadable = {'lr_cutoff': 12.0}
    assert 'could not be read' in resolve_long_range(unreadable, set(), tmp_path / 'missing.xyz')


def test_mixed_periodicity_is_named_not_reported_as_unreadable(tmp_path):
    from so3lr.cli.setup_physics import structure_cell
    slab = tmp_path / 'slab.xyz'
    slab.write_text('1\nLattice="20 0 0 0 20 0 0 0 40" Properties=species:S:1:pos:R:3 pbc="T T F"\nH 0 0 0\n')
    with pytest.raises(ValueError, match='mixed-axis'):
        structure_cell(slab)
    with pytest.raises(ValueError, match='mixed-axis'):
        resolve_long_range({'lr_cutoff': 12.0}, set(), slab)


def test_the_original_model_keeps_real_space_on_periodic_structures(tmp_path):
    # The original so3lr model was trained with real-space long range, and v0.1.0 ran
    # periodic structures that way: auto leaves k-space off and the 12 Å cutoff stands.
    box = _water(tmp_path, side=30.0)
    legacy = {'lr_cutoff': 12.0, 'model_path': 'so3lr'}
    note = resolve_long_range(legacy, set(), box)
    assert (legacy['kspace_electrostatics'], legacy['kspace_dispersion'], legacy['lr_cutoff']) == (None, None, 12.0)
    assert 'real-space electrostatics and dispersion up to 12 Å' in note
    data = {'lr_cutoff': 12.0, 'model_path': 'so3lr'}            # evaluation of a periodic dataset
    resolve_long_range(data, set(), box, fit_cell=False, index=None)
    assert data['kspace_electrostatics'] is None and data['lr_cutoff'] == 12.0
    asked = {'lr_cutoff': 12.0, 'model_path': 'so3lr', 'kspace_electrostatics': 'pme'}
    resolve_long_range(asked, {'kspace_electrostatics'}, box)   # an explicit method still wins
    assert (asked['kspace_electrostatics'], asked['kspace_dispersion'], asked['lr_cutoff']) == ('pme', None, 12.0)
    both = {'lr_cutoff': 12.0, 'model_path': 'so3lr', 'kspace_electrostatics': 'pme', 'kspace_dispersion': 'pme'}
    resolve_long_range(both, {'kspace_electrostatics', 'kspace_dispersion'}, box)   # k-space asked: PME's defaults
    assert (both['lr_cutoff'], both['kspace_smearing'], both['kspace_spacing']) == (10.0, 2.0, 1.55)
    tauri = {'lr_cutoff': 12.0, 'model_path': 'so3lr-tauri-m'}
    resolve_long_range(tauri, set(), box)
    assert (tauri['kspace_electrostatics'], tauri['lr_cutoff']) == ('p3m', 10.0)
    # the guided setup proposes the same, and does not shrink the cutoff to fit a small cell
    assert long_range_settings(True, 30.0, 'so3lr') == {
        'lr_cutoff': 12.0, 'kspace_electrostatics': 'none', 'kspace_dispersion': 'none'}
    with pytest.raises(ValueError, match='original so3lr model'):
        long_range_settings(True, 12.4, 'so3lr')
