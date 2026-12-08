"""An ASE calculator on the flash engine: energy and forces of so3lr-tauri-s/m/l and the legacy so3lr.

    from so3lr import FlashCalculator
    atoms.calc = FlashCalculator(model="so3lr-tauri-m", kspace_electrostatics="pme")
    atoms.get_potential_energy(), atoms.get_forces()

For periodic orthorhombic cells (under twice a cutoff across, that range sums over the
periodic images), or no cell
(``pbc=False``: free space, any long-range cutoff), on an NVIDIA GPU (``check.flash_problem``
with task "ase"); anything else raises, naming the reason (``so3lr.So3lrCalculator``, the
neighbour-list model, takes any structure). The engine is built at the first call and
kept while the atoms, charge and spin stay the same (``md.SinglePoints``): a new cell is
laid out again (and compiles), and other atoms build a new engine (and compile). The
charge and spin come from ``atoms.info`` as for ``So3lrCalculator`` (``charge``, default
0; ``multiplicity`` - 1, default 0). No stress: the engine's strain derivative is the
isotropic one or its diagonal (``diag=True``), and an ASE stress needs the shear as well.
"""
import logging

from ase.calculators.calculator import Calculator, all_changes

from ..md_settings_validation import available_precision
from ..structure_info import info_changes, recorded_charge_and_unpaired, spin_key_note
from .check import validate_options

logger = logging.getLogger("SO3LR")


class FlashCalculator(Calculator):
    """Energy and forces from SO3LR-Flash. model: a bundled name or a model directory (None:
    the default model); precision: float32 or float64 throughout, or mixed, a float32 model
    around float64 positions (the default; float32 without jax_enable_x64, which mixed and
    float64 need; flash_mixed is its deprecated older form); k-space: PME or none, for
    electrostatics and dispersion (spacing and smearing in A, None: so3lr's defaults);
    flash_mode: a memory mode of ``engine.MODES`` or auto (the fastest that fits);
    flash_devices: GPUs of this node to split the atoms over; matmul_precision: what the
    engine's matrix products run in (highest: full float32, as so3lr's MD runs them).
    Raises at once if flash cannot take these settings or this model on this device."""

    implemented_properties = ["energy", "free_energy", "forces"]

    def __init__(self, model=None, *, lr_cutoff=12.0, dispersion_damping=2.0, precision=None,
                 kspace_electrostatics=None, kspace_smearing=None, kspace_spacing=None,
                 kspace_dispersion=None, kspace_dispersion_smearing=None, kspace_dispersion_spacing=None,
                 charge_embed_total_charge=None, charge_equilibration_total_charge=None,
                 flash_mode="auto", flash_mixed=None, flash_devices=1, flash_kernels="auto", matmul_precision="highest",
                 **kwargs):
        super().__init__(**kwargs)
        precision = available_precision(dict(precision=precision, flash_mixed=flash_mixed))
        settings = dict(
            model_path=model, lr_cutoff=lr_cutoff, dispersion_damping=dispersion_damping, precision=precision,
            kspace_electrostatics=kspace_electrostatics, kspace_smearing=kspace_smearing,
            kspace_spacing=kspace_spacing, kspace_dispersion=kspace_dispersion,
            kspace_dispersion_smearing=kspace_dispersion_smearing,
            kspace_dispersion_spacing=kspace_dispersion_spacing,
            charge_embed_total_charge=charge_embed_total_charge,
            charge_equilibration_total_charge=charge_equilibration_total_charge,
            engine="flash", flash_mode=flash_mode, flash_devices=flash_devices, flash_kernels=flash_kernels)
        validate_options(settings)
        from .md import SinglePoints
        # no grid margin: a cell that changes is laid out again (and compiles)
        self.points = SinglePoints(settings, task="ase", matmul_precision=matmul_precision)
        self._spin_key_note = ""

    def check_state(self, atoms, tol=1e-15):
        return list(super().check_state(atoms, tol=tol)) + info_changes(
            self.atoms, atoms, ("charge", "multiplicity", "spin")
        )

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        charge, unpaired = recorded_charge_and_unpaired(self.atoms)
        note = spin_key_note(self.atoms)
        if note and self._spin_key_note != note:
            logger.info(note)
            self._spin_key_note = note
        e, F, _ = self.points(
            self.atoms,
            0.0 if charge is None else float(charge),
            0.0 if unpaired is None else float(unpaired),
        )
        self.results = {"energy": e, "free_energy": e, "forces": F}
