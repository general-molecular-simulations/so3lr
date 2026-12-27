import jax
import jax.numpy as jnp
import numpy as np
import logging

from collections import namedtuple
from functools import partial
from typing import Optional, Sequence

from ase.calculators.calculator import Calculator

from so3lr.graph import Graph as So3lrGraph
from so3lr.mlff.calculators import exact_neighbors
from so3lr.mlff.geometric.cutoff import add_cell_offsets_sparse
from so3lr.mlff.calculators.potential import PotentialSparse
from so3lr.md_settings_validation import (
    available_precision, canonical_precision, model_precision, state_precision)
from so3lr.mlff.nn.observable.dispersion_ref_data import check_atomic_numbers_supported
from so3lr.mlff.utils.kspace_utils import setup_kspace_grid
from so3lr.mlff.utils.param_utils import MAX_NUM_THEORY_LEVELS
from so3lr.pbc import cell_heights, is_fully_periodic, lattice_rows
from so3lr.structure_info import info_changes, recorded_charge_and_unpaired, spin_key_note

import glp.neighborlist
from glp.calculators.utils import get_strain, strain_system
from glp import System
from glp.graph import system_to_graph
from glp.neighborlist import cast, cell_dimensions, inv33, quadratic_neighbor_list

SpatialPartitioning = namedtuple(
    "SpatialPartitioning",
    (
        "allocate_fn",
        "update_fn",
        "cutoff",
        "lr_cutoff",
        "skin",
        "capacity_multiplier",
        "buffer_size_multiplier"
    )
)

logger = logging.getLogger("SO3LR")


def matrix_to_voigt(matrix):
    """
    Convert a 3x3 matrix to a 6-component stress vector in Voigt notation.

    Args:
        matrix (jnp.ndarray): A 3x3 matrix.

    Returns:
        jnp.ndarray: A 6-component stress vector in Voigt notation.
    """

    # Check input
    if matrix.shape != (3, 3):
        raise ValueError("Input must be a 3x3 matrix. Shape is ", matrix.shape)

    # Form Voigt vector
    voigt_vector = jnp.array(
        [
            matrix[0, 0],
            matrix[1, 1],
            matrix[2, 2],
            (matrix[1, 2] + matrix[2, 1]) / 2,
            (matrix[0, 2] + matrix[2, 0]) / 2,
            (matrix[0, 1] + matrix[1, 0]) / 2
        ]
    )

    return voigt_vector


def calculator_precision(precision, dtype=None):
    """A calculator's run precision (so3lr.md_settings_validation) from ``precision`` and/or
    ``dtype``, the older spelling of the model's (float64: precision float64). Unset: mixed, or
    float32 without x64; a dtype that contradicts precision raises, as do mixed and float64
    without x64."""
    if dtype is not None:
        name = np.dtype(dtype).name
        if precision is None and name == 'float64':
            precision = 'float64'
        if name != model_precision(precision):
            raise ValueError(f"dtype {name} contradicts precision {canonical_precision(precision)}; "
                             "pass precision alone")
    return available_precision({'precision': precision})


_INFO_STATE_KEYS = ('charge', 'multiplicity', 'spin', 'k_grid', 'k_smearing')


class AseCalculatorSparse(Calculator):
    implemented_properties = ['energy', 'forces', 'stress', 'free_energy', 'hessian']
    calculate_stress = False
    _spin_key_note = ''
    matmul_precision = 'highest'

    @classmethod
    def create_from_workdir(
            cls,
            workdir: str,
            calculate_stress: bool = False,
            calculate_hessian: bool = False,
            lr_neighbors_bool: bool = True,
            lr_cutoff: float = 10.,
            dispersion_energy_cutoff_lr_damping: float = 2.,
            capacity_multiplier: float = 1.25,
            buffer_size_multiplier: float = 1.25,
            skin: float = 0.,
            add_energy_shift: bool = False,
            dtype: Optional[np.dtype] = None,
            model: str = 'so3krates',
            head_index: int = 5,
            has_aux: bool = False,
            from_file: bool = False,
            observables: Optional[Sequence[str]] = None,
            output_atom_indices: Optional[Sequence[int]] = None,
            kspace_electrostatics: Optional[str] = None,
            kspace_smearing: Optional[float] = None,
            kspace_spacing: Optional[float] = None,
            charge_embed_total_charge: Optional[float] = None,
            charge_equilibration_total_charge: Optional[float] = None,
            neighbor_backend: str = 'auto',
            precision: Optional[str] = None,
            matmul_precision: str = 'highest',
            **kwargs
    ):
        # before the model loads; the older default: a float64 model
        precision = calculator_precision(precision, np.float64 if dtype is None and precision is None else dtype)
        dtype = np.dtype(model_precision(precision))
        if observables is not None and len(observables) > 0:
            output_intermediate_quantities = [o.replace('_grad','').replace('_jac','') for o in (observables)]
        else:
            output_intermediate_quantities = None

        long_range_kwargs = dict(
            cutoff_lr=lr_cutoff,
            dispersion_energy_cutoff_lr_damping=dispersion_energy_cutoff_lr_damping,
            neighborlist_format_lr='sparse',  # ASECalculator has sparse format.
            **kwargs
        )

        # ``kspace_electrostatics`` selects the k-space method for BOTH the grid
        # built in ``calculate`` and the solver inside the model. Only the grid
        # read it before: the solver is configured from
        # ``long_range_kwargs['coulomb_kspace_method']`` (see
        # load_model_from_workdir), which defaults to 'pme'. Asking for 'ewald'
        # therefore built an Ewald k-point set and fed it to the PME solver --
        # silently wrong energies rather than an error. The CLI never had this
        # problem because it sets coulomb_kspace_method itself (so3lr_md.py).
        #
        # An explicit coulomb_kspace_method (passed through **kwargs) still wins,
        # so the lower-level spelling keeps working unchanged.
        if kspace_electrostatics is not None:
            long_range_kwargs.setdefault('coulomb_kspace_method', kspace_electrostatics)

        mlff_potential = PotentialSparse.create_from_workdir(
            workdir=workdir,
            add_shift=add_energy_shift,
            long_range_kwargs=long_range_kwargs,
            dtype=dtype,
            model=model,
            from_file=from_file,
            output_intermediate_quantities=output_intermediate_quantities,
            # Named explicitly rather than left to **kwargs: **kwargs is folded
            # into long_range_kwargs above, where this would be silently dropped.
            charge_embed_total_charge=charge_embed_total_charge,
            charge_equilibration_total_charge=charge_equilibration_total_charge
        )

        return cls(potential=mlff_potential,
                   head_index=head_index,
                   calculate_stress=calculate_stress,
                   calculate_hessian=calculate_hessian,
                   capacity_multiplier=capacity_multiplier,
                   buffer_size_multiplier=buffer_size_multiplier,
                   skin=skin,
                   lr_neighbors_bool=lr_neighbors_bool,
                   lr_cutoff=lr_cutoff,
                   dtype=dtype,
                   has_aux=has_aux,
                   observables=observables,
                   output_atom_indices=output_atom_indices,
                   kspace_electrostatics=kspace_electrostatics,
                   kspace_smearing=kspace_smearing,
                   kspace_spacing=kspace_spacing,
                   neighbor_backend=neighbor_backend,
                   precision=precision,
                   matmul_precision=matmul_precision,
                   )

    def __init__(
            self,
            potential,
            capacity_multiplier: float,
            buffer_size_multiplier: float,
            skin: float,
            calculate_stress: bool,
            calculate_hessian: bool,
            dtype: np.dtype,
            has_aux: bool,
            head_index: int = 5,
            observables: Optional[Sequence[str]] = None,
            output_atom_indices: Optional[Sequence[int]] = None,
            kspace_electrostatics: Optional[str] = None,
            kspace_smearing: Optional[float] = None,
            kspace_spacing: Optional[float] = None,
            neighbor_backend: str = 'auto',
            precision: Optional[str] = None,
            matmul_precision: str = 'highest',
            *args,
            **kwargs
    ):
        """
        ASE calculator given a StackNet and parameters.

        neighbor_backend:
            'glp'   glp's minimum-image neighbour list, for cells whose heights are all
                    at least 2 * (lr_cutoff + skin); in others it raises.
            'exact' explicit periodic images (matscipy/ASE ``neighbor_list('ijS')``),
                    exact for any cell size and shape, rebuilt every call.
            'auto'  (default) 'exact' whenever the minimum image would be wrong
                    (non-orthorhombic cell, or any height <= 2 * cutoff) or where glp would have
                    to compare all pairs of a large system (ALL_PAIRS_ATOMS), else 'glp'.
                    Finite systems always use 'glp'.

        precision: the run's, as in so3lr's MD: float32 or float64 throughout, or mixed, a float32
        model whose positions, displacements, energy sum and results are float64
        (calculator_precision, which also reads dtype, the model's).

        matmul_precision: what float32 matrix products run in, as in so3lr's MD. 'highest' is full
        float32; JAX's 'default' may use TF32 on GPU, which is faster but rounds the products of the
        cell and the positions too: in a float32 run periodic distances are off by up to 0.03 A.
        """
        if neighbor_backend not in ('auto', 'glp', 'exact'):
            raise ValueError(f"neighbor_backend must be 'auto', 'glp' or 'exact', got {neighbor_backend!r}.")
        self.neighbor_backend = neighbor_backend
        self.matmul_precision = matmul_precision
        self._exact_nb = None
        self._exact_nb_natoms = None
        self._large_box_reported = False

        super(AseCalculatorSparse, self).__init__(*args, **kwargs)

        calculate_obs_grads = False
        if observables is not None and any(obs.endswith('_grad') or obs.endswith('_jac') for obs in observables):
            calculate_obs_grads = True
            print("Calculating observables gradients")
            if output_atom_indices is None:
                raise ValueError("When calculating observables gradients, output_atom_indices must be provided.")
            print(f'Observables: {observables}, output_atom_indices: {output_atom_indices}')

        assert not (calculate_stress and calculate_hessian), "Calculating stress and hessian at the same time is not supported."
        assert not (calculate_stress and calculate_obs_grads), "Calculating stress and observables gradients at the same time is not supported."
        assert not (calculate_hessian and calculate_obs_grads), "Calculating hessian and observables gradients at the same time is not supported."

        def total_energy(graph, aux=has_aux):
            """Total energy of the graph, with the model's aux output when aux is set."""
            out = potential(graph, has_aux=aux)
            energy = (out[0] if aux else out).astype(graph.positions.dtype).sum()
            return (energy, out[1]) if aux else energy

        def energy_at(R, system, neighbors, aux=has_aux):
            return total_energy(_system_to_graph(system._replace(R=R), neighbors), aux)

        def pack(out, **results):
            """The result dict from value_and_grad's value (energy, plus aux when has_aux)."""
            return {'energy': out[0], 'aux': out[1], **results} if has_aux else {'energy': out, **results}

        if calculate_stress:
            def strained_energy(system, strain: jnp.ndarray, neighbors):
                return total_energy(_system_to_graph(strain_system(system, strain), neighbors))

            @jax.jit
            def calculate_fn(system: System, neighbors):
                out, grads = jax.value_and_grad(
                    strained_energy, argnums=(0, 1), allow_int=True, has_aux=has_aux
                )(system, get_strain(), neighbors)
                volume = jnp.abs(jnp.dot(jnp.cross(system.cell[0], system.cell[1]), system.cell[2]))
                return pack(out, forces=-grads[0].R, stress=matrix_to_voigt(grads[1] / volume))

        elif calculate_hessian:
            if output_atom_indices is not None:
                assert len(output_atom_indices) > 0, "output_atom_indices should be non-empty if specified."
                assert np.all(np.diff(output_atom_indices) == 1), "For partial hessian calculation, output_atom_indices should be a contiguous range of indices."
                start_index = output_atom_indices[0]
                end_index = output_atom_indices[-1] + 1  # exclusive
            else:
                start_index, end_index = 0, None

            @jax.jit
            def calculate_fn(system, neighbors):
                penergy_fn = partial(energy_at, system=system, neighbors=neighbors)
                out, grads = jax.value_and_grad(penergy_fn, allow_int=True, has_aux=has_aux)(system.R)
                penergy_no_aux = partial(energy_at, system=system, neighbors=neighbors, aux=False)
                if end_index is None:
                    hessian = jax.hessian(penergy_no_aux, has_aux=False)(system.R)
                else:
                    # Hessian of the energy in the positions of atoms start_index:end_index.
                    def energy_of_slice(r):
                        return penergy_no_aux(jax.lax.dynamic_update_slice_in_dim(system.R, r, start_index, axis=0))
                    hessian = jax.hessian(energy_of_slice, has_aux=False)(system.R[start_index:end_index])
                return pack(out, forces=-grads[start_index:end_index], hessian=hessian)

        elif calculate_obs_grads:

            @partial(jax.jit, static_argnames=('obs_name',))
            def obs_fn_for_name(position, system, neighbors, obs_name):
                return energy_at(position, system, neighbors, aux=True)[1][obs_name]

            # Masking functions to calculate gradients/Jacobians for specific atoms only:

            @partial(jax.jit, static_argnames=('obs_name',))
            def summed_obs_fn_for_name_and_index(index_position, all_position, system, neighbors, obs_name, index):
                position = jax.lax.dynamic_update_index_in_dim(all_position, index_position, index, axis=0)
                return energy_at(position, system, neighbors, aux=True)[1][obs_name].sum()

            @partial(jax.jit, static_argnames=('obs_name',))
            def obs_fn_for_name_and_index(index_position, all_position, system, neighbors, obs_name, index):
                position = jax.lax.dynamic_update_index_in_dim(all_position, index_position, index, axis=0)
                return energy_at(position, system, neighbors, aux=True)[1][obs_name]

            # Value and gradient of a scalar-valued function:

            @partial(jax.jit, static_argnames=('obs_name',))
            def summed_obs_value_and_grad_fn(system, neighbors, obs_name, index):
                return jax.value_and_grad(
                    summed_obs_fn_for_name_and_index,
                )(system.R[index], system.R, system, neighbors, obs_name, index)

            @partial(jax.jit, static_argnames=('obs_name',))
            def obs_jacobian_fn(system, neighbors, obs_name, index):
                return jax.jacobian(
                    obs_fn_for_name_and_index,
                )(system.R[index], system.R, system, neighbors, obs_name, index)

            def calculate_fn(system, neighbors):
                obs_grad_dict = {}
                for o in observables:
                    obase = o.replace('_grad', '').replace('_jac', '')
                    values = obs_fn_for_name(system.R, system, neighbors, obase)
                    if o.endswith('_grad'):
                        # The gradient of the summed observable, not of the atomic one: atomic
                        # energies would need a factor 2 to give the total-energy gradient.
                        obs_grad_dict[o] = {index: [values[index], summed_obs_value_and_grad_fn(system, neighbors, obase, index)[1]] for index in output_atom_indices}
                    elif o.endswith('_jac'):
                        if 'energy' in o:
                            raise NotImplementedError("Energy is a scalar observable, its Jacobian is not defined.")
                        obs_grad_dict[o] = {index: [values[index], obs_jacobian_fn(system, neighbors, obase, index)] for index in output_atom_indices}
                    else:
                        obs_grad_dict[o] = values[jnp.array(output_atom_indices)]

                return {'energy': None, 'aux': obs_grad_dict}

        else:
            @jax.jit
            def calculate_fn(system, neighbors):
                out, grads = jax.value_and_grad(
                    lambda system: total_energy(_system_to_graph(system, neighbors)),
                    allow_int=True, has_aux=has_aux,
                )(system)
                return pack(out, forces=-grads.R)

        self.calculate_fn = calculate_fn
        self.calculate_stress = calculate_stress
        self.neighbors = None
        self.spatial_partitioning = None
        self._glp_cell = None   # the cell of glp's list; None in free space
        self._glp_natoms = None
        self.capacity_multiplier = capacity_multiplier
        self.buffer_size_multiplier = buffer_size_multiplier
        self.skin = skin
        self.cutoff = potential.cutoff  # cutoff for the local neighbor list
        # Elements the model may be asked about (None if the potential was built
        # without that information); checked per structure in ``calculate``.
        self.supported_atomic_numbers = getattr(
            potential, 'supported_atomic_numbers', None)

        # Check if the ML potential has long-range components
        long_range_bool = potential.long_range_bool

        # Determine the cutoff for the neighborlist.
        if long_range_bool is False:
            # Corresponds to having a (semi)-local ML potential as constructed by MPNN.
            logger.info(
                f'Running a local model with local cutoff {potential.cutoff}.'
            )
            self.lr_cutoff = -1.
            # Setting neighborlist cutoff to -1 corresponds to long range indices which equal the local indices.
            # Currently, NL list implementation does not allow to skip the calculation of lr indices as a whole.
            # TODO(kabylda): Maybe fix this? Not sure about the overhead due to this for a local model.
        else:
            # Corresponds to having a (semi)-local ML potential as constructed by MPNN and a long-range part
            # of electrostatics and/or dispersion energy.

            if potential.long_range_cutoff is None:
                logger.info(
                    f'Running a model with long-range corrections. The local cutoff is {potential.cutoff} Ang and '
                    f'no explicit long-range cutoff.'
                )
                # Take all atoms into account for long range NL list calculation if the potential has no cutoff
                # but is long-ranged. Can only be applied for structures in vacuum.
                self.lr_cutoff = 1e6
            else:
                logger.info(
                    f'Running a model with long-range corrections. The local cutoff is {potential.cutoff} Ang and '
                    f'the long-range cutoff is {potential.long_range_cutoff}.'
                )
                # Take all atoms up to long range cutoff for long range NL list calculation into account.
                # Common setting for simulations in a box of water.
                self.lr_cutoff = potential.long_range_cutoff

        # the geometry's dtype (the model's is the potential's)
        self.precision = calculator_precision(precision, dtype)
        self.dtype = np.dtype(state_precision(self.precision))
        self.head_index = head_index
        self.kspace_electrostatics = kspace_electrostatics
        self.kspace_smearing = kspace_smearing
        self.kspace_spacing = kspace_spacing
        self._kspace_reported_source = None
        self._k_grid_key, self._k_args = None, {}
        self._spin_key_note = ''

        if self.kspace_electrostatics is not None:
            if self.kspace_smearing is None or self.kspace_spacing is None:
                raise ValueError('kspace_electrostatics requires both kspace_smearing and '
                                 'kspace_spacing when passed to the ASE calculator.')

    def check_state(self, atoms, tol=1e-15):
        return list(super().check_state(atoms, tol=tol)) + info_changes(
            self.atoms, atoms, _INFO_STATE_KEYS
        )

    def calculate(self, atoms=None, *args, **kwargs):
        super(AseCalculatorSparse, self).calculate(atoms, *args, **kwargs)
        if atoms is None:
            atoms = self.atoms

        pbc_periodic = is_fully_periodic(
            atoms.get_pbc(), context=f'{type(self).__name__}.calculate')

        if self.calculate_stress and not pbc_periodic:
            raise ValueError(
                f'{type(self).__name__} cannot compute stress for a non-periodic structure '
                '(set pbc=True in all three axes or disable calculate_stress).'
            )

        # Reject elements the free-atom reference tables do not cover, here where
        # the structure is still eager and nameable. Past this point the lookups are
        # jnp.take under jit, which resolves an out-of-range Z by JAX's
        # out-of-bounds policy instead of raising -- a plausible number taken from
        # the wrong element, with nothing to indicate it happened.
        check_atomic_numbers_supported(
            atoms.get_atomic_numbers(), self.supported_atomic_numbers,
            context=f'{type(self).__name__}.calculate',
        )

        charge, unpaired = recorded_charge_and_unpaired(atoms)
        total_charge = 0.0 if charge is None else float(charge)
        num_unpaired = 0.0 if unpaired is None else float(unpaired)
        note = spin_key_note(atoms)
        if note and self._spin_key_note != note:
            logger.info(note)
            self._spin_key_note = note
        # NumPy leaves with the dtypes of glp's atoms_to_system: made with eager jnp calls, they
        # took several times as long as the model.
        # No cell for a pbc=False molecule that carries a bounding box: glp would
        # minimum-image its edges.
        cell = np.array(atoms.get_cell(), dtype=self.dtype).T if pbc_periodic else None
        system = System(
            R=atoms.get_positions().astype(self.dtype), Z=atoms.get_atomic_numbers().astype(np.int16), cell=cell,
            total_charge=np.array([total_charge], dtype=self.dtype),
            num_unpaired_electrons=np.array([num_unpaired], dtype=self.dtype),
            k_grid=atoms.info.get('k_grid'), k_smearing=atoms.info.get('k_smearing'),
            # The level-of-theory head to predict with.
            theory_mask=np.eye(MAX_NUM_THEORY_LEVELS, dtype=self.dtype)[[self.head_index]],
        )

        has_atoms_k_grid = 'k_grid' in atoms.info
        has_atoms_k_smearing = 'k_smearing' in atoms.info
        if has_atoms_k_grid != has_atoms_k_smearing:
            raise ValueError(
                'atoms.info must define both k_grid and k_smearing together '
                'for ASE k-space electrostatics.'
            )

        kspace_source = None
        kspace_message = None
        if has_atoms_k_grid:
            if not pbc_periodic:
                raise ValueError(
                    'atoms.info k_grid/k_smearing require a fully periodic system.'
                )
            if self.kspace_electrostatics is not None:
                kspace_source = 'atoms.info.override'
                kspace_message = ('Using k-space grid from atoms.info; it overrides ASE '
                                  'calculator k-space kwargs.')
            else:
                kspace_source = 'atoms.info'
                kspace_message = 'Using k-space grid from atoms.info.'

        if self.kspace_electrostatics is not None and not has_atoms_k_grid:
            if not pbc_periodic:
                kspace_source = 'kwargs.ignored'
                kspace_message = ('Ignoring ASE calculator k-space kwargs because the system '
                                  'is non-periodic.')
            else:
                kspace_source = 'kwargs.generated'
                kspace_message = (f'Generating {self.kspace_electrostatics.upper()} k-space '
                                  'grid from ASE calculator kwargs.')
                system = system._replace(**self._k_grid(cell))

        if kspace_source is not None and self._kspace_reported_source != kspace_source:
            logger.info(kspace_message)
            self._kspace_reported_source = kspace_source

        with jax.default_matmul_precision(self.matmul_precision):
            if pbc_periodic and self._use_exact(atoms):
                neighbors = self._exact_neighbors(atoms)
            else:
                try:
                    neighbors = self._glp_neighbors(
                        system, allow_exact_fallback=pbc_periodic and self.neighbor_backend == 'auto')
                except _NeedsExact:
                    self._report_large_box(len(atoms))
                    neighbors = self._exact_neighbors(atoms)

            output = jax.device_get(self.calculate_fn(system, neighbors))

        def _to_numpy(x):
            arr = np.array(x, self.dtype)
            return arr.item() if arr.ndim == 0 else arr
        self.results = jax.tree_util.tree_map(_to_numpy, output)
        if self.results.get('energy') is not None:
            self.results['free_energy'] = self.results['energy']

    def _k_grid(self, cell):
        """The k-space grid and smearing for this cell, set up again only when the cell or a setting changes."""
        settings = self.kspace_electrostatics, self.kspace_smearing, self.kspace_spacing
        key = cell.tobytes(), settings
        if key != self._k_grid_key:
            k_grid, k_smearing = setup_kspace_grid(*settings, cell.T, k_grid=self._k_args.get('k_grid'),
                                                   dtype=self.dtype)
            self._k_grid_key, self._k_args = key, dict(k_grid=k_grid, k_smearing=k_smearing)
        return self._k_args

    def _glp_neighbors(self, system, allow_exact_fallback=False):
        """glp's minimum-image neighbour list, (re)allocated when it is incomplete, the
        atom count changes, or the structure goes between free space and a box (glp's
        update keeps the periodicity of the allocation: a list allocated without a cell
        takes no periodic images). glp's update looks at the atoms' movement alone, so a new
        cell around unmoved atoms has to force it."""
        R, cell, n_atoms = system.R, system.cell, len(system.R)
        # glp itself looks at the diagonal of the cell, which in a skewed one exceeds the heights.
        # The margin is for rounding: a box of exactly two cutoffs is wide enough.
        needed = 2 * (max(self.cutoff, self.lr_cutoff) + self.skin)
        if cell is not None and cell_heights(cell.T).min() < needed - 1e-4:
            raise RuntimeError(f"The cell is too narrow for glp's neighbour list, which needs heights of at least "
                               f"{needed:g} A. Use neighbor_backend='exact'.")
        if (
            self.spatial_partitioning is not None
            and (self._glp_cell is None) == (cell is None)
            and self._glp_natoms == n_atoms
            and (cell is None or self.neighbors.cell_list is None or exact_neighbors.is_orthorhombic(cell))
        ):
            cell_changed = cell is not None and not np.array_equal(cell, self._glp_cell)
            neighbors = self.spatial_partitioning.update_fn(
                R, self.neighbors, new_cell=cell, force_update=cell_changed)
            # On update glp folds an over-full or too-small cell list into overflow.
            if not neighbors.overflow:
                self.neighbors, self._glp_cell = neighbors, cell
                return neighbors
            logger.info('Re-allocating neighbours.')
        if (
            allow_exact_fallback
            and cell is not None
            and n_atoms > ALL_PAIRS_ATOMS
            and not cell_list_is_better(
                jnp.asarray(R), cell, self.cutoff, self.lr_cutoff, self.skin, self.buffer_size_multiplier)
        ):
            self.neighbors = self.spatial_partitioning = None
            raise _NeedsExact
        neighbors, spatial_partitioning = neighbor_list(
            positions=jnp.asarray(R),
            cell=cell,
            cutoff=self.cutoff,
            skin=self.skin,
            capacity_multiplier=self.capacity_multiplier,
            buffer_size_multiplier=self.buffer_size_multiplier,
            lr_cutoff=self.lr_cutoff,
        )
        # On allocation it does not, so check the cell list here as well.
        cell_list = neighbors.cell_list
        if neighbors.overflow or (cell_list is not None and cell_list.reallocate):
            raise RuntimeError(
                'glp could not allocate a complete neighbour list (cell too small for the cutoffs, or a '
                "cell over-full at allocation). Use neighbor_backend='exact'.")
        # Kept only when complete: the next call would reuse it as it is if no atom moves.
        self.neighbors, self.spatial_partitioning = neighbors, spatial_partitioning
        self._glp_cell, self._glp_natoms = cell, n_atoms
        return neighbors

    # ------------------------------------------------------------------ exact PBC
    def _long_range_cutoff(self):
        """The long-range cutoff for the exact list; None for a local model."""
        if self.lr_cutoff <= 0:
            return None
        if self.lr_cutoff >= 1e5:
            raise ValueError(
                'This long-range model has no explicit long-range cutoff, which is only '
                'defined in vacuum; a periodic system needs a finite lr_cutoff.')
        return self.lr_cutoff

    def _report_large_box(self, n_atoms):
        if not self._large_box_reported:
            logger.info("%d atoms in a box glp's cell list does not fit: using the exact neighbour list, "
                        "which is rebuilt on the CPU every call (about a second for 10,000 atoms).", n_atoms)
            self._large_box_reported = True

    def _use_exact(self, atoms):
        """Whether a fully periodic structure needs explicit periodic images."""
        if self.neighbor_backend != 'auto':
            return self.neighbor_backend == 'exact'
        raw_cell = np.array(atoms.get_cell())
        if exact_neighbors.needs_exact(raw_cell, self.cutoff, self._long_range_cutoff(), self.skin):
            return True
        if len(atoms) <= ALL_PAIRS_ATOMS:
            return False
        dtype = getattr(self, 'dtype', np.float32)
        cell = raw_cell.astype(dtype).T
        if (
            self.neighbors is not None
            and self.neighbors.cell_list is not None
            and getattr(self, '_glp_natoms', None) == len(atoms)
            and cell_list_is_complete(cell, self.cutoff, self.lr_cutoff, self.skin)
        ):
            return False
        if cell_list_is_better(
                atoms.positions.astype(dtype), cell, self.cutoff, self.lr_cutoff, self.skin, self.buffer_size_multiplier):
            return False
        self._report_large_box(len(atoms))
        return True

    def _exact_neighbors(self, atoms):
        prev = self._exact_nb if self._exact_nb_natoms == len(atoms) else None
        self._exact_nb = exact_neighbors.build(atoms, self.cutoff, self._long_range_cutoff(),
                                               prev, multiplier=self.capacity_multiplier)
        self._exact_nb_natoms = len(atoms)
        return jax.device_put(self._exact_nb)


def _system_to_graph(system, neighbors):
    """glp's minimum-image graph, or explicit images for ExactNeighbors.

    With explicit images r_ij = R_j - R_i + S @ cell_rows, so an atom may meet
    several images of one partner, or its own image. glp's System carries the
    lattice as columns; under strain_system both R and the cell deform together,
    so the integer shifts stay valid and every calculate_fn variant (stress,
    hessian, observables) works unchanged on either neighbour type.
    """
    if not isinstance(neighbors, exact_neighbors.ExactNeighbors):
        return system_to_graph(system, neighbors)
    R, rows = system.R, lattice_rows(system.cell)
    ci, cj, ci_lr, cj_lr = neighbors.centers, neighbors.others, neighbors.idx_i_lr, neighbors.idx_j_lr
    edges = add_cell_offsets_sparse(R[cj] - R[ci], rows, neighbors.shifts.astype(R.dtype))
    edges_lr = add_cell_offsets_sparse(R[cj_lr] - R[ci_lr], rows, neighbors.shifts_lr.astype(R.dtype))
    return So3lrGraph(
        positions=R, edges=edges, nodes=system.Z, centers=ci, others=cj,
        mask=ci != R.shape[0], total_charge=system.total_charge,
        num_unpaired_electrons=system.num_unpaired_electrons,
        edges_lr=edges_lr, idx_i_lr=ci_lr, idx_j_lr=cj_lr, cell=system.cell,
        k_grid=system.k_grid, k_smearing=system.k_smearing,
        theory_mask=system.theory_mask)


class _NeedsExact(Exception):
    """glp's cell list overflowed into a configuration beyond int32 above ALL_PAIRS_ATOMS."""


# Above this many atoms 'auto' takes the exact list rather than let glp compare all pairs: that needs
# about 90 bytes per pair of atoms, 9 GB here, as much as so3lr-tauri-m itself, and grows as N^2.
ALL_PAIRS_ATOMS = 10_000
# glp indexes the pairs with int32.
MAX_ALL_PAIRS_ATOMS = 46_340


def _cell_numbers(cells_per_side):
    """Multipliers that number glp's cells z-fastest, the order in which it reads them back. Its own
    are x-fastest, which loses pairs unless x and z hold equally many cells."""
    _, n_y, n_z = cells_per_side
    return jnp.array([n_y * n_z, n_z, 1], dtype=jnp.int32)


def _cell_capacity(positions, cell, cell_size, buffer_size_multiplier):
    """Room in each of glp's cells: for the atoms of the fullest, binned as glp does, and a margin.
    glp's own estimate counts them in other cells: rounding can leave it one fewer along an axis,
    which splits a cluster in the middle of the box and gives too little room, or elsewhere more
    than twice too much. It also miscounts atoms from other images."""
    cells_per_side = jnp.rint(jnp.diag(cell) / jnp.diag(cell_size)).astype(jnp.int32)
    cells = jnp.floor(jnp.dot(positions, inv33(cell_size).T)).astype(jnp.int32) % cells_per_side
    atoms_in_cell = np.unique(np.asarray(cells @ _cell_numbers(cells_per_side)), return_counts=True)[1]
    return jnp.int32(int(atoms_in_cell.max() * buffer_size_multiplier))


# To go once the pinned glp numbers its cells and counts their atoms this way.
glp.neighborlist.compute_hash_constants = _cell_numbers
glp.neighborlist.estimate_cell_capacity = _cell_capacity


def cell_list_is_complete(cell, cutoff, lr_cutoff, skin=0.):
    """Whether glp's cell list finds every pair once: in a skewed cell it loses pairs, with fewer
    than three cells along an axis it counts them twice."""
    cells_per_side = np.diag(cell) / (max(cutoff, lr_cutoff) + skin)
    # A little over 3: glp counts in float32, which can put two cells in a side of three cutoffs.
    return exact_neighbors.is_orthorhombic(cell) and bool(cells_per_side.min() > 3 + 1e-5)


def cell_list_is_better(positions, cell, cutoff, lr_cutoff, skin, buffer_size_multiplier):
    """Whether glp should use its cell list rather than compare all pairs, which cost the same time per
    pair. The cell list checks 27 cells of ``capacity`` places for every atom, against N, and every
    place in the box costs about a sixteenth of an atom more, in memory: at even density it is cheaper
    from about 45 cells. Above ALL_PAIRS_ATOMS it is used wherever it works."""
    if not cell_list_is_complete(cell, cutoff, lr_cutoff, skin):
        return False
    _, cell_size, cells_per_side, _ = cell_dimensions(cell, cast(max(cutoff, lr_cutoff)) + cast(skin))
    capacity = int(_cell_capacity(positions, cell, cell_size, buffer_size_multiplier))
    n_atoms, places = len(positions), capacity * np.prod(np.asarray(cells_per_side, float))
    # Beyond int32 glp's table of neighbours stays empty: every neighbour would silently be atom 0.
    if 27 * capacity * max(n_atoms + 1, places) >= 2 ** 31:
        return False
    return n_atoms > ALL_PAIRS_ATOMS or bool(27 * capacity * (n_atoms + places / 16) < n_atoms ** 2)


def neighbor_list(
        positions: jnp.ndarray,
        cutoff: float,
        lr_cutoff: float,
        skin: float = 0.,
        cell: jnp.ndarray = None,
        capacity_multiplier: float = 1.25,
        buffer_size_multiplier: float = 1.25
):
    """

    Args:
        positions ():
        cutoff ():
        lr_cutoff ():
        skin ():
        cell (): ASE cell.
        capacity_multiplier ():
        buffer_size_multiplier ():

    Returns:

    """
    use_cell_list = cell is not None and cell_list_is_better(
        positions, cell, cutoff, lr_cutoff, skin, buffer_size_multiplier)
    if not use_cell_list and len(positions) > MAX_ALL_PAIRS_ATOMS:
        raise ValueError(
            f"glp's neighbour list would compare all pairs of {len(positions)} atoms, more than the "
            f"{MAX_ALL_PAIRS_ATOMS} it can index. For a periodic system use neighbor_backend='exact'.")
    allocate, update = quadratic_neighbor_list(
        cell,
        cutoff,
        skin,
        capacity_multiplier=capacity_multiplier,
        use_cell_list=use_cell_list,
        lr_cutoff=lr_cutoff,
        buffer_size_multiplier=buffer_size_multiplier
    )
    # glp's overflow flag leaves out the long-range pairs: it drops those without room. Two slots more
    # than it allocates, so that the last but one is taken only when the list is full.
    n_atoms = len(positions)
    neighbors = allocate(positions)
    neighbors = neighbors._replace(**{
        k: jnp.pad(getattr(neighbors, k), (0, 2), constant_values=n_atoms) for k in ('idx_i_lr', 'idx_j_lr')})

    def update_fn(*args, **kwargs):
        new = update(*args, **kwargs)
        return new._replace(overflow=new.overflow | (new.idx_i_lr[-2] != n_atoms))

    return neighbors, SpatialPartitioning(allocate_fn=allocate,
                                          update_fn=jax.jit(update_fn),
                                          cutoff=cutoff,
                                          skin=skin,
                                          capacity_multiplier=capacity_multiplier,
                                          buffer_size_multiplier=buffer_size_multiplier,
                                          lr_cutoff=lr_cutoff
                                          )
