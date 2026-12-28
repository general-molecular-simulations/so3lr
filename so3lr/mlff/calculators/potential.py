"""Potential calculator."""
import functools
import jax
import jax.numpy as jnp
import logging
import numpy as np
import pathlib

from flax import struct
from typing import Any, Callable, Type, Dict, Sequence, Optional

from glp.graph import Graph

from ...model_config import load_model_config, log_ev_cap
from ...pbc import lattice_rows
from ..utils.checkpoint_utils import load_params_from_checkpoint, load_params_pkl
from ..utils.training_utils import expand_observables_to_theory_levels
from ..nn.stacknet.observable_function_sparse import get_observable_fn_sparse
from ..nn.observable.dispersion_ref_data import supported_atomic_numbers_for_config
from ml_collections import config_dict
from ..config import from_config


def cast_float_params(params, dtype):
    """params with every floating-point array in dtype. A run computes in its own precision
    only so: what is made of parameters alone (the charge and spin embedding's softplus(q.k),
    the legacy so3lr's ZBL coefficients) stays in the checkpoint's float32 otherwise."""
    return jax.tree_util.tree_map(
        lambda v: jnp.asarray(v, dtype) if jnp.issubdtype(jnp.asarray(v).dtype, jnp.floating) else v, params)


def require_x64(dtype):
    """Raise for float64 without x64, which JAX truncates to float32 with a warning only."""
    if dtype is not None and np.dtype(dtype) == np.float64 and not jax.config.jax_enable_x64:
        raise ValueError("float64 needs jax.config.update('jax_enable_x64', True) first")


def full_float32(fn):
    """fn with its matrix products in full float32, as in so3lr's MD, unless the caller has set
    jax_default_matmul_precision. JAX's own default may be TF32 on GPU: faster, but its three
    digits put distances off by about 0.01 A and energies by about 2 meV per atom."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with jax.default_matmul_precision(jax.config.jax_default_matmul_precision or 'highest'):
            return fn(*args, **kwargs)
    return wrapped


def load_hyperparameters(workdir: str):
    """Load hyperparameters from workdir (see ``so3lr.model_config``)."""
    return config_dict.ConfigDict(load_model_config(workdir))


def build_long_range_kwargs(
        lr_cutoff,
        dispersion_energy_cutoff_lr_damping,
        neighborlist_format_lr,
        kspace_electrostatics=None,
        kspace_interp_nodes=4,
        kspace_dispersion=None,
        kspace_dispersion_interp_nodes=4,
):
    """Translate user-facing k-space names into the keys load_model_from_workdir reads.

    ``kspace_electrostatics`` -> ``coulomb_kspace_method``, ``kspace_dispersion ==
    'ewald'`` -> ``dispersion_kspace_do_ewald``. A key left out falls back to the
    consumer's default ('pme' for electrostatics, off for dispersion), so None
    here means "do not override".
    """
    kw = dict(
        cutoff_lr=lr_cutoff,
        dispersion_energy_cutoff_lr_damping=dispersion_energy_cutoff_lr_damping,
        neighborlist_format_lr=neighborlist_format_lr,
    )
    if kspace_electrostatics is not None:
        kw['coulomb_kspace_method'] = kspace_electrostatics
        kw['coulomb_kspace_interp_nodes'] = kspace_interp_nodes
    if kspace_dispersion is not None:
        kw['dispersion_kspace_do_ewald'] = (kspace_dispersion == 'ewald')
        kw['dispersion_kspace_interp_nodes'] = kspace_dispersion_interp_nodes
    return kw


def load_model_from_workdir(
        workdir: str,
        model='so3krates',
        long_range_kwargs: Dict[str, Any] = None,
        from_file: bool = False,
        output_intermediate_quantities: Optional[Sequence[str]] = None,
        charge_embed_total_charge: Optional[float] = None,
        charge_equilibration_total_charge: Optional[float] = None
):
    """Load model and parameters from workdir with advanced features support."""
    cfg = load_hyperparameters(workdir)

    # Inference-time override for the charge fed to the charge embedding only;
    # charge equilibration keeps using the graph's true total_charge. Set
    # unconditionally (not just for long-range models) and read back in
    # from_config.make_so3krates_sparse_from_config. Kept off ``cfg.model`` so it
    # cannot be mistaken for a trained architecture choice.
    cfg.charge_embed_total_charge = charge_embed_total_charge
    cfg.charge_equilibration_total_charge = charge_equilibration_total_charge

    dispersion_energy_bool = cfg.model.dispersion_energy_bool
    electrostatic_energy_bool = cfg.model.electrostatic_energy_bool

    # For local model both are false.
    if (electrostatic_energy_bool is True) or (dispersion_energy_bool is True):
        if long_range_kwargs is None:
            raise ValueError(
                "For a potential with long-range electrostatic and/or dispersion corrections, long_range_kwargs must "
                f"be specified. Received {long_range_kwargs=}."
            )

        cutoff_lr = long_range_kwargs['cutoff_lr']
        neighborlist_format = long_range_kwargs['neighborlist_format_lr']
        if cutoff_lr is not None:
            if cutoff_lr <= 0:
                raise ValueError(
                    f"For a potential with long range components the long range cutoff value must be greater "
                    f"than zero. received {cutoff_lr=}."
                )

        cfg.model.cutoff_lr = cutoff_lr
        cfg.neighborlist_format_lr = neighborlist_format

        cfg.electrostatic_energy_kspace_method = long_range_kwargs.get('coulomb_kspace_method', 'pme')
        cfg.electrostatic_energy_kspace_interp_nodes = int(long_range_kwargs.get('coulomb_kspace_interp_nodes', 4))

        cfg.dispersion_energy_kspace_do_ewald_bool = long_range_kwargs.get('dispersion_kspace_do_ewald', None)
        cfg.dispersion_energy_kspace_interp_nodes = int(long_range_kwargs.get('dispersion_kspace_interp_nodes', 4))

        if dispersion_energy_bool is True:
            dispersion_energy_cutoff_lr_damping = long_range_kwargs['dispersion_energy_cutoff_lr_damping']
            if cutoff_lr is not None:
                if dispersion_energy_cutoff_lr_damping is None:
                    raise ValueError(
                        f"dispersion_energy_cutoff_lr_damping must not be None if dispersion_energy_bool is True and "
                        f"cutoff_lr has a finite value. received {dispersion_energy_bool=}, {cutoff_lr=} and "
                        f"{dispersion_energy_cutoff_lr_damping=}."
                    )
                if not (0 < dispersion_energy_cutoff_lr_damping <= cutoff_lr):
                    raise ValueError(
                        f"dispersion_energy_cutoff_lr_damping must satisfy "
                        f"0 < dispersion_energy_cutoff_lr_damping <= cutoff_lr. "
                        f"received {dispersion_energy_cutoff_lr_damping=} and {cutoff_lr=}."
                    )
            if cutoff_lr is None:
                if dispersion_energy_cutoff_lr_damping is not None:
                    raise ValueError(
                        f"dispersion_energy_cutoff_lr_damping must be None if dispersion_energy_bool is True and "
                        f"cutoff_lr is infinite (specified via lr_cutoff=None). received {dispersion_energy_bool=}, "
                        f"{dispersion_energy_cutoff_lr_damping=} and {cutoff_lr=}"
                    )
            cfg.model.dispersion_energy_cutoff_lr_damping = dispersion_energy_cutoff_lr_damping

    if from_file is True:
        params = load_params_pkl(pathlib.Path(workdir) / 'params.pkl')
    else:
        params = load_params_from_checkpoint(pathlib.Path(workdir) / 'checkpoints')

    if model == 'so3krates':
        net = from_config.make_so3krates_sparse_from_config(
            cfg,
            output_intermediate_quantities=output_intermediate_quantities
        )
    else:
        raise ValueError(
            f'{model=} is not a valid model.'
        )
    log_ev_cap(workdir, cfg.model)

    # Expand a single-theory-level checkpoint to the multi-head energy readout.
    # Canonical implementation; the inference and training paths share it so they
    # cannot drift (they had: the copies disagreed about the optional final bias).
    params = expand_observables_to_theory_levels(params)

    return net, params


@struct.dataclass
class PotentialSparse:
    cutoff: float = struct.field(pytree_node=False)

    long_range_bool: bool = struct.field(pytree_node=False)
    long_range_cutoff: float = struct.field(pytree_node=False)

    potential_fn: Callable[[Graph, bool], jnp.ndarray] = struct.field(pytree_node=False)
    dtype: Type = struct.field(pytree_node=False)
    # Atomic numbers this model may be asked about, so callers can reject
    # unsupported elements before they reach the jitted gathers. Optional
    # (default None = unknown, no check) so externally-constructed instances keep
    # working unchanged.
    supported_atomic_numbers: Optional[frozenset] = struct.field(
        pytree_node=False, default=None)

    @classmethod
    def create_from_workdir(
            cls,
            workdir: str,
            from_file: bool = False,
            add_shift: bool = False,
            long_range_kwargs: Dict[str, Any] = None,
            dtype=jnp.float32,
            model: str = 'so3krates',
            output_intermediate_quantities: Optional[Sequence[str]] = None,
            charge_embed_total_charge: Optional[float] = None,
            charge_equilibration_total_charge: Optional[float] = None
    ):
        """
        Create potential from workdir with full feature support.

        Args:
            workdir: Path to checkpoint directory
            from_file: Whether to load from pickle file
            add_shift: Whether to add energy shift
            long_range_kwargs: Dictionary with keyword arguments for the long-range modules
            dtype: the model's dtype; the graph is cast to it (its edges formed before, in
                the positions' dtype, as jaxmd_utils.neighbor_list_featurizer does)
            model: Model type ('so3krates')
            output_intermediate_quantities: Optional sequence of intermediate quantities to output
            charge_embed_total_charge: Override the total charge seen by the charge
                embedding (None -> use the system's total charge).
            charge_equilibration_total_charge: Override the total charge that charge
                equilibration conserves to (None -> use the system's total charge).
                Independent of the embedding override.

        Returns:
            PotentialSparse instance
        """
        require_x64(dtype)

        if add_shift is True and (dtype == np.float32 or dtype == jnp.float32):
            logging.warning(
                'Energy shift is enabled but float32 precision is used.'
                ' For large absolute energy values, this can lead to floating point errors in the energies.'
                ' If you do not need the absolute energy values since only relative ones are important, we'
                ' suggest to disable the energy shift since increasing the precision slows down'
                ' computation.'
            )

        # Load model with advanced features support
        net, params = load_model_from_workdir(
            workdir=workdir,
            from_file=from_file,
            model=model,
            long_range_kwargs=long_range_kwargs,
            output_intermediate_quantities=output_intermediate_quantities,
            charge_embed_total_charge=charge_embed_total_charge,
            charge_equilibration_total_charge=charge_equilibration_total_charge
        )
        params = cast_float_params(params, dtype)

        cfg = load_hyperparameters(workdir=workdir)

        net.reset_input_convention('displacements')
        net.reset_output_convention('per_atom')

        long_range_bool = (cfg.model.electrostatic_energy_bool is True) or (cfg.model.dispersion_energy_bool is True)

        # Which elements this model may be asked about: the reference tables it
        # indexes intersected with what it was trained on (v1 SO3LR: the eight
        # biomolecular elements; v2: Z = 1..85).
        supported_z = supported_atomic_numbers_for_config(cfg.model)

        cutoff = cfg.model.cutoff

        if add_shift:
            shifts = {
                int(k): float(v)
                for k, v in dict(cfg.data.energy_shifts).items()
                if int(k) >= 0
            }
            max_z = max(shifts, default=0)
            keys = jnp.asarray(list(shifts.keys()), dtype=jnp.int32)
            vals = jnp.asarray(list(shifts.values()), dtype=dtype)
            shift_table = jnp.full(max_z + 1, jnp.nan, dtype=dtype).at[keys].set(vals)

            def shift(v, z):
                return v.reshape(-1) + shift_table.at[z].get(
                    mode='fill', fill_value=jnp.nan, wrap_negative_indices=False
                )
        else:
            def shift(v, z):
                return v

        obs_fn = get_observable_fn_sparse(net)

        def graph_to_mlff_input(graph: Graph):
            # Enhanced graph conversion with advanced field support
            x = {
                'positions': graph.positions,
                'displacements': graph.edges,
                'atomic_numbers': graph.nodes,
                'idx_i': graph.centers,
                'idx_j': graph.others,
                'total_charge': graph.total_charge,
                'num_unpaired_electrons': graph.num_unpaired_electrons,
                # Graph.cell is columns; the model's k-space solvers take rows.
                'cell': lattice_rows(getattr(graph, 'cell', None)),
                'theory_mask': getattr(graph, 'theory_mask', None),
                'k_grid': getattr(graph, 'k_grid', None),
                'k_smearing': getattr(graph, 'k_smearing', None),
                'k_grid_disp': getattr(graph, 'k_grid_disp', None),
                'k_smearing_disp': getattr(graph, 'k_smearing_disp', None),
                'residue_charge': getattr(graph, 'residue_charge', None),
                'residue_segments': getattr(graph, 'residue_segments', None),
            }
            if long_range_bool is True:
                x_lr = {
                    'displacements_lr': graph.edges_lr,
                    'idx_i_lr': graph.idx_i_lr,
                    'idx_j_lr': graph.idx_j_lr,
                }
                x.update(x_lr)

            return x

        def potential_fn(graph: Graph, has_aux: bool = False):
            x = graph_to_mlff_input(cast_float_params(graph, dtype))
            y = obs_fn(params, **x)

            shifted_energy = shift(y['energy'], x['atomic_numbers']).reshape(-1).astype(dtype)

            if has_aux:
                aux = jax.tree_util.tree_map(lambda u: u.astype(dtype), y)
                return shifted_energy, aux
            else:
                return shifted_energy

        return cls(
            cutoff=cutoff,
            long_range_bool=long_range_bool,
            long_range_cutoff=long_range_kwargs['cutoff_lr'] if long_range_bool is True else None,
            potential_fn=full_float32(potential_fn),
            dtype=dtype,
            supported_atomic_numbers=supported_z
        )

    def __call__(
            self,
            graph: Graph,
            has_aux: bool = False
    ) -> jnp.ndarray:
        """Call the potential function on a graph."""
        return self.potential_fn(graph, has_aux)
