import jax
import jax.numpy as jnp

from functools import partial
from jax_md import partition
from jax_md.space import DisplacementOrMetricFn, Box, transform
import numpy as np

from so3lr.graph import Graph
from so3lr.mlff.utils.kspace_utils import (
    _net_force_dtype,
    net_force_weights,
    remove_net_force_array,
)

# Per-overflow neighbour-list headroom (extra_capacity), added at each reallocation in a
# row and reset once a step runs (so3lr md and So3lrEngine).
OVERFLOW_EXTRA_SR = 2
OVERFLOW_EXTRA_LR = 8


def nbrs_cutoff(potential):
    """The longest cutoff the neighbour lists use: the long-range one, or the
    short-range one for a model without long-range parts."""
    return potential.long_range_cutoff if potential.long_range_cutoff is not None else potential.cutoff


@jax.custom_jvp
def _without_net_force_uniform(R):
    return R


@_without_net_force_uniform.defjvp
def _without_net_force_uniform_jvp(primals, tangents):
    R, = primals
    dR, = tangents
    acc_dt = _net_force_dtype(jnp.promote_types(dR.dtype, jnp.float64))
    shift = jnp.sum(dR.astype(acc_dt), axis=0, keepdims=True) / dR.shape[0]
    return R, dR - jnp.broadcast_to(shift, dR.shape).astype(dR.dtype)


@jax.custom_jvp
def _without_net_force_weighted(R, weights):
    return R


@_without_net_force_weighted.defjvp
def _without_net_force_weighted_jvp(primals, tangents):
    R, weights = primals
    dR, _ = tangents
    acc_dt = _net_force_dtype(jnp.promote_types(dR.dtype, jnp.float64))
    w = jnp.asarray(weights, dtype=acc_dt)
    # Forward tangent projects out COM displacement sum(w * dR); its transpose (VJP/grad)
    # subtracts w * sum(g) from every atom's gradient, with broadcast before cast so reverse
    # mode sums cotangents in acc_dt just like remove_net_force_array.
    shift = jnp.sum(w * dR.astype(acc_dt), axis=0, keepdims=True)
    return R, dR - jnp.broadcast_to(shift, dR.shape).astype(dR.dtype)


def without_net_force(R, masses=None, *, weights=None):
    """Identity on the positions whose derivative drops the net force over atoms.

    Smooth PME (and the dispersion PME) is not translation invariant: the charges
    are spread on a mesh fixed in space, so the analytic forces carry a small net
    force (~1e-3 of the atomic forces), and nothing else in the model cancels it.
    Over an MD run it accumulates into a drift of the whole box, which the MSD
    then counts as diffusion.

    With ``masses`` (or precomputed ``weights`` of shape ``(n, 1)`` from
    :func:`net_force_weights`), each atom's force loses ``(m_i / M_tot) * F_net``
    so every atom receives the same acceleration shift ``-F_net / M_tot`` and zero
    spurious internal work is done when ``P_COM = 0``. With ``masses=None`` and
    ``weights=None``, every atom's force loses the uniform mean ``F_net / n``.
    The energy is unchanged, and so is its derivative with respect to the box
    (the pressure): the box enters after the positions.
    """
    if weights is not None and masses is not None:
        raise ValueError("Pass either masses or weights, not both")
    if weights is None and masses is None:
        return _without_net_force_uniform(R)
    if weights is None:
        weights = net_force_weights(R.shape[0], masses)
    elif weights.shape != (R.shape[0], 1):
        raise ValueError(f"weights must have shape ({R.shape[0]}, 1), got {weights.shape}")
    return _without_net_force_weighted(R, weights)


@partial(jax.custom_jvp, nondiff_argnums=(0,))
def _call_full_float32(fn, args, closed_over):
    with jax.default_matmul_precision('highest'):
        return fn(*args, *closed_over)


@_call_full_float32.defjvp
def _call_full_float32_jvp(fn, primals, tangents):
    with jax.default_matmul_precision('highest'):
        return jax.jvp(lambda args, closed_over: fn(*args, *closed_over), primals, tangents)


def _full_float32_geometry(fn):
    """potential.full_float32 for a function that calls jax-md's space.transform, and for its
    derivative: JAX traces transform's own rule where the derivative is taken, outside fn in
    grad(jit(energy_fn)), so fn gets a rule that sets the precision itself."""
    def wrapped(*args, **kwargs):
        if jax.config.jax_default_matmul_precision is not None:  # the caller's choice
            return fn(*args, **kwargs)
        with jax.default_matmul_precision('highest'):  # a custom_jvp function may not close over a traced box
            converted, closed_over = jax.closure_convert(lambda *args: fn(*args, **kwargs), *args)
        return _call_full_float32(converted, args, closed_over)
    return wrapped


def neighbor_list_featurizer(
        displacement_fn,
        species,
        total_charge: float = 0.0,
        precision=None,
        fractional_coordinates: bool = True,
        num_unpaired_electrons: float = 0.0,
):
    """Build an MLFF :class:`Graph` from positions + short/long-range neighbors.

    This is the single, shared featurizer used both by the public
    :func:`to_jax_md` helper and by the CLI MD engine (which imports it as
    ``neighbor_list_featurizer_custom``).

    Args:
        precision: the model's dtype. Displacements are formed in the dtype of
            ``R`` and the graph's floating arrays are cast to ``precision`` after,
            so a float64 MD state around a float32 model keeps float64 edges up to
            the model. ``None`` leaves the graph in ``R.dtype`` (PotentialSparse
            casts it to its own dtype).
    """
    from so3lr.mlff.calculators.potential import cast_float_params, full_float32
    displacement_fn = _full_float32_geometry(displacement_fn)
    to_real = _full_float32_geometry(transform)

    def featurize(R, neighbor, neighbor_lr, **kwargs):
        idx_i = neighbor[0]  # shape: P
        idx_j = neighbor[1]  # shape: P
        idx_i_lr = neighbor_lr[0]  # shape: P
        idx_j_lr = neighbor_lr[1]  # shape: P

        Ra = R[idx_i]
        Rb = R[idx_j]
        Ra_lr = R[idx_i_lr]
        Rb_lr = R[idx_j_lr]

        positions = None
        k_smearing = None
        k_smearing_disp = None
        box = kwargs.get('box', None)
        k_grid = kwargs.get('k_grid', None)
        k_grid_disp = kwargs.get('k_grid_disp', None)

        if box is not None:
            if box.shape == (3, 3):
                box = box
            elif box.shape == (3, ):
                box = jnp.diag(box)
            elif box.shape == (1,):
                box = jnp.diag(jnp.repeat(box, 3))
            else:
                raise ValueError(f"k-space electrostatics: Invalid box shape {box.shape}. Expected (3, 3), (3,), or (1,).")

        # Cartesian positions are needed by real-space observables (dipole_vec)
        # too, not only by the k-space solvers.
        if fractional_coordinates and box is not None:
            positions = to_real(box, R)
        else:
            positions = R

        if k_grid is not None:
            k_smearing = kwargs.get('k_smearing')
            assert box is not None, "k_grid requires a box to be defined."
            assert k_smearing is not None, "k_grid requires k_smearing to be defined."
        if k_grid_disp is not None:
            k_smearing_disp = kwargs.get('k_smearing_disp')
            assert box is not None, "k_grid_disp requires a box to be defined."
            assert k_smearing_disp is not None, "k_grid_disp requires k_smearing_disp to be defined."

        if 'perturbation' in kwargs:
            pert = kwargs.get('perturbation')
            if positions is not None:
                positions = to_real(pert, positions)
            if box is not None:
                # box is columns, so strain acts from the left; isotropic NPT
                # passes a scalar perturbation.
                box = pert * box if jnp.ndim(pert) == 0 else full_float32(jnp.matmul)(pert, box)

        d = jax.vmap(partial(displacement_fn, **kwargs))
        dR = d(Ra, Rb)
        dR_lr = d(Ra_lr, Rb_lr)

        theory_mask = jnp.eye(16, dtype=R.dtype)[5].reshape(1, -1)

        graph = Graph(
            positions=positions,
            nodes=species,
            edges=dR,
            centers=idx_i,
            others=idx_j,
            mask=None,
            total_charge=jnp.asarray([total_charge], dtype=R.dtype),
            num_unpaired_electrons=jnp.asarray([num_unpaired_electrons], dtype=R.dtype),
            edges_lr=dR_lr,
            idx_i_lr=idx_i_lr,
            idx_j_lr=idx_j_lr,
            cell=box,  # None for free boundary conditions
            k_grid=k_grid,
            k_smearing=k_smearing,
            k_grid_disp=k_grid_disp,
            k_smearing_disp=k_smearing_disp,
            theory_mask=theory_mask
        )

        return graph if precision is None else cast_float_params(graph, precision)

    return featurize


def to_jax_md(
        potential,  # the mlff potential
        displacement_or_metric: DisplacementOrMetricFn,
        box_size: Box,  # box if it exists, check md jax documentation for conventions
        species: jnp.ndarray = None,  # the atomic species, jnp.ndarray of shape n_atoms
        dr_threshold: float = 0.,  # currently dr_threshold > 0 is experimental
        capacity_multiplier: float = None,
        buffer_size_multiplier_sr: float = 1.25,
        buffer_size_multiplier_lr: float = 1.25,
        minimum_cell_size_multiplier_sr: float = 1.0,
        minimum_cell_size_multiplier_lr: float = 1.0,
        disable_cell_list: bool = False,
        fractional_coordinates: bool = True,
        total_charge: float = 0.0,  # net charge of the system (e)
        num_unpaired_electrons: float = 0.0,  # spin: number of unpaired electrons
        precision=None,  # the model's dtype; None leaves the graph in R.dtype (PotentialSparse casts it to its own)
        remove_net_force: bool = False,  # forces summing to zero (k-space): without_net_force
        masses=None,  # optional atomic masses for mass-weighted net-force removal (uniform when None)
        **neighbor_kwargs
):
    """Build the (short-range, long-range) neighbor functions and a jax-md
    compatible energy function for an MLFF ``potential``.

    Neighbor-list capacity can be specified in two equivalent ways:

    * ``capacity_multiplier=None`` (default): the per-list
      ``buffer_size_multiplier_sr``/``_lr`` are used directly as the
      ``capacity_multiplier`` of each neighbor list. This matches the CLI MD
      engine, which calls this helper via :func:`to_jax_md_custom`.
    * ``capacity_multiplier=<float>``: a single capacity multiplier is applied to
      both lists and the per-list values are forwarded as ``buffer_size_multiplier``
      (the legacy behaviour of this helper).

    Matrix products run in full float32, as in so3lr's MD, unless the caller has set
    ``jax_default_matmul_precision`` ('tensorfloat32' is faster on GPU, and rounds distances).
    """
    from so3lr.mlff.calculators.potential import cast_float_params, full_float32

    # Handle vacuum systems (box_size=None) by using a large effective box
    # JAX-MD doesn't accept None for box_size, so we use a very large value
    if box_size is None:
        effective_box_size = jnp.array(1e7)  # Very large box for vacuum
    else:
        effective_box_size = box_size

    def _make_neighbor_fn(r_cutoff, buffer_mult, min_cell_mult, nl_format):
        extra = {}
        if capacity_multiplier is None:
            cap = buffer_mult
        else:
            cap = capacity_multiplier
            extra['buffer_size_multiplier'] = buffer_mult
        return partition.neighbor_list(
            full_float32(displacement_or_metric),
            effective_box_size,
            r_cutoff=r_cutoff,
            dr_threshold=dr_threshold,
            capacity_multiplier=cap,
            minimum_cell_size_multiplier=min_cell_mult,
            fractional_coordinates=fractional_coordinates,
            format=nl_format,
            disable_cell_list=disable_cell_list,
            **extra,
            **neighbor_kwargs)

    # create the neighbor_fn (only sparse is supported in mlff)
    neighbor_fn = _make_neighbor_fn(
        potential.cutoff, buffer_size_multiplier_sr,
        minimum_cell_size_multiplier_sr, partition.NeighborListFormat(1))

    # create the neighbor_fn for long-range cutoff (handles OrderedSparse). A model
    # without long-range parts has no long_range_cutoff and reads no long-range
    # pairs; its list is built at the short-range cutoff so the same code runs it.
    neighbor_fn_lr = _make_neighbor_fn(
        nbrs_cutoff(potential), buffer_size_multiplier_lr,
        minimum_cell_size_multiplier_lr, partition.NeighborListFormat(2))

    featurizer = neighbor_list_featurizer(
        displacement_or_metric,
        species,
        total_charge=total_charge,
        precision=precision,
        fractional_coordinates=fractional_coordinates,
        num_unpaired_electrons=num_unpaired_electrons,
    )

    net_weights = None
    if remove_net_force and masses is not None:
        n_masses = len(species) if species is not None else int(np.asarray(masses).reshape(-1).shape[0])
        net_weights = net_force_weights(n_masses, masses)

    # create an energy_fn that is compatible with jax_md
    def energy_fn(
            R,
            neighbor,
            neighbor_lr,
            has_aux=False,
            **energy_fn_kwargs
    ):
        if remove_net_force:
            R = without_net_force(R, weights=net_weights)
        graph = featurizer(R, neighbor, neighbor_lr, **energy_fn_kwargs)
        # back in the positions' dtype before the sum (a float64 MD state sums in float64)
        out = cast_float_params(potential(graph, has_aux=True) if has_aux else potential(graph), R.dtype)
        return out if has_aux else out.sum()

    return neighbor_fn, neighbor_fn_lr, energy_fn
