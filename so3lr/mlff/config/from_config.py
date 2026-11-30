import functools
from contextlib import closing
import json
from so3lr.mlff import nn
from so3lr.mlff import training_utils
from so3lr.mlff import data
from so3lr.mlff import jraph_utils
from so3lr.mlff.nn.stacknet.observable_function_sparse import get_energy_and_force_fn_sparse
from so3lr.mlff.utils.kspace_utils import (
    DEFAULT_KSPACE_DISPERSION_SMEARING, DEFAULT_KSPACE_DISPERSION_SPACING,
    DEFAULT_KSPACE_SMEARING, DEFAULT_KSPACE_SPACING, kspace_grid_shape,
)
from ml_collections import config_dict
import jraph
import numpy as np
from pathlib import Path
from typing import Sequence, Optional
import yaml
import logging
import os
import jax
import jax.numpy as jnp
from flax import traverse_util
from flax.core.frozen_dict import unfreeze

from ..utils.console import say
from ..utils import checkpoint_utils
from ..utils import lora_utils
from ..utils.param_utils import (
    count_params,
    count_trainable_params,
    print_param_shapes,
    unmatched_param_keys,
)
from ...finetuning_strategies import LORA_STRATEGY, resolve_finetuning_strategy
from ...pbc import is_fully_periodic
from .unit_parser import parse_unit_expression
from .wandb_utils import initialize_wandb

logger = logging.getLogger("SO3LR")


def _publish_training_metadata(workdir, metadata):
    """Publish prepared metadata only after the loop accepts its restart."""
    for filename, content in metadata.items():
        (workdir / filename).write_text(content)


def _record_split_metadata(workdir, split_metadata, pending_metadata):
    content = json.dumps(split_metadata)
    if pending_metadata is None:
        (workdir / 'data_splits.json').write_text(content)
    else:
        pending_metadata['data_splits.json'] = content


def _validate_kspace_graph_pbc(graph, padded=True):
    """Check each graph before entering the jitted reciprocal-space model.

    With k-space on, every structure's real-space Coulomb is the screened (erfc)
    part, so a structure without a reciprocal term -- one that is not periodic in
    all three directions -- would silently lose the rest of its electrostatics.
    Batch padding graphs (`padded`) are exempt.
    """
    pbc = graph.globals.get('pbc')
    if pbc is not None:
        flags = np.asarray(pbc, dtype=bool)
        if flags.shape != (len(graph.n_node), 3):
            raise ValueError('K-space training expects PBC flags of shape (num_graphs, 3).')
        real = np.asarray(jraph.get_graph_padding_mask(graph)) if padded else np.ones(len(flags), bool)
        for graph_flags, is_real in zip(flags, real):
            if not is_fully_periodic(graph_flags, context='K-space training') and is_real:
                raise ValueError(
                    'K-space training needs every structure periodic in all three directions; '
                    'a structure with pbc=False would get only the screened real-space part of '
                    'its electrostatics. Put gas-phase structures in a vacuum box (pbc=True, box '
                    'wider than the structure plus twice data.neighbors_lr_cutoff).'
                )


def _graph_to_kspace_batch(graph, lr_batch, *, kspace_constants):
    # Check every training and validation batch, not just the structures
    # used to choose a reciprocal grid. Later TFDS records can have other PBC.
    _validate_kspace_graph_pbc(graph)
    return jraph_utils.graph_to_batch_fn(
        graph, lr_batch, kspace_constants=kspace_constants
    )


def _compute_kspace_constants(config, training_data, tf_record_present, validation_data=()):
    """Compute k-space grid constants from config and the periodic cells in the data.

    The k-grid arrays only carry a mesh shape (each graph's own cell supplies the
    geometry), and a compiled step needs one shape. A mesh sized for one cell is too
    coarse for a larger one, so the shape is the per-axis maximum over every
    training and validation cell: each cell then gets at least the requested
    spacing. jaxpme's shape grows with the length of each cell row only, so it is
    computed once, for the longest row per axis. TFDS data is streamed, so only its
    first batch is scanned.

    Returns a dict with k_grid, k_smearing, k_grid_disp, k_smearing_disp as jnp arrays,
    or None if kspace is disabled.
    """
    kspace_method = config.model.get('kspace_electrostatics', None)
    if kspace_method is None:
        return None

    kspace_smearing = config.model.get('kspace_smearing', 2.0)
    kspace_spacing = config.model.get('kspace_spacing', 1.0)

    cells = []
    if tf_record_present:
        # For TFDS, peek synchronously so a one-batch metadata read does not
        # start the multiprocessing pipeline.
        first_iter = training_data.next_epoch(
            split='train', mode='train', parallel=False
        )
        # Also release the probe when invalid boundary flags raise an error.
        with closing(first_iter):
            for graph_batch, _ in first_iter:
                _validate_kspace_graph_pbc(graph_batch)
                cell = graph_batch.globals.get('cell')
                if cell is not None:
                    cells = [c for c in np.asarray(cell) if np.any(c != 0)]
                if cells:
                    break
        logger.warning(
            'K-space mesh shape taken from the first TFDS batch only; a larger cell later '
            'in the data gets a coarser mesh than kspace_spacing.'
        )
    else:
        # For ASE/Npz data, training_data and validation_data are lists of (graph, lr_data) tuples.
        for item in [*training_data, *validation_data]:
            if item is None:  # loaders keep a None where a structure was filtered out
                continue
            graph = item[0]
            _validate_kspace_graph_pbc(graph, padded=False)
            cell = graph.globals.get('cell')
            if cell is not None and np.any(cell != 0):
                cells.append(np.asarray(cell[0]))  # cell shape: (1, 3, 3) for a single graph
    if not cells:
        raise ValueError(
            "kspace_electrostatics is enabled but no periodic cell found in training data."
        )

    logger.info(f'Computing k-space grid for training with method={kspace_method}, '
                f'smearing={kspace_smearing}, spacing={kspace_spacing}')
    longest_rows = np.diag(np.max(np.linalg.norm(np.asarray(cells), axis=-1), axis=0))
    # a pure shape carrier, as jaxpme builds it
    k_grid = jnp.ones(kspace_grid_shape(kspace_method, kspace_spacing, longest_rows))
    k_smearing = jnp.array([kspace_smearing])
    logger.info(f'K-space grid shape: {k_grid.shape} (largest over {len(cells)} periodic cells), '
                f'smearing: {k_smearing}')

    # Dispersion's reciprocal-space tail: on by default with the electrostatic grid and
    # smearing (so3lr train); model.kspace_dispersion: false leaves dispersion real-space
    # only, as eval and MD do without --kspace-dispersion.
    k_grid_disp, k_smearing_disp = None, None
    if config.model.get('kspace_dispersion', True):
        disp_spacing = config.model.get('kspace_dispersion_spacing', kspace_spacing)
        k_grid_disp = jnp.ones(kspace_grid_shape(kspace_method, disp_spacing, longest_rows))
        k_smearing_disp = jnp.array([config.model.get('kspace_dispersion_smearing', kspace_smearing)])
        logger.info(f'K-space dispersion grid shape: {k_grid_disp.shape}, smearing: {k_smearing_disp}')
    return {
        'k_grid': k_grid,
        'k_smearing': k_smearing,
        'k_grid_disp': k_grid_disp,
        'k_smearing_disp': k_smearing_disp,
    }


def _check_periodic_lr_cutoff(config, training_data, validation_data, tf_record_present):
    """Refuse periodic data whose long-range pair list stops short of model.cutoff_lr.

    For a molecule the pair list holds every pair whatever its cutoff. For a crystal it
    stops at data.neighbors_lr_cutoff, so a larger model.cutoff_lr (a pretrained
    model's is 1000 A) cuts the long-range terms off abruptly there instead of
    switching them off smoothly as MD and eval at that lr_cutoff do: a different
    energy, by up to an eV per atom on small inorganic cells.
    """
    if tf_record_present or not config.data.get('neighbors_lr_bool', False):
        return
    cutoff_lr = config.model.get('cutoff_lr', None)
    pair_cutoff = config.data.neighbors_lr_cutoff
    if cutoff_lr is not None and cutoff_lr <= pair_cutoff:
        return
    for item in [*training_data, *validation_data]:
        if item is not None and jraph_utils.is_periodic_graph(item[0]):
            setting = ('is not set (no switch-off)' if cutoff_lr is None
                       else f'={cutoff_lr} exceeds data.neighbors_lr_cutoff={pair_cutoff}')
            raise ValueError(
                f'The data has periodic structures, but model.cutoff_lr {setting}: the '
                f'long-range terms would be cut off at {pair_cutoff} A where the pair list '
                f'ends, instead of switched off smoothly as at inference. Set model.cutoff_lr '
                f'equal to data.neighbors_lr_cutoff, e.g. both 12 A (a large periodic pair '
                f'list is costly), and model.kspace_electrostatics: pme for the Coulomb tail.'
            )


def _make_graph_to_batch_fn(config, training_data, tf_record_present, validation_data=()):
    """Build graph_to_batch_fn, optionally binding kspace constants via functools.partial."""
    _check_periodic_lr_cutoff(config, training_data, validation_data, tf_record_present)
    kspace_constants = _compute_kspace_constants(
        config, training_data, tf_record_present, validation_data)
    if kspace_constants is not None:
        return functools.partial(
            _graph_to_kspace_batch,
            kspace_constants=kspace_constants,
        )
    return jraph_utils.graph_to_batch_fn


def make_so3krates_sparse_from_config(
        config: config_dict.ConfigDict = None,
        return_representations_bool: bool = False,
        output_intermediate_quantities: Optional[Sequence[str]] = None
):
    """Make a SO3krates model from a config.

    Args:
        config (): The config.
        return_representations_bool (): Create a SO3krates model that only returns the atomic representatios.

    Returns:
        SO3krates flax model.
    """
    model_config = config.model
    kspace_method = model_config.get('kspace_electrostatics', None)

    return nn.SO3kratesSparse(
        num_layers=model_config.num_layers,
        num_features=model_config.num_features,
        num_heads=model_config.num_heads,
        num_features_head=model_config.num_features_head,
        radial_basis_fn=model_config.radial_basis_fn,
        num_radial_basis_fn=model_config.num_radial_basis_fn,
        cutoff_fn=model_config.cutoff_fn,
        cutoff=model_config.cutoff,
        cutoff_lr=model_config.cutoff_lr,
        degrees=model_config.degrees,
        residual_mlp_1=model_config.residual_mlp_1,
        residual_mlp_2=model_config.residual_mlp_2,
        layer_normalization_1=model_config.layer_normalization_1,
        layer_normalization_2=model_config.layer_normalization_2,
        use_rms_norm=model_config.get('use_rms_norm', False),
        qk_norm=model_config.get('qk_norm', False),
        use_residual_scalars=model_config.get('use_residual_scalars', False),
        message_normalization=config.model.message_normalization,
        avg_num_neighbors=config.data.avg_num_neighbors if config.model.message_normalization == 'avg_num_neighbors' else None,
        qk_non_linearity=model_config.qk_non_linearity,
        activation_fn=model_config.activation_fn,
        layers_behave_like_identity_fn_at_init=model_config.layers_behave_like_identity_fn_at_init,
        output_is_zero_at_init=model_config.output_is_zero_at_init,
        input_convention=model_config.input_convention,
        use_charge_embed=model_config.use_charge_embed,
        charge_embed_total_charge=getattr(config, 'charge_embed_total_charge', None),
        charge_equilibration_total_charge=getattr(config, 'charge_equilibration_total_charge', None),
        use_spin_embed=model_config.use_spin_embed,
        energy_regression_dim=model_config.energy_regression_dim,
        energy_final_mlp_widths=model_config.get('energy_final_mlp_widths', None),
        energy_residual_mlp_widths=model_config.get('energy_residual_mlp_widths', None),
        energy_residual_inputs=model_config.get('energy_residual_inputs', 'last'),
        energy_activation_fn=model_config.energy_activation_fn,
        energy_learn_atomic_type_scales=model_config.energy_learn_atomic_type_scales,
        energy_learn_atomic_type_shifts=model_config.energy_learn_atomic_type_shifts,
        electrostatic_energy_bool=model_config.electrostatic_energy_bool,
        electrostatic_energy_kspace_method=kspace_method or getattr(config, 'electrostatic_energy_kspace_method', 'pme'),
        electrostatic_energy_kspace_interp_nodes=getattr(config, 'electrostatic_energy_kspace_interp_nodes', 4),
        dispersion_energy_kspace_do_ewald_bool=(kspace_method == 'ewald') if kspace_method else getattr(config, 'dispersion_energy_kspace_do_ewald_bool', None),
        dispersion_energy_kspace_interp_nodes=getattr(config, 'dispersion_energy_kspace_interp_nodes', 4),
        electrostatic_energy_scale=model_config.electrostatic_energy_scale,
        dispersion_energy_bool=model_config.dispersion_energy_bool,
        dispersion_energy_cutoff_lr_damping=model_config.dispersion_energy_cutoff_lr_damping,
        dispersion_energy_scale=model_config.dispersion_energy_scale,
        return_representations_bool=return_representations_bool,
        zbl_repulsion_bool=model_config.zbl_repulsion_bool,
        legacy_so3lr_bool=model_config.get('legacy_so3lr_bool', False),
        use_final_bias_bool=model_config.get('use_final_bias_bool', False),
        neighborlist_format_lr=config.neighborlist_format_lr,
        output_intermediate_quantities=output_intermediate_quantities,
    )




def _reduce_lr_kwargs(config):
    """The loop's reduce-LR-on-plateau settings from config.training, with the
    config defaults (fit()'s own defaults differ). make_optimizer_from_config
    installs the knob these turn."""
    t = config.training
    return dict(
        reduce_lr_on_plateau=t.get('reduce_lr_on_plateau', False),
        reduce_lr_factor=t.get('reduce_lr_factor', 0.75),
        reduce_lr_patience=t.get('reduce_lr_patience', 1000),
        reduce_lr_min_scale=t.get('reduce_lr_min_scale', 0.0),
        reduce_lr_min_delta=t.get('reduce_lr_min_delta', 1e-4),
        reduce_lr_cooldown=t.get('reduce_lr_cooldown', 0),
    )


def _data_parallel(config, tf_record_present):
    """training.data_parallel, which only fit_from_iterator (the TFDS path) supports."""
    data_parallel = config.training.get('data_parallel', False)
    if data_parallel and not tf_record_present:
        logger.warning('training.data_parallel is only supported for TFDS datasets; '
                       'training on a single device.')
    return data_parallel


def make_optimizer_from_config(config: config_dict.ConfigDict = None):
    """Make optax optimizer from config.

    Args:
        config (): The config.

    Returns:
        optax.Optimizer.
    """
    if config is None:
        return training_utils.make_optimizer()
    else:
        opt_config = config.optimizer
        return training_utils.make_optimizer(
            name=opt_config.name,
            optimizer_args=opt_config.optimizer_args if opt_config.optimizer_args is not None else dict(),
            learning_rate_schedule=opt_config.learning_rate_schedule,
            learning_rate=opt_config.learning_rate,
            learning_rate_schedule_args=opt_config.learning_rate_schedule_args if opt_config.learning_rate_schedule_args is not None else dict(),
            num_of_nans_to_ignore=opt_config.num_of_nans_to_ignore,
            gradient_clipping=opt_config.gradient_clipping,
            gradient_clipping_args=opt_config.gradient_clipping_args if opt_config.gradient_clipping_args is not None else dict(),
            # Add the injectable LR knob only when plateau scaling is requested.
            reduce_lr_on_plateau=config.training.get('reduce_lr_on_plateau', False)
        )


def run_training(config: config_dict.ConfigDict, model: str = 'so3krates'):
    """Run training given a config.

    Args:
        config (): The config.
        model (): The model to train. Defaults to SO3krates.

    Returns:

    """
    workdir = workdir_from_config(config=config)
    workdir.mkdir(exist_ok=config.training.allow_restart)
    pending_metadata = {}

    # Update the workdir in config with absolute path.
    config.workdir = str(workdir)

    # Currently, training is always performed with sparse neighborlist_format for long range blocks.
    config.neighborlist_format_lr = config_dict.placeholder(str)
    config.neighborlist_format_lr = 'sparse'

    loader, tf_record_present = data_loader_from_config(
        config=config
    )

    training_data, validation_data, data_stats = prepare_training_and_validation_data(
        config=config,
        loader=loader,
        tf_record_present=tf_record_present,
        pending_metadata=pending_metadata,
    )

    # If messages are normalized by the average number of neighbors, we need to calculate this quantity from the
    # training data or read it from the config when provided.
    if config.model.message_normalization == 'avg_num_neighbors':
        try:
            config.data.avg_num_neighbors
        except AttributeError:
            logger.warning(
                'Passing a config without data.avg_num_neighbors is deprecated and will raise an error in the future.'
                'Add data.avg_num_neighbors: null to the config to disable the warning. For now, we automatically set '
                'data.avg_num_neighbors: null.'
            )
            config.data.avg_num_neighbors = config_dict.placeholder(float)
            config.data.avg_num_neighbors = None

        if config.data.avg_num_neighbors is not None:
            logger.info(
                f'Read average number of neighbors = {config.data.avg_num_neighbors} from config.'
            )
        else:
            logger.info('Calculate average number of neighbors ...')
            avg_num_neighbors = np.array(data.transformations.calculate_average_number_of_neighbors(training_data))
            config.data.avg_num_neighbors = np.array(avg_num_neighbors).item()
            logger.info('... done.')

    opt = make_optimizer_from_config(config)
    if model == 'so3krates':
        net = make_so3krates_sparse_from_config(
            config,
            output_intermediate_quantities=(
                ['partial_charges'] if 'partial_charges' in config.training.loss_weights else None
            ),
        )
    else:
        raise ValueError(
            f'{model=} is not a valid model.'
        )

    force_fn = get_energy_and_force_fn_sparse(net)
    
    # Robust loss configuration
    use_robust_loss = config.training.get('use_robust_loss', False)
    robust_loss_alpha = config.training.get('robust_loss_alpha', 1.0)
    use_adaptive_robust_loss = config.training.get('use_adaptive_robust_loss', False)

    # Validate: can't use both fixed and adaptive robust loss
    if use_robust_loss and use_adaptive_robust_loss:
        raise ValueError(
            "Cannot use both 'use_robust_loss' (fixed) and 'use_adaptive_robust_loss' (learned). "
            "Please enable only one."
        )

    loss_fn = training_utils.make_loss_fn(
        force_fn,
        weights=config.training.loss_weights,
        use_robust_loss=use_robust_loss,
        robust_loss_alpha=robust_loss_alpha,
        use_adaptive_robust_loss=use_adaptive_robust_loss,
    )

    val_fn = training_utils.make_val_fn( #TODO: maybe not needed for val_fn - want to see rmse
        force_fn,
        weights=config.training.loss_weights,
        use_robust_loss=config.training.get('use_robust_loss_validation', use_robust_loss),
        robust_loss_alpha=config.training.get('robust_loss_alpha_validation', robust_loss_alpha),
        use_adaptive_robust_loss=use_adaptive_robust_loss,
    )

    # Optional two-stage loss reweighting: after `stage_two_start_epoch` the
    # training/validation loss is rebuilt with `stage_two_loss_weights`.
    stage_two_start_epoch = config.training.get('stage_two_start_epoch', None)
    stage_two_loss_weights = config.training.get('stage_two_loss_weights', None)
    stage_two_loss_fn = None
    stage_two_val_fn = None
    if stage_two_start_epoch is not None and stage_two_loss_weights is not None:
        stage_two_loss_fn = training_utils.make_loss_fn(
            force_fn,
            weights=stage_two_loss_weights,
            use_robust_loss=use_robust_loss,
            robust_loss_alpha=robust_loss_alpha,
            use_adaptive_robust_loss=use_adaptive_robust_loss,
        )
        stage_two_val_fn = training_utils.make_val_fn(
            force_fn,
            weights=stage_two_loss_weights,
            use_robust_loss=config.training.get('use_robust_loss_validation', use_robust_loss),
            robust_loss_alpha=config.training.get('robust_loss_alpha_validation', robust_loss_alpha),
            use_adaptive_robust_loss=use_adaptive_robust_loss,
        )

    if config.training.batch_max_num_nodes is None:
        assert config.training.batch_max_num_edges is None
        assert config.training.batch_max_num_pairs is None

        if tf_record_present:
            raise ValueError(
                'When reading TFDSDataSet, `max_num_nodes`, `max_num_edges` and `max_num_pairs` can not be auto- '
                'determined. Please set the corresponding values in the config file via '
                'training.batch_max_num_nodes and training.batch_max_num_edges.'
            )

        batch_max_num_nodes = data_stats['max_num_of_nodes'] * (config.training.batch_max_num_graphs - 1) + 1
        batch_max_num_edges = data_stats['max_num_of_edges'] * (config.training.batch_max_num_graphs - 1) + 1

        config.training.batch_max_num_nodes = batch_max_num_nodes
        config.training.batch_max_num_edges = batch_max_num_edges

    if config.training.batch_max_num_pairs is None:
        if config.data.neighbors_lr_bool is True:
            if tf_record_present:
                raise ValueError(
                    'When reading TFDSDataSet, `max_num_pairs` can not be auto- '
                    'determined. Please set the corresponding values in the config file via '
                    'training.batch_max_num_nodes and training.batch_max_num_edges.'
                )

            batch_max_num_pairs = data_stats['max_num_of_pairs'] * (config.training.batch_max_num_graphs - 1) + 1
        else:
            batch_max_num_pairs = 0

        config.training.batch_max_num_pairs = batch_max_num_pairs

    # Echo device and batching info to the (file-backed) SO3LR logger so a
    # training run is self-documenting from its log file alone -- not only from
    # captured SLURM stdout. Runs regardless of whether training was started via
    # `so3lr train`/`so3lr finetune` or by calling the functions directly.
    try:
        import jax as _jax
        _devices = _jax.devices()
        logger.info("=" * 60)
        logger.info(f"JAX backend:               {_jax.default_backend()}")
        logger.info(f"Number of devices:         {len(_devices)}")
        for _i, _d in enumerate(_devices):
            logger.info(f"  Device {_i}:                 {_d.device_kind} ({_d.platform})")
    except Exception as _e:  # pragma: no cover - purely informational
        logger.info(f"Could not query JAX devices: {_e}")
    logger.info("-" * 60)
    logger.info("Training batch settings:")
    logger.info(f"  batch_max_num_graphs:    {config.training.batch_max_num_graphs}")
    logger.info(f"  batch_max_num_nodes:     {config.training.batch_max_num_nodes}")
    logger.info(f"  batch_max_num_edges:     {config.training.batch_max_num_edges}")
    logger.info(f"  batch_max_num_pairs:     {config.training.batch_max_num_pairs}")
    logger.info(f"  num_epochs:              {config.training.num_epochs}")
    logger.info("=" * 60)

    pending_metadata['hyperparameters.json'] = json.dumps(config.to_dict())
    pending_metadata['hyperparameters.yaml'] = yaml.dump(
        config.to_dict(), default_flow_style=False
    )
    publish_metadata = functools.partial(
        _publish_training_metadata, workdir, pending_metadata
    )

    # Initialize wandb only if training.use_wandb is explicitly true.
    use_wandb = initialize_wandb(config)

    # Adaptive robust loss settings
    adaptive_robust_loss_targets = list(config.training.loss_weights.keys()) if use_adaptive_robust_loss else None
    adaptive_robust_loss_init_alpha = config.training.get('adaptive_robust_loss_init_alpha', 1.5)
    adaptive_robust_loss_init_scale = config.training.get('adaptive_robust_loss_init_scale', 1.0)

    _graph_to_batch_fn = _make_graph_to_batch_fn(
        config, training_data, tf_record_present, validation_data=validation_data)

    logger.info('Training is starting!')
    data_parallel = _data_parallel(config, tf_record_present)
    if not tf_record_present:
        training_utils.fit(
            model=net,
            optimizer=opt,
            loss_fn=loss_fn,
            val_fn=val_fn,
            graph_to_batch_fn=_graph_to_batch_fn,
            batch_max_num_edges=config.training.batch_max_num_edges,
            batch_max_num_nodes=config.training.batch_max_num_nodes,
            batch_max_num_graphs=config.training.batch_max_num_graphs,
            batch_max_num_pairs=config.training.batch_max_num_pairs,
            training_data=training_data,
            validation_data=validation_data,
            ckpt_dir=workdir / 'checkpoints',
            on_training_ready=publish_metadata,
            eval_every_num_steps=config.training.eval_every_num_steps,
            allow_restart=config.training.allow_restart,
            num_epochs=config.training.num_epochs,
            training_seed=config.training.training_seed,
            model_seed=config.training.model_seed,
            log_gradient_values=config.training.log_gradient_values,
            use_wandb=use_wandb,
            # Adaptive robust loss
            use_adaptive_robust_loss=use_adaptive_robust_loss,
            adaptive_robust_loss_targets=adaptive_robust_loss_targets,
            adaptive_robust_loss_init_alpha=adaptive_robust_loss_init_alpha,
            adaptive_robust_loss_init_scale=adaptive_robust_loss_init_scale,
            # Exponential moving average of weights.
            use_ema=config.training.get('use_ema', False),
            ema_decay=config.training.get('ema_decay', 0.999),
            # Early stopping.
            early_stopping_patience=config.training.get('early_stopping_patience', None),
            early_stopping_min_delta=config.training.get('early_stopping_min_delta', 1e-4),
            # Reduce LR on plateau.
            **_reduce_lr_kwargs(config),
            # Two-stage loss reweighting.
            stage_two_start_epoch=stage_two_start_epoch,
            stage_two_loss_fn=stage_two_loss_fn,
            stage_two_val_fn=stage_two_val_fn
        )
    else:
        training_utils.fit_from_iterator(
            model=net,
            optimizer=opt,
            loss_fn=loss_fn,
            val_fn=val_fn,
            graph_to_batch_fn=_graph_to_batch_fn,
            batch_max_num_edges=config.training.batch_max_num_edges,
            batch_max_num_nodes=config.training.batch_max_num_nodes,
            batch_max_num_graphs=config.training.batch_max_num_graphs,
            batch_max_num_pairs=config.training.batch_max_num_pairs,
            training_iterator=training_data,
            validation_iterator=validation_data,
            ckpt_dir=workdir / 'checkpoints',
            on_training_ready=publish_metadata,
            eval_every_num_steps=config.training.eval_every_num_steps,
            allow_restart=config.training.allow_restart,
            training_seed=config.training.training_seed,
            model_seed=config.training.model_seed,
            log_gradient_values=config.training.log_gradient_values,
            num_epochs=config.training.num_epochs,
            use_wandb=use_wandb,
            # Adaptive robust loss
            use_adaptive_robust_loss=use_adaptive_robust_loss,
            adaptive_robust_loss_targets=adaptive_robust_loss_targets,
            adaptive_robust_loss_init_alpha=adaptive_robust_loss_init_alpha,
            adaptive_robust_loss_init_scale=adaptive_robust_loss_init_scale,
            # Exponential moving average of weights.
            use_ema=config.training.get('use_ema', False),
            ema_decay=config.training.get('ema_decay', 0.999),
            # Early stopping.
            early_stopping_patience=config.training.get('early_stopping_patience', None),
            early_stopping_min_delta=config.training.get('early_stopping_min_delta', 1e-4),
            # Reduce LR on plateau.
            **_reduce_lr_kwargs(config),
            # Two-stage loss reweighting.
            stage_two_start_epoch=stage_two_start_epoch,
            stage_two_loss_fn=stage_two_loss_fn,
            stage_two_val_fn=stage_two_val_fn,
            # Dataset info for effective epoch tracking
            dataset_info=training_data.dataset_info() if hasattr(training_data, 'dataset_info') else None,
            data_parallel=data_parallel,
        )
    logger.info('Training has finished!')


# Model keys a finetune config may set: they ADD modules to the checkpoint's
# architecture without changing any pretrained one. Everything else in a
# finetune `model:` block is dropped, because the checkpoint defines the model.
FINETUNE_MODEL_OVERRIDES = ('energy_residual_mlp_widths', 'energy_residual_inputs')

# `model:` keys a finetune config may set that choose how the long-range terms are
# computed during training (where they are switched off, whether Ewald/PME adds the
# Coulomb tail), not the architecture. Periodic data needs them. They are recorded in
# fine_tuning.json and left out of the fine-tuned model's hyperparameters, so at
# inference lr_cutoff and k-space are chosen per run as for any model.
FINETUNE_LONG_RANGE_KEYS = (
    'cutoff_lr', 'kspace_electrostatics', 'kspace_smearing', 'kspace_spacing',
    'kspace_dispersion', 'kspace_dispersion_smearing', 'kspace_dispersion_spacing',
)
FINETUNE_ALLOWED_MODEL_KEYS = FINETUNE_MODEL_OVERRIDES + FINETUNE_LONG_RANGE_KEYS

# Quantities `training.long_range_anchor_weights` can anchor to the pretrained
# model's predictions.
LONG_RANGE_ANCHOR_KEYS = ('partial_charges', 'a0_ratios', 'hirshfeld_ratios', 'c6_ratios', 'dipole_vec')


def _apply_finetune_model_overrides(user_model, checkpoint_model):
    """Copy the allowed `model:` keys of a finetune config onto the checkpoint's
    model config. A checkpoint that already has a residual readout (a fine-tuned
    model fine-tuned again) must be given the same one, or its saved residual
    weights would not fit."""
    had_residual = checkpoint_model.get('energy_residual_mlp_widths', None) is not None
    for key in FINETUNE_MODEL_OVERRIDES:
        value = user_model.get(key, None)
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            value = [int(v) for v in value]
        existing = checkpoint_model.get(key, None)
        if existing is None and had_residual and key == 'energy_residual_inputs':
            existing = 'last'  # the default the checkpoint's residual was built with
        if existing is not None and existing != value:
            raise ValueError(
                f'The checkpoint already has model.{key}={existing!r}; the finetune '
                f'config asks for {value!r}. Remove the key or set the same value.'
            )
        with checkpoint_model.unlocked():
            checkpoint_model[key] = value
    if (checkpoint_model.get('energy_residual_inputs', None) is not None
            and checkpoint_model.get('energy_residual_mlp_widths', None) is None):
        raise ValueError(
            'model.energy_residual_inputs is set but model.energy_residual_mlp_widths is not; '
            'set the widths of the residual readout, e.g. [256, 256].'
        )


def _fill_missing_params(params, fresh):
    """`params` with every entry it lacks taken from `fresh` (a new model's
    initialisation). Returns the merged tree and the module paths that were filled."""
    flat = traverse_util.flatten_dict(unfreeze(params))
    new = {k: v for k, v in traverse_util.flatten_dict(unfreeze(fresh)).items() if k not in flat}
    filled = sorted({'/'.join(k[:-1]) for k in new})
    return traverse_util.unflatten_dict({**flat, **new}), filled


def _init_residual_readout(net, params, config, training_data, tf_record_present, graph_to_batch_fn):
    """Add the (zero-initialised) residual-readout weights to pretrained `params`.

    The pretrained checkpoint has no entry for them, so the model is initialised
    once on a real batch and only the missing entries are taken from it. The last
    residual layer starts at zero, so the model's energy is unchanged at step 0.
    """
    if tf_record_present:
        raise NotImplementedError(
            'model.energy_residual_mlp_widths is not supported with TFDS fine-tuning data yet; '
            'use an extxyz/npz data file.'
        )
    graph_batch, lr_batch = next(jraph_utils.dynamically_batch_with_lr(
        iter(training_data),
        n_node=config.training.batch_max_num_nodes,
        n_edge=config.training.batch_max_num_edges,
        n_graph=config.training.batch_max_num_graphs,
        n_pairs=config.training.batch_max_num_pairs,
    ))
    batch = jax.tree_util.tree_map(jnp.array, graph_to_batch_fn(graph_batch, lr_batch))
    fresh = net.init(jax.random.PRNGKey(config.training.model_seed), batch)
    params, filled = _fill_missing_params(params, fresh)
    if not filled:
        return params
    unexpected = [p for p in filled if 'energy_residual' not in p]
    if unexpected:
        raise ValueError(
            f'Initialising the residual readout would also create {unexpected}, which the '
            f'checkpoint lacks. The checkpoint does not match its hyperparameters.'
        )
    n_new = count_trainable_params(params, trainable_keys=filled)
    logger.info(f'Residual energy readout: initialised {filled} ({n_new:,} new parameters).')
    return params


def _with_long_range_anchor(graph_to_batch_fn, net, params, anchor_keys):
    """Wrap `graph_to_batch_fn` so every batch also carries 'anchor_<key>' labels:
    the pretrained model's prediction of <key> for that batch.

    The teacher is a frozen copy of the starting `params`, evaluated in its own
    jitted call with the parameters as an argument (closed-over parameters would
    be baked into the training step as constants). Applies to the training and
    the validation batches alike.
    """
    from so3lr.mlff.nn.stacknet.observable_function_sparse import (
        get_long_range_anchor_fn_sparse, _OPTIONAL_INPUTS
    )
    alias = training_utils._RATIO_ALIAS
    teacher_keys = sorted(set(anchor_keys) | {alias[k] for k in anchor_keys if k in alias})
    teacher = jax.jit(get_long_range_anchor_fn_sparse(net, teacher_keys))
    ref_params = jax.device_put(params)  # updates are functional: these stay the starting weights
    input_keys = ('positions', 'atomic_numbers', 'idx_i', 'idx_j') + _OPTIONAL_INPUTS

    def graph_to_batch_with_anchor(graph, lr_batch):
        batch = graph_to_batch_fn(graph, lr_batch)
        out = teacher(ref_params, **{k: batch[k] for k in input_keys if batch.get(k) is not None})
        for key in anchor_keys:
            value = out.get(training_utils._prediction_key(key, out))
            if value is None:
                raise ValueError(
                    f'Cannot anchor {key!r}: the pretrained model does not predict it '
                    f'(it predicts {sorted(out)}).'
                )
            batch[training_utils.ANCHOR_PREFIX + key] = value
        return batch

    return graph_to_batch_with_anchor


def run_fine_tuning(
        config: config_dict.ConfigDict,
        start_from_workdir: str,
        strategy: str,
        model: str = 'so3krates',
):
    """Run training given a config.

        Args:
            config (): The config.
            start_from_workdir (str): The workdir of the model that should be fine tuned.
            strategy (str): Fine tuning strategy.
            model (str): Model to finetune.

        Returns:

    """

    # Currently, fine tuning is always performed with sparse neighborlist_format for long range blocks.
    config.neighborlist_format_lr = config_dict.placeholder(str)
    config.neighborlist_format_lr = 'sparse'

    # Determine the workdir from which to load the model for fine-tuning.
    start_from_workdir = Path(start_from_workdir).expanduser().resolve()
    if not start_from_workdir.exists():
        raise ValueError(
            f'Trying to start fine tuning from {start_from_workdir} but directory does not exist.'
        )
    
    # Load the config in the workdir to obtain the model hyperparameters and other important statistics.
    # Read once: this object also supplies `config.model` below and is what the
    # network is built from, so a second read later would shadow it with a
    # different (but equal) ConfigDict and silently split the two.
    from so3lr.model_config import load_model_config
    config_start_from_workdir = config_dict.ConfigDict(load_model_config(start_from_workdir))

    # The net is built from `config_start_from_workdir` (see below), so forcing
    # 'sparse' on `config` alone was dead: a checkpoint saved with
    # `neighborlist_format_lr: ordered_sparse` would have been rebuilt with
    # ordered_sparse long-range indexing while the data loader emits plain
    # sparse pairs -- and the finetune workdir would then advertise 'sparse' in
    # its own hyperparameters.json. Override the value the model is actually
    # built with, and add the key when the source config predates it.
    if config_start_from_workdir.get('neighborlist_format_lr', None) != 'sparse':
        with config_start_from_workdir.unlocked():
            config_start_from_workdir.neighborlist_format_lr = 'sparse'

    # Select a fine-tuning strategy. The name -> keys table lives in
    # so3lr.finetuning_strategies so that the CLI's --strategy choices and this
    # dispatch cannot drift apart (they had: `freeze_all_but_final_mlp` was
    # implemented here but rejected by click, and `final_mlp_and_hirshfeld` was
    # missing from the unknown-strategy message).
    #
    # trainable_subset_keys: whitelist (train only these). frozen_subset_keys:
    # blacklist (freeze only these, train the rest). At most one is set.
    #
    # `num_layers` must come from the checkpoint, not from the user's finetune
    # config: the last-layer strategies index the module by name, and an
    # off-by-one selects a `layers_N` that does not exist.
    trainable_subset_keys, frozen_subset_keys = resolve_finetuning_strategy(
        strategy,
        num_layers=config_start_from_workdir.model.num_layers
    )

    # Finalize the config for IO.
    # The fine-tuned model's architecture is fully determined by the
    # checkpoint we are starting from, so any `model:` block in the user's
    # finetune YAML cannot actually take effect — the saved hyperparameters
    # are authoritative. Previously this assignment was silent; now warn
    # loudly so users notice that their model: overrides are being dropped.
    #
    # Capture the values the checkpoint is about to overwrite FIRST: the
    # consistency checks below have to compare the user's request against the
    # checkpoint. Running them after the assignment compared the checkpoint
    # against itself, so the message-normalization guard could never fire and
    # the avg_num_neighbors warning fired on every single run.
    user_message_normalization = None
    user_avg_num_neighbors = config.data.get('avg_num_neighbors', None)
    long_range_overrides = {}
    if 'model' in config and config.model is not None:
        long_range_overrides = {
            k: config.model[k] for k in FINETUNE_LONG_RANGE_KEYS if config.model.get(k, None) is not None
        }
        user_model_keys = sorted(
            k for k in config.model.keys()
            if k not in FINETUNE_ALLOWED_MODEL_KEYS
        )
        user_message_normalization = config.model.get('message_normalization', None)
        if user_model_keys:
            logger.warning(
                'Ignoring user-supplied `model:` block in finetune config; '
                'the checkpoint at %s defines the model architecture. '
                'Dropped keys: %s (only %s can be set when fine-tuning)',
                start_from_workdir,
                user_model_keys,
                list(FINETUNE_ALLOWED_MODEL_KEYS),
            )
        _apply_finetune_model_overrides(config.model, config_start_from_workdir.model)

    # Check that message normalization has not changed from the original model
    # to the fine-tuning model. Fails before any data is loaded.
    message_normalization = config_start_from_workdir.model.message_normalization
    if (user_message_normalization is not None
            and user_message_normalization != message_normalization):
        raise ValueError(
            f'Message normalization must be the same. '
            f'Found {message_normalization} for the original config '
            f'and {user_message_normalization} for the fine tuning config.'
        )

    config.model = config_start_from_workdir.model

    # Long-range settings for training only: the checkpoint's own values go back into
    # the saved hyperparameters below.
    checkpoint_long_range = {k: config.model[k] for k in FINETUNE_LONG_RANGE_KEYS if k in config.model}
    if long_range_overrides.get('kspace_electrostatics', None) not in (None, 'ewald', 'pme', 'p3m'):
        raise ValueError(
            f"model.kspace_electrostatics must be 'ewald', 'pme' or 'p3m', got "
            f"{long_range_overrides['kspace_electrostatics']!r}."
        )
    if long_range_overrides.get('kspace_electrostatics', None) is not None:
        # Unset k-space settings take the library defaults (So3lrCalculator's), not the
        # CLI's periodic default (10 Å, smearing 2, spacing 1.55, k-space dispersion); a config
        # that should match the CLI sets those keys.
        long_range_overrides.setdefault('kspace_smearing', DEFAULT_KSPACE_SMEARING)
        long_range_overrides.setdefault('kspace_spacing', DEFAULT_KSPACE_SPACING)
        long_range_overrides.setdefault('kspace_dispersion', False)
        if long_range_overrides['kspace_dispersion']:
            long_range_overrides.setdefault('kspace_dispersion_smearing', DEFAULT_KSPACE_DISPERSION_SMEARING)
            long_range_overrides.setdefault('kspace_dispersion_spacing', DEFAULT_KSPACE_DISPERSION_SPACING)
    if long_range_overrides:
        with config.model.unlocked():
            config.model.update(long_range_overrides)
        logger.info(f'Long-range settings for training: {long_range_overrides}')

    # For average number of neighbors message normalization, we have to overwrite the average
    # number of neighbors in case a finetuned model will serve as starting point for another finetuning run.
    # Otherwise the second finetuned model, will use the average number of neighbors from the first finetuning run, 
    # not corresponding to the trained message normalization.
    if message_normalization == 'avg_num_neighbors':
        if user_avg_num_neighbors is not None:
            logger.warning(
                'Running fine tuning with config.model.message_normalization: avg_num_neighbors does not allow to '
                'reset the avg_num_neighbors in the fine tuning config and must be set to null. It will be loaded from '
                'the config in the workdir that is starting point for the fine tuning.'
            )

        config.data.avg_num_neighbors = config_start_from_workdir.data.avg_num_neighbors
        logger.info(
            f'Read average number of neighbors = {config.data.avg_num_neighbors} from original config at '
            f'{start_from_workdir}.'
        )

    # Workdir for fine-tuning experiments.
    workdir = workdir_from_config(config=config)
    workdir.mkdir(exist_ok=True)
    pending_metadata = {}

    # Update the workdir in config with absolute path.
    config.workdir = str(workdir)

    fine_tuning_record = {
        'start_from_workdir': start_from_workdir.as_posix(),
        'strategy': strategy,
    }
    if long_range_overrides:
        fine_tuning_record['long_range'] = long_range_overrides

    # LoRA (--strategy lora): low-rank factors on the message-passing blocks, merged into
    # every saved checkpoint; see so3lr/mlff/utils/lora_utils.py.
    use_lora = strategy == LORA_STRATEGY
    lora_settings = dict(config.training.get('lora', None) or {})
    if lora_settings and not use_lora:
        logger.warning(
            'training.lora is set but --strategy is %r; it applies to --strategy %s only and is ignored.',
            strategy, LORA_STRATEGY
        )
    if use_lora:
        unknown = sorted(set(lora_settings) - set(lora_utils.LORA_CONFIG_KEYS))
        if unknown:
            raise ValueError(
                f'training.lora has unknown keys {unknown}; choose from {list(lora_utils.LORA_CONFIG_KEYS)}.'
            )
        lora_rank = lora_settings.get('rank', None)
        lora_rank = lora_utils.DEFAULT_LORA_RANK if lora_rank is None else int(lora_rank)
        # alpha = 2 * rank (scale 2): an Adam step then changes W roughly as much as a step of
        # full fine-tuning at the same learning rate, for the 128-256 wide SO3LR blocks.
        lora_alpha = lora_settings.get('alpha', None)
        lora_alpha = 2.0 * lora_rank if lora_alpha is None else float(lora_alpha)
        if lora_rank < 1 or lora_alpha <= 0:
            raise ValueError(
                f'training.lora needs rank >= 1 and alpha > 0, got rank={lora_rank}, alpha={lora_alpha}.'
            )
        lora_scale = lora_alpha / lora_rank
        fine_tuning_record['lora'] = {'rank': lora_rank, 'alpha': lora_alpha}
    pending_metadata['fine_tuning.json'] = json.dumps(fine_tuning_record)

    # Robust loss configuration. Read before the parameters are counted: the
    # adaptive variant adds learnable parameters to the tree and has to be part
    # of the trainable selection.
    use_robust_loss = config.training.get('use_robust_loss', False)
    robust_loss_alpha = config.training.get('robust_loss_alpha', 1.0)
    use_adaptive_robust_loss = config.training.get('use_adaptive_robust_loss', False)

    # Validate: can't use both fixed and adaptive robust loss
    if use_robust_loss and use_adaptive_robust_loss:
        raise ValueError(
            "Cannot use both 'use_robust_loss' (fixed) and 'use_adaptive_robust_loss' (learned). "
            "Please enable only one."
        )

    # Long-range anchoring: keep the charges / a0 / C6 ratios (or the dipole) of the
    # model being fine-tuned close to those of the frozen pretrained model, on every
    # fine-tuning batch. For data with energies and forces only, which cannot tell
    # short-range from long-range energy, so the long-range heads would otherwise
    # be used as extra fitting knobs. Enters the loss as 'anchor_<key>' targets.
    anchor_weights = dict(config.training.get('long_range_anchor_weights', None) or {})
    unknown = sorted(set(anchor_weights) - set(LONG_RANGE_ANCHOR_KEYS))
    if unknown:
        raise ValueError(
            f'training.long_range_anchor_weights has unknown keys {unknown}; '
            f'choose from {list(LONG_RANGE_ANCHOR_KEYS)}.'
        )
    loss_weights = dict(config.training.loss_weights)
    loss_weights.update({training_utils.ANCHOR_PREFIX + k: float(w) for k, w in anchor_weights.items()})
    needs_charges = 'partial_charges' in loss_weights or 'partial_charges' in anchor_weights
    output_intermediate_quantities = ['partial_charges'] if needs_charges else None

    adaptive_robust_loss_targets = list(loss_weights.keys()) if use_adaptive_robust_loss else None
    adaptive_robust_loss_init_alpha = config.training.get('adaptive_robust_loss_init_alpha', 1.5)
    adaptive_robust_loss_init_scale = config.training.get('adaptive_robust_loss_init_scale', 1.0)

    # Load the parameters from the model for fine-tuning.
    params = checkpoint_utils.load_params_from_workdir(start_from_workdir)
    has_residual_readout = config_start_from_workdir.model.get('energy_residual_mlp_widths', None) is not None

    # Expand a single-theory-level checkpoint to the multi-head energy readout.
    # Shared with fit()/fit_from_iterator() so the three call sites cannot drift.
    params = training_utils.expand_observables_to_theory_levels(params)

    if use_lora:
        params, adapted = lora_utils.init_lora(params, rank=lora_rank, seed=config.training.model_seed)
        for path, shape, rank in adapted:
            logger.debug('LoRA rank %d on %s %s', rank, '/'.join(path), shape)
        n_factors = sum(int(np.prod(v.shape)) for v in jax.tree_util.tree_leaves(params[lora_utils.LORA_COLLECTION]))
        say(f'LoRA: rank {lora_rank}, alpha {lora_alpha:g} (scale {lora_scale:g}) on {len(adapted)} matrices '
            f'of {len({p[1] for p, _, _ in adapted})} message-passing blocks; {n_factors:,} factor parameters.')

    # A selection key that matches nothing is never intentional. As a whitelist
    # it contributes no trainable parameters -- and if NO key matches, every
    # parameter is frozen, so training runs to completion, writes checkpoints
    # and exits 0 without having updated anything. Fail instead.
    selection_keys = trainable_subset_keys if trainable_subset_keys is not None else frozen_subset_keys
    if selection_keys:
        available_modules = sorted(params.get('params', params).keys())
        unmatched = unmatched_param_keys(params, selection_keys)
        if has_residual_readout or use_lora:
            # Created (zero-initialised) below, once a batch is at hand; optional with LoRA.
            unmatched = [k for k in unmatched if 'energy_residual' not in k]
        if unmatched:
            logger.warning(
                'Fine-tuning strategy %r selects %s, which match no parameter in the '
                'checkpoint at %s. Available top-level modules: %s.',
                strategy, unmatched, start_from_workdir, available_modules
            )
        if trainable_subset_keys is not None and len(unmatched) == len(trainable_subset_keys):
            raise ValueError(
                f'Fine-tuning strategy {strategy!r} would freeze every parameter: none of '
                f'{list(trainable_subset_keys)} match a parameter in the checkpoint at '
                f'{start_from_workdir}, so training would run to completion without '
                f'updating anything. Available top-level modules: {available_modules}.'
            )

    if use_adaptive_robust_loss:
        # fit()/fit_from_iterator() only create these when they initialize a
        # fresh model, which fine-tuning never does -- so without this the
        # feature silently did nothing (or reused the pretraining run's alphas
        # under the new target ordering).
        params = training_utils.ensure_adaptive_robust_loss_params(
            params,
            targets=adaptive_robust_loss_targets,
            init_alpha=adaptive_robust_loss_init_alpha,
            init_scale=adaptive_robust_loss_init_scale
        )
        if trainable_subset_keys is not None:
            # A whitelist strategy would otherwise freeze the learnable
            # alpha/scale, leaving 'adaptive' robust loss fixed at its init.
            trainable_subset_keys = list(trainable_subset_keys) + ['adaptive_robust_loss']

    def detail(line):
        say(line, logging.DEBUG)

    detail("=" * 50)
    print_param_shapes(params, emit=detail)
    detail("=" * 50)

    total_params = count_params(params)
    trainable_params = count_trainable_params(
        params,
        trainable_keys=trainable_subset_keys,
        frozen_keys=frozen_subset_keys
    )

    say(f"Total number of parameters: {total_params:,}")
    say(f"Trainable parameters: {trainable_params:,}")
    if trainable_params != total_params:
        say(f"Frozen parameters: {total_params - trainable_params:,}")
        say(f"Fine-tuning strategy: {strategy}")
        if trainable_subset_keys:
            say(f"Trainable modules: {trainable_subset_keys}")
    if frozen_subset_keys:
        say(f"Fine-tuning strategy: {strategy}")
        say(f"Frozen modules: {frozen_subset_keys}")

    # Get data filepath.
    data_filepath = data_path_from_config(config=config)

    # Create a loader and check if tf records are present.
    loader, tf_record_present = data_loader_from_config(config=config)
    if use_lora and tf_record_present:
        # The TFDS loop (fit_from_iterator) saves its own training state, which does not
        # yet keep the factors apart from the merged weights.
        raise NotImplementedError(
            '--strategy lora is not supported with TFDS fine-tuning data yet; use an extxyz/npz data file.'
        )

    # Prepare training and validation data and load the data set statistics.
    training_data, validation_data, data_stats = prepare_training_and_validation_data(
        config=config,
        model_config=None,
        loader=loader,
        tf_record_present=tf_record_present,
        pending_metadata=pending_metadata,
    )

    opt = make_optimizer_from_config(config)

    # Freeze all parameter arrays except those under trainable_subset_keys, or
    # (for blacklist strategies) freeze only those under frozen_subset_keys.
    if trainable_subset_keys is not None:
        opt = training_utils.freeze_parameters(
            optimizer=opt,
            trainable_subset_keys=trainable_subset_keys
        )
    elif frozen_subset_keys is not None:
        opt = training_utils.freeze_parameters(
            optimizer=opt,
            frozen_subset_keys=frozen_subset_keys
        )

    if model == 'so3krates':
        net = make_so3krates_sparse_from_config(
            config_start_from_workdir,
            output_intermediate_quantities=output_intermediate_quantities
        )
    else:
        raise ValueError(
            f'{model=} is not a valid model.'
        )

    obs_fn = get_energy_and_force_fn_sparse(net)
    if use_lora:
        # Training and validation both differentiate/evaluate W0 + scale * A @ B.
        obs_fn = lora_utils.with_merged_lora(obs_fn, lora_scale)

    loss_fn = training_utils.make_loss_fn(
        obs_fn,
        weights=loss_weights,
        use_robust_loss=use_robust_loss,
        robust_loss_alpha=robust_loss_alpha,
        use_adaptive_robust_loss=use_adaptive_robust_loss,
    )

    val_fn = training_utils.make_val_fn(
        obs_fn,
        weights=loss_weights,
        use_robust_loss=config.training.get('use_robust_loss_validation', use_robust_loss),
        robust_loss_alpha=config.training.get('robust_loss_alpha_validation', robust_loss_alpha),
        use_adaptive_robust_loss=use_adaptive_robust_loss,
    )

    if config.training.batch_max_num_nodes is None:
        assert config.training.batch_max_num_edges is None

        if tf_record_present:
            raise ValueError(
                'When reading TFDSDataSet, `max_num_nodes`, `max_num_edges` and `max_num_pairs` can not be auto- '
                'determined. Please set the corresponding values in the config file via '
                'training.batch_max_num_nodes and training.batch_max_num_edges.'
            )

        batch_max_num_nodes = data_stats['max_num_of_nodes'] * (config.training.batch_max_num_graphs - 1) + 1
        batch_max_num_edges = data_stats['max_num_of_edges'] * (config.training.batch_max_num_graphs - 1) + 1

        config.training.batch_max_num_nodes = batch_max_num_nodes
        config.training.batch_max_num_edges = batch_max_num_edges

    if config.training.batch_max_num_pairs is None:
        if config.data.neighbors_lr_bool is True:
            if tf_record_present:
                raise ValueError(
                    'When reading TFDSDataSet, `max_num_pairs` can not be auto- '
                    'determined. Please set the corresponding values in the config file via '
                    'training.batch_max_num_nodes and training.batch_max_num_edges.'
                )

            batch_max_num_pairs = data_stats['max_num_of_pairs'] * (config.training.batch_max_num_graphs - 1) + 1
        else:
            batch_max_num_pairs = 0

        config.training.batch_max_num_pairs = batch_max_num_pairs

    # Echo device and batching info to the (file-backed) SO3LR logger so a
    # training run is self-documenting from its log file alone -- not only from
    # captured SLURM stdout. Runs regardless of whether training was started via
    # `so3lr train`/`so3lr finetune` or by calling the functions directly.
    try:
        import jax as _jax
        _devices = _jax.devices()
        logger.info("=" * 60)
        logger.info(f"JAX backend:               {_jax.default_backend()}")
        logger.info(f"Number of devices:         {len(_devices)}")
        for _i, _d in enumerate(_devices):
            logger.info(f"  Device {_i}:                 {_d.device_kind} ({_d.platform})")
    except Exception as _e:  # pragma: no cover - purely informational
        logger.info(f"Could not query JAX devices: {_e}")
    logger.info("-" * 60)
    logger.info("Training batch settings:")
    logger.info(f"  batch_max_num_graphs:    {config.training.batch_max_num_graphs}")
    logger.info(f"  batch_max_num_nodes:     {config.training.batch_max_num_nodes}")
    logger.info(f"  batch_max_num_edges:     {config.training.batch_max_num_edges}")
    logger.info(f"  batch_max_num_pairs:     {config.training.batch_max_num_pairs}")
    logger.info(f"  num_epochs:              {config.training.num_epochs}")
    logger.info("=" * 60)

    saved_config = config.to_dict()
    for key in FINETUNE_LONG_RANGE_KEYS:
        saved_config['model'].pop(key, None)
    saved_config['model'].update(checkpoint_long_range)
    pending_metadata['hyperparameters.json'] = json.dumps(saved_config)
    pending_metadata['hyperparameters.yaml'] = yaml.dump(
        saved_config, default_flow_style=False
    )
    publish_metadata = functools.partial(
        _publish_training_metadata, workdir, pending_metadata
    )

    # Initialize wandb only if training.use_wandb is explicitly true.
    use_wandb = initialize_wandb(config)

    logger.info(
        f'Fine tuning model from {start_from_workdir} on {data_filepath}!'
    )

    ckpt_dir = workdir / 'checkpoints'
    if Path(ckpt_dir).exists() and not config.training.allow_restart:
        raise ValueError(
            f"Checkpoint directory {ckpt_dir} already exists. Pass "
            f"`training.allow_restart: true` in the config to resume from "
            f"it, or choose a different --workdir."
        )

    _graph_to_batch_fn = _make_graph_to_batch_fn(
        config, training_data, tf_record_present, validation_data=validation_data)

    if has_residual_readout:
        params = _init_residual_readout(
            net, params, config, training_data, tf_record_present, _graph_to_batch_fn
        )
        flat = traverse_util.flatten_dict(unfreeze(params))
        residual = traverse_util.unflatten_dict(
            {k: v for k, v in flat.items() if any(c.startswith('energy_residual') for c in k)}
        )
        if count_trainable_params(residual, trainable_subset_keys, frozen_subset_keys) == 0:
            logger.warning(
                'Fine-tuning strategy %r freezes the residual energy readout '
                '(model.energy_residual_mlp_widths); a new one stays zero. Use '
                '--strategy readout_only or full to train it.', strategy
            )

    if anchor_weights:
        # The teacher is the pretrained model: the weights without the LoRA factors.
        _graph_to_batch_fn = _with_long_range_anchor(
            _graph_to_batch_fn, net, lora_utils.strip_lora(params), list(anchor_weights)
        )

    checkpointing = lora_utils.LoraCheckpointing(params, lora_scale) if use_lora else None

    data_parallel = _data_parallel(config, tf_record_present)
    if tf_record_present is True:
        training_utils.fit_from_iterator(
            model=net,
            optimizer=opt,
            loss_fn=loss_fn,
            val_fn=val_fn,
            graph_to_batch_fn=_graph_to_batch_fn,
            batch_max_num_edges=config.training.batch_max_num_edges,
            batch_max_num_nodes=config.training.batch_max_num_nodes,
            batch_max_num_graphs=config.training.batch_max_num_graphs,
            batch_max_num_pairs=config.training.batch_max_num_pairs,
            training_iterator=training_data,
            validation_iterator=validation_data,
            params=params,
            ckpt_dir=ckpt_dir,
            on_training_ready=publish_metadata,
            eval_every_num_steps=config.training.eval_every_num_steps,
            allow_restart=config.training.allow_restart,
            training_seed=config.training.training_seed,
            model_seed=config.training.model_seed,
            log_gradient_values=config.training.log_gradient_values,
            num_epochs=config.training.num_epochs,
            use_wandb=use_wandb,
            # Adaptive robust loss
            use_adaptive_robust_loss=use_adaptive_robust_loss,
            adaptive_robust_loss_targets=adaptive_robust_loss_targets,
            adaptive_robust_loss_init_alpha=adaptive_robust_loss_init_alpha,
            adaptive_robust_loss_init_scale=adaptive_robust_loss_init_scale,
            # Dataset info for effective epoch tracking
            dataset_info=training_data.dataset_info() if hasattr(training_data, 'dataset_info') else None,
            **_reduce_lr_kwargs(config),
            data_parallel=data_parallel,
        )
    else:
        training_utils.fit(
            model=net,
            optimizer=opt,
            loss_fn=loss_fn,
            val_fn=val_fn,
            graph_to_batch_fn=_graph_to_batch_fn,
            batch_max_num_edges=config.training.batch_max_num_edges,
            batch_max_num_nodes=config.training.batch_max_num_nodes,
            batch_max_num_graphs=config.training.batch_max_num_graphs,
            batch_max_num_pairs=config.training.batch_max_num_pairs,
            training_data=training_data,
            validation_data=validation_data,
            params=params,
            ckpt_dir=ckpt_dir, #TODO: or ckpt_dir=workdir / 'checkpoints',?
            on_training_ready=publish_metadata,
            eval_every_num_steps=config.training.eval_every_num_steps,
            allow_restart=config.training.allow_restart,
            num_epochs=config.training.num_epochs,
            training_seed=config.training.training_seed,
            model_seed=config.training.model_seed,
            log_gradient_values=config.training.log_gradient_values,
            use_wandb=use_wandb,
            # Adaptive robust loss
            use_adaptive_robust_loss=use_adaptive_robust_loss,
            adaptive_robust_loss_targets=adaptive_robust_loss_targets,
            adaptive_robust_loss_init_alpha=adaptive_robust_loss_init_alpha,
            adaptive_robust_loss_init_scale=adaptive_robust_loss_init_scale,
            **_reduce_lr_kwargs(config),
            checkpointing=checkpointing,
        )
    logger.info('Training has finished!')



@functools.cache
def _shipped_filters():
    """(min_distance, max_force) of the packaged train and finetune configs."""
    folder = Path(__file__).resolve().parents[2] / 'config'
    pairs = set()
    for name in ('config.yaml', 'finetune.yaml'):
        try:
            data = yaml.safe_load((folder / name).read_text()) or {}
        except (OSError, yaml.YAMLError):
            continue
        filt = (data.get('data') or {}).get('filter') or {}
        pairs.add((filt.get('min_distance'), filt.get('max_force')))
    return pairs

def data_loader_from_config(config):
    """Create a data loader from config.
    
    Args:
        config: Configuration object
        
    Returns:
        DataLoader instance and tf_record_present flag
    """
    # Initialize variables
    loader = None
    tf_record_present = False

    # Get dataset paths and weights from config
    if hasattr(config.data, 'datasets'):
        # Multiple datasets case
        dataset_paths = [Path(d['path']).expanduser().resolve() for d in config.data.datasets]
        dataset_weights = [d.get('weight', 1.0) for d in config.data.datasets]
        tf_record_present = all(len([1 for x in os.scandir(p) if Path(x).suffix[:9] == '.tfrecord']) > 0 for p in dataset_paths)
        # Multi-dataset training (config.data.datasets) is implemented only for the TFDS loader.
        # If none/some of the paths contain .tfrecord shards the code below would fall through
        # to the ASE/NPZ branch and crash with UnboundLocalError on data_filepath. Fail loudly.
        if not tf_record_present:
            raise ValueError(
                "config.data.datasets (multi-dataset training) is only supported by the TFDS "
                "dataloader, but no .tfrecord shards were found in one or more of: "
                f"{[str(p) for p in dataset_paths]}. Either convert each dataset to TFDS shards "
                "(see https://so3lr.github.io/training/from-scratch/), or use a single dataset via "
                "config.data.filepath."
            )
    else:
        # Single dataset case (original functionality)
        data_filepath = data_path_from_config(config=config)

    energy_unit = energy_unit_from_config(config=config)
    length_unit = length_unit_from_config(config=config)
    dipole_vec_unit = dipole_vec_unit_from_config(config=config)

    if tf_record_present:
        loader = data.QCMLDataLoaderSparseParallel(
            config=config,
            input_folders=dataset_paths,
            dataset_weights=dataset_weights,
            length_unit=length_unit,
            energy_unit=energy_unit,
            dipole_vec_unit=dipole_vec_unit,
        )
    else:
        # config.data.filter.min_distance / max_force are honoured only by the TFDS loader.
        # If the user set them but we are about to instantiate an ASE/NPZ loader, warn loudly
        # so the values are not silently ignored. The shipped configs' own values only get a
        # note in the log: every ASE/NPZ run with a default config would warn otherwise.
        if hasattr(config.data, 'filter'):
            _filt = config.data.filter
            _min_d = _filt.min_distance if hasattr(_filt, 'min_distance') else None
            _max_f = _filt.max_force if hasattr(_filt, 'max_force') else None
            if _min_d is not None or _max_f is not None:
                logger.log(
                    logging.INFO if (_min_d, _max_f) in _shipped_filters() else logging.WARNING,
                    "config.data.filter.* is honoured only by the TFDS dataloader. "
                    f"You set min_distance={_min_d}, max_force={_max_f}, but the ASE/NPZ "
                    "loader will IGNORE these values -- no structures will be filtered out. "
                    "Convert the dataset to TFDS shards if filtering is required."
                )
        if data_filepath.is_file():
            if data_filepath.suffix == '.npz':
                loader = data.NpzDataLoaderSparse(input_file=data_filepath)
            else:
                loader = data.AseDataLoaderSparse(input_file=data_filepath)
        elif data_filepath.is_dir():
            npz_record_present = len([1 for x in os.scandir(data_filepath) if Path(x).suffix == '.npz']) > 0
            if npz_record_present:
                loader = data.NpzDataLoaderSparse(input_folder=data_filepath)
            else:
                loader = data.AseDataLoaderSparse(input_folder=data_filepath)
        else:
            raise ValueError(f"Data path {data_filepath} does not exist or is not accessible")

    if loader is None:
        raise ValueError(f"Could not initialize data loader for paths {dataset_paths}")

    return loader, tf_record_present


def prepare_training_and_validation_data(config, loader, tf_record_present,
                                         model_config: Optional = None,
                                         pending_metadata=None):
    # Lock the config.
    config = config.lock()
    # If model config is not None, lock it. Otherwise, use model config from the config. 
    # This handles the case where config and model config can be different, i.e. during finetuning or transfer learning.
    if model_config is not None:
        model_config = model_config.lock()
    else:
        model_config = config.model

    workdir = workdir_from_config(config=config)
    data_filepaths = data_path_from_config(config=config)

    # Extract the units from config.
    energy_unit = energy_unit_from_config(config=config)
    length_unit = length_unit_from_config(config=config)
    dipole_vec_unit = dipole_vec_unit_from_config(config=config)

    # Get dataset weights if specified
    if hasattr(config.data, 'datasets'):
        dataset_weights = [d.get('weight', 1.0) for d in config.data.datasets]
    else:
        dataset_weights = [1.0]  # Default weight for single dataset

    if not tf_record_present:
        num_train = config.training.num_train
        num_valid = config.training.num_valid
        num_data = loader.cardinality()
        if num_train + num_valid > num_data:
            raise ValueError(
                f"num_train + num_valid = {num_train + num_valid} exceeds the number of data points {num_data}"
                f" in {data_filepaths}."
            )
        split_seed = config.data.split_seed
        numpy_rng = np.random.RandomState(split_seed)

        # Choose the data points that are used training (training + validation data).
        all_indices = np.arange(num_data)
        numpy_rng.shuffle(all_indices)
        # We sort the indices after extracting them from the shuffled list, since we iteratively load the data with the
        # data loader.
        training_and_validation_indices = np.sort(all_indices[:(num_train + num_valid)])
        test_indices = np.sort(all_indices[(num_train + num_valid):])

        # Cutoff is in Angstrom, so we have to divide the cutoff by the length unit.
        from so3lr.cli.presentation import get_reporter, reading_progress
        get_reporter().phase('Loading', 'Reading the dataset and building neighbour lists')
        training_and_validation_data, data_stats = loader.load(
            cutoff=model_config.cutoff / length_unit,
            cutoff_lr=config.data.neighbors_lr_cutoff / length_unit if config.data.neighbors_lr_bool is True else None,
            calculate_neighbors_lr=config.data.neighbors_lr_bool,
            pick_idx=training_and_validation_indices,
            progress=reading_progress(num_data),
        )
        # Since the training and validation indices are sorted, the index i at the n-th entry in
        # training_and_validation_indices corresponds to the n-th entry in training_and_validation_data which is
        # the i-th data entry in the loaded data.
        split_indices = np.arange(num_train + num_valid)
        numpy_rng.shuffle(split_indices)
        internal_train_indices = split_indices[:num_train]
        internal_validation_indices = split_indices[num_train:]

        training_data = [training_and_validation_data[i_train] for i_train in internal_train_indices]
        validation_data = [training_and_validation_data[i_val] for i_val in internal_validation_indices]
        del training_and_validation_data

        assert len(internal_train_indices) == num_train
        assert len(internal_validation_indices) == num_valid

        # internal_*_indices only run from [0, num_train+num_valid]. To get their original position in the full data set
        # we collect them from training_and_validation_indices. Since we will load training and validation data as
        # training_and_validation_data[internal_*_indices], we need to make sure that training_and_validation_indices
        # and training_and_validation_data have the same order in the sense of referencing indices. This is achieved by
        # sorting the indices as described above.
        train_indices = training_and_validation_indices[internal_train_indices]
        validation_indices = training_and_validation_indices[internal_validation_indices]
        assert len(train_indices) == num_train
        assert len(validation_indices) == num_valid
        _record_split_metadata(workdir, dict(
            training=train_indices.tolist(),
            validation=validation_indices.tolist(),
            test=test_indices.tolist(),
        ), pending_metadata)
    else:
        # Prepared TFDS datasets already contain train/validation splits and
        # use their per-dataset caps. Global counts belong to the ASE/NPZ
        # random split; they may be null (fine-tuning defaults), or unrelated
        # to the selected TFDS records.
        # For parallel data loading, we need to ensure batch parameters are set
        if config.training.batch_max_num_nodes is None or config.training.batch_max_num_edges is None:
            raise ValueError(
                'When using QCMLDataLoaderSparseParallel, `batch_max_num_nodes` and `batch_max_num_edges` must be '
                'specified in the config file via training.batch_max_num_nodes and training.batch_max_num_edges.'
            )
            
        # Check batch_max_num_pairs if neighbors_lr_bool is True
        if config.data.neighbors_lr_bool is True and config.training.batch_max_num_pairs is None:
            raise ValueError(
                'When using QCMLDataLoaderSparseParallel with neighbors_lr_bool=True, `batch_max_num_pairs` must be '
                'specified in the config file via training.batch_max_num_pairs.'
            )
        
        # Create the parallel loader with the full config
        # parallel_loader = data.QCMLDataLoaderSparseParallel(
        #     config=config,
        #     input_folders=data_filepaths,
        #     dataset_weights=dataset_weights,
        #     length_unit=length_unit,
        #     energy_unit=energy_unit
        # )
        
        # # Get data for training and validation
        # training_data = parallel_loader
        # validation_data = parallel_loader
        training_data = loader
        validation_data = loader

        data_stats = None
        # Save the splits.
        _record_split_metadata(workdir, dict(
            training='tfds', validation='tfds', test='tfds',
        ), pending_metadata)

    # Explicitly unlock the config.
    config = config.unlock()
    if config.data.shift_mode == 'mean':
        config.data.energy_shifts = config_dict.placeholder(dict)
        energy_mean = data.transformations.calculate_energy_mean(training_data) * energy_unit
        num_nodes = data.transformations.calculate_average_number_of_nodes(training_data)
        energy_shifts = {str(a): float(energy_mean / num_nodes) for a in range(119)}
        config.data.energy_shifts = energy_shifts
    elif config.data.shift_mode == 'lse':
        config.data.energy_shifts = config_dict.placeholder(dict)
        config.data.energy_shifts = data.transformations.calculate_lse_energy_shifts(
            training_data, energy_unit=energy_unit
        )
    elif config.data.shift_mode == 'custom':
        if config.data.energy_shifts is None:
            raise ValueError('For config.data.shift_mode == custom config.data.energy_shifts must be given.')
    else:
        config.data.energy_shifts = {str(a): 0. for a in range(119)}
    # And lock again.
    config = config.lock()

    # Print energy shifts
    non_zero_shifts = {int(k): v for k, v in config.data.energy_shifts.items() if abs(v) > 1e-10}
    if non_zero_shifts:
        logger.info(f'Energy shifts (shift_mode={config.data.shift_mode}):')
        for z in sorted(non_zero_shifts.keys()):
            logger.info(f'  Z={z}: {non_zero_shifts[z]:.6f} eV')
    else:
        logger.info('No energy shifts applied.')

    if not tf_record_present:
        training_data = list(data.transformations.subtract_atomic_energy_shifts(
            data.transformations.unit_conversion(
                training_data,
                energy_unit=energy_unit,
                length_unit=length_unit,
                dipole_vec_unit=dipole_vec_unit
            ),
            atomic_energy_shifts={int(k): v for (k, v) in config.data.energy_shifts.items()}
        ))

        validation_data = list(data.transformations.subtract_atomic_energy_shifts(
            data.transformations.unit_conversion(
                validation_data,
                energy_unit=energy_unit,
                length_unit=length_unit,
                dipole_vec_unit=dipole_vec_unit
            ),
            atomic_energy_shifts={int(k): v for (k, v) in config.data.energy_shifts.items()}
        ))
    else:
        if config.data.shift_mode in ['custom', 'mean', 'lse']:
            raise NotImplementedError(
                'For TFDSDataSets, energy shifting is not supported yet.'
            )
        # Unit conversion is performed by the TFDS loader before filters and
        # neighbor construction.  Applying it here would convert every batch a
        # second time.
            

    return training_data, validation_data, data_stats


def workdir_from_config(config):
    workdir = config.workdir
    workdir = Path(workdir).expanduser().resolve()
    return workdir


def data_path_from_config(config):
    """Get the data path from the config.
    
    Args:
        config: The configuration object.
        
    Returns:
        List of paths to the input data folders.
    """
    if hasattr(config.data, 'datasets'):
        # Handle multiple datasets
        data_paths = [d['path'] for d in config.data.datasets]
        return data_paths
    else:
        # Handle single dataset (backward compatibility)
        data_path = config.data.filepath
        data_path = Path(data_path).expanduser().resolve()
        return data_path  # Return as list for consistency


def dipole_vec_unit_from_config(config):
    return parse_unit_expression(config.data.dipole_vec_unit, 'data.dipole_vec_unit')


def energy_unit_from_config(config):
    return parse_unit_expression(config.data.energy_unit, 'data.energy_unit')


def length_unit_from_config(config):
    return parse_unit_expression(config.data.length_unit, 'data.length_unit')


def check_config(config):
    neighbors_lr_cutoff = config.data.neighbors_lr_cutoff
    neighbors_lr_bool = config.data.neighbors_lr_bool

    if neighbors_lr_bool is True:
        if neighbors_lr_cutoff is None:
            raise ValueError(
                f'If long-range neighbors are calculated, long-range cutoff must be specified in config. '
                f'Received {neighbors_lr_bool=} and {neighbors_lr_cutoff=} from config.'
            )
