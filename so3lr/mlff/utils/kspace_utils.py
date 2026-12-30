import logging
from typing import Tuple, Optional

import jax
import jax.numpy as jnp
import jaxpme
import numpy as np

logger = logging.getLogger("SO3LR")

from so3lr.kspace_defaults import (  # noqa: F401  (re-exported)
    DEFAULT_KSPACE_DISPERSION_INTERP_NODES, DEFAULT_KSPACE_DISPERSION_SMEARING,
    DEFAULT_KSPACE_DISPERSION_SPACING, DEFAULT_KSPACE_INTERP_NODES,
    DEFAULT_KSPACE_SMEARING, DEFAULT_KSPACE_SPACING)


def _net_force_dtype(dtype=None):
    """Accumulator/weight dtype: float64 when JAX x64 is enabled, else float32."""
    if dtype is None:
        return jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    dt = jnp.dtype(dtype)
    if dt == jnp.float64 and not jax.config.jax_enable_x64:
        return jnp.float32
    return dt


def net_force_weights(n: int, masses=None, dtype=jnp.float64) -> jnp.ndarray:
    """Normalized per-atom weights of shape ``(n, 1)`` for k-space net-force removal.

    With ``masses`` provided (shape ``(n,)`` or ``(n, 1)``), returns ``m_i / M_tot`` so
    subtracting ``weights * F_net`` applies a uniform acceleration shift ``-F_net / M_tot``
    and performs zero spurious internal work when ``P_COM = 0``. With ``masses=None``,
    returns uniform weights ``1 / n``. Computed in float64 before casting to ``dtype``
    (or float32 if JAX x64 is disabled).
    """
    n = int(n)
    if n <= 0:
        raise ValueError(f"net_force_weights requires n > 0, got {n}")
    dt = _net_force_dtype(dtype)
    if masses is None:
        return jnp.full((n, 1), 1.0 / n, dtype=dt)
    if isinstance(masses, jax.core.Tracer):
        m = jnp.asarray(masses, dtype=dt)
        if m.shape not in ((n,), (n, 1)):
            raise ValueError(f"masses must have shape ({n},) or ({n}, 1), got {m.shape}")
        m = m.reshape(n, 1)
        return m / jnp.sum(m)
    m = np.asarray(masses, dtype=np.float64)
    if m.shape not in ((n,), (n, 1)):
        raise ValueError(f"masses must have shape ({n},) or ({n}, 1), got {m.shape}")
    if not np.all(np.isfinite(m)) or np.any(m < 0.0):
        raise ValueError("masses must be finite and non-negative")
    total = float(np.sum(m))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError(f"total mass must be finite and positive, got {total}")
    return jnp.asarray(m.reshape(n, 1) / total, dtype=dt)


def remove_net_force_array(forces: jnp.ndarray, weights=None) -> jnp.ndarray:
    """Subtract the net force from ``forces`` (shape ``(n, 3)``), preserving ``forces.dtype``.

    With ``weights`` of shape ``(n, 1)`` (from :func:`net_force_weights`), subtracts
    ``weights * sum(forces, axis=0)``; with ``weights=None``, subtracts the uniform mean
    ``sum(forces, axis=0) / n``. Accumulates the net force in float64 when JAX x64 is
    enabled and casts the correction back to ``forces.dtype``.
    """
    acc_dt = _net_force_dtype(jnp.promote_types(forces.dtype, jnp.float64))
    f_net = jnp.sum(forces.astype(acc_dt), axis=0, keepdims=True)
    if weights is None:
        corr = f_net / forces.shape[0]
    else:
        corr = jnp.asarray(weights, dtype=acc_dt) * f_net
    return forces - corr.astype(forces.dtype)


def kspace_grid_shape(kspace_method, kspace_spacing, box):
    """Mesh shape the method would build for this cell, as a hashable tuple (or None).

    The k-grid arrays themselves are pure shape carriers -- jaxpme returns
    ``ones(shape)`` and every consumer reads only ``.shape``, regenerating the
    k-vectors from each graph's own cell -- so the shape is exactly what a
    JIT-compiled step depends on, and cells that share it can share a batch.
    """
    if kspace_method is None:
        return None
    cell = jnp.asarray(box)
    if kspace_method == 'ewald':
        return tuple(int(s) for s in jaxpme.kspace.get_kgrid_ewald_shape(
            cell, lr_wavelength=jnp.array([kspace_spacing])))
    return tuple(int(s) for s in jaxpme.kspace.get_kgrid_mesh_shape(
        cell, mesh_spacing=jnp.array([kspace_spacing])))

def setup_kspace_grid(
    kspace_electrostatics: str,
    kspace_smearing: float,
    kspace_spacing: float,
    box: jnp.ndarray,
    k_grid: jnp.ndarray = None,
    dtype=None,
) -> Tuple[Optional[jnp.ndarray], Optional[jnp.ndarray]]:
    """
    Setup the k-space grid for Ewald summation.
    Args:
        kspace_electrostatics (str): Type of k-space electrostatics (None or 'ewald' or 'pme').
        kspace_smearing (float): Smearing value for the k-space grid.
        kspace_spacing (float): Spacing for the k-space grid.
        box (jnp.ndarray): Box of the system. Shape (3, 3), (3,), or (1,).
        k_grid (jnp.ndarray): Existing k-space grid to reuse if shape matches.
        dtype: Working dtype for the returned arrays. They are built from Python
            floats, which become float64 whenever x64 is on -- even in a float32
            run -- and a float64 smearing then promotes everything downstream.
            None keeps the historical behaviour (no cast).
    Returns:
        Tuple[jnp.ndarray, jnp.ndarray]: k-space grid and smearing values.
    """

    k_spacing = jnp.array([kspace_spacing])
    k_smearing = jnp.array([kspace_smearing])
    if box.shape == (3, 3):
        cell = box
    elif box.shape == (3, ):
        cell = jnp.diag(box)
    elif box.shape == (1,):
        cell = jnp.diag(jnp.repeat(box, 3))
    else:
        raise ValueError(f"k-space grid setup: Invalid box shape {box.shape}. Expected (3, 3), (3,), or (1,).")

    if kspace_electrostatics == 'ewald':
        if k_grid is None or k_grid.shape != jaxpme.kspace.get_kgrid_ewald_shape(cell, lr_wavelength=k_spacing):
            k_grid = jnp.asarray(jaxpme.kspace.get_kgrid_ewald(cell, lr_wavelength=k_spacing))
            logger.info(f'Doing Ewald with k-grid shape: {k_grid.shape}')
    elif kspace_electrostatics == 'pme' or kspace_electrostatics == 'p3m':
        if k_grid is None or k_grid.shape != jaxpme.kspace.get_kgrid_mesh_shape(cell, mesh_spacing=k_spacing):
            k_grid = jnp.asarray(jaxpme.kspace.get_kgrid_mesh(cell, mesh_spacing=k_spacing))
            logger.info(f'Doing {kspace_electrostatics.upper()} with k-grid shape: {k_grid.shape}')
    else:
        k_grid = None
        k_smearing = None
    if dtype is not None:
        k_grid = None if k_grid is None else jnp.asarray(k_grid, dtype=dtype)
        k_smearing = None if k_smearing is None else jnp.asarray(k_smearing, dtype=dtype)
    return k_grid, k_smearing
