"""SO3LR energy and forces for millions of atoms on one GPU (Pallas-Triton kernels).

    from so3lr.flash.loader import load_params
    from so3lr.flash.engine import FlashSO3LR
    params, statics = load_params("so3lr-tauri-m", precision="float32", lr_cutoff=12.0)
    eng = FlashSO3LR(params, statics, z, box)          # box: lattice vectors as rows, [3, 3]
    energy, forces = eng.energy_forces(positions)      # jitted

A cell grid and an int32 short-range neighbour table built on the GPU, attention
kernels that take positions and return forces, short-range pair and streamed
long-range kernels, and the per-atom parts (projections, MLPs, heads) in atom tiles
with ``jax.vjp``. Nothing is stored per edge or per pair, so memory grows by a few KiB
per atom; the forward and backward are scheduled by hand, layer by layer.

Three of these ideas come from Symmetrix-XL (Fu et al., arXiv:2610.01036): tabulated
radial functions (each layer's radial filters are cubic Hermite tables of r), streaming
the edges (each kernel program walks its atom's neighbours in chunks, so no edge array
exists), and tiled execution (the per-atom work runs over fixed-size atom tiles).

* Per-atom sums (messages, projection gradients, forces) are loop carries written once
  per atom, so the kernels need no read-modify-write of their own rows.
* The electrostatic pair function depends only on r and Pallas-Triton has no erf, so
  it is a cubic Hermite table of r (16384 intervals, exact values and derivatives at
  the nodes; |error| < 1e-12 of the function), out to 8 sigma, where erf(r/sigma) is 1
  in float64; past that (a long-range cutoff such as 1000 A) it is computed in closed form.
* The tile loops are ``lax.fori_loop`` over fixed-size tiles; the last tile is shifted
  back to end at N and only its new atoms are written.
* Memory modes (``MODES``) trade speed for memory: what is kept between the forward and
  the backward, and what is computed again.
* Long range in real space, or with particle-mesh Ewald for electrostatics and/or
  dispersion (``pme_electrostatics=(smearing, spacing)``, ``pme_dispersion=...``: the
  mesh as jaxpme builds it for ``--kspace-electrostatics pme`` /
  ``kspace_dispersion: pme``). The mesh is fixed in space, so its forces leave a small
  net force; with ``remove_net_force`` (MD and opt: ``md.build_engine``) the net force is
  subtracted (mass-weighted when ``masses`` are given, else uniform), which keeps an MD box from drifting as a whole.
* ``energy_forces_strain`` also returns dE/d(strain) (the isotropic virial, box and
  positions scaled together, as jax-md's NPT takes it; ``diag=True``: per axis, for
  semi-isotropic NPT); the box is an argument of the compiled programs (``set_box``), so a
  box that moves compiles nothing.
* Several GPUs of one node (``devices``): every kernel and per-atom stage writes only its
  own atom's row and reads the others', so each device computes an equal share of the
  rows from full copies of the per-atom arrays, and the devices exchange their rows
  (all-gather) wherever the next stage reads other atoms: each layer's output, its
  gradients in the backward, the charges and dispersion ratios. Each device spreads
  every atom on the PME mesh; the forces are the same as on one.

Periodic boxes of any shape (``cell.py``) down to a few A across (``check.box_problem``): where a width is under 2 x
the long-range cutoff, the long range sums over every periodic image within it, and under
2 x the short-range cutoff the short range too (an atom's own images included;
``check.image_grid``), as the neighbour-list engine's explicit images do; or free space (``box=None``: the gas phase, run
in a periodic box with room for the atoms and the cutoffs, ``check.vacuum_box``); models
with one head per degree entry, degrees 1-4 (so3lr-tauri-s, -m, -l, and the legacy so3lr:
LayerNorm, ZBL repulsion, its Hirshfeld ratios for both dispersion ratios).
``so3lr.flash.md`` runs MD with it; ``python -m so3lr.flash.verify`` compares it with the
neighbour-list potential.
"""
from __future__ import annotations

import contextlib
import logging
import math
import os
from functools import partial, reduce

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu
from jax.sharding import NamedSharding, PartitionSpec

import jaxpme

from so3lr.flash import blocks
from so3lr.flash.cell import box_matrix, box_numbers, standard_cell, widths
from so3lr.flash.check import KERNELS, box_problem, grid_problem, is_rocm, layout as grid_layout, vacuum_box, vacuum_fits, vacuum_size
from so3lr.mlff.nn.embed.embed_sparse import PAIR_FLOOR_WIDTH, nlh_reference_distance
from so3lr.mlff.nn.layer.so3krates_layer_sparse import EV_CAP_WIDTH, ev_cap_thresholds, soft_cap_ev_scale
from so3lr.mlff.nn.observable.observable_sparse import c6_raw_potential, p3m_influence
from so3lr.mlff.utils.kspace_utils import kspace_grid_shape, net_force_weights, remove_net_force_array

logger = logging.getLogger("SO3LR")
BE = 16              # edges per chunk in the pair kernels
NUM_WARPS = 2
# The attention kernels' launch, (edges per chunk, warps), by the width of the spherical
# filters' hidden layer (so3lr-tauri-s/m 32, so3lr-tauri-l 64). On float32 sh<=32, bwd_degrees
# uses BE=16 (same register budget as bwd_heads); float64 stays at BE=8 to avoid spills.
ATT_LAUNCH = {
    32: {"fwd": (16, 2), "bwd_heads": (16, 2), "bwd_degrees": (8, 2)},
    64: {"fwd": (16, 4), "bwd_heads": (32, 4), "bwd_degrees": (16, 4)},
}
BL = 64              # candidates per chunk in the long-range kernel
NFW = 6              # per-atom sums the pair kernels add to: force (x, y, z), per-axis virial (x, y, z)
AXIS = "atoms"       # the device axis of the several-GPU mesh
_SPEC_REP = PartitionSpec()
PRECISIONS = ("strict", "fast")

# Multi-GPU slab-halo and distributed PME tuning thresholds (shared across policy sites).
_HALO_MARGIN = 1.25                 # safety factor on geometric slab-boundary atom count
_HALO_MIN_PAD = 256.0               # minimum extra halo rows for density fluctuations
_HALO_MAX_FRAC = 0.85               # upper bound on (nl + 2*H) / n (keeps nl + 2*H < n)
_HALO_A2A_P8_MIN_H = 8192           # P=8 halo width above which 1 all_to_all beats 2 ppermutes
_PME_SLAB_MIN_ELEMS = 256 ** 3      # minimum mesh size to slab-shard PME across ranks
_PME_WIN_MIN_GHOST = 16             # minimum ghost x-planes per side in windowed PME gather
_PME_SHARD_MIN_ATOMS_CUDA = 2_000_000    # general-path CUDA PME all-reduce crossover
_PME_SHARD_MIN_ATOMS_FALLBACK = 250_000  # general-path non-CUDA PME all-reduce crossover
_PME_BARRIER_MIN_BYTES = 128 << 20       # minimum mesh bytes to serialize el/disp PME stages


def _env_enabled(name, default="1"):
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")


def _parse_precision(val, source):
    p = str(val).strip().lower()
    if p not in PRECISIONS:
        raise ValueError(f"{source} must be one of {', '.join(PRECISIONS)} (received {val!r})")
    return p


def resolve_kernel_precision(requested=None, dtype=jnp.float32, default="strict"):
    """Resolve ``(cuda_precision, pallas_precision)`` in ``{'strict', 'fast'}``.

    ``float64`` always runs ``strict``. An explicit ``requested`` (``'fast'`` or ``'strict'``)
    applies to both backends. Otherwise ``default`` (``'strict'`` for direct library calls,
    ``nve``, ``opt``, ``eval``; ``'fast'`` for thermostatted MD) is overridden by
    ``$SO3LR_FLASH_PRECISION`` (both backends) and/or ``$SO3LR_CUDA_PRECISION`` /
    ``$SO3LR_PALLAS_PRECISION`` (each backend independently, without altering the other's default).
    """
    if jnp.dtype(dtype) != jnp.float32:
        return "strict", "strict"
    if requested is not None and requested != "auto":
        p = _parse_precision(requested, "kernel_precision")
        return p, p
    base = _parse_precision(default, "default_precision")
    env_flash = os.environ.get("SO3LR_FLASH_PRECISION")
    if env_flash:
        base = _parse_precision(env_flash, "SO3LR_FLASH_PRECISION")
    env_cuda = os.environ.get("SO3LR_CUDA_PRECISION")
    env_pallas = os.environ.get("SO3LR_PALLAS_PRECISION")
    cuda_p = _parse_precision(env_cuda, "SO3LR_CUDA_PRECISION") if env_cuda else base
    pallas_p = _parse_precision(env_pallas, "SO3LR_PALLAS_PRECISION") if env_pallas else base
    return cuda_p, pallas_p


def _warps(n):
    """Warps for a launch tuned with n on NVIDIA: half on ROCm (64-lane wavefronts), as measured
    on the MI355X."""
    return max(1, n // 2) if is_rocm() else n


def _att_launch(width, dtype=None):
    """ATT_LAUNCH for this filter width (the nearest wider tabulated), warps for this platform."""
    wkey = min((w for w in ATT_LAUNCH if w >= width), default=max(ATT_LAUNCH))
    out = {k: (be, _warps(w)) for k, (be, w) in ATT_LAUNCH[wkey].items()}
    if dtype == jnp.float32 and width <= 32:
        out["bwd_degrees"] = (16, out["bwd_degrees"][1])
    return out


def _cp(num_warps):
    return plgpu.CompilerParams(num_warps=num_warps, num_stages=1)


def _mm(a, b, x3=False, fast_mm=False):
    """A float32 dot: FP16 matrix/tensor cores in fast mode (portable NVIDIA + AMD ROCm),
    otherwise FMAs (the forward), or x3: on tensor cores as three TF32 products (the
    backward), whose float32 energies and forces are as close to float64."""
    if a.dtype == jnp.float32 and fast_mm:
        return jnp.dot(a.astype(jnp.float16), b.astype(jnp.float16), preferred_element_type=jnp.float32)
    # TF32x3 only on NVIDIA GPUs (not ROCm or CPU)
    use_x3 = x3 and jax.default_backend() == "gpu" and not is_rocm()
    precision = lax.DotAlgorithmPreset.TF32_TF32_F32_X3 if use_x3 else lax.Precision.HIGHEST
    return jnp.dot(a, b, precision=precision, preferred_element_type=a.dtype)


def _filter_mm(hz, wb, c0, G, x3=False, fast_mm=False):
    """hz [BE, SH] @ wb[:, c0:c0+G]. Pallas-Triton has no float64 dot, so float64 sums
    over the SH hidden units (weight rows read from the ref: values cannot be sliced)."""
    if hz.dtype != jnp.float64:
        return _mm(hz, wb[:, pl.ds(c0, G)], x3, fast_mm=fast_mm)
    sh = jnp.arange(hz.shape[1])
    out = jnp.zeros((hz.shape[0], G), hz.dtype)
    for k in range(hz.shape[1]):
        col = jnp.sum(jnp.where(sh[None, :] == k, hz, 0.0), axis=1)
        out = out + col[:, None] * wb[k, pl.ds(c0, G)][None, :]
    return out


def _filter_mm_t(gw, wb, c0, G, fast_mm=False):
    """gw [BE, G] @ wb[:, c0:c0+G].T -> [BE, SH] (float64 likewise; the backward's: TF32x3)."""
    if gw.dtype != jnp.float64:
        return _mm(gw, wb[:, pl.ds(c0, G)].T, x3=True, fast_mm=fast_mm)
    nsh = wb.shape[0]
    sh = jnp.arange(nsh)
    out = jnp.zeros((gw.shape[0], nsh), gw.dtype)
    for k in range(nsh):
        out = jnp.where(sh[None, :] == k, jnp.sum(gw * wb[k, pl.ds(c0, G)][None, :], axis=1)[:, None], out)
    return out


# =========================================================================== #
# kernel pieces (plain functions, traced into the kernels)
# =========================================================================== #
def _i32(x):
    return jnp.asarray(x).astype(jnp.int32)


def _rem(a, b):
    """a mod b for a >= 0 (lax.rem: jnp's % lowers to a floor-mod select that Pallas-Triton
    miscompiles for integers)."""
    return lax.rem(_i32(a), _i32(b))


def _div(a, b):
    """a // b for a >= 0."""
    return lax.div(_i32(a), _i32(b))


def _cdiv(a, b):
    return _div(_i32(a) + (b - 1), b)


def _min_image(d, L):
    return d - L * jnp.floor(d / L + 0.5)


def _wrap(x, L):
    """x wrapped strictly into [0, L): the canonical coordinate used by _pos3 and build_grid."""
    w = x - L * jnp.floor(x / L)
    w = jnp.where(w < 0.0, w + L, w)
    return jnp.where(w >= L, w - L, w)


# Inside a traced program the box is the three sides of an orthorhombic one, or the six numbers
# (Lx, Ly, Lz, xy, xz, yz) of a cell in the standard form of cell.py: the functions below tell them
# apart by their number, so an orthorhombic box runs what it always did.


def _wrap_tol(dtype):
    """How far outside a tilted cell (fractional) still counts as inside (cell.cuh's TOL)."""
    return 1e-9 if dtype == jnp.float64 else 1e-5


def _box_of(boxl):
    """The three or six numbers of a kernel's box argument."""
    return tuple(boxl[k] for k in range(boxl.shape[0]))


def _min_images(d, box):
    """A displacement (x, y, z)'s minimum image. In a tilted cell the lattice vectors come off in
    turn, c by z, b by y, a by x: the image nearer than half of every width of the cell, where
    there is one (the only ones asked for: the layout has every width at least twice the reach)."""
    if len(box) == 3:
        return [_min_image(v, L) for v, L in zip(d, box)]
    Lx, Ly, Lz, xy, xz, yz = box
    x, y, z = d
    k = jnp.floor(z / Lz + 0.5)
    x, y, z = x - k * xz, y - k * yz, z - k * Lz
    k = jnp.floor(y / Ly + 0.5)
    return [_min_image(x - k * xy, Lx), y - k * Ly, z]


def _shifted(d, sh, box):
    """(x, y, z) moved by sh boxes (whole numbers of a, b, c)."""
    if len(box) == 3:
        return [v + s.astype(v.dtype) * L for v, s, L in zip(d, sh, box)]
    Lx, Ly, Lz, xy, xz, yz = box
    a, b, c = (s.astype(v.dtype) for s, v in zip(sh, d))
    return [d[0] + a * Lx + b * xy + c * xz, d[1] + b * Ly + c * yz, d[2] + c * Lz]


def _fractional(p, box):
    """(x, y, z) in units of the lattice vectors."""
    if len(box) == 3:
        return [v / L for v, L in zip(p, box)]
    Lx, Ly, Lz, xy, xz, yz = box
    c = p[2] / Lz
    b = (p[1] - c * yz) / Ly
    return [(p[0] - b * xy - c * xz) / Lx, b, c]


def _solve_lattice(v, box):
    """g with a . g, b . g, c . g = v for the lattice vectors a, b, c: a gradient per fractional
    coordinate to one per A, or 2 pi (m0, m1, m2) to its wavevector."""
    if len(box) == 3:
        return [w / L for w, L in zip(v, box)]
    Lx, Ly, Lz, xy, xz, yz = box
    x = v[0] / Lx
    y = (v[1] - xy * x) / Ly
    return [x, y, (v[2] - xz * x - yz * y) / Lz]


def _wrapped(p, box):
    """(x, y, z) moved into the box. In a tilted cell a point within _wrap_tol of it stays where it
    is, so a point wrapped before never moves again, whatever the rounding."""
    if len(box) == 3:
        return [_wrap(v, L) for v, L in zip(p, box)]
    tol = _wrap_tol(p[0].dtype)
    sh = [jnp.where((f >= -tol) & (f <= 1.0 + tol), 0.0, -jnp.floor(f)) for f in _fractional(p, box)]
    return _shifted(p, sh, box)


def _pack(sh, K):
    """A periodic image's shift (boxes per axis, each within [-K, K]) as one code in
    [0, (2 K + 1)^3); no shift is ((2 K + 1)^3 - 1) / 2."""
    W = 2 * K + 1
    return (sh[0] + K) + W * ((sh[1] + K) + W * (sh[2] + K))


def _unpack(code, K):
    """The shift ``_pack`` packed."""
    W = 2 * K + 1
    return _rem(code, W) - K, _rem(_div(code, W), W) - K, _div(code, W * W) - K


def _unwrap(c, n, K):
    """Cell c of a side of n cells, c within K of [0, n): its cell in the box and its
    image's shift in boxes (made non-negative by whole periods first, as _div and _rem take)."""
    t = c + (K // n + 1) * n
    return _rem(t, n), _div(t, n) - (K // n + 1)


def _edge(v, KS):
    """A neighbour-row entry: the partner, and (KS, the short range over the periodic
    images) its image's shift, packed as partner * (2 KS + 1)^3 + ``_pack`` (``_ell_kernel``);
    None where the row holds the minimum image's partners."""
    if not KS:
        return v, None
    C = (2 * KS + 1) ** 3
    return _div(v, C), _unpack(_rem(v, C), KS)


def _switch(x, on, off):
    """switching_fn(x, on, off) and its derivative."""
    c = (x - on) / (off - on)
    p = 1.0 - c
    sa = jnp.where(p > 0.0, jnp.exp(-1.0 / jnp.where(p > 0.0, p, 1.0)), 0.0)
    sb = jnp.where(c > 0.0, jnp.exp(-1.0 / jnp.where(c > 0.0, c, 1.0)), 0.0)
    da = jnp.where(sa > 0.0, -sa / jnp.where(sa > 0.0, p * p, 1.0), 0.0) / (off - on)
    db = jnp.where(sb > 0.0, sb / jnp.where(sb > 0.0, c * c, 1.0), 0.0) / (off - on)
    den = sa + sb
    ok = den > 0.0
    ds = jnp.where(ok, den, 1.0)
    return jnp.where(ok, sa / ds, 0.0), jnp.where(ok, (da * sb - sa * db) / (ds * ds), 0.0)


def _far_field(r, rc, switch=True):
    """_phi_table's phi past 8 sigma, where V = erf(r/sigma)/r is 1/r: 1/r - 1/rc +
    (1 - f) (r - rc) / rc^2, and phi'; switch False where f = 1 (r below 0.45 rc)."""
    inv, fc = 1.0 / r, -1.0 / (rc * rc)
    f, df = _switch(r, 0.45 * rc, rc) if switch else (1.0, 0.0)
    return inv - 1.0 / rc - (1.0 - f) * fc * (r - rc), -inv * inv - (1.0 - f) * fc + df * fc * (r - rc)


def _cutoff(r, rc):
    """Quintic polynomial cutoff y^3 (1 + 3x + 6x^2) and its derivative -30 x^2 y^2 / rc with
    x = r / rc and y = (rc - r) / rc (Sterbenz-exact near rc, avoiding float32 cancellation and
    ensuring y > 0 even under approximate divides)."""
    x = r / rc
    y = (rc - r) / rc
    y2 = y * y
    inside = r < rc
    cut = jnp.where(inside, (y2 * y) * (1.0 + x * (3.0 + 6.0 * x)), 0.0)
    dcut = jnp.where(inside, (-30.0 * x * x * y2) / rc, 0.0)
    return cut, dcut


def _geometry(px, py, pz, jj, emask, ax, ay, az, box, rc, sh=None):
    """Unit vector, distance, cutoff and its derivative for edges a <- jj (masked lanes:
    r = 2 rc, cut = 0): the minimum image, or (sh, ``_edge``) jj's image shifted by sh boxes
    (the positions wrapped into the box: ``_pos3``)."""
    # the displacement in the positions' precision (float64 positions, float32 model:
    # no rounding from the size of the coordinates), the rest in the model's (rc's)
    d = [plgpu.load(p.at[jj], mask=emask, other=0.0) - a for p, a in ((px, ax), (py, ay), (pz, az))]
    d = _min_images(d, box) if sh is None else _shifted(d, sh, box)
    dx, dy, dz = (v.astype(rc.dtype) for v in d)
    r2 = dx * dx + dy * dy + dz * dz
    ok = emask & (r2 > 0.0)
    r = jnp.where(ok, jnp.sqrt(jnp.where(ok, r2, 1.0)), 2.0 * rc)
    inv = 1.0 / r
    ux = jnp.where(ok, dx * inv, 1.0)
    uy = jnp.where(ok, dy * inv, 0.0)
    uz = jnp.where(ok, dz * inv, 0.0)
    cut, dcut = _cutoff(r, rc)
    return ux, uy, uz, r, cut, dcut


def _floor(r, za, jj, emask, z, rmin, ZMAX):
    """The descriptor floor (as in so3lr): the distance the radial filters see, and its
    derivative. Identity above rmin(Z_a, Z_b) + width."""
    zb = plgpu.load(z.at[jj], mask=emask, other=1)
    lo = jnp.minimum(za, zb) - 1
    hi = jnp.maximum(za, zb) - 1
    d_off = plgpu.load(rmin.at[lo * ZMAX + hi], mask=emask, other=0.0) + PAIR_FLOOR_WIDTH
    t = jnp.exp(-2.0 * jnp.maximum((d_off - r) / PAIR_FLOOR_WIDTH, 0.0))
    th = (1.0 - t) / (1.0 + t)                      # tanh(u), u >= 0
    above = r >= d_off
    return (jnp.where(above, r, d_off - PAIR_FLOOR_WIDTH * th),
            jnp.where(above, 1.0, 1.0 - th * th))


def _table_coords(r, spacing, n_intervals, column=True):
    """Interval index and offset in it; the offset as a column for [BE, G] tables
    (Pallas cannot slice a value, so the 1-D form is a separate request)."""
    t = r / spacing
    i0 = jnp.minimum(jnp.maximum(jnp.floor(t), 0.0), n_intervals - 1.0)
    return i0.astype(jnp.int32), ((t - i0)[:, None] if column else t - i0)


def _rows(ref, rows, co, mask, dtype):
    return plgpu.load(ref.at[rows[:, None], co[None, :]], mask=mask[:, None], other=0.0).astype(dtype)


def _radial(tv, td, i0, u, spacing, co, emask, with_derivative=False):
    return _hermite(_rows(tv, i0, co, emask, u.dtype), _rows(tv, i0 + 1, co, emask, u.dtype),
                    _rows(td, i0, co, emask, u.dtype), _rows(td, i0 + 1, co, emask, u.dtype),
                    u, spacing, with_derivative)


def _hermite(f0, f1, d0, d1, u, spacing, with_derivative=False):
    """The cubic Hermite interpolant between nodes (f0, d0) and (f1, d1) at fraction u of the
    interval (and its derivative in r)."""
    u2 = u * u
    u3 = u2 * u
    w = ((2.0 * u3 - 3.0 * u2 + 1.0) * f0 + (3.0 * u2 - 2.0 * u3) * f1
         + spacing * ((u3 - 2.0 * u2 + u) * d0 + (u3 - u2) * d1))
    if not with_derivative:
        return w
    dw = ((6.0 * u2 - 6.0 * u) * (f0 - f1) / spacing
          + (3.0 * u2 - 4.0 * u + 1.0) * d0 + (3.0 * u2 - 2.0 * u) * d1)
    return w, dw


def _ev_diff(ev, ev_a, jj, mo, valid, emask):
    m2 = emask[:, None] & valid[None, :]
    g = plgpu.load(ev.at[jj[:, None], mo[None, :]], mask=m2, other=0.0)
    return jnp.where(m2, g - ev_a[None, :], 0.0)


def _spherical_z(diff, md, wa, ba, cdeg, ND):
    """One spherical filter's hidden pre-activation from |ev_j - ev_a|^2 per degree."""
    d2 = diff * diff
    z = jnp.zeros((diff.shape[0], wa.shape[1]), diff.dtype) + ba[...][None, :]
    for d in range(ND):
        c = jnp.sum(jnp.where(md[None, :] == d, d2, 0.0), axis=1) * cdeg[d]
        z = z + c[:, None] * wa[d, :][None, :]
    return z


def _spherical_grad(diff, gz, md, wa, cdeg, ND):
    gdiff = jnp.zeros_like(diff)
    for d in range(ND):
        gc = jnp.sum(gz * wa[d, :][None, :], axis=1) * cdeg[d]
        gdiff = gdiff + jnp.where(md[None, :] == d, 2.0 * gc[:, None] * diff, 0.0)
    return gdiff


def _silu_and_derivative(z):
    sg = jax.nn.sigmoid(z)
    return z * sg, sg * (1.0 + z * (1.0 - sg))


# spherical harmonics, degrees 1-4, as a [BE, MP] tile
_YC = dict(
    c1=math.sqrt(3.0 / (4.0 * math.pi)), a2=0.5 * math.sqrt(15.0 / math.pi),
    b2=0.25 * math.sqrt(5.0 / math.pi), c2=0.25 * math.sqrt(15.0 / math.pi),
    d0=0.25 * math.sqrt(35.0 / (2.0 * math.pi)), d1=0.5 * math.sqrt(105.0 / math.pi),
    d2=0.25 * math.sqrt(21.0 / (2.0 * math.pi)), d3=0.25 * math.sqrt(7.0 / math.pi),
    d5=0.25 * math.sqrt(105.0 / math.pi), e0=0.75 * math.sqrt(35.0 / math.pi),
    e1=0.75 * math.sqrt(35.0 / (2.0 * math.pi)), e2=0.75 * math.sqrt(5.0 / math.pi),
    e3=0.75 * math.sqrt(5.0 / (2.0 * math.pi)), e4=3.0 / 16.0 * math.sqrt(1.0 / math.pi),
    e6=0.375 * math.sqrt(5.0 / math.pi), e8=3.0 / 16.0 * math.sqrt(35.0 / math.pi))


def _ylm_components(x, y, z, k):
    return [
        k["c1"] * y, k["c1"] * z, k["c1"] * x,
        k["a2"] * x * y, k["a2"] * y * z, k["b2"] * (3.0 * z * z - 1.0), k["a2"] * x * z,
        k["c2"] * (x * x - y * y),
        k["d0"] * y * (3.0 * x * x - y * y), k["d1"] * x * y * z, k["d2"] * y * (5.0 * z * z - 1.0),
        k["d3"] * (5.0 * z ** 3 - 3.0 * z), k["d2"] * x * (5.0 * z * z - 1.0),
        k["d5"] * (x * x - y * y) * z, k["d0"] * x * (x * x - 3.0 * y * y),
        k["e0"] * x * y * (x * x - y * y), k["e1"] * y * (3.0 * x * x - y * y) * z,
        k["e2"] * x * y * (7.0 * z * z - 1.0), k["e3"] * y * (7.0 * z ** 3 - 3.0 * z),
        k["e4"] * (35.0 * z ** 4 - 30.0 * z * z + 3.0), k["e3"] * x * (7.0 * z ** 3 - 3.0 * z),
        k["e6"] * (x * x - y * y) * (7.0 * z * z - 1.0), k["e1"] * x * (x * x - 3.0 * y * y) * z,
        k["e8"] * (x * x * (x * x - 3.0 * y * y) - y * y * (3.0 * x * x - y * y)),
    ]


def _consts(dtype):
    return {k: jnp.asarray(v, dtype) for k, v in _YC.items()}


def _ycols(md, mo, YS):
    """Each column's spherical-harmonic component (its index in _ylm_components, -1 for
    padding): the columns of degree entry e start at YS[e][0] and hold its degree's
    components from YS[e][1] on. A degree listed twice (so3lr-tauri-l) reads the same ones."""
    yc = mo * 0 - 1
    for e, (start, base) in enumerate(YS):
        yc = jnp.where(md == e, mo - start + base, yc)
    return yc


def _ylm(x, y, z, yc, MP):
    t = jnp.zeros((x.shape[0], MP), x.dtype)
    for m, v in enumerate(_ylm_components(x, y, z, _consts(x.dtype))):
        t = jnp.where(yc[None, :] == m, v[:, None], t)
    return t


def _ylm_derivs(x, y, z):
    """Per-component dY_m/d(x, y, z) for the 24 real spherical harmonics of degrees 1-4 (None where 0)."""
    k = _consts(x.dtype)
    q5 = 5.0 * z * z - 1.0
    q7 = 7.0 * z * z - 1.0
    c3 = 7.0 * z * z * z - 3.0 * z
    dc3 = 21.0 * z * z - 3.0
    x2, y2, z2 = x * x, y * y, z * z
    c1 = jnp.zeros_like(x) + k["c1"]
    dx = (
        None, None, c1,
        k["a2"] * y, None, None, k["a2"] * z, 2.0 * k["c2"] * x,
        6.0 * k["d0"] * x * y, k["d1"] * y * z, None, None, k["d2"] * q5, 2.0 * k["d5"] * x * z,
        k["d0"] * (3.0 * x2 - 3.0 * y2),
        k["e0"] * (3.0 * x2 * y - y2 * y), 6.0 * k["e1"] * x * y * z, k["e2"] * y * q7, None, None,
        k["e3"] * c3, 2.0 * k["e6"] * x * q7, k["e1"] * (3.0 * x2 * z - 3.0 * y2 * z),
        k["e8"] * (4.0 * x2 * x - 12.0 * x * y2),
    )
    dy = (
        c1, None, None,
        k["a2"] * x, k["a2"] * z, None, None, -2.0 * k["c2"] * y,
        k["d0"] * (3.0 * x2 - 3.0 * y2), k["d1"] * x * z, k["d2"] * q5, None, None, -2.0 * k["d5"] * y * z,
        -6.0 * k["d0"] * x * y,
        k["e0"] * (x2 * x - 3.0 * x * y2), k["e1"] * (3.0 * x2 * z - 3.0 * y2 * z), k["e2"] * x * q7,
        k["e3"] * c3, None, None, -2.0 * k["e6"] * y * q7, -6.0 * k["e1"] * x * y * z,
        k["e8"] * (4.0 * y2 * y - 12.0 * x2 * y),
    )
    dz = (
        None, c1, None,
        None, k["a2"] * y, 6.0 * k["b2"] * z, k["a2"] * x, None,
        None, k["d1"] * x * y, 10.0 * k["d2"] * y * z, k["d3"] * (15.0 * z2 - 3.0),
        10.0 * k["d2"] * x * z, k["d5"] * (x2 - y2), None,
        None, k["e1"] * (3.0 * x2 * y - y2 * y), 14.0 * k["e2"] * x * y * z, k["e3"] * y * dc3,
        k["e4"] * (140.0 * z2 * z - 60.0 * z), k["e3"] * x * dc3, 14.0 * k["e6"] * z * (x2 - y2),
        k["e1"] * (x2 * x - 3.0 * x * y2), None,
    )
    return dx, dy, dz


def _ylm_vjp(x, y, z, g, yc):
    """sum over columns c of g[:, c] dY_yc[c]/d(x, y, z), using 3 reductions instead of 24."""
    MP = g.shape[1]

    def reduce_axis(dlist):
        t = jnp.zeros((x.shape[0], MP), x.dtype)
        for m, v in enumerate(dlist):
            if v is not None:
                t = jnp.where(yc[None, :] == m, v[:, None], t)
        return jnp.sum(g * t, axis=1)
    return tuple(reduce_axis(d) for d in _ylm_derivs(x, y, z))


def _ylm_vjp_cols(x, y, z, col):
    """sum over the 24 harmonic components m of col[m] dY_m/d(x, y, z) (col[m] per edge)."""
    def dot_axis(dlist):
        acc = jnp.zeros_like(x)
        for m, v in enumerate(dlist):
            if v is not None:
                acc = acc + col[m] * v
        return acc
    return tuple(dot_axis(d) for d in _ylm_derivs(x, y, z))


def _put_row(acc, h, part):
    return jnp.where(jnp.arange(acc.shape[0])[:, None] == h, acc + part[None, :], acc)


def _row(acc, h):
    return jnp.sum(jnp.where(jnp.arange(acc.shape[0])[:, None] == h, acc, 0.0), axis=0)


# =========================================================================== #
# neighbour table
# =========================================================================== #
def _add_fw(fw, f, d):
    """The NFW per-atom sums plus a chunk of edges' terms: their forces f and displacements d
    (three vectors each, zero past the edges), each force component, and it times its
    displacement component (the per-axis virial; a force's angular part cancels only in
    their sum, the isotropic virial)."""
    return tuple(a + jnp.sum(v) for a, v in zip(fw, (*f, *(fa * da for fa, da in zip(f, d)))))


def _each_atom(rows, N, APP, atom):
    """atom(a) for this program's atom, or its APP atoms (guarded) where N programs would pass
    HIP's 2^32 threads a launch."""
    if APP == 1:
        atom(rows[0] + _i32(pl.program_id(0)))
        return
    assert N > 0, "APP > 1 needs the number of rows N"
    for i in range(APP):
        a = rows[0] + _i32(pl.program_id(0)) * APP + i
        pl.when(a < rows[0] + N)(partial(atom, a))


def _ell_kernel(px, py, pz, order, cell_start, cell_of, geo, boxl, rows, nbr, count, *, NX, NY, NZ, K, BLE, N, APP,
                KS=0):
    """Each atom's partners within rc, from the 27 cells around it (the minimum image); KS:
    from the (2 KS + 1)^3 cells around it without wrapping, through the periodic images (a
    box under 2 rc across; the positions wrapped into the box, ``_pos3``), each partner an
    atom and its image packed in one entry (``_edge``), an atom's own images included."""
    W = 2 * KS + 1 if KS else 3

    def atom(a):
        box, rc2 = _box_of(boxl), geo[0]
        ax, ay, az = px[a], py[a], pz[a]
        c = cell_of[a]
        cx = _rem(c, NX)
        cy = _rem(_div(c, NX), NY)
        cz = _div(c, NX * NY)

        def cell(k, n):
            dz = _div(k, W * W) - W // 2
            dy = _rem(_div(k, W), W) - W // 2
            dx = _rem(k, W) - W // 2
            if KS:
                # the unwrapped cell: its cell in the box, and the image's shift, within
                # [-KS, KS] boxes per axis (the cells are at least 1 a side)
                (xc, shx), (yc, shy), (zc, shz) = (_unwrap(cv + dv, nc, KS)
                                                   for cv, dv, nc in ((cx, dx, NX), (cy, dy, NY), (cz, dz, NZ)))
                sh = (shx, shy, shz)
                code = _pack(sh, KS)
            else:
                xc, yc, zc = (_rem(cv + dv + nc, nc) for cv, dv, nc in ((cx, dx, NX), (cy, dy, NY), (cz, dz, NZ)))
            cc = (zc * NY + yc) * NX + xc
            s = cell_start[cc]
            e = cell_start[cc + 1]
            # a side of two cells (a box under 3 cutoffs, check.image_grid): the cells one
            # either way are the same cell, walked once
            twice = [d == 1 for d, nc in ((dx, NX), (dy, NY), (dz, NZ)) if nc == 2]
            if twice and not KS:
                e = jnp.where(reduce(jnp.logical_or, twice), s, e)

            def chunk(t, n):
                ks = s + t * BLE + jnp.arange(BLE)
                m = ks < e
                j = plgpu.load(order.at[ks], mask=m, other=0)
                d = [plgpu.load(p.at[j], mask=m, other=0.0) - av for p, av in ((px, ax), (py, ay), (pz, az))]
                if KS:
                    d = _shifted(d, sh, box)
                    itself = (j == a) & (code == (W ** 3 - 1) // 2)
                    v = j * W ** 3 + code
                else:
                    d = _min_images(d, box)
                    itself = j == a
                    v = j
                hit = m & (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < rc2) & ~itself
                slot = n + jnp.cumsum(hit.astype(jnp.int32)) - 1
                plgpu.store(nbr.at[a, slot], v, mask=hit & (slot < K))
                return (n + jnp.sum(hit.astype(jnp.int32))).astype(jnp.int32)
            return lax.fori_loop(0, _cdiv(e - s, BLE), chunk, n)

        count[a] = lax.fori_loop(0, W ** 3, cell, jnp.int32(0))

    _each_atom(rows, N, APP, atom)


# =========================================================================== #
# attention forward: x_out = x_in + messages, ev_out = ev_in + messages
# =========================================================================== #
def _att_fwd_kernel(q1, k1, v1, q2, k2, ev, px, py, pz, nbr, cnt, z, rmin,
                    t1v, t1d, t2v, t2d, wa1, ba1, wb1, bb1, wa2, ba2, wb2, bb2, mdeg, cdeg, scal,
                    x_in, ev_in, boxl, rows, x_out, ev_out, *, G, ND, MP, ZMAX, YS, CH=0, BE=BE, H0=0, NH=4, N,
                    APP, KS=0, FAST_MM=False):
    # CH 0: both channels; 1: heads only (x_out); 2: degrees only (ev_out). The outputs
    # alias the inputs, so a channel not run leaves its output as it was.
    def atom(a):
        n_a = jnp.minimum(cnt[a], nbr.shape[1])         # an overflowed row holds K entries
        inv_nc, spacing, n_int, rc = scal[0], scal[1], scal[2], scal[3]
        box = _box_of(boxl)
        ax, ay, az = px[a], py[a], pz[a]
        dt = rc.dtype
        mo = jnp.arange(MP)
        md = mdeg[...]
        valid = md >= 0
        ev_a = plgpu.load(ev.at[a, mo], mask=valid, other=0.0)
        za = z[a]
        yc = _ycols(md, mo, YS)

        def chunk(c, carry):
            acc, dev_a = carry
            oe = c * BE + jnp.arange(BE)
            emask = oe < n_a
            jj, sh = _edge(plgpu.load(nbr.at[a, oe], mask=emask, other=0), KS)
            ux, uy, uz, r, ce, _ = _geometry(px, py, pz, jj, emask, ax, ay, az, box, rc, sh)
            rt = _floor(r, za, jj, emask, z, rmin, ZMAX)[0]
            nz = ce != 0.0
            i0, u = _table_coords(rt, spacing, n_int)
            diff = _ev_diff(ev, ev_a, jj, mo, valid, emask)

            def head(j, acc):
                h = H0 + j
                co = h * G + jnp.arange(G)
                cp = j * G + jnp.arange(G)
                w = (_filter_mm(hz, wb1, h * G, G, fast_mm=FAST_MM) + bb1[pl.ds(h * G, G)][None, :]
                     + _radial(t1v, t1d, i0, u, spacing, co, emask))
                s = jnp.sum(q1[a, pl.ds(j * G, G)].astype(dt)[None, :] * w * _rows(k1, jj, cp, emask, dt), axis=1)
                al = jnp.where(nz, ce * s * inv_nc, 0.0)
                return _put_row(acc, j, jnp.sum(al[:, None] * _rows(v1, jj, cp, emask, dt), axis=0))
            if CH != 2:
                hz = jax.nn.silu(_spherical_z(diff, md, wa1, ba1, cdeg, ND))
                acc = lax.fori_loop(0, NH, head, acc)
            if CH == 1:
                return acc, dev_a

            def degree(j, a_m):
                d = H0 + j
                co = d * G + jnp.arange(G)
                cp = j * G + jnp.arange(G)
                w = (_filter_mm(hz, wb2, d * G, G, fast_mm=FAST_MM) + bb2[pl.ds(d * G, G)][None, :]
                     + _radial(t2v, t2d, i0, u, spacing, co, emask))
                s = jnp.sum(q2[a, pl.ds(j * G, G)].astype(dt)[None, :] * w * _rows(k2, jj, cp, emask, dt), axis=1)
                return a_m + jnp.where(md[None, :] == d, jnp.where(nz, ce * s * inv_nc, 0.0)[:, None], 0.0)
            hz = jax.nn.silu(_spherical_z(diff, md, wa2, ba2, cdeg, ND))
            a_m = lax.fori_loop(0, NH, degree, jnp.zeros((BE, MP), dt))
            return acc, dev_a + jnp.sum(a_m * _ylm(ux, uy, uz, yc, MP), axis=0)

        acc, dev_a = lax.fori_loop(0, _cdiv(n_a, BE), chunk,
                                   (jnp.zeros((NH, G), dt), jnp.zeros((MP,), dt)))
        if CH != 2:
            for j in range(NH):
                h = H0 + j
                x_out[a, pl.ds(h * G, G)] = x_in[a, pl.ds(h * G, G)] + _row(acc, j)
        if CH != 1:
            plgpu.store(ev_out.at[a, mo], plgpu.load(ev_in.at[a, mo], mask=valid, other=0.0) + dev_a,
                        mask=valid)

    _each_atom(rows, N, APP, atom)


# =========================================================================== #
# attention backward (one tile of atoms): projection gradients for the tile, dE/dev and
# forces added into the graph-wide arrays. Both ends of every edge.
# =========================================================================== #
def _att_bwd_heads_kernel(q1, k1, v1, ev, px, py, pz, nbr, cnt, z, rmin, tv, td, wa, ba, wb, bb,
                          mdeg, cdeg, gdx, scal, a0, gev_in, fw_in, boxl, gq, gk, gv, gev, fw_o, *, G, ND, MP,
                          ZMAX, BE=BE, H0=0, NH=4, KS=0, FAST_MM=False):
    t = _i32(pl.program_id(0))
    a = a0[0] + t

    @pl.when(a >= a0[1])                          # the last tile overlaps: new atoms only
    def _():
        n_a = jnp.minimum(cnt[a], nbr.shape[1])
        inv_nc, spacing, n_int, rc = scal[0], scal[1], scal[2], scal[3]
        box = _box_of(boxl)
        ax, ay, az = px[a], py[a], pz[a]
        dt = rc.dtype
        mo = jnp.arange(MP)
        md = mdeg[...]
        valid = md >= 0
        ev_a = plgpu.load(ev.at[a, mo], mask=valid, other=0.0)
        za = z[a]

        def chunk(c, carry):
            agq, agk, agv, gev_a, fw = carry
            oe = c * BE + jnp.arange(BE)
            emask = oe < n_a
            jj, sh = _edge(plgpu.load(nbr.at[a, oe], mask=emask, other=0), KS)
            ux, uy, uz, r, ce, dce = _geometry(px, py, pz, jj, emask, ax, ay, az, box, rc, sh)
            rt, drt = _floor(r, za, jj, emask, z, rmin, ZMAX)
            nz = ce != 0.0
            i0, u = _table_coords(rt, spacing, n_int)
            diff = _ev_diff(ev, ev_a, jj, mo, valid, emask)
            hz, dz = _silu_and_derivative(_spherical_z(diff, md, wa, ba, cdeg, ND))

            def head(j, c2):
                h = H0 + j
                agq, agk, agv, gz, gc, grr = c2
                co = h * G + jnp.arange(G)
                cp = j * G + jnp.arange(G)
                wr, dwr = _radial(tv, td, i0, u, spacing, co, emask, True)
                w = _filter_mm(hz, wb, h * G, G, x3=True, fast_mm=FAST_MM) + bb[pl.ds(h * G, G)][None, :] + wr
                qa = q1[a, pl.ds(j * G, G)].astype(dt)[None, :]
                ka = k1[a, pl.ds(j * G, G)].astype(dt)[None, :]
                va = v1[a, pl.ds(j * G, G)].astype(dt)[None, :]
                qb = _rows(q1, jj, cp, emask, dt)
                kb = _rows(k1, jj, cp, emask, dt)
                gxb = _rows(gdx, jj, co, emask, dt)
                s = jnp.sum(qa * w * kb, axis=1)
                sr = jnp.sum(qb * w * ka, axis=1)
                ga = jnp.sum(gdx[a, pl.ds(h * G, G)][None, :] * _rows(v1, jj, cp, emask, dt), axis=1)
                gar = jnp.sum(gxb * va, axis=1)
                gs = jnp.where(nz, ga * ce * inv_nc, 0.0)[:, None]
                gsr = jnp.where(nz, gar * ce * inv_nc, 0.0)[:, None]
                alr = jnp.where(nz, ce * sr * inv_nc, 0.0)[:, None]
                agq = _put_row(agq, j, jnp.sum(gs * w * kb, axis=0))
                agk = _put_row(agk, j, jnp.sum(gsr * w * qb, axis=0))
                agv = _put_row(agv, j, jnp.sum(alr * gxb, axis=0))
                gw = gs * qa * kb + gsr * qb * ka
                gc = gc + jnp.where(emask, (ga * s + gar * sr) * inv_nc, 0.0)
                grr = grr + jnp.sum(gw * dwr, axis=1)
                gz = gz + _filter_mm_t(gw, wb, h * G, G, fast_mm=FAST_MM)
                return agq, agk, agv, gz, gc, grr
            z0 = jnp.zeros((BE,), dt)
            agq, agk, agv, gz, gc, grr = lax.fori_loop(
                0, NH, head, (agq, agk, agv, jnp.zeros((BE, wa.shape[1]), dt), z0, z0))
            gev_a = gev_a - jnp.sum(_spherical_grad(diff, gz * dz, md, wa, cdeg, ND), axis=0)
            fr = jnp.where(emask, grr * drt + gc * dce, 0.0)
            return agq, agk, agv, gev_a, _add_fw(fw, (fr * ux, fr * uy, fr * uz), (r * ux, r * uy, r * uz))

        zr = jnp.zeros((NH, G), dt)
        s0 = jnp.zeros((), dt)
        agq, agk, agv, gev_a, fw = lax.fori_loop(
            0, _cdiv(n_a, BE), chunk, (zr, zr, zr, jnp.zeros((MP,), dt), (s0,) * NFW))
        for j in range(NH):
            gq[t, pl.ds(j * G, G)] = _row(agq, j)
            gk[t, pl.ds(j * G, G)] = _row(agk, j)
            gv[t, pl.ds(j * G, G)] = _row(agv, j)
        plgpu.store(gev.at[a, mo], plgpu.load(gev_in.at[a, mo], mask=valid, other=0.0) + gev_a,
                    mask=valid)
        for o, i, v in zip(fw_o, fw_in, fw):
            o[a] = i[a] + v


def _att_bwd_degrees_kernel(q2, k2, ev, px, py, pz, nbr, cnt, z, rmin, tv, td, wa, ba, wb, bb,
                            mdeg, cdeg, par, gdev, scal, a0, gev_in, fw_in, boxl, gq, gk, gev, fw_o, *, G, ND,
                            MP, ZMAX, YS, BE=BE, H0=0, NH=4, KS=0, FAST_MM=False):
    t = _i32(pl.program_id(0))
    a = a0[0] + t

    @pl.when(a >= a0[1])
    def _():
        n_a = jnp.minimum(cnt[a], nbr.shape[1])
        inv_nc, spacing, n_int, rc = scal[0], scal[1], scal[2], scal[3]
        box = _box_of(boxl)
        ax, ay, az = px[a], py[a], pz[a]
        dt = rc.dtype
        mo = jnp.arange(MP)
        md = mdeg[...]
        valid = md >= 0
        ev_a = plgpu.load(ev.at[a, mo], mask=valid, other=0.0)
        gdev_a = plgpu.load(gdev.at[a, mo], mask=valid, other=0.0)[None, :]
        par_m = plgpu.load(par.at[jnp.maximum(md, 0)], mask=valid, other=0.0)[None, :]
        za = z[a]
        yc = _ycols(md, mo, YS)

        def chunk(c, carry):
            agq, agk, gev_a, fw = carry
            oe = c * BE + jnp.arange(BE)
            emask = oe < n_a
            jj, sh = _edge(plgpu.load(nbr.at[a, oe], mask=emask, other=0), KS)
            ux, uy, uz, r, ce, dce = _geometry(px, py, pz, jj, emask, ax, ay, az, box, rc, sh)
            rt, drt = _floor(r, za, jj, emask, z, rmin, ZMAX)
            nz = ce != 0.0
            i0, u = _table_coords(rt, spacing, n_int)
            diff = _ev_diff(ev, ev_a, jj, mo, valid, emask)
            hz, dz = _silu_and_derivative(_spherical_z(diff, md, wa, ba, cdeg, ND))
            m2 = emask[:, None] & valid[None, :]
            y = _ylm(ux, uy, uz, yc, MP)
            gdev_b_par = plgpu.load(gdev.at[jj[:, None], mo[None, :]], mask=m2, other=0.0) * par_m
            gy = gdev_a * y
            gyr = gdev_b_par * y
            c_sc = jnp.where(nz, ce * inv_nc, 0.0)

            def degree(j, c2):
                d = H0 + j
                agq, agk, gz, ag, gc, grr = c2
                co = d * G + jnp.arange(G)
                cp = j * G + jnp.arange(G)
                wr, dwr = _radial(tv, td, i0, u, spacing, co, emask, True)
                w = _filter_mm(hz, wb, d * G, G, x3=True, fast_mm=FAST_MM) + bb[pl.ds(d * G, G)][None, :] + wr
                qa = q2[a, pl.ds(j * G, G)].astype(dt)[None, :]
                ka = k2[a, pl.ds(j * G, G)].astype(dt)[None, :]
                qb = _rows(q2, jj, cp, emask, dt)
                kb = _rows(k2, jj, cp, emask, dt)
                s = jnp.sum(qa * w * kb, axis=1)
                sr = jnp.sum(qb * w * ka, axis=1)
                on_d = md[None, :] == d
                ag = ag + jnp.where(on_d, (c_sc * s)[:, None] * gdev_a + (c_sc * sr)[:, None] * gdev_b_par, 0.0)
                ga = jnp.sum(jnp.where(on_d, gy, 0.0), axis=1)
                gar = jnp.sum(jnp.where(on_d, gyr, 0.0), axis=1)
                gs = (ga * c_sc)[:, None]
                gsr = (gar * c_sc)[:, None]
                agq = _put_row(agq, j, jnp.sum(gs * w * kb, axis=0))
                agk = _put_row(agk, j, jnp.sum(gsr * w * qb, axis=0))
                gw = gs * qa * kb + gsr * qb * ka
                gc = gc + jnp.where(emask, (ga * s + gar * sr) * inv_nc, 0.0)
                grr = grr + jnp.sum(gw * dwr, axis=1)
                gz = gz + _filter_mm_t(gw, wb, d * G, G, fast_mm=FAST_MM)
                return agq, agk, gz, ag, gc, grr
            z0 = jnp.zeros((BE,), dt)
            zt = jnp.zeros((BE, MP), dt)
            agq, agk, gz, ag, gc, grr = lax.fori_loop(
                0, NH, degree, (agq, agk, jnp.zeros((BE, wa.shape[1]), dt), zt, z0, z0))
            gev_a = gev_a - jnp.sum(_spherical_grad(diff, gz * dz, md, wa, cdeg, ND), axis=0)
            gx, gy_, gz_ = _ylm_vjp(ux, uy, uz, jnp.where(m2, ag, 0.0), yc)
            inv_r = jnp.where(emask, 1.0 / r, 0.0)
            proj = gx * ux + gy_ * uy + gz_ * uz
            fr = jnp.where(emask, grr * drt + gc * dce, 0.0)
            # the edge's force, radial and angular (across the edge): zero past the edges
            ex = fr * ux + (gx - proj * ux) * inv_r
            ey = fr * uy + (gy_ - proj * uy) * inv_r
            ez = fr * uz + (gz_ - proj * uz) * inv_r
            return agq, agk, gev_a, _add_fw(fw, (ex, ey, ez), (r * ux, r * uy, r * uz))

        zr = jnp.zeros((NH, G), dt)
        s0 = jnp.zeros((), dt)
        agq, agk, gev_a, fw = lax.fori_loop(
            0, _cdiv(n_a, BE), chunk, (zr, zr, jnp.zeros((MP,), dt), (s0,) * NFW))
        for j in range(NH):
            gq[t, pl.ds(j * G, G)] = _row(agq, j)
            gk[t, pl.ds(j * G, G)] = _row(agk, j)
        plgpu.store(gev.at[a, mo], plgpu.load(gev_in.at[a, mo], mask=valid, other=0.0) + gev_a,
                    mask=valid)
        for o, i, v in zip(fw_o, fw_in, fw):
            o[a] = i[a] + v


# =========================================================================== #
# short-range pairs: the repulsion (per-atom energy, forces)
# =========================================================================== #
def _sr_kernel(px, py, pz, z, nbr, cnt, rep_a, rep_b, scal, fw_in, boxl, rows, energy, fw_o, *, ZMAX, NK, NKP,
               N, APP, KS=0):
    """Per-atom repulsion energy (half of each pair) and its forces: NLH, or the legacy
    so3lr's ZBL, both a screening sum_k A_k exp(-B_k r) tabulated per element pair."""
    def atom(a):
        n_a = jnp.minimum(cnt[a], nbr.shape[1])         # an overflowed row holds K entries
        ke, rc = scal[0], scal[3]
        box = _box_of(boxl)
        ax, ay, az = px[a], py[a], pz[a]
        dt = rc.dtype
        za = z[a]
        kk = jnp.arange(NKP)

        def chunk(c, carry):
            e_a, fw = carry
            oe = c * BE + jnp.arange(BE)
            emask = oe < n_a
            jj, sh = _edge(plgpu.load(nbr.at[a, oe], mask=emask, other=0), KS)
            ux, uy, uz, r, ce, dce = _geometry(px, py, pz, jj, emask, ax, ay, az, box, rc, sh)
            zb = plgpu.load(z.at[jj], mask=emask, other=1)
            lo = jnp.minimum(za, zb) - 1
            hi = jnp.maximum(za, zb) - 1
            tab = (lo * ZMAX + hi)[:, None] * NK + kk[None, :]
            tm = emask[:, None] & (kk < NK)[None, :]
            ca = plgpu.load(rep_a.at[tab], mask=tm, other=0.0)
            cb = plgpu.load(rep_b.at[tab], mask=tm, other=0.0)
            ex = ca * jnp.exp(-cb * r[:, None])
            yv = jnp.sum(ex, axis=1)
            dyv = -jnp.sum(cb * ex, axis=1)
            w, dw = _switch(r, 0.0, 1.5)
            x = ke * (za * zb).astype(dt) / r
            e_pair = w * ce * x * yv
            de = dw * ce * x * yv + w * dce * x * yv - w * ce * x / r * yv + w * ce * x * dyv
            e_a = e_a + 0.5 * jnp.sum(jnp.where(emask, e_pair, 0.0))
            fr = jnp.where(emask, de, 0.0)
            return e_a, _add_fw(fw, (fr * ux, fr * uy, fr * uz), (r * ux, r * uy, r * uz))

        s0 = jnp.zeros((), dt)
        e_a, fw = lax.fori_loop(0, _cdiv(n_a, BE), chunk, (s0, (s0,) * NFW))
        energy[a] = e_a
        for o, i, v in zip(fw_o, fw_in, fw):
            o[a] = i[a] + v

    _each_atom(rows, N, APP, atom)


# =========================================================================== #
# long range: electrostatics (tabulated phi) and dispersion, streamed from the grid
# =========================================================================== #
def _lr_kernel(px, py, pz, z, q, a0r, c6r, alphas, c6tab, order, cell_start, cell_of,
               phi_v, phi_d, lrs, e_in, fw_in, scratch_in, boxl, c6lr_v, c6lr_d, rows, image_in, energy, gq, ga0,
               gc6, fw_o, scratch, most, image,
               *, N, NX, NY, NZ, KC, MAXH, ELEC, DISP, DPME, FAR, EL_SWITCH, DISP_SWITCH, IMG=False):
    """IMG: a box under 2 x the reach across (check.image_grid). The walk goes kc cells each
    way without wrapping, through the periodic images (a side of fewer than 2 kc + 1 cells
    is walked more than once, each time as another image), and each partner within the
    reach is an atom and its image, image[pid, slot] (``_pack``), the displacement formed
    from the wrapped positions (``_pos3``) plus the shift; an atom's own images included."""
    pid = _i32(pl.program_id(0))
    nprog = _i32(pl.num_programs(0))
    # [rc, phi spacing, phi intervals, ke, damping start, gamma_scale, fs^(-4/21), hartree,
    #  bohr, reach (partners are within it), the tables' end]; the box comes in boxl. FAR:
    # phi past the tables' end in closed form; EL_SWITCH, DISP_SWITCH: a partner may be
    # where the electrostatic or dispersion switching function is below 1
    rc, phs, phn, ke = lrs[0], lrs[1], lrs[2], lrs[3]
    dstart, gsc, fs = lrs[4], lrs[5], lrs[6]
    box = _box_of(boxl)
    Lx, Ly, Lz = box[:3]
    hartree, bohr = lrs[7], lrs[8]
    reach2 = lrs[9] * lrs[9]
    rtab = lrs[10]
    dt = rc.dtype
    sxd, syd, szd = Lx / NX, Ly / NY, Lz / NZ                   # positions' dtype
    sx, sy, sz = sxd.astype(dt), syd.astype(dt), szd.astype(dt)
    tilted = len(box) == 6
    if tilted:
        # a cell's tilts; how far its corners reach past its sides, below and above, along x and y;
        # a margin for atoms wrapped to within _wrap_tol and for the rounding of the bounds
        hxyd, hxzd, hyzd = box[3] / NY, box[4] / NZ, box[5] / NZ
        hxy, hxz, hyz = hxyd.astype(dt), hxzd.astype(dt), hyzd.astype(dt)
        xdn, xup = jnp.minimum(hxy, 0.0) + jnp.minimum(hxz, 0.0), jnp.maximum(hxy, 0.0) + jnp.maximum(hxz, 0.0)
        ydn, yup = jnp.minimum(hyz, 0.0), jnp.maximum(hyz, 0.0)
        pad = (1e-3 + 2.0 * _wrap_tol(px.dtype) * (Lx + Ly + Lz)).astype(dt)
    b0, b1, b2, b3 = (jnp.asarray(v, dt) for v in (-0.00433008, 0.24428889, 0.04125273, -0.00078893))
    p0 = jnp.asarray(5.08, dt)
    # IMG: the shifts are within [-IB, IB] boxes per axis (_pack)
    IB = KC + 1
    I0 = _pack((0, 0, 0), IB)                                   # no shift: the atom itself

    def atom(it, most_seen):
        # N rows from rows[0] on (a device's own rows)
        a = rows[0] + _i32(pid + it * nprog)
        ax, ay, az = px[a], py[a], pz[a]
        c = cell_of[a]
        cx = _rem(c, NX)
        cy = _rem(_div(c, NX), NY)
        cz = _div(c, NX * NY)
        if tilted:                                  # the atom from its cell's corner
            wx, wy, wz = _wrapped((ax, ay, az), box)
            cxd, cyd, czd = cx.astype(ax.dtype), cy.astype(ax.dtype), cz.astype(ax.dtype)
            ox = (wx - cxd * sxd - cyd * hxyd - czd * hxzd).astype(dt)
            oy = (wy - cyd * syd - czd * hyzd).astype(dt)
            oz = (wz - czd * szd).astype(dt)
        else:
            ox = jnp.clip(_wrap(ax, Lx) - cx.astype(ax.dtype) * sxd, 0.0, sxd).astype(dt)
            oy = jnp.clip(_wrap(ay, Ly) - cy.astype(ay.dtype) * syd, 0.0, syd).astype(dt)
            oz = jnp.clip(_wrap(az, Lz) - cz.astype(az.dtype) * szd, 0.0, szd).astype(dt)

        def image_d(j, m, sh):
            """IMG: the displacement to atom j's image shifted by sh (boxes per axis; the
            positions wrapped into the box, _pos3)."""
            p = _shifted([plgpu.load(p_.at[j], mask=m, other=0.0) for p_ in (px, py, pz)], sh, box)
            return tuple((p_ - a_).astype(dt) for p_, a_ in zip(p, (ax, ay, az)))

        def nearest(j, m):
            """The displacement to atom j's minimum image."""
            d = [plgpu.load(p_.at[j], mask=m, other=0.0) - a_ for p_, a_ in ((px, ax), (py, ay), (pz, az))]
            return tuple(v.astype(dt) for v in _min_images(d, box))

        # the first and last cell along x of the row (dyc, dzc) that the reach may touch, and the
        # squared distance to the row
        def straight_row(dzc, dyc):
            gz_ = jnp.where(dzc > 0, dzc.astype(dt) * sz - oz,
                            jnp.where(dzc < 0, oz + (-dzc - 1).astype(dt) * sz, 0.0))
            gy_ = jnp.where(dyc > 0, dyc.astype(dt) * sy - oy,
                            jnp.where(dyc < 0, oy + (-dyc - 1).astype(dt) * sy, 0.0))
            g2 = gy_ * gy_ + gz_ * gz_
            xr = jnp.sqrt(jnp.maximum(reach2 - g2, 0.0))
            lo = jnp.maximum(cx + jnp.floor((ox - xr) / sx).astype(jnp.int32), cx - KC)
            hi = jnp.minimum(cx + jnp.floor((ox + xr) / sx).astype(jnp.int32), cx + KC)
            return lo, hi, g2

        def tilted_row(dzc, dyc):
            """The row's cells lie within z0 .. z0 + sz and y0 + ydn .. y0 + sy + yup, and its cell k
            along x within x0 + k sx + xdn .. x0 + (k + 1) sx + xup."""
            dzc, dyc = dzc.astype(dt), dyc.astype(dt)
            z0, y0, x0 = dzc * sz, dyc * sy + dzc * hyz, dyc * hxy + dzc * hxz
            gz_ = jnp.maximum(jnp.maximum(z0 - oz, oz - z0 - sz) - pad, 0.0)
            gy_ = jnp.maximum(jnp.maximum(y0 + ydn - oy, oy - y0 - sy - yup) - pad, 0.0)
            g2 = gy_ * gy_ + gz_ * gz_
            xr = jnp.sqrt(jnp.maximum(reach2 - g2, 0.0)) + pad
            lo = jnp.maximum(cx + jnp.floor((ox - x0 - xup - xr) / sx).astype(jnp.int32), cx - KC)
            hi = jnp.minimum(cx + jnp.floor((ox - x0 - xdn + xr) / sx).astype(jnp.int32), cx + KC)
            return lo, hi, g2

        # ---- pass 1: partners within the cutoff into this program's scratch row ----
        def row_fn(k, nh):
            dzc = _div(k, 2 * KC + 1) - KC
            dyc = _rem(k, 2 * KC + 1) - KC
            lo, hi, g2 = (tilted_row if tilted else straight_row)(dzc, dyc)
            hi = jnp.where(g2 < reach2, hi, lo - 1)
            if IMG:
                # cells unwrapped: the cell and its image's shift
                zc, shz = _unwrap(cz + dzc, NZ, KC)
                yc, shy = _unwrap(cy + dyc, NY, KC)
                row = (zc * NY + yc) * NX
                p_lo = _unwrap(lo, NX, KC)[1]                        # the period of cell lo

                def image_part(part, nh):
                    # the columns lo..hi within period p_lo + part: cells c0..c1, shift p_lo + part
                    shx = p_lo + part
                    base = shx * NX
                    c0 = jnp.maximum(lo, base) - base
                    c1 = jnp.minimum(hi, base + NX - 1) - base
                    c1 = jnp.where(hi >= lo, c1, c0 - 1)
                    s = cell_start[row + c0]
                    e = jnp.where(c1 >= c0, cell_start[row + jnp.maximum(c1, c0 - 1) + 1], s)
                    code = _pack((shx, shy, shz), IB)

                    def chunk(tc, nh):
                        ks = s + tc * BL + jnp.arange(BL)
                        m = ks < e
                        j = plgpu.load(order.at[ks], mask=m, other=0)
                        dx, dy, dz = image_d(j, m, (shx, shy, shz))
                        r2 = dx * dx + dy * dy + dz * dz
                        hit = m & (r2 < reach2) & ((j != a) | (code != I0)) & (r2 > 0.0)
                        slot = nh + jnp.cumsum(hit.astype(jnp.int32)) - 1
                        plgpu.store(scratch.at[pid, slot], j, mask=hit & (slot < MAXH))
                        plgpu.store(image.at[pid, slot], j * 0 + code, mask=hit & (slot < MAXH))
                        return (nh + jnp.sum(hit.astype(jnp.int32))).astype(jnp.int32)
                    return lax.fori_loop(0, _cdiv(e - s, BL), chunk, nh)
                # lo..hi spans at most 2 KC + 1 cells: this many periods of NX
                return lax.fori_loop(0, (2 * KC + NX) // NX + 1, image_part, nh)
            zc = _rem(cz + dzc + NZ, NZ)
            yc = _rem(cy + dyc + NY, NY)
            row = (zc * NY + yc) * NX

            def part_fn(part, nh):
                # branches as traced ints: where(c, 0, 1) with two literals is rewritten
                # into boolean arithmetic that Pallas-Triton lowers as an i1 - i32 subtract
                zero = lo * 0
                # (a tilted cell's range may lie past the row's cells: capped, not to read past cell_start)
                c0 = jnp.where(part == 0, jnp.minimum(jnp.maximum(lo, zero), zero + NX),
                               jnp.where(lo < 0, lo + NX, jnp.where(hi >= NX, zero, zero + 1)))
                c1 = jnp.where(part == 0, jnp.minimum(hi, zero + NX - 1),
                               jnp.where(lo < 0, zero + NX - 1, jnp.where(hi >= NX, hi - NX, zero)))
                c1 = jnp.where(hi >= lo, c1, c0 - 1)
                s = cell_start[row + c0]
                e = jnp.where(c1 >= c0, cell_start[row + jnp.maximum(c1, c0 - 1) + 1], s)

                def chunk(tc, nh):
                    ks = s + tc * BL + jnp.arange(BL)
                    m = ks < e
                    j = plgpu.load(order.at[ks], mask=m, other=0)
                    dx, dy, dz = nearest(j, m)
                    r2 = dx * dx + dy * dy + dz * dz
                    hit = m & (r2 < reach2) & (j != a) & (r2 > 0.0)
                    slot = nh + jnp.cumsum(hit.astype(jnp.int32)) - 1
                    plgpu.store(scratch.at[pid, slot], j, mask=hit & (slot < MAXH))
                    return (nh + jnp.sum(hit.astype(jnp.int32))).astype(jnp.int32)
                return lax.fori_loop(0, _cdiv(e - s, BL), chunk, nh)
            return lax.fori_loop(0, 2, part_fn, nh)
        nh = lax.fori_loop(0, (2 * KC + 1) * (2 * KC + 1), row_fn, jnp.int32(0))
        plgpu.debug_barrier()

        # ---- pass 2: the pair terms on the partners only ----
        za = z[a] - 1
        qa = q[a]
        al_ta = alphas[za]
        c6_ta = c6tab[za]
        al_a = al_ta * a0r[a]
        c6_a = c6_ta * c6r[a]
        n_use = jnp.minimum(nh, MAXH)

        def pairs(tc, acc):
            e_a, gq_a, gal_a, gc6_a, fw = acc
            hidx = tc * BL + jnp.arange(BL)
            hit = hidx < n_use
            j = plgpu.load(scratch.at[pid, hidx], mask=hit, other=0)
            if IMG:
                code = plgpu.load(image.at[pid, hidx], mask=hit, other=I0)
                dx, dy, dz = image_d(j, hit, _unpack(code, IB))
            else:
                dx, dy, dz = nearest(j, hit)
            r = jnp.sqrt(jnp.where(hit, dx * dx + dy * dy + dz * dz, reach2 * 0.25))
            de = jnp.zeros_like(r)
            ti, tu = _table_coords(jnp.minimum(r, rtab) if FAR else r, phs, phn, column=False)

            def hermite(tv, td):
                """A cubic Hermite table of r (values, d/dr) at r, and its d/dr."""
                f0 = plgpu.load(tv.at[ti], mask=hit, other=0.0)
                f1 = plgpu.load(tv.at[ti + 1], mask=hit, other=0.0)
                d0 = plgpu.load(td.at[ti], mask=hit, other=0.0)
                d1 = plgpu.load(td.at[ti + 1], mask=hit, other=0.0)
                u2 = tu * tu
                u3 = u2 * tu
                return (((2.0 * u3 - 3.0 * u2 + 1.0) * f0 + (3.0 * u2 - 2.0 * u3) * f1
                         + phs * ((u3 - 2.0 * u2 + tu) * d0 + (u3 - u2) * d1)),
                        ((6.0 * u2 - 6.0 * tu) * (f0 - f1) / phs
                         + (3.0 * u2 - 4.0 * tu + 1.0) * d0 + (3.0 * u2 - 2.0 * tu) * d1))
            if ELEC:
                qb = plgpu.load(q.at[j], mask=hit, other=0.0)
                phi, dphi = hermite(phi_v, phi_d)
                if FAR:
                    far_phi, far_dphi = _far_field(r, rc, EL_SWITCH)
                    phi = jnp.where(r > rtab, far_phi, phi)
                    dphi = jnp.where(r > rtab, far_dphi, dphi)
                kq = ke * qb
                e_a = e_a + 0.5 * jnp.sum(jnp.where(hit, kq * qa * phi, 0.0))
                gq_a = gq_a + jnp.sum(jnp.where(hit, kq * phi, 0.0))
                de = de + kq * qa * dphi
            if DISP:
                zb = plgpu.load(z.at[j], mask=hit, other=1) - 1
                al_b = (plgpu.load(alphas.at[zb], mask=hit, other=1.0)
                        * plgpu.load(a0r.at[j], mask=hit, other=1.0))
                c6_b = (plgpu.load(c6tab.at[zb], mask=hit, other=1.0)
                        * plgpu.load(c6r.at[j], mask=hit, other=1.0))
                den = al_a * al_a * c6_b + al_b * al_b * c6_a
                c6p = 2.0 * c6_a * c6_b * al_a * al_b / den
                dc6_dal = (2.0 * c6_a * c6_b * al_b - c6p * 2.0 * al_a * c6_b) / den
                dc6_dc6 = (2.0 * c6_b * al_a * al_b - c6p * al_b * al_b) / den
                alp = 0.5 * (al_a + al_b)
                a17 = jnp.exp(jnp.log(alp) / 7.0)
                rv = fs * a17
                sg = ((b3 * rv + b2) * rv + b1) * rv + b0
                gam = 0.5 / (sg * sg)
                dgam = -(3.0 * b3 * rv * rv + 2.0 * b2 * rv + b1) * rv / (7.0 * alp) / (sg * sg * sg)
                p = gsc * p0 * a17
                dp = p / (7.0 * alp)
                R = r / bohr
                R2 = R * R
                R6 = R2 * R2 * R2
                p2 = p * p
                p6 = p2 * p2 * p2
                i6 = 1.0 / (R6 + p6)
                i8 = 1.0 / (R6 * R2 + p6 * p2)
                i10 = 1.0 / (R6 * R2 * R2 + p6 * p2 * p2)
                ig = 1.0 / gam
                c8 = 5.0 * ig * c6p
                c10 = 245.0 / 8.0 * ig * ig * c6p
                v = -c6p * i6 - c8 * i8 - c10 * i10
                dvr = (6.0 * R2 * R2 * R * c6p * i6 * i6 + 8.0 * R6 * R * c8 * i8 * i8
                       + 10.0 * R6 * R2 * R * c10 * i10 * i10) / bohr
                dv_c6 = -i6 - 5.0 * ig * i8 - 245.0 / 8.0 * ig * ig * i10
                dv_gam = 5.0 * c6p * ig * ig * i8 + 2.0 * 245.0 / 8.0 * c6p * ig * ig * ig * i10
                dv_p = (6.0 * p2 * p2 * p * c6p * i6 * i6 + 8.0 * p6 * p * c8 * i8 * i8
                        + 10.0 * p6 * p2 * p * c10 * i10 * i10)
                w, dw = _switch(r, dstart, rc) if DISP_SWITCH else (1.0, 0.0)
                hw = hartree * w
                g6 = hw * dv_c6 * dc6_dc6
                if DPME:
                    # with dispersion PME the mesh adds sqrt(C6_a C6_b) lr(R) for every
                    # pair, so the real-space part is the residual (so3lr's split);
                    # lr is a table of r like phi
                    c6g = jnp.sqrt(jnp.maximum(c6_a * c6_b, 0.0))
                    lr6, dlr6 = hermite(c6lr_v, c6lr_d)
                    v = v + c6g * lr6
                    dvr = dvr + c6g * dlr6
                    g6 = g6 + jnp.where(c6_a > 0.0, hw * lr6 * c6g / jnp.where(c6_a > 0.0, 2.0 * c6_a, 1.0), 0.0)
                e_a = e_a + 0.5 * jnp.sum(jnp.where(hit, hw * v, 0.0))
                gal_a = gal_a + jnp.sum(jnp.where(hit, hw * (dv_c6 * dc6_dal + 0.5 * (dv_gam * dgam + dv_p * dp)), 0.0))
                gc6_a = gc6_a + jnp.sum(jnp.where(hit, g6, 0.0))
                de = de + hartree * (w * dvr + dw * v)
            fr = jnp.where(hit, de / r, 0.0)
            return e_a, gq_a, gal_a, gc6_a, _add_fw(fw, (fr * dx, fr * dy, fr * dz), (dx, dy, dz))
        s0 = jnp.zeros((), dt)
        e_a, gq_a, gal_a, gc6_a, fw = lax.fori_loop(
            0, _cdiv(n_use, BL), pairs, (s0, s0, s0, s0, (s0,) * NFW))
        plgpu.debug_barrier()                      # the scratch row is reused next atom
        energy[a] = e_in[a] + e_a
        gq[a] = gq_a
        ga0[a] = gal_a * al_ta
        gc6[a] = gc6_a * c6_ta
        for o, i, v in zip(fw_o, fw_in, fw):
            o[a] = i[a] + v
        return jnp.maximum(most_seen, nh).astype(jnp.int32)

    n_mine = _div(N - pid + nprog - 1, nprog)
    most[pid] = lax.fori_loop(0, n_mine, atom, jnp.int32(0))


# =========================================================================== #
# tables (numpy, float64)
# =========================================================================== #
def _bernstein64(r, n_rbf, gamma=0.9448630629184640):
    """The model's Bernstein radial basis in float64 numpy, with d/dr."""
    log_fact = float(np.sum(np.log(np.arange(1, n_rbf))))
    b = np.array([log_fact - float(np.sum(np.log(np.arange(1, k + 1))))
                  - float(np.sum(np.log(np.arange(1, n_rbf - k)))) for k in range(n_rbf)])
    k = np.arange(n_rbf, dtype=np.float64)
    krev = k[::-1].copy()
    x = np.exp(-gamma * r)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        lx = np.where(k != 0, k * np.log(x), 0.0)
        l1x = np.where(krev != 0, krev * np.log1p(-x), 0.0)
        basis = np.exp(b + lx + l1x)
        ok = (x != 0.0) & (x != 1.0)
        basis = np.where(ok, basis, 0.0)
        dlog = np.where(k != 0, k / x, 0.0) - np.where(krev != 0, krev / (1.0 - x), 0.0)
        dbasis = np.where(ok, basis * dlog * (-gamma * x), 0.0)
    return basis, dbasis


def _radial_table(p, names, n_rbf, grid):
    """Values and d/dr of mlp(bernstein(r)) on grid, float64 (silu between the layers)."""
    basis, dbasis = _bernstein64(grid, n_rbf)
    w1 = np.asarray(p[names[0]]["kernel"], np.float64)
    c1 = np.asarray(p[names[0]]["bias"], np.float64)
    w2 = np.asarray(p[names[1]]["kernel"], np.float64)
    c2 = np.asarray(p[names[1]]["bias"], np.float64)
    h = basis @ w1 + c1
    sg = 1.0 / (1.0 + np.exp(-h))
    act = h * sg
    dact = sg * (1.0 + h * (1.0 - sg))
    return act @ w2 + c2, ((dbasis @ w1) * dact) @ w2


def _phi_table(rc, sigma, n, smearing=None, end=None):
    """The electrostatic pair function phi(r) = V(r) - V(rc) - (1 - f) V'(rc) (r - rc),
    V = erf(r/sigma)/r, f = switching_fn(r, 0.45 rc, rc), and phi', on [0, end] (default
    rc). With PME (Ewald ``smearing``) V = erf(r/sigma)/r - erf(r/(sqrt(2) smearing))/r, the
    mesh's part taken out (so3lr's coulomb_erf_shifted_force_smooth_pme)."""
    from scipy.special import erf
    r = np.linspace(0.0, rc if end is None else end, n + 1)
    rs = np.where(r > 0, r, 1.0)
    widths = [(sigma, 1.0)] + ([] if smearing is None else [(math.sqrt(2.0) * smearing, -1.0)])

    def V(x):
        xs = np.where(x > 0, x, 1.0)
        return sum(s * np.where(x > 0, erf(xs / w) / xs, 2.0 / (math.sqrt(math.pi) * w)) for w, s in widths)

    def dV(x):
        xs = np.where(x > 0, x, 1.0)
        return sum(s * np.where(x > 0, (2.0 * xs * np.exp(-(xs / w) ** 2) / (math.sqrt(math.pi) * w)
                                        - erf(xs / w)) / xs ** 2, 0.0) for w, s in widths)

    def sw(x, on, off):
        c = (x - on) / (off - on)
        sa = np.where(1 - c > 0, np.exp(-1.0 / np.where(1 - c > 0, 1 - c, 1.0)), 0.0)
        sb = np.where(c > 0, np.exp(-1.0 / np.where(c > 0, c, 1.0)), 0.0)
        da = np.where(1 - c > 0, -sa / np.where(1 - c > 0, (1 - c) ** 2, 1.0), 0.0) / (off - on)
        db = np.where(c > 0, sb / np.where(c > 0, c * c, 1.0), 0.0) / (off - on)
        den = sa + sb
        return sa / den, (da * sb - sa * db) / den ** 2

    f, df = sw(r, 0.45 * rc, rc)
    vc, dvc = float(V(np.array([rc]))[0]), float(dV(np.array([rc]))[0])
    phi = V(rs) * (r > 0) + (r == 0) * V(np.array([0.0]))[0] - vc - (1.0 - f) * dvc * (r - rc)
    dphi = dV(r) - (1.0 - f) * dvc + df * dvc * (r - rc)
    return phi, dphi, r[-1] / n


def _c6_lr_table(rc, smearing_bohr, n, bohr):
    """lr(R) = (1 - exp(-x) (1 + x + x^2/2)) / R^6, x = R^2 / (2 s^2), R and s in Bohr:
    the part of 1/R^6 the dispersion mesh carries (jaxpme lr_r of so3lr's
    c6_raw_potential), and d lr/dr per A, on the grid of _phi_table. Below x = 0.5, where
    the closed form cancels, the series lr = e^-x sum_k>=3 x^(k-3)/k! / (2 s^2)^3."""
    from math import factorial
    r = np.linspace(0.0, rc, n + 1)
    R = r / bohr
    t = 2.0 * smearing_bohr ** 2
    x = R * R / t
    ex = np.exp(-x)
    s3 = sum(x ** (k - 3) / factorial(k) for k in range(3, 24))
    s4 = sum(x ** (k - 4) / factorial(k) for k in range(4, 25))
    Rs = np.where(R > 0, R, 1.0)
    g = 1.0 - ex * (1.0 + x + 0.5 * x * x)
    small = x < 0.5
    lr = np.where(small, ex * s3 / t ** 3, g / Rs ** 6)
    dlr = np.where(small, -6.0 * ex * s4 * R / t ** 4, (ex * x ** 3 - 6.0 * g) / Rs ** 7)
    return lr, dlr / bohr


# =========================================================================== #
# particle-mesh Ewald: the mesh part (jaxpme's pme solver, as so3lr's
# --kspace-electrostatics pme and --kspace-dispersion pme use it)
# =========================================================================== #
def pme_mesh_shape(L, spacing):
    """The PME mesh so3lr builds for a box (cell.py's three or six numbers)."""
    return kspace_grid_shape("pme", spacing, box_matrix(L))


def check_pme_meshes(meshes):
    """Validate PME mesh shapes (each < 2^31 points) and return them as a 2-tuple."""
    el, disp = meshes
    for m in (el, disp):
        if m and math.prod(m) >= 2 ** 31:
            raise ValueError(f"PME mesh {m} has 2^31 points or more: a larger spacing")
    return (None if el is None else tuple(el), None if disp is None else tuple(disp))


def _pme_potential(kind):
    """jaxpme's potential (lr, with k = 0 masked) and raw potential (the self and
    background corrections) for Coulomb or so3lr's C6 dispersion."""
    raw = jaxpme.potentials.coulomb() if kind == "coulomb" else c6_raw_potential()
    return jaxpme.potentials.potential(custom_potential=raw), raw


def _lagrange4(u, n, dt):
    """jaxpme's 4-point Lagrange interpolation along one axis at mesh coordinates u:
    mesh indices [4, m], weights and their d/du [4, m]."""
    i0 = jnp.floor(u)
    x = (u - (i0 + 0.5)).astype(dt)
    x2 = x * x
    x3 = x2 * x
    w = jnp.stack([-3.0 + 2.0 * x + 12.0 * x2 - 8.0 * x3, 27.0 - 54.0 * x - 12.0 * x2 + 24.0 * x3,
                   27.0 + 54.0 * x - 12.0 * x2 - 24.0 * x3, -3.0 - 2.0 * x + 12.0 * x2 + 8.0 * x3]) / 48.0
    dw = jnp.stack([2.0 + 24.0 * x - 24.0 * x2, -54.0 - 24.0 * x + 72.0 * x2,
                    54.0 - 24.0 * x - 72.0 * x2, -2.0 + 24.0 * x + 24.0 * x2]) / 48.0
    idx = jnp.remainder(i0.astype(jnp.int32)[None, :] + jnp.arange(-1, 3, dtype=jnp.int32)[:, None], n)
    return idx, w, dw


def _k2_axes(shape, Lk, dt):
    """Squared wavevector components (kx^2, ky^2, kz^2) on the half spectrum of a PME mesh, of
    shapes that broadcast to it: one axis each in an orthorhombic box, in a tilted one ky also
    runs with kx's index and kz with all three."""
    n0, n1, n2 = shape

    def freq(nn, lk, half=False):
        m = (np.fft.rfftfreq(nn) if half else np.fft.fftfreq(nn)) * nn
        return jnp.asarray(2.0 * np.pi * m, dt) / jnp.asarray(lk, dt)
    if len(Lk) == 6:
        m = [freq(nn, 1.0, half) for nn, half in ((n0, False), (n1, False), (n2, True))]
        k = _solve_lattice((m[0][:, None, None], m[1][None, :, None], m[2][None, None, :]),
                           tuple(jnp.asarray(v, dt) for v in Lk))
        return tuple(ka * ka for ka in k)
    kx, ky, kz = freq(n0, Lk[0]), freq(n1, Lk[1]), freq(n2, Lk[2], half=True)
    return kx[:, None, None] ** 2, ky[None, :, None] ** 2, kz[None, None, :] ** 2


def _bspline4_weights(t):
    """4-node cardinal cubic B-spline weights and d/dt at offset t = u - round(u) in [-0.5, 0.5)."""
    t2 = t * t
    t3 = t2 * t
    inv48 = jnp.asarray(1.0 / 48.0, t.dtype)
    w = (
        (1.0 - 6.0 * t + 12.0 * t2 - 8.0 * t3) * inv48,
        (23.0 - 30.0 * t - 12.0 * t2 + 24.0 * t3) * inv48,
        (23.0 + 30.0 * t - 12.0 * t2 - 24.0 * t3) * inv48,
        (1.0 + 6.0 * t + 12.0 * t2 + 8.0 * t3) * inv48,
    )
    dw = (
        (-6.0 + 24.0 * t - 24.0 * t2) * inv48,
        (-30.0 - 24.0 * t + 72.0 * t2) * inv48,
        (30.0 - 24.0 * t - 72.0 * t2) * inv48,
        (6.0 + 24.0 * t + 24.0 * t2) * inv48,
    )
    return w, dw


def _bspline4(u, n, dt):
    """jaxpme's 4-node cardinal cubic B-spline interpolation (C^2 smooth P3M) along one axis at
    mesh coordinates u: mesh indices [4, m], weights and their d/du [4, m]."""
    m = jnp.floor(u + 0.5)
    w, dw = _bspline4_weights((u - m).astype(dt))
    idx = jnp.remainder(m.astype(jnp.int32)[None, :] + jnp.arange(-2, 2, dtype=jnp.int32)[:, None], n)
    return idx, jnp.stack(w), jnp.stack(dw)


def _mesh_frame(pos3, L):
    """(positions, box sides) as the PME mesh's spread and gather take them: for a tilted cell
    the fractional coordinates, in a box of side 1."""
    return (pos3, L) if len(L) == 3 else (_fractional(pos3, tuple(L)), jnp.ones((3,), pos3[0].dtype))


def _from_mesh_frame(g3, L):
    """A gradient along the axes of ``_mesh_frame``, per A along x, y and z."""
    return g3 if len(L) == 3 else _solve_lattice(g3, tuple(jnp.asarray(v, g3[0].dtype) for v in L))


def _pme_mesh(pos3, w, L, shape, Lk, kernel, dt, chunk, at=None, spread_fn=None, gather_fn=None,
              bspline=False, reduce_rho=None, rho_pre=None, kspace_fn=None, smearing=None, is_disp=False):
    """At every atom i, phi_i = sum_m W_i(m) (K * rho)(m) / V and d phi_i / d r_i (three
    arrays; W_j alone moves with r_j): rho = sum_j w_j W_j on the mesh, K = kernel(k2)
    applied by FFT -- jaxpme's pme (bspline=False) or p3m (bspline=True, C^2 cubic B-spline)
    kspace without the corrections and the 1/2. Positions
    and L in one unit, Lk (k-vectors, V) in the kernel's; L and Lk may be traced (a box
    that changes). Atoms a chunk at a time, so what is held per atom and mesh point is
    one chunk's. Also d/de of sum_i w_i phi_i with box and positions scaled by 1 + e
    (the mesh coordinates stay, k shrinks, V grows): sum_k |rho_k|^2 K'(k) / V,
    K' = -2 k^2 dK/dk^2 - 3 K, here per axis (three numbers, -2 k_a^2 dK/dk^2 - K, summing
    to it). ``at``: the positions where phi is wanted (a device's own
    atoms), if not at every atom spread. A tilted cell: ``_mesh_frame``."""
    n = pos3[0].shape[0]
    n0, n1, n2 = shape
    C = min(int(chunk), n)
    nch = -(-n // C)
    scale = [shape[a] / L[a] for a in range(3)]
    interp = _bspline4 if bspline else _lagrange4

    def coords(start, p3=pos3, C=C):
        out = [interp(lax.dynamic_slice_in_dim(p3[a], start, C) * scale[a], shape[a], dt)
               for a in range(3)]
        (ix, wx, dx), (iy, wy, dy), (iz, wz, dz) = out
        flat = (ix[:, None, None] * n1 + iy[None, :, None]) * n2 + iz[None, None, :]
        return flat, (wx, wy, wz), (dx, dy, dz)

    if rho_pre is not None:
        rho, w_tot = rho_pre
    else:
        if spread_fn is not None:
            rho = spread_fn(pos3, w, L, shape, bspline=bspline)
        else:
            def spread(c, rho):
                # the last chunk is shifted back to end at n; its rows already spread add nothing
                start = jnp.minimum(c * C, n - C)
                flat, (wx, wy, wz), _ = coords(start)
                wc = lax.dynamic_slice_in_dim(w, start, C)
                wc = jnp.where(start + jnp.arange(C) >= c * C, wc, 0.0)
                vals = wc * wx[:, None, None] * wy[None, :, None] * wz[None, None, :]
                return rho.at[flat.reshape(-1)].add(vals.reshape(-1))
            rho = lax.fori_loop(0, nch, spread, jnp.zeros((n0 * n1 * n2,), dt))
        acc = jnp.promote_types(w.dtype, pos3[0].dtype)
        w_loc = w.astype(acc).sum().astype(dt)
        if reduce_rho is not None:
            packed = reduce_rho(jnp.concatenate([rho, w_loc[None]]))
            rho, w_tot = packed[:-1], packed[-1]
        else:
            w_tot = w_loc

    rho_hat = jnp.fft.rfftn(rho.reshape(shape))
    del rho
    inv_v = (1.0 / (jnp.asarray(Lk[0]) * Lk[1] * Lk[2])).astype(dt)
    if kspace_fn is not None and smearing is not None and dt == jnp.float32:
        rho_hat, vir = kspace_fn(rho_hat, Lk, smearing, shape, 0, is_disp, bspline=bspline)
        pot = jnp.fft.irfftn(rho_hat, s=shape, norm="backward").reshape(-1)
        inv_v_g = inv_v * jnp.asarray(float(n0 * n1 * n2), dt)
    else:
        k2a = _k2_axes(shape, Lk, dt)
        k2 = k2a[0] + k2a[1] + k2a[2]
        K, dK = jax.jvp(kernel, (k2,), (jnp.ones_like(k2),))
        if bspline:
            inf = p3m_influence(shape, 4, dt)
            K, dK = K * inf, dK * inf
        # the half spectrum: the planes kz = 0 and n2/2 once, the others twice
        wz = jnp.asarray(np.where((np.arange(n2 // 2 + 1) == 0) | (np.arange(n2 // 2 + 1) * 2 == n2), 1.0, 2.0), dt)
        s2 = wz * (rho_hat.real ** 2 + rho_hat.imag ** 2)
        vir = (-2.0 * jnp.stack([(s2 * dK * ka2).sum() for ka2 in k2a]) - (s2 * K).sum()) * inv_v   # per axis
        pot = jnp.fft.irfftn(rho_hat * K, s=shape, norm="forward").reshape(-1)
        inv_v_g = inv_v
    at = pos3 if at is None else at
    m = at[0].shape[0]
    Cm = min(int(chunk), m)

    if gather_fn is not None:
        return gather_fn(at, pot, L, shape, inv_v_g, bspline=bspline) + (vir, w_tot)

    def gather(c, out):
        start = jnp.minimum(c * Cm, m - Cm)
        flat, (wx, wy, wz), (dx, dy, dz) = coords(start, at, Cm)
        g = pot[flat]

        def contract(a, b, c, f):
            # elementwise (an einsum would be a dot, TF32 under default precision)
            return (a[:, None, None] * b[None, :, None] * c[None, None, :] * g).sum((0, 1, 2)) * f
        f = [jnp.asarray(scale[a] * inv_v_g).astype(dt) for a in range(3)]
        cols = [contract(wx, wy, wz, inv_v_g), contract(dx, wy, wz, f[0]),
                contract(wx, dy, wz, f[1]), contract(wx, wy, dz, f[2])]
        return tuple(lax.dynamic_update_slice_in_dim(o, v, start, 0) for o, v in zip(out, cols))
    zero = jnp.zeros((m,), dt)
    return lax.fori_loop(0, -(-m // Cm), gather, (zero, zero + 0.0, zero + 0.0, zero + 0.0)) + (vir, w_tot)


def _pme_self_bg_terms(w, W, inv_v, c_self, c_bg, sign, phi=0.0, vir=0.0):
    """Apply Ewald self + background corrections to mesh potential ``phi`` (0 for local-only
    r-RESPA splitting): returns ``(pot2, e_atom, g_w, dstrain)``."""
    pot2 = phi - c_self * w - 2.0 * c_bg * W * inv_v
    dstrain = 0.5 * sign * vir + sign * c_bg * W * W * inv_v
    return pot2, 0.5 * sign * w * pot2, sign * pot2, dstrain


def _pme_part(pos3, w, L, mesh, Lk, smearing, kind, sign, dt, chunk, at=None, w_at=None,
              spread_fn=None, gather_fn=None, bspline=False, reduce_rho=None, rho_pre=None,
              kspace_fn=None):
    """The mesh part of PME/P3M as so3lr adds it (jaxpme's pme/p3m kspace with its self and
    background corrections) for weights w (charges, or sqrt(C6)), smearing and Lk in the
    potential's unit: E = sign sum_i w_i pot_i, pot = (phi + c) / 2,
    c = -w self - 2 bg sum(w) / V. The per-atom energy, dE/dw, forces (three arrays) and
    dE/d(strain), to which the background energy -sign bg W^2 / V adds as 1/V. The
    per-atom terms at positions ``at`` with weights ``w_at`` (a device's own atoms) if
    given; with ``reduce_rho`` each device spreads its own unique atoms and sums the mesh."""
    pot, raw = _pme_potential(kind)
    (on_mesh, L_mesh), at = _mesh_frame(pos3, L), None if at is None else _mesh_frame(at, L)[0]
    phi, *g3, vir, W = _pme_mesh(on_mesh, w, L_mesh, mesh, Lk, partial(pot.lr, smearing), dt, chunk, at,
                                 spread_fn=spread_fn, gather_fn=gather_fn, bspline=bspline,
                                 reduce_rho=reduce_rho, rho_pre=rho_pre,
                                 kspace_fn=kspace_fn, smearing=smearing, is_disp=(kind == "c6"))
    inv_v = (1.0 / (jnp.asarray(Lk[0]) * Lk[1] * Lk[2])).astype(dt)
    w = w if w_at is None else w_at
    _, e_atom, g_w, dstrain = _pme_self_bg_terms(
        w, W, inv_v, raw.correction_self(smearing), raw.correction_background(smearing), sign, phi, vir)
    return e_atom, g_w, tuple(-sign * w * g for g in _from_mesh_frame(g3, L)), dstrain


def pme_electrostatics(pos3, q, L, mesh, smearing, ke, dt, chunk=1 << 20, **kw):
    """The mesh part of Coulomb PME (positions, L, smearing in A): per-atom energy, dE/dq,
    forces, dE/d(strain). kw: a device's share (``_pme_part``)."""
    return _pme_part(pos3, q, L, mesh, L, smearing, "coulomb", ke, dt, chunk, **kw)


def pme_dispersion(pos3, qd, L, mesh, smearing, bohr, hartree, dt, chunk=1 << 20, **kw):
    """The mesh part of C6 dispersion PME, in atomic units (qd = sqrt(C6); positions, L,
    smearing in A): per-atom energy, dE/dqd, forces, dE/d(strain)."""
    return _pme_part(pos3, qd, L, mesh, [v / bohr for v in L], smearing / bohr, "c6", -hartree, dt, chunk,
                     **kw)


# =========================================================================== #
# the engine
# =========================================================================== #
# the constants so3lr uses (ase.units)
ASE_UNITS = dict(ke=14.399645351950548, hartree=27.211386024367243, bohr=0.5291772105638411)
TABLE_INTERVALS = 4096       # radial filter tables on [0, 1.05 cutoff]
PAIR_INTERVALS = 16384       # long-range pair tables on [0, lr cutoff]
PME_CHUNK = 1 << 20          # atoms spread or gathered at a time in the PME mesh
MAX_REBUILDS = 6             # rebuilds after overflows in a row, at most, before giving up


# memory modes, fastest first: (engine options, staged, peak KiB per atom of so3lr-tauri-m on an
# H100 in water at 10-20M atoms; us/atom per force call). fast keeps each layer's input and
# attention output; default keeps the same but runs as separately jitted stages from
# Python (energy_forces_staged: a jitted MD step cannot call them, but they keep XLA
# from holding work across stages); lean recomputes the attention forward in the
# backward; leanest also recomputes earlier layers and runs the attention backward a
# channel at a time; minimal runs the attention one head's block of features at a time.
MODES = {
    "fast": (dict(keep_attention=True), False, 9.0),          # 1.23 us/atom
    "default": (dict(keep_attention=True), True, 6.6),        # 1.24
    "lean": (dict(), True, 5.3),                              # 1.42
    "leanest": (dict(keep_layer_inputs=False, split_channels=True, tile=65536), True, 4.1),  # 1.66
    # the attention a block at a time (head b and degree entry b read only block b)
    "minimal": (dict(keep_layer_inputs=False, split_blocks=True, tile=65536), True, 3.0),    # 3.06
}


def mode_kib(mode, statics):
    """MODES' peak KiB per atom for this model: what a mode holds per atom scales with the
    features and equivariant channels (so3lr-tauri-m: 128 + 24)."""
    width = statics["num_features"] + sum(2 * int(d) + 1 for d in statics["degrees"])
    return MODES[mode][2] * width / 152.0


def model_widths(params, statics):
    """(features, heads, features per head, equivariant components, the spherical filters'
    hidden units) of a model, as the engine takes them."""
    F, nh = int(params["feature_embeddings_0"]["Embed_0"]["embedding"].shape[1]), int(statics["num_heads"])
    sh = int(params["layers_0"]["attention_block"]["spherical_filter1_layer_1"]["kernel"].shape[1])
    return F, nh, F // nh, sum(2 * int(d) + 1 for d in statics["degrees"]), sh


def neighbour_rows(rc):
    """Neighbour rows' width for water at cutoff rc (the engine widens them on overflow)."""
    return int(math.ceil(64 * (rc / 4.5) ** 3 / 16) * 16)


def pick_mode(n, free_bytes, statics):
    """The fastest of MODES whose peak for n atoms fits in free_bytes, else the leanest."""
    for name in MODES:
        if n * mode_kib(name, statics) * 1024 * 1.03 + (1 << 30) <= free_bytes:
            return name
    return name


def lr_programs():
    """The long-range kernel's resident programs: 16 per streaming multiprocessor."""
    return 16 * (getattr(jax.devices()[0], "core_count", None) or 132)


def lr_scratch_bytes(n, partners):
    """The long-range kernel's scratch: a row of partners per program."""
    return min(lr_programs(), n) * partners * 4


def pme_bytes(L, pme, itemsize):
    """Memory the mesh part of PME holds at its peak, for (smearing, spacing) pairs pme:
    the charges, their transform, the filtered transform, the potential and the FFT's
    work space, about 5 meshes' worth, for the larger mesh (one is gone before the
    other starts)."""
    return max((5 * math.prod(pme_mesh_shape(L, p[1])) * itemsize for p in pme if p), default=0)


def _dot3(v, M):
    """v @ M for vectors v (rows), element by element (a dot would be TF32 by default)."""
    M = jnp.asarray(M, v.dtype)
    return v[:, 0:1] * M[0] + v[:, 1:2] * M[1] + v[:, 2:3] * M[2]


def _turned(v, rot, back=False):
    """Vectors v (rows) turned into the kernels' frame by an engine's rotation (_rot; None: they
    are in it already), or back from it."""
    return v if rot is None else _dot3(v, rot.T if back else rot)


def spatial_order(R, L):
    """The atoms at R (box L) along a Morton curve of the box (2^10 cells a side):
    atoms near in the order are near in space."""
    L = L.astype(R.dtype)
    frac = R / L if L.shape[0] == 3 else jnp.stack(_fractional((R[:, 0], R[:, 1], R[:, 2]), tuple(L)), -1)
    c = jnp.clip(jnp.floor((frac - jnp.floor(frac)) * 1024), 0, 1023).astype(jnp.uint32)

    def spread(v):                           # the 10 bits of v to every third of 30
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        return (v | (v << 2)) & 0x09249249
    key = spread(c[:, 0]) | (spread(c[:, 1]) << 1) | (spread(c[:, 2]) << 2)
    return jnp.argsort(key, stable=True).astype(jnp.int32)


@jax.jit
def _sorted(R, L, z, elem):
    """The spatial order of the atoms, and R, z, elem in it (the staged path's, one program)."""
    perm = spatial_order(R, L)
    return perm, R[perm], z[perm], elem[perm]


@jax.jit
def _unsorted(f, perm):
    """Rows of f (the atoms in the order perm, or None: in the input's) in the input's order."""
    return f if perm is None else jnp.zeros_like(f).at[perm].set(f, unique_indices=True)


class SkinLayoutError(ValueError):
    """Raised when the current box or CUDA kernel layout cannot support a Verlet neighbor-list skin."""


class FlashSO3LR:
    """Energy and forces of SO3LR (params, statics from ``loader.load_params``) for atoms
    ``z`` in a periodic ``box`` of any shape (its lattice vectors as rows, in any orientation:
    positions and forces are in that frame; one device where it is not orthorhombic), or in
    free space (box None, laid out for atoms of ``size``, ``check.vacuum_size``), with so3lr's descriptor floor at
    contacts. The memory options are those of ``MODES``. sort_atoms: each force call runs
    with the atoms along a Morton curve of the box (``spatial_order``), the forces given
    back in the input's order, so the rows a device or a chunk of the CUDA kernels takes,
    and the neighbours' rows every kernel reads, stay local whatever that order is. staged:
    the caller runs the staged path (energy_forces_strain_staged), which the CUDA kernels
    plan their memory for. layer0_tables: layer 0's attention on element-pair tables
    (``layer0.py``: the same energy and forces, a third to a half less attention work);
    None: on NVIDIA GPUs (not yet measured on ROCm) where the system's elements allow.
    elements: (atomic numbers, counts) the embedding is made for, sorted, a superset of z's
    (domains.py: each domain's engine embeds the whole system's); default z's own.
    layout: build the GPU cell-grid layout, GPU kernels and jitted programs (False: keep only
    the model tables, per-atom functions and PME mesh shapes, used by CpuSO3LR)."""

    def __init__(self, params, statics, z, box, *, total_charge=0.0, total_spin=0.0,
                 equilibration_charge=None, tile=1 << 17, max_neighbours=None, lr_scratch=1024,
                 keep_layer_inputs=True, keep_attention=False, split_channels=False,
                 split_blocks=False, pme_electrostatics=None, pme_dispersion=None, pme_bspline=False,
                 box_margin=0.0, devices=1, atoms_per_program=None, size=None, kernels=None,
                 kernel_precision=None, _default_precision="strict", sort_atoms=True, staged=False,
                 remove_net_force=False, masses=None, layer0_tables=None, elements=None,
                 table_intervals=TABLE_INTERVALS, pair_intervals=PAIR_INTERVALS, layout=True):
        degrees = [int(d) for d in statics["degrees"]]
        self.nh = int(statics["num_heads"])
        # one head per degree entry, each on its own block of G features (so3lr-tauri-s/m: 4 x 32,
        # so3lr-tauri-l: 8 x 32, degrees 1-4 each twice); harmonics up to degree 4
        if self.nh != len(degrees) or not set(degrees) <= {1, 2, 3, 4}:
            raise ValueError(f"written for one head per degree entry, degrees 1-4 (got {self.nh} heads, "
                             f"degrees {degrees})")
        self.params, self.statics = params, statics
        self.dtype = statics.get("dtype", jnp.float32)
        z = np.asarray(z).astype(np.int32)
        self.n = n = int(z.shape[0])
        # free space: a periodic box with room for the atoms and the cutoffs, laid out again
        # if they outgrow it (_fit)
        self.vacuum = box is None
        if self.vacuum and layout and size is None:
            raise ValueError("free space (box None) needs the atoms' size")
        if not self.vacuum:
            box = np.asarray(box, np.float64).reshape(3, 3)
            if not np.isfinite(box).all():
                raise ValueError("box has non-finite entries")
            if np.linalg.matrix_rank(box) < 3:
                raise ValueError("the box's lattice vectors span less than three dimensions")
        self.rc = float(statics["cutoff"])
        self.rc_lr = float(statics["long_range_cutoff"])
        # the long range's partners are within the reach: the cutoff, or in free space less
        # where no two atoms are farther apart (_fit)
        self.reach = self.rc_lr
        # the box: a traced argument of every jitted program (so an NPT step compiles
        # nothing); box_margin: the fraction by which it may shrink or grow before the
        # cell grid is laid out again (set_box)
        self.box_margin = float(box_margin)
        self._Lt = None
        # the devices: each computes nl rows from r0 on, the last device's shifted back to
        # end at n (its first rows are the previous device's too, counted there)
        self.P = int(devices)
        devs = jax.local_devices()
        if not 1 <= self.P <= len(devs):
            raise ValueError(f"devices={devices}: 1 to {len(devs)} here")
        self.nl = -(-n // self.P)
        if self.P > 1 and (self.P - 1) * self.nl >= n:
            raise ValueError(f"{n} atoms are too few for {self.P} devices")
        self.device_mesh = jax.sharding.Mesh(np.array(devs[:self.P]), (AXIS,)) if self.P > 1 else None
        self.tile = min(int(tile), self.nl)
        # neighbour rows sized for water at the model's cutoff (widened on overflow)
        self.K = int(max_neighbours or neighbour_rows(self.rc))
        self.keep = bool(keep_layer_inputs)
        self.keep_attention = bool(keep_attention) and self.keep
        self.split = bool(split_channels)
        self.blocks = bool(split_blocks)
        self.sort_atoms = bool(sort_atoms)
        self.staged = bool(staged)
        # the charge embedding sees total_charge, the charge equilibration conserves
        # equilibration_charge (so3lr's two overrides; both follow total_charge by default)
        self.total_charge = float(total_charge if equilibration_charge is None else equilibration_charge)
        dt = self.dtype
        self.F, _, self.G, self.M, self.sh = model_widths(params, statics)
        if self.G * self.nh != self.F or self.G & (self.G - 1):
            raise ValueError(f"{self.F} features over {self.nh} heads: needs a power-of-two block per head")
        mdeg = [i for i, d in enumerate(degrees) for _ in range(2 * d + 1)]
        self.MP = max(32, 1 << (self.M - 1).bit_length())     # the kernels' power-of-two width
        self.mdeg = jnp.asarray(mdeg + [-1] * (self.MP - self.M), jnp.int32)
        # where each degree entry's columns start, and its degree's first harmonic component
        starts = np.cumsum([0] + [2 * d + 1 for d in degrees])[:-1]
        self.ys = tuple((int(c), d * d - 1) for c, d in zip(starts, degrees))
        self.cdeg = jnp.asarray([(2 * d + 1) ** -0.5 for d in degrees], dt)
        # Precomputed indicator matrices + identity-folded exchange weights for zero-scatter _post
        nd = len(degrees)
        m_rep = np.zeros((nd, self.M), np.float64)
        m_l0 = np.zeros((self.M, nd), np.float64)
        for col_m, deg_i in enumerate(mdeg):
            m_rep[deg_i, col_m] = 1.0
            m_l0[col_m, deg_i] = (2 * degrees[deg_i] + 1) ** -0.5
        self._M_rep = jnp.asarray(m_rep, dt)
        self._M_ind = jnp.asarray(m_rep.T, dt)
        self._M_l0 = jnp.asarray(m_l0, dt)
        self._ev_cap_pre, self._ev_cap_post = ev_cap_thresholds(
            statics["num_layers"],
            self.F,
            layer_normalization_1=statics["ln1"],
            layer_normalization_2=statics["ln2"],
            use_rms_norm=statics["rms_norm"],
        )
        self._ev_cap_w = EV_CAP_WIDTH
        self._ex_folded = []
        for li in range(statics["num_layers"]):
            ex_p = params[f"layers_{li}"]["exchange_block"]["mlp_layer_2"]
            w_ex = np.asarray(ex_p["kernel"], np.float64)
            w_s = w_ex[:self.F, :].copy()
            # Fold the scalar residual (x + x @ W_s) into W_s + I; evaluated in TF32x3 on NVIDIA
            # and FP32 on ROCm so the residual keeps full float32 precision.
            w_s[np.arange(self.F), np.arange(self.F)] += 1.0
            w_e = w_ex[self.F:, :]
            b_ex = np.asarray(ex_p["bias"], np.float64) if ("bias" in ex_p and ex_p["bias"] is not None) else None
            self._ex_folded.append((
                jnp.asarray(w_s, dt),
                jnp.asarray(w_e, dt),
                None if b_ex is None else jnp.asarray(b_ex, dt),
            ))
        # the attention kernels' launch for this width of the spherical filters' hidden
        # layer: the nearest wider one tabulated (the widest if none is)
        self.launch = _att_launch(self.sh, self.dtype)
        self.par = jnp.asarray([(-1.0) ** d for d in degrees], dt)
        self.z = jnp.asarray(z)
        # x0 depends on the element only: one row per element present
        if elements is None:
            zu, inv = np.unique(z, return_inverse=True)
            counts = np.bincount(inv)
        else:
            zu, counts = (np.asarray(a) for a in elements)
            inv = np.searchsorted(zu, z)
            if np.any(np.diff(zu) <= 0) or not np.isin(z, zu).all():
                raise ValueError("elements: sorted atomic numbers, every one of z's among them")
        self.elem = jnp.asarray(inv.astype(np.int32))
        self.zu = np.asarray(zu, np.int32)
        self.x0_table = self._embed_table(jnp.asarray(zu), jnp.asarray(counts, dt), total_charge, total_spin)
        # radial tables per layer, both filters
        ti = int(table_intervals)
        pi = int(pair_intervals)
        r_max = 1.05 * self.rc
        self.table_grid = grid = np.linspace(0.0, r_max, ti + 1)
        self.tables = []
        for li in range(statics["num_layers"]):
            p = params[f"layers_{li}"]["attention_block"]
            t = []
            for f in ("radial_filter1", "radial_filter2"):
                v, d = _radial_table(p, (f + "_layer_1", f + "_layer_2"), statics["num_radial_basis_fn"], grid)
                t += [jnp.asarray(v, dt), jnp.asarray(d, dt)]
            self.tables.append(t)
        self.scal = jnp.asarray([1.0 / statics["avg_num_neighbors"], r_max / ti,
                                 ti, self.rc], dt)
        self.sr_scal = self.scal.at[0].set(ASE_UNITS["ke"])
        self.geo = jnp.asarray([self.rc ** 2], dt)
        self.rep_a = jnp.asarray(params["repulsion_a"], dt).reshape(-1)
        self.rep_b = jnp.asarray(params["repulsion_b"], dt).reshape(-1)
        self.zmax = int(params["repulsion_a"].shape[0])
        self.nk = int(params["repulsion_a"].shape[-1])
        self.rmin = jnp.asarray(nlh_reference_distance(), dt).reshape(-1)     # so3lr's floor
        # long range
        sig = float(statics["electrostatic_energy_scale"])
        self.elec = sig != 0.0
        self.disp = float(statics["dispersion_energy_scale"]) != 0.0
        # particle-mesh Ewald / P3M, (smearing, spacing) in A each: the real-space pair terms
        # lose what the mesh adds back (_pme_terms). pme_bspline selects 4-node cardinal cubic
        # B-spline P3M interpolation instead of 4-point Lagrange PME for electrostatics.
        self.pme_el = tuple(float(v) for v in pme_electrostatics) if pme_electrostatics and self.elec else None
        self.pme_disp = tuple(float(v) for v in pme_dispersion) if pme_dispersion and self.disp else None
        self.pme_bspline = bool(pme_bspline) and bool(self.pme_el)
        self._pme_el_sb = None
        if self.pme_el:
            _, _raw_el = _pme_potential("coulomb")
            self._pme_el_sb = (float(_raw_el.correction_self(self.pme_el[0])),
                               float(_raw_el.correction_background(self.pme_el[0])))
        self._pme_dp_sb = None
        if self.pme_disp:
            _, _raw_dp = _pme_potential("c6")
            _s_bohr = self.pme_disp[0] / ASE_UNITS["bohr"]
            self._pme_dp_sb = (float(_raw_dp.correction_self(_s_bohr)),
                               float(_raw_dp.correction_background(_s_bohr)))
        if self.vacuum and (self.pme_el or self.pme_disp):
            raise ValueError("PME needs a box")
        # the mesh's net force taken out of the forces (the rest of the model has none)
        self.net_free = bool(remove_net_force) and bool(self.pme_el or self.pme_disp)
        self._net_weights = None if masses is None else net_force_weights(n, masses)
        # the pair tables' end: 8 sigma, past which phi is in closed form (_far_field); with
        # PME the cutoff (the dispersion mesh's table shares the grid)
        self.r_tab = self.rc_lr if self.pme_el or self.pme_disp or not self.elec else min(self.rc_lr, 8.0 * sig)
        phi, dphi, phs = _phi_table(self.rc_lr, sig if self.elec else 1.0, pi,
                                    smearing=self.pme_el[0] if self.pme_el else None, end=self.r_tab)
        self.phi_v, self.phi_d = jnp.asarray(phi, dt), jnp.asarray(dphi, dt)
        if self.pme_disp:
            lr6, dlr6 = _c6_lr_table(self.rc_lr, self.pme_disp[0] / ASE_UNITS["bohr"], pi,
                                     ASE_UNITS["bohr"])
            self.c6lr_v, self.c6lr_d = jnp.asarray(lr6, dt), jnp.asarray(dlr6, dt)
        else:
            self.c6lr_v = self.c6lr_d = jnp.zeros((2,), dt)
        self.lr_params = dict(
            rc_lr=self.rc_lr, phs=phs, pi=pi, ke=ASE_UNITS["ke"],
            dstart=self.rc_lr - statics["dispersion_energy_cutoff_lr_damping"],
            gsc=statics["dispersion_energy_scale"], fs=float(statics["fine_structure"]) ** (-4.0 / 21.0),
            hartree=ASE_UNITS["hartree"], bohr=ASE_UNITS["bohr"], reach=self.reach, r_tab=self.r_tab)
        self.lrs = jnp.asarray([self.lr_params[k] for k in (
            "rc_lr", "phs", "pi", "ke", "dstart", "gsc", "fs", "hartree", "bohr", "reach", "r_tab")], dt)
        self.alphas = jnp.asarray(statics["dispersion_alphas"], dt)
        self.c6tab = jnp.asarray(statics["dispersion_c6"], dt)
        self.lr_programs = lr_programs()
        self.lr_scratch = int(lr_scratch)
        self.maxh = min(self.lr_scratch, n)        # long-range scratch per atom; the layout adjusts it
        self.builds = 0
        self.atoms_per_program = atoms_per_program
        self._fused_heads = self._build_fused_heads()
        # Pre-concatenate QKV projection weights per layer when heads and degree entries share
        # the same (nh, G, G) block layout (1 batched GEMM instead of 5 in _project, also reused
        # by CudaKernels and layout=False CpuSO3LR).
        qkv_names = ("Wq1", "Wk1", "Wv1", "Wq2", "Wk2")
        if self.nh == nd and all(
            len({params[f"layers_{li}"]["attention_block"][w].shape for w in qkv_names}) == 1
            for li in range(statics["num_layers"])
        ):
            self._W_qkv = [
                jnp.concatenate([params[f"layers_{li}"]["attention_block"][w] for w in qkv_names], axis=1)
                for li in range(statics["num_layers"])
            ]
        else:
            self._W_qkv = None
        # kernels: auto (the CUDA kernels where they serve this engine, else Pallas), pallas, cuda
        self.kernels = kernels or "auto"
        if self.kernels not in KERNELS:
            raise ValueError(f"kernels must be one of {', '.join(KERNELS)} (received {self.kernels!r})")
        self._in_spmd = (self.P > 1)
        self._pmax_scale = 1.0
        self.cuda_kernels = None
        self._l0 = None
        self._env_cuda_halo = _env_enabled("SO3LR_CUDA_HALO", "1")
        self._env_pme_slab = _env_enabled("SO3LR_PME_SLAB", "1")
        self._env_pme_win = os.environ.get("SO3LR_PME_WIN", "auto").strip().lower()
        self.halo_axis, self.halo_H, self._halo_H_min, self._no_halo = -1, 0, 0, False
        self._no_pme_win = False
        self._layout_built = bool(layout)
        if not layout:
            self.mesh_el, self.mesh_disp = (None, None) if self.vacuum else check_pme_meshes(
                self._meshes([float(v) for v in np.diag(box)]))
            return
        if self.vacuum:
            self._fit(size)
        else:
            self._layout(*self._oriented(box))
        # layer 0 on element-pair tables (before attach: the CUDA kernels build theirs with the others)
        if layer0_tables or (layer0_tables is None and not is_rocm()):
            from . import layer0
            why = layer0.problem(self)
            if why is None:
                self._l0 = layer0.Layer0Tables(self)
            elif layer0_tables:
                raise ValueError(f"layer0_tables: {why}")
            else:
                logger.info("Flash: layer 0 not on tables (%s)", why)
        # kernel_precision: "strict" (default for direct library calls, nve, opt, eval, float64)
        # or "fast" (default for thermostatted MD nvt/nvt-langevin/npt via build_engine).
        cuda_prec, pallas_prec = resolve_kernel_precision(kernel_precision, self.dtype, default=_default_precision)
        self._pallas_fast_mode = (self.dtype == jnp.float32 and pallas_prec == "fast")
        if self.kernels != "pallas":
            from .cuda import attach
            attach(self, strict=self.kernels == "cuda", precision=cuda_prec)
        self.kernel_precision = self.cuda_kernels.precision if self.cuda_kernels is not None else pallas_prec
        # Portable Pallas-Triton optimizations (NVIDIA + AMD ROCm):
        # - float32 uses TABLE_SUB=8 (513 nodes, L2-resident, exact to ~3e-5); float64 keeps full 4096.
        # - Pair-tiled Wst+Gather Pallas activates automatically for float32 non-staged single-GPU when it fits.
        if self.dtype == jnp.float32:
            self._scal_pallas = self.scal.at[1].multiply(8).at[2].divide(8)
            self._tables_pallas = [[t[::8] for t in ts] for ts in self.tables]
        else:
            self._scal_pallas = self.scal
            self._tables_pallas = self.tables
        self._pallas_pair = None
        self._pair_avail = 0
        if self.cuda_kernels is None:
            from . import pallas_pair
            self._pair_avail = pallas_pair._available_bytes()
            if self.dtype == jnp.float32:
                self._pme_spread = pallas_pair.pme_spread_pallas
                self._pme_gather = pallas_pair.pme_gather_pallas
        self._build_jit()

    def _build_fused_heads(self):
        """Pre-pack the 4 first-layer head GEMMs (energy, charge, a0, c6) for non-legacy models.

        Consumed by ``CudaKernels`` for its tiled fused-heads CUDA kernels; ``_heads_inner`` runs
        each head separately so untiled staged Pallas and chunked CUDA paths never materialize a
        four-heads-wide hidden layer across all atoms.
        """
        if self.statics["legacy"]:
            return None
        ep = self.params["observables_0"]
        pc = ep["electrostatic_energy"]["partial_charges"]
        h_layers = [
            ep["energy_dense_regression"],
            pc["charge_dense_regression_vec"],
            self.params["observables_2"]["hirshfeld_ratios_dense_regression"],
            self.params["observables_3"]["c6_ratios_dense_regression"],
        ]
        if all("kernel" in l and "bias" in l and l["bias"] is not None for l in h_layers):
            ws = [l["kernel"] for l in h_layers]
            bs = [l["bias"] for l in h_layers]
            splits = np.cumsum([w.shape[1] for w in ws[:-1]]).tolist()
            return (jnp.concatenate(ws, axis=1), jnp.concatenate(bs, axis=0), tuple(splits))
        return None

    # the rotation into the frame the kernels take the box in, None where it is in it already
    # (cell.standard_cell), and the kernels' lattice vectors in terms of the box's (whole numbers)
    _rot, _basis = _AS_GIVEN = None, np.eye(3)

    @property
    def tilted(self):
        """Whether the box is not orthorhombic (six numbers, not three: cell.py)."""
        return len(self.L_lo) == 6

    @staticmethod
    def _oriented(box):
        """(the kernels' numbers (cell.py) for lattice vectors (rows) of any shape and orientation,
        (the rotation into their frame, the basis they take))."""
        H, rot = standard_cell(box)
        L = box_numbers(H)
        back = np.eye(3) if rot is None else rot.T
        return L, (rot, np.round(box_matrix(L) @ back @ np.linalg.inv(np.asarray(box, np.float64))))

    def strained_box(self, H):
        """The kernels' numbers in a traced program for lattice vectors H (rows), those of the
        engine's box after an NPT strain (isotropic, or one for x and y and one for z): the
        rotation and the basis stay the engine's, so nothing is chosen anew within the program."""
        Q = np.eye(3) if self._rot is None else self._rot
        H = jnp.einsum("ij,jk,kl->il", jnp.asarray(self._basis, H.dtype), H, jnp.asarray(Q, H.dtype),
                       precision="highest")
        at = [(0, 0), (1, 1), (2, 2), (1, 0), (2, 0), (2, 1)][:len(self.L)]
        return jnp.stack([H[k] for k in at])

    def _layout(self, L, frame=_AS_GIVEN):
        """What depends on the box beyond its value: the cell grid's cells per side and
        long-range reach in cells, laid out for the box shrunk by box_margin (so it holds
        for any box within the margin), and the PME meshes (fixed between layouts, as
        so3lr keeps its k-grid)."""
        L = [float(v) for v in L]
        small = [v * (1.0 - self.box_margin) for v in L]
        images = not self.vacuum          # free space's box is the minimum image's (check.vacuum_box)
        if box_problem(small, self.rc, self.reach, images):
            small = L                     # near the smallest box: no room to shrink in this layout
        problem = grid_problem(small, self.rc, self.reach, images, self.n)
        if self.P > 1 and (len(L) == 6 or frame[0] is not None):
            problem = "a box that is not orthorhombic, its sides along x, y and z, runs on one device"
        if problem:
            raise ValueError(problem + (" (an atom far from the rest? free space takes a box around all of them)"
                                        if self.vacuum else ""))
        meshes = check_pme_meshes(self._meshes(L))
        if self.cuda_kernels is not None:
            # may build kernels (minutes), so before anything changes: if that fails or is interrupted,
            # the engine stays as it was, laid out for the box it had
            self.cuda_kernels.use_box(len(L) == 6)
        self.L, self.L_lo = L, small
        self._rot, self._basis = frame
        self.box = jnp.asarray(L, jnp.float64 if jax.config.jax_enable_x64 else self.dtype)
        # images: a box under 2 x the reach across, the long range over its periodic images
        self.nc, self.kc, self.images, self.ks = grid_layout(small, self.rc, self.reach, images)
        # an atom's long-range partners: at most n - 1 with the minimum image; with the
        # images as many as the density gives within the reach (more than n - 1 in a box
        # smaller than the reach)
        self.maxh = max(self.maxh, self.lr_scratch) if self.images else min(self.maxh, self.n)
        self.mesh_el, self.mesh_disp = meshes
        if self.cuda_kernels is not None:
            self._plan_halo()
            self.cuda_kernels.replan()

    def _compute_halo_plan(self):
        """Compute (halo_axis, halo_H) from box/partition geometry, or (-1, 0)."""
        if not (self.P >= 2 and self.sort_atoms and self.ks == 0
                and not self.vacuum and not self._no_halo and self._env_cuda_halo):
            return -1, 0
        # Prefer Z > Y > X on ties so 1D slabs align with BuildGridFast's (cz, cy, cx) cell ordering;
        # size for L_lo (box shrunk by box_margin) so NPT volume fluctuations stay inside the halo.
        ax = 2 - int(np.argmax(self.L_lo[::-1]))
        slab_w = self.L_lo[ax] / self.P
        if slab_w < self.rc + 2.0:
            return -1, 0
        extra = self.P * self.nl - self.n
        H_min = int(math.ceil((self.nl * (self.rc / slab_w) * _HALO_MARGIN + _HALO_MIN_PAD) / 128.0)) * 128
        H = max(H_min, self._halo_H_min)
        if H + extra <= self.nl and self.nl + 2 * H < int(_HALO_MAX_FRAC * self.n):
            return ax, H
        return -1, 0

    def _halo_H_for_plan(self):
        """Halo width for CUDA memory planning (before or after cuda.attach)."""
        if self.cuda_kernels is not None:
            return self.halo_H
        if not (self.kernels != "pallas" and self.keep_attention and self.dtype == jnp.float32):
            return 0
        return self._compute_halo_plan()[1]

    def _plan_halo(self):
        """Plan 1D-slab ring halo exchange for multi-GPU kept CUDA mode."""
        self.halo_axis, self.halo_H = -1, 0
        ck = self.cuda_kernels
        if ck is None or ck.chunk is not None:
            return
        # Layer-0 fallback (when layer-0 CUDA kernels failed to build) indexes globally over n rows.
        if self._l0 is not None and ck.l0_prefix is None:
            return
        self.halo_axis, self.halo_H = self._compute_halo_plan()

    def _meshes(self, L):
        """The PME meshes (electrostatics, dispersion) for a box L, None where off."""
        return tuple(pme_mesh_shape(L, p[1]) if p else None for p in (self.pme_el, self.pme_disp))

    def _fit(self, size):
        """Free space: the box and the long range's reach for atoms of size (vacuum_box),
        and scratch for every atom as a partner where the reach takes every pair."""
        L, self.reach = vacuum_box(float(size), self.rc, self.rc_lr)
        self.lrs = self.lrs.at[9].set(self.reach)
        self._layout([L] * 3)
        if self.reach > size:
            self.maxh = self.n

    def _outgrown(self, R):
        """Free space: whether atoms at R have outgrown the box and reach laid out for them
        (check.vacuum_fits); never in a periodic box."""
        if not self.vacuum:
            return jnp.zeros((), bool)
        R = R.astype(jnp.promote_types(R.dtype, self.dtype))
        return ~vacuum_fits(vacuum_size(R, jnp), min(self.L), self.rc, self.rc_lr, self.reach)

    def _recover(self, R, over):
        """After a call at positions R with overflow code over (1: a table, 2: the atoms
        outgrew free space's box, 4: slab halo too narrow, 8: PME local window too narrow,
        16: pair capacity too small, or combinations): widen/replan and return True; False
        if nothing overflowed, or R is not finite (the caller gets the non-finite result)."""
        if not over or not bool(jnp.isfinite(jnp.asarray(R)).all()):
            return False
        if over & 2:
            self._fit(vacuum_size(np.asarray(R, np.float64)))
        if over & 4 and self.halo_H > 0:
            self._halo_H_min = int(math.ceil(self.halo_H * 1.5 / 128.0)) * 128
            self._plan_halo()
            if self.halo_H == 0:
                self._no_halo = True
        if over & 8:
            self._no_pme_win = True
        if over & 16:
            if self.halo_H > 0 and self._pmax_scale < 2.0:
                self._pmax_scale = min(2.0, self._pmax_scale * 1.25)
            else:
                over |= 1
        if over & 1:
            self.widen()
        else:
            if (over & (4 | 16)) and self.cuda_kernels is not None:
                self.cuda_kernels.replan()
            self._build_jit()
        return True

    def recover_unknown_overflow(self):
        """Conservative recovery when an earlier step in a jitted cycle overflowed and its
        exact overflow bit is unavailable (e.g. PySAGES batched trajectory retry)."""
        if self.halo_H > 0:
            self._halo_H_min = int(math.ceil(self.halo_H * 1.5 / 128.0)) * 128
            self._plan_halo()
            if self.halo_H == 0:
                self._no_halo = True
        if self.P >= 2 and not self._no_pme_win:
            self._no_pme_win = True
        if self.halo_H > 0 and self._pmax_scale < 2.0:
            self._pmax_scale = min(2.0, self._pmax_scale * 1.25)
        self.widen()

    # ---- the embedding, per element -----------------------------------------
    def _embed_table(self, zu, counts, total_charge, total_spin):
        p = self.params
        dt = self.dtype

        def cs(pp, psi):
            psi = jnp.asarray(psi, dt)
            qv = pp["Embed_0"]["embedding"][zu]
            bucket = (psi < 0.0).astype(jnp.int32)
            k, v = pp["Embed_1"]["embedding"][bucket], pp["Embed_2"]["embedding"][bucket]
            y = jax.nn.softplus((qv * k).sum(-1) / jnp.sqrt(float(qv.shape[-1])))
            a = psi * y / jnp.sum(counts * y)
            x = a[:, None] * v
            return x + blocks.mlp(pp["Residual_0"], ("layers_0", "layers_1"), jax.nn.silu(x),
                              use_bias=False, final_use_bias=False)
        e = jnp.stack([p["feature_embeddings_0"]["Embed_0"]["embedding"][zu],
                       cs(p["feature_embeddings_1"]["ChargeSpinEmbedSparse_0"], total_charge),
                       cs(p["feature_embeddings_2"]["ChargeSpinEmbedSparse_0"], total_spin)], -1)
        return e.sum(-1) / jnp.sqrt(3.0)

    # ---- per-atom functions ------------------------------------------------------
    def _x_in(self, li, x_tile, elem_tile):
        x0 = self.x0_table[elem_tile]
        return self.params["resid_lambdas"][li] * (x0 if x_tile is None else x_tile) + \
            self.params["x0_lambdas"][li] * x0

    def _mlp_prec_ctx(self):
        if ((self.cuda_kernels is None or self.cuda_kernels.chunk is not None)
                and self.dtype == jnp.float32 and jax.default_backend() == "gpu" and not is_rocm()):
            return jax.default_matmul_precision("TF32_TF32_F32_X3" if not self._in_spmd else "highest")
        return contextlib.nullcontext()

    def _project(self, li, x_in):
        with self._mlp_prec_ctx():
            n = x_in.shape[0]
            if self._W_qkv is not None:
                y = jnp.einsum("hki,nhi->nhk", self._W_qkv[li], x_in.reshape(n, self.nh, -1))
                out = list(jnp.split(y, 5, axis=2))
            else:
                p = self.params[f"layers_{li}"]["attention_block"]
                x1 = x_in.reshape(n, self.nh, -1)
                x2 = x_in.reshape(n, len(self.statics["degrees"]), -1)
                out = [jnp.einsum("hij,nhj->nhi", p["Wq1"], x1), jnp.einsum("hij,nhj->nhi", p["Wk1"], x1),
                       jnp.einsum("hij,nhj->nhi", p["Wv1"], x1), jnp.einsum("hij,nhj->nhi", p["Wq2"], x2),
                       jnp.einsum("hij,nhj->nhi", p["Wk2"], x2)]
            if self.statics["qk_norm"]:
                for i in (0, 1, 3, 4):
                    out[i] = blocks.functional_rms_norm(out[i])
            return [o.reshape(n, -1) for o in out]

    def _project_block(self, li, xb, b):
        """Block b of q1, k1, v1, q2, k2 from block b of the layer input: the projections
        are per head and per degree entry, and head b and degree entry b see the same G
        features."""
        p = self.params[f"layers_{li}"]["attention_block"]
        out = [xb @ p[w][b].T for w in ("Wq1", "Wk1", "Wv1", "Wq2", "Wk2")]
        if self.statics["qk_norm"]:
            for i in (0, 1, 3, 4):
                out[i] = blocks.functional_rms_norm(out[i])
        return out

    def _norm(self, p, x):
        return blocks.functional_rms_norm(x) if self.statics["rms_norm"] else blocks.layer_norm(p, x)

    def ev_cap_attrs(self, li):
        """Layer li's ev soft-cap, as the C++ and CUDA post kernels' attributes."""
        return dict(ev_cap_pre=float(self._ev_cap_pre[li]), ev_cap_post=float(self._ev_cap_post[li]),
                    ev_cap_w=float(self._ev_cap_w))

    def _post(self, li, x1, ev1):
        with self._mlp_prec_ctx():
            p = self.params[f"layers_{li}"]
            x = self._norm(p.get("layer_normalization_1"), x1) if self.statics["ln1"] else x1
            x = x + blocks.mlp(p, ("res_mlp_1_layer_1", "res_mlp_1_layer_2"), jax.nn.silu(x))
            w_s, w_e, b_ex = self._ex_folded[li]
            r_pre, r_post, w = self._ev_cap_pre[li], self._ev_cap_post[li], self._ev_cap_w
            capped = r_pre > 0.0 or r_post > 0.0
            if capped:     # soft_cap_ev before and after the exchange, on the squared norms at hand
                s2 = (ev1 * ev1) @ self._M_ind
                scale = soft_cap_ev_scale(s2, r_pre, w)
                s2 = s2 * (scale * scale)
                l0 = s2 * self.cdeg
            else:
                l0 = (ev1 * ev1) @ self._M_l0
            updates = x @ w_s + l0 @ w_e
            if b_ex is not None:
                updates = updates + b_ex
            x, eu = updates[:, :self.F], updates[:, self.F:]
            g = 1.0 + eu
            if capped:
                g = g * soft_cap_ev_scale((g * g) * s2, r_post, w) * scale
            ev = ev1 * (g @ self._M_rep)
            if self.statics["ln2"]:
                x = self._norm(p.get("layer_normalization_2"), x)
            return x, ev

    def _heads(self, x, z):
        if x.shape[0] == self.n:
            x = self._mine(x)
        if z.shape[0] == self.n:
            z = self._mine(z)
        with self._mlp_prec_ctx():
            return self._heads_inner(x, z)

    def _heads_inner(self, x, z):
        p = self.params
        ep = p["observables_0"]
        pc = ep["electrostatic_energy"]["partial_charges"]
        e_loc = blocks.local_node_energy(ep, x, z, head_index=self.statics["head_index"])
        raw_q = (blocks.mlp(pc, ("charge_dense_regression_vec", "charge_dense_final_vec"), x).squeeze(-1)
                 + pc["Embed_0"]["embedding"][z].squeeze(-1))
        if self.statics["legacy"]:
            # no C6 head: the Hirshfeld ratio h scales alpha, h^2 scales C6
            a0 = blocks.legacy_hirshfeld_head(p["observables_2"], x, z)
            return e_loc, raw_q, a0, a0 * a0
        a0 = blocks.ratio_head(p["observables_2"], ("hirshfeld_ratios_dense_regression",
                                                "hirshfeld_ratios_dense_final"), x, z)
        c6 = blocks.ratio_head(p["observables_3"], ("c6_ratios_dense_regression",
                                                "c6_ratios_dense_final"), x, z)
        return e_loc, raw_q, a0, c6

    # ---- tiles --------------------------------------------------------------------
    def _tile_loop(self, body, carry, T=None):
        """body(start, first_new, carry) over tiles of T rows (default: the engine's tile) of
        this device's rows; the last tile is shifted back to end at its last row, and
        first_new marks where its new atoms begin."""
        T, n, r0 = T or self.tile, self.nl, self._r0
        nt = -(-n // T)

        def step(t, c):
            start = jnp.minimum(t * T, n - T)
            return body(r0 + start, r0 + t * T, c)
        return lax.fori_loop(0, nt, step, carry)

    # ---- several devices: each one's rows, and the exchange between stages ---------------
    @property
    def _r0(self):
        """The first row this device computes (traced inside the per-device program)."""
        if self.P == 1:
            return 0
        return jnp.minimum(lax.axis_index(AXIS) * self.nl, self.n - self.nl)

    def _row_arg(self):
        """The first row this device computes, as the kernels take it."""
        return jnp.reshape(jnp.asarray(self._r0, jnp.int32), (1,))

    def _row_grid(self, warps):
        """(programs, atoms per program) of a row kernel: one atom each, or on ROCm as many as
        keep it under 2^32 threads (atoms_per_program: forced, for tests)."""
        app = self.atoms_per_program or (
            max(1, -(-self.nl // ((2 ** 32 - 1) // (warps * 64) - 1))) if is_rocm() else 1)
        return -(-self.nl // app), app

    def _is_local(self, a):
        """Whether a holds only this device's nl rows (P > 1) rather than all n."""
        return self.P > 1 and a.shape[0] == self.nl

    def _mine(self, a):
        """This device's rows of a (all of a on one device, or already-local nl arrays;
        with halo_H > 0, _plan_halo guarantees nl < nl + 2*halo_H < n)."""
        return a if self.P == 1 or self._is_local(a) else lax.dynamic_slice_in_dim(a, self._r0, self.nl)

    def _add_mine(self, a, v):
        """a with v added to this device's rows (same nl vs n invariant as _mine)."""
        if self.P == 1 or self._is_local(a):
            return a + v.astype(a.dtype)
        return lax.dynamic_update_slice_in_dim(a, (self._mine(a) + v).astype(a.dtype), self._r0, 0)

    def _counted(self, v):
        """v (this device's rows) with the rows the previous device also computes zeroed,
        so that summed over the devices each atom counts once."""
        if self.P == 1:
            return v
        i = self._r0 + jnp.arange(self.nl)
        return jnp.where((i >= lax.axis_index(AXIS) * self.nl).reshape((-1,) + (1,) * (v.ndim - 1)), v, 0)

    def _gather_rows(self, *rows):
        """Full arrays from each device's rows (all-gather; packs same-dtype tuples into one collective)."""
        if self.P == 1:
            return rows
        extra = self.P * self.nl - self.n            # rows the last device shares
        cut = (self.P - 1) * self.nl
        if len(rows) > 1 and all(v.dtype == rows[0].dtype and v.ndim in (1, 2) for v in rows):
            widths = [1 if v.ndim == 1 else v.shape[1] for v in rows]
            packed = jnp.concatenate([v[:, None] if v.ndim == 1 else v for v in rows], axis=1)
            g = lax.all_gather(packed, AXIS, axis=0, tiled=True)
            if extra:
                g = jnp.concatenate([g[:cut], g[cut + extra:]], 0)
            parts = jnp.split(g, np.cumsum(widths[:-1]).tolist(), axis=1)
            return tuple(p[:, 0] if v.ndim == 1 else p for p, v in zip(parts, rows))
        out = []
        for v in rows:
            g = lax.all_gather(v, AXIS, axis=0, tiled=True)
            if extra:
                g = jnp.concatenate([g[:cut], g[cut + extra:]], 0)
            out.append(g)
        return tuple(out)

    def _halo_exchange(self, *rows):
        """Build compact (nl + 2*H, ...) local+halo windows via ring communication on 1D slabs,
        or fall back to full all-gather when slab halo mode is off."""
        if self.P == 1:
            return rows
        H = self.halo_H
        if not H:
            return self._gather_rows(*rows)
        nl, P, extra = self.nl, self.P, self.P * self.nl - self.n
        r = lax.axis_index(AXIS)
        sr0 = jnp.where(r == P - 2, nl - extra - H, nl - H) if extra else nl - H
        sl0 = jnp.where(r == P - 1, extra, 0) if extra else 0
        perm_r = [(i, (i + 1) % P) for i in range(P)]
        perm_l = [(i, (i - 1) % P) for i in range(P)]

        use_a2a = (P == 4) or (P == 8 and H >= _HALO_A2A_P8_MIN_H)

        def _send_lr(pkt_r, pkt_l):
            if P == 2:
                # Both ring neighbors are the same partner (0 <-> 1): coalesce into 1 ppermute!
                recv = lax.ppermute(jnp.concatenate([pkt_r, pkt_l], axis=0), AXIS, perm_r)
                return recv[:pkt_r.shape[0]], recv[pkt_r.shape[0]:]
            if use_a2a and pkt_r.ndim == 1:
                # 1 simultaneous bidirectional all_to_all beats 2 serial ppermutes on NVSwitch.
                buf = jnp.zeros((P, pkt_r.shape[0]), pkt_r.dtype)
                buf = buf.at[(r + 1) % P].set(pkt_r).at[(r - 1) % P].set(pkt_l)
                rec = lax.all_to_all(buf, AXIS, split_axis=0, concat_axis=0, tiled=False)
                return rec[(r - 1) % P], rec[(r + 1) % P]
            return lax.ppermute(pkt_r, AXIS, perm_r), lax.ppermute(pkt_l, AXIS, perm_l)

        # Fast fused exchange path for same-dtype 2D (x, ev) pair
        if len(rows) == 2 and rows[0].ndim == 2 and rows[1].ndim == 2 and rows[0].dtype == rows[1].dtype:
            a, b = rows
            sa_r = lax.dynamic_slice_in_dim(a, sr0, H, axis=0)
            sb_r = lax.dynamic_slice_in_dim(b, sr0, H, axis=0)
            sa_l = lax.dynamic_slice_in_dim(a, sl0, H, axis=0)
            sb_l = lax.dynamic_slice_in_dim(b, sl0, H, axis=0)
            ca, cb = a.shape[1], b.shape[1]
            if use_a2a:
                e_a = H * ca
                pr = jnp.concatenate([sa_r.reshape(-1), sb_r.reshape(-1)])
                pl = jnp.concatenate([sa_l.reshape(-1), sb_l.reshape(-1)])
                lh, rh = _send_lr(pr, pl)
                return (jnp.concatenate([lh[:e_a].reshape(H, ca), a, rh[:e_a].reshape(H, ca)], axis=0),
                        jnp.concatenate([lh[e_a:].reshape(H, cb), b, rh[e_a:].reshape(H, cb)], axis=0))
            lh, rh = _send_lr(jnp.concatenate([sa_r, sb_r], axis=1), jnp.concatenate([sa_l, sb_l], axis=1))
            return (jnp.concatenate([lh[:, :ca], a, rh[:, :ca]], axis=0),
                    jnp.concatenate([lh[:, ca:], b, rh[:, ca:]], axis=0))

        out = []
        for v in rows:
            sr = lax.dynamic_slice_in_dim(v, sr0, H, axis=0)
            sl = lax.dynamic_slice_in_dim(v, sl0, H, axis=0)
            if use_a2a:
                lh, rh = _send_lr(sr.reshape(-1), sl.reshape(-1))
                lh, rh = lh.reshape(sr.shape), rh.reshape(sl.shape)
            else:
                lh, rh = _send_lr(sr, sl)
            out.append(jnp.concatenate([lh, v, rh], axis=0))
        return tuple(out)

    def _gather(self, *arrays):
        """The arrays with every device's rows, everywhere (each device holds valid rows only
        where it computed them)."""
        return self._gather_rows(*map(self._mine, arrays))

    def _sum(self, v):
        return v if self.P == 1 else lax.psum(v, AXIS)

    def _rows_mask(self, start, first_new, T=None):
        return (start + jnp.arange(T or self.tile) >= first_new)[:, None]

    def _map_rows(self, fn, arrays, outs):
        """outs[i][rows] = fn(*arrays[rows])[i] for every tile (new rows only). An input
        that is also an output is read from the loop carry, so the update is in place.
        Arrays with local shape[0] == self.nl (< self.n) are indexed relative to self._r0."""
        T = self.tile
        alias = [next((k for k, o in enumerate(outs) if o is a), None) for a in arrays]

        def row_of(a, start):
            return start - self._r0 if self._is_local(a) else start

        def body(start, first_new, outs):
            src = [outs[k] if k is not None else a for a, k in zip(arrays, alias)]
            tiles = [lax.dynamic_slice_in_dim(a, row_of(a, start), T) if a is not None else None for a in src]
            res = fn(start, *tiles)
            keep = self._rows_mask(start, first_new)
            new = []
            for o, r in zip(outs, res):
                idx = row_of(o, start)
                old = lax.dynamic_slice_in_dim(o, idx, T)
                k = keep if o.ndim == 2 else keep[:, 0]
                new.append(lax.dynamic_update_slice_in_dim(o, jnp.where(k, r.astype(o.dtype), old), idx, 0))
            return tuple(new)
        return self._tile_loop(body, tuple(outs))

    # ---- kernels -------------------------------------------------------------------
    def _passes(self):
        """(channel, projections, first block, blocks) per attention pass: all at once;
        (split) one channel at a time; (blocks) one G-feature block at a time, head b
        and degree entry b together: both read only block b of the layer input."""
        nh = self.nh
        if self.blocks:
            return [(0, (0, 1, 2, 3, 4), b, 1) for b in range(nh)]
        if self.split:
            return [(1, (0, 1, 2), 0, nh), (2, (3, 4), 0, nh)]
        return [(0, (0, 1, 2, 3, 4), 0, nh)]

    def _projections(self, li, x_l, which, block=None):
        """Layer li's projections in ``which`` (None elsewhere), on whole arrays: without an
        autograd tape XLA fuses them with bounded temporaries. (Tile loops writing into
        zero-initialised outputs were worse: XLA hoists every zeros() to the start.) With
        ``block``, that G-feature block of each only."""
        xi = self._x_in(li, x_l, self.elem)
        if block is None:
            out = self._project(li, xi)
        else:
            G = self.G
            out = self._project_block(li, xi[:, block * G:(block + 1) * G], block)
        return [out[k] if k in which else None for k in range(5)]

    def _attend(self, li, x_l, ev_l, pos3, nbr, cnt, pair_pp=None):
        """(x_in + dx, ev + dev) for layer li (plus saved pair tensors when pair_pp is set)."""
        if li == 0 and self._l0 is not None:
            return self._l0.forward(pos3, nbr, cnt)
        if self._pallas_pair is not None and pair_pp is not None:
            return self._pallas_pair.attend(li, x_l, ev_l, pos3, nbr, cnt, pair_pp)
        n, F, dt = self.n, self.F, self.dtype
        p = self.params[f"layers_{li}"]["attention_block"]
        t1v, t1d, t2v, t2d = self._tables_pallas[li]
        sf = lambda name, k: p[f"{name}_layer_{k}"]
        px, py, pz = pos3
        x1, ev1 = None, ev_l + 0.0
        for ch, which, h0, nh in self._passes():
            blk = h0 if self.blocks else None
            if x1 is None:
                qkv = self._projections(li, x_l, which, block=blk)
                # x_in again, as its own buffer for the kernel to add into: aliasing the one
                # the projections read makes XLA insert a copy
                x1 = self._x_in(li, x_l, self.elem)
            else:
                # the next pass's projections only after the previous pass (XLA would make
                # them all up front)
                x_l, x1, ev1 = lax.optimization_barrier((x_l, x1, ev1))
                qkv = self._projections(li, x_l, which, block=blk)
            ref = qkv[which[0]]
            be, warps = self.launch["fwd"]
            progs, app = self._row_grid(warps)
            kern = partial(_att_fwd_kernel, G=self.G, ND=self.nh, MP=self.MP, ZMAX=self.zmax, YS=self.ys,
                           CH=ch, BE=be, H0=h0, NH=nh, N=self.nl, APP=app, KS=self.ks,
                           FAST_MM=self._pallas_fast_mode)
            x1, ev1 = pl.pallas_call(
                kern, grid=(progs,), compiler_params=_cp(warps),
                out_shape=(jax.ShapeDtypeStruct((n, F), dt), jax.ShapeDtypeStruct((n, self.M), dt)),
                input_output_aliases={28: 0, 29: 1},
            )(*[q if q is not None else ref for q in qkv], ev_l, px, py, pz, nbr, cnt, self.z,
              self.rmin, t1v, t1d, t2v, t2d,
              sf("spherical_filter1", 1)["kernel"], sf("spherical_filter1", 1)["bias"],
              sf("spherical_filter1", 2)["kernel"], sf("spherical_filter1", 2)["bias"],
              sf("spherical_filter2", 1)["kernel"], sf("spherical_filter2", 1)["bias"],
              sf("spherical_filter2", 2)["kernel"], sf("spherical_filter2", 2)["bias"],
              self.mdeg, self.cdeg, self._scal_pallas, x1, ev1, self._box(px), self._row_arg())
        return x1, ev1

    def _attention_backward(self, li, x_l, ev, pos3, nbr, cnt, gdx, gdev, g_ev, f3, pair_pp=None, pair_wst=None):
        """(dE/dx_in, dE/dev, forces) after layer li's attention, a tile at a time; the
        projections are made here, one channel at a time if split."""
        if (self._pallas_pair is not None and pair_pp is not None and pair_wst is not None
                and not (li == 0 and self._l0 is not None)):
            return self._pallas_pair.attention_backward(
                li, x_l, ev, pos3, nbr, cnt, gdx, gdev, g_ev, f3, pair_pp, pair_wst)
        # dE/dx_in = gdx + the projections' part. Unsplit it overwrites x_l in place (each
        # tile reads its rows of x_l before writing them; nothing reads x_l after); split,
        # the second pass still projects from x_l, so it gets its own buffer. Layer 0's
        # input is the constant embedding: no projection gradient at all.
        carry = (self._g_xin_start(li, x_l, gdx), g_ev, *f3)
        for pi in range(self._num_passes(li)):
            # not before the previous pass is done (XLA would make both passes' arrays early)
            x_l, carry = lax.optimization_barrier((x_l, carry))
            carry = self._attention_backward_pass(li, pi, None if self._inplace(li) else x_l,
                                                  ev, pos3, nbr, cnt, gdx, gdev, carry)
        return carry

    def _num_passes(self, li):
        """The passes of layer li's attention backward: layer 0 on tables takes one."""
        return 1 if li == 0 and self._l0 is not None else len(self._passes())

    def _inplace(self, li):
        """dE/dx_in overwrites x_l: unsplit (x_l is dead once projected) or a block at a time
        (each pass projects from its own block only)."""
        return li > 0 and (self.blocks or not self.split)

    def _g_xin_start(self, li, x_l, gdx):
        return x_l if self._inplace(li) else (gdx + 0.0 if li > 0 else jnp.zeros((), self.dtype))

    def _attention_backward_pass(self, li, pi, x_l, ev, pos3, nbr, cnt, gdx, gdev, carry):
        """One pass (channel) of _attention_backward. carry = (dE/dx_in, dE/dev, then the NFW
        per-atom sums: force and per-axis virial); in place (x_l None), carry[0] holds x_l until
        each tile overwrites it."""
        if li == 0 and self._l0 is not None:        # nothing below takes layer 0's dE/dx_in, dE/dev
            return self._l0.backward_carry(gdx, gdev, carry, pos3, nbr, cnt)
        n, F, dt, T = self.n, self.F, self.dtype, self.tile
        p = self.params[f"layers_{li}"]["attention_block"]
        t1v, t1d, t2v, t2d = self._tables_pallas[li]
        sf = lambda name, k: p[f"{name}_layer_{k}"]
        px, py, pz = pos3
        meta = dict(G=self.G, ND=self.nh, MP=self.MP, ZMAX=self.zmax, KS=self.ks, FAST_MM=self._pallas_fast_mode)
        shp = jax.ShapeDtypeStruct
        inplace = self._inplace(li)
        ch, which, h0, nh = self._passes()[pi]
        blk = h0 if self.blocks else None
        FP = self.G * nh                               # width of the projection arrays
        cols = slice(0, F) if blk is None else slice(blk * FP, (blk + 1) * FP)
        q1, k1, v1, q2, k2 = self._projections(li, carry[0] if inplace else x_l, which, block=blk)

        def body(start, first_new, carry):
            g_xin, g_ev, *fw = carry
            a0 = jnp.stack([start, first_new]).astype(jnp.int32)
            g = {}
            if ch != 2:
                be, warps = self.launch["bwd_heads"]
                g[0], g[1], g[2], g_ev, fw = pl.pallas_call(
                    partial(_att_bwd_heads_kernel, BE=be, H0=h0, NH=nh, **meta),
                    grid=(T,), compiler_params=_cp(warps),
                    out_shape=(shp((T, FP), dt), shp((T, FP), dt), shp((T, FP), dt), shp((n, self.M), dt),
                               (shp((n,), dt),) * NFW),
                    input_output_aliases={22 + k: 3 + k for k in range(1 + NFW)},    # dE/dev, fw in place
                )(q1, k1, v1, ev, px, py, pz, nbr, cnt, self.z, self.rmin, t1v, t1d,
                  sf("spherical_filter1", 1)["kernel"], sf("spherical_filter1", 1)["bias"],
                  sf("spherical_filter1", 2)["kernel"], sf("spherical_filter1", 2)["bias"],
                  self.mdeg, self.cdeg, gdx, self._scal_pallas, a0, g_ev, tuple(fw), self._box(px))
            if ch != 1:
                be, warps = self.launch["bwd_degrees"]
                g[3], g[4], g_ev, fw = pl.pallas_call(
                    partial(_att_bwd_degrees_kernel, BE=be, H0=h0, NH=nh, YS=self.ys, **meta),
                    grid=(T,), compiler_params=_cp(warps),
                    out_shape=(shp((T, FP), dt), shp((T, FP), dt), shp((n, self.M), dt), (shp((n,), dt),) * NFW),
                    input_output_aliases={22 + k: 2 + k for k in range(1 + NFW)},    # dE/dev, fw in place
                )(q2, k2, ev, px, py, pz, nbr, cnt, self.z, self.rmin, t2v, t2d,
                  sf("spherical_filter2", 1)["kernel"], sf("spherical_filter2", 1)["bias"],
                  sf("spherical_filter2", 2)["kernel"], sf("spherical_filter2", 2)["bias"],
                  self.mdeg, self.cdeg, self.par, gdev, self._scal_pallas, a0, g_ev, tuple(fw), self._box(px))
            if li > 0:
                rows = lax.dynamic_slice_in_dim(g_xin if inplace else x_l, start, T)
                xt = self._x_in(li, rows, lax.dynamic_slice_in_dim(self.elem, start, T))[:, cols]
                if blk is None:
                    _, vjp = jax.vjp(lambda xx: [self._project(li, xx)[k] for k in which], xt)
                else:
                    _, vjp = jax.vjp(lambda xx: [self._project_block(li, xx, blk)[k] for k in which], xt)
                (gx,) = vjp([g[k] for k in which])
                keep = self._rows_mask(start, first_new)
                old = lax.dynamic_slice_in_dim(g_xin, start, T)
                gdx_t = lax.dynamic_slice_in_dim(gdx, start, T)
                if blk is None:
                    new = (gdx_t if inplace else old) + gx
                else:
                    # this block's columns only: the others are other passes'
                    new = old.at[:, cols].set(gdx_t[:, cols] + gx)
                g_xin = lax.dynamic_update_slice_in_dim(g_xin, jnp.where(keep, new, old), start, 0)
            return (g_xin, g_ev, *fw)
        return self._tile_loop(body, carry)

    def build_grid(self, pos3):
        """The cell grid: atoms in cell order, where each cell starts, each atom's cell."""
        nx, ny, nz = self.nc
        px = pos3[0]
        L = self._box(px)
        if L.shape[0] == 3:
            w = _wrap(jnp.stack(pos3, -1), L) * (jnp.asarray(self.nc, px.dtype) / L)
        else:
            w = jnp.stack(_fractional(_wrapped(pos3, tuple(L)), tuple(L)), -1) * jnp.asarray(self.nc, px.dtype)
        cell = jnp.clip(jnp.floor(w).astype(jnp.int32), 0, jnp.asarray(self.nc, jnp.int32) - 1)
        cell_of = (cell[:, 2] * ny + cell[:, 1]) * nx + cell[:, 0]
        order = jnp.argsort(cell_of).astype(jnp.int32)
        cell_start = jnp.searchsorted(cell_of[order], jnp.arange(nx * ny * nz + 1, dtype=jnp.int32)).astype(jnp.int32)
        return order, cell_start, cell_of

    def build(self, pos3):
        n, (nx, ny, nz) = self.n, self.nc
        px, py, pz = pos3
        order, cell_start, cell_of = self.build_grid(pos3)
        # rows of other devices' atoms are left unwritten (never read here)
        progs, app = self._row_grid(1)
        # one warp, one wavefront on ROCm (as measured)
        nbr, cnt = pl.pallas_call(
            partial(_ell_kernel, NX=nx, NY=ny, NZ=nz, K=self.K, BLE=16, N=self.nl, APP=app, KS=self.ks),
            grid=(progs,),
            compiler_params=_cp(1),
            out_shape=(jax.ShapeDtypeStruct((n, self.K), jnp.int32), jax.ShapeDtypeStruct((n,), jnp.int32)),
        )(px, py, pz, order, cell_start, cell_of, self.geo, self._box(px), self._row_arg())
        return order, cell_start, cell_of, nbr, cnt

    # ---- energy and forces ---------------------------------------------------------
    # ---- the pieces of one force call ---------------------------------------------
    def _pos3(self, R):
        """x, y, z columns: float64 positions stay float64 (with a float32 model: mixed
        precision, the displacements formed in float64), others become the model dtype."""
        R = R if R.dtype == jnp.float64 else R.astype(self.dtype)
        if self.images:
            # over the periodic images each pair's shift is the image's in boxes, so every
            # kernel takes the same positions wrapped strictly into [0, L)
            if self.tilted and jax.config.jax_enable_x64:
                R = R.astype(jnp.float64)         # as the CUDA kernels wrap them
            L = self._box(R[:, 0])
            if L.shape[0] == 6:
                return tuple(_wrapped((R[:, 0], R[:, 1], R[:, 2]), tuple(L)))
            R = _wrap(R, L)
        return (R[:, 0], R[:, 1], R[:, 2])

    def _box(self, px):
        """The box: traced inside the jitted programs (an argument of each), so a new box
        (set_box) needs no compile."""
        return (self.box if self._Lt is None else self._Lt).astype(px.dtype)

    def _layer_forward(self, li, x, ev, pos3, nbr, cnt, pair_pp=None):
        """Layer li: (x', ev'), plus its attention output (and pair_wst if pair_pp) with keep_attention."""
        att = (self._attend(li, x, ev, pos3, nbr, cnt, pair_pp=pair_pp)
               if pair_pp is not None else self._attend(li, x, ev, pos3, nbr, cnt))
        if len(att) == 3:
            x1, ev1, pair_wst = att
        else:
            x1, ev1 = att
            pair_wst = None
        kept = ((x1, ev1, pair_wst) if pair_wst is not None else (x1, ev1)) if self.keep_attention else ()

        # per atom, in tiles, in place (same shapes in and out, so no fresh buffers):
        # whole-array, its norms and MLP hidden layers are live together
        def post(start, x_t, e_t):
            return self._post(li, x_t, e_t)
        x2, ev2 = self._map_rows(post, [x1, ev1], [x1, ev1])
        if li < self.statics["num_layers"] - 1:
            x2, ev2 = self._gather(x2, ev2)          # the next layer reads the neighbours' rows
        return (x2, ev2) + kept

    def _head_tail(self, x, e_atom, gq, ga0, gc6, pos3):
        """Reduce total energy and mean charge gradient (in float64 when positions are float64)
        and run the heads' backward."""
        px = pos3[0]
        acc = jnp.promote_types(e_atom.dtype, px.dtype)
        e_loc_s = self._counted(self._mine(e_atom)).astype(acc).sum()
        gq_loc_s = self._counted(self._mine(gq)).astype(acc).sum()
        if self.P > 1:
            totals = self._sum(jnp.stack([e_loc_s, gq_loc_s]))
            energy, g_mean = totals[0], (totals[1] / self.n).astype(gq.dtype)
        else:
            energy, g_mean = e_loc_s, (gq_loc_s / self.n).astype(gq.dtype)
        return energy, self._head_backward(x, gq - g_mean, ga0, gc6)

    def _head(self, x, pos3, nb):
        """Repulsion, heads, long range and the heads' backward: (energy, dE/dx, forces so
        far, most long-range partners of any atom)."""
        e_atom, raw_q, a0, c6, f3 = self._head_local(x, pos3, nb)
        q = self._equilibrated(raw_q)
        e_atom, gq, ga0, gc6, f3, most = self._long_range(pos3, nb[:3], q, a0, c6, e_atom, f3)
        if self.pme_el or self.pme_disp:
            e_atom, gq, gc6, f3 = self._pme_terms(pos3, q, c6, e_atom, gq, gc6, f3)
        energy, g_x = self._head_tail(x, e_atom, gq, ga0, gc6, pos3)
        return energy, g_x, f3, most

    def _pme_self_bg(self, q, c6, L):
        """Purely local Ewald self + background energy and (dE/dq, dE/dc6) from PME.
        Shares ``_pme_self_bg_terms`` with ``_pme_part`` and ``_pme_terms`` (zero mesh/FFT cost).
        Supports both full (n,) and P > 1 local (nl,) charge/c6 arrays."""
        dt = self.dtype
        is_loc = self.P > 1 and self._is_local(q)
        z0 = jnp.zeros_like(q)
        e_sb, gq_sb, gc6_sb = z0, z0, z0
        vol = jnp.asarray(L[0]) * L[1] * L[2]
        has_el = self._pme_el_sb is not None
        has_dp = self._pme_dp_sb is not None
        if has_dp:
            zl = self._mine(self.z) if is_loc else self.z
            c6f = self.c6tab[zl - 1]
            qd = jnp.sqrt(jnp.maximum(c6f * c6, 0.0))
        else:
            c6f = qd = None
        if is_loc:
            if has_el and has_dp:
                W_both = self._sum(jnp.stack([self._counted(q).sum(), self._counted(qd).sum()]))
                W_el, W_dp = W_both[0], W_both[1]
            elif has_el:
                W_el, W_dp = self._sum(self._counted(q).sum()), None
            elif has_dp:
                W_el, W_dp = None, self._sum(self._counted(qd).sum())
            else:
                W_el = W_dp = None
        else:
            W_el = q.sum() if has_el else None
            W_dp = qd.sum() if has_dp else None
        if has_el:
            c_self, c_bg = self._pme_el_sb
            _, e_el, gq_sb, _ = _pme_self_bg_terms(
                q, W_el, (1.0 / vol).astype(dt), c_self, c_bg, ASE_UNITS["ke"])
            e_sb = e_sb + e_el
        if has_dp:
            c_self, c_bg = self._pme_dp_sb
            bohr, hartree = ASE_UNITS["bohr"], ASE_UNITS["hartree"]
            _, e_dp, gqd_sb, _ = _pme_self_bg_terms(
                qd, W_dp, ((bohr ** 3) / vol).astype(dt), c_self, c_bg, -hartree)
            e_sb = e_sb + e_dp
            dq = jnp.where(qd > 0.0, c6f / (2.0 * jnp.where(qd > 0.0, qd, 1.0)), 0.0)
            gc6_sb = gqd_sb * dq
        return e_sb, gq_sb, gc6_sb

    def _check_respa_supported(self):
        if self.P > 1 and self.cuda_kernels is None:
            raise ValueError("multi-GPU r-RESPA requires CUDA kernels")
        if self.cuda_kernels is not None and self.cuda_kernels.chunk is not None:
            raise ValueError("r-RESPA requires non-chunked mode (per-pair data kept in memory)")

    def _head_respa(self, x, pos3, nb, mf, slow_weight, move_self_bg=True):
        """Symplectic single-VJP r-RESPA head (single-GPU and multi-GPU):
        - slow_weight == 0: E_fast = E_SR + E_self_bg + sum_i mf(Z_i).(q, a0, c6)_i (NO LR, NO PME;
          on P > 1 skips the (n, 3) all-gather of (raw_q, a0, c6) completely).
        - slow_weight == n: returns exact physical E_total and exact F_fast + n * F_slow in ONE GNN backward."""
        L = self._box(pos3[0])
        if slow_weight == 0:
            e_sr, raw_q, a0, c6, f3_sr = self._head_local(x, pos3, nb, gather_obs=False)
            q = self._equilibrated(raw_q)
            if move_self_bg:
                e_sb, gq_sb, gc6_sb = self._pme_self_bg(q, c6, L)
            else:
                z0 = jnp.zeros_like(q)
                e_sb, gq_sb, gc6_sb = z0, z0, z0
            is_loc = self.P > 1 and self._is_local(q)
            zi = (self._mine(self.z) if is_loc else self.z) - 1
            pq, pa0, pc6 = mf[0][zi], mf[1][zi], mf[2][zi]
            e_out = self._add_mine(e_sr, e_sb + pq * q + pa0 * a0 + pc6 * c6)
            gq, ga0, gc6, f3 = gq_sb + pq, pa0, gc6_sb + pc6, f3_sr
            most = jnp.zeros((), jnp.int32)
        else:
            e_sr, raw_q, a0, c6, f3_sr = self._head_local(x, pos3, nb, gather_obs=True)
            q = self._equilibrated(raw_q)
            w = float(slow_weight)
            z0 = jnp.zeros((self.n,), self.dtype)
            f3_zero = self._fw_zeros() if isinstance(f3_sr, tuple) else jnp.zeros_like(f3_sr)
            e_lr, gq_lr, ga0_lr, gc6_lr, f3_lr, most = self._long_range(
                pos3, nb[:3], q, a0, c6, z0, f3_zero)
            if self.pme_el or self.pme_disp:
                e_lr, gq_lr, gc6_lr, f3_lr = self._pme_terms(pos3, q, c6, e_lr, gq_lr, gc6_lr, f3_lr)
            lr_loc = self.P > 1 and self._is_local(gq_lr)
            if move_self_bg:
                _, gq_sb, gc6_sb = self._pme_self_bg(q, c6, L)
                if lr_loc:
                    gq_sb, gc6_sb = self._mine(gq_sb), self._mine(gc6_sb)
            else:
                gq_sb = gc6_sb = jnp.zeros_like(gq_lr)
            zi = (self._mine(self.z) if lr_loc else self.z) - 1
            pq, pa0, pc6 = mf[0][zi], mf[1][zi], mf[2][zi]
            gq_fast = gq_sb + pq
            ga0_fast = pa0
            gc6_fast = gc6_sb + pc6
            e_out = e_sr + e_lr
            gq = gq_fast + w * (gq_lr - gq_fast)
            ga0 = ga0_fast + w * (ga0_lr - ga0_fast)
            gc6 = gc6_fast + w * (gc6_lr - gc6_fast)
            f3 = (tuple(a + w * b for a, b in zip(f3_sr, f3_lr))
                  if isinstance(f3_sr, tuple) else (f3_sr + w * f3_lr))
        energy, g_x = self._head_tail(x, e_out, gq, ga0, gc6, pos3)
        return energy, g_x, f3, most

    def _run_layers(self, pos3, nbr, cnt, pair_pp, upto, saved=None, n_ev0=None):
        """Run layers 0..upto-1 forward, optionally recording saved intermediates for backward."""
        x, ev = None, jnp.zeros((self.n if n_ev0 is None else n_ev0, self.M), self.dtype)
        for li in range(upto):
            out = (self._layer_forward(li, x, ev, pos3, nbr, cnt, pair_pp=pair_pp)
                   if self._pallas_pair is not None else self._layer_forward(li, x, ev, pos3, nbr, cnt))
            if saved is not None:
                saved.append((x, ev) + tuple(out[2:]))
            x, ev = out[:2]
        return x, ev

    def _rep(self, tree):
        """Replicate a pytree across this engine's device mesh when P > 1."""
        if self.device_mesh is None:
            return tree
        return jax.device_put(tree, NamedSharding(self.device_mesh, _SPEC_REP))

    def respa_mean_field(self, R, L=None, move_self_bg=True):
        """Compute fixed per-species mean-field potentials (phi_q, phi_a0, phi_c6) [zmax]
        from a single forward evaluation at R for exact symplectic r-RESPA splitting."""
        self._check_respa_supported()
        R_arr = self._rep(_turned(jnp.asarray(R), self._rot))
        L_arr = self._rep(self.box if L is None else jnp.asarray(L, self.box.dtype))
        acc = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
        zmax = self.zmax

        def _make_eval():
            def _eval_body(R_in, L_in, z_in, elem_in):
                ck = self.cuda_kernels
                kept_mgpu = (self.P > 1) and (ck is not None) and (ck.chunk is None)
                n_ev0 = (self.nl + 2 * self.halo_H) if (kept_mgpu and self.halo_H) else self.n
                Rs, z, elem = R_in, z_in, elem_in
                if self.sort_atoms:
                    if ck is not None:
                        _, Rs, z, elem = ck.slab_sort(R_in, L_in, z, elem)
                    else:
                        _, Rs, z, elem = _sorted(R_in, L_in.astype(R_in.dtype), z, elem)
                with self._atoms(z, elem, L_in):
                    try:
                        pos3 = self._pos3(Rs)
                        nb = self.build(pos3)
                        nbr, cnt = nb[3], nb[4]
                        pair_pp = self._pallas_pair.prep(pos3, nbr, cnt) if self._pallas_pair is not None else None
                        x, _ = self._run_layers(pos3, nbr, cnt, pair_pp, self.statics["num_layers"], None, n_ev0)
                        _, raw_q, a0, c6, _ = self._head_local(x, pos3, nb)
                        q = self._equilibrated(raw_q)
                        z0 = jnp.zeros((self.n,), self.dtype)
                        e_lr, gq_lr, ga0_lr, gc6_lr, f3_lr, most = self._long_range(
                            pos3, nb[:3], q, a0, c6, z0, self._fw_zeros())
                        if self.pme_el or self.pme_disp:
                            _, gq_lr, gc6_lr, _ = self._pme_terms(pos3, q, c6, e_lr, gq_lr, gc6_lr, f3_lr)
                        lr_loc = self.P > 1 and self._is_local(gq_lr)
                        if move_self_bg:
                            _, gq_sb, gc6_sb = self._pme_self_bg(q, c6, self._box(pos3[0]))
                            if lr_loc:
                                gq_sb, gc6_sb = self._mine(gq_sb), self._mine(gc6_sb)
                        else:
                            gq_sb = gc6_sb = jnp.zeros_like(gq_lr)
                        gq_net = self._counted(self._mine(gq_lr - gq_sb)).astype(acc)
                        ga0_net = self._counted(self._mine(ga0_lr)).astype(acc)
                        gc6_net = self._counted(self._mine(gc6_lr - gc6_sb)).astype(acc)
                        w_cnt = self._counted(jnp.ones((self.nl,), acc))
                        zi = self._mine(z) - 1
                        s_cnt = jnp.zeros((zmax,), acc).at[zi].add(w_cnt)
                        s_gq = jnp.zeros((zmax,), acc).at[zi].add(gq_net)
                        s_ga0 = jnp.zeros((zmax,), acc).at[zi].add(ga0_net)
                        s_gc6 = jnp.zeros((zmax,), acc).at[zi].add(gc6_net)
                        tables = (jnp.max(self._mine(cnt)) > self.K) | (most > self.maxh)
                        halo_ov = ck._halo_over if (ck is not None and ck._halo_over is not None) else jnp.zeros((), jnp.int32)
                        pme_ov = ck._pme_over if (ck is not None and ck._pme_over is not None) else jnp.zeros((), jnp.int32)
                        pair_ov = (ck._pair_over & (halo_ov == 0)) if (ck is not None and ck._pair_over is not None) else jnp.zeros((), bool)
                        flags = jnp.stack([tables.astype(acc), self._outgrown(Rs).astype(acc),
                                           (halo_ov > 0).astype(acc), (pme_ov > 0).astype(acc),
                                           pair_ov.astype(acc)])
                        if self.P > 1:
                            packed = self._sum(jnp.concatenate([s_cnt, s_gq, s_ga0, s_gc6, flags]))
                            s_cnt = packed[0:zmax]
                            s_gq = packed[zmax:2 * zmax]
                            s_ga0 = packed[2 * zmax:3 * zmax]
                            s_gc6 = packed[3 * zmax:4 * zmax]
                            flags = packed[4 * zmax:]
                        over = ((flags[0] > 0).astype(jnp.int32) + 2 * (flags[1] > 0).astype(jnp.int32)
                                + 4 * (flags[2] > 0).astype(jnp.int32) + 8 * (flags[3] > 0).astype(jnp.int32)
                                + 16 * (flags[4] > 0).astype(jnp.int32))
                        denom = jnp.maximum(s_cnt, 1.0)
                        mf = ((s_gq / denom).astype(self.dtype),
                              (s_ga0 / denom).astype(self.dtype),
                              (s_gc6 / denom).astype(self.dtype))
                        return mf, over
                    finally:
                        if ck is not None:
                            ck.clear()

            if self.P > 1:
                sm = jax.shard_map(_eval_body, mesh=self.device_mesh,
                                   in_specs=(_SPEC_REP,) * 4, out_specs=(_SPEC_REP, _SPEC_REP), check_vma=False)
                return jax.jit(lambda R_in, L_in: sm(R_in, L_in, self.z, self.elem))
            return jax.jit(lambda R_in, L_in: _eval_body(R_in, L_in, self.z, self.elem))

        for _ in range(MAX_REBUILDS + 1):
            mf, over = _make_eval()(R_arr, L_arr)
            if not self._recover(R_arr, int(over)):
                return mf
        raise RuntimeError(f"Flash: overflowed again after {MAX_REBUILDS} rebuilds in respa_mean_field")

    def _skin_layout(self, skin):
        if self.cuda_kernels is None or self.cuda_kernels.chunk is not None:
            raise SkinLayoutError("Verlet neighbor-list skin requires non-chunked CUDA kernels")
        if self.ks > 0:
            raise SkinLayoutError("Verlet neighbor-list skin requires minimum-image boxes (ks == 0)")
        rc_skin = float(self.rc) + float(skin)
        box_lo = widths(self.L_lo)
        if min(box_lo) < 3.0 * rc_skin:
            raise SkinLayoutError(f"box min width {min(box_lo):.2f} A < 3 * (rc + skin) = {3.0 * rc_skin:.2f} A")
        nc_skin = tuple(max(3, int(math.floor(v / rc_skin))) for v in box_lo)
        K_skin = max(self.K, ((int(math.ceil(self.K * ((rc_skin / self.rc) ** 3) * 1.15)) + 31) // 32) * 32)
        if K_skin > 512:
            raise SkinLayoutError(f"K_skin={K_skin} exceeds EllSort 512 SMEM limit; reduce skin")
        return rc_skin, K_skin, nc_skin

    def _vl_specs(self):
        sh = PartitionSpec(AXIS)
        return (_SPEC_REP, _SPEC_REP, _SPEC_REP, _SPEC_REP, sh, sh, _SPEC_REP)

    def verlet_init(self, R, L=None, skin=0.8):
        """Build initial exact Verlet skin cache state for jitted MD loops (single or multi-GPU).
        R and L are ``_energy_forces``'s; the cache holds the kernels' frame."""
        L_arr = self.box if L is None else jnp.asarray(L, self.box.dtype)
        R = _turned(jnp.asarray(R), self._rot)
        rc_skin, K_skin, nc_skin = self._skin_layout(skin)
        # On multi-GPU halo mode, check and widen halo width to cover rc + skin so frozen-sort
        # drift stays inside the halo; fail without mutating the engine if the wider halo won't fit.
        if self.P > 1 and self.halo_H > 0 and self.halo_axis >= 0:
            slab_w = self.L_lo[self.halo_axis] / self.P
            H_need = int(math.ceil((self.nl * (rc_skin / slab_w) * _HALO_MARGIN + _HALO_MIN_PAD) / 128.0)) * 128
            if H_need > self.halo_H:
                extra = self.P * self.nl - self.n
                if not (H_need + extra <= self.nl and self.nl + 2 * H_need < int(_HALO_MAX_FRAC * self.n)):
                    raise SkinLayoutError(
                        f"Verlet skin {skin:g} A needs halo H={H_need} which exceeds slab limit "
                        f"(nl={self.nl}, n={self.n}); reduce skin")
                old_hmin = self._halo_H_min
                self._halo_H_min = max(old_hmin, H_need)
                self._plan_halo()
                self.cuda_kernels.replan()
                if self.cuda_kernels.chunk is not None:
                    self._halo_H_min = old_hmin
                    self._plan_halo()
                    self.cuda_kernels.replan()
                    raise SkinLayoutError(
                        f"Verlet skin {skin:g} A wider halo H={H_need} exceeds non-chunked memory; reduce skin")
                self._build_jit()
        ck = self.cuda_kernels

        def _init_body(R_in, L_in, z_in, elem_in):
            if self.sort_atoms:
                perm, Rs, z_s, elem_s = ck.slab_sort(R_in, L_in, z_in, elem_in)
            else:
                perm, Rs, z_s, elem_s = jnp.arange(self.n, dtype=jnp.int32), R_in, z_in, elem_in
            nbr_skin, cnt_skin = ck.build_skin(self._pos3(Rs), rc_skin, K_skin, nc_skin, L_in)
            return (Rs.astype(jnp.float64), perm, z_s, elem_s, nbr_skin, cnt_skin, L_in.astype(jnp.float64))

        if self.P > 1:
            sm = jax.shard_map(_init_body, mesh=self.device_mesh,
                               in_specs=(_SPEC_REP,) * 4, out_specs=self._vl_specs(), check_vma=False)
            return jax.jit(lambda R_in, L_in: sm(R_in, L_in, self.z, self.elem))(
                self._rep(R), self._rep(L_arr))

        return jax.jit(lambda R_in, L_in: _init_body(R_in, L_in, self.z, self.elem))(R, L_arr)

    def _eval_verlet(self, R, L, vl_state, *, skin=0.8, head_fn=None, head_args=(), need_lr=True):
        """Exact Verlet-skin energy/forces/strain evaluation inside jax.jit (single or multi-GPU):
        rebuilds spatial sort + skin list only when 2*max||dR|| + box_drift >= skin,
        otherwise filters cached sorted skin list to exact r < rc without re-sorting."""
        L = self.box if L is None else L
        R = _turned(R, self._rot)
        rc_skin, K_skin, nc_skin = self._skin_layout(skin)
        ck = self.cuda_kernels

        def _body(R_in, L_in, vl_in, z_in, elem_in, *hargs):
            if self.P == 1:
                Rs, vl_new = ck.verlet_step(
                    R_in, L_in, z_in, elem_in, vl_in, rc_skin, skin, K_skin, nc_skin, self.sort_atoms)
            else:
                # Multi-GPU keeps the JAX skin check because the rebuild decision is a cross-rank
                # lax.pmax reduction over rank-local rows (_mine) and slab_sort uses halo_axis.
                R_ref_s, perm0, z_s0, elem_s0, nbr_s0, cnt_s0, L_ref = vl_in
                L64 = L_in.astype(jnp.float64)
                Rs_cached = R_in[perm0] if self.sort_atoms else R_in
                R_cur_l = self._mine(Rs_cached).astype(jnp.float64)
                R_ref_l = self._mine(R_ref_s)
                ds = R_cur_l / L64 - R_ref_l / L_ref
                ds = ds - jnp.floor(ds + 0.5)
                dR = ds * L64
                max_dr = jnp.sqrt(jnp.max(jnp.sum(dR * dR, axis=-1)))
                box_drift = rc_skin * jnp.max(jnp.abs(L64 / L_ref - 1.0))
                need_rebuild = (2.0 * max_dr + box_drift) >= float(skin)
                need_rebuild = lax.pmax(need_rebuild.astype(jnp.int32), AXIS) > 0

                def rebuild(_):
                    if self.sort_atoms:
                        perm, Rs, z_s, elem_s = ck.slab_sort(R_in, L_in, z_in, elem_in)
                    else:
                        perm, Rs, z_s, elem_s = jnp.arange(self.n, dtype=jnp.int32), R_in, z_in, elem_in
                    nbr_s, cnt_s = ck.build_skin(self._pos3(Rs), rc_skin, K_skin, nc_skin, L64)
                    return Rs, (Rs.astype(jnp.float64), perm, z_s, elem_s, nbr_s, cnt_s, L64)

                def reuse(_):
                    return Rs_cached, vl_in

                Rs, vl_new = lax.cond(need_rebuild, rebuild, reuse, None)
            _, perm, z_s, elem_s, nbr_skin, cnt_skin, _ = vl_new
            skin_over = jnp.max(cnt_skin) > K_skin
            with self._atoms(z_s, elem_s, L_in):
                e, f_out, over, w = self._energy_forces_rows(
                    Rs, perm=(perm if self.sort_atoms else None), head_fn=head_fn, head_args=hargs,
                    nb_fn=lambda pos3: ck.build_from_skin(pos3, nbr_skin, cnt_skin, need_lr=need_lr),
                    extra_tables=skin_over)
            return e, f_out, over, w, vl_new

        if self.P > 1:
            vls = self._vl_specs()
            sm = jax.shard_map(
                _body, mesh=self.device_mesh,
                in_specs=(_SPEC_REP, _SPEC_REP, vls, _SPEC_REP, _SPEC_REP) + (_SPEC_REP,) * len(head_args),
                out_specs=(_SPEC_REP, _SPEC_REP, _SPEC_REP, _SPEC_REP, vls), check_vma=False)
            return sm(R, L, vl_state, self.z, self.elem, *head_args)
        e, f, over, w, vl_new = _body(R, L, vl_state, self.z, self.elem, *head_args)
        return e, _turned(f, self._rot, back=True), over, w, vl_new             # (a rotation: one device)

    def verlet_fn(self, skin=0.8):
        """Return jitted eval_vl(R, L, vl_state) -> (energy, forces, overflow, strain, vl_state)."""
        self._skin_layout(skin)
        return jax.jit(lambda R, L, vl: self._eval_verlet(R, L, vl, skin=skin, need_lr=True))

    def respa_fns(self, n_respa=4, move_self_bg=True, skin=None):
        """Return jitted (eval_fast, eval_combined) for single-VJP symplectic r-RESPA-n.
        With ``skin=None`` both take ``(R, L, mf, perm=None)`` and return
        ``(energy, forces, overflow, strain)``. With ``skin`` (Å) both take ``(R, L, mf, vl)``
        and return ``(energy, forces, overflow, strain, vl)`` (fast steps also skip LR grid)."""
        self._check_respa_supported()
        hf_fast = lambda x, pos3, nb, mf: self._head_respa(x, pos3, nb, mf, 0, move_self_bg=move_self_bg)
        hf_comb = lambda x, pos3, nb, mf: self._head_respa(x, pos3, nb, mf, n_respa, move_self_bg=move_self_bg)
        if skin is not None:
            self._skin_layout(skin)
            eval_fast = jax.jit(
                lambda R, L, mf, vl: self._eval_verlet(
                    R, L, vl, skin=skin, need_lr=False, head_fn=hf_fast, head_args=(mf,)))
            eval_comb = jax.jit(
                lambda R, L, mf, vl: self._eval_verlet(
                    R, L, vl, skin=skin, need_lr=True, head_fn=hf_comb, head_args=(mf,)))
            return eval_fast, eval_comb
        eval_fast = jax.jit(
            lambda R, L, mf, perm=None: self._energy_forces(
                R, L, perm=perm, head_fn=hf_fast, head_args=(mf,)))
        eval_comb = jax.jit(
            lambda R, L, mf, perm=None: self._energy_forces(
                R, L, perm=perm, head_fn=hf_comb, head_args=(mf,)))
        return eval_fast, eval_comb

    def respa_verlet_fns(self, n_respa=4, skin=0.8, move_self_bg=True):
        """Alias for ``respa_fns(n_respa=n_respa, move_self_bg=move_self_bg, skin=skin)``."""
        return self.respa_fns(n_respa=n_respa, move_self_bg=move_self_bg, skin=skin)

    def _equilibrated(self, raw_q):
        """The charges from the heads' raw ones: their sum moved to the total charge."""
        acc = jnp.float64 if jax.config.jax_enable_x64 else raw_q.dtype
        if self.P > 1 and self._is_local(raw_q):
            q_sum = self._sum(self._counted(raw_q).astype(acc).sum())
        else:
            q_sum = raw_q.astype(acc).sum()
        return raw_q + ((self.total_charge - q_sum) / self.n).astype(raw_q.dtype)

    def _head_local(self, x, pos3, nb, *, gather_obs=True):
        """Repulsion and heads: per-atom energy without the long range, raw charge, a0 and
        c6 ratios (every atom's when gather_obs=True, else local rows on P > 1), and the
        repulsion's forces."""
        n, dt = self.n, self.dtype
        nbr, cnt = nb[3], nb[4]
        px, py, pz = pos3
        shp = jax.ShapeDtypeStruct
        nkp = int(2 ** math.ceil(math.log2(self.nk)))
        warps = _warps(NUM_WARPS)
        progs, app = self._row_grid(warps)
        e_atom, fw = pl.pallas_call(
            partial(_sr_kernel, ZMAX=self.zmax, NK=self.nk, NKP=nkp, N=self.nl, APP=app, KS=self.ks),
            grid=(progs,), compiler_params=_cp(warps),
            out_shape=(shp((n,), dt), (shp((n,), dt),) * NFW),
            input_output_aliases={9 + k: 1 + k for k in range(NFW)},
        )(px, py, pz, self.z, nbr, cnt, self.rep_a, self.rep_b, self.sr_scal, self._fw_zeros(), self._box(px),
          self._row_arg())
        e_loc, raw_q, a0, c6 = self._heads(x, self.z)
        if gather_obs:
            raw_q, a0, c6 = self._gather_rows(raw_q, a0, c6)
        return self._add_mine(e_atom, e_loc), raw_q, a0, c6, fw

    def _fw_zeros(self):
        """The NFW per-atom sums (force, per-axis virial) the pair kernels add to, zero."""
        return tuple(jnp.zeros((self.n,), self.dtype) for _ in range(NFW))

    def _long_range(self, pos3, grid, q, a0, c6, e_atom, f3):
        """Electrostatics and dispersion over the cell grid: e_atom and forces added to,
        dE/d(q, a0, c6) per atom, the most partners of any atom."""
        n, dt = self.n, self.dtype
        if not (self.elec or self.disp):
            z0 = jnp.zeros((n,), dt)
            return e_atom, z0, z0, z0, f3, jnp.zeros((), jnp.int32)
        if dt == jnp.float32 and self.P == 1 and not self.images and not self.tilted:
            from . import pallas_pair
            out = pallas_pair.lr_newton(self, pos3, grid, q, a0, c6, e_atom, f3)
            if out is not None:
                return out
        order, cell_start, cell_of = grid
        px, py, pz = pos3
        shp = jax.ShapeDtypeStruct
        # two warps, two wavefronts on ROCm (as measured)
        nprog = min(self.lr_programs, self.nl)
        scratch = jnp.zeros((nprog, self.maxh), jnp.int32)
        # each partner's periodic image where the box is under 2 x the reach (one column
        # unused where not)
        image = jnp.zeros((nprog, self.maxh if self.images else 1), jnp.int32)
        e_atom, gq, ga0, gc6, fw, _, most, _ = pl.pallas_call(
            partial(_lr_kernel, N=self.nl, NX=self.nc[0], NY=self.nc[1], NZ=self.nc[2], KC=self.kc,
                    MAXH=self.maxh, ELEC=self.elec, DISP=self.disp, DPME=self.pme_disp is not None,
                    FAR=self.r_tab < self.reach, EL_SWITCH=self.reach > 0.45 * self.rc_lr,
                    DISP_SWITCH=self.reach > self.rc_lr - self.statics["dispersion_energy_cutoff_lr_damping"],
                    IMG=self.images),
            grid=(nprog,), compiler_params=_cp(2),
            out_shape=(shp((n,), dt),) * 4 + ((shp((n,), dt),) * NFW, shp((nprog, self.maxh), jnp.int32),
                                             shp((nprog,), jnp.int32), shp(image.shape, jnp.int32)),
            # e_atom, the NFW sums and the scratch rows in place
            input_output_aliases={15: 0, **{16 + k: 4 + k for k in range(NFW)}, 16 + NFW: 4 + NFW,
                                  21 + NFW: 6 + NFW},
        )(px, py, pz, self.z, q, a0, c6, self.alphas, self.c6tab, order, cell_start, cell_of,
          self.phi_v, self.phi_d, self.lrs, e_atom, tuple(f3), scratch, self._box(px), self.c6lr_v, self.c6lr_d,
          self._row_arg(), image)
        return e_atom, gq, ga0, gc6, fw, jnp.max(most)

    def _pme_terms(self, pos3, q, c6, e_atom, gq, gc6, f3):
        """The mesh parts of PME: energies added to e_atom, dE/dq and dE/dc6 (c6 ratios)
        to gq and gc6, forces to f3."""
        dt = self.dtype
        is_tup = isinstance(f3, tuple)
        f3 = list(f3) if is_tup else f3
        L = self._box(pos3[0])
        mine, add_mine = self._mine, self._add_mine
        rows = [mine(p) for p in pos3]
        spread_fn = getattr(self, "_pme_spread", None)
        gather_fn = getattr(self, "_pme_gather", None)
        spread2_fn = getattr(self, "_pme_spread2", None)
        gather2_fn = getattr(self, "_pme_gather2", None)
        spread2_batch_fn = getattr(self, "_pme_spread2_batch", None)
        gather2_batch_fn = getattr(self, "_pme_gather2_batch", None)
        spread_slab_fn = getattr(self, "_pme_spread_slab", None)
        spread2_slab_fn = getattr(self, "_pme_spread2_slab", None)
        gather_win_fn = getattr(self, "_pme_gather_win", None)
        gather2_win_fn = getattr(self, "_pme_gather2_win", None)
        kspace_fn = getattr(self, "_pme_kspace_virial", None)
        kspace2_fn = getattr(self, "_pme_kspace_virial2", None)

        def add(f3, f, w):
            # the mesh's dU/d(strain) is three numbers (per axis): on atom 0's row of the
            # per-atom virials, which count half (the pair terms count every pair from both
            # ends); atom 0 is the first device's
            if is_tup:
                return ([add_mine(a, b) for a, b in zip(f3[:3], f)]
                        + [f3[3 + k].at[0].add(2.0 * w[k].astype(dt)) for k in range(3)])
            f_add = jnp.stack(f, axis=0).astype(f3.dtype)
            if self.P > 1:
                r0 = self._r0
                z0 = jnp.int32(0)
                r0_i = jnp.asarray(r0, jnp.int32)
                f3 = lax.dynamic_update_slice(f3, lax.dynamic_slice(f3, (z0, r0_i), (3, self.nl)) + f_add, (z0, r0_i))
            else:
                f3 = f3.at[:3].add(f_add)
            return f3.at[3:, 0].add(2.0 * jnp.asarray(w, f3.dtype))
        # Shared slab-PME helpers (used by both the batched 2-mesh and single-mesh slab paths).
        def _slab_layout(shape):
            if not (self.P >= 2 and self._env_pme_slab and math.prod(shape) >= _PME_SLAB_MIN_ELEMS):
                return False, (0, 1, 2), shape
            ax = self.halo_axis
            perm = (ax, (ax + 1) % 3, (ax + 2) % 3) if (ax >= 0 and self.halo_H > 0) else (0, 1, 2)
            shape_p = (shape[perm[0]], shape[perm[1]], shape[perm[2]])
            if not ((shape_p[0] % self.P == 0) and (shape_p[1] % self.P == 0)):
                perm, shape_p = (0, 1, 2), shape
            return ((shape_p[0] % self.P == 0) and (shape_p[1] % self.P == 0)), perm, shape_p

        def _slab_solve(rho_slab, m1, m2, kspace_call, *, batched=False):
            b = int(batched)
            yz_axes = (1 + b, 2 + b)
            t_fwd = (0, 2, 3, 1) if batched else (1, 2, 0)
            t_inv = (0, 3, 1, 2) if batched else (2, 0, 1)
            rh_yz = jnp.fft.rfftn(rho_slab, axes=yz_axes)
            del rho_slab
            rh_x = lax.all_to_all(
                jnp.transpose(rh_yz, t_fwd), AXIS, split_axis=b, concat_axis=2 + b, tiled=True)
            del rh_yz
            rho_hat = jnp.fft.fft(rh_x, axis=-1)
            del rh_x
            rho_hat, vir_loc = kspace_call(rho_hat)
            vir_p = lax.psum(vir_loc, AXIS)
            pk_x = jnp.fft.ifft(rho_hat, axis=-1, norm="backward")
            del rho_hat
            pk_yz = jnp.transpose(
                lax.all_to_all(pk_x, AXIS, split_axis=2 + b, concat_axis=b, tiled=True), t_inv)
            del pk_x
            pot_slab = jnp.fft.irfftn(pk_yz, s=(m1, m2), axes=yz_axes, norm="backward")
            del pk_yz
            return lax.optimization_barrier((pot_slab, vir_p))

        def _win_enabled(perm, ns, gather_w_fn):
            win_on = (self._env_pme_win in ("", "auto")) or (
                self._env_pme_win not in ("0", "false", "no", "off"))
            return (self.halo_axis >= 0 and self.halo_H > 0 and perm[0] == self.halo_axis
                    and gather_w_fn is not None and not self._no_pme_win and ns >= 32 and win_on)

        def _ghost_window(pot_slab, B, rank, *, batched=False):
            P = self.P
            x_ax = int(batched)
            ns = pot_slab.shape[x_ax]
            left_s = pot_slab[:, ns - B:] if batched else pot_slab[ns - B:]
            right_s = pot_slab[:, :B] if batched else pot_slab[:B]
            perm_r = [(i, (i + 1) % P) for i in range(P)]
            perm_l = [(i, (i - 1) % P) for i in range(P)]
            if P == 2:
                recv = lax.ppermute(jnp.concatenate([left_s, right_s], axis=x_ax), AXIS, perm_r)
                lh, rh = (recv[:, :B], recv[:, B:]) if batched else (recv[:B], recv[B:])
            elif P == 4:
                buf = jnp.zeros((4,) + left_s.shape, pot_slab.dtype)
                buf = buf.at[(rank + 1) & 3].set(left_s).at[(rank - 1) & 3].set(right_s)
                rec = lax.all_to_all(buf, AXIS, split_axis=0, concat_axis=0, tiled=False)
                lh, rh = rec[(rank - 1) & 3], rec[(rank + 1) & 3]
            else:
                lh = lax.ppermute(left_s, AXIS, perm_r)
                rh = lax.ppermute(right_s, AXIS, perm_l)
            return jnp.concatenate([lh, pot_slab, rh], axis=x_ax)

        # Fast fused dual-mesh path when both electrostatics and dispersion PME/P3M share the mesh shape:
        #   - P >= 4 (power-of-two P with m0, m1 divisible by P and mesh >= _PME_SLAB_MIN_ELEMS):
        #     batched 2-mesh slab PME across all P ranks on the AXIS communicator (avoids subgroup
        #     collectives on JAX 0.10.x) with windowed local+ghost gather when halo-aligned.
        #   - Even P >= 2 (P == 2, smaller mesh, or slab disabled): even ranks solve electrostatics,
        #     odd ranks solve dispersion (1 spread + 1 FFT/rank), swapping via 1 pairwise lax.ppermute.
        #   - P == 1 (or odd P without slab): 1 batched PmeSpread2Batch + rfftn + PmeKspaceVirial2
        #     + irfftn + PmeGather2Batch.
        can_mgpu_slab2 = (self.P >= 4 and spread2_slab_fn is not None
                          and kspace2_fn is not None and gather2_batch_fn is not None)
        can_mgpu_dual = (self.P >= 2 and (self.P % 2 == 0)
                         and spread_fn is not None and gather2_fn is not None)
        can_1gpu_dual = (not (self.P >= 2 and (self.P % 2 == 0))
                         and spread2_batch_fn is not None and gather2_batch_fn is not None
                         and kspace2_fn is not None)
        if (self.pme_el and self.pme_disp and self.mesh_el == self.mesh_disp
                and (can_mgpu_slab2 or can_mgpu_dual or can_1gpu_dual)):
            assert kspace_fn is not None, "CUDA dual-mesh PME requires _pme_kspace_virial"
            bspline = self.pme_bspline
            acc = jnp.promote_types(q.dtype, pos3[0].dtype)
            shape = self.mesh_el
            n0, n1, n2 = shape
            bohr, ke, hartree = ASE_UNITS["bohr"], ASE_UNITS["ke"], ASE_UNITS["hartree"]
            _, raw_el = _pme_potential("coulomb")
            _, raw_dp = _pme_potential("c6")
            sm_el, sm_dp = self.pme_el[0], self.pme_disp[0] / bohr
            c6f = self.c6tab[self.z - 1]
            qd = jnp.sqrt(jnp.maximum(c6f * c6, 0.0))
            inv_v_el = (1.0 / (jnp.asarray(L[0]) * L[1] * L[2])).astype(dt)
            inv_v_dp = (1.0 / ((L[0] / bohr) * (L[1] / bohr) * (L[2] / bohr))).astype(dt)
            mesh_scale = jnp.asarray(float(n0 * n1 * n2), dt)
            inv_v_el_g, inv_v_dp_g = inv_v_el * mesh_scale, inv_v_dp * mesh_scale

            def _mesh_solve(rho_3d, Lk, sm, is_disp):
                rh = jnp.fft.rfftn(rho_3d)
                del rho_3d
                rh, vir = kspace_fn(rh, Lk, sm, shape, 0, is_disp, bspline=bspline)
                return jnp.fft.irfftn(rh, s=shape, norm="backward").reshape(-1), vir

            slab_ok, perm, shape_p = _slab_layout(shape)
            if can_mgpu_slab2 and slab_ok:
                m0, m1, m2 = shape_p
                ns, n1s = m0 // self.P, m1 // self.P
                rank = lax.axis_index(AXIS)
                inv_perm = [perm.index(k) for k in range(3)]
                pos3_p = [pos3[k] for k in perm]
                rows_p = [rows[k] for k in perm]
                L_p = jnp.stack([L[k] for k in perm])
                W_el, W_dp = q.astype(acc).sum().astype(dt), qd.astype(acc).sum().astype(dt)

                rho2_slab = spread2_slab_fn(pos3_p, q, qd, L_p, shape_p, rank * ns, ns, bspline1=bspline)
                pot2_slab, vir6_p = _slab_solve(
                    rho2_slab, m1, m2,
                    lambda rh: kspace2_fn(rh, L_p, L_p / bohr, sm_el, sm_dp, shape_p,
                                          y0=rank * n1s, xlast=True, bspline1=bspline),
                    batched=True)
                vir_el = jnp.stack([vir6_p[k] for k in inv_perm])
                vir_dp = jnp.stack([vir6_p[3 + k] for k in inv_perm])

                if _win_enabled(perm, ns, gather2_win_fn):
                    B = min(ns // 2, max(_PME_WIN_MIN_GHOST, (ns + 7) // 8))
                    pot2_win = _ghost_window(pot2_slab, B, rank, batched=True)
                    del pot2_slab
                    gp = gather2_win_fn(
                        rows_p, pot2_win[0].reshape(-1), pot2_win[1].reshape(-1), L_p, shape_p,
                        inv_v_el_g, inv_v_dp_g, False, rank * ns, ns, B, bspline=bspline)
                else:
                    pot2_all = lax.all_gather(pot2_slab, AXIS, axis=1, tiled=True)
                    del pot2_slab
                    gp = gather2_batch_fn(
                        rows_p, pot2_all, L_p, shape_p, inv_v_el_g, inv_v_dp_g, bspline1=bspline)
                ge_p = (gp[1], gp[2], gp[3])
                gd_p = (gp[5], gp[6], gp[7])
                g_out = (gp[0], ge_p[inv_perm[0]], ge_p[inv_perm[1]], ge_p[inv_perm[2]],
                         gp[4], gd_p[inv_perm[0]], gd_p[inv_perm[1]], gd_p[inv_perm[2]])
            elif can_mgpu_dual:
                rank = lax.axis_index(AXIS)
                is_odd = (rank & 1) == 1
                w_mine = jnp.where(is_odd, qd, q)
                w_tot_mine = w_mine.astype(acc).sum().astype(dt)
                Lk_m = jnp.where(is_odd, L / bohr, L)
                sm_m = jnp.where(is_odd, sm_dp, sm_el)
                pair_perm = [(i, i ^ 1) for i in range(self.P)]
                if bspline and spread_slab_fn is not None:
                    rho_mine = spread_slab_fn(pos3, w_mine, L, shape, 0, n0, bspline=(~is_odd))
                else:
                    rho_mine = spread_fn(pos3, w_mine, L, shape)
                pot_m, vir_m = _mesh_solve(rho_mine.reshape(shape), Lk_m, sm_m, is_odd)
                del rho_mine
                pack_m = jnp.concatenate([pot_m, vir_m, w_tot_mine[None]])
                pack_o = lax.ppermute(pack_m, AXIS, pair_perm)
                vir_el = jnp.where(is_odd, pack_o[-4:-1], vir_m)
                W_el = jnp.where(is_odd, pack_o[-1], w_tot_mine)
                vir_dp = jnp.where(is_odd, vir_m, pack_o[-4:-1])
                W_dp = jnp.where(is_odd, w_tot_mine, pack_o[-1])
                g_out = gather2_fn(
                    rows, pack_m[:-4], pack_o[:-4], L, shape, inv_v_el_g, inv_v_dp_g, is_odd, bspline=bspline)
            else:
                on_mesh, L_mesh = _mesh_frame(pos3, L)
                rho2 = spread2_batch_fn(on_mesh, q, qd, L_mesh, shape, bspline1=bspline)
                W_el, W_dp = q.astype(acc).sum().astype(dt), qd.astype(acc).sum().astype(dt)
                rh2 = jnp.fft.rfftn(rho2, axes=(-3, -2, -1))
                del rho2
                rh2, vir6 = kspace2_fn(rh2, L, L / bohr, sm_el, sm_dp, shape, bspline1=bspline)
                vir_el, vir_dp = vir6[:3], vir6[3:]
                pot2 = jnp.fft.irfftn(rh2, s=shape, axes=(-3, -2, -1), norm="backward")
                del rh2
                g_out = gather2_batch_fn(_mesh_frame(rows, L)[0], pot2, L_mesh, shape, inv_v_el_g, inv_v_dp_g,
                                         bspline1=bspline)
                g_out = (g_out[0], *_from_mesh_frame(g_out[1:4], L), g_out[4], *_from_mesh_frame(g_out[5:8], L))

            ql, c6f_l, qd_l = mine(q), mine(c6f), mine(qd)
            phi_e, gxe, gye, gze, phi_d, gxd, gyd, gzd = g_out
            _, e_el, gq_el, dstrain_el = _pme_self_bg_terms(
                ql, W_el, inv_v_el, raw_el.correction_self(sm_el), raw_el.correction_background(sm_el),
                ke, phi_e, vir_el)
            _, e_dp, gqd_dp, dstrain_dp = _pme_self_bg_terms(
                qd_l, W_dp, inv_v_dp, raw_dp.correction_self(sm_dp), raw_dp.correction_background(sm_dp),
                -hartree, phi_d, vir_dp)
            dq_l = jnp.where(qd_l > 0.0, c6f_l / (2.0 * jnp.where(qd_l > 0.0, qd_l, 1.0)), 0.0)
            f_both = (
                -ke * ql * gxe + hartree * qd_l * gxd,
                -ke * ql * gye + hartree * qd_l * gyd,
                -ke * ql * gze + hartree * qd_l * gzd,
            )
            e_atom = add_mine(e_atom, e_el + e_dp)
            gq = add_mine(gq, gq_el)
            gc6 = add_mine(gc6, gqd_dp * dq_l)
            f3 = add(f3, f_both, dstrain_el + dstrain_dp)
            return e_atom, gq, gc6, (tuple(f3) if is_tup else f3)

        # General fallback (single PME term, mismatched mesh shapes, or non-CUDA):
        # When P >= 2 and a mesh is large enough, slab-shard that mesh across all P ranks.
        can_slab_single_ops = (spread_slab_fn is not None and kspace_fn is not None and gather_fn is not None)

        def _slab_pme_single(w_full, w_loc, perm, shape_p, Lk, sm, kind, sign, bspline, is_disp):
            m0, m1, m2 = shape_p
            ns, n1s = m0 // self.P, m1 // self.P
            rank = lax.axis_index(AXIS)
            inv_perm = [perm.index(k) for k in range(3)]
            pos3_p = [pos3[k] for k in perm]
            rows_p = [rows[k] for k in perm]
            L_p = jnp.stack([L[k] for k in perm])
            Lk_p = jnp.stack([Lk[k] for k in perm])
            acc = jnp.promote_types(w_full.dtype, pos3[0].dtype)
            W_tot = w_full.astype(acc).sum().astype(dt)
            inv_v = (1.0 / (jnp.asarray(Lk[0]) * Lk[1] * Lk[2])).astype(dt)
            inv_v_g = inv_v * jnp.asarray(float(m0 * m1 * m2), dt)

            rho_slab = spread_slab_fn(
                pos3_p, w_full, L_p, shape_p, rank * ns, ns, bspline=bspline
            ).reshape(ns, m1, m2)
            pot_slab, vir_m_p = _slab_solve(
                rho_slab, m1, m2,
                lambda rh: kspace_fn(rh, Lk_p, sm, shape_p, rank * n1s, is_disp, xlast=True, bspline=bspline),
                batched=False)
            vir = jnp.stack([vir_m_p[k] for k in inv_perm])

            if _win_enabled(perm, ns, gather_win_fn):
                B = min(ns // 2, max(_PME_WIN_MIN_GHOST, (ns + 7) // 8))
                pot_win = _ghost_window(pot_slab, B, rank, batched=False).reshape(-1)
                del pot_slab
                phi, gx_p, gy_p, gz_p = gather_win_fn(
                    rows_p, pot_win, L_p, shape_p, inv_v_g, rank * ns, ns, B, bspline=bspline)
            else:
                pot_all = lax.all_gather(pot_slab, AXIS, axis=0, tiled=True).reshape(-1)
                del pot_slab
                phi, gx_p, gy_p, gz_p = gather_fn(rows_p, pot_all, L_p, shape_p, inv_v_g, bspline=bspline)

            g_p = (gx_p, gy_p, gz_p)
            gx, gy, gz = g_p[inv_perm[0]], g_p[inv_perm[1]], g_p[inv_perm[2]]
            _, raw = _pme_potential(kind)
            _, e_loc, g_loc, dstrain = _pme_self_bg_terms(
                w_loc, W_tot, inv_v, raw.correction_self(sm), raw.correction_background(sm), sign, phi, vir)
            return e_loc, g_loc, tuple(-sign * w_loc * g for g in (gx, gy, gz)), dstrain

        slab_el, perm_el, shp_el = (_slab_layout(self.mesh_el) if (self.pme_el and can_slab_single_ops)
                                    else (False, None, None))
        slab_dp, perm_dp, shp_dp = (_slab_layout(self.mesh_disp) if (self.pme_disp and can_slab_single_ops)
                                    else (False, None, None))

        # CUDA spread is faster unsharded up to ~2M atoms (L2-resident mesh beats all-reduce).
        shard_pme = (self.P > 1) and (self.n >= (_PME_SHARD_MIN_ATOMS_CUDA if spread_fn is not None
                                                 else _PME_SHARD_MIN_ATOMS_FALLBACK))
        pme_kw = dict(spread_fn=spread_fn, gather_fn=gather_fn, kspace_fn=kspace_fn)
        if shard_pme:
            pme_kw["reduce_rho"] = self._sum

        rho_el_pre = rho_disp_pre = None
        ql = qd_l = c6f_l = None
        if shard_pme and self.pme_el and self.pme_disp and not slab_el and not slab_dp and spread_fn is not None:
            ql = mine(q)
            q_cnt = self._counted(ql)
            c6f_l = self.c6tab[mine(self.z) - 1]
            qd_l = jnp.sqrt(jnp.maximum(c6f_l * mine(c6), 0.0))
            qd_cnt = self._counted(qd_l)
            rho_el = spread_fn(rows, q_cnt, L, self.mesh_el, bspline=self.pme_bspline)
            rho_dp = spread_fn(rows, qd_cnt, L, self.mesh_disp, bspline=False)
            n_el = rho_el.shape[0]
            acc_w = jnp.promote_types(q.dtype, pos3[0].dtype)
            packed = self._sum(jnp.concatenate([
                rho_el, q_cnt.astype(acc_w).sum().astype(dt)[None],
                rho_dp, qd_cnt.astype(acc_w).sum().astype(dt)[None]]))
            rho_el_pre = (packed[:n_el], packed[n_el])
            rho_disp_pre = (packed[n_el + 1:-1], packed[-1])
            pme_kw = dict(spread_fn=spread_fn, gather_fn=gather_fn, kspace_fn=kspace_fn)

        if self.pme_el:
            if slab_el:
                if ql is None:
                    ql = mine(q)
                e, g, f, w = _slab_pme_single(
                    q, ql, perm_el, shp_el, L, self.pme_el[0],
                    "coulomb", ASE_UNITS["ke"], self.pme_bspline, False)
            elif shard_pme:
                if ql is None:
                    ql = mine(q)
                e, g, f, w = pme_electrostatics(rows, self._counted(ql), L, self.mesh_el, self.pme_el[0],
                                                ASE_UNITS["ke"], dt, PME_CHUNK, bspline=self.pme_bspline,
                                                at=rows, w_at=ql, rho_pre=rho_el_pre, **pme_kw)
            else:
                share = dict(at=rows, w_at=mine(q)) if self.P > 1 else {}
                e, g, f, w = pme_electrostatics(pos3, q, L, self.mesh_el, self.pme_el[0], ASE_UNITS["ke"], dt,
                                                PME_CHUNK, bspline=self.pme_bspline, **share, **pme_kw)
            e_atom, gq = add_mine(e_atom, e), add_mine(gq, g)
            f3 = add(f3, f, w)
            if self.pme_disp and (slab_el or slab_dp or (math.prod(self.mesh_el) + math.prod(self.mesh_disp)) * jnp.dtype(dt).itemsize >= _PME_BARRIER_MIN_BYTES):
                pos3, rows, c6, e_atom, gq, f3 = lax.optimization_barrier((pos3, rows, c6, e_atom, gq, f3))
        if self.pme_disp:
            if slab_dp:
                bohr = ASE_UNITS["bohr"]
                c6f = self.c6tab[self.z - 1]
                qd = jnp.sqrt(jnp.maximum(c6f * c6, 0.0))
                c6f_l, qd_l = mine(c6f), mine(qd)
                e, g, f, w = _slab_pme_single(
                    qd, qd_l, perm_dp, shp_dp, L / bohr, self.pme_disp[0] / bohr,
                    "c6", -ASE_UNITS["hartree"], False, True)
                dq = jnp.where(qd_l > 0.0, c6f_l / (2.0 * jnp.where(qd_l > 0.0, qd_l, 1.0)), 0.0)
                gc6 = add_mine(gc6, g * dq)
            elif shard_pme:
                if c6f_l is None:
                    c6f_l = self.c6tab[mine(self.z) - 1]
                    qd_l = jnp.sqrt(jnp.maximum(c6f_l * mine(c6), 0.0))
                e, g, f, w = pme_dispersion(rows, self._counted(qd_l), L, self.mesh_disp, self.pme_disp[0],
                                            ASE_UNITS["bohr"], ASE_UNITS["hartree"], dt, PME_CHUNK,
                                            at=rows, w_at=qd_l, rho_pre=rho_disp_pre, **pme_kw)
                dq = jnp.where(qd_l > 0.0, c6f_l / (2.0 * jnp.where(qd_l > 0.0, qd_l, 1.0)), 0.0)
                gc6 = add_mine(gc6, g * dq)
            else:
                c6f = self.c6tab[self.z - 1]
                qd = jnp.sqrt(jnp.maximum(c6f * c6, 0.0))
                share = dict(at=rows, w_at=mine(qd)) if self.P > 1 else {}
                e, g, f, w = pme_dispersion(pos3, qd, L, self.mesh_disp, self.pme_disp[0], ASE_UNITS["bohr"],
                                            ASE_UNITS["hartree"], dt, PME_CHUNK, **share, **pme_kw)
                dq = jnp.where(qd > 0.0, c6f / (2.0 * jnp.where(qd > 0.0, qd, 1.0)), 0.0)
                gc6 = add_mine(gc6, g * mine(dq))
            e_atom = add_mine(e_atom, e)
            f3 = add(f3, f, w)
        return e_atom, gq, gc6, (tuple(f3) if is_tup else f3)

    def _head_backward(self, x, g_raw, ga0, gc6, w_e=None, heads_fn=None):
        """dE/dx of sum_i w_e[i] e_local[i] + g_raw[i] raw_q[i] + ga0[i] a0[i] + gc6[i] c6[i]
        (w_e 1 if None), written over x (dead after)."""
        hfn = self._heads if heads_fn is None else heads_fn

        def heads_bwd(start, x_t, gr_t, ga_t, gc_t, w_t):
            zt = lax.dynamic_slice_in_dim(self.z, start, self.tile)

            def f(xx):
                e_l, rq, a, c = hfn(xx, zt)
                s = (e_l if w_t is None else w_t * e_l).sum() + (gr_t * rq).sum()
                if self.disp:
                    s = s + (ga_t * a).sum() + (gc_t * c).sum()
                return s
            return (jax.grad(f)(x_t),)
        return self._map_rows(heads_bwd, [x, g_raw, ga0, gc6, w_e], [x])[0]

    def _post_backward(self, li, x_l, ev_l, kept, g_x, g_ev, pos3, nbr, cnt):
        """dE/d(layer li's attention output), from dE/d(its output); the attention output
        is kept or made again."""
        x1, ev1 = kept if kept else self._attend(li, x_l, ev_l, pos3, nbr, cnt)

        def post_bwd(start, x_t, e_t, gx_t, ge_t):
            _, vjp = jax.vjp(lambda a, b: self._post(li, a, b), x_t, e_t)
            return vjp((gx_t, ge_t))
        return self._map_rows(post_bwd, [x1, ev1, g_x, g_ev], [g_x, g_ev])

    def _layer_backward(self, li, x_l, ev_l, kept, g_x, g_ev, f3, pos3, nbr, cnt, pair_pp=None):
        """Layer li's backward: dE/d(its input x, ev) and the forces added into f3."""
        pair_wst = kept[2] if len(kept) == 3 else None
        post_kept = kept[:2] if len(kept) >= 2 else kept
        g_x, g_ev = self._post_backward(li, x_l, ev_l, post_kept, g_x, g_ev, pos3, nbr, cnt)
        g_x, g_ev = self._gather(g_x, g_ev)          # the attention backward reads the neighbours'
        # the projections are made again inside, once x1, ev1 are dead
        x_l, ev_l, g_x, g_ev = lax.optimization_barrier((x_l, ev_l, g_x, g_ev))
        g_xin, g_ev, *f3 = self._attention_backward(
            li, x_l, ev_l, pos3, nbr, cnt, g_x, g_ev, g_ev + 0.0, f3, pair_pp=pair_pp, pair_wst=pair_wst)
        return self._g_x_below(li, g_xin), g_ev, tuple(f3)

    def _g_x_below(self, li, g_xin):
        return g_xin * self.params["resid_lambdas"][li] if li > 0 else None

    # ---- one jitted program (usable inside jax-md's jitted steps) --------------------
    def _energy_forces(self, R, L=None, perm=None, head_fn=None, head_args=(), rot=None):
        """(energy, forces, overflow, dE/d(strain)) in the box L (default the engine's; an
        argument of the jitted program), the atoms in a spatial order inside (sort_atoms, or
        a caller-supplied permutation ``perm`` reused across a cycle of MD steps) and
        the forces in R's; on several devices one program per device (shard_map), each
        computing its own rows, R and the results the same on all. rot: the rotation into the
        kernels' frame (default the engine's), positions and forces being in the frame it starts
        from, L (three or six numbers) and dE/d(strain) per axis (per_axis) in the kernels'."""
        rot = self._rot if rot is None else rot
        R = _turned(R, rot)
        L = self.box if L is None else L
        use_perm = (perm is not None) and (self.halo_H == 0)

        def rows(R, L, z, elem, p_in, *hargs):
            p, Rs, zs, els = None, R, z, elem
            if p_in is not None:
                p, Rs, zs, els = p_in, R[p_in], z[p_in], elem[p_in]
            elif self.sort_atoms:
                if self.cuda_kernels is not None:
                    p, Rs, zs, els = self.cuda_kernels.slab_sort(R, L, z, elem)
                else:
                    p, Rs, zs, els = _sorted(R, L.astype(R.dtype), z, elem)
            with self._atoms(zs, els, L):
                return self._energy_forces_rows(Rs, perm=p, head_fn=head_fn, head_args=hargs)
        if self.P > 1:
            if use_perm:
                fn = jax.shard_map(rows, mesh=self.device_mesh,
                                   in_specs=(_SPEC_REP,) * (5 + len(head_args)), out_specs=(_SPEC_REP,) * 4,
                                   check_vma=False)
                return fn(R, L, self.z, self.elem, perm, *head_args)
            fn = jax.shard_map(lambda R, L, z, elem, *hargs: rows(R, L, z, elem, None, *hargs),
                               mesh=self.device_mesh,
                               in_specs=(_SPEC_REP,) * (4 + len(head_args)), out_specs=(_SPEC_REP,) * 4,
                               check_vma=False)
            return fn(R, L, self.z, self.elem, *head_args)
        e, f, over, w = rows(R, L, self.z, self.elem, perm if use_perm else None, *head_args)
        return e, _turned(f, rot, back=True), over, w             # (a rotation: one device)

    @contextlib.contextmanager
    def _atoms(self, z, elem, L=None):
        """The engine's z and elem as given (the atoms sorted) and its box L (an argument of
        the program; None: the engine's), while its methods trace or run."""
        if L is not None and L.shape[0] != len(self.L):
            raise ValueError(f"a box of {L.shape[0]} numbers on an engine laid out for {len(self.L)} (set_box)")
        keep = self.z, self.elem, self._Lt
        self.z, self.elem, self._Lt = z, elem, L
        try:
            yield
        finally:
            self.z, self.elem, self._Lt = keep

    def _net_free(self, forces):
        """The forces with PME's net force removed (``remove_net_force``; mass-weighted when ``masses`` given)."""
        return remove_net_force_array(forces, self._net_weights) if self.net_free else forces

    def _energy_forces_rows(self, R, perm=None, head_fn=None, head_args=(), nb_fn=None, extra_tables=None):
        n, dt, M = self.n, self.dtype, self.M
        ck = self.cuda_kernels
        kept_mgpu = (self.P > 1) and (ck is not None) and (ck.chunk is None)
        pos3 = self._pos3(R)
        nb = self.build(pos3) if nb_fn is None else nb_fn(pos3)
        nbr, cnt = nb[3], nb[4]
        pair_pp = self._pallas_pair.prep(pos3, nbr, cnt) if self._pallas_pair is not None else None
        bar = lax.optimization_barrier
        n_ev0 = (self.nl + 2 * self.halo_H) if (kept_mgpu and self.halo_H) else n
        try:
            saved = [] if self.keep else None
            x, _ = self._run_layers(pos3, nbr, cnt, pair_pp, self.statics["num_layers"], saved, n_ev0)
            if head_fn is None:
                energy, g_x, f3, most = self._head(x, pos3, nb)
            else:
                energy, g_x, f3, most = head_fn(x, pos3, nb, *head_args)

            # Everything a layer's backward computes from saved or recomputed inputs (the
            # recompute, the attention forward, the projections) goes through an
            # optimization_barrier with the gradients it follows. Without that XLA runs it as
            # soon as its inputs exist -- every layer's projections at the start of the
            # backward -- and they are all live at once.
            g_ev = jnp.zeros((self.nl if kept_mgpu else n, M), dt)
            for li in reversed(range(self.statics["num_layers"])):
                if self.keep:
                    (x_l, ev_l, *kept), (g_x, g_ev) = bar((saved[li], (g_x, g_ev)))
                else:
                    pos3_l, (g_x, g_ev) = bar((pos3, (g_x, g_ev)))
                    (x_l, ev_l), kept = self._run_layers(pos3_l, nbr, cnt, pair_pp, li, None, n_ev0), None
                if self._pallas_pair is not None:
                    g_x, g_ev, f3 = self._layer_backward(
                        li, x_l, ev_l, tuple(kept or ()), g_x, g_ev, f3, pos3, nbr, cnt, pair_pp=pair_pp)
                else:
                    g_x, g_ev, f3 = self._layer_backward(
                        li, x_l, ev_l, tuple(kept or ()), g_x, g_ev, f3, pos3, nbr, cnt)
            # the overflow code (_recover): 1 a table, 2 free-space box, 4 slab halo,
            # 8 PME window, 16 pair capacity
            tables = (jnp.max(self._mine(cnt)) > self.K) | (most > self.maxh)
            if extra_tables is not None:
                tables = tables | extra_tables
            halo_ov = jnp.zeros((), jnp.int32)
            pme_ov = jnp.zeros((), jnp.int32)
            pair_ov = jnp.zeros((), bool)
            if ck is not None:
                if ck._halo_over is not None:
                    halo_ov = ck._halo_over
                if ck._pair_over is not None:
                    pair_ov = ck._pair_over & (halo_ov == 0)
                if ck._pme_over is not None:
                    pme_ov = ck._pme_over

            uniform_net = self.net_free and (self._net_weights is None)
            acc = jnp.promote_types(f3[0].dtype, R.dtype)
            acc_f = jnp.float64 if jax.config.jax_enable_x64 else acc
            if self.P > 1:
                f_loc = (jnp.stack([self._mine(f) for f in f3[:3]], axis=-1) if isinstance(f3, tuple)
                         else lax.dynamic_slice(f3, (jnp.int32(0), jnp.asarray(self._r0, jnp.int32)), (3, self.nl)).T)
                w_loc = jnp.stack([0.5 * self._counted(self._mine(w)).astype(acc).sum() for w in f3[3:]])
                f_sum_loc = (self._counted(f_loc).astype(acc_f).sum(axis=0)
                             if uniform_net else jnp.zeros((3,), acc_f))
                flags_loc = jnp.stack([tables.astype(acc_f), self._outgrown(R).astype(acc_f),
                                       (halo_ov > 0).astype(acc_f), (pme_ov > 0).astype(acc_f),
                                       pair_ov.astype(acc_f)])
                red = self._sum(jnp.concatenate([flags_loc, w_loc.astype(acc_f), f_sum_loc]))
                overflow = ((red[0] > 0).astype(jnp.int32) + 2 * (red[1] > 0).astype(jnp.int32)
                            + 4 * (red[2] > 0).astype(jnp.int32) + 8 * (red[3] > 0).astype(jnp.int32)
                            + 16 * (red[4] > 0).astype(jnp.int32))
                w_tot = red[5:8].astype(acc)
                mean_f = (red[8:11] / self.n).astype(f_loc.dtype)
                f_full = self._gather_rows(f_loc)[0]
            else:
                overflow = (tables.astype(jnp.int32) + 2 * self._outgrown(R).astype(jnp.int32)
                            + 16 * pair_ov.astype(jnp.int32))
                f_full = jnp.stack(f3[:3], -1) if isinstance(f3, tuple) else f3[:3].T
                w_tot = self._strain(f3[3:], R)
                mean_f = ((f_full.astype(acc_f).sum(axis=0) / self.n).astype(f_full.dtype)
                          if uniform_net else jnp.zeros((3,), f_full.dtype))

            if perm is not None and ck is not None:
                f_out = ck.unsort_f3(f_full, perm, mean_f, sub_mean=uniform_net)
                if self.net_free and not uniform_net:
                    f_out = remove_net_force_array(f_out, self._net_weights)
            else:
                f_out = _unsorted(f_full, perm)
                if self.net_free:
                    f_out = ((f_out - mean_f[None, :]) if uniform_net
                             else remove_net_force_array(f_out, self._net_weights))
            # Prevent XLA:GPU 0.10.x multi-output fusion from mis-evaluating caller overflow checks
            # (e.g. `ok = (over == 0) & ...` in jitted mixed-precision NPT loops).
            return lax.optimization_barrier((energy, f_out, overflow, w_tot))
        finally:
            if ck is not None:
                ck.clear()

    def _strain(self, w3, R):
        """dE/d(strain_aa) per axis (box side a and positions along a scaled by 1 + e_a),
        shape [3]: half the per-atom sums, which count every pair from both ends. Their sum
        is the isotropic dE/d(strain) (box and positions scaled together)."""
        acc = jnp.promote_types(w3[0].dtype, R.dtype)
        return self._sum(jnp.stack([0.5 * self._counted(self._mine(w)).astype(acc).sum() for w in w3]))

    # ---- separately jitted stages (the most atoms: nothing can be hoisted across) ---
    def _stage(self, fn, donate=()):
        """fn jitted with the atoms (z, elem) and the box as arguments rather than
        constants: one compiled program serves any box within the cell grid's margin
        (NPT)."""
        def g(z, elem, L, *args):
            with self._atoms(z, elem, L):
                return fn(*args)
        j = jax.jit(g, donate_argnums=tuple(d + 3 for d in donate))
        return lambda *args: j(self.z, self.elem, self.box, *args)

    def _stages(self):
        if self.P > 1:
            raise NotImplementedError("the staged memory modes run on one device; several run 'fast'")
        if getattr(self, "_stage_cache", None) is None:
            jit = lambda fn, donate_argnums=(): self._stage(fn, donate_argnums)  # noqa: E731
            ck = self.cuda_kernels

            def build_stage(R):
                try:
                    return self.build(self._pos3(R))
                finally:
                    if ck is not None:
                        ck.clear()
            c = {"build": jit(build_stage)}
            for li in range(self.statics["num_layers"]):
                def fwd(x, ev, R, nb, li=li):
                    if ck is not None:
                        ck.use(nb)
                    try:
                        return self._layer_forward(li, x, ev, self._pos3(R), nb[3], nb[4])
                    finally:
                        if ck is not None:
                            ck.clear()             # no backward follows in this program
                # kept inputs must survive; otherwise the input is dead once read
                c["fwd", li] = jit(fwd, donate_argnums=() if self.keep else ((0, 1) if li else (1,)))

                fns = ck.stage_fns(li) if ck is not None else None
                if fns:
                    post_fn, att_fn = fns
                    c["post", li] = jit(post_fn, donate_argnums=(2, 3, 4))
                    c["att", li, 0] = jit(att_fn, donate_argnums=(4,))
                    continue

                def post(x_l, ev_l, kept, g_x, g_ev, R, nb, li=li):
                    return self._post_backward(li, x_l, ev_l, kept, g_x, g_ev, self._pos3(R), nb[3], nb[4])
                c["post", li] = jit(post, donate_argnums=(2, 3, 4))
                for pi in range(self._num_passes(li)):
                    def att(x_l, ev_l, gdx, gdev, carry, extra, R, nb, li=li, pi=pi):
                        return self._attention_backward_pass(li, pi, x_l, ev_l, self._pos3(R), nb[3], nb[4],
                                                             gdx, gdev, carry)
                    c["att", li, pi] = jit(att, donate_argnums=(4,))
            def head_stage(x, R, nb):
                if ck is not None:
                    ck.use(nb)
                try:
                    return self._head(x, self._pos3(R), nb)
                finally:
                    if ck is not None:
                        ck.clear()
            c["head"] = jit(head_stage, donate_argnums=(0,))
            c["heads"] = jit(lambda x: self._heads(x, self.z)[1:])      # observables: raw q, a0, c6
            self._stage_cache = c
        return self._stage_cache

    def energy_forces_staged(self, R):
        """(energy, forces) as a sequence of jitted stages driven from Python: between
        stages only the arrays held here are alive. Not traceable inside a jitted jax-md
        step; for the largest systems."""
        return self.energy_forces_strain_staged(R)[:2]

    def _forward_staged(self, R):
        """The neighbour table and the layers' forward: {"nb", "x", "saved"}."""
        c = self._stages()
        nb = c["build"](R)
        x, ev = None, jnp.zeros((self.n, self.M), self.dtype)
        saved = []
        for li in range(self.statics["num_layers"]):
            if self.keep:
                saved.append([x, ev])
            out = c["fwd", li](x, ev, R, nb)
            x, ev = out[:2]
            if self.keep:
                saved[-1] += list(out[2:])
            del out
        return {"nb": nb, "x": x, "saved": saved}

    def _backward_staged(self, R, st, head=None):
        """The heads and the layers' backward from a forward's state (consumed): energy,
        forces and the strain derivative's per-atom terms, the most long-range partners
        of any atom. ``head(x, R, nb)`` -> (energy, dE/dx, forces so far, most) replaces
        the heads and long range (domains.py)."""
        c = self._stages()
        nb, x, saved = st.pop("nb"), st.pop("x"), st.pop("saved")
        energy, g_x, f3, most = (head or c["head"])(x, R, nb)
        del x
        g_ev = jnp.zeros((self.n, self.M), self.dtype)
        for li in reversed(range(self.statics["num_layers"])):
            if self.keep:
                x_l, ev_l, *kept = saved[li]
                saved[li] = None
            else:
                x_l, ev_l, kept = None, jnp.zeros((self.n, self.M), self.dtype), []
                for k in range(li):
                    x_l, ev_l = c["fwd", k](x_l, ev_l, R, nb)[:2]
            # dE/d(attention output); then the attention's backward a pass at a time,
            # each its own program, so only one pass's projections are ever alive
            extra = tuple(kept[2:])                # what the forward kept beyond (x1, ev1): the attention's
            g_x, g_ev = c["post", li](x_l, ev_l, tuple(kept[:2]), g_x, g_ev, R, nb)
            del kept
            carry = (self._g_xin_start(li, x_l, g_x), g_ev + 0.0, *f3)
            if self._inplace(li):
                x_l = None                         # lives on as carry[0]
            for pi in range(self._num_passes(li)):
                carry = c["att", li, pi](x_l, ev_l, g_x, g_ev, carry, extra, R, nb)
            del x_l, ev_l
            g_xin, g_ev, *f3 = carry
            del carry
            g_x = self._g_x_below(li, g_xin)
            del g_xin
        return energy, f3, most

    def _require_layout(self):
        if not self._layout_built:
            raise RuntimeError(
                "FlashSO3LR was initialized with layout=False; GPU layout and evaluation methods are unavailable")

    def energy_forces_strain_staged(self, R, diag=False):
        """energy_forces_staged and dE/d(strain) (box and positions scaled together; diag:
        per axis, shape [3], whose sum that is)."""
        self._require_layout()
        self._check_axes(diag)
        def step(Rs):
            st = self._forward_staged(Rs)
            cnt = st["nb"][4]
            energy, f3, most = self._backward_staged(Rs, st)
            return (energy, f3, self._strain(f3[3:], Rs)), int(jnp.max(cnt)) > self.K or int(most) > self.maxh
        (energy, f3, w3), perm = self._staged_rebuilding(R, step)
        f = _turned(_unsorted(jnp.stack(f3[:3], -1), perm), self._rot, back=True)
        return energy, self._net_free(f), (self.per_axis(w3) if diag else w3.sum())

    def _check_axes(self, diag):
        if diag and self._rot is not None and abs(abs(self._rot[2, 2]) - 1.0) > 1e-9:
            raise ValueError("dE/d(strain) per axis needs a box with a and b in the xy plane")

    def per_axis(self, w):
        """The kernels' dE/d(strain) per axis in the frame of the box as given. The two frames may
        differ by a turn about z (_check_axes): x and y then both take their mean, what
        semi-isotropic NPT, which couples them, needs (the kernels have no xy term to turn)."""
        if self._rot is None:
            return w
        xy = 0.5 * (w[0] + w[1])
        return jnp.stack([xy, xy, w[2]])

    def _staged_rebuilding(self, R, step):
        """(step(Rs)'s result, perm): step -> (result, overflowed) run on the positions with the
        atoms in a spatial order (sort_atoms; perm, None if not) and the engine's z and elem in
        it, again after a rebuild while a row or scratch overflowed or the atoms outgrew free
        space's box."""
        R = jnp.asarray(R)
        R = _turned(R if R.dtype == jnp.float64 else R.astype(self.dtype), self._rot)
        # the atoms in a spatial order (sort_atoms) for the stages, as in the jitted call (any
        # order gives the same result: one for all the rebuilds)
        perm, Rs, z, elem = None, R, self.z, self.elem
        if self.sort_atoms:
            perm, Rs, z, elem = _sorted(R, self.box, z, elem)
        with self._atoms(z, elem):
            for _ in range(MAX_REBUILDS + 1):
                if bool(self._outgrown(R)) and self._recover(R, 2):     # before the work, which needs the box
                    continue
                result, overflowed = step(Rs)
                if not self._recover(R, int(overflowed)):
                    return result, perm
        raise RuntimeError(f"Flash: overflowed again after {MAX_REBUILDS} rebuilds")

    def observables(self, R):
        """(charges, a0 ratios, c6 ratios) per atom, in R's order: the heads after the layers'
        forward, with no long range and no backward (so3lr tune-ewald's charges). The charges
        add up to the total charge, as the force call's do. One device (the staged forward)."""
        self._require_layout()
        def step(Rs):
            st = self._forward_staged(Rs)
            overflowed = int(jnp.max(st["nb"][4])) > self.K
            x = st.pop("x")
            del st                                   # the forward's saved inputs, before the heads
            return self._stages()["heads"](x), overflowed
        (raw_q, a0, c6), perm = self._staged_rebuilding(R, step)
        return tuple(_unsorted(v, perm) for v in (self._equilibrated(raw_q), a0, c6))

    def widen(self):
        """Wider neighbour rows and long-range scratch after an overflow; recompiles."""
        self._require_layout()
        self.K = int(math.ceil(self.K * 1.25 / 16) * 16)
        self.maxh = int(self.maxh * 1.5) if self.images else min(int(self.maxh * 1.5), self.n)
        if self.cuda_kernels is not None:
            self.cuda_kernels.replan()   # the per-pair data in chunks where kept it no longer fits
        self._build_jit()

    def _build_jit(self):
        if self.cuda_kernels is None:
            from . import pallas_pair
            if pallas_pair.should_use_pair(self, avail=self._pair_avail):
                if self._pallas_pair is None:
                    self._pallas_pair = pallas_pair.PallasPair(self)
            else:
                self._pallas_pair = None
        else:
            self._pallas_pair = None
        self._jit = jax.jit(self._energy_forces)
        self._stage_cache = None
        self.builds += 1                 # programs to compile at the next call
        # programs others build on this engine's force (md's jitted step loops): they
        # hold the old tables and grid, so a rebuild drops them
        self.loops = {}

    def energy_forces_strain(self, R, diag=False):
        """(energy, forces, dE/d(strain)) in the current box (set_box): box and positions
        scaled together, or with diag per axis (dE/d(strain_aa), shape [3], for
        semi-isotropic NPT; their sum is the isotropic one). Rebuilds with wider tables if a
        row or scratch overflowed, in free space laid out again if the atoms outgrew it."""
        self._require_layout()
        self._check_axes(diag)
        for _ in range(MAX_REBUILDS + 1):
            e, f, over, w = self._jit(R, self.box, rot=self._rot)
            if not self._recover(R, int(over)):
                return e, f, (self.per_axis(w) if diag else w.sum())
        raise RuntimeError(f"Flash: overflowed again after {MAX_REBUILDS} rebuilds")

    def energy_forces(self, R):
        """(energy, forces). Rebuilds with wider tables if a row or scratch overflowed."""
        return self.energy_forces_strain(R)[:2]

    def set_box(self, L, exact_mesh=False):
        """A new box for the next calls (the sides of an orthorhombic one, e.g. an NPT step's,
        or the lattice vectors, as rows, of any). Within
        the margin the cell grid was laid out for, nothing compiles; outside it the
        grid (and the PME mesh, as so3lr's re-tuning would) is laid out again for L.
        exact_mesh: also lay out again where L's PME mesh differs from the current one,
        so each box gets the mesh a single point of it builds (so3lr eval, ASE)."""
        self._require_layout()
        L, frame = np.asarray(L, np.float64), self._AS_GIVEN
        if L.shape == (3, 3):
            L, frame = self._oriented(L)
        elif L.shape != (3,):
            raise ValueError(f"a box is three sides or 3 x 3 lattice vectors (received the shape {L.shape})")
        hi = 1.0 + self.box_margin
        same_mesh = not exact_mesh or self._meshes(L) == (self.mesh_el, self.mesh_disp)
        # the cell grid holds for widths between those it was laid out for (a tilted cell's are
        # smaller than its sides)
        if same_mesh and len(L) == len(self.L) and all(
                lo <= v <= hi * b for v, lo, b in zip(widths(L), widths(self.L_lo), widths(self.L))):
            self.box = jnp.asarray(L, jnp.float64 if jax.config.jax_enable_x64 else self.dtype)
            self._rot, self._basis = frame
            return
        self._layout(L, frame)
        self._build_jit()
