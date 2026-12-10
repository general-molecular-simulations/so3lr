"""SO3LR-Flash on CUDA kernels: the attention of so3lr-tauri-s/m/l and the legacy so3lr (32
features per head, 4 or 8 heads of degrees 1-4) per unordered pair on tensor cores,
gather-only message and gradient kernels, fused per-atom projections and post-attention
blocks, layer-0 element-pair table kernels, and the long range per atom, in place of the
Pallas kernels of the fast memory mode.

Non-determinism: unlike the earlier pure-gather kernels, several hot paths now use
floating-point atomics or atomic counting-sort slot assignment (``BuildGridFast`` in-cell
order, short-range repulsion in ``PairPrepV2``, Newton's 3rd law ``LongRangeFast3`` forces
and virials, and layer-0 reductions), so run-to-run energies, forces, and virials are not
bitwise identical (differing at float32 rounding level).

Precision modes (``kernel_precision`` / ``$SO3LR_CUDA_PRECISION`` / ``$SO3LR_FLASH_PRECISION``):
- ``strict`` (default for direct library calls, ``nve``, ``opt``, ``eval``): TF32 x3
  tensor-core attention and per-atom MLPs with float32 pair buffers (float32-level accuracy).
- ``fast`` (default for thermostatted MD: ``nvt``, ``nvt-langevin``, ``npt``): FP16 tensor-core
  attention with FP16 packed Q/K (when ``qk_norm`` is enabled), FP16 V/gdx, FP16 head-major
  filters ``Wst`` (rank 32), mixed FP32+FP16 radial monomial tables, FP32 pair scalars
  ``SC_pair``, plus fused 22-bit FP16x3 post-attention (``F=128/256``), heads, and QKV
  projection kernels where shared memory allows.

``attach(eng)`` replaces the engine's methods on the instance; the kernels are built with nvcc
on first use (see ``build``). Per force call the neighbour rows are sorted (``EllSort``) and
each unordered pair's record (its atoms, geometry, short-range repulsion, and a 1-bit signed
slot-to-pair index ``PIDX`` with no shadow slots) is made once (``PairPrepV2``); every layer's
forward keeps the filter ``Wst`` and scores ``S_pair`` per unordered pair for its backward
(``kib_per_atom``). Where that does not fit, the kernels serve the engine's attention alone, a
chunk of rows at a time: each chunk's per-pair data is made in the forward for the scores and
again in the backward, at about 1.3x the time of keeping it, and the engine's memory mode
decides what is kept per atom (``chunked_kib_per_atom``; the modes picked: ``MODES``). Where
none fits, the engine keeps the Pallas kernels.

Numerics: radial filter tables are the engine's at every 8th node (512 intervals, cubic
Hermite: the same accuracy, an 8x smaller table), the long-range pair tables at every 64th
(256 intervals), where the float32 Hermite derivative is 70x more accurate than at 16384
(the finite difference (f0 - f1) / h loses digits as h shrinks)."""
import ctypes
import functools
import logging
import math
import types

import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from . import build
from .build import BuildError, bwd_copies, cuda_precision, load_kernels, problem

logger = logging.getLogger("SO3LR")
I32MAX = np.iinfo(np.int32).max
TABLE_SUB = 8            # radial filter tables: every TABLE_SUB-th node of the engine's
PAIR_SUB = 64            # long-range pair tables: every PAIR_SUB-th node


def _f64(pos3):
    """The position columns in float64 (a float32 run passes float32 ones; the kernels take
    float64 and form every distance in it, as the mixed-precision runs do)."""
    return tuple(c if c.dtype == jnp.float64 else c.astype(jnp.float64) for c in pos3)


def _wrap_order(pos3, order, box_d):
    """Gather positions in cell ``order`` and wrap strictly into ``[0, L)``."""
    from .. import engine as E
    return tuple(E._wrap(x[order], box_d[k]) for k, x in enumerate(pos3))


def _row_arg(start, first_new):
    """The kernels' row argument of a range of rows: its first row, and the first it writes
    (the rows before are another range's: a chunk shifted back to end at the last row)."""
    return jnp.stack([jnp.asarray(start, jnp.int32), jnp.asarray(first_new, jnp.int32)])


def variant(eng):
    """The kernels' build variant of this engine's model: (features, heads, equivariant
    components, the spherical filters' hidden units, the entries' degrees as nibbles, the
    radial tables' rank), or None where the kernels are not written for it."""
    degrees = [int(d) for d in eng.statics["degrees"]]
    if not (eng.G == 32 and eng.nh in (4, 8) and len(degrees) == eng.nh
            and set(degrees) <= {1, 2, 3, 4} and eng.sh % 32 == 0):
        return None
    degs = sum(d << (4 * e) for e, d in enumerate(degrees))
    return (eng.F, eng.nh, eng.M, eng.sh, degs, 48 if eng.nh == 4 else 64)


def kib_per_atom(eng, precision=None):
    """What the engine holds per atom at its peak on the kernels, every layer's per-pair data
    kept for its backward, in KiB (an estimate, MARGIN aside; on water in strict mode
    so3lr-tauri-s/m/l hold ~80-95 / 120-136 / 360-406 KiB, less in fast mode with FP16 Wst):
    the fast mode's arrays, per layer the filter per pair (K F floats in strict, half in
    fast), the pair-indexed scores (2 K NH floats, no shadow slots), the projections and the
    post block's VJP inputs, the heads' VJP, and one layer's pair-indexed backward temporaries
    (``_slot_floats``)."""
    from ..engine import mode_kib
    prec = cuda_precision(precision)
    w_scale = 0.5 if prec != "strict" else 1.0
    per_layer = w_scale * eng.K * eng.F + 2 * eng.K * eng.nh + 3 * eng.F + 3 * eng.M     # floats
    floats = eng.statics["num_layers"] * per_layer + 8 * eng.F + _slot_floats(eng, prec)
    return mode_kib("fast", eng.statics) + floats * 4 / 1024


def _slot_floats(eng, precision=None):
    """One layer's backward temporaries per row, in floats (pair-indexed: K/2 unordered pairs
    per row): per pair its 6 NH scalars (``SC_pair``), and per channel copy its padded force,
    per-axis virial and ev-gradient record (``GFV_pair``)."""
    gfv = ((eng.M + 6 + 31) // 32) * 32
    return (eng.K // 2) * (6 * eng.nh + bwd_copies(variant(eng), precision) * gfv)


def chunked_kib_per_atom(eng):
    """What the engine holds per atom at its peak with the per-pair data made a chunk of rows
    at a time (chunk_kib_per_row), in KiB (MARGIN aside; so3lr-tauri-s/m/l on water in MD:
    the measured peaks within 2%). The peak is the top layer's backward: its projections and
    gradients, the neighbour rows, the MD state, and what the memory mode keeps of the layers
    below, their inputs and attention outputs; one program (jitted) holds more of the
    backward's temporaries at once than its own stage does. PME's meshes are not alive then."""
    F, M, K, L = eng.F, eng.M, eng.K, eng.statics["num_layers"]
    w = F + M
    floats = 6.5 * w + K + 145
    if eng.keep:
        floats += (L - 1) * w - F
    if eng.keep_attention:
        floats += (L - 1) * w
    if not eng.staged:
        floats += 4.8 * w
    return floats * 4 / 1024


def chunk_kib_per_row(eng, precision=None):
    """A chunk's per-pair and per-slot buffers per row, in KiB: its pairs' filters (at most K a
    row: a pair with a partner outside the chunk is the chunk's too), its pair-indexed scores
    (4 NH floats per pair, no shadow slots), the pair records and slot index, the backward's
    pair records, and its rows' projections' gradients."""
    K, F, NH = eng.K, eng.F, eng.nh
    return (K * 2 * F + K * 4 * NH + K * 12 + K + _slot_floats(eng, precision) + 5 * F) * 4 / 1024


GIB = 1 << 30
MARGIN = 1.05            # on the per-atom estimates
_MGPU_KEPT_MARGIN = 1.12
_MGPU_KEPT_OVERHEAD = 2 * GIB
_MGPU_GLOBAL_BYTES_PER_ATOM = 1536
MIN_CHUNK = 2 * GIB      # bytes for a chunk's buffers: fewer rows would spend more on duplicated pairs
CHUNK_BUDGET = (24 * GIB, 64 * GIB)  # bytes for a chunk's buffers: at least (room allowing), at most
# staged: a stage's temporaries are one allocation, which the GPU's memory, fragmented by what
# stays between the stages and steps, may not hold in one piece; the largest (every atom's
# projections, the attention output where it is made again, a chunk's buffers) at most this
# share of the free memory (larger ones failed after the first MD step)
STAGE_SHARE = 0.4

# The engine's memory modes (engine.MODES) picked for the kernels, fastest first; "default"
# is "fast" staged (each stage a program of its own: fewer temporaries alive at once, the
# same speed). The kernels serve the leaner modes too (the attention outputs, then the layer
# inputs, made again in the backward; flash_mode), but they are not picked: on the systems
# they are for, one stage holds every atom's projections in a single allocation of most of
# the GPU, which after the first step the allocator does not always find in one piece.
MODES = ("fast", "default")


def serves(mode):
    """Whether the kernels serve an engine memory mode (engine.MODES): all but the Pallas
    kernels' own, those of the attention in passes (as unsupported finds on an engine)."""
    from .. import engine as E
    kw = E.MODES[mode][0]
    return not (kw.get("split_channels") or kw.get("split_blocks"))


def unsupported(eng, precision=None):
    """Why the CUDA kernels cannot serve this engine (None: they can, memory aside)."""
    why = problem()
    if why:
        return why
    if eng.dtype != jnp.float32:
        return "float64"
    if not jax.config.jax_enable_x64:
        return "float32 positions (the kernels take float64 ones: jax_enable_x64)"
    var = variant(eng)
    if var is None:
        return "a model other than so3lr-tauri-s/m/l or so3lr (32 features per head, 4 or 8 heads of degrees 1-4)"
    prec = cuda_precision(precision)
    t = build.tiles(var) if prec == "strict" else build.fast_tiles(var)
    if t is None:
        return f"the model's kernels need more shared memory per block than this GPU's {build.smem()[0] // 1024} KiB"
    if eng.split or eng.blocks:
        return "a memory mode of the Pallas kernels' own (the attention in passes)"
    return None


def _pair_cap(eng, nl, halo_H):
    """Maximum unordered pairs stored by PairPrepV2 for ``nl`` local rows (and ``halo_H``)."""
    n, K = eng.n, eng.K
    if halo_H:
        scale = float(getattr(eng, "_pmax_scale", 1.0))
        return min(n * K // 2, nl * K, int(math.ceil((nl + 2 * halo_H) * K * 0.5 * scale)))
    return min(n * K // 2, nl * K)


def saved_state_bytes(n, K, statics, precision=None, has_l0=True):
    """Exact GPU byte footprint of one single-device kept-mode CUDA forward state."""
    L = int(statics["num_layers"])
    F = int(statics["num_features"])
    nh = int(statics["num_heads"])
    M = sum(2 * int(d) + 1 for d in statics["degrees"])
    L_att = max(0, L - (1 if has_l0 else 0))
    pmax = n * K // 2
    dt_w = 2 if cuda_precision(precision) != "strict" else 4
    pp_nbr = pmax * 48 + n * (K * 4 + 32)
    per_atom = L * n * 2 * (F + M) * 4
    per_pair = L_att * pmax * (2 * F * dt_w + 4 * nh * 4)
    return pp_nbr + per_atom + per_pair


def kept_bytes(eng, precision=None):
    """The bytes the kernels need per device with every layer's per-pair data kept."""
    if eng.nl == eng.n:
        return eng.n * kib_per_atom(eng, precision) * 1024 * MARGIN + GIB
    from ..engine import mode_kib
    prec = cuda_precision(precision)
    n, nl, K, F, M, NH, L = eng.n, eng.nl, eng.K, eng.F, eng.M, eng.nh, eng.statics["num_layers"]
    H = eng._halo_H_for_plan() if hasattr(eng, "_halo_H_for_plan") else getattr(eng, "halo_H", 0)
    nw = (nl + 2 * H) if H else n
    w_scale = 0.5 if prec != "strict" else 1.0
    pmax = _pair_cap(eng, nl, H)
    gfv = ((M + 6 + 31) // 32) * 32
    if H:
        # Compact window (nw = nl + 2*H) for x/ev/qkv (FP32 Q/K/V) + compact local (nl) for
        # x1/ev1/nbr_w, cached projections (_proj), and F=128/256 FusedPost saved z1 states.
        proj_bytes = (L - 1) * nw * (5 * F * 4 + 4 * NH * 4)
        z1_bytes = L * nl * (F + 16) * 4 if (F in (128, 256) and prec != "strict") else 0
        atom_bytes = (nw * (L * (F + M) + 8 * F) * 4
                      + nl * (L * (2 * F + 2 * M) + K) * 4
                      + n * _MGPU_GLOBAL_BYTES_PER_ATOM
                      + proj_bytes + z1_bytes)
    else:
        atom_bytes = n * (mode_kib("fast", eng.statics) * 1024 + (L * (F + M) + 8 * F) * 4) + nl * (L * (2 * F + 2 * M) * 4)
    pair_floats = L * (w_scale * 2 * F + 4 * NH) + 12 + (8 * NH + bwd_copies(variant(eng), prec) * gfv)
    pair_bytes = (pmax * pair_floats + nl * K) * 4
    return (atom_bytes + pair_bytes) * _MGPU_KEPT_MARGIN + _MGPU_KEPT_OVERHEAD


def plan(eng, free, precision=None):
    """(bytes for a chunk's buffers, None) for the kernels on this engine in free bytes: None
    where every layer's per-pair data fits for its backward (in a mode keeping the attention
    outputs), else a chunk's (CHUNK_BUDGET) next to the per-atom arrays of the engine's mode;
    or (None, why) where neither fits."""
    if eng.keep_attention and kept_bytes(eng, precision) <= free:
        return None, None
    room = free - eng.n * chunked_kib_per_atom(eng) * 1024 * MARGIN - GIB
    # half the room, between the bounds: larger chunks make fewer pairs twice (at their edges)
    budget = min(room, max(CHUNK_BUDGET[0], min(room / 2, CHUNK_BUDGET[1])))
    if eng.staged:
        stage = 4 * eng.n * (5 * eng.F + (0 if eng.keep_attention else eng.F + eng.M))
        budget = min(budget, STAGE_SHARE * free - stage)
    if budget < min(MIN_CHUNK, eng.nl * chunk_kib_per_row(eng, precision) * 1024):
        need = eng.n * chunked_kib_per_atom(eng) * 1024 * MARGIN + GIB + MIN_CHUNK
        return None, (f"{eng.n} atoms need ~{need / GIB:.0f} GiB of the {free / GIB:.0f} free, a chunk of rows "
                      f"at a time, and a stage's temporaries in one piece")
    return budget, None


def pick_mode(n, free, params, statics, precision=None):
    """(the fastest of MODES in which the kernels fit n atoms in free bytes (their per-pair
    data kept, or a chunk of rows at a time), None), or (None, why): they do not serve this
    model here, or it fits none (the Pallas kernels' modes go further)."""
    from .. import engine as E
    # what the estimates read of an engine for these atoms, as the engine would make it
    F, nh, G, M, sh = E.model_widths(params, statics)
    eng = types.SimpleNamespace(n=n, nl=n, statics=statics, dtype=statics.get("dtype", jnp.float32), F=F, nh=nh,
                                G=G, M=M, sh=sh, K=E.neighbour_rows(float(statics["cutoff"])), split=False,
                                blocks=False, keep=True, keep_attention=True, staged=False)
    why = unsupported(eng, precision)
    if why:
        return None, why
    for name in MODES:
        kw, eng.staged = E.MODES[name][:2]
        eng.keep = kw.get("keep_layer_inputs", True)
        eng.keep_attention = kw.get("keep_attention", False) and eng.keep
        why = plan(eng, free, precision)[1]
        if why is None:
            return name, None
    return None, why


def low_rank(T, D, rank, spacing=None, rmin_idx=0, rel_tol=None, d_tol=None, return_f64=False):
    """T, D [nodes, F] -> coefficients of T and D on the top ``rank`` right singular vectors
    of T (spacing None) or of [T; spacing D] on physical rows ``>= rmin_idx``, those vectors
    ``[rank, F]``, and the effective rank ``r_eff`` (multiple of 4) meeting ``rel_tol``/``d_tol``."""
    T, D = np.asarray(T, np.float64), np.asarray(D, np.float64)
    Tp = T[rmin_idx:] if (rmin_idx > 0 and rmin_idx < T.shape[0] - 4) else T
    Dp = D[rmin_idx:] if (rmin_idx > 0 and rmin_idx < D.shape[0] - 4) else D
    basis = Tp if spacing is None else np.concatenate([Tp, spacing * Dp], axis=0)
    V = np.linalg.svd(basis, full_matrices=False)[2][:rank].T
    r_eff = rank
    if rel_tol is not None:
        tn, dn = float(np.linalg.norm(Tp)), float(np.linalg.norm(Dp))
        if tn > 0.0:
            for r in range(4, rank + 1, 4):
                Vr = V[:, :r]
                t_ok = float(np.linalg.norm(Tp - (Tp @ Vr) @ Vr.T)) / tn < rel_tol
                d_ok = (d_tol is None or dn == 0.0
                        or float(np.linalg.norm(Dp - (Dp @ Vr) @ Vr.T)) / dn < d_tol)
                if t_ok and d_ok:
                    r_eff = r
                    break
    if r_eff < rank:
        V = V.copy()
        V[:, r_eff:] = 0.0
    if return_f64:
        return T @ V, D @ V, jnp.asarray(V.T, jnp.float32), r_eff
    return jnp.asarray(T @ V, jnp.float32), jnp.asarray(D @ V, jnp.float32), jnp.asarray(V.T, jnp.float32), r_eff


def _system_rmin_idx(eng):
    """Lowest radial-table node index covering all element pairs in the system (uses ``eng.zu``
    so domain-decomposed engines with placeholder ``eng.z`` still include every species)."""
    rm_n = int(round(int(eng.rmin.size) ** 0.5))
    rm = np.asarray(eng.rmin, np.float64).reshape(rm_n, rm_n)
    z_present = (np.asarray(eng.zu, np.int32) if hasattr(eng, "zu") else np.unique(np.asarray(eng.z))) - 1
    rmin_sys = float(np.min(rm[np.ix_(z_present, z_present)])) if len(z_present) else 0.0
    h_tab = float(eng.scal[1]) * TABLE_SUB
    return max(0, int(np.floor(rmin_sys / h_tab)))


def _monomial_cubic_tables(u_v, u_d, h, mixed_fp16=False):
    """Precompute contiguous monomial cubic forward and derivative tables from float64
    Hermite nodal values/derivatives.
    mixed_fp16=False: FP32 coefficients for both value and derivative tables (strict mode).
    mixed_fp16=True: mixed precision — FP32 leading terms (c0, d0) + FP16 higher-order terms
    (c1..3, d1..2) packed into 128B cache-line aligned 16-column blocks (fast mode)."""
    u_v = np.asarray(u_v, np.float64)
    u_d = np.asarray(u_d, np.float64)
    n_int, R = u_v.shape[0] - 1, u_v.shape[1]
    f0, f1 = u_v[:-1], u_v[1:]
    d0, d1 = u_d[:-1], u_d[1:]
    c0 = f0
    c1 = h * d0
    c2 = 3.0 * (f1 - f0) - h * (2.0 * d0 + d1)
    c3 = 2.0 * (f0 - f1) + h * (d0 + d1)
    inv_h = 1.0 / h
    dd0 = d0
    dd1 = (2.0 * inv_h) * c2
    dd2 = (3.0 * inv_h) * c3
    rc = R // 16
    if mixed_fp16:
        c0_v = np.ascontiguousarray(c0.reshape(n_int, rc, 16), np.float32).view(np.float16)
        c12 = (np.stack([c1, c2], axis=1)
               .reshape(n_int, 2, rc, 4, 4)
               .transpose(0, 2, 3, 1, 4)
               .reshape(n_int, rc, 32)
               .astype(np.float16))
        c3_h = c3.reshape(n_int, rc, 16).astype(np.float16)
        tf_out = jnp.asarray(np.ascontiguousarray(np.concatenate([c0_v, c12, c3_h], axis=2), np.float16))
        d0_v = np.ascontiguousarray(dd0.reshape(n_int, rc, 16), np.float32).view(np.float16)
        d12 = (np.stack([dd1, dd2], axis=1)
               .reshape(n_int, 2, rc, 4, 4)
               .transpose(0, 2, 3, 1, 4)
               .reshape(n_int, rc, 32)
               .astype(np.float16))
        td_out = jnp.asarray(np.ascontiguousarray(np.concatenate([d0_v, d12], axis=2), np.float16))
    else:
        tab_f = np.stack([c0, c1, c2, c3], axis=1).reshape(n_int, 4, rc, 16).transpose(0, 2, 1, 3)
        tf_out = jnp.asarray(np.ascontiguousarray(tab_f, np.float32))
        tab_d = np.stack([dd0, dd1, dd2], axis=1).reshape(n_int, 3, rc, 16).transpose(0, 2, 1, 3)
        td_out = jnp.asarray(np.ascontiguousarray(tab_d, np.float32))
    return tf_out, td_out


def _pack_qk_mma16(q, k, nh):
    """Pack (n, F) Q, K into coalesced MMA-native [n, nh, 2(half), 4(tig), 2(q/k), 2(ntl&1), 2(sub2)] FP16."""
    n = q.shape[0]
    qf = q.reshape(n, nh, 2, 2, 4, 2)
    kf = k.reshape(n, nh, 2, 2, 4, 2)
    return jnp.stack([qf, kf], axis=4).transpose(0, 1, 2, 5, 4, 3, 6).reshape(n, nh * 32, 2).astype(jnp.float16)


def _var_tag(var):
    """A variant and this GPU's architecture, for FFI target names."""
    return "_".join(f"{v:x}" if i == 4 else str(v) for i, v in enumerate(var)) + f"_{build.arch()}"


def _register_targets(prefix, targets):
    for name, (lib, sym) in targets.items():
        jax.ffi.register_ffi_target(f"{prefix}_{name}", jax.ffi.pycapsule(getattr(lib, sym)), platform="CUDA")


def ffi_prefix(var, precision=None, qk16=None):
    """The FFI target names' prefix of a variant's kernels as built for this GPU (its
    architecture, precision mode and tiles), registered once per process. The names depend on
    these alone, so the jitted programs hit the persistent compilation cache from one process
    to the next."""
    prec = cuda_precision(precision)
    is_qk16 = (prec != "strict") if qk16 is None else (bool(qk16) and prec != "strict")
    t = build.tiles(var) if prec == "strict" else build.fast_tiles(var)
    flags_tag = "" if prec == "strict" else f"_{prec}{'_qk16' if is_qk16 else ''}"
    prefix = (f"so3lr_flash_cuda_{_var_tag(var)}{flags_tag}_"
              + "_".join(str(int(v)) for tile in t.values() for v in tile))
    _register(prefix, var, prec, is_qk16)
    return prefix


def layer0_prefix(var, elements):
    """The FFI target names' prefix of layer 0's table kernels (``layer0.py``) of a variant for
    up to ``elements`` elements (a power of two), registered once per process."""
    prefix = f"so3lr_flash_cuda_l0_{_var_tag(var)}_t{elements}"
    _register_layer0(prefix, var, elements)
    return prefix


@functools.cache
def _register_layer0(prefix, var, elements):
    lib = build.load_layer0(var, elements)
    _register_targets(prefix, {
        "fwd": (lib, "L0Fwd"),
        "bwd": (lib, "L0Bwd"),
        "fwd_pg": (lib, "L0FwdAtomPG"),
        "bwd_pair": (lib, "L0BwdPair"),
    })


@functools.cache
def _register(prefix, var, prec, qk16=False):
    libs = load_kernels(var, prec, qk16=qk16)
    _register_targets(prefix, {
        "grid": (libs["geom"], "BuildGridFast"),
        "ell": (libs["geom"], "EllSort"),
        "ell_filter": (libs["geom"], "EllFilter"),
        "prep": (libs["geom"], "PairPrepV2"),
        "slab_sort": (libs["geom"], "SlabSort"),
        "unsort_f3": (libs["geom"], "UnsortF3"),
        "verlet_step": (libs["geom"], "VerletStep"),
        "qk_pack_f32": (libs["geom"], "FusedQKNormPackF32"),
        "qk_bwd": (libs["geom"], "FusedQKNormBwd"),
        "post_fwd_fp16x3": (libs["post"], "FusedPostFwdFP16X3"),
        "post_bwd_fp16x3": (libs["post"], "FusedPostBwdFP16X3"),
        "post_fwd_saved_fp16x3": (libs["post"], "FusedPostFwdSavedFP16X3"),
        "post_bwd_saved_fp16x3": (libs["post"], "FusedPostBwdSavedFP16X3"),
        "post_bwd_saved_fp16x3_g16": (libs["post"], "FusedPostBwdSavedFP16X3_G16"),
        "post_fwd_v2_fp16x3": (libs["post"], "FusedPostFwdV2FP16X3"),
        "post_bwd_v2_fp16x3": (libs["post"], "FusedPostBwdV2FP16X3"),
        "post_bwd_v2_fp16x3_g16": (libs["post"], "FusedPostBwdV2FP16X3_G16"),
        "heads_fwd_fp16x3": (libs["post"], "FusedHeadsFwdFP16X3"),
        "heads_bwd_fp16x3": (libs["post"], "FusedHeadsBwdFP16X3"),
        "post_fwd_v2_tf32x3": (libs["post"], "FusedPostFwdV2TF32X3"),
        "post_bwd_v2_tf32x3": (libs["post"], "FusedPostBwdV2TF32X3"),
        "heads_fwd_tf32x3": (libs["post"], "FusedHeadsFwdTF32X3"),
        "heads_bwd_tf32x3": (libs["post"], "FusedHeadsBwdTF32X3"),
        "post_fwd_v2_256_fp16x3": (libs["post"], "FusedPostFwdV2_256_FP16X3"),
        "post_bwd_v2_256_fp16x3": (libs["post"], "FusedPostBwdV2_256_FP16X3"),
        "post_bwd_v2_256_fp16x3_g16": (libs["post"], "FusedPostBwdV2_256_FP16X3_G16"),
        "heads_fwd_v2_256_fp16x3": (libs["post"], "FusedHeadsFwdV2_256_FP16X3"),
        "heads_bwd_v2_256_fp16x3": (libs["post"], "FusedHeadsBwdV2_256_FP16X3"),
        "post_fwd_v2_256_tf32x3": (libs["post"], "FusedPostFwdV2_256_TF32X3"),
        "post_bwd_v2_256_tf32x3": (libs["post"], "FusedPostBwdV2_256_TF32X3"),
        "heads_fwd_v2_256_tf32x3": (libs["post"], "FusedHeadsFwdV2_256_TF32X3"),
        "heads_bwd_v2_256_tf32x3": (libs["post"], "FusedHeadsBwdV2_256_TF32X3"),
        "post_fwd_256": (libs["post"], "FusedPostFwd256"),
        "post_bwd_256": (libs["post"], "FusedPostBwd256"),
        "heads_fwd_128": (libs["post"], "FusedHeadsFwd128"),
        "heads_bwd_128": (libs["post"], "FusedHeadsBwd128"),
        "heads_fwd_256": (libs["post"], "FusedHeadsFwd256"),
        "heads_bwd_256": (libs["post"], "FusedHeadsBwd256"),
        "proj_fwd_tf32x3_f32": (libs["post"], "FusedProjectFwdTF32X3_F32"),
        "proj_bwd_tf32x3_f32": (libs["post"], "FusedProjectBwdTF32X3_F32"),
        "proj_fwd_fp16x3_qk16_v16": (libs["post"], "FusedProjectFwdFP16X3_QK16_V16"),
        "proj_bwd_fp16x3_qk16": (libs["post"], "FusedProjectBwdFP16X3_QK16"),
        "proj_fwd_fp16x3_qk32_v16": (libs["post"], "FusedProjectFwdFP16X3_QK32_V16"),
        "proj_bwd_fp16x3_qk32": (libs["post"], "FusedProjectBwdFP16X3_QK32"),
        "fwd": (libs["fwd"], "AttPair"),
        "msg": (libs["fwd"], "AttMsg"),
        "bwd": (libs["bwd"], "BwdPair7"),
        "gather": (libs["bwd"], "BwdGather"),
        "gather_gfv": (libs["bwd"], "BwdGatherGFV"),
        "gather_proj": (libs["bwd"], "BwdGatherProj"),
        "lr": (libs["lr"], "LongRange"),
        "lr_fast": (libs["lr"], "LongRangeFast3"),
        "lr_fast_m": (libs["lr"], "LongRangeFast3M"),
        "pme_spread": (libs["lr"], "PmeSpread"),
        "pme_gather": (libs["lr"], "PmeGather"),
        "pme_spread2": (libs["lr"], "PmeSpread2"),
        "pme_gather2": (libs["lr"], "PmeGather2"),
        "pme_spread2_batch": (libs["lr"], "PmeSpread2Batch"),
        "pme_gather2_batch": (libs["lr"], "PmeGather2Batch"),
        "pme_spread_slab": (libs["lr"], "PmeSpreadSlab"),
        "pme_spread2_slab": (libs["lr"], "PmeSpread2Slab"),
        "pme_gather_win": (libs["lr"], "PmeGatherWin"),
        "pme_gather2_win": (libs["lr"], "PmeGather2Win"),
        "pme_kspace_virial": (libs["lr"], "PmeKspaceVirial"),
        "pme_kspace_virial2": (libs["lr"], "PmeKspaceVirial2"),
    })
    fn = libs["post"].PostSmemSizes
    fn.argtypes = [ctypes.POINTER(ctypes.c_int)]
    fn.restype = None
    sizes = (ctypes.c_int * 5)()
    fn(sizes)
    return tuple(int(s) for s in sizes)


class CudaKernels:
    """The engine's CUDA methods: build (grid counting sort, sorted neighbour rows, pair
    records and short-range repulsion), the layers' forward and backward (pair-indexed
    attention with packed Q/K, fused QKV projection and post-attention blocks in fast mode),
    the long range (warp-tiled Newton's 3rd law with exact fallback for small boxes / multi-GPU),
    PME spread/gather, and the heads with their VJP reused. In chunks (``chunk`` rows, or as
    many as ``budget`` bytes hold) the per-pair data is made a chunk of rows at a time, in the
    forward for the scores and again in the backward, instead of kept for every layer (for
    systems whose per-pair data does not fit), and the kernels serve the engine's attention
    alone: a chunk's pairs are those of its rows, a pair with a partner outside the chunk made
    by both chunks, as the devices do."""

    def __init__(self, eng, chunk=None, free=None, precision=None):
        self.eng = eng
        self.precision = cuda_precision(precision)
        self._chunk, self._free = chunk, free         # rows asked for, or the bytes planned in
        self._budget = None if free is None else plan(eng, free, self.precision)[0]     # a chunk's (None: kept)
        self.variant = variant(eng)
        NH = self.variant[1]
        self.rank = self.variant[5] if self.precision == "strict" else 32
        self.is_fp16 = (self.precision != "strict")
        self.use_qk16 = (self.is_fp16 and bool(eng.statics["qk_norm"]))
        self.use_v16 = self.is_fp16
        self.use_g16 = self.is_fp16
        self.rad16 = self.is_fp16
        self.copies = bwd_copies(self.variant, self.precision)      # of the per-pair forces and ev gradients
        self.prefix = ffi_prefix(self.variant, self.precision, qk16=self.use_qk16)
        req_proj, req_p128, req_p256, req_h128, req_h256 = _register(
            self.prefix, self.variant, self.precision, self.use_qk16)
        self._post_prec_ov = None
        self._heads_prec_ov = None
        self._proj_prec_ov = None

        # layer 0 on element-pair tables: its kernels for the system's elements, on the other
        # layers' grid (every TABLE_SUB-th node: the float32 derivatives + monomial cubic table);
        # where they do not build or load, layer 0 runs on the Pallas table kernels
        self.l0_prefix = None
        if eng._l0 is not None:
            l0 = eng._l0
            if l0.sub == TABLE_SUB:
                l0_sub = np.asarray(l0.tab, np.float64).reshape(-1, l0.nodes, 4 * eng.nh)
                self.l0_tab, self.l0_nodes = l0.tab, l0.nodes
            else:
                l0_sub = np.asarray(l0.tab, np.float64).reshape(-1, l0.nodes, 4 * eng.nh)[:, ::TABLE_SUB, :]
                self.l0_tab = jnp.asarray(np.ascontiguousarray(l0_sub.reshape(-1, 4 * eng.nh), np.float32))
                self.l0_nodes = l0_sub.shape[1]
            self.l0_n_int = self.l0_nodes - 1
            nv_l0 = 2 * eng.nh
            c_off = np.asarray(l0.C, np.float64)[:, None, :]
            l0_sub_c = l0_sub.copy()
            l0_sub_c[:, :, :nv_l0] += c_off
            self.l0_tab_c = jnp.asarray(np.ascontiguousarray(l0_sub_c.reshape(-1, 4 * eng.nh), np.float32))
            f0, f1 = l0_sub[:, :-1, :nv_l0], l0_sub[:, 1:, :nv_l0]
            d0, d1 = l0_sub[:, :-1, nv_l0:], l0_sub[:, 1:, nv_l0:]
            h_l0 = float(eng.scal[1]) * TABLE_SUB
            m0 = c_off + f0
            m1 = h_l0 * d0
            m2 = 3.0 * (f1 - f0) - h_l0 * (2.0 * d0 + d1)
            m3 = 2.0 * (f0 - f1) + h_l0 * (d0 + d1)
            self.l0_mtab = jnp.asarray(np.ascontiguousarray(np.stack([m0, m1, m2, m3], axis=2), np.float32))
            try:
                self.l0_prefix = layer0_prefix(self.variant, l0.TP)
            except (BuildError, OSError) as e:
                logger.warning("Flash: layer 0's CUDA kernels not built (%s); Pallas ones", str(e).splitlines()[0][:160])

        self.layers = []
        self._W_qkv = eng._W_qkv
        self._W_qkv_bwd = []
        h_tab = float(eng.scal[1]) * TABLE_SUB
        rmin_idx = _system_rmin_idx(eng)
        rad_tol = 1e-5 if self.is_fp16 else 1e-7
        rad_dtol = 2e-5 if self.is_fp16 else 1e-6
        dead_thr = 1e-5 if self.is_fp16 else 1e-6
        for li in range(eng.statics["num_layers"]):
            p = eng.params[f"layers_{li}"]["attention_block"]
            sf = lambda name, k: p[f"{name}_layer_{k}"]
            W = []
            sh_effs = []
            for ch_name in ("spherical_filter1", "spherical_filter2"):
                w1 = np.asarray(sf(ch_name, 1)["kernel"], np.float32)
                b1 = np.asarray(sf(ch_name, 1)["bias"], np.float32)
                w2 = np.asarray(sf(ch_name, 2)["kernel"], np.float32)
                b2 = np.asarray(sf(ch_name, 2)["bias"], np.float32)
                rn = np.linalg.norm(w2.astype(np.float64), axis=1)
                perm = np.argsort(-rn)
                w1, b1, w2 = w1[:, perm].copy(), b1[perm].copy(), w2[perm, :].copy()
                rn_s = rn[perm]
                rmax = float(rn_s[0]) if len(rn_s) else 0.0
                n_act = int(np.sum(rn_s > dead_thr * rmax)) if rmax > 0.0 else eng.sh
                sh_e = min(eng.sh, max(4, ((n_act + 3) // 4) * 4))
                if sh_e < eng.sh:
                    w2[sh_e:, :] = 0.0
                W.extend([jnp.asarray(w1), jnp.asarray(b1), jnp.asarray(w2), jnp.asarray(b2)])
                sh_effs.append(sh_e)
            t = [x[::TABLE_SUB] for x in eng.tables[li]]
            u1v, u1d, v1, r1_e = low_rank(t[0], t[1], self.rank, h_tab, rmin_idx=rmin_idx,
                                          rel_tol=rad_tol, d_tol=rad_dtol, return_f64=True)
            u2v, u2d, v2, r2_e = low_rank(t[2], t[3], self.rank, h_tab, rmin_idx=rmin_idx,
                                          rel_tol=rad_tol, d_tol=rad_dtol, return_f64=True)
            tf1, td1 = _monomial_cubic_tables(u1v, u1d, h_tab, mixed_fp16=self.rad16)
            tf2, td2 = _monomial_cubic_tables(u2v, u2d, h_tab, mixed_fp16=self.rad16)
            self.layers.append(dict(W=W, tabs=[tf1, td1, tf2, td2], V=[v1, v2],
                                    eff=(sh_effs[0], sh_effs[1], r1_e, r2_e)))
            w_f64 = np.asarray(self._W_qkv[li], np.float64)
            w_t = w_f64.reshape(NH, 5, 32, 32).transpose(0, 1, 3, 2)
            if self.is_fp16:
                w_hi = w_t.astype(np.float16)
                w_lo = ((w_t - w_hi.astype(np.float64)) * 2048.0).astype(np.float16)
                self._W_qkv_bwd.append((
                    jnp.asarray(np.ascontiguousarray(
                        w_hi.reshape(NH, 5, 2, 2, 8, 2, 2, 4, 2)
                            .transpose(0, 2, 1, 5, 4, 7, 3, 6, 8)
                            .reshape(NH, 2, 5, 2, 32, 8)), jnp.float16),
                    jnp.asarray(np.ascontiguousarray(
                        w_lo.reshape(NH, 5, 2, 2, 8, 2, 2, 4, 2)
                            .transpose(0, 2, 1, 5, 4, 7, 3, 6, 8)
                            .reshape(NH, 2, 5, 2, 32, 8)), jnp.float16),
                ))
            else:
                w_32 = w_t.reshape(NH, 5, 2, 16, 32).transpose(0, 2, 1, 3, 4).reshape(NH * 10, 16, 32)
                w_f32 = np.ascontiguousarray(w_32, dtype=np.float32)
                u_hi = ((w_f32.view(np.uint32) + np.uint32(0x1000)) & np.uint32(0xFFFFE000)).astype(np.uint32)
                r_f32 = np.ascontiguousarray(w_32 - u_hi.view(np.float32).astype(np.float64), dtype=np.float32)
                u_lo = ((r_f32.view(np.uint32) + np.uint32(0x1000)) & np.uint32(0xFFFFE000)).astype(np.uint32)
                pack_tf32 = lambda u: jnp.asarray(np.ascontiguousarray(
                    u.reshape(NH * 10, 1, 2, 8, 4, 2, 4)
                     .transpose(0, 4, 1, 3, 6, 2, 5)
                     .reshape(-1).view(np.float32)), jnp.float32)
                self._W_qkv_bwd.append((pack_tf32(u_hi), pack_tf32(u_lo)))

        self.scal = eng.scal.at[1].multiply(TABLE_SUB).at[2].divide(TABLE_SUB)
        self.pair_tables = (eng.phi_v[::PAIR_SUB], eng.phi_d[::PAIR_SUB], eng.c6lr_v[::PAIR_SUB], eng.c6lr_d[::PAIR_SUB])
        self._orig_build = eng.build
        self._orig_build_grid = eng.build_grid
        self._orig_project = eng._project
        self._orig_post = eng._post
        self._orig_heads = eng._heads
        self._orig_head_local = eng._head_local
        self._orig_head_backward = eng._head_backward
        self._calls = {}                  # the FFI calls per layout of the rows and range (_sized)
        self._pp = None                   # the current trace's pair records (PI, PG, PIDX, off)
        self._pord = None                 # optional pre-wrapped ordered positions from BuildGridFast
        self._nbr_w = None                # compact window neighbour indices when halo_H > 0
        self._elem_win = None             # window element indices when halo_H > 0
        self._halo_over = None            # slab halo overflow flag when halo_H > 0
        self._pair_over = None            # pair capacity overflow flag
        self._pme_over = None             # PME local-window overflow flag
        self._post_vjp, self._proj, self._heads_vjp = {}, {}, None
        self._post_saved, self._l2_l0, self._l2_gl0 = {}, None, None
        self._staged_trace = False
        self._heads_vjp_hits = 0
        self._fused_heads_hits = 0
        # Fused per-atom kernels: TF32x3 / FP16x3 _project, 22-bit FP16x3 _post (F=128 V2 / F=256)
        # and _heads (F=128 standalone & folded / F=256, fast mode only).
        # Dynamic shared-memory requirements come directly from post.cu's PostSmemSizes().
        st = eng.statics
        is_f32 = (st["dtype"] == jnp.float32)
        max_optin = build.smem()[0]
        self._use_fused_proj = is_f32 and (eng.nh in (4, 8)) and (max_optin >= req_proj)
        self._use_proj_fp16x3 = self._use_fused_proj and self.is_fp16
        self._use_gather_proj = (
            is_f32 and eng.nh in (4, 8) and self._use_fused_proj
            and ((self.is_fp16 and self.use_g16 and self.copies == 1 and self._use_proj_fp16x3)
                 or (not self.is_fp16 and not self.use_qk16 and not self.use_g16 and self.copies in (1, 2)))
        )
        can_p128 = (eng.F == 128 and eng.nh == 4 and eng.M == 24 and max_optin >= req_p128)
        can_p256 = (eng.F == 256 and eng.nh == 8 and eng.M == 48 and not st["ln2"] and max_optin >= req_p256)
        self._fused_post_kind = (128 if can_p128 else 256) if (is_f32 and self.is_fp16 and (can_p128 or can_p256)) else None
        can_pv2_128 = (eng.F == 128 and eng.nh == 4 and eng.M == 24)
        can_pv2_256 = (eng.F == 256 and eng.nh == 8 and eng.M == 48)
        self._post_v2_kind = (
            (128 if can_pv2_128 else 256)
            if (is_f32 and self.is_fp16 and st["ln1"] and not st["ln2"] and st["rms_norm"]
                and (can_pv2_128 or can_pv2_256) and max_optin >= 65536)
            else None
        )
        self._use_post_v2 = (self._post_v2_kind is not None
                             and not eng.staged and self.chunk is None and eng.keep)
        self._res_lambdas = [float(v) for v in np.asarray(eng.params["resid_lambdas"], np.float64)]
        self._x0_lambdas = [float(v) for v in np.asarray(eng.params["x0_lambdas"], np.float64)]
        self._post_args = []
        self._post_v2_args = []

        def _pack_fp16x3_3(mats_f64):
            dim = mats_f64[0].shape[0]
            nt = dim // 16
            w6 = np.stack([mats_f64[0].T, mats_f64[1].T, mats_f64[2].T,
                           mats_f64[0], mats_f64[1], mats_f64[2]], axis=0)
            w6_hi = w6.astype(np.float16)
            w6_lo = ((w6 - w6_hi.astype(np.float64)) * 2048.0).astype(np.float16)
            w6_lo_p = (w6_lo.reshape(6, nt, 2, 8, nt, 2, 4, 2)
                       .transpose(0, 4, 1, 3, 6, 2, 5, 7)
                       .reshape(6, dim, dim))
            return jnp.asarray(w6_hi[:3], jnp.float16), jnp.asarray(w6_lo_p, jnp.float16)

        def _pack_mma_l1(w_arr, use_fp16):
            m_cnt, n_out, k_in = w_arr.shape
            nt_n = n_out // 16
            if use_fp16:
                kt_k = k_in // 16
                w_hi = w_arr.astype(np.float16)
                w_lo = ((w_arr - w_hi.astype(np.float64)) * 2048.0).astype(np.float16)
                pack = lambda a: jnp.asarray(np.ascontiguousarray(
                    a.reshape(m_cnt, nt_n, 2, 8, kt_k, 2, 4, 2)
                     .transpose(0, 4, 1, 3, 6, 2, 5, 7)
                     .reshape(-1)), jnp.float16)
                return pack(w_hi), pack(w_lo)
            kt_k = k_in // 8
            w_f32 = np.ascontiguousarray(w_arr, dtype=np.float32)
            u_hi = ((w_f32.view(np.uint32) + np.uint32(0x1000)) & np.uint32(0xFFFFE000)).astype(np.uint32)
            r_f32 = np.ascontiguousarray(w_arr - u_hi.view(np.float32).astype(np.float64), dtype=np.float32)
            u_lo = ((r_f32.view(np.uint32) + np.uint32(0x1000)) & np.uint32(0xFFFFE000)).astype(np.uint32)
            pack = lambda u: jnp.asarray(np.ascontiguousarray(
                u.reshape(m_cnt, nt_n, 2, 8, kt_k, 2, 4)
                 .transpose(0, 4, 1, 3, 6, 2, 5)
                 .reshape(-1).view(np.float32)), jnp.float32)
            return pack(u_hi), pack(u_lo)

        if self._fused_post_kind is not None or self._post_v2_kind is not None:
            ones = jnp.ones((eng.F,), jnp.float32)
            zeros = jnp.zeros((eng.F,), jnp.float32)
            mdeg_m = eng.mdeg[:eng.M].astype(jnp.int32)
            cdeg_f = eng.cdeg.astype(jnp.float32)
            F = eng.F
            for li in range(st["num_layers"]):
                pl_ = eng.params[f"layers_{li}"]
                W1 = np.asarray(pl_["res_mlp_1_layer_1"]["kernel"], np.float64)
                b1 = jnp.asarray(pl_["res_mlp_1_layer_1"]["bias"], jnp.float32)
                W2 = np.asarray(pl_["res_mlp_1_layer_2"]["kernel"], np.float64)
                b2 = jnp.asarray(pl_["res_mlp_1_layer_2"]["bias"], jnp.float32)
                ex_p = pl_["exchange_block"]["mlp_layer_2"]
                Wex = jnp.asarray(ex_p["kernel"], jnp.float32)
                Wxs = np.asarray(ex_p["kernel"][:F, :F], np.float64)
                bex = jnp.asarray(ex_p["bias"] if ("bias" in ex_p and ex_p["bias"] is not None)
                                  else jnp.zeros((F + eng.nh,), jnp.float32), jnp.float32)
                if self._fused_post_kind is not None:
                    W_hi, W_lo = _pack_fp16x3_3((W1, W2, Wxs))
                    ln1_p = pl_.get("layer_normalization_1") or {}
                    ln2_p = pl_.get("layer_normalization_2") or {}
                    self._post_args.append((
                        W_hi, W_lo, b1, b2, Wex, bex,
                        jnp.asarray(ln1_p.get("scale", ones), jnp.float32),
                        jnp.asarray(ln1_p.get("bias", zeros), jnp.float32),
                        jnp.asarray(ln2_p.get("scale", ones), jnp.float32),
                        jnp.asarray(ln2_p.get("bias", zeros), jnp.float32),
                        mdeg_m, cdeg_f,
                    ))
                if self._post_v2_kind is not None:
                    w6 = np.stack([W1.T, W2.T, Wxs.T, W1, W2, Wxs], axis=0)
                    Whi_v2, Wlo_v2 = _pack_mma_l1(w6, self.is_fp16)
                    self._post_v2_args.append((Whi_v2, Wlo_v2, b1, b2, Wex, bex, mdeg_m, cdeg_f))
        self._use_folded_heads = False
        self._folded_heads_args = None
        if self._use_post_v2 and not st["legacy"] and max_optin >= 65536:
            F = eng.F
            ep = eng.params["observables_0"]
            pc = ep["electrostatic_energy"]["partial_charges"]
            h_layers = [
                ep["energy_dense_regression"],
                pc["charge_dense_regression_vec"],
                eng.params["observables_2"]["hirshfeld_ratios_dense_regression"],
                eng.params["observables_3"]["c6_ratios_dense_regression"],
            ]
            if (all("kernel" in l and "bias" in l and l["bias"] is not None for l in h_layers)
                    and [l["kernel"].shape for l in h_layers] == [(F, 128), (F, 128), (F, 64), (F, 64)]):
                li_last = st["num_layers"] - 1
                ex_last = eng.params[f"layers_{li_last}"]["exchange_block"]["mlp_layer_2"]
                Wex_l = np.asarray(ex_last["kernel"], np.float64)
                Ws_l = Wex_l[:F, :F].copy()
                Ws_l[np.arange(F), np.arange(F)] += 1.0
                We_l = Wex_l[F:F + eng.nh, :F]
                bs_l = (np.asarray(ex_last["bias"][:F], np.float64)
                        if ("bias" in ex_last and ex_last["bias"] is not None) else np.zeros((F,), np.float64))
                W_H1 = np.concatenate([np.asarray(l["kernel"], np.float64) for l in h_layers], axis=1)
                b_H1 = np.concatenate([np.asarray(l["bias"], np.float64) for l in h_layers], axis=0)
                W_fold = Ws_l @ W_H1
                We_l0 = We_l @ W_H1
                b1_fold = bs_l @ W_H1 + b_H1
                M0, M1, M2 = W_fold[:, 0:128], W_fold[:, 128:256], W_fold[:, 256:384]
                if F == 128:
                    wh6 = np.stack([M0.T, M1.T, M2.T, M0, M1, M2], axis=0)
                    Wh_hi, Wh_lo = _pack_mma_l1(wh6, self.is_fp16)
                else:
                    wf3 = np.stack([M0.T, M1.T, M2.T], axis=0)
                    wb6 = np.stack([M0[:128], M0[128:], M1[:128], M1[128:], M2[:128], M2[128:]], axis=0)
                    wf_hi, wf_lo = _pack_mma_l1(wf3, self.is_fp16)
                    wb_hi, wb_lo = _pack_mma_l1(wb6, self.is_fp16)
                    Wh_hi = jnp.concatenate([wf_hi, wb_hi])
                    Wh_lo = jnp.concatenate([wf_lo, wb_lo])
                hi = int(st["head_index"])
                ef = ep["energy_dense_final"]
                w_e2 = np.asarray(ef["kernel"][:, hi], np.float64)
                b_e2 = float(ef["bias"][hi]) if ("bias" in ef and ef["bias"] is not None) else 0.0
                e_sc = np.asarray(ep["atomic_scales"][:, hi], np.float64)
                e_off = np.asarray(ep["energy_offset"][:, hi], np.float64) + b_e2 * e_sc
                qf = pc["charge_dense_final_vec"]
                w_q2 = np.asarray(qf["kernel"][:, 0], np.float64)
                b_q2 = float(qf["bias"][0]) if ("bias" in qf and qf["bias"] is not None) else 0.0
                q_sh = np.asarray(pc["Embed_0"]["embedding"][:, 0], np.float64) + b_q2
                af = eng.params["observables_2"]["hirshfeld_ratios_dense_final"]
                w_a2 = np.asarray(af["kernel"][:, 0], np.float64)
                b_a2 = float(af["bias"][0]) if ("bias" in af and af["bias"] is not None) else 0.0
                a_sh = np.asarray(eng.params["observables_2"]["Embed_0"]["embedding"][:, 0], np.float64) + b_a2
                cf = eng.params["observables_3"]["c6_ratios_dense_final"]
                w_c2 = np.asarray(cf["kernel"][:, 0], np.float64)
                b_c2 = float(cf["bias"][0]) if ("bias" in cf and cf["bias"] is not None) else 0.0
                c_sh = np.asarray(eng.params["observables_3"]["Embed_0"]["embedding"][:, 0], np.float64) + b_c2
                w2_all = np.concatenate([w_e2, w_q2, w_a2, w_c2], axis=0)
                self._folded_heads_args = (
                    Wh_hi, Wh_lo,
                    jnp.asarray(We_l0, jnp.float32), jnp.asarray(b1_fold, jnp.float32),
                    jnp.asarray(w2_all, jnp.float32), jnp.asarray(e_sc, jnp.float32),
                    jnp.asarray(e_off, jnp.float32), jnp.asarray(q_sh, jnp.float32),
                    jnp.asarray(a_sh, jnp.float32), jnp.asarray(c_sh, jnp.float32),
                )
                self._use_folded_heads = True
        self._fused_heads_kind = None
        self._heads_args = None
        req_heads = req_h128 if eng.F == 128 else req_h256
        if (is_f32 and self.is_fp16 and not st["legacy"] and eng._fused_heads is not None
                and eng.F in (128, 256) and max_optin >= req_heads):
            W1_cat, b1_cat, splits = eng._fused_heads
            if W1_cat.shape == (eng.F, 384) and splits == (128, 256, 320):
                p = eng.params
                ep = p["observables_0"]
                pc = ep["electrostatic_energy"]["partial_charges"]
                hi = int(st["head_index"])
                we_l = ep["energy_dense_final"]
                wq_l = pc["charge_dense_final_vec"]
                wa_l = p["observables_2"]["hirshfeld_ratios_dense_final"]
                wc_l = p["observables_3"]["c6_ratios_dense_final"]
                z_arrs = [
                    np.asarray(ep["atomic_scales"][:, hi], np.float32),
                    np.asarray(ep["energy_offset"][:, hi], np.float32),
                    np.asarray(pc["Embed_0"]["embedding"][:, 0], np.float32),
                    np.asarray(p["observables_2"]["Embed_0"]["embedding"][:, 0], np.float32),
                    np.asarray(p["observables_3"]["Embed_0"]["embedding"][:, 0], np.float32),
                ]
                if max(len(a) for a in z_arrs) <= 128:
                    F = eng.F
                    nf = F // 16
                    W1_np = np.asarray(W1_cat, np.float64)
                    w_t = np.stack([W1_np[:, c * 128:(c + 1) * 128].T for c in range(3)], axis=0)
                    w_t_hi = w_t.astype(np.float16)
                    w_t_lo = ((w_t - w_t_hi.astype(np.float64)) * 2048.0).astype(np.float16)
                    w_lo_fwd = (w_t_lo.reshape(3, 8, 2, 8, nf, 2, 4, 2)
                                .transpose(0, 4, 1, 3, 6, 2, 5, 7).reshape(-1))
                    w_b = np.stack([W1_np[:, c * 128:(c + 1) * 128] for c in range(3)], axis=0)
                    w_b_hi = w_b.astype(np.float16)
                    w_b_lo = ((w_b - w_b_hi.astype(np.float64)) * 2048.0).astype(np.float16)
                    w_lo_bwd = (w_b_lo.reshape(3, nf, 2, 8, 8, 2, 4, 2)
                                .transpose(0, 4, 1, 3, 6, 2, 5, 7).reshape(-1))
                    w2 = np.concatenate([
                        np.asarray(we_l["kernel"][:, hi], np.float32),
                        np.asarray(wq_l["kernel"][:, 0], np.float32),
                        np.asarray(wa_l["kernel"][:, 0], np.float32),
                        np.asarray(wc_l["kernel"][:, 0], np.float32),
                    ])
                    b2 = np.asarray([
                        float(we_l["bias"][hi]) if ("bias" in we_l and we_l["bias"] is not None) else 0.0,
                        float(wq_l["bias"][0]) if ("bias" in wq_l and wq_l["bias"] is not None) else 0.0,
                        float(wa_l["bias"][0]) if ("bias" in wa_l and wa_l["bias"] is not None) else 0.0,
                        float(wc_l["bias"][0]) if ("bias" in wc_l and wc_l["bias"] is not None) else 0.0,
                    ], np.float32)
                    ztab = np.zeros((5, 128), np.float32)
                    for ri, arr in enumerate(z_arrs):
                        ztab[ri, :len(arr)] = arr
                    self._fused_heads_kind = F
                    self._heads_args = (
                        jnp.asarray(w_t_hi, jnp.float16),
                        jnp.asarray(np.concatenate([w_lo_fwd, w_lo_bwd]), jnp.float16),
                        jnp.asarray(b1_cat, jnp.float32),
                        jnp.asarray(w2, jnp.float32),
                        jnp.asarray(b2, jnp.float32),
                        jnp.asarray(ztab, jnp.float32),
                    )

    @property
    def _post_prec(self):
        if self._post_prec_ov is not None:
            return self._post_prec_ov
        return "highest" if self.eng._in_spmd else "TF32_TF32_F32_X3"

    @_post_prec.setter
    def _post_prec(self, val):
        self._post_prec_ov = val

    @property
    def _heads_prec(self):
        if self._heads_prec_ov is not None:
            return self._heads_prec_ov
        return "highest" if self.eng._in_spmd else "TF32_TF32_F32_X3"

    @_heads_prec.setter
    def _heads_prec(self, val):
        self._heads_prec_ov = val

    @property
    def _proj_prec(self):
        if self._proj_prec_ov is not None:
            return self._proj_prec_ov
        return lax.Precision.HIGHEST if self.eng._in_spmd else lax.DotAlgorithmPreset.TF32_TF32_F32_X3

    @_proj_prec.setter
    def _proj_prec(self, val):
        self._proj_prec_ov = val

    def wire(self):
        """The engine's methods on these kernels: with the per-pair data kept, the layers (with
        what the forward keeps for the backward), short-range repulsion, projections, post-attention
        and heads; in chunks the attention alone, in the engine's memory-safe layers and modes."""
        eng = self.eng
        eng.build = self.build
        eng.build_grid = self.build_grid
        eng._long_range = self.long_range
        if eng.statics["dtype"] == jnp.float32:
            eng._pme_spread = self.pme_spread
            eng._pme_gather = self.pme_gather
            eng._pme_spread2 = self.pme_spread2
            eng._pme_gather2 = self.pme_gather2
            eng._pme_spread2_batch = self.pme_spread2_batch
            eng._pme_gather2_batch = self.pme_gather2_batch
            eng._pme_spread_slab = self.pme_spread_slab
            eng._pme_spread2_slab = self.pme_spread2_slab
            eng._pme_gather_win = self.pme_gather_win
            eng._pme_gather2_win = self.pme_gather2_win
            eng._pme_kspace_virial = self.pme_kspace_virial
            eng._pme_kspace_virial2 = self.pme_kspace_virial2
        kept = dict(_layer_forward=self.layer_forward, _layer_backward=self.layer_backward,
                    _head_local=self.head_local, _project=self.project, _post=self.post,
                    _heads=self.heads, _head_backward=self.head_backward)
        chunked = dict(_attend=self.attend, _attention_backward_pass=self.attention_backward_pass)
        on, off = (kept, chunked) if self.chunk is None else (chunked, kept)
        for name in off:
            eng.__dict__.pop(name, None)          # the engine's own
        for name, fn in on.items():
            setattr(eng, name, fn)

    def replan(self):
        """After the neighbour rows widen or halo layout changes, planned again in the memory
        the kernels were planned in: the per-pair data kept while it fits, else a chunk of rows
        at a time (the chunks' budget made again; the smallest chunks where the estimate finds
        room for none)."""
        self.clear()
        if self._chunk is not None or self._free is None:  # rows asked for or no budget recorded
            return
        budget, why = plan(self.eng, self._free, self.precision)
        if why:
            logger.warning("Flash: the neighbour rows widened (%d): %s; CUDA kernels in the smallest chunks",
                           self.eng.K, why)
            budget = MIN_CHUNK
        elif budget is None:
            return                                    # the per-pair data kept still fits
        was_kept = self._budget is None
        self._budget = budget                         # the FFI calls follow at the next trace (_sized)
        if was_kept:
            self._use_post_v2 = False
            self._use_folded_heads = False
            self.eng.halo_axis, self.eng.halo_H = -1, 0
            self.wire()
            logger.info("Flash: the neighbour rows widened (%d): CUDA kernels in chunks of %d rows (~%.0f KiB/atom)",
                        self.eng.K, self.chunk, self.kib)

    @property
    def kib(self):
        """What the engine holds per atom at its peak on these kernels, in KiB (the estimates)."""
        eng = self.eng
        return (kib_per_atom(eng, self.precision) if self.chunk is None
                else chunked_kib_per_atom(eng) + chunk_kib_per_row(eng, self.precision) * self.chunk / eng.n)

    @property
    def chunk(self):
        """Rows per chunk (None: every layer's per-pair data kept): as asked, or as many as the
        budget holds with the rows as laid out now (wider after an overflow: fewer), in chunks
        of equal size (the last one, shifted back to end at the range's last row, then makes
        fewer than one row a chunk twice)."""
        if self._chunk is None and self._budget is None:
            return None
        nl = self.eng.nl
        rows = self._chunk or self._budget // (chunk_kib_per_row(self.eng, self.precision) * 1024)
        rows = max(1, min(int(rows), nl))
        return -(-nl // -(-nl // rows))

    def _sized(self, rows=None):
        """The FFI calls with their output shapes and fixed attributes, and the pair capacity,
        for ranges of ``rows`` rows (default: the device's) and the rows as laid out now: made
        at trace time, so wider rows (widen) take effect at the next program."""
        eng = self.eng
        n, K = eng.n, eng.K
        nl = eng.nl if rows is None else rows
        KS = eng.ks                   # the rows' periodic images (engine._edge), set by the layout
        local = self.chunk is not None
        halo_H = 0 if (local or rows is not None) else getattr(eng, "halo_H", 0)
        pmax = _pair_cap(eng, nl, halo_H)
        key = (K, nl, KS, halo_H, pmax)
        if key not in self._calls:
            F, NH, M = eng.F, eng.nh, eng.M
            f32, f16, i32, S = jnp.float32, jnp.float16, jnp.int32, jax.ShapeDtypeStruct
            dt_w = f16 if self.is_fp16 else f32
            pmax_w = ((pmax + 31) // 32) * 32 if self.use_qk16 else pmax
            slots = nl * K
            GFVS = ((M + 6 + 31) // 32) * 32
            NSCP = 6 * NH
            al = lambda d: d if nl < n else None

            def call(name, out, aliases=None, **attrs):
                """A kernel's FFI call, its attributes fixed."""
                fn = jax.ffi.ffi_call(f"{self.prefix}_{name}", out, input_output_aliases=aliases)
                fixed = {k: np.int64(v) for k, v in attrs.items()}
                return lambda *a, **kw: fn(*a, **fixed, **{k: np.int64(v) for k, v in kw.items()})

            scores = S((pmax * 4 * NH,), f32)
            kept_mgpu = (not local) and (eng.P > 1)
            local_g = local or (eng.P > 1)
            in_place = (not eng.staged) and (eng.P == 1)
            msg_out = (S((nl, F), f32), S((nl, M), f32)) if kept_mgpu else (S((n, F), f32), S((n, M), f32))
            msg_al = None if kept_mgpu else al({7: 0, 8: 1})
            gather_ev = S((nl, M), f32) if kept_mgpu else S((n, M), f32)
            if local or in_place:
                gather_al = {6: 5, 7: 6}
            elif kept_mgpu:
                gather_al = {7: 6}
            else:
                gather_al = al({6: 5, 7: 6})
            gp_alias = {6: 1, 7: 2} if in_place else ({7: 2} if kept_mgpu else None)
            lr_alias = {18: 0, 19: 4} if in_place else al({18: 0, 19: 4})
            fwd_out = (scores, S((pmax_w * 2 * F,), dt_w))
            sc_out = (scores, S((1,), dt_w))
            tiles16 = -(-pmax // 16)
            nblks_nl = (nl + 255) // 256
            self._calls[key] = dict(
                pmax=pmax, tiles16=tiles16, halo_H=halo_H,
                prep=call("prep", (S((pmax * 4,), i32), S((pmax * 8,), f32), S((slots,), i32),
                                   S((nl + 1,), i32),
                                   S((1 if local else n,), f32), S((1,), f32) if local else S((6, n), f32),
                                   S((nl, K) if halo_H else (1,), i32), S((1,), i32),
                                   S((nblks_nl + tiles16,), i32)),
                          {12: 2}, zmax=eng.zmax, nk=eng.nk, P=pmax, NL=nl, KS=KS,
                          do_sr=int(not local), halo_H=halo_H),
                fwd=call("fwd", fwd_out, P=pmax, keep_w=1),
                scores=call("fwd", sc_out, P=pmax, keep_w=0),
                msg=call("msg", msg_out, msg_al, NL=nl, KS=KS, halo_H=halo_H, local_out=int(kept_mgpu)),
                bwd=call("bwd", (S((pmax * NSCP,), f32), S((self.copies * pmax * GFVS,), f32)), P=pmax),
                gather=call("gather", tuple(S((nl if local_g else n, F), f32) for _ in range(5))
                            + (gather_ev, S((6, n), f32)),
                            gather_al, P=pmax, NL=nl, local=int(local_g), KS=KS,
                            halo_H=halo_H, local_ev=int(kept_mgpu)),
                gather_gfv=call("gather_gfv", (gather_ev, S((6, n), f32)),
                                ({1: 0, 2: 1} if (local or in_place) else ({2: 1} if kept_mgpu else al({1: 0, 2: 1}))),
                                P=pmax, K=K, NL=nl, halo_H=halo_H, local_ev=int(kept_mgpu)),
                gather_proj=call("gather_proj", (S((nl if kept_mgpu else n, F), f32), gather_ev, S((6, n), f32)),
                                 gp_alias, P=pmax, NL=nl, KS=KS, halo_H=halo_H,
                                 local_ev=int(kept_mgpu), local_out=int(kept_mgpu),
                                 do_norm=int(eng.statics["qk_norm"])),
                lr=call("lr", tuple(S((n,), f32) for _ in range(4)) + (S((6, n), f32),), lr_alias),
                lr_fast=call("lr_fast", tuple(S((n,), f32) for _ in range(4))
                             + (S((6, n), f32), S((18, n), f32)),
                             lr_alias),
                lr_fast_m=call("lr_fast_m", (S((n, 7), f32), S((3,), f32), S((15, n), f32)), nranks=eng.P),
            )
        return self._calls[key]

    # ---- fused per-atom projections and precision-controlled post/heads ------------------
    def project(self, li, x_in):
        from .. import blocks as B
        eng = self.eng
        n_a = x_in.shape[0]
        NH = eng.nh
        y = jnp.einsum("hki,nhi->nhk", self._W_qkv[li], x_in.reshape(n_a, NH, 32), precision=self._proj_prec)
        q1, k1, v1, q2, k2 = jnp.split(y, 5, axis=2)
        if eng.statics["qk_norm"]:
            q1 = B.functional_rms_norm(q1)
            k1 = B.functional_rms_norm(k1)
            q2 = B.functional_rms_norm(q2)
            k2 = B.functional_rms_norm(k2)
        return tuple(o.reshape(n_a, eng.F) for o in (q1, k1, v1, q2, k2))

    def post(self, li, x1, ev1):
        with jax.default_matmul_precision(self._post_prec):
            return self._orig_post(li, x1, ev1)

    def _pack_proj(self, proj):
        q1, k1, v1, q2, k2 = proj
        dt_v = jnp.float16 if self.use_v16 else jnp.float32
        if self.use_qk16:
            NH = self.eng.nh
            return (_pack_qk_mma16(q1, k1, NH), v1.astype(dt_v), _pack_qk_mma16(q2, k2, NH))
        return (jnp.stack([q1, k1], axis=-1).astype(jnp.float32),
                v1.astype(dt_v),
                jnp.stack([q2, k2], axis=-1).astype(jnp.float32))

    def _proj_and_pack(self, li, xt):
        eng = self.eng
        n_a, NH, F = xt.shape[0], eng.nh, eng.F
        S = jax.ShapeDtypeStruct
        if self._use_fused_proj:
            if self._use_proj_fp16x3 and self.use_qk16:
                dt_qk, dt_v, p_tag = jnp.float16, jnp.float16, "fp16x3_qk16_v16"
            elif self._use_proj_fp16x3 and self.use_v16:
                dt_qk, dt_v, p_tag = jnp.float32, jnp.float16, "fp16x3_qk32_v16"
            else:
                dt_qk, dt_v, p_tag = jnp.float32, jnp.float32, "tf32x3_f32"
            qk1, v1, qk2, inv_rms = jax.ffi.ffi_call(
                f"{self.prefix}_proj_fwd_{p_tag}",
                (S((n_a, F, 2), dt_qk), S((n_a, F), dt_v),
                 S((n_a, F, 2), dt_qk), S((n_a, NH, 4), jnp.float32)))(
                xt, self._W_qkv[li], nh=np.int64(NH), do_norm=np.int64(int(eng.statics["qk_norm"])))
            if self.use_v16 and v1.dtype != jnp.float16:
                v1 = v1.astype(jnp.float16)
            return (qk1, v1, qk2), ((qk1, qk2), inv_rms, True)
        y = jnp.einsum("hki,nhi->nhk", self._W_qkv[li], xt.reshape(n_a, NH, 32), precision=self._proj_prec)
        qk1, v1, qk2, inv_rms = jax.ffi.ffi_call(
            f"{self.prefix}_qk_pack_f32",
            (S((n_a, F, 2), jnp.float32), S((n_a, F), jnp.float32),
             S((n_a, F, 2), jnp.float32), S((n_a, NH, 4), jnp.float32)))(
            y, nh=np.int64(NH), do_norm=np.int64(int(eng.statics["qk_norm"])))
        if self.use_qk16:
            qk1 = _pack_qk_mma16(qk1[..., 0], qk1[..., 1], NH)
            qk2 = _pack_qk_mma16(qk2[..., 0], qk2[..., 1], NH)
        if self.use_v16:
            v1 = v1.astype(jnp.float16)
        return (qk1, v1, qk2), (y, inv_rms, False)

    def _local(self, a):
        # _plan_halo guarantees nl < nl + 2*H < 0.85*n < n whenever H > 0, so the three
        # leading-axis shapes (local nl, halo window nl + 2*H, global n) are strictly distinct.
        eng = self.eng
        if eng.P == 1 or a.shape[0] == eng.nl:
            return a
        H = getattr(eng, "halo_H", 0)
        if H:
            assert eng.nl + 2 * H < eng.n, f"halo window {eng.nl + 2 * H} must be < n ({eng.n})"
            if a.shape[0] == eng.nl + 2 * H:
                return a[H:H + eng.nl]
        return eng._mine(a)

    def _proj_bwd(self, li, saved, g, gdx_add=None):
        eng = self.eng
        first, inv_rms, fused = saved
        n_a, NH, F = g[0].shape[0], eng.nh, eng.F
        if n_a != inv_rms.shape[0]:
            inv_rms = self._local(inv_rms)
            first = tuple(self._local(a) for a in first) if fused else self._local(first)
        if gdx_add is None:
            gdx_add = jnp.zeros((n_a, F), jnp.float32)
        if fused:
            qk1, qk2 = first
            if self._use_proj_fp16x3 and self.use_qk16:
                b_tag = "fp16x3_qk16"
            elif self._use_proj_fp16x3:
                b_tag = "fp16x3_qk32"
            else:
                b_tag = "tf32x3_f32"
            return jax.ffi.ffi_call(f"{self.prefix}_proj_bwd_{b_tag}", jax.ShapeDtypeStruct((n_a, F), jnp.float32))(
                qk1, qk2, inv_rms, *g, self._W_qkv[li], gdx_add, nh=np.int64(NH), do_norm=np.int64(int(eng.statics["qk_norm"])))
        gy = jax.ffi.ffi_call(f"{self.prefix}_qk_bwd", jax.ShapeDtypeStruct((n_a, NH, 160), jnp.float32))(
            first, inv_rms, *g, nh=np.int64(NH), do_norm=np.int64(int(eng.statics["qk_norm"])))
        gx = jnp.einsum("hki,nhk->nhi", self._W_qkv[li], gy, precision=self._proj_prec)
        return gdx_add + gx.reshape(n_a, F)

    def slab_sort(self, R, L, z, elem):
        """Deterministic CUDA 65536-bin spatial sort (1D-slab + 2D Morton on P>1 halo, else 3D Morton)."""
        n = int(z.shape[0])
        i32, f64, S = jnp.int32, jnp.float64, jax.ShapeDtypeStruct
        R64 = R if R.dtype == f64 else R.astype(f64)
        L64 = L.astype(f64)
        ax = getattr(self.eng, "halo_axis", -1)
        perm, Rs64, zs, els, _ = jax.ffi.ffi_call(
            f"{self.prefix}_slab_sort",
            (S((n,), i32), S((n, 3), f64), S((n,), i32), S((n,), i32), S((3 * 65536 + 257 + n,), i32)))(
            R64, L64, z, elem, axis=np.int64(ax))
        return perm, (Rs64 if R.dtype == f64 else Rs64.astype(R.dtype)), zs, els

    def unsort_f3(self, f_in, perm, mean_f=None, sub_mean=False):
        """Coalesced CUDA force unsort with optional fused net-force removal."""
        n = int(perm.shape[0])
        mf = jnp.zeros((3,), jnp.float32) if mean_f is None else mean_f.astype(jnp.float32)
        return jax.ffi.ffi_call(
            f"{self.prefix}_unsort_f3", jax.ShapeDtypeStruct((n, 3), jnp.float32))(
            f_in.astype(jnp.float32), perm, mf, sub_mean=np.int64(int(bool(sub_mean))))

    def verlet_step(self, R, L, z, elem, vl_state, rc_skin, skin, K_skin, nc_skin, sort_atoms):
        """Zero-host-sync device-predicated Verlet skin check + in-place spatial sort & skin rebuild."""
        n = int(z.shape[0])
        NX, NY, NZ = (int(v) for v in nc_skin)
        ncells = NX * NY * NZ
        nblks_c = (ncells + 255) // 256
        a4 = lambda x: (int(x) + 3) & ~3
        sc_len = 197000 + 3 * a4(ncells + 1) + a4(nblks_c) + 21 * a4(n)
        i32, f64, S = jnp.int32, jnp.float64, jax.ShapeDtypeStruct
        R64 = R if R.dtype == f64 else R.astype(f64)
        L64 = L if L.dtype == f64 else L.astype(f64)
        R_ref_s, perm, z_s, elem_s, nbr_skin, cnt_skin, L_ref = vl_state
        R_ref64 = R_ref_s if R_ref_s.dtype == f64 else R_ref_s.astype(f64)
        L_ref64 = L_ref if L_ref.dtype == f64 else L_ref.astype(f64)
        outs = (
            S((n, 3), f64), S((n, 3), f64), S((n,), i32), S((n,), i32), S((n,), i32),
            S((n, int(K_skin)), i32), S((n,), i32), S((3,), f64), S((sc_len,), i32),
        )
        aliases = {4: 1, 5: 2, 6: 3, 7: 4, 8: 5, 9: 6, 10: 7}
        Rs64, R_ref_o, perm_o, z_o, el_o, nbr_o, cnt_o, L_ref_o, _ = jax.ffi.ffi_call(
            f"{self.prefix}_verlet_step", outs, input_output_aliases=aliases)(
            R64, L64, z, elem, R_ref64, perm, z_s, elem_s, nbr_skin, cnt_skin, L_ref64,
            rc_skin=float(rc_skin), skin=float(skin),
            NX=np.int64(NX), NY=np.int64(NY), NZ=np.int64(NZ),
            K_skin=np.int64(K_skin), sort_atoms=np.int64(int(bool(sort_atoms))))
        Rs = Rs64 if R.dtype == f64 else Rs64.astype(R.dtype)
        return Rs, (R_ref_o, perm_o, z_o, el_o, nbr_o, cnt_o, L_ref_o)

    # ---- once per force call: CUDA grid + EllSort + PairPrepV2 ---------------------------
    def _grid_call(self, pos3, box_d, nc):
        """Run BuildGridFast -> (order, cell_start, cell_of, px_o, py_o, pz_o, pos_o)."""
        px, py, pz = pos3
        n = self.eng.n
        NX, NY, NZ = nc
        ncells = NX * NY * NZ
        nblks = (ncells + 255) // 256
        i32, f32, f64, S = jnp.int32, jnp.float32, jnp.float64, jax.ShapeDtypeStruct
        order, cell_start, cell_of, px_o, py_o, pz_o, pos_o, _ = jax.ffi.ffi_call(
            f"{self.prefix}_grid",
            (S((n,), i32), S((ncells + 1,), i32), S((n,), i32),
             S((n,), f64), S((n,), f64), S((n,), f64), S((n, 4), f32), S((2 * ncells + nblks,), i32)))(
            px, py, pz, box_d, NX=np.int64(NX), NY=np.int64(NY), NZ=np.int64(NZ))
        return order, cell_start, cell_of, px_o, py_o, pz_o, pos_o

    def _ell_call(self, pos3, px_o, py_o, pz_o, pos_o, box_d, order, cell_start, cell_of, r0, rc, nc, K, nl, KS,
                  local_out=False):
        """Run EllSort -> (nbr_sorted, cnt, lo, hi)."""
        px, py, pz = pos3
        n = self.eng.n
        NX, NY, NZ = nc
        i32, S = jnp.int32, jax.ShapeDtypeStruct
        m_out = nl if local_out else n
        return jax.ffi.ffi_call(
            f"{self.prefix}_ell", (S((m_out, K), i32), S((m_out,), i32), S((nl,), i32), S((nl,), i32)))(
            px, py, pz, px_o, py_o, pz_o, pos_o, box_d, order, cell_start, cell_of, r0,
            rc2=float(rc ** 2), NX=np.int64(NX), NY=np.int64(NY), NZ=np.int64(NZ),
            K=np.int64(K), NL=np.int64(nl), KS=np.int64(KS), local_out=np.int64(int(local_out)))

    def build_grid(self, pos3):
        eng = self.eng
        pos3 = _f64(pos3)
        order, cell_start, cell_of, px_o, py_o, pz_o, _ = self._grid_call(pos3, eng._box(pos3[0]), eng.nc)
        self._pord = (px_o, py_o, pz_o)
        return order, cell_start, cell_of

    def build(self, pos3):
        """The engine's build, with the neighbour rows sorted and, appended to its tuple,
        the pair records (PI, PG, PIDX, off) and short-range repulsion (e_sr, fw_sr) every
        layer reads (in chunks: none, each chunk makes its own; in jitted non-chunked runs
        with K <= 512, pre-wrapped ordered positions are also appended for long_range)."""
        eng = self.eng
        pos3 = _f64(pos3)                 # the kernels form every distance in float64
        box_d = eng._box(pos3[0])
        K, nl, KS = eng.K, eng.nl, eng.ks

        if K <= 512:
            order, cell_start, cell_of, px_o, py_o, pz_o, pos_o = self._grid_call(pos3, box_d, eng.nc)
            r0 = _row_arg(eng._r0, eng._r0)
            ns, cnt, lo, hi = self._ell_call(
                pos3, px_o, py_o, pz_o, pos_o, box_d, order, cell_start, cell_of, r0, eng.rc, eng.nc, K, nl, KS)
            if self.chunk is not None:
                self._pp = None
                self._pord = None
                self._nbr_w = None
                self._elem_win = None
                self._halo_over = None
                self._pair_over = None
                return order, cell_start, cell_of, ns, cnt
            rec = self._records(pos3, ns, cnt, r0, nl, with_sr=True, lo_hi=(lo, hi))
            self._pp = rec[:4]
            self._pord = None if eng.staged else (px_o, py_o, pz_o)
            return (order, cell_start, cell_of, ns, cnt) + rec + (self._pord or ())

        # Fallback for K > 512
        self._pord = None
        order, cell_start, cell_of, nbr, cnt = self._orig_build(pos3)
        cm = jnp.minimum(cnt, K)
        ns = jnp.sort(jnp.where(jnp.arange(K)[None, :] < cm[:, None], nbr, I32MAX), axis=1)
        if self.chunk is not None:
            self._pp = None
            self._nbr_w = None
            self._elem_win = None
            self._halo_over = None
            self._pair_over = None
            return order, cell_start, cell_of, ns, cnt
        rec = self._records(pos3, ns, cnt, _row_arg(eng._r0, eng._r0), eng.nl, with_sr=True)
        self._pp = rec[:4]
        return (order, cell_start, cell_of, ns, cnt) + rec

    def build_skin(self, pos3, rc_skin, K_skin, nc_skin, box_d):
        """Build sorted Verlet skin neighbor list (rc + skin) on a skin-wide cell grid.
        On P > 1, stores only this rank's compact (nl, K_skin) skin rows (P x less memory)."""
        eng = self.eng
        pos3 = _f64(pos3)
        box_d = jnp.asarray(box_d, jnp.float64)
        order, cell_start, cell_of, px_o, py_o, pz_o, pos_o = self._grid_call(pos3, box_d, nc_skin)
        r0 = _row_arg(eng._r0, eng._r0)
        nbr_skin, cnt_skin, _, _ = self._ell_call(
            pos3, px_o, py_o, pz_o, pos_o, box_d, order, cell_start, cell_of,
            r0, rc_skin, nc_skin, K_skin, eng.nl, eng.ks, local_out=(eng.P > 1))
        return nbr_skin, cnt_skin

    def build_from_skin(self, pos3, nbr_skin, cnt_skin, need_lr=True):
        """Filter cached sorted skin list to exact r < rc (float4 fast scan, 0 SMEM, 0 sort) + PairPrepV2.
        Only builds the LR cell grid when need_lr=True (skipped on RESPA fast steps!)."""
        eng = self.eng
        pos3 = _f64(pos3)
        px, py, pz = pos3
        box_d = eng._box(px)
        n, K, nl = eng.n, eng.K, eng.nl
        K_skin = int(nbr_skin.shape[1])
        local_skin = (eng.P > 1)
        i32, f32, S = jnp.int32, jnp.float32, jax.ShapeDtypeStruct
        r0 = _row_arg(eng._r0, eng._r0)
        ns, cnt, lo, hi, _ = jax.ffi.ffi_call(
            f"{self.prefix}_ell_filter", (S((n, K), i32), S((n,), i32), S((nl,), i32), S((nl,), i32), S((n, 4), f32)))(
            px, py, pz, box_d, nbr_skin, cnt_skin, r0,
            rc2=float(eng.rc ** 2), K_skin=np.int64(K_skin), K=np.int64(K), NL=np.int64(nl),
            local_skin=np.int64(int(local_skin)))
        rec = self._records(pos3, ns, cnt, r0, nl, with_sr=True, lo_hi=(lo, hi))
        self._pp = rec[:4]
        if need_lr:
            order, cell_start, cell_of, px_o, py_o, pz_o, _ = self._grid_call(pos3, box_d, eng.nc)
            self._pord = None if eng.staged else (px_o, py_o, pz_o)
            return (order, cell_start, cell_of, ns, cnt) + rec + (self._pord or ())
        self._pord = None
        return (None, None, None, ns, cnt) + rec

    def _records(self, pos3, ns, cnt, row0, nl, with_sr=False, lo_hi=None):
        """The pair records (PI, PG, PIDX, off) of the rows [r0, r0 + nl) (r0 = row0[0]), with
        their per-row arrays: a row keeps its partners outside the range and the larger ones
        inside it (sorted: columns [0, lo) and [hi, cnt)). With the periodic images (KS) the
        entries compare packed (engine._edge): a row's own atom unshifted is a C + C0, so
        of an atom's pairs with its own images the shifts above C0 are kept."""
        eng = self.eng
        c = self._sized(None if with_sr else nl)
        r0 = row0[0]
        if lo_hi is None:
            C = (2 * eng.ks + 1) ** 3
            rows = jax.lax.dynamic_slice_in_dim(ns, r0, nl)
            lo = jnp.sum(rows < r0 * C, axis=1).astype(jnp.int32)
            hi = jnp.sum(rows < ((r0 + jnp.arange(nl, dtype=jnp.int32)) * C + (C - 1) // 2)[:, None],
                         axis=1).astype(jnp.int32)
        else:
            lo, hi = lo_hi
        PI, PG, PIDX, off, e_sr, fw_sr, nbr_w, halo_over, _ = c["prep"](
            *pos3, eng._box(pos3[0]), ns, cnt, eng.z, lo, hi, row0, eng.rmin,
            self.scal, jnp.zeros((nl * ns.shape[1],), jnp.int32), eng.rep_a, eng.rep_b, eng.sr_scal)
        if with_sr:
            H = c["halo_H"]
            self._nbr_w = nbr_w if H else None
            self._halo_over = halo_over[0] if H else None
            self._pair_over = (off[nl] > c["pmax"])
            if H:
                widx = jnp.remainder(eng._r0 - H + jnp.arange(nl + 2 * H, dtype=jnp.int32), eng.n)
                self._elem_win = eng.elem[widx]
            else:
                self._elem_win = None
        return (PI, PG, PIDX, off, e_sr, fw_sr) if with_sr else (PI, PG, PIDX, off)

    def _pairs(self, c, li, pk, ev, rec, keep_w=True):
        """Layer li's pair-indexed scores and (keep_w) head-major filters per pair, for rec."""
        L = self.layers[li]
        sh0, sh1, r0, r1 = L["eff"]
        qk1, _, qk2 = pk
        return c["fwd" if keep_w else "scores"](qk1, qk2, ev, rec[0], rec[1], rec[3], *L["tabs"], *L["W"],
                                               *L["V"], self.eng.cdeg, self.scal,
                                               sh0=sh0, sh1=sh1, r0=r0, r1=r1)

    def _pair_backward(self, c, li, pk, ev, gdx_q, gdev, rec, S_pair):
        """Layer li's backward per pair: (pair scalars SC_pair, padded force/virial/ev GFV_pair)."""
        L, W = self.layers[li], self.layers[li]["W"]
        sh0, sh1, r0, r1 = L["eff"]
        qk1, v1, qk2 = pk
        return c["bwd"](qk1, v1, qk2, ev, gdx_q, gdev, rec[0], rec[1], rec[3], *L["tabs"], *W[:3], *W[4:7], *L["V"],
                        self.eng.cdeg, self.scal, self.eng.par, S_pair,
                        sh0=sh0, sh1=sh1, r0=r0, r1=r1)

    def use(self, nb):
        """The pair records (and pre-wrapped ordered positions, if present) of a build tuple,
        for a program traced apart from the build."""
        self._pp = tuple(nb[5:9]) if len(nb) >= 9 else None
        self._pord = tuple(nb[11:14]) if len(nb) >= 14 else None
        self._staged_trace = True

    def clear(self):
        """Drop trace-time state so no JAX tracers outlive a program trace."""
        self._pp = None
        self._pord = None
        self._nbr_w = None
        self._elem_win = None
        self._halo_over = None
        self._pair_over = None
        self._pme_over = None
        self._heads_vjp = None
        self._post_vjp.clear()
        if hasattr(self, "_post_saved"):
            self._post_saved.clear()
        self._l2_l0 = None
        self._l2_gl0 = None
        self._proj.clear()
        self._staged_trace = False

    def _fused_post_fwd_v2(self, li, x1, ev1, *, skip_wxs, fuse_xin, res_lam, x0_lam):
        eng = self.eng
        n_a = x1.shape[0]
        S = jax.ShapeDtypeStruct
        W_hi, W_lo, b1, b2, Wex, bex, mdeg_m, cdeg_f = self._post_v2_args[li]
        elem_in = eng._mine(eng.elem).astype(jnp.int32) if fuse_xin else jnp.zeros((1,), jnp.int32)
        x0_in = eng.x0_table.astype(jnp.float32) if fuse_xin else jnp.zeros((1, eng.F), jnp.float32)
        outs = (
            S((n_a, eng.F), jnp.float32),
            S((1 if skip_wxs else n_a, eng.M), jnp.float32),
            S((n_a, eng.F), jnp.float32),
            S((1 if skip_wxs else n_a, eng.nh), jnp.float32),
            S((n_a if skip_wxs else 1, eng.nh), jnp.float32),
            S((n_a,), jnp.float32),
        )
        prec_tag = "fp16x3" if self.is_fp16 else "tf32x3"
        sz_tag = "_256_" if self._post_v2_kind == 256 else "_"
        return jax.ffi.ffi_call(f"{self.prefix}_post_fwd_v2{sz_tag}{prec_tag}", outs)(
            x1, ev1, W_hi, W_lo, b1, b2, Wex, bex, mdeg_m, cdeg_f, elem_in, x0_in,
            skip_wxs=np.int64(skip_wxs), fuse_xin=np.int64(fuse_xin),
            res_lam=float(res_lam), x0_lam=float(x0_lam))

    def _fused_post_bwd_v2(self, li, x1, ev1, gx, gev_or_gl0, z1, eu, ir, *, skip_wxs, res_scale, want_g16=False):
        eng = self.eng
        n_a = x1.shape[0]
        S = jax.ShapeDtypeStruct
        W_hi, W_lo, _, _, Wex, _, mdeg_m, cdeg_f = self._post_v2_args[li]
        prec_tag = "fp16x3" if self.is_fp16 else "tf32x3"
        sz_tag = "_256_" if self._post_v2_kind == 256 else "_"
        if want_g16 and self.is_fp16:
            outs = (S((n_a, eng.F), jnp.float32), S((n_a, eng.F), jnp.float16), S((n_a, eng.M), jnp.float32))
            return jax.ffi.ffi_call(f"{self.prefix}_post_bwd_v2{sz_tag}fp16x3_g16", outs)(
                x1, ev1, gx, gev_or_gl0, z1, eu, ir, W_hi, W_lo, Wex, mdeg_m, cdeg_f,
                skip_wxs=np.int64(skip_wxs), res_scale=float(res_scale))
        outs = (S((n_a, eng.F), jnp.float32), S((n_a, eng.M), jnp.float32))
        return jax.ffi.ffi_call(f"{self.prefix}_post_bwd_v2{sz_tag}{prec_tag}", outs)(
            x1, ev1, gx, gev_or_gl0, z1, eu, ir, W_hi, W_lo, Wex, mdeg_m, cdeg_f,
            skip_wxs=np.int64(skip_wxs), res_scale=float(res_scale))

    def _fused_post_fwd(self, li, x1, ev1):
        eng = self.eng
        st = eng.statics
        n_a = x1.shape[0]
        S, f32 = jax.ShapeDtypeStruct, jnp.float32
        attrs = dict(ln1=np.int64(int(st["ln1"])), ln2=np.int64(int(st["ln2"])),
                     rms_norm=np.int64(int(st["rms_norm"])))
        if self._fused_post_kind == 256:
            outs = (S((n_a, eng.F), f32), S((n_a, eng.M), f32),
                    S((n_a, eng.F), f32), S((n_a, eng.F), f32),
                    S((n_a, 16), f32), S((n_a, 2), f32))
            y_x, y_ev, z1, _x_mlp, l0_eu, ln1_st = jax.ffi.ffi_call(f"{self.prefix}_post_fwd_256", outs)(
                x1, ev1, *self._post_args[li], **attrs)
            return y_x, y_ev, (z1, l0_eu, ln1_st)
        if st["ln1"] and not st["ln2"] and st["rms_norm"]:
            y_x, y_ev, z1, eu, _l0, ln1_ir = self._fused_post_fwd_v2(
                li, x1, ev1, skip_wxs=0, fuse_xin=0, res_lam=1.0, x0_lam=0.0)
            return y_x, y_ev, (z1, eu, ln1_ir)
        if not self._staged_trace and self.chunk is None:
            outs = (S((n_a, eng.F), f32), S((n_a, eng.M), f32),
                    S((n_a, eng.F), f32), S((n_a if st["ln2"] else 1, eng.F), f32),
                    S((n_a, 8), f32))
            y_x, y_ev, z1, x_pre2, st_8 = jax.ffi.ffi_call(f"{self.prefix}_post_fwd_saved_fp16x3", outs)(
                x1, ev1, *self._post_args[li], **attrs)
            return y_x, y_ev, (z1, x_pre2, st_8)
        outs = (S((n_a, eng.F), f32), S((n_a, eng.M), f32))
        y_x, y_ev = jax.ffi.ffi_call(f"{self.prefix}_post_fwd_fp16x3", outs)(
            x1, ev1, *self._post_args[li], **attrs)
        return y_x, y_ev, None

    def _fused_post_bwd(self, li, x1, ev1, gx, gev, saved=None, want_g16=False):
        eng = self.eng
        st = eng.statics
        n_a = x1.shape[0]
        S, f32 = jax.ShapeDtypeStruct, jnp.float32
        attrs = dict(ln1=np.int64(int(st["ln1"])), ln2=np.int64(int(st["ln2"])),
                     rms_norm=np.int64(int(st["rms_norm"])))
        if self._fused_post_kind == 256:
            if saved is None:
                _, _, saved = self._fused_post_fwd(li, x1, ev1)
            z1, l0_eu, ln1_st = saved
            outs = (S((n_a, eng.F), f32), S((n_a, eng.M), f32),
                    S((n_a, eng.F), f32), S((n_a, eng.F), f32))
            y_x, y_ev, _, _ = jax.ffi.ffi_call(f"{self.prefix}_post_bwd_256", outs)(
                x1, ev1, gx, gev, z1, l0_eu, ln1_st, *self._post_args[li], **attrs)
            return (y_x, None, y_ev) if want_g16 else (y_x, y_ev)
        if saved is not None and st["ln1"] and not st["ln2"] and st["rms_norm"]:
            z1, eu, ln1_ir = saved
            return self._fused_post_bwd_v2(
                li, x1, ev1, gx, gev, z1, eu, ln1_ir, skip_wxs=0, res_scale=1.0, want_g16=want_g16)
        if saved is not None:
            z1, x_pre2, st_8 = saved
            if want_g16 and self.is_fp16:
                outs = (S((n_a, eng.F), f32), S((n_a, eng.F), jnp.float16), S((n_a, eng.M), f32))
                return jax.ffi.ffi_call(f"{self.prefix}_post_bwd_saved_fp16x3_g16", outs)(
                    x1, ev1, gx, gev, z1, x_pre2, st_8, *self._post_args[li], **attrs)
            outs = (S((n_a, eng.F), f32), S((n_a, eng.M), f32))
            return jax.ffi.ffi_call(f"{self.prefix}_post_bwd_saved_fp16x3", outs)(
                x1, ev1, gx, gev, z1, x_pre2, st_8, *self._post_args[li], **attrs)
        outs = (S((n_a, eng.F), f32), S((n_a, eng.M), f32))
        y_x, y_ev = jax.ffi.ffi_call(f"{self.prefix}_post_bwd_fp16x3", outs)(
            x1, ev1, gx, gev, *self._post_args[li], **attrs)
        return (y_x, None, y_ev) if want_g16 else (y_x, y_ev)

    # ---- layers, every layer's per-pair data kept ----------------------------------------
    def layer_forward(self, li, x, ev, pos3, nbr, cnt):
        eng, c = self.eng, self._sized()
        pos3 = _f64(pos3)
        use_v2 = self._use_post_v2 and not self._staged_trace and self._post_prec_ov is None
        if li == 0 and eng._l0 is not None:
            # layer 0 on element-pair tables: nothing per pair kept for its backward
            x1, ev1 = eng._l0.forward(pos3, nbr, cnt)
            Wst = S = jnp.zeros((0,), jnp.float32)
        else:
            el_in = self._elem_win if c["halo_H"] else eng.elem
            nbr_in = self._nbr_w if c["halo_H"] else nbr
            xt = x if (use_v2 and li > 0) else eng._x_in(li, x, el_in)
            pk, psaved = self._proj_and_pack(li, xt)
            S, Wst = self._pairs(c, li, pk, ev, self._pp, keep_w=(li > 0))
            x1, ev1 = c["msg"](pk[1], S, self._pp[1], nbr_in, cnt, self._pp[2], _row_arg(eng._r0, eng._r0), xt, ev)
            self._proj[li] = (pk, psaved)
        # the post block on this device's rows, exchanged for the next layer's neighbours (the
        # heads take the last layer's rows as they are)
        is_last = (li == eng.statics["num_layers"] - 1)
        if use_v2:
            skip_wxs = int(is_last and self._use_folded_heads)
            fuse_xin = int(not is_last)
            res_lam = self._res_lambdas[li + 1] if fuse_xin else 1.0
            x0_lam = self._x0_lambdas[li + 1] if fuse_xin else 0.0
            x2l, ev2l, z1, eu, l0, ir = self._fused_post_fwd_v2(
                li, self._local(x1), self._local(ev1),
                skip_wxs=skip_wxs, fuse_xin=fuse_xin, res_lam=res_lam, x0_lam=x0_lam)
            self._post_saved[li] = (z1, eu, ir, skip_wxs)
            if skip_wxs:
                self._l2_l0 = l0
            self._post_vjp[li] = None
        elif self._fused_post_kind is not None:
            x2l, ev2l, post_saved = self._fused_post_fwd(li, self._local(x1), self._local(ev1))
            self._post_vjp[li] = post_saved
        else:
            (x2l, ev2l), post_vjp = jax.vjp(lambda a, b: eng._post(li, a, b), self._local(x1), self._local(ev1))
            # kept for the backward of the same program (the jitted force call runs both in one
            # trace; the staged programs ask for fresh VJPs instead, see clear)
            self._post_vjp[li] = post_vjp
        x2, ev2 = eng._halo_exchange(x2l, ev2l) if not is_last else (x2l, ev2l)
        return (x2, ev2, x1, ev1, Wst, S)

    def _post_bwd_local(self, li, kept, g_x, g_ev, fresh=False, want_g16=False):
        eng = self.eng
        x1, ev1 = kept[0], kept[1]
        x1l, ev1l = self._local(x1), self._local(ev1)
        gxl, gevl = self._local(g_x).astype(x1l.dtype), self._local(g_ev).astype(ev1l.dtype)
        if (self._use_post_v2 and not self._staged_trace and self._post_prec_ov is None
                and not fresh and li in self._post_saved):
            self._post_vjp.pop(li, None)
            z1, eu, ir, saved_skip_wxs = self._post_saved.pop(li)
            is_last = (li == eng.statics["num_layers"] - 1)
            assert bool(saved_skip_wxs) == (self._l2_gl0 is not None), (
                f"FusedPostV2 skip_wxs mismatch on layer {li}: fwd={bool(saved_skip_wxs)}, "
                f"bwd_gl0={self._l2_gl0 is not None}")
            skip_wxs = int(saved_skip_wxs)
            if skip_wxs:
                gev_arg, self._l2_gl0 = self._l2_gl0, None
            else:
                gev_arg = gevl
            res_scale = 1.0 if is_last else self._res_lambdas[li + 1]
            return self._fused_post_bwd_v2(
                li, x1l, ev1l, gxl, gev_arg, z1, eu, ir,
                skip_wxs=skip_wxs, res_scale=res_scale, want_g16=want_g16)
        if self._fused_post_kind is not None:
            saved = None if fresh else self._post_vjp.pop(li, None)
            return self._fused_post_bwd(li, x1l, ev1l, gxl, gevl, saved=saved, want_g16=want_g16)
        vjp = None if fresh else self._post_vjp.pop(li, None)
        if vjp is None:
            _, vjp = jax.vjp(lambda a, b: eng._post(li, a, b), x1l, ev1l)
        gdxl, gdevl = vjp((gxl, gevl))
        return (gdxl, None, gdevl) if want_g16 else (gdxl, gdevl)

    def post_backward(self, li, kept, g_x, g_ev, fresh=False, want_g16=False):
        """dE/d(attention output) from dE/d(layer output): the forward's VJP in the same
        program, else (fresh: a program of its own) the post block's VJP again."""
        if want_g16:
            gdxl, gdx16l, gdevl = self._post_bwd_local(li, kept, g_x, g_ev, fresh=fresh, want_g16=True)
            gdx, gdev = self.eng._halo_exchange(gdxl, gdevl)
            return gdx, gdev, gdx16l
        gdxl, gdevl = self._post_bwd_local(li, kept, g_x, g_ev, fresh=fresh)
        return self.eng._halo_exchange(gdxl, gdevl)

    def attention_backward(self, li, x_l, ev_l, Wst, Sp, gdx, gdev, f3, pos3, nbr, cnt, fresh=False, gdxl=None, gdx_16=None):
        """(dE/dx_in, dE/dev, forces) of layer li from dE/d(its attention output), with the
        forward's filters per pair (Wst) and pair-indexed scores (Sp); pos3: layer 0 on tables
        only."""
        eng, c = self.eng, self._sized()
        if li == 0 and eng._l0 is not None:   # no layer below takes dE/dx_in or dE/dev
            return gdx, gdev, eng._l0.backward(gdx, gdev, f3, pos3, nbr, cnt)
        cached = None if fresh else self._proj.pop(li, None)
        if cached is not None:
            pk, psaved = cached
        else:
            el_in = self._elem_win if c["halo_H"] else eng.elem
            xt = eng._x_in(li, x_l, el_in)
            pk, psaved = self._proj_and_pack(li, xt)
        gdx_k = (gdx_16 if gdx_16 is not None else gdx.astype(jnp.float16)) if self.use_g16 else gdx
        qk1, _, qk2 = pk
        row0 = _row_arg(eng._r0, eng._r0)
        is_tup = isinstance(f3, tuple)
        f_in = (jnp.stack(f3) if is_tup else f3).astype(jnp.float32)
        SC, GFV = self._pair_backward(c, li, pk, ev_l, gdx_k, gdev, self._pp, Sp)
        if li == 0:                           # no layer below takes dE/dx_in (_g_x_below)
            gev, f = c["gather_gfv"](GFV, gdev, f_in, cnt, self._pp[2], row0)
            return gdx, gev, (tuple(f) if is_tup else f)
        nbr_in = self._nbr_w if c["halo_H"] else nbr
        if (self._use_gather_proj and self.chunk is None and psaved[2]
                and (eng.P > 1 or eng.nl == eng.n)):
            w_hi, w_lo = self._W_qkv_bwd[li]
            gdx_add = (gdxl if gdxl is not None else self._local(gdx)) if eng.P > 1 else gdx
            gx, gev, f = c["gather_proj"](qk1, qk2, gdx_k, Wst, SC, GFV, gdev, f_in,
                                          nbr_in, cnt, self._pp[2], row0, psaved[1], w_hi, w_lo, gdx_add)
            return gx, gev, (tuple(f) if is_tup else f)
        *g, gev, f = c["gather"](qk1, qk2, gdx_k, Wst, SC, GFV, gdev, f_in,
                                 nbr_in, cnt, self._pp[2], row0)
        f = tuple(f) if is_tup else f         # forces and the per-axis virial
        gdx_add = (gdxl if gdxl is not None else self._local(gdx)) if eng.P > 1 else gdx
        return self._proj_bwd(li, psaved, g, gdx_add), gev, f

    def layer_backward(self, li, x_l, ev_l, kept, g_x, g_ev, f3, pos3, nbr, cnt):
        eng = self.eng
        if li == 0 and eng._l0 is not None and eng.P > 1:
            # Project gdxl (nl, F) -> Pl (nl, T*NH) before halo exchange (T*NH < F and nl rows instead of nw).
            gdxl, gdevl = self._post_bwd_local(li, kept, g_x, g_ev)
            Pl = eng._l0.project_gdx(gdxl)
            P_win, gdev = eng._halo_exchange(Pl, gdevl)
            P_win, gdev = jax.lax.optimization_barrier((P_win, gdev))
            f3 = eng._l0.backward(P_win, gdev, f3, pos3, nbr, cnt, pre_projected=True)
            return None, gdev, f3
        if eng.P > 1:
            if self.use_g16:
                gdxl, gdx16l, gdevl = self._post_bwd_local(li, kept, g_x, g_ev, want_g16=True)
                if gdx16l is None:
                    gdx16l = gdxl.astype(jnp.float16)
                # Exchange FP16 gdx16l packed with FP32 gdevl via uint32 views (same bit width per lane,
                # avoids exchanging FP32 gdx and casting the full (nw, F) window back to FP16).
                gdx16_u32, gdev_u32 = eng._halo_exchange(
                    gdx16l.view(jnp.uint32), gdevl.view(jnp.uint32))
                gdx_16 = gdx16_u32.view(jnp.float16)
                gdev = gdev_u32.view(gdevl.dtype)
                x_l, ev_l, gdxl, gdx_16, gdev = jax.lax.optimization_barrier((x_l, ev_l, gdxl, gdx_16, gdev))
                g_xin, gev, f3 = self.attention_backward(
                    li, x_l, ev_l, kept[2], kept[3], gdxl, gdev, f3, pos3, nbr, cnt,
                    gdxl=gdxl, gdx_16=gdx_16)
            else:
                gdxl, gdevl = self._post_bwd_local(li, kept, g_x, g_ev)
                gdx, gdev = eng._halo_exchange(gdxl, gdevl)
                x_l, ev_l, gdxl, gdx, gdev = jax.lax.optimization_barrier((x_l, ev_l, gdxl, gdx, gdev))
                g_xin, gev, f3 = self.attention_backward(
                    li, x_l, ev_l, kept[2], kept[3], gdx, gdev, f3, pos3, nbr, cnt, gdxl=gdxl)
        else:
            want_g16 = bool(self.use_g16 and (li > 0 or eng._l0 is None))
            if want_g16:
                gdx, gdev, gdx_16 = self.post_backward(li, kept, g_x, g_ev, want_g16=True)
                if gdx_16 is not None:
                    x_l, ev_l, gdx, gdx_16, gdev = jax.lax.optimization_barrier((x_l, ev_l, gdx, gdx_16, gdev))
                else:
                    x_l, ev_l, gdx, gdev = jax.lax.optimization_barrier((x_l, ev_l, gdx, gdev))
            else:
                gdx, gdev = self.post_backward(li, kept, g_x, g_ev)
                gdx_16 = None
                x_l, ev_l, gdx, gdev = jax.lax.optimization_barrier((x_l, ev_l, gdx, gdev))
            g_xin, gev, f3 = self.attention_backward(li, x_l, ev_l, kept[2], kept[3], gdx, gdev, f3, pos3, nbr, cnt,
                                                     gdx_16=gdx_16)
        if self._use_post_v2 and not self._staged_trace and self._post_prec_ov is None and li > 0:
            return g_xin, gev, f3
        return eng._g_x_below(li, g_xin), gev, f3

    # ---- in chunks: the engine's attention, a chunk of rows at a time ---------------------
    def attend(self, li, x_l, ev_l, pos3, nbr, cnt):
        """The engine's _attend: (x_in + dx, ev + dev) of layer li, each chunk's pair records
        and scores made, its rows' messages added, and dropped."""
        eng, nc = self.eng, self.chunk
        if li == 0 and eng._l0 is not None:        # layer 0 on element-pair tables: no chunks
            return eng._l0.forward(pos3, nbr, cnt)
        c = self._sized(nc)
        pos3 = _f64(pos3)
        proj = eng._projections(li, x_l, range(5))
        pk = self._pack_proj(proj)

        def chunk(start, first_new, carry):
            row = _row_arg(start, first_new)
            rec = self._records(pos3, nbr, cnt, row, nc)
            S, _ = self._pairs(c, li, pk, ev_l, rec, keep_w=False)
            return tuple(c["msg"](pk[1], S, rec[1], nbr, cnt, rec[2], row, *carry))
        # the messages added into x_in (its own buffer) and a copy of ev, each row once
        return eng._tile_loop(chunk, (eng._x_in(li, x_l, eng.elem), ev_l + 0.0), nc)

    def attention_backward_pass(self, li, pi, x_l, ev, pos3, nbr, cnt, gdx, gdev, carry):
        """The engine's _attention_backward_pass (one pass: the kernels take both channels):
        each chunk's pair records, filters and scores made again, its pairs' backward, its
        rows' gathers, and its rows' dE/dx_in from their projections' gradients. carry = (dE/dx_in,
        dE/dev, the per-atom force and virial sums); in place (x_l None), carry[0] holds the
        layer input until a chunk overwrites its rows."""
        eng, nc = self.eng, self.chunk
        if li == 0 and eng._l0 is not None:        # layer 0 on element-pair tables: no chunks
            return eng._l0.backward_carry(gdx, gdev, carry, pos3, nbr, cnt)
        c = self._sized(nc)
        pos3 = _f64(pos3)
        inplace = eng._inplace(li)
        proj = eng._projections(li, carry[0] if inplace else x_l, range(5))
        pk = self._pack_proj(proj)
        qk1, _, qk2 = pk
        gdx_k = gdx.astype(jnp.float16) if self.use_g16 else gdx

        def chunk(start, first_new, carry):
            g_xin, g_ev, f = carry
            row = _row_arg(start, first_new)
            rec = self._records(pos3, nbr, cnt, row, nc)
            S, Wst = self._pairs(c, li, pk, ev, rec, keep_w=(li > 0))
            SC, GFV = self._pair_backward(c, li, pk, ev, gdx_k, gdev, rec, S)
            if li == 0:
                g_ev, f = c["gather_gfv"](GFV, g_ev, f, cnt, rec[2], row)
                return g_xin, g_ev, f
            *g, g_ev, f = c["gather"](qk1, qk2, gdx_k, Wst, SC, GFV, g_ev, f, nbr, cnt, rec[2], row)
            rows = jax.lax.dynamic_slice_in_dim(g_xin if inplace else x_l, start, nc)
            xt = eng._x_in(li, rows, jax.lax.dynamic_slice_in_dim(eng.elem, start, nc))
            _, vjp = jax.vjp(lambda xx: tuple(eng._project(li, xx)), xt)
            (gx,) = vjp(tuple(g))
            old = jax.lax.dynamic_slice_in_dim(g_xin, start, nc)
            new = (jax.lax.dynamic_slice_in_dim(gdx, start, nc) if inplace else old) + gx
            # the rows the previous chunk wrote (the last chunk shifted back) keep theirs
            g_xin = jax.lax.dynamic_update_slice_in_dim(
                g_xin, jnp.where(eng._rows_mask(start, first_new, nc), new, old), start, 0)
            return g_xin, g_ev, f
        g_xin, g_ev, f = eng._tile_loop(chunk, (carry[0], carry[1], jnp.stack(carry[2:])), nc)
        return (g_xin, g_ev, *f)

    # ---- the staged programs (domains, the staged memory path) --------------------------
    def stage_fns(self, li):
        """(post, att) for the staged backward: post(x_l, ev_l, kept, g_x, g_ev, R, nb) ->
        (gdx, gdev); att(x_l, ev_l, gdx, gdev, carry, extra, R, nb) -> carry', extra being
        what the forward kept beyond (x1, ev1): the filters per pair and the scores. None in
        chunks: the engine's own stages, its attention on the kernels."""
        eng = self.eng
        if self.chunk is not None:
            return None

        def post(x_l, ev_l, kept, g_x, g_ev, R, nb):
            self.use(nb)
            try:
                return self.post_backward(li, kept, g_x, g_ev, fresh=True)
            finally:
                self.clear()

        def att(x_l, ev_l, gdx, gdev, carry, extra, R, nb):
            self.use(nb)
            try:
                if x_l is None and eng._inplace(li):
                    x_l = carry[0]                     # in place: the layer input rides in the carry (layer 0: None)
                g_xin, gev, f3 = self.attention_backward(li, x_l, ev_l, extra[0], extra[1], gdx, gdev, carry[2:],
                                                         eng._pos3(R), nb[3], nb[4], fresh=True)
                return (g_xin, gev) + tuple(f3)
            finally:
                self.clear()
        return post, att

    # ---- short-range repulsion (fused in PairPrepV2) + heads ------------------------------
    def head_local(self, x, pos3, nb, *, gather_obs=True):
        if len(nb) < 11:
            return self._orig_head_local(x, pos3, nb, gather_obs=gather_obs)
        eng = self.eng
        e_sr, fw_sr = nb[9], nb[10]
        e_loc, raw_q, a0, c6 = eng._heads(self._local(x), eng._mine(eng.z))
        if gather_obs:
            raw_q, a0, c6 = eng._gather_rows(raw_q, a0, c6)
        fw_out = fw_sr if (not eng.staged and self.chunk is None) else tuple(fw_sr)
        return eng._add_mine(e_sr, e_loc), raw_q, a0, c6, fw_out

    def _heads_py(self, x, z):
        with jax.default_matmul_precision(self._heads_prec):
            return self._orig_heads(x, z)

    def heads(self, x, z):
        eng = self.eng
        if (getattr(self, "_use_folded_heads", False) and not getattr(self, "_staged_trace", False)
                and self._heads_prec_ov is None
                and getattr(self, "_l2_l0", None) is not None and x.shape[0] in (eng.n, eng.nl)):
            n_a, S = x.shape[0], jax.ShapeDtypeStruct
            l0, self._l2_l0 = self._l2_l0, None
            zi = z.astype(jnp.int32)
            outs = (S((n_a,), jnp.float32), S((n_a,), jnp.float32), S((n_a,), jnp.float32), S((n_a,), jnp.float32),
                    S((n_a, 384), jnp.float32), S((n_a, 2), jnp.float32))
            prec_tag = "fp16x3" if self.is_fp16 else "tf32x3"
            h_tag = "v2_256_" if eng.F == 256 else ""
            e_loc, raw_q, a0, c6, h_pre, s_ac = jax.ffi.ffi_call(f"{self.prefix}_heads_fwd_{h_tag}{prec_tag}", outs)(
                x.astype(jnp.float32), l0, zi, *self._folded_heads_args)
            self._heads_vjp = (x, "folded", h_pre, s_ac, zi)
            return e_loc, raw_q, a0, c6
        fused_kind = getattr(self, "_fused_heads_kind", None)
        if fused_kind is not None:
            xl = self._local(x) if x.shape[0] in (eng.nl, eng.n) else x
            zl = eng._mine(z) if z.shape[0] == eng.n else z
            m = xl.shape[0]
            S, f32 = jax.ShapeDtypeStruct, jnp.float32
            tgt = f"{self.prefix}_heads_fwd_{fused_kind}"
            return jax.ffi.ffi_call(tgt, (S((m,), f32),) * 4)(
                xl.astype(f32), zl.astype(jnp.int32), *self._heads_args)
        if x.shape[0] != eng.n and x.shape[0] != eng.nl:
            return self._heads_py(x, z)
        xl, zl = self._local(x), eng._mine(z)
        out, vjp = jax.vjp(lambda xx: self._heads_py(xx, zl), xl)
        self._heads_vjp = (x, xl, vjp)
        return out

    def head_backward(self, x, g_raw, ga0, gc6, w_e=None):
        cached, self._heads_vjp = self._heads_vjp, None
        eng = self.eng
        if (getattr(self, "_use_folded_heads", False) and not getattr(self, "_staged_trace", False)
                and self._heads_prec_ov is None
                and cached is not None and len(cached) == 5 and cached[0] is x and cached[1] == "folded"):
            _, _, h_pre, s_ac, zi = cached
            n_a, S = x.shape[0], jax.ShapeDtypeStruct
            Wh_hi, Wh_lo, We_l0, _, w2_all, e_sc, _, _, _, _ = self._folded_heads_args
            g_e = jnp.ones((n_a,), jnp.float32) if w_e is None else self._local(w_e).astype(jnp.float32)
            g_r = self._local(g_raw).astype(jnp.float32)
            g_a = self._local(ga0).astype(jnp.float32) if eng.disp else jnp.zeros((n_a,), jnp.float32)
            g_c = self._local(gc6).astype(jnp.float32) if eng.disp else jnp.zeros((n_a,), jnp.float32)
            prec_tag = "fp16x3" if self.is_fp16 else "tf32x3"
            h_tag = "v2_256_" if eng.F == 256 else ""
            gx_mlp, g_l0 = jax.ffi.ffi_call(
                f"{self.prefix}_heads_bwd_{h_tag}{prec_tag}",
                (S((n_a, eng.F), jnp.float32), S((n_a, eng.nh), jnp.float32)))(
                h_pre, s_ac, zi, g_e, g_r, g_a, g_c,
                Wh_hi, Wh_lo, We_l0, w2_all, e_sc, do_disp=np.int64(int(eng.disp)))
            self._l2_gl0 = g_l0
            self._fused_heads_hits += 1
            return gx_mlp
        xl = self._local(x)
        fused_kind = getattr(self, "_fused_heads_kind", None)
        is_chunked = (getattr(self, "_chunk", None) is not None or getattr(self, "_budget", None) is not None)
        if fused_kind is not None:
            zl = eng._mine(eng.z) if eng.P > 1 else eng.z
            if xl.shape[0] == zl.shape[0]:
                f32 = jnp.float32
                g_raw = self._local(g_raw).astype(f32)
                ga0 = (self._local(ga0).astype(f32) if eng.disp else jnp.zeros_like(g_raw))
                gc6 = (self._local(gc6).astype(f32) if eng.disp else jnp.zeros_like(g_raw))
                ge = jnp.ones_like(g_raw) if w_e is None else self._local(w_e).astype(f32)
                tgt = f"{self.prefix}_heads_bwd_{fused_kind}"
                kw = dict(do_disp=np.int64(int(eng.disp))) if fused_kind == 256 else {}
                gxl = jax.ffi.ffi_call(tgt, jax.ShapeDtypeStruct(xl.shape, f32))(
                    xl.astype(f32), zl.astype(jnp.int32), ge, g_raw, ga0, gc6, *self._heads_args, **kw)
                self._fused_heads_hits += 1
                if is_chunked and eng.P > 1 and x.shape[0] == eng.n:
                    return jax.lax.dynamic_update_slice_in_dim(x.astype(f32), gxl, eng._r0, 0)
                return gxl
        use_cached = (cached is not None and (cached[0] is x or cached[1] is xl)
                      and not (is_chunked and eng.P > 1))
        if use_cached or (not is_chunked and eng.P > 1 and xl.shape[0] == eng.nl):
            g_raw_l = self._local(g_raw)
            ga0_l = self._local(ga0) if eng.disp else jnp.zeros_like(g_raw_l)
            gc6_l = self._local(gc6) if eng.disp else jnp.zeros_like(g_raw_l)
            e_l = jnp.ones_like(g_raw_l) if w_e is None else self._local(w_e)
            if use_cached:
                self._heads_vjp_hits += 1
                vjp = cached[2]
            else:
                zl = eng._mine(eng.z)
                _, vjp = jax.vjp(lambda xx: self._heads_py(xx, zl), xl)
            return vjp((e_l.astype(g_raw_l.dtype), g_raw_l,
                        ga0_l.astype(g_raw_l.dtype), gc6_l.astype(g_raw_l.dtype)))[0]
        return self._orig_head_backward(x, g_raw, ga0, gc6, w_e, heads_fn=self._heads_py)

    # ---- the long range (LongRangeFast3 / Fast3M + exact fallback) ------------------------
    def _lr_flags(self):
        """The long-range kernel's switches, from the engine as laid out now (its reach
        changes with free space's box, _fit)."""
        eng = self.eng
        return (int(eng.elec) | int(eng.disp) << 1 | int(eng.pme_disp is not None) << 2
                | int(eng.r_tab < eng.reach) << 3 | int(eng.reach > 0.45 * eng.rc_lr) << 4
                | int(eng.reach > eng.rc_lr - eng.statics["dispersion_energy_cutoff_lr_damping"]) << 5
                | int(eng.images) << 6)

    def long_range(self, pos3, grid, q, a0, c6, e_atom, f3):
        eng, c = self.eng, self._sized()
        pord_cached, self._pord = self._pord, None
        if not (eng.elec or eng.disp):
            z0 = jnp.zeros((eng.n,), jnp.float32)
            return e_atom, z0, z0, z0, f3, jnp.zeros((), jnp.int32)
        order, cell_start, cell_of = grid
        phi_v, phi_d, c6lr_v, c6lr_d = self.pair_tables
        pos3 = _f64(pos3)
        box_d = eng._box(pos3[0])
        lrs = eng.lrs.at[1].multiply(PAIR_SUB).at[2].divide(PAIR_SUB)      # the tables at every PAIR_SUB-th node
        q_f32 = q.astype(jnp.float32)
        use_fast = not eng.images
        if use_fast and eng.P > 1:
            from ..engine import AXIS
            pord = pord_cached if pord_cached is not None else _wrap_order(pos3, order, box_d)
            rank_arg = jnp.reshape(jnp.asarray(lax.axis_index(AXIS), jnp.int32), (1,))
            partial7, vir3, _ = c["lr_fast_m"](
                *pord, box_d, eng.z, order, cell_start, cell_of,
                q_f32, a0, c6, eng.alphas, eng.c6tab, phi_v, phi_d, lrs,
                c6lr_v, c6lr_d, rank_arg,
                NX=np.int64(eng.nc[0]), NY=np.int64(eng.nc[1]), NZ=np.int64(eng.nc[2]), KC=np.int64(eng.kc),
                flags=np.int64(self._lr_flags()), NL=np.int64(eng.nl))
            if eng.P * eng.nl == eng.n:
                loc7 = lax.psum_scatter(partial7, AXIS, scatter_dimension=0, tiled=True)
            else:
                loc7 = eng._mine(lax.psum(partial7, AXIS))
            e = eng._add_mine(e_atom, loc7[:, 0])
            if self.chunk is None:
                gq, ga0, gc6 = loc7[:, 1], loc7[:, 2], loc7[:, 3]
            else:
                r0 = eng._r0
                z_n = jnp.zeros((eng.n,), jnp.float32)
                gq = lax.dynamic_update_slice_in_dim(z_n, loc7[:, 1], r0, 0)
                ga0 = lax.dynamic_update_slice_in_dim(z_n, loc7[:, 2], r0, 0)
                gc6 = lax.dynamic_update_slice_in_dim(z_n, loc7[:, 3], r0, 0)
            # Add each rank's partial virial directly into f3[3:] on a row uniquely owned by
            # this rank under _counted(_mine(.)) (zero extra collectives for all realistic n);
            # fall back to psum -> row 0 only when the last rank has no uniquely counted rows.
            is_tup = isinstance(f3, tuple)
            if is_tup:
                if (eng.P - 1) * eng.nl < eng.n:
                    vrow = eng._r0 + eng.nl - 1
                    f_vir = tuple(f3[3 + k].at[vrow].add(vir3[k].astype(f3[3 + k].dtype)) for k in range(3))
                else:
                    vir3_tot = lax.psum(vir3, AXIS)
                    f_vir = tuple(f3[3 + k].at[0].add(vir3_tot[k].astype(f3[3 + k].dtype)) for k in range(3))
                f_out = (
                    eng._add_mine(f3[0], loc7[:, 4]),
                    eng._add_mine(f3[1], loc7[:, 5]),
                    eng._add_mine(f3[2], loc7[:, 6]),
                    *f_vir,
                )
            else:
                r0 = jnp.asarray(eng._r0, jnp.int32)
                z0 = jnp.int32(0)
                f_loc_new = lax.dynamic_slice(f3, (z0, r0), (3, eng.nl)) + loc7[:, 4:7].T.astype(f3.dtype)
                f_out = lax.dynamic_update_slice(f3, f_loc_new, (z0, r0))
                if (eng.P - 1) * eng.nl < eng.n:
                    vrow = r0 + eng.nl - 1
                    f_out = f_out.at[3:, vrow].add(vir3.astype(f3.dtype))
                else:
                    vir3_tot = lax.psum(vir3, AXIS)
                    f_out = f_out.at[3:, 0].add(vir3_tot.astype(f3.dtype))
            return e, gq, ga0, gc6, f_out, jnp.zeros((), jnp.int32)
        if use_fast:
            pord = pord_cached if pord_cached is not None else _wrap_order(pos3, order, box_d)
            z_arg, q_arg, a0_arg, c6_arg = eng.z, q_f32, a0, c6
            fn = c["lr_fast"]
        else:
            pord = tuple(x[order] for x in pos3)
            z_arg, q_arg, a0_arg, c6_arg = eng.z[order], q_f32[order], a0[order], c6[order]
            fn = c["lr"]
        is_tup = isinstance(f3, tuple)
        f_in = jnp.stack(f3) if is_tup else f3
        res = fn(
            *pord, box_d, z_arg, order, cell_start, cell_of,
            q_arg, a0_arg, c6_arg, eng.alphas, eng.c6tab, phi_v, phi_d, lrs,
            c6lr_v, c6lr_d, e_atom, f_in, eng._row_arg(),
            NX=np.int64(eng.nc[0]), NY=np.int64(eng.nc[1]), NZ=np.int64(eng.nc[2]), KC=np.int64(eng.kc),
            flags=np.int64(self._lr_flags()), NL=np.int64(eng.nl))
        e, gq, ga0, gc6, f = res[:5]
        return e, gq, ga0, gc6, (tuple(f) if is_tup else f), jnp.zeros((), jnp.int32)

    def pme_spread(self, pos3, w, L, shape, bspline=False):
        n0, n1, n2 = (int(v) for v in shape)
        box = jnp.stack([jnp.asarray(L[k], jnp.float64) for k in range(3)])
        return jax.ffi.ffi_call(
            f"{self.prefix}_pme_spread", jax.ShapeDtypeStruct((n0 * n1 * n2,), jnp.float32))(
            *_f64(pos3), w.astype(jnp.float32), box,
            n0=np.int64(n0), n1=np.int64(n1), n2=np.int64(n2), bspline=np.int64(int(bspline)))

    def pme_gather(self, at, pot, L, shape, inv_v, bspline=False):
        n0, n1, n2 = (int(v) for v in shape)
        m = at[0].shape[0]
        box = jnp.stack([jnp.asarray(L[k], jnp.float64) for k in range(3)])
        S = jax.ShapeDtypeStruct
        return jax.ffi.ffi_call(
            f"{self.prefix}_pme_gather", (S((m,), jnp.float32),) * 4)(
            *_f64(at), pot.astype(jnp.float32), box, jnp.asarray(inv_v, jnp.float32).reshape(1),
            n0=np.int64(n0), n1=np.int64(n1), n2=np.int64(n2), bspline=np.int64(int(bspline)))

    def pme_spread2(self, pos3, w1, w2, L, shape, bspline=False):
        n0, n1, n2 = (int(v) for v in shape)
        box = jnp.stack([jnp.asarray(L[k], jnp.float64) for k in range(3)])
        S = jax.ShapeDtypeStruct
        return jax.ffi.ffi_call(
            f"{self.prefix}_pme_spread2", (S((n0 * n1 * n2,), jnp.float32),) * 2)(
            *_f64(pos3), w1.astype(jnp.float32), w2.astype(jnp.float32), box,
            n0=np.int64(n0), n1=np.int64(n1), n2=np.int64(n2), bspline=np.int64(int(bool(bspline))))

    def pme_spread_slab(self, pos3, w, L, shape, x0, ns, bspline=False):
        n0, n1, n2 = (int(v) for v in shape)
        ns = int(ns)
        box = jnp.stack([jnp.asarray(L[k], jnp.float64) for k in range(3)])
        x0_arg = jnp.asarray(x0, jnp.int32).reshape(1)
        bs_arg = jnp.asarray(bspline, jnp.int32).reshape(1)
        return jax.ffi.ffi_call(
            f"{self.prefix}_pme_spread_slab", jax.ShapeDtypeStruct((ns * n1 * n2,), jnp.float32))(
            *_f64(pos3), w.astype(jnp.float32), box, x0_arg, bs_arg,
            n0=np.int64(n0), n1=np.int64(n1), n2=np.int64(n2), ns=np.int64(ns))

    def pme_gather2(self, at, pot_a, pot_b, L, shape, inv_v1, inv_v2, swap=False, bspline=False):
        n0, n1, n2 = (int(v) for v in shape)
        m = at[0].shape[0]
        box = jnp.stack([jnp.asarray(L[k], jnp.float64) for k in range(3)])
        S = jax.ShapeDtypeStruct
        sw = jnp.asarray(swap, jnp.int32).reshape(1)
        return jax.ffi.ffi_call(
            f"{self.prefix}_pme_gather2", (S((m,), jnp.float32),) * 8)(
            *_f64(at), pot_a.astype(jnp.float32), pot_b.astype(jnp.float32), box,
            jnp.asarray(inv_v1, jnp.float32).reshape(1), jnp.asarray(inv_v2, jnp.float32).reshape(1), sw,
            n0=np.int64(n0), n1=np.int64(n1), n2=np.int64(n2),
            bspline=np.int64(int(bool(bspline))))

    def pme_gather_win(self, at, pot, L, shape, inv_v, x0, ns, B, bspline=False):
        n0, n1, n2 = (int(v) for v in shape)
        m = at[0].shape[0]
        box = jnp.stack([jnp.asarray(L[k], jnp.float64) for k in range(3)])
        S = jax.ShapeDtypeStruct
        x0_arg = jnp.asarray(x0, jnp.int32).reshape(1)
        out = jax.ffi.ffi_call(
            f"{self.prefix}_pme_gather_win", (S((m,), jnp.float32),) * 4 + (S((1,), jnp.int32),))(
            *_f64(at), pot.astype(jnp.float32), box,
            jnp.asarray(inv_v, jnp.float32).reshape(1), x0_arg,
            n0=np.int64(n0), n1=np.int64(n1), n2=np.int64(n2), ns=np.int64(ns), B=np.int64(B),
            bspline=np.int64(int(bool(bspline))))
        ov = out[4][0]
        self._pme_over = ov if self._pme_over is None else jnp.maximum(self._pme_over, ov)
        return out[:4]

    def pme_gather2_win(self, at, pot_a, pot_b, L, shape, inv_v1, inv_v2, swap, x0, ns, B, bspline=False):
        n0, n1, n2 = (int(v) for v in shape)
        m = at[0].shape[0]
        box = jnp.stack([jnp.asarray(L[k], jnp.float64) for k in range(3)])
        S = jax.ShapeDtypeStruct
        sw = jnp.asarray(swap, jnp.int32).reshape(1)
        x0_arg = jnp.asarray(x0, jnp.int32).reshape(1)
        out = jax.ffi.ffi_call(
            f"{self.prefix}_pme_gather2_win", (S((m,), jnp.float32),) * 8 + (S((1,), jnp.int32),))(
            *_f64(at), pot_a.astype(jnp.float32), pot_b.astype(jnp.float32), box,
            jnp.asarray(inv_v1, jnp.float32).reshape(1), jnp.asarray(inv_v2, jnp.float32).reshape(1),
            sw, x0_arg,
            n0=np.int64(n0), n1=np.int64(n1), n2=np.int64(n2), ns=np.int64(ns), B=np.int64(B),
            bspline=np.int64(int(bool(bspline))))
        ov = out[8][0]
        self._pme_over = ov if self._pme_over is None else jnp.maximum(self._pme_over, ov)
        return out[:8]

    def pme_kspace_virial(self, rho_hat, Lk, smearing, shape, y0=0, is_disp=False, xlast=False, bspline=False):
        n0, n1, n2 = (int(v) for v in shape)
        n1s = int(rho_hat.shape[0] if xlast else rho_hat.shape[1])
        Lk64 = jnp.stack([jnp.asarray(Lk[k], jnp.float64) for k in range(3)])
        sm32 = jnp.asarray(smearing, jnp.float32).reshape(1)
        y0_arg = jnp.asarray(y0, jnp.int32).reshape(1)
        disp_arg = jnp.asarray(is_disp, jnp.int32).reshape(1)
        S = jax.ShapeDtypeStruct
        out = jax.ffi.ffi_call(
            f"{self.prefix}_pme_kspace_virial",
            (S(rho_hat.shape, jnp.complex64), S((3,), jnp.float32), S((2048 * 6,), jnp.int32)),
            input_output_aliases={0: 0})(
            rho_hat.astype(jnp.complex64), Lk64, sm32, y0_arg, disp_arg,
            n0=np.int64(n0), n1=np.int64(n1), n2=np.int64(n2), n1s=np.int64(n1s),
            xlast=np.int64(int(bool(xlast))), bspline=np.int64(int(bool(bspline))))
        return out[:2]

    def pme_spread2_batch(self, pos3, w1, w2, L, shape, bspline1=False):
        n0, n1, n2 = (int(v) for v in shape)
        box = jnp.stack([jnp.asarray(L[k], jnp.float64) for k in range(3)])
        return jax.ffi.ffi_call(
            f"{self.prefix}_pme_spread2_batch", jax.ShapeDtypeStruct((2, n0, n1, n2), jnp.float32))(
            *_f64(pos3), w1.astype(jnp.float32), w2.astype(jnp.float32), box,
            n0=np.int64(n0), n1=np.int64(n1), n2=np.int64(n2), bspline1=np.int64(int(bool(bspline1))))

    def pme_spread2_slab(self, pos3, w1, w2, L, shape, x0, ns, bspline1=False):
        n0, n1, n2 = (int(v) for v in shape)
        ns = int(ns)
        box = jnp.stack([jnp.asarray(L[k], jnp.float64) for k in range(3)])
        x0_arg = jnp.asarray(x0, jnp.int32).reshape(1)
        return jax.ffi.ffi_call(
            f"{self.prefix}_pme_spread2_slab", jax.ShapeDtypeStruct((2, ns, n1, n2), jnp.float32))(
            *_f64(pos3), w1.astype(jnp.float32), w2.astype(jnp.float32), box, x0_arg,
            n0=np.int64(n0), n1=np.int64(n1), n2=np.int64(n2), ns=np.int64(ns),
            bspline1=np.int64(int(bool(bspline1))))

    def pme_gather2_batch(self, at, pot2, L, shape, inv_v1, inv_v2, bspline1=False):
        n0, n1, n2 = (int(v) for v in shape)
        m = at[0].shape[0]
        box = jnp.stack([jnp.asarray(L[k], jnp.float64) for k in range(3)])
        S = jax.ShapeDtypeStruct
        return jax.ffi.ffi_call(
            f"{self.prefix}_pme_gather2_batch", (S((m,), jnp.float32),) * 8)(
            *_f64(at), pot2.astype(jnp.float32), box,
            jnp.asarray(inv_v1, jnp.float32).reshape(1), jnp.asarray(inv_v2, jnp.float32).reshape(1),
            n0=np.int64(n0), n1=np.int64(n1), n2=np.int64(n2), bspline1=np.int64(int(bool(bspline1))))

    def pme_kspace_virial2(self, rho2_hat, Lk_el, Lk_dp, sm_el, sm_dp, shape, y0=0, xlast=False, bspline1=False):
        n0, n1, n2 = (int(v) for v in shape)
        n1s = int(rho2_hat.shape[1] if xlast else rho2_hat.shape[2])
        Lk_e = jnp.stack([jnp.asarray(Lk_el[k], jnp.float64) for k in range(3)])
        Lk_d = jnp.stack([jnp.asarray(Lk_dp[k], jnp.float64) for k in range(3)])
        y0_arg = jnp.asarray(y0, jnp.int32).reshape(1)
        S = jax.ShapeDtypeStruct
        out = jax.ffi.ffi_call(
            f"{self.prefix}_pme_kspace_virial2",
            (S(rho2_hat.shape, jnp.complex64), S((6,), jnp.float32), S((2048 * 12,), jnp.int32)),
            input_output_aliases={0: 0})(
            rho2_hat.astype(jnp.complex64), Lk_e, Lk_d,
            jnp.asarray(sm_el, jnp.float32).reshape(1), jnp.asarray(sm_dp, jnp.float32).reshape(1), y0_arg,
            n0=np.int64(n0), n1=np.int64(n1), n2=np.int64(n2), n1s=np.int64(n1s),
            xlast=np.int64(int(bool(xlast))), bspline1=np.int64(int(bool(bspline1))))
        return out[:2]


def attach(eng, strict=False, chunk=None, precision=None):
    """The engine's methods on the CUDA kernels (the instance only). Returns the kernels
    object, or None (with a log line) where they do not apply or cannot be built; strict
    (kernels="cuda" asked for explicitly) raises instead of falling back. chunk (rows): the
    per-pair data a chunk at a time whatever the memory (default: as plan finds room)."""
    prec = cuda_precision(precision)
    why, free = unsupported(eng, prec), None
    if why is None and chunk is None:
        from ..md import _free_bytes
        free = _free_bytes()
        why = plan(eng, free, prec)[1]
    if why:
        if strict:
            raise RuntimeError(f"Flash: the CUDA kernels do not serve this engine ({why})")
        logger.info("Flash: CUDA kernels not used (%s); Pallas kernels", why)
        return None
    try:
        ck = CudaKernels(eng, chunk, free, precision=prec)
    except (BuildError, OSError) as e:       # nvcc failed or unusable, a library does not load, no lock
        if strict:
            raise
        logger.warning("Flash: CUDA kernels not built (%s); Pallas kernels", str(e).splitlines()[0][:160])
        return None
    ck.wire()
    eng.cuda_kernels = ck
    eng._pallas_pair = None
    eng.kernel_precision = ck.precision
    eng._plan_halo()
    if eng._l0 is not None and ck.l0_prefix is None and ck.chunk is None:
        ck.replan()
    if hasattr(eng, "_jit"):
        eng._build_jit()
    logger.info("Flash: CUDA kernels (%s; %s; ~%.0f KiB/atom)",
                prec, f"chunks of {ck.chunk} rows" if ck.chunk else "per-pair data kept", ck.kib)
    return ck
