"""SO3LR-Flash on optimized CUDA kernels:
- BuildGridFast (CUDA counting sort) + EllSort (coalesced 3-cell X-span + in-SMEM bitonic sort)
- PairPrepV2 (1-bit signed PIDX, zero shadow slots) + SrPair (unordered-pair ZBL/NLH early-exit)
- Layer 0 hybrid element-pair table kernels (half-split zero-spill L0FwdAtomPG + L0BwdPair)
- Arch B v3/v4 attention (packed interleaved QK[N, F, 2], head-major Wst[P, NH, 2, 32],
  pair-indexed S_pair/SC_pair/GFV_pair, Tensor-Core WA^T, turbo __ldg full-MLP BwdGatherV4)
- LongRangeFast3 (32-atom warp-tiled Newton's 3rd law + spherical cell narrowing) + exact fallback
- Selectable precision via ``kernel_precision`` / ``$SO3LR_CUDA_PRECISION``:
    * "fast" (default):   FP16 attention + 22-bit FP16x3/TF32x3 per-atom MLPs (2.5-3.2x faster, <1 meV/at/ns NVE drift)
    * "strict":           TF32 x3 attention & per-atom MLPs (passes float64 1e-6/1e-4 tests, <0.02 meV/at/ns NVE drift)
"""
import functools
import logging
import os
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
    """The position columns in float64."""
    return tuple(c if c.dtype == jnp.float64 else c.astype(jnp.float64) for c in pos3)


def _row_arg(start, first_new):
    """The kernels' row argument of a range of rows: its first row, and the first it writes."""
    return jnp.stack([jnp.asarray(start, jnp.int32), jnp.asarray(first_new, jnp.int32)])


def variant(eng):
    """The kernels' build variant of this engine's model: (features, heads, equivariant
    components, the spherical filters' hidden units, the entries' degrees as nibbles, the
    radial tables' rank), or None where the kernels are not written for it."""
    degrees = [int(d) for d in eng.statics["degrees"]]
    if not (eng.G == 32 and eng.nh in (4, 8) and set(degrees) <= {1, 2, 3, 4} and eng.sh % 32 == 0):
        return None
    degs = sum(d << (4 * e) for e, d in enumerate(degrees))
    return (eng.F, eng.nh, eng.M, eng.sh, degs, 48 if eng.nh == 4 else 64)


def kib_per_atom(eng, precision=None):
    """What the engine holds per atom at its peak on the kernels, every layer's per-pair data
    kept for its backward, in KiB."""
    from ..engine import mode_kib
    prec = cuda_precision(precision)
    w_scale = 0.5 if prec != "strict" else 1.0
    per_layer = w_scale * eng.K * eng.F + 2 * eng.K * eng.nh + 3 * eng.F + 3 * eng.M
    floats = eng.statics["num_layers"] * per_layer + 8 * eng.F + _slot_floats(eng, prec)
    return mode_kib("fast", eng.statics) + floats * 4 / 1024


def _slot_floats(eng, precision=None):
    """One layer's backward temporaries per row, in floats (pair-indexed: K/2 pairs per row)."""
    gfv = ((eng.M + 6 + 31) // 32) * 32
    return (eng.K // 2) * (8 * eng.nh + bwd_copies(variant(eng), precision) * gfv)


def chunked_kib_per_atom(eng):
    """What the engine holds per atom at its peak with the per-pair data made a chunk of rows
    at a time (chunk_kib_per_row), in KiB."""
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
    """A chunk's per-pair and per-slot buffers per row, in KiB (no shadow slots)."""
    K, F, NH = eng.K, eng.F, eng.nh
    return (K * 2 * F + K * 4 * NH + K * 12 + K + _slot_floats(eng, precision) + 5 * F) * 4 / 1024


GIB = 1 << 30
MARGIN = 1.05
MIN_CHUNK = 2 * GIB
CHUNK_BUDGET = (24 * GIB, 64 * GIB)
STAGE_SHARE = 0.4
MODES = ("fast", "default")


def serves(mode):
    """Whether the kernels serve an engine memory mode."""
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


def kept_bytes(eng, precision=None):
    """The bytes the kernels need on this engine with every layer's per-pair data kept."""
    return eng.n * kib_per_atom(eng, precision) * 1024 * MARGIN + GIB


def plan(eng, free, precision=None):
    """(bytes for a chunk's buffers, None) for the kernels on this engine in free bytes."""
    if eng.keep_attention and kept_bytes(eng, precision) <= free:
        return None, None
    room = free - eng.n * chunked_kib_per_atom(eng) * 1024 * MARGIN - GIB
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
    """(the fastest of MODES in which the kernels fit n atoms in free bytes, None), or (None, why)."""
    from .. import engine as E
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


def low_rank(T, D, rank, spacing=None):
    """T, D [nodes, F] -> coefficients of T and D on the top ``rank`` right singular vectors."""
    T, D = np.asarray(T, np.float64), np.asarray(D, np.float64)
    basis = T if spacing is None else np.concatenate([T, spacing * D], axis=0)
    V = np.linalg.svd(basis, full_matrices=False)[2][:rank].T
    return jnp.asarray(T @ V, jnp.float32), jnp.asarray(D @ V, jnp.float32), jnp.asarray(V.T, jnp.float32)


def _var_tag(var):
    """A variant and this GPU's architecture, for FFI target names."""
    return "_".join(f"{v:x}" if i == 4 else str(v) for i, v in enumerate(var)) + f"_{build.arch()}"


def _register_targets(prefix, targets):
    for name, (lib, sym) in targets.items():
        jax.ffi.register_ffi_target(f"{prefix}_{name}", jax.ffi.pycapsule(getattr(lib, sym)), platform="CUDA")


def ffi_prefix(var, precision=None):
    """The FFI target names' prefix of a variant's kernels as built for this GPU, registered once."""
    prec = cuda_precision(precision)
    t = build.tiles(var) if prec == "strict" else build.fast_tiles(var)
    ptag = "" if prec == "strict" else f"_{prec}"
    prefix = (f"so3lr_flash_cuda_{_var_tag(var)}{ptag}_"
              + "_".join(str(int(v)) for tile in t.values() for v in tile[:4]))
    _register(prefix, var, prec)
    return prefix


def layer0_prefix(var, elements):
    """The FFI target names' prefix of layer 0's table kernels (``layer0.py``) for ``elements``."""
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
def _register(prefix, var, prec):
    libs = load_kernels(var, prec)
    _register_targets(prefix, {
        "grid": (libs["geom"], "BuildGridFast"),
        "ell": (libs["geom"], "EllSort"),
        "prep": (libs["geom"], "PairPrepV2"),
        "qk_pack_f16": (libs["geom"], "FusedQKNormPackF16"),
        "qk_pack_f32": (libs["geom"], "FusedQKNormPackF32"),
        "qk_bwd": (libs["geom"], "FusedQKNormBwd"),
        "post_fwd_fp16": (libs["post"], "FusedPostFwdFP16"),
        "post_bwd_fp16": (libs["post"], "FusedPostBwdFP16"),
        "post_fwd_fp16x3": (libs["post"], "FusedPostFwdFP16X3"),
        "post_bwd_fp16x3": (libs["post"], "FusedPostBwdFP16X3"),
        "proj_fwd_tf32_f16": (libs["post"], "FusedProjectFwdTF32_F16"),
        "proj_fwd_tf32x3_f16": (libs["post"], "FusedProjectFwdTF32X3_F16"),
        "proj_bwd_tf32": (libs["post"], "FusedProjectBwdTF32"),
        "proj_bwd_tf32x3": (libs["post"], "FusedProjectBwdTF32X3"),
        "fwd": (libs["fwd"], "AttPair"),
        "msg": (libs["fwd"], "AttMsg"),
        "bwd": (libs["bwd"], "BwdPair7"),
        "gather": (libs["bwd"], "BwdGather"),
        "lr": (libs["lr"], "LongRange"),
        "lr_fast": (libs["lr"], "LongRangeFast3"),
        "pme_spread": (libs["lr"], "PmeSpread"),
        "pme_gather": (libs["lr"], "PmeGather"),
    })


class CudaKernels:
    """The engine's CUDA methods: BuildGridFast + EllSort + PairPrepV2, SrPair, Layer-0 hybrid,
    Arch B v3/v4 attention, and LongRangeFast3 (with exact fallbacks for small boxes / chunked / multi-GPU)."""

    def __init__(self, eng, chunk=None, free=None, precision=None):
        self.eng = eng
        self.precision = cuda_precision(precision)
        self._chunk, self._free = chunk, free
        self._budget = None if free is None else plan(eng, free, self.precision)[0]
        self.variant = variant(eng)
        NH = self.variant[1]
        self.rank = self.variant[5] if self.precision == "strict" else 32
        self.is_fp16 = (self.precision != "strict")
        self.copies = bwd_copies(self.variant, self.precision)
        self.prefix = ffi_prefix(self.variant, self.precision)
        # Matmul precision for per-atom MLPs:
        #   TF32_TF32_F32_X3 on 1 GPU ("highest" inside multi-GPU shard_map, where JAX/XLA
        #   degrades TF32_TF32_F32_X3 to 10-bit TF32).
        hi_str = "TF32_TF32_F32_X3" if eng.P == 1 else "highest"
        hi_prec = lax.DotAlgorithmPreset.TF32_TF32_F32_X3 if eng.P == 1 else lax.Precision.HIGHEST
        self._post_prec = hi_str
        self._heads_prec = hi_str
        self._proj_prec = hi_prec

        self.l0_prefix = None
        if eng._l0 is not None:
            l0 = eng._l0
            self.l0_tab = l0.tab.reshape(-1, l0.nodes, l0.tab.shape[1])[:, ::TABLE_SUB].reshape(-1, l0.tab.shape[1])
            self.l0_nodes = -(-l0.nodes // TABLE_SUB)
            try:
                self.l0_prefix = layer0_prefix(self.variant, l0.TP)
            except (BuildError, OSError) as e:
                logger.warning("Flash: layer 0's CUDA kernels not built (%s); Pallas ones", str(e).splitlines()[0][:160])

        self.layers = []
        self._W_qkv = []
        for li in range(eng.statics["num_layers"]):
            p = eng.params[f"layers_{li}"]["attention_block"]
            sf = lambda name, k: p[f"{name}_layer_{k}"]
            W = [sf("spherical_filter1", 1)["kernel"], sf("spherical_filter1", 1)["bias"],
                 sf("spherical_filter1", 2)["kernel"], sf("spherical_filter1", 2)["bias"],
                 sf("spherical_filter2", 1)["kernel"], sf("spherical_filter2", 1)["bias"],
                 sf("spherical_filter2", 2)["kernel"], sf("spherical_filter2", 2)["bias"]]
            t = [x[::TABLE_SUB] for x in eng.tables[li]]
            joint = None if NH == 4 else float(eng.scal[1]) * TABLE_SUB
            u1v, u1d, v1 = low_rank(t[0], t[1], self.rank, joint)
            u2v, u2d, v2 = low_rank(t[2], t[3], self.rank, joint)
            self.layers.append(dict(W=W, tabs=[u1v, u1d, u2v, u2d], V=[v1, v2]))
            self._W_qkv.append(jnp.concatenate([p["Wq1"], p["Wk1"], p["Wv1"], p["Wq2"], p["Wk2"]], axis=1))

        self.scal = eng.scal.at[1].multiply(TABLE_SUB).at[2].divide(TABLE_SUB)
        self.pair_tables = (eng.phi_v[::PAIR_SUB], eng.phi_d[::PAIR_SUB], eng.c6lr_v[::PAIR_SUB], eng.c6lr_d[::PAIR_SUB])
        self._orig_build = eng.build
        self._orig_project = eng._project
        self._orig_post = eng._post
        self._orig_heads = eng._heads
        self._orig_head_local = eng._head_local
        self._orig_head_backward = eng._head_backward
        self._calls = {}
        self._pp = None
        self._pord = None
        self._post_vjp, self._proj, self._heads_vjp = {}, {}, None
        # Fused Tensor-Core _post (F=128, warp-independent FP16x3 = 22-bit) & _project (NH=4, TF32x3)
        st = eng.statics
        is_f32 = (st["dtype"] == jnp.float32)
        self._post_x3 = True
        max_optin = build.smem()[0]
        self._use_fused_proj = (
            is_f32 and self.is_fp16 and (eng.nh in (4, 8))
            and (max_optin >= 64000)
            and os.environ.get("SO3LR_CUDA_FUSED_PROJ", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        can_p128 = (eng.F == 128 and eng.nh == 4 and eng.M == 24 and max_optin >= 220000)
        self._fused_post_kind = None
        if (is_f32 and can_p128
                and os.environ.get("SO3LR_CUDA_FUSED_POST", "1").strip().lower() not in ("0", "false", "no", "off")):
            self._fused_post_kind = 128
        self._post_args = []
        if self._fused_post_kind is not None:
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
                w6 = np.stack([W1.T, W2.T, Wxs.T, W1, W2, Wxs], axis=0)
                w6_hi = w6.astype(np.float16)
                w6_lo = ((w6 - w6_hi.astype(np.float64)) * 2048.0).astype(np.float16)
                w6_lo_p = (w6_lo.reshape(6, 8, 2, 8, 8, 2, 4, 2)
                           .transpose(0, 4, 1, 3, 6, 2, 5, 7)
                           .reshape(6, 128, 128))
                W_hi = jnp.asarray(w6_hi[:3], jnp.float16)
                W_lo = jnp.asarray(w6_lo_p, jnp.float16)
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
        # Pre-fuse the 4 first-layer head GEMMs (energy, charge, a0, c6) for non-legacy models
        self._fused_heads = None
        if not eng.statics["legacy"]:
            p = eng.params
            ep = p["observables_0"]
            pc = ep["electrostatic_energy"]["partial_charges"]
            h_layers = [
                ep["energy_dense_regression"],
                pc["charge_dense_regression_vec"],
                p["observables_2"]["hirshfeld_ratios_dense_regression"],
                p["observables_3"]["c6_ratios_dense_regression"],
            ]
            if all("kernel" in l and "bias" in l and l["bias"] is not None for l in h_layers):
                ws = [l["kernel"] for l in h_layers]
                bs = [l["bias"] for l in h_layers]
                splits = np.cumsum([w.shape[1] for w in ws[:-1]]).tolist()
                self._fused_heads = (jnp.concatenate(ws, axis=1), jnp.concatenate(bs, axis=0), tuple(splits))

    def wire(self):
        """Wire the engine's methods onto these CUDA kernels."""
        eng = self.eng
        eng.build = self.build
        eng._long_range = self.long_range
        eng._project = self.project
        eng._post = self.post
        eng._heads = self.heads
        eng._head_backward = self.head_backward
        if eng.statics["dtype"] == jnp.float32:
            eng._pme_spread = self.pme_spread
            eng._pme_gather = self.pme_gather
        kept = dict(_layer_forward=self.layer_forward, _layer_backward=self.layer_backward,
                    _head_local=self.head_local)
        chunked = dict(_attend=self.attend, _attention_backward_pass=self.attention_backward_pass)
        on, off = (kept, chunked) if self.chunk is None else (chunked, kept)
        for name in off:
            eng.__dict__.pop(name, None)
        for name, fn in on.items():
            setattr(eng, name, fn)

    def replan(self):
        """After the neighbour rows widen, replan memory budget."""
        self._pp = None
        self._pord = None
        if self._chunk is not None:
            return
        budget, why = plan(self.eng, self._free, self.precision)
        if why:
            logger.warning("Flash: the neighbour rows widened (%d): %s; CUDA kernels in the smallest chunks",
                           self.eng.K, why)
            budget = MIN_CHUNK
        elif budget is None:
            return
        was_kept = self._budget is None
        self._budget = budget
        if was_kept:
            self.wire()
            logger.info("Flash: the neighbour rows widened (%d): CUDA kernels in chunks of %d rows (~%.0f KiB/atom)",
                        self.eng.K, self.chunk, self.kib)

    @property
    def kib(self):
        eng = self.eng
        return (kib_per_atom(eng, self.precision) if self.chunk is None
                else chunked_kib_per_atom(eng) + chunk_kib_per_row(eng, self.precision) * self.chunk / eng.n)

    @property
    def chunk(self):
        if self._chunk is None and self._budget is None:
            return None
        nl = self.eng.nl
        rows = self._chunk or self._budget // (chunk_kib_per_row(self.eng, self.precision) * 1024)
        rows = max(1, min(int(rows), nl))
        return -(-nl // -(-nl // rows))

    def _sized(self, rows=None):
        """The FFI calls with fixed output shapes and attributes for ranges of ``rows`` rows."""
        eng = self.eng
        n, K = eng.n, eng.K
        nl = eng.nl if rows is None else rows
        KS = eng.ks
        if (K, nl, KS) not in self._calls:
            F, NH, M = eng.F, eng.nh, eng.M
            f32, f16, i32, S = jnp.float32, jnp.float16, jnp.int32, jax.ShapeDtypeStruct
            dt_w = f16 if self.is_fp16 else f32
            dt_sc = f16 if self.is_fp16 else f32
            pmax, slots = min(n * K // 2, nl * K), nl * K
            GFVS = ((M + 6 + 31) // 32) * 32
            NSCP = 8 * NH
            al = lambda d: d if nl < n else None

            def call(name, out, aliases=None, **attrs):
                return functools.partial(jax.ffi.ffi_call(f"{self.prefix}_{name}", out, input_output_aliases=aliases),
                                         **{k: np.int64(v) for k, v in attrs.items()})

            scores = S((pmax * 4 * NH,), f32)
            local = self.chunk is not None
            self._calls[K, nl, KS] = dict(
                pmax=pmax, tiles16=-(-pmax // 16),
                prep=call("prep", (S((pmax * 4,), i32), S((pmax * 8,), f32), S((slots,), i32),
                                   S((1 if local else n,), f32), S((1 if local else 6 * n,), f32) if local else S((6, n), f32)),
                          {14: 2}, zmax=eng.zmax, nk=eng.nk, P=pmax, NL=nl, KS=KS, do_sr=int(not local)),
                fwd=call("fwd", (scores, S((pmax * 2 * F,), dt_w)), P=pmax, keep_w=1),
                scores=call("fwd", (scores, S((1,), dt_w)), P=pmax, keep_w=0),
                # AttMsgV3 args: (v1, S_pair, PG, nbr, cnt, PIDX, row0, x_in, ev_in) -> (x_out, ev_out)
                msg=call("msg", (S((n, F), f32), S((n, M), f32)), al({7: 0, 8: 1}), NL=nl, KS=KS),
                # BwdPair7 args -> (SC_pair[pmax * 8 * NH], GFV_pair[copies * pmax * GFVS])
                bwd=call("bwd", (S((pmax * NSCP,), dt_sc), S((self.copies * pmax * GFVS,), f32)), P=pmax),
                # BwdGather args: (qk1, qk2, gdx, Wst, SC_pair, GFV_pair, gev_in, f_in, nbr, cnt, PIDX, row0)
                gather=call("gather", tuple(S((nl if local else n, F), f32) for _ in range(5))
                            + (S((n, M), f32), S((6, n), f32)),
                            {6: 5, 7: 6} if local else al({6: 5, 7: 6}),
                            P=pmax, NL=nl, local=int(local), KS=KS),
                lr=call("lr", tuple(S((n,), f32) for _ in range(4)) + (S((6, n), f32),), al({18: 0, 19: 4})),
                lr_fast=call("lr_fast", tuple(S((n,), f32) for _ in range(4)) + (S((6, n), f32), S((14, n), f32)), al({18: 0, 19: 4})),
            )
        return self._calls[K, nl, KS]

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
        dt = jnp.float16 if self.is_fp16 else jnp.float32
        return (jnp.stack([q1, k1], axis=-1).astype(dt),
                v1.astype(dt),
                jnp.stack([q2, k2], axis=-1).astype(dt))

    def _proj_and_pack(self, li, xt):
        eng = self.eng
        n_a, NH, F = xt.shape[0], eng.nh, eng.F
        S = jax.ShapeDtypeStruct
        dt = jnp.float16 if self.is_fp16 else jnp.float32
        if self._use_fused_proj:
            tgt = f"{self.prefix}_{'proj_fwd_tf32x3_f16' if self._post_x3 else 'proj_fwd_tf32_f16'}"
            qk1, v1, qk2, inv_rms = jax.ffi.ffi_call(
                tgt, (S((n_a, F, 2), dt), S((n_a, F), dt), S((n_a, F, 2), dt), S((n_a, NH, 4), jnp.float32)))(
                xt, self._W_qkv[li], nh=np.int64(NH), do_norm=np.int64(int(eng.statics["qk_norm"])))
            return (qk1, v1, qk2), ((qk1, qk2), inv_rms, True)
        y = jnp.einsum("hki,nhi->nhk", self._W_qkv[li], xt.reshape(n_a, NH, 32), precision=self._proj_prec)
        fn_name = f"{self.prefix}_{'qk_pack_f16' if self.is_fp16 else 'qk_pack_f32'}"
        qk1, v1, qk2, inv_rms = jax.ffi.ffi_call(
            fn_name, (S((n_a, F, 2), dt), S((n_a, F), dt), S((n_a, F, 2), dt), S((n_a, NH, 4), jnp.float32)))(
            y, nh=np.int64(NH), do_norm=np.int64(int(eng.statics["qk_norm"])))
        return (qk1, v1, qk2), (y, inv_rms, False)

    def _proj_bwd(self, li, saved, g):
        eng = self.eng
        first, inv_rms, fused = saved
        n_a, NH, F = g[0].shape[0], eng.nh, eng.F
        if fused:
            qk1, qk2 = first
            tgt = f"{self.prefix}_{'proj_bwd_tf32x3' if self._post_x3 else 'proj_bwd_tf32'}"
            return jax.ffi.ffi_call(tgt, jax.ShapeDtypeStruct((n_a, F), jnp.float32))(
                qk1, qk2, inv_rms, *g, self._W_qkv[li], nh=np.int64(NH), do_norm=np.int64(int(eng.statics["qk_norm"])))
        gy = jax.ffi.ffi_call(f"{self.prefix}_qk_bwd", jax.ShapeDtypeStruct((n_a, NH, 160), jnp.float32))(
            first, inv_rms, *g, nh=np.int64(NH), do_norm=np.int64(int(eng.statics["qk_norm"])))
        gx = jnp.einsum("hki,nhk->nhi", self._W_qkv[li], gy, precision=self._proj_prec)
        return gx.reshape(n_a, F)

    # ---- once per force call: CUDA grid + EllSort + PairPrepV2 ---------------------------
    def build(self, pos3):
        eng = self.eng
        pos3 = _f64(pos3)
        px, py, pz = pos3
        box_d = eng._box(px)
        n, K, nl, KS = eng.n, eng.K, eng.nl, eng.ks
        NX, NY, NZ = eng.nc
        ncells = NX * NY * NZ
        i32, f64, S = jnp.int32, jnp.float64, jax.ShapeDtypeStruct

        if K <= 512:
            if ncells <= 65536:
                nblks = (ncells + 255) // 256
                order, cell_start, cell_of, px_o, py_o, pz_o, _ = jax.ffi.ffi_call(
                    f"{self.prefix}_grid",
                    (S((n,), i32), S((ncells + 1,), i32), S((n,), i32),
                     S((n,), f64), S((n,), f64), S((n,), f64), S((2 * ncells + nblks,), i32)))(
                    px, py, pz, box_d, NX=np.int64(NX), NY=np.int64(NY), NZ=np.int64(NZ))
            else:
                order, cell_start, cell_of = eng.build_grid(pos3)
                def _wo(x, L):
                    xo = x[order]
                    w = xo - L * jnp.floor(xo / L)
                    return jnp.where(w >= L, w - L, w)
                px_o, py_o, pz_o = _wo(px, box_d[0]), _wo(py, box_d[1]), _wo(pz, box_d[2])
            r0 = _row_arg(eng._r0, eng._r0)
            ns, cnt, lo, hi = jax.ffi.ffi_call(
                f"{self.prefix}_ell", (S((n, K), i32), S((n,), i32), S((nl,), i32), S((nl,), i32)))(
                px, py, pz, px_o, py_o, pz_o, box_d, order, cell_start, cell_of, r0,
                rc2=float(eng.rc ** 2), NX=np.int64(NX), NY=np.int64(NY), NZ=np.int64(NZ),
                K=np.int64(K), NL=np.int64(nl), KS=np.int64(KS))
            if self.chunk is not None:
                self._pp = None
                self._pord = None if eng.staged else (px_o, py_o, pz_o)
                return order, cell_start, cell_of, ns, cnt
            c = self._sized(nl)
            cm = jnp.minimum(jax.lax.dynamic_slice_in_dim(cnt, eng._r0, nl), K)
            off = jnp.concatenate([jnp.zeros((1,), i32), jnp.cumsum(cm - (hi - lo)).astype(i32)])
            tile_atom = jnp.clip(jnp.searchsorted(off, 16 * jnp.arange(c["tiles16"], dtype=i32), side="right") - 1,
                                 0, nl - 1).astype(i32)
            PI, PG, PIDX, e_sr, fw_sr = c["prep"](
                *pos3, box_d, ns, cnt, eng.z, off, lo, hi, tile_atom, r0, eng.rmin,
                self.scal, jnp.zeros((nl * K,), i32), eng.rep_a, eng.rep_b, eng.sr_scal)
            self._pp = (PI, PG, PIDX, off)
            self._pord = None if eng.staged else (px_o, py_o, pz_o)
            return (order, cell_start, cell_of, ns, cnt) + self._pp + (e_sr, fw_sr)

        # Fallback for K > 512
        self._pord = None
        order, cell_start, cell_of, nbr, cnt = self._orig_build(pos3)
        cm = jnp.minimum(cnt, K)
        ns = jnp.sort(jnp.where(jnp.arange(K)[None, :] < cm[:, None], nbr, I32MAX), axis=1)
        if self.chunk is not None:
            self._pp = None
            return order, cell_start, cell_of, ns, cnt
        rec = self._records(pos3, ns, cnt, _row_arg(eng._r0, eng._r0), eng.nl, with_sr=True)
        self._pp = rec[:4]
        return (order, cell_start, cell_of, ns, cnt) + rec

    def _records(self, pos3, ns, cnt, row0, nl, with_sr=False):
        eng, c = self.eng, self._sized(nl)
        C = (2 * eng.ks + 1) ** 3
        r0 = row0[0]
        rows = jax.lax.dynamic_slice_in_dim(ns, r0, nl)
        cm = jnp.minimum(jax.lax.dynamic_slice_in_dim(cnt, r0, nl), ns.shape[1])
        lo = jnp.sum(rows < r0 * C, axis=1).astype(jnp.int32)
        hi = jnp.sum(rows < ((r0 + jnp.arange(nl, dtype=jnp.int32)) * C + (C - 1) // 2)[:, None],
                     axis=1).astype(jnp.int32)
        off = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(cm - (hi - lo)).astype(jnp.int32)])
        tile_atom = jnp.clip(jnp.searchsorted(off, 16 * jnp.arange(c["tiles16"], dtype=jnp.int32), side="right") - 1,
                             0, nl - 1).astype(jnp.int32)
        PI, PG, PIDX, e_sr, fw_sr = c["prep"](
            *pos3, eng._box(pos3[0]), ns, cnt, eng.z, off, lo, hi, tile_atom, row0, eng.rmin,
            self.scal, jnp.zeros((nl * ns.shape[1],), jnp.int32), eng.rep_a, eng.rep_b, eng.sr_scal)
        return (PI, PG, PIDX, off, e_sr, fw_sr) if with_sr else (PI, PG, PIDX, off)

    def _pairs(self, c, li, pk, ev, rec, keep_w=True):
        L = self.layers[li]
        qk1, _, qk2 = pk
        return c["fwd" if keep_w else "scores"](qk1, qk2, ev, rec[0], rec[1], rec[3], *L["tabs"], *L["W"],
                                                *L["V"], self.eng.cdeg, self.scal)

    def _pair_backward(self, c, li, pk, ev, gdx_q, gdev, rec, S_pair):
        L, W = self.layers[li], self.layers[li]["W"]
        qk1, v1, qk2 = pk
        return c["bwd"](qk1, v1, qk2, ev, gdx_q, gdev, rec[0], rec[1], rec[3], *L["tabs"], *W[:3], *W[4:7], *L["V"],
                        self.eng.cdeg, self.scal, self.eng.par, S_pair)

    def use(self, nb):
        self._pp = tuple(nb[5:9]) if len(nb) > 5 else None
        self._pord = None

    def _fused_post_fwd(self, li, x1, ev1):
        eng = self.eng
        st = eng.statics
        n_a = x1.shape[0]
        S = jax.ShapeDtypeStruct
        outs = (S((n_a, eng.F), jnp.float32), S((n_a, eng.M), jnp.float32))
        mode = "fp16x3" if self._post_x3 else "fp16"
        return jax.ffi.ffi_call(f"{self.prefix}_post_fwd_{mode}", outs)(
            x1, ev1, *self._post_args[li],
            ln1=np.int64(int(st["ln1"])), ln2=np.int64(int(st["ln2"])),
            rms_norm=np.int64(int(st["rms_norm"])))

    def _fused_post_bwd(self, li, x1, ev1, gx, gev):
        eng = self.eng
        st = eng.statics
        n_a = x1.shape[0]
        S = jax.ShapeDtypeStruct
        outs = (S((n_a, eng.F), jnp.float32), S((n_a, eng.M), jnp.float32))
        mode = "fp16x3" if self._post_x3 else "fp16"
        return jax.ffi.ffi_call(f"{self.prefix}_post_bwd_{mode}", outs)(
            x1, ev1, gx, gev, *self._post_args[li],
            ln1=np.int64(int(st["ln1"])), ln2=np.int64(int(st["ln2"])),
            rms_norm=np.int64(int(st["rms_norm"])))

    # ---- layers, every layer's per-pair data kept ----------------------------------------
    def layer_forward(self, li, x, ev, pos3, nbr, cnt):
        eng, c = self.eng, self._sized()
        pos3 = _f64(pos3)
        if li == 0 and eng._l0 is not None:
            x1, ev1 = eng._l0.forward(pos3, nbr, cnt)
            Wst = S = jnp.zeros((0,), jnp.float32)
        else:
            xt = eng._x_in(li, x, eng.elem)
            pk, psaved = self._proj_and_pack(li, xt)
            S, Wst = self._pairs(c, li, pk, ev, self._pp)
            x1, ev1 = c["msg"](pk[1], S, self._pp[1], nbr, cnt, self._pp[2], _row_arg(eng._r0, eng._r0), xt, ev)
            self._proj[li] = (pk, psaved)
        if self._fused_post_kind is not None:
            x2l, ev2l = self._fused_post_fwd(li, eng._mine(x1), eng._mine(ev1))
            self._post_vjp[li] = None
        else:
            (x2l, ev2l), post_vjp = jax.vjp(lambda a, b: eng._post(li, a, b), eng._mine(x1), eng._mine(ev1))
            self._post_vjp[li] = post_vjp
        x2, ev2 = eng._gather_rows(x2l, ev2l) if li < eng.statics["num_layers"] - 1 else (x2l, ev2l)
        return (x2, ev2, x1, ev1, Wst, S)

    def forget(self, li):
        self._proj.pop(li, None)
        self._post_vjp.pop(li, None)

    def post_backward(self, li, kept, g_x, g_ev, fresh=False):
        eng = self.eng
        x1, ev1 = kept[0], kept[1]
        if self._fused_post_kind is not None:
            self._post_vjp.pop(li, None)
            gdxl, gdevl = self._fused_post_bwd(
                li, eng._mine(x1), eng._mine(ev1),
                eng._mine(g_x).astype(x1.dtype), eng._mine(g_ev).astype(ev1.dtype))
            return eng._gather_rows(gdxl, gdevl)
        vjp = None if fresh else self._post_vjp.pop(li, None)
        if vjp is None:
            _, vjp = jax.vjp(lambda a, b: eng._post(li, a, b), eng._mine(x1), eng._mine(ev1))
        gdxl, gdevl = vjp((eng._mine(g_x).astype(x1.dtype), eng._mine(g_ev).astype(ev1.dtype)))
        return eng._gather_rows(gdxl, gdevl)

    def attention_backward(self, li, x_l, ev_l, Wst, Sp, gdx, gdev, f3, pos3, nbr, cnt, fresh=False):
        eng, c = self.eng, self._sized()
        if li == 0 and eng._l0 is not None:
            return gdx, gdev, eng._l0.backward(gdx, gdev, f3, pos3, nbr, cnt)
        cached = None if fresh else self._proj.pop(li, None)
        if cached is not None:
            pk, psaved = cached
        else:
            xt = eng._x_in(li, x_l, eng.elem)
            pk, psaved = self._proj_and_pack(li, xt)
        gdx_q = gdx.astype(jnp.float16) if self.is_fp16 else gdx
        SC, GFV = self._pair_backward(c, li, pk, ev_l, gdx_q, gdev, self._pp, Sp)
        qk1, _, qk2 = pk
        *g, gev, f = c["gather"](qk1, qk2, gdx_q, Wst, SC, GFV, gdev, jnp.stack(f3).astype(jnp.float32),
                                 nbr, cnt, self._pp[2], _row_arg(eng._r0, eng._r0))
        f = tuple(f)
        if li == 0:
            return gdx, gev, f
        gx = self._proj_bwd(li, psaved, g)
        return gdx + gx, gev, f

    def layer_backward(self, li, x_l, ev_l, kept, g_x, g_ev, f3, pos3, nbr, cnt):
        eng = self.eng
        gdx, gdev = self.post_backward(li, kept, g_x, g_ev)
        x_l, ev_l, gdx, gdev = jax.lax.optimization_barrier((x_l, ev_l, gdx, gdev))
        g_xin, gev, f3 = self.attention_backward(li, x_l, ev_l, kept[2], kept[3], gdx, gdev, f3, pos3, nbr, cnt)
        return eng._g_x_below(li, g_xin), gev, f3

    # ---- in chunks: the engine's attention, a chunk of rows at a time ---------------------
    def attend(self, li, x_l, ev_l, pos3, nbr, cnt):
        eng, nc = self.eng, self.chunk
        if li == 0 and eng._l0 is not None:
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
        return eng._tile_loop(chunk, (eng._x_in(li, x_l, eng.elem), ev_l + 0.0), nc)

    def attention_backward_pass(self, li, pi, x_l, ev, pos3, nbr, cnt, gdx, gdev, carry):
        eng, nc = self.eng, self.chunk
        if li == 0 and eng._l0 is not None:
            return eng._l0.backward_carry(gdx, gdev, carry, pos3, nbr, cnt)
        c = self._sized(nc)
        pos3 = _f64(pos3)
        inplace = eng._inplace(li)
        proj = eng._projections(li, carry[0] if inplace else x_l, range(5))
        pk = self._pack_proj(proj)
        qk1, _, qk2 = pk
        gdx_q = gdx.astype(jnp.float16) if self.is_fp16 else gdx

        def chunk(start, first_new, carry):
            g_xin, g_ev, f = carry
            row = _row_arg(start, first_new)
            rec = self._records(pos3, nbr, cnt, row, nc)
            S, Wst = self._pairs(c, li, pk, ev, rec)
            SC, GFV = self._pair_backward(c, li, pk, ev, gdx_q, gdev, rec, S)
            *g, g_ev, f = c["gather"](qk1, qk2, gdx_q, Wst, SC, GFV, g_ev, f, nbr, cnt, rec[2], row)
            if li > 0:
                rows = jax.lax.dynamic_slice_in_dim(g_xin if inplace else x_l, start, nc)
                xt = eng._x_in(li, rows, jax.lax.dynamic_slice_in_dim(eng.elem, start, nc))
                _, vjp = jax.vjp(lambda xx: tuple(eng._project(li, xx)), xt)
                (gx,) = vjp(tuple(g))
                old = jax.lax.dynamic_slice_in_dim(g_xin, start, nc)
                new = (jax.lax.dynamic_slice_in_dim(gdx, start, nc) if inplace else old) + gx
                g_xin = jax.lax.dynamic_update_slice_in_dim(
                    g_xin, jnp.where(eng._rows_mask(start, first_new, nc), new, old), start, 0)
            return g_xin, g_ev, f
        g_xin, g_ev, f = eng._tile_loop(chunk, (carry[0], carry[1], jnp.stack(carry[2:])), nc)
        return (g_xin, g_ev, *f)

    # ---- the staged programs --------------------------------------------------------------
    def stage_fns(self, li):
        eng = self.eng
        if self.chunk is not None:
            return None

        def post(x_l, ev_l, kept, g_x, g_ev, R, nb):
            self.use(nb)
            return self.post_backward(li, kept, g_x, g_ev, fresh=True)

        def att(x_l, ev_l, gdx, gdev, carry, extra, R, nb):
            self.use(nb)
            if x_l is None and eng._inplace(li):
                x_l = carry[0]
            g_xin, gev, f3 = self.attention_backward(li, x_l, ev_l, extra[0], extra[1], gdx, gdev, carry[2:],
                                                     eng._pos3(R), nb[3], nb[4], fresh=True)
            return (g_xin, gev) + tuple(f3)
        return post, att

    # ---- short-range repulsion (fused in PairPrepV2) + heads ------------------------------
    def head_local(self, x, pos3, nb):
        if len(nb) < 11:
            return self._orig_head_local(x, pos3, nb)
        eng = self.eng
        e_sr, fw_sr = nb[9], nb[10]
        e_loc, raw_q, a0, c6 = eng._heads(eng._mine(x), eng._mine(eng.z))
        raw_q, a0, c6 = eng._gather_rows(raw_q, a0, c6)
        return eng._add_mine(e_sr, e_loc), raw_q, a0, c6, tuple(fw_sr)

    def heads(self, x, z):
        def _h(xx):
            if self._fused_heads is not None:
                from .. import blocks as B
                W1, b1, splits = self._fused_heads
                p = self.eng.params
                ep = p["observables_0"]
                pc = ep["electrostatic_energy"]["partial_charges"]
                with jax.default_matmul_precision(self._heads_prec):
                    h_all = jax.nn.silu(xx @ W1 + b1)
                    he, hq, ha, hc = jnp.split(h_all, splits, axis=-1)
                    ae = B.linear(ep["energy_dense_final"], he)
                    e_loc = (ae * ep["atomic_scales"][z] + ep["energy_offset"][z])[:, self.eng.statics["head_index"]]
                    raw_q = B.linear(pc["charge_dense_final_vec"], hq).squeeze(-1) + pc["Embed_0"]["embedding"][z].squeeze(-1)
                    a0 = jnp.abs(B.linear(p["observables_2"]["hirshfeld_ratios_dense_final"], ha).squeeze(-1)
                                 + p["observables_2"]["Embed_0"]["embedding"][z].squeeze(-1))
                    c6 = jnp.abs(B.linear(p["observables_3"]["c6_ratios_dense_final"], hc).squeeze(-1)
                                 + p["observables_3"]["Embed_0"]["embedding"][z].squeeze(-1))
                    return e_loc, raw_q, a0, c6
            with jax.default_matmul_precision(self._heads_prec):
                return self._orig_heads(xx, z)
        if x.shape[0] != self.eng.n:
            return _h(x)
        out, vjp = jax.vjp(_h, x)
        self._heads_vjp = (x, vjp)
        return out

    def head_backward(self, x, g_raw, ga0, gc6, w_e=None):
        cached, self._heads_vjp = self._heads_vjp, None
        if cached is None or cached[0] is not x:
            with jax.default_matmul_precision(self._heads_prec):
                return self._orig_head_backward(x, g_raw, ga0, gc6, w_e)
        e_l = jnp.ones_like(g_raw) if w_e is None else w_e
        if not self.eng.disp:
            ga0, gc6 = jnp.zeros_like(ga0), jnp.zeros_like(gc6)
        return cached[1]((e_l.astype(g_raw.dtype), g_raw, ga0.astype(g_raw.dtype), gc6.astype(g_raw.dtype)))[0]

    # ---- the long range (LongRangeFast3 + exact fallback) ---------------------------------
    def _lr_flags(self):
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
        lrs = eng.lrs.at[1].multiply(PAIR_SUB).at[2].divide(PAIR_SUB)
        use_fast = (not eng.images) and (eng.nl == eng.n)
        if use_fast:
            if pord_cached is not None:
                pord = pord_cached
            else:
                def _wo(x, L):
                    xo = x[order]
                    w = xo - L * jnp.floor(xo / L)
                    return jnp.where(w >= L, w - L, w)
                pord = tuple(_wo(x, box_d[k]) for k, x in enumerate(pos3))
            fn = c["lr_fast"]
        else:
            pord = tuple(x[order] for x in pos3)
            fn = c["lr"]
        res = fn(
            *pord, box_d, eng.z[order], order, cell_start, cell_of,
            q.astype(jnp.float32)[order], a0[order], c6[order], eng.alphas, eng.c6tab, phi_v, phi_d, lrs,
            c6lr_v, c6lr_d, e_atom, jnp.stack(f3), eng._row_arg(),
            NX=np.int64(eng.nc[0]), NY=np.int64(eng.nc[1]), NZ=np.int64(eng.nc[2]), KC=np.int64(eng.kc),
            flags=np.int64(self._lr_flags()), NL=np.int64(eng.nl))
        e, gq, ga0, gc6, f = res[:5]
        return e, gq, ga0, gc6, tuple(f), jnp.zeros((), jnp.int32)

    def pme_spread(self, pos3, w, L, shape):
        n0, n1, n2 = (int(v) for v in shape)
        box = jnp.stack([jnp.asarray(L[k], jnp.float64) for k in range(3)])
        return jax.ffi.ffi_call(
            f"{self.prefix}_pme_spread", jax.ShapeDtypeStruct((n0 * n1 * n2,), jnp.float32))(
            *_f64(pos3), w.astype(jnp.float32), box, n0=np.int64(n0), n1=np.int64(n1), n2=np.int64(n2))

    def pme_gather(self, at, pot, L, shape, inv_v):
        n0, n1, n2 = (int(v) for v in shape)
        m = at[0].shape[0]
        box = jnp.stack([jnp.asarray(L[k], jnp.float64) for k in range(3)])
        S = jax.ShapeDtypeStruct
        return jax.ffi.ffi_call(
            f"{self.prefix}_pme_gather", (S((m,), jnp.float32),) * 4)(
            *_f64(at), pot.astype(jnp.float32), box, jnp.asarray(inv_v, jnp.float32).reshape(1),
            n0=np.int64(n0), n1=np.int64(n1), n2=np.int64(n2))


def attach(eng, strict=False, chunk=None, precision=None):
    """Attach the CUDA kernels onto ``eng``."""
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
    except (BuildError, OSError) as e:
        if strict:
            raise
        logger.warning("Flash: CUDA kernels not built (%s); Pallas kernels", str(e).splitlines()[0][:160])
        return None
    ck.wire()
    eng.cuda_kernels = ck
    logger.info("Flash: CUDA kernels (%s; %s; ~%.0f KiB/atom)",
                prec, f"chunks of {ck.chunk} rows" if ck.chunk else "per-pair data kept", ck.kib)
    return ck
