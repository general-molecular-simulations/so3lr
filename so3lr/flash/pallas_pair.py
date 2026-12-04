"""Portable Pair-Tiled Pallas-Triton attention & Newton long-range kernels (NVIDIA + AMD ROCm).

Eliminates the 2x pair duplication and small-tile GEMM overhead of atom-centric Pallas kernels:
  1. ``prep_pairs`` builds unordered pairs (a < b), precomputed geometry, and directed-edge
     ``pidx`` indices once per step.
  2. ``att_pair_fwd`` + ``att_msg`` compute each unordered pair once in BP=64 tiles (4x larger
     Tensor/Matrix Core tiles, zero masked tail waste, TABLE_SUB=8 L2-resident tables) and save
     unscaled scores ``S_pair`` and filter weights ``Wst1, Wst2`` for backward.
  3. ``att_bwd_pair_heads`` + ``att_bwd_pair_degs`` + ``att_bwd_gather`` reuse saved ``S_pair``
     and ``Wst`` (zero forward filter recompute, zero ``gq/gk/gv`` atomic contention).
  4. ``lr_newton`` computes each long-range pair once (k > wi) in cell order with ``PAIR_SUB=8``.

100% portable across NVIDIA CUDA and AMD ROCm GPUs: uses ``E._warps``, ``E._rem``, ``E._div``,
``E._each_atom``, ``E.is_rocm()``, and ``plgpu.atomic_add``.
Controlled by ``kernel_precision`` or environment variables:
  - ``SO3LR_PALLAS_PRECISION`` / ``SO3LR_FLASH_PRECISION``: ``fast`` (default: FP16 Matrix/Tensor
    Cores on both AMD ROCm and NVIDIA, with TF32x3 per-atom MLPs) or ``strict`` (TF32x3 on NVIDIA /
    FP32 on ROCm everywhere).
  - ``SO3LR_PALLAS_PAIR``: ``auto`` (default), ``1`` (force), or ``0`` (disable).
"""
from __future__ import annotations

import os
from functools import partial

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from so3lr.flash import engine as E

TABLE_SUB = 8
PAIR_SUB = 8


def pallas_precision(precision=None):
    """'fast' (default: portable FP16 Tensor/Matrix Cores on NVIDIA + AMD) or 'strict'."""
    if precision is not None and precision != "auto":
        v = precision.strip().lower()
    else:
        v = (os.environ.get("SO3LR_PALLAS_PRECISION") or os.environ.get("SO3LR_FLASH_PRECISION") or "fast").strip().lower()
    return "fast" if v in ("fast", "fp16", "1") else "strict"


def _dot_mode(precision=None):
    return "fp16" if pallas_precision(precision) == "fast" else "tf32x3"


def _dot(a, b, mode="tf32x3"):
    if mode == "fp16":
        return jnp.dot(a.astype(jnp.float16), b.astype(jnp.float16), preferred_element_type=jnp.float32)
    prec = lax.DotAlgorithmPreset.TF32_TF32_F32_X3 if (mode == "tf32x3" and not E.is_rocm()) else lax.Precision.HIGHEST
    return jnp.dot(a, b, precision=prec, preferred_element_type=a.dtype)


def _hermite_d(f0, f1, d0, d1, u, spacing):
    u2 = u * u
    return ((6.0 * u2 - 6.0 * u) * (f0 - f1) / spacing
            + (3.0 * u2 - 4.0 * u + 1.0) * d0
            + (3.0 * u2 - 2.0 * u) * d1)


def _radial_d(tv, td, i0, u, spacing, co, emask):
    return _hermite_d(E._rows(tv, i0, co, emask, u.dtype), E._rows(tv, i0 + 1, co, emask, u.dtype),
                      E._rows(td, i0, co, emask, u.dtype), E._rows(td, i0 + 1, co, emask, u.dtype), u, spacing)


def ylm_vjp_fast(x, y, z, g, yc, MP):
    """3-reduction spherical-harmonic VJP (replaces 24 cross-lane reductions in _ylm_vjp)."""
    k = E._consts(x.dtype)
    q5 = 5.0 * z * z - 1.0
    q7 = 7.0 * z * z - 1.0
    c3 = 7.0 * z * z * z - 3.0 * z
    dc3 = 21.0 * z * z - 3.0
    x2, y2, z2 = x * x, y * y, z * z
    z0 = jnp.zeros_like(x)
    dx_list = [
        z0, z0, z0 + k["c1"],
        k["a2"] * y, z0, z0, k["a2"] * z, 2.0 * k["c2"] * x,
        6.0 * k["d0"] * x * y, k["d1"] * y * z, z0, z0, k["d2"] * q5, 2.0 * k["d5"] * x * z,
        k["d0"] * (3.0 * x2 - 3.0 * y2),
        k["e0"] * (3.0 * x2 * y - y2 * y), 6.0 * k["e1"] * x * y * z, k["e2"] * y * q7, z0, z0,
        k["e3"] * c3, 2.0 * k["e6"] * x * q7, k["e1"] * (3.0 * x2 * z - 3.0 * y2 * z),
        k["e8"] * (4.0 * x2 * x - 12.0 * x * y2),
    ]
    dy_list = [
        z0 + k["c1"], z0, z0,
        k["a2"] * x, k["a2"] * z, z0, z0, -2.0 * k["c2"] * y,
        k["d0"] * (3.0 * x2 - 3.0 * y2), k["d1"] * x * z, k["d2"] * q5, z0, z0, -2.0 * k["d5"] * y * z,
        -6.0 * k["d0"] * x * y,
        k["e0"] * (x2 * x - 3.0 * x * y2), k["e1"] * (3.0 * x2 * z - 3.0 * y2 * z), k["e2"] * x * q7,
        k["e3"] * c3, z0, z0, -2.0 * k["e6"] * y * q7, -6.0 * k["e1"] * x * y * z,
        k["e8"] * (4.0 * y2 * y - 12.0 * x2 * y),
    ]
    dz_list = [
        z0, z0 + k["c1"], z0,
        z0, k["a2"] * y, 6.0 * k["b2"] * z, k["a2"] * x, z0,
        z0, k["d1"] * x * y, 10.0 * k["d2"] * y * z, k["d3"] * (15.0 * z2 - 3.0),
        10.0 * k["d2"] * x * z, k["d5"] * (x2 - y2), z0,
        z0, k["e1"] * (3.0 * x2 * y - y2 * y), 14.0 * k["e2"] * x * y * z, k["e3"] * y * dc3,
        k["e4"] * (140.0 * z2 * z - 60.0 * z), k["e3"] * x * dc3, 14.0 * k["e6"] * z * (x2 - y2),
        k["e1"] * (x2 * x - 3.0 * x * y2), z0,
    ]

    def reduce_axis(dlist):
        t = jnp.zeros((x.shape[0], MP), x.dtype)
        for m, v in enumerate(dlist):
            if v is not z0:
                t = jnp.where(yc[None, :] == m, v[:, None], t)
        return jnp.sum(g * t, axis=1)
    return reduce_axis(dx_list), reduce_axis(dy_list), reduce_axis(dz_list)


# =========================================================================== #
# Pair preparation kernels
# =========================================================================== #
def _pair_prep_kernel(px, py, pz, nbr, cnt, off, z, rmin, scal, boxl, rows,
                      pa_out, pb_out, ux_out, uy_out, uz_out, r_out, rt_out, drt_out, ce_out, dce_out, pidx_out,
                      *, K, ZMAX, PMAX, N, APP, BE=32):
    ar = jnp.arange(BE, dtype=jnp.int32)

    def atom(a):
        n_a = jnp.minimum(cnt[a], K)
        Lx, Ly, Lz = boxl[0], boxl[1], boxl[2]
        rc = scal[3]
        ax, ay, az = px[a], py[a], pz[a]
        za = z[a]
        base = off[a]

        def chunk(c, pos):
            oe = c * BE + ar
            m = oe < n_a
            j = plgpu.load(nbr.at[a, oe], mask=m, other=0)
            keep = m & (j > a)
            slot = pos + jnp.cumsum(keep.astype(jnp.int32)) - 1
            ok = keep & (slot < PMAX)
            ux, uy, uz, r, ce, dce = E._geometry(px, py, pz, j, ok, ax, ay, az, Lx, Ly, Lz, rc)
            rt, drt = E._floor(r, za, j, ok, z, rmin, ZMAX)
            plgpu.store(pa_out.at[slot], (j * 0 + a).astype(jnp.int32), mask=ok)
            plgpu.store(pb_out.at[slot], j.astype(jnp.int32), mask=ok)
            plgpu.store(ux_out.at[slot], ux, mask=ok)
            plgpu.store(uy_out.at[slot], uy, mask=ok)
            plgpu.store(uz_out.at[slot], uz, mask=ok)
            plgpu.store(r_out.at[slot], r, mask=ok)
            plgpu.store(rt_out.at[slot], rt, mask=ok)
            plgpu.store(drt_out.at[slot], drt, mask=ok)
            plgpu.store(ce_out.at[slot], ce, mask=ok)
            plgpu.store(dce_out.at[slot], dce, mask=ok)
            plgpu.store(pidx_out.at[a, oe], jnp.where(ok, slot * 2, -1).astype(jnp.int32), mask=m)
            return (pos + jnp.sum(keep.astype(jnp.int32))).astype(jnp.int32)
        lax.fori_loop(0, E._cdiv(n_a, BE), chunk, base)

    E._each_atom(rows, N, APP, atom)


def _pair_rev_pidx_kernel(nbr, cnt, off, pb_in, rows, pidx_in, pidx_out, *, K, PMAX, N, APP, BE=32):
    ar = jnp.arange(BE, dtype=jnp.int32)

    def atom(a):
        n_a = jnp.minimum(cnt[a], K)

        def chunk(c, _):
            oe = c * BE + ar
            m = oe < n_a
            j = plgpu.load(nbr.at[a, oe], mask=m, other=0)
            rev = m & (j < a)
            s0 = plgpu.load(off.at[j], mask=rev, other=0)
            s1 = jnp.minimum(plgpu.load(off.at[j + 1], mask=rev, other=0), PMAX)

            def scan(k, found):
                idx = s0 + k
                ok = rev & (idx < s1)
                val = plgpu.load(pb_in.at[idx], mask=ok, other=-1)
                return jnp.where(ok & (val == a), idx, found)
            slot = lax.fori_loop(0, K, scan, jnp.full((BE,), -1, jnp.int32))
            plgpu.store(pidx_out.at[a, oe], (slot * 2 + 1).astype(jnp.int32), mask=rev & (slot >= 0))
            return _
        lax.fori_loop(0, E._cdiv(n_a, BE), chunk, jnp.int32(0))

    E._each_atom(rows, N, APP, atom)


# =========================================================================== #
# Pair-tiled attention forward (saves unscaled S_pair + Wst1, Wst2) & AttMsg
# =========================================================================== #
def _att_pair_fwd_wst_kernel(q1, k1, q2, k2, ev, pa, pb, rt, t1v, t1d, t2v, t2d,
                             wa1, ba1, wb1, bb1, wa2, ba2, wb2, bb2, mdeg, cdeg, scal, npairs,
                             s_pair_out, wst1_out, wst2_out, *, G, ND, MP, NH, BP, MODE="tf32x3"):
    pid = E._i32(pl.program_id(0))
    P = npairs[0]

    @pl.when(pid * BP < P)
    def _():
        po = pid * BP + jnp.arange(BP, dtype=jnp.int32)
        pmask = po < P
        inv_nc, spacing, n_int = scal[0], scal[1], scal[2]
        dt = inv_nc.dtype
        mo = jnp.arange(MP, dtype=jnp.int32)
        go = jnp.arange(G, dtype=jnp.int32)
        md = mdeg[...]
        valid = md >= 0
        m2 = pmask[:, None] & valid[None, :]

        a = plgpu.load(pa.at[po], mask=pmask, other=0)
        b = plgpu.load(pb.at[po], mask=pmask, other=0)
        rt_v = plgpu.load(rt.at[po], mask=pmask, other=0.0)
        i0, u = E._table_coords(rt_v, spacing, n_int)
        ev_a = plgpu.load(ev.at[a[:, None], mo[None, :]], mask=m2, other=0.0)
        ev_b = plgpu.load(ev.at[b[:, None], mo[None, :]], mask=m2, other=0.0)
        diff = jnp.where(m2, ev_b - ev_a, 0.0)

        hz1 = jax.nn.silu(E._spherical_z(diff, md, wa1, ba1, cdeg, ND))

        def ch1_head(h, _):
            co = (h * G + go).astype(jnp.int32)
            w = (_dot(hz1, wb1[:, pl.ds(h * G, G)], MODE) + bb1[pl.ds(h * G, G)][None, :]
                 + E._radial(t1v, t1d, i0, u, spacing, co, pmask))
            plgpu.store(wst1_out.at[po[:, None], co[None, :]], w.astype(wst1_out.dtype), mask=pmask[:, None])
            qa = E._rows(q1, a, co, pmask, dt)
            kb = E._rows(k1, b, co, pmask, dt)
            qb = E._rows(q1, b, co, pmask, dt)
            ka = E._rows(k1, a, co, pmask, dt)
            # Store unscaled s * inv_nc (exact at cutoff without dividing by ce in backward!)
            plgpu.store(s_pair_out.at[po, h], jnp.sum(qa * w * kb, axis=1) * inv_nc, mask=pmask)
            plgpu.store(s_pair_out.at[po, 2 * NH + h], jnp.sum(qb * w * ka, axis=1) * inv_nc, mask=pmask)
            return _
        lax.fori_loop(0, NH, ch1_head, jnp.int32(0))

        hz2 = jax.nn.silu(E._spherical_z(diff, md, wa2, ba2, cdeg, ND))

        def ch2_deg(h, _):
            co = (h * G + go).astype(jnp.int32)
            w = (_dot(hz2, wb2[:, pl.ds(h * G, G)], MODE) + bb2[pl.ds(h * G, G)][None, :]
                 + E._radial(t2v, t2d, i0, u, spacing, co, pmask))
            plgpu.store(wst2_out.at[po[:, None], co[None, :]], w.astype(wst2_out.dtype), mask=pmask[:, None])
            qa = E._rows(q2, a, co, pmask, dt)
            kb = E._rows(k2, b, co, pmask, dt)
            qb = E._rows(q2, b, co, pmask, dt)
            ka = E._rows(k2, a, co, pmask, dt)
            plgpu.store(s_pair_out.at[po, NH + h], jnp.sum(qa * w * kb, axis=1) * inv_nc, mask=pmask)
            plgpu.store(s_pair_out.at[po, 3 * NH + h], jnp.sum(qb * w * ka, axis=1) * inv_nc, mask=pmask)
            return _
        lax.fori_loop(0, NH, ch2_deg, jnp.int32(0))


def _att_msg_kernel(v1, s_pair, ux_p, uy_p, uz_p, ce_p, nbr, cnt, pidx, mdeg, x_in, ev_in, rows,
                    x_out, ev_out, *, G, NH, MP, YS, N, APP, BE=32):
    mo = jnp.arange(MP, dtype=jnp.int32)
    go = jnp.arange(G, dtype=jnp.int32)
    h_idx = jnp.arange(NH, dtype=jnp.int32)
    ar = jnp.arange(BE, dtype=jnp.int32)

    def atom(a):
        n_a = jnp.minimum(cnt[a], nbr.shape[1])
        dt = x_in.dtype
        md = mdeg[...]
        valid = md >= 0
        yc = E._ycols(md, mo, YS)

        def chunk(c, carry):
            acc, dev_a = carry
            oe = c * BE + ar
            m0 = oe < n_a
            jj = plgpu.load(nbr.at[a, oe], mask=m0, other=0)
            pi = plgpu.load(pidx.at[a, oe], mask=m0, other=-1)
            m = m0 & (pi >= 0)
            pi_s = jnp.where(m, pi, 0)
            p_id = E._div(pi_s, 2)
            side = E._rem(pi_s, 2)
            sgn = jnp.where(side == 0, 1.0, -1.0).astype(dt)
            ux = plgpu.load(ux_p.at[p_id], mask=m, other=1.0) * sgn
            uy = plgpu.load(uy_p.at[p_id], mask=m, other=0.0) * sgn
            uz = plgpu.load(uz_p.at[p_id], mask=m, other=0.0) * sgn
            ce_v = plgpu.load(ce_p.at[p_id], mask=m, other=0.0)
            s_off = side * (2 * NH)
            s1 = plgpu.load(s_pair.at[p_id[:, None], s_off[:, None] + h_idx[None, :]], mask=m[:, None], other=0.0) * ce_v[:, None]
            s2 = plgpu.load(s_pair.at[p_id[:, None], s_off[:, None] + NH + h_idx[None, :]], mask=m[:, None], other=0.0) * ce_v[:, None]

            def head(h, acc):
                co = (h * G + go).astype(jnp.int32)
                al = jnp.sum(jnp.where(h_idx[None, :] == h, s1, 0.0), axis=1)
                return E._put_row(acc, h, jnp.sum(al[:, None] * E._rows(v1, jj, co, m, dt), axis=0))
            acc = lax.fori_loop(0, NH, head, acc)
            a_m = jnp.zeros((BE, MP), dt)
            for d in range(NH):
                sd = jnp.sum(jnp.where(h_idx[None, :] == d, s2, 0.0), axis=1)
                a_m = a_m + jnp.where(md[None, :] == d, sd[:, None], 0.0)
            return acc, dev_a + jnp.sum(a_m * E._ylm(ux, uy, uz, yc, MP), axis=0)
        acc, dev_a = lax.fori_loop(0, E._cdiv(n_a, BE), chunk, (jnp.zeros((NH, G), dt), jnp.zeros((MP,), dt)))
        for j in range(NH):
            x_out[a, pl.ds(j * G, G)] = x_in[a, pl.ds(j * G, G)] + E._row(acc, j)
        plgpu.store(ev_out.at[a, mo], plgpu.load(ev_in.at[a, mo], mask=valid, other=0.0) + dev_a, mask=valid)

    E._each_atom(rows, N, APP, atom)


# =========================================================================== #
# Pair-tiled attention backward (reuses S_pair & Wst; zero gq/gk/gv atomics)
# =========================================================================== #
def _att_bwd_pair_heads_kernel(q1, k1, v1, ev, gdx, s_pair, pa, pb, ux_p, uy_p, uz_p, r_p, rt_p, drt_p, ce_p, dce_p,
                               t1v, t1d, wa1, ba1, wb1, mdeg, cdeg, scal, npairs,
                               gev_in, fw_in,
                               gs_pair_out, gev_o, fw_o, *, G, ND, MP, NH, BP, MODE="tf32x3"):
    pid = E._i32(pl.program_id(0))
    P = npairs[0]

    @pl.when(pid * BP < P)
    def _():
        po = pid * BP + jnp.arange(BP, dtype=jnp.int32)
        pmask = po < P
        inv_nc, spacing, n_int = scal[0], scal[1], scal[2]
        dt = inv_nc.dtype
        mo = jnp.arange(MP, dtype=jnp.int32)
        go = jnp.arange(G, dtype=jnp.int32)
        md = mdeg[...]
        valid = md >= 0
        m2 = pmask[:, None] & valid[None, :]

        a = plgpu.load(pa.at[po], mask=pmask, other=0)
        b = plgpu.load(pb.at[po], mask=pmask, other=0)
        ux = plgpu.load(ux_p.at[po], mask=pmask, other=1.0)
        uy = plgpu.load(uy_p.at[po], mask=pmask, other=0.0)
        uz = plgpu.load(uz_p.at[po], mask=pmask, other=0.0)
        r = plgpu.load(r_p.at[po], mask=pmask, other=1.0)
        rt = plgpu.load(rt_p.at[po], mask=pmask, other=0.0)
        drt = plgpu.load(drt_p.at[po], mask=pmask, other=0.0)
        ce = plgpu.load(ce_p.at[po], mask=pmask, other=0.0)
        dce = plgpu.load(dce_p.at[po], mask=pmask, other=0.0)
        sc = jnp.where(pmask & (ce != 0.0), ce * inv_nc, 0.0)
        i0, u = E._table_coords(rt, spacing, n_int)
        ev_a = plgpu.load(ev.at[a[:, None], mo[None, :]], mask=m2, other=0.0)
        ev_b = plgpu.load(ev.at[b[:, None], mo[None, :]], mask=m2, other=0.0)
        diff = jnp.where(m2, ev_b - ev_a, 0.0)
        _, dz = E._silu_and_derivative(E._spherical_z(diff, md, wa1, ba1, cdeg, ND))

        def head(h, c2):
            gz, gc, grr = c2
            co = (h * G + go).astype(jnp.int32)
            dwr = _radial_d(t1v, t1d, i0, u, spacing, co, pmask)
            qa = E._rows(q1, a, co, pmask, dt)
            ka = E._rows(k1, a, co, pmask, dt)
            va = E._rows(v1, a, co, pmask, dt)
            qb = E._rows(q1, b, co, pmask, dt)
            kb = E._rows(k1, b, co, pmask, dt)
            vb = E._rows(v1, b, co, pmask, dt)
            gxa = E._rows(gdx, a, co, pmask, dt)
            gxb = E._rows(gdx, b, co, pmask, dt)
            s_ab = plgpu.load(s_pair.at[po, h], mask=pmask, other=0.0)
            s_ba = plgpu.load(s_pair.at[po, 2 * NH + h], mask=pmask, other=0.0)
            ga = jnp.sum(gxa * vb, axis=1)
            gar = jnp.sum(gxb * va, axis=1)
            gs = ga * sc
            gsr = gar * sc
            plgpu.store(gs_pair_out.at[po, h], gs, mask=pmask)
            plgpu.store(gs_pair_out.at[po, 2 * NH + h], gsr, mask=pmask)
            gw = gs[:, None] * qa * kb + gsr[:, None] * qb * ka
            gc = gc + jnp.where(pmask, ga * s_ab + gar * s_ba, 0.0)
            grr = grr + jnp.sum(gw * dwr, axis=1)
            gz = gz + _dot(gw, wb1[:, pl.ds(h * G, G)].T, MODE)
            return gz, gc, grr
        z0 = jnp.zeros((BP,), dt)
        gz, gc, grr = lax.fori_loop(0, NH, head, (jnp.zeros((BP, wa1.shape[1]), dt), z0, z0))
        gd = E._spherical_grad(diff, gz * dz, md, wa1, cdeg, ND)
        plgpu.atomic_add(gev_o, (a[:, None], mo[None, :]), -gd, mask=m2)
        plgpu.atomic_add(gev_o, (b[:, None], mo[None, :]), gd, mask=m2)
        fr = jnp.where(pmask, grr * drt + gc * dce, 0.0)
        fx, fy, fz = fr * ux, fr * uy, fr * uz
        dx, dy, dz_ = r * ux, r * uy, r * uz
        plgpu.atomic_add(fw_o[0], (a,), fx, mask=pmask)
        plgpu.atomic_add(fw_o[0], (b,), -fx, mask=pmask)
        plgpu.atomic_add(fw_o[1], (a,), fy, mask=pmask)
        plgpu.atomic_add(fw_o[1], (b,), -fy, mask=pmask)
        plgpu.atomic_add(fw_o[2], (a,), fz, mask=pmask)
        plgpu.atomic_add(fw_o[2], (b,), -fz, mask=pmask)
        plgpu.atomic_add(fw_o[3], (a,), 2.0 * fx * dx, mask=pmask)
        plgpu.atomic_add(fw_o[4], (a,), 2.0 * fy * dy, mask=pmask)
        plgpu.atomic_add(fw_o[5], (a,), 2.0 * fz * dz_, mask=pmask)


def _att_bwd_pair_degs_kernel(q2, k2, ev, gdev, s_pair, pa, pb, ux_p, uy_p, uz_p, r_p, rt_p, drt_p, ce_p, dce_p,
                              t2v, t2d, wa2, ba2, wb2, mdeg, cdeg, par, scal, npairs,
                              gs_pair_in, gev_in, fw_in,
                              gs_pair_out, gev_o, fw_o, *, G, ND, MP, NH, YS, BP, MODE="tf32x3"):
    pid = E._i32(pl.program_id(0))
    P = npairs[0]

    @pl.when(pid * BP < P)
    def _():
        po = pid * BP + jnp.arange(BP, dtype=jnp.int32)
        pmask = po < P
        inv_nc, spacing, n_int = scal[0], scal[1], scal[2]
        dt = inv_nc.dtype
        mo = jnp.arange(MP, dtype=jnp.int32)
        go = jnp.arange(G, dtype=jnp.int32)
        md = mdeg[...]
        valid = md >= 0
        m2 = pmask[:, None] & valid[None, :]
        par_m = plgpu.load(par.at[jnp.maximum(md, 0)], mask=valid, other=0.0)[None, :]
        yc = E._ycols(md, mo, YS)

        a = plgpu.load(pa.at[po], mask=pmask, other=0)
        b = plgpu.load(pb.at[po], mask=pmask, other=0)
        ux = plgpu.load(ux_p.at[po], mask=pmask, other=1.0)
        uy = plgpu.load(uy_p.at[po], mask=pmask, other=0.0)
        uz = plgpu.load(uz_p.at[po], mask=pmask, other=0.0)
        r = plgpu.load(r_p.at[po], mask=pmask, other=1.0)
        rt = plgpu.load(rt_p.at[po], mask=pmask, other=0.0)
        drt = plgpu.load(drt_p.at[po], mask=pmask, other=0.0)
        ce = plgpu.load(ce_p.at[po], mask=pmask, other=0.0)
        dce = plgpu.load(dce_p.at[po], mask=pmask, other=0.0)
        sc = jnp.where(pmask & (ce != 0.0), ce * inv_nc, 0.0)
        i0, u = E._table_coords(rt, spacing, n_int)
        ev_a = plgpu.load(ev.at[a[:, None], mo[None, :]], mask=m2, other=0.0)
        ev_b = plgpu.load(ev.at[b[:, None], mo[None, :]], mask=m2, other=0.0)
        diff = jnp.where(m2, ev_b - ev_a, 0.0)
        _, dz = E._silu_and_derivative(E._spherical_z(diff, md, wa2, ba2, cdeg, ND))

        y = E._ylm(ux, uy, uz, yc, MP)
        gdev_a = plgpu.load(gdev.at[a[:, None], mo[None, :]], mask=m2, other=0.0)
        gdev_b_par = plgpu.load(gdev.at[b[:, None], mo[None, :]], mask=m2, other=0.0) * par_m
        gy = gdev_a * y
        gyr = gdev_b_par * y

        def degree(h, c2):
            gz, ag, gc, grr = c2
            co = (h * G + go).astype(jnp.int32)
            dwr = _radial_d(t2v, t2d, i0, u, spacing, co, pmask)
            qa = E._rows(q2, a, co, pmask, dt)
            ka = E._rows(k2, a, co, pmask, dt)
            qb = E._rows(q2, b, co, pmask, dt)
            kb = E._rows(k2, b, co, pmask, dt)
            s_ab = plgpu.load(s_pair.at[po, NH + h], mask=pmask, other=0.0)
            s_ba = plgpu.load(s_pair.at[po, 3 * NH + h], mask=pmask, other=0.0)
            on_d = md[None, :] == h
            ag = ag + jnp.where(on_d, (ce * s_ab)[:, None] * gdev_a + (ce * s_ba)[:, None] * gdev_b_par, 0.0)
            ga = jnp.sum(jnp.where(on_d, gy, 0.0), axis=1)
            gar = jnp.sum(jnp.where(on_d, gyr, 0.0), axis=1)
            gs = ga * sc
            gsr = gar * sc
            plgpu.store(gs_pair_out.at[po, NH + h], gs, mask=pmask)
            plgpu.store(gs_pair_out.at[po, 3 * NH + h], gsr, mask=pmask)
            gw = gs[:, None] * qa * kb + gsr[:, None] * qb * ka
            gc = gc + jnp.where(pmask, ga * s_ab + gar * s_ba, 0.0)
            grr = grr + jnp.sum(gw * dwr, axis=1)
            gz = gz + _dot(gw, wb2[:, pl.ds(h * G, G)].T, MODE)
            return gz, ag, gc, grr
        z0 = jnp.zeros((BP,), dt)
        gz, ag, gc, grr = lax.fori_loop(
            0, NH, degree, (jnp.zeros((BP, wa2.shape[1]), dt), jnp.zeros((BP, MP), dt), z0, z0))
        gd = E._spherical_grad(diff, gz * dz, md, wa2, cdeg, ND)
        plgpu.atomic_add(gev_o, (a[:, None], mo[None, :]), -gd, mask=m2)
        plgpu.atomic_add(gev_o, (b[:, None], mo[None, :]), gd, mask=m2)
        gx, gy_, gz_ = ylm_vjp_fast(ux, uy, uz, jnp.where(m2, ag, 0.0), yc, MP)
        inv_r = jnp.where(pmask, 1.0 / r, 0.0)
        proj = gx * ux + gy_ * uy + gz_ * uz
        fr = jnp.where(pmask, grr * drt + gc * dce, 0.0)
        ex = fr * ux + (gx - proj * ux) * inv_r
        ey = fr * uy + (gy_ - proj * uy) * inv_r
        ez = fr * uz + (gz_ - proj * uz) * inv_r
        dx, dy, dz_ = r * ux, r * uy, r * uz
        plgpu.atomic_add(fw_o[0], (a,), ex, mask=pmask)
        plgpu.atomic_add(fw_o[0], (b,), -ex, mask=pmask)
        plgpu.atomic_add(fw_o[1], (a,), ey, mask=pmask)
        plgpu.atomic_add(fw_o[1], (b,), -ey, mask=pmask)
        plgpu.atomic_add(fw_o[2], (a,), ez, mask=pmask)
        plgpu.atomic_add(fw_o[2], (b,), -ez, mask=pmask)
        plgpu.atomic_add(fw_o[3], (a,), 2.0 * ex * dx, mask=pmask)
        plgpu.atomic_add(fw_o[4], (a,), 2.0 * ey * dy, mask=pmask)
        plgpu.atomic_add(fw_o[5], (a,), 2.0 * ez * dz_, mask=pmask)


def _att_bwd_pair_both_zerospill(
    q1, k1, v1, q2, k2, ev, gdx, gdev, s_pair, pa, pb, ux_p, uy_p, uz_p, r_p, rt_p, drt_p, ce_p, dce_p,
    t1v, t1d, t2v, t2d, wa1, ba1, wb1, wa2, ba2, wb2, mdeg, cdeg, par, scal, npairs,
    gev_in, fw_in,
    gs_pair_out, gev_o, fw_o, *, G, ND, MP, NH, YS, BP, MODE="tf32x3"):
    """Wave 2 zero-spill fused Heads+Degs pair backward (portable NVIDIA + AMD ROCm):
    - Phase 1 (Heads): zero [BP, MP] arrays live -> minimal register pressure.
    - Phase 2 (Ylm + gdev pre-pass): computes gs2/gsr2/gc2 and ylm_vjp_fast BEFORE degree loop, then drops y/gdev/ag.
    - Phase 3 (Degs): zero [BP, MP] arrays live -> minimal register pressure.
    - Phase 4 (Spherical grad + Force): loads ev_a/ev_b ONCE for both channels and writes single gev/fw atomics."""
    pid = E._i32(pl.program_id(0))
    P = npairs[0]

    @pl.when(pid * BP < P)
    def _body():
        po = pid * BP + jnp.arange(BP, dtype=jnp.int32)
        pmask = po < P
        inv_nc, spacing, n_int = scal[0], scal[1], scal[2]
        dt = inv_nc.dtype
        mo = jnp.arange(MP, dtype=jnp.int32)
        go = jnp.arange(G, dtype=jnp.int32)
        md = mdeg[...]
        valid = md >= 0
        m2 = pmask[:, None] & valid[None, :]
        a = plgpu.load(pa.at[po], mask=pmask, other=0)
        b = plgpu.load(pb.at[po], mask=pmask, other=0)
        rt = plgpu.load(rt_p.at[po], mask=pmask, other=0.0)
        ce = plgpu.load(ce_p.at[po], mask=pmask, other=0.0)
        sc = jnp.where(pmask & (ce != 0.0), ce * inv_nc, 0.0)
        i0, u = E._table_coords(rt, spacing, n_int)

        def head(h, c2):
            gz, gc, grr = c2
            co = (h * G + go).astype(jnp.int32)
            dwr = _radial_d(t1v, t1d, i0, u, spacing, co, pmask)
            qa = E._rows(q1, a, co, pmask, dt)
            ka = E._rows(k1, a, co, pmask, dt)
            va = E._rows(v1, a, co, pmask, dt)
            qb = E._rows(q1, b, co, pmask, dt)
            kb = E._rows(k1, b, co, pmask, dt)
            vb = E._rows(v1, b, co, pmask, dt)
            gxa = E._rows(gdx, a, co, pmask, dt)
            gxb = E._rows(gdx, b, co, pmask, dt)
            s_ab = plgpu.load(s_pair.at[po, h], mask=pmask, other=0.0)
            s_ba = plgpu.load(s_pair.at[po, 2 * NH + h], mask=pmask, other=0.0)
            ga = jnp.sum(gxa * vb, axis=1)
            gar = jnp.sum(gxb * va, axis=1)
            gs = ga * sc
            gsr = gar * sc
            plgpu.store(gs_pair_out.at[po, h], gs, mask=pmask)
            plgpu.store(gs_pair_out.at[po, 2 * NH + h], gsr, mask=pmask)
            gw = gs[:, None] * qa * kb + gsr[:, None] * qb * ka
            gc = gc + jnp.where(pmask, ga * s_ab + gar * s_ba, 0.0)
            grr = grr + jnp.sum(gw * dwr, axis=1)
            gz = gz + _dot(gw, wb1[:, pl.ds(h * G, G)].T, MODE)
            return gz, gc, grr
        z0 = jnp.zeros((BP,), dt)
        gz1, gc, grr = lax.fori_loop(0, NH, head, (jnp.zeros((BP, wa1.shape[1]), dt), z0, z0))

        ux = plgpu.load(ux_p.at[po], mask=pmask, other=1.0)
        uy = plgpu.load(uy_p.at[po], mask=pmask, other=0.0)
        uz = plgpu.load(uz_p.at[po], mask=pmask, other=0.0)
        yc = E._ycols(md, mo, YS)
        par_m = plgpu.load(par.at[jnp.maximum(md, 0)], mask=valid, other=0.0)[None, :]
        y = E._ylm(ux, uy, uz, yc, MP)
        gdev_a = plgpu.load(gdev.at[a[:, None], mo[None, :]], mask=m2, other=0.0)
        gdev_b_par = plgpu.load(gdev.at[b[:, None], mo[None, :]], mask=m2, other=0.0) * par_m

        def pre_deg(h, c2):
            ag, gc_ = c2
            s_ab = plgpu.load(s_pair.at[po, NH + h], mask=pmask, other=0.0)
            s_ba = plgpu.load(s_pair.at[po, 3 * NH + h], mask=pmask, other=0.0)
            on_d = md[None, :] == h
            ag = ag + jnp.where(on_d, (ce * s_ab)[:, None] * gdev_a + (ce * s_ba)[:, None] * gdev_b_par, 0.0)
            ga = jnp.sum(jnp.where(on_d, gdev_a * y, 0.0), axis=1)
            gar = jnp.sum(jnp.where(on_d, gdev_b_par * y, 0.0), axis=1)
            plgpu.store(gs_pair_out.at[po, NH + h], ga * sc, mask=pmask)
            plgpu.store(gs_pair_out.at[po, 3 * NH + h], gar * sc, mask=pmask)
            gc_ = gc_ + jnp.where(pmask, ga * s_ab + gar * s_ba, 0.0)
            return ag, gc_
        ag, gc = lax.fori_loop(0, NH, pre_deg, (jnp.zeros((BP, MP), dt), gc))
        gx, gy_, gz_ = ylm_vjp_fast(ux, uy, uz, jnp.where(m2, ag, 0.0), yc, MP)

        def degree(h, c2):
            gz, grr_ = c2
            co = (h * G + go).astype(jnp.int32)
            dwr = _radial_d(t2v, t2d, i0, u, spacing, co, pmask)
            qa = E._rows(q2, a, co, pmask, dt)
            ka = E._rows(k2, a, co, pmask, dt)
            qb = E._rows(q2, b, co, pmask, dt)
            kb = E._rows(k2, b, co, pmask, dt)
            gs = plgpu.load(gs_pair_out.at[po, NH + h], mask=pmask, other=0.0)
            gsr = plgpu.load(gs_pair_out.at[po, 3 * NH + h], mask=pmask, other=0.0)
            gw = gs[:, None] * qa * kb + gsr[:, None] * qb * ka
            grr_ = grr_ + jnp.sum(gw * dwr, axis=1)
            gz = gz + _dot(gw, wb2[:, pl.ds(h * G, G)].T, MODE)
            return gz, grr_
        gz2, grr = lax.fori_loop(0, NH, degree, (jnp.zeros((BP, wa2.shape[1]), dt), grr))

        ev_a = plgpu.load(ev.at[a[:, None], mo[None, :]], mask=m2, other=0.0)
        ev_b = plgpu.load(ev.at[b[:, None], mo[None, :]], mask=m2, other=0.0)
        diff = jnp.where(m2, ev_b - ev_a, 0.0)
        _, dz1 = E._silu_and_derivative(E._spherical_z(diff, md, wa1, ba1, cdeg, ND))
        _, dz2 = E._silu_and_derivative(E._spherical_z(diff, md, wa2, ba2, cdeg, ND))
        gd = E._spherical_grad(diff, gz1 * dz1, md, wa1, cdeg, ND) + E._spherical_grad(diff, gz2 * dz2, md, wa2, cdeg, ND)
        plgpu.atomic_add(gev_o, (a[:, None], mo[None, :]), -gd, mask=m2)
        plgpu.atomic_add(gev_o, (b[:, None], mo[None, :]), gd, mask=m2)

        r = plgpu.load(r_p.at[po], mask=pmask, other=1.0)
        drt = plgpu.load(drt_p.at[po], mask=pmask, other=0.0)
        dce = plgpu.load(dce_p.at[po], mask=pmask, other=0.0)
        inv_r = jnp.where(pmask, 1.0 / r, 0.0)
        proj = gx * ux + gy_ * uy + gz_ * uz
        fr = jnp.where(pmask, grr * drt + gc * dce, 0.0)
        ex = fr * ux + (gx - proj * ux) * inv_r
        ey = fr * uy + (gy_ - proj * uy) * inv_r
        ez = fr * uz + (gz_ - proj * uz) * inv_r
        dx, dy, dz_ = r * ux, r * uy, r * uz
        plgpu.atomic_add(fw_o[0], (a,), ex, mask=pmask)
        plgpu.atomic_add(fw_o[0], (b,), -ex, mask=pmask)
        plgpu.atomic_add(fw_o[1], (a,), ey, mask=pmask)
        plgpu.atomic_add(fw_o[1], (b,), -ey, mask=pmask)
        plgpu.atomic_add(fw_o[2], (a,), ez, mask=pmask)
        plgpu.atomic_add(fw_o[2], (b,), -ez, mask=pmask)
        plgpu.atomic_add(fw_o[3], (a,), 2.0 * ex * dx, mask=pmask)
        plgpu.atomic_add(fw_o[4], (a,), 2.0 * ey * dy, mask=pmask)
        plgpu.atomic_add(fw_o[5], (a,), 2.0 * ez * dz_, mask=pmask)


def _att_bwd_gather_kernel(q1, k1, gdx, q2, k2, s_pair, gs_pair, ce_p, wst1, wst2, nbr, cnt, pidx, rows,
                           gq1_o, gk1_o, gv1_o, gq2_o, gk2_o, *, G, NH, N, APP, BE=32):
    """1D atom-centric backward gather (optimal for NH <= 4: single pass over nbr/pidx/ce)."""
    go = jnp.arange(G, dtype=jnp.int32)
    h_idx = jnp.arange(NH, dtype=jnp.int32)
    ar = jnp.arange(BE, dtype=jnp.int32)

    def atom(a):
        n_a = jnp.minimum(cnt[a], nbr.shape[1])
        dt = gdx.dtype

        def chunk(c, carry):
            agq1, agk1, agv1, agq2, agk2 = carry
            oe = c * BE + ar
            m0 = oe < n_a
            jj = plgpu.load(nbr.at[a, oe], mask=m0, other=0)
            pi = plgpu.load(pidx.at[a, oe], mask=m0, other=-1)
            m = m0 & (pi >= 0)
            pi_s = jnp.where(m, pi, 0)
            p_id = E._div(pi_s, 2)
            side = E._rem(pi_s, 2)
            ce_v = plgpu.load(ce_p.at[p_id], mask=m, other=0.0)
            fwd_off = side * (2 * NH)
            rev_off = (1 - side) * (2 * NH)
            gs1_f = plgpu.load(gs_pair.at[p_id[:, None], fwd_off[:, None] + h_idx[None, :]], mask=m[:, None], other=0.0)
            gs1_r = plgpu.load(gs_pair.at[p_id[:, None], rev_off[:, None] + h_idx[None, :]], mask=m[:, None], other=0.0)
            al1_r = plgpu.load(s_pair.at[p_id[:, None], rev_off[:, None] + h_idx[None, :]], mask=m[:, None], other=0.0) * ce_v[:, None]
            gs2_f = plgpu.load(gs_pair.at[p_id[:, None], fwd_off[:, None] + NH + h_idx[None, :]], mask=m[:, None], other=0.0)
            gs2_r = plgpu.load(gs_pair.at[p_id[:, None], rev_off[:, None] + NH + h_idx[None, :]], mask=m[:, None], other=0.0)

            def head(h, c2):
                agq1, agk1, agv1, agq2, agk2 = c2
                co = (h * G + go).astype(jnp.int32)
                w1 = E._rows(wst1, p_id, co, m, wst1.dtype).astype(dt)
                qb1 = E._rows(q1, jj, co, m, dt)
                kb1 = E._rows(k1, jj, co, m, dt)
                gxb = E._rows(gdx, jj, co, m, dt)
                gf1 = jnp.sum(jnp.where(h_idx[None, :] == h, gs1_f, 0.0), axis=1)[:, None]
                gr1 = jnp.sum(jnp.where(h_idx[None, :] == h, gs1_r, 0.0), axis=1)[:, None]
                ar1 = jnp.sum(jnp.where(h_idx[None, :] == h, al1_r, 0.0), axis=1)[:, None]
                agq1 = E._put_row(agq1, h, jnp.sum(gf1 * w1 * kb1, axis=0))
                agk1 = E._put_row(agk1, h, jnp.sum(gr1 * w1 * qb1, axis=0))
                agv1 = E._put_row(agv1, h, jnp.sum(ar1 * gxb, axis=0))

                w2 = E._rows(wst2, p_id, co, m, wst2.dtype).astype(dt)
                qb2 = E._rows(q2, jj, co, m, dt)
                kb2 = E._rows(k2, jj, co, m, dt)
                gf2 = jnp.sum(jnp.where(h_idx[None, :] == h, gs2_f, 0.0), axis=1)[:, None]
                gr2 = jnp.sum(jnp.where(h_idx[None, :] == h, gs2_r, 0.0), axis=1)[:, None]
                agq2 = E._put_row(agq2, h, jnp.sum(gf2 * w2 * kb2, axis=0))
                agk2 = E._put_row(agk2, h, jnp.sum(gr2 * w2 * qb2, axis=0))
                return agq1, agk1, agv1, agq2, agk2
            return lax.fori_loop(0, NH, head, (agq1, agk1, agv1, agq2, agk2))

        zr = jnp.zeros((NH, G), dt)
        agq1, agk1, agv1, agq2, agk2 = lax.fori_loop(0, E._cdiv(n_a, BE), chunk, (zr, zr, zr, zr, zr))
        for j in range(NH):
            gq1_o[a, pl.ds(j * G, G)] = E._row(agq1, j)
            gk1_o[a, pl.ds(j * G, G)] = E._row(agk1, j)
            gv1_o[a, pl.ds(j * G, G)] = E._row(agv1, j)
            gq2_o[a, pl.ds(j * G, G)] = E._row(agq2, j)
            gk2_o[a, pl.ds(j * G, G)] = E._row(agk2, j)

    E._each_atom(rows, N, APP, atom)


def _att_bwd_gather_head_kernel(q1, k1, gdx, q2, k2, s_pair, gs_pair, ce_p, wst1, wst2, nbr, cnt, pidx, rows,
                                gq1_o, gk1_o, gv1_o, gq2_o, gk2_o, *, G, NH, N, APP, BE=32):
    """2D (atom-chunk, head) backward gather (optimal for NH >= 8: 8x lower register pressure, 0 spills)."""
    h = E._i32(pl.program_id(1))
    go = jnp.arange(G, dtype=jnp.int32)
    co = (h * G + go).astype(jnp.int32)
    ar = jnp.arange(BE, dtype=jnp.int32)

    def atom(a):
        n_a = jnp.minimum(cnt[a], nbr.shape[1])
        dt = gdx.dtype

        def chunk(c, carry):
            agq1, agk1, agv1, agq2, agk2 = carry
            oe = c * BE + ar
            m0 = oe < n_a
            jj = plgpu.load(nbr.at[a, oe], mask=m0, other=0)
            pi = plgpu.load(pidx.at[a, oe], mask=m0, other=-1)
            m = m0 & (pi >= 0)
            pi_s = jnp.where(m, pi, 0)
            p_id = E._div(pi_s, 2)
            side = E._rem(pi_s, 2)
            ce_v = plgpu.load(ce_p.at[p_id], mask=m, other=0.0)
            fwd_off = side * (2 * NH) + h
            rev_off = (1 - side) * (2 * NH) + h
            gf1 = plgpu.load(gs_pair.at[p_id, fwd_off], mask=m, other=0.0)[:, None]
            gr1 = plgpu.load(gs_pair.at[p_id, rev_off], mask=m, other=0.0)[:, None]
            ar1 = (plgpu.load(s_pair.at[p_id, rev_off], mask=m, other=0.0) * ce_v)[:, None]
            gf2 = plgpu.load(gs_pair.at[p_id, fwd_off + NH], mask=m, other=0.0)[:, None]
            gr2 = plgpu.load(gs_pair.at[p_id, rev_off + NH], mask=m, other=0.0)[:, None]

            w1 = E._rows(wst1, p_id, co, m, wst1.dtype).astype(dt)
            qb1 = E._rows(q1, jj, co, m, dt)
            kb1 = E._rows(k1, jj, co, m, dt)
            gxb = E._rows(gdx, jj, co, m, dt)
            agq1 = agq1 + jnp.sum(gf1 * w1 * kb1, axis=0)
            agk1 = agk1 + jnp.sum(gr1 * w1 * qb1, axis=0)
            agv1 = agv1 + jnp.sum(ar1 * gxb, axis=0)

            w2 = E._rows(wst2, p_id, co, m, wst2.dtype).astype(dt)
            qb2 = E._rows(q2, jj, co, m, dt)
            kb2 = E._rows(k2, jj, co, m, dt)
            agq2 = agq2 + jnp.sum(gf2 * w2 * kb2, axis=0)
            agk2 = agk2 + jnp.sum(gr2 * w2 * qb2, axis=0)
            return agq1, agk1, agv1, agq2, agk2

        zr = jnp.zeros((G,), dt)
        agq1, agk1, agv1, agq2, agk2 = lax.fori_loop(0, E._cdiv(n_a, BE), chunk, (zr, zr, zr, zr, zr))
        plgpu.store(gq1_o.at[a, co], agq1)
        plgpu.store(gk1_o.at[a, co], agk1)
        plgpu.store(gv1_o.at[a, co], agv1)
        plgpu.store(gq2_o.at[a, co], agq2)
        plgpu.store(gk2_o.at[a, co], agk2)

    E._each_atom(rows, N, APP, atom)


# =========================================================================== #
# Newton's 3rd Law Long-Range Kernel (k > wi, PAIR_SUB=8, cell-ordered)
# =========================================================================== #
def _lr_newton_kernel(px_o, py_o, pz_o, q_o, al_o, c6_o, cell_start, cell_of_o,
                      phi_v, phi_d, lrs, scratch_in, boxl,
                      e_in, gq_in, gal_in, gc6_in, fw_in,
                      energy, gq, gal, gc6, fw_o, scratch, most,
                      *, N, NX, NY, NZ, KC, MAXH, ELEC, DISP, FAR, EL_SWITCH, DISP_SWITCH, BL_LR=64):
    pid = E._i32(pl.program_id(0))
    nprog = E._i32(pl.num_programs(0))
    rc, phs, phn, ke = lrs[0], lrs[1], lrs[2], lrs[3]
    dstart, gsc, fs = lrs[4], lrs[5], lrs[6]
    Lx, Ly, Lz = boxl[0], boxl[1], boxl[2]
    hartree, bohr = lrs[7], lrs[8]
    reach2 = lrs[9] * lrs[9]
    rtab = lrs[10]
    dt = rc.dtype
    sxd, syd, szd = Lx / NX, Ly / NY, Lz / NZ
    sx, sy, sz = sxd.astype(dt), syd.astype(dt), szd.astype(dt)
    b0, b1, b2, b3 = (jnp.asarray(v, dt) for v in (-0.00433008, 0.24428889, 0.04125273, -0.00078893))
    p0 = jnp.asarray(5.08, dt)
    bl_ar = jnp.arange(BL_LR, dtype=jnp.int32)

    def atom(it, most_seen):
        wi = E._i32(pid + it * nprog)
        ax, ay, az = px_o[wi], py_o[wi], pz_o[wi]
        c = cell_of_o[wi]
        cx = E._rem(c, NX)
        cy = E._rem(E._div(c, NX), NY)
        cz = E._div(c, NX * NY)
        ox = jnp.clip(ax - Lx * jnp.floor(ax / Lx) - cx.astype(ax.dtype) * sxd, 0.0, sxd).astype(dt)
        oy = jnp.clip(ay - Ly * jnp.floor(ay / Ly) - cy.astype(ay.dtype) * syd, 0.0, syd).astype(dt)
        oz = jnp.clip(az - Lz * jnp.floor(az / Lz) - cz.astype(az.dtype) * szd, 0.0, szd).astype(dt)

        def row_fn(k, nh):
            dzc = E._div(k, 2 * KC + 1) - KC
            dyc = E._rem(k, 2 * KC + 1) - KC
            gz_ = jnp.where(dzc > 0, dzc.astype(dt) * sz - oz,
                            jnp.where(dzc < 0, oz + (-dzc - 1).astype(dt) * sz, 0.0))
            gy_ = jnp.where(dyc > 0, dyc.astype(dt) * sy - oy,
                            jnp.where(dyc < 0, oy + (-dyc - 1).astype(dt) * sy, 0.0))
            g2 = gy_ * gy_ + gz_ * gz_
            xr = jnp.sqrt(jnp.maximum(reach2 - g2, 0.0))
            lo = jnp.maximum(cx + jnp.floor((ox - xr) / sx).astype(jnp.int32), cx - KC)
            hi = jnp.minimum(cx + jnp.floor((ox + xr) / sx).astype(jnp.int32), cx + KC)
            hi = jnp.where(g2 < reach2, hi, lo - 1)
            zc = E._rem(cz + dzc + NZ, NZ)
            yc = E._rem(cy + dyc + NY, NY)
            row = (zc * NY + yc) * NX

            def part_fn(part, nh):
                zero = lo * 0
                c0 = jnp.where(part == 0, jnp.maximum(lo, zero),
                               jnp.where(lo < 0, lo + NX, jnp.where(hi >= NX, zero, zero + 1)))
                c1 = jnp.where(part == 0, jnp.minimum(hi, zero + NX - 1),
                               jnp.where(lo < 0, zero + NX - 1, jnp.where(hi >= NX, hi - NX, zero)))
                c1 = jnp.where(hi >= lo, c1, c0 - 1)
                s = cell_start[row + c0]
                e = jnp.where(c1 >= c0, cell_start[row + jnp.maximum(c1, c0 - 1) + 1], s)
                s = jnp.maximum(s, wi + 1)
                e = jnp.maximum(e, s)

                def chunk(tc, nh):
                    ks = (s + tc * BL_LR + bl_ar).astype(jnp.int32)
                    m = ks < e
                    dx = E._min_image(plgpu.load(px_o.at[ks], mask=m, other=0.0) - ax, Lx).astype(dt)
                    dy = E._min_image(plgpu.load(py_o.at[ks], mask=m, other=0.0) - ay, Ly).astype(dt)
                    dz = E._min_image(plgpu.load(pz_o.at[ks], mask=m, other=0.0) - az, Lz).astype(dt)
                    r2 = dx * dx + dy * dy + dz * dz
                    hit = m & (r2 < reach2) & (r2 > 0.0)
                    slot = nh + jnp.cumsum(hit.astype(jnp.int32)) - 1
                    plgpu.store(scratch.at[pid, slot], ks, mask=hit & (slot < MAXH))
                    return (nh + jnp.sum(hit.astype(jnp.int32))).astype(jnp.int32)
                return lax.fori_loop(0, E._cdiv(e - s, BL_LR), chunk, nh)
            return lax.fori_loop(0, 2, part_fn, nh)

        nh = lax.fori_loop(0, (2 * KC + 1) * (2 * KC + 1), row_fn, jnp.int32(0))
        plgpu.debug_barrier()

        qa = q_o[wi]
        al_a = al_o[wi]
        c6_a = c6_o[wi]
        n_use = jnp.minimum(nh, MAXH)

        def pairs(tc, acc):
            e_a, gq_a, gal_a, gc6_a, fw = acc
            hidx = (tc * BL_LR + bl_ar).astype(jnp.int32)
            hit = hidx < n_use
            k = plgpu.load(scratch.at[pid, hidx], mask=hit, other=0)
            dx = E._min_image(plgpu.load(px_o.at[k], mask=hit, other=0.0) - ax, Lx).astype(dt)
            dy = E._min_image(plgpu.load(py_o.at[k], mask=hit, other=0.0) - ay, Ly).astype(dt)
            dz = E._min_image(plgpu.load(pz_o.at[k], mask=hit, other=0.0) - az, Lz).astype(dt)
            r = jnp.sqrt(jnp.where(hit, dx * dx + dy * dy + dz * dz, reach2 * 0.25))
            de = jnp.zeros_like(r)
            ti, tu = E._table_coords(jnp.minimum(r, rtab) if FAR else r, phs, phn, column=False)
            if ELEC:
                qb = plgpu.load(q_o.at[k], mask=hit, other=0.0)
                f0 = plgpu.load(phi_v.at[ti], mask=hit, other=0.0)
                f1 = plgpu.load(phi_v.at[ti + 1], mask=hit, other=0.0)
                d0 = plgpu.load(phi_d.at[ti], mask=hit, other=0.0)
                d1 = plgpu.load(phi_d.at[ti + 1], mask=hit, other=0.0)
                u2 = tu * tu
                u3 = u2 * tu
                phi = ((2.0 * u3 - 3.0 * u2 + 1.0) * f0 + (3.0 * u2 - 2.0 * u3) * f1
                       + phs * ((u3 - 2.0 * u2 + tu) * d0 + (u3 - u2) * d1))
                dphi = ((6.0 * u2 - 6.0 * tu) * (f0 - f1) / phs
                        + (3.0 * u2 - 4.0 * tu + 1.0) * d0 + (3.0 * u2 - 2.0 * tu) * d1)
                if FAR:
                    far_phi, far_dphi = E._far_field(r, rc, EL_SWITCH)
                    phi = jnp.where(r > rtab, far_phi, phi)
                    dphi = jnp.where(r > rtab, far_dphi, dphi)
                ke_phi = ke * phi
                e_a = e_a + jnp.sum(jnp.where(hit, ke_phi * qa * qb, 0.0))
                gq_a = gq_a + jnp.sum(jnp.where(hit, ke_phi * qb, 0.0))
                plgpu.atomic_add(gq, (k,), ke_phi * qa, mask=hit)
                de = de + ke * qa * qb * dphi
            if DISP:
                al_b = plgpu.load(al_o.at[k], mask=hit, other=1.0)
                c6_b = plgpu.load(c6_o.at[k], mask=hit, other=1.0)
                den = al_a * al_a * c6_b + al_b * al_b * c6_a
                c6p = 2.0 * c6_a * c6_b * al_a * al_b / den
                dc6_dal_a = (2.0 * c6_a * c6_b * al_b - c6p * 2.0 * al_a * c6_b) / den
                dc6_dal_b = (2.0 * c6_a * c6_b * al_a - c6p * 2.0 * al_b * c6_a) / den
                dc6_dc6_a = (2.0 * c6_b * al_a * al_b - c6p * al_b * al_b) / den
                dc6_dc6_b = (2.0 * c6_a * al_a * al_b - c6p * al_a * al_a) / den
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
                w, dw = E._switch(r, dstart, rc) if DISP_SWITCH else (1.0, 0.0)
                hw = hartree * w
                shared_al = 0.5 * (dv_gam * dgam + dv_p * dp)
                e_a = e_a + jnp.sum(jnp.where(hit, hw * v, 0.0))
                gal_a = gal_a + jnp.sum(jnp.where(hit, hw * (dv_c6 * dc6_dal_a + shared_al), 0.0))
                gc6_a = gc6_a + jnp.sum(jnp.where(hit, hw * dv_c6 * dc6_dc6_a, 0.0))
                plgpu.atomic_add(gal, (k,), hw * (dv_c6 * dc6_dal_b + shared_al), mask=hit)
                plgpu.atomic_add(gc6, (k,), hw * dv_c6 * dc6_dc6_b, mask=hit)
                de = de + hartree * (w * dvr + dw * v)
            fr = jnp.where(hit, de / r, 0.0)
            fx, fy, fz = fr * dx, fr * dy, fr * dz
            plgpu.atomic_add(fw_o[0], (k,), -fx, mask=hit)
            plgpu.atomic_add(fw_o[1], (k,), -fy, mask=hit)
            plgpu.atomic_add(fw_o[2], (k,), -fz, mask=hit)
            return (e_a, gq_a, gal_a, gc6_a,
                    (fw[0] + jnp.sum(fx), fw[1] + jnp.sum(fy), fw[2] + jnp.sum(fz),
                     fw[3] + 2.0 * jnp.sum(fx * dx), fw[4] + 2.0 * jnp.sum(fy * dy), fw[5] + 2.0 * jnp.sum(fz * dz)))

        s0 = jnp.zeros((), dt)
        e_a, gq_a, gal_a, gc6_a, fw = lax.fori_loop(
            0, E._cdiv(n_use, BL_LR), pairs, (s0, s0, s0, s0, (s0,) * E.NFW))
        plgpu.debug_barrier()
        plgpu.atomic_add(energy, (wi,), e_a)
        plgpu.atomic_add(gq, (wi,), gq_a)
        plgpu.atomic_add(gal, (wi,), gal_a)
        plgpu.atomic_add(gc6, (wi,), gc6_a)
        for j in range(E.NFW):
            plgpu.atomic_add(fw_o[j], (wi,), fw[j])
        return jnp.maximum(most_seen, nh).astype(jnp.int32)

    most[pid] = lax.fori_loop(0, E._cdiv(N - pid, nprog), atom, jnp.int32(0))


def _lr_cell_newton_kernel(px_o, py_o, pz_o, q_o, al_o, c6_o, cell_start,
                           phi_v, phi_d, c6lr_v, c6lr_d, lrs, boxl,
                           e_in, gq_in, gal_in, gc6_in, fw_in,
                           energy, gq, gal, gc6, fw_o,
                           *, NX, NY, NZ, KC, ELEC, DISP, DPME, FAR, EL_SWITCH, DISP_SWITCH, BT=8):
    """Wave 2 cell-aligned [BT, BT] Newton's 3rd law LR kernel (zero scratch, sphere-clipped,
    100% portable NVIDIA + AMD ROCm). 1 program per cell c; visits only j > i in sphere-clipped
    neighbor cells with row_end >= c."""
    cid = E._i32(pl.program_id(0))
    c_start = cell_start[cid]
    c_end = cell_start[cid + 1]

    @pl.when(c_start < c_end)
    def _do_cell():
        cx = E._rem(cid, NX)
        t_y = E._div(cid, NX)
        cy = E._rem(t_y, NY)
        cz = E._div(t_y, NY)

        rc, phs, phn, ke = lrs[0], lrs[1], lrs[2], lrs[3]
        dstart, gsc, fs = lrs[4], lrs[5], lrs[6]
        Lx, Ly, Lz = boxl[0], boxl[1], boxl[2]
        hartree, bohr = lrs[7], lrs[8]
        reach2 = lrs[9] * lrs[9]
        rtab = lrs[10]
        dt = rc.dtype
        sx = (Lx / NX).astype(dt)
        sy = (Ly / NY).astype(dt)
        sz = (Lz / NZ).astype(dt)
        b0, b1, b2, b3 = (jnp.asarray(v, dt) for v in (-0.00433008, 0.24428889, 0.04125273, -0.00078893))
        p0 = jnp.asarray(5.08, dt)
        ar = jnp.arange(BT, dtype=jnp.int32)
        W = 2 * KC + 1

        def chunk_i(ti, carry_i):
            i0_c = c_start + ti * BT
            ii = (i0_c + ar).astype(jnp.int32)
            mi = ii < c_end
            axi = plgpu.load(px_o.at[ii], mask=mi, other=0.0)
            ayi = plgpu.load(py_o.at[ii], mask=mi, other=0.0)
            azi = plgpu.load(pz_o.at[ii], mask=mi, other=0.0)
            qi = plgpu.load(q_o.at[ii], mask=mi, other=0.0)
            ali = plgpu.load(al_o.at[ii], mask=mi, other=1.0)
            c6i = plgpu.load(c6_o.at[ii], mask=mi, other=1.0)

            def row_fn(rk, acc):
                dz_o = E._div(rk, W) - KC
                dy_o = E._rem(rk, W) - KC
                gz_ = jnp.maximum(jnp.abs(dz_o) - 1, 0).astype(dt) * sz
                gy_ = jnp.maximum(jnp.abs(dy_o) - 1, 0).astype(dt) * sy
                g2 = gy_ * gy_ + gz_ * gz_
                zc = E._rem(cz + dz_o + NZ, NZ)
                yc = E._rem(cy + dy_o + NY, NY)
                row = (zc * NY + yc) * NX
                row_ok = (g2 < reach2) & ((row + NX - 1) >= cid)

                def do_row(acc):
                    dx_max = jnp.minimum(
                        jnp.int32(KC),
                        jnp.floor(jnp.sqrt(jnp.maximum(reach2 * 1.0001 - g2, 0.0)) / sx).astype(jnp.int32) + 1)
                    lo = cx - dx_max
                    hi = cx + dx_max

                    def part_fn(part, acc):
                        zero = lo * 0
                        c0 = jnp.where(part == 0, jnp.maximum(lo, zero),
                                       jnp.where(lo < 0, lo + NX, jnp.where(hi >= NX, zero, zero + 1)))
                        c1 = jnp.where(part == 0, jnp.minimum(hi, zero + NX - 1),
                                       jnp.where(lo < 0, zero + NX - 1, jnp.where(hi >= NX, hi - NX, zero)))
                        s = cell_start[row + c0]
                        e = jnp.where(c1 >= c0, cell_start[row + jnp.maximum(c1, c0 - 1) + 1], s)
                        s = jnp.maximum(s, i0_c + 1)
                        e = jnp.maximum(e, s)

                        def tile_j(tj, acc):
                            jj = (s + tj * BT + ar).astype(jnp.int32)
                            mj = jj < e
                            axj = plgpu.load(px_o.at[jj], mask=mj, other=0.0)
                            ayj = plgpu.load(py_o.at[jj], mask=mj, other=0.0)
                            azj = plgpu.load(pz_o.at[jj], mask=mj, other=0.0)
                            dx = E._min_image(axj[None, :] - axi[:, None], Lx).astype(dt)
                            dy = E._min_image(ayj[None, :] - ayi[:, None], Ly).astype(dt)
                            dz = E._min_image(azj[None, :] - azi[:, None], Lz).astype(dt)
                            r2 = dx * dx + dy * dy + dz * dz
                            hit = mi[:, None] & mj[None, :] & (jj[None, :] > ii[:, None]) & (r2 < reach2) & (r2 > 0.0)

                            def do_block(acc):
                                e_i, gq_i, gal_i, gc6_i, fx_i, fy_i, fz_i, vx_i, vy_i, vz_i = acc
                                r = jnp.sqrt(jnp.where(hit, r2, reach2 * 0.25))
                                de = jnp.zeros_like(r)
                                ti_t, tu = E._table_coords(jnp.minimum(r, rtab) if FAR else r, phs, phn, column=False)
                                if ELEC:
                                    qj = plgpu.load(q_o.at[jj], mask=mj, other=0.0)
                                    f0 = plgpu.load(phi_v.at[ti_t], mask=hit, other=0.0)
                                    f1 = plgpu.load(phi_v.at[ti_t + 1], mask=hit, other=0.0)
                                    d0 = plgpu.load(phi_d.at[ti_t], mask=hit, other=0.0)
                                    d1 = plgpu.load(phi_d.at[ti_t + 1], mask=hit, other=0.0)
                                    u2 = tu * tu
                                    u3 = u2 * tu
                                    phi = ((2.0 * u3 - 3.0 * u2 + 1.0) * f0 + (3.0 * u2 - 2.0 * u3) * f1
                                           + phs * ((u3 - 2.0 * u2 + tu) * d0 + (u3 - u2) * d1))
                                    dphi = ((6.0 * u2 - 6.0 * tu) * (f0 - f1) / phs
                                            + (3.0 * u2 - 4.0 * tu + 1.0) * d0 + (3.0 * u2 - 2.0 * tu) * d1)
                                    if FAR:
                                        far_phi, far_dphi = E._far_field(r, rc, EL_SWITCH)
                                        phi = jnp.where(r > rtab, far_phi, phi)
                                        dphi = jnp.where(r > rtab, far_dphi, dphi)
                                    ke_phi = jnp.where(hit, ke * phi, 0.0)
                                    qij = qi[:, None] * qj[None, :]
                                    e_el = 0.5 * ke_phi * qij
                                    e_i = e_i + jnp.sum(e_el, axis=1)
                                    plgpu.atomic_add(energy, (jj,), jnp.sum(e_el, axis=0), mask=mj)
                                    gq_i = gq_i + jnp.sum(ke_phi * qj[None, :], axis=1)
                                    plgpu.atomic_add(gq, (jj,), jnp.sum(ke_phi * qi[:, None], axis=0), mask=mj)
                                    de = de + ke * qij * dphi
                                if DISP:
                                    alj = plgpu.load(al_o.at[jj], mask=mj, other=1.0)
                                    c6j = plgpu.load(c6_o.at[jj], mask=mj, other=1.0)
                                    al_a = ali[:, None]
                                    c6_a = c6i[:, None]
                                    al_b = alj[None, :]
                                    c6_b = c6j[None, :]
                                    den = al_a * al_a * c6_b + al_b * al_b * c6_a
                                    c6p = 2.0 * c6_a * c6_b * al_a * al_b / den
                                    dc6_dal_a = (2.0 * c6_a * c6_b * al_b - c6p * 2.0 * al_a * c6_b) / den
                                    dc6_dal_b = (2.0 * c6_a * c6_b * al_a - c6p * 2.0 * al_b * c6_a) / den
                                    dc6_dc6_a = (2.0 * c6_b * al_a * al_b - c6p * al_b * al_b) / den
                                    dc6_dc6_b = (2.0 * c6_a * al_a * al_b - c6p * al_a * al_a) / den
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
                                    w, dw = E._switch(r, dstart, rc) if DISP_SWITCH else (1.0, 0.0)
                                    hw = jnp.where(hit, hartree * w, 0.0)
                                    g6a = hw * dv_c6 * dc6_dc6_a
                                    g6b = hw * dv_c6 * dc6_dc6_b
                                    if DPME:
                                        c6g = jnp.sqrt(jnp.maximum(c6_a * c6_b, 0.0))
                                        lf0 = plgpu.load(c6lr_v.at[ti_t], mask=hit, other=0.0)
                                        lf1 = plgpu.load(c6lr_v.at[ti_t + 1], mask=hit, other=0.0)
                                        ld0 = plgpu.load(c6lr_d.at[ti_t], mask=hit, other=0.0)
                                        ld1 = plgpu.load(c6lr_d.at[ti_t + 1], mask=hit, other=0.0)
                                        u2d = tu * tu
                                        u3d = u2d * tu
                                        lr6 = ((2.0 * u3d - 3.0 * u2d + 1.0) * lf0 + (3.0 * u2d - 2.0 * u3d) * lf1
                                               + phs * ((u3d - 2.0 * u2d + tu) * ld0 + (u3d - u2d) * ld1))
                                        dlr6 = ((6.0 * u2d - 6.0 * tu) * (lf0 - lf1) / phs
                                                + (3.0 * u2d - 4.0 * tu + 1.0) * ld0 + (3.0 * u2d - 2.0 * tu) * ld1)
                                        v = v + c6g * lr6
                                        dvr = dvr + c6g * dlr6
                                        hl = hw * lr6 * c6g
                                        g6a = g6a + hl * jnp.where(c6_a > 0.0, 0.5 / jnp.where(c6_a > 0.0, c6_a, 1.0), 0.0)
                                        g6b = g6b + hl * jnp.where(c6_b > 0.0, 0.5 / jnp.where(c6_b > 0.0, c6_b, 1.0), 0.0)
                                    shared_al = 0.5 * (dv_gam * dgam + dv_p * dp)
                                    e_dp = 0.5 * hw * v
                                    e_i = e_i + jnp.sum(e_dp, axis=1)
                                    plgpu.atomic_add(energy, (jj,), jnp.sum(e_dp, axis=0), mask=mj)
                                    gal_i = gal_i + jnp.sum(hw * (dv_c6 * dc6_dal_a + shared_al), axis=1)
                                    gc6_i = gc6_i + jnp.sum(g6a, axis=1)
                                    plgpu.atomic_add(gal, (jj,), jnp.sum(hw * (dv_c6 * dc6_dal_b + shared_al), axis=0), mask=mj)
                                    plgpu.atomic_add(gc6, (jj,), jnp.sum(g6b, axis=0), mask=mj)
                                    de = de + hartree * (w * dvr + dw * v)
                                fr = jnp.where(hit, de / r, 0.0)
                                fx = fr * dx
                                fy = fr * dy
                                fz = fr * dz
                                fx_i = fx_i + jnp.sum(fx, axis=1)
                                fy_i = fy_i + jnp.sum(fy, axis=1)
                                fz_i = fz_i + jnp.sum(fz, axis=1)
                                vx_i = vx_i + 2.0 * jnp.sum(fx * dx, axis=1)
                                vy_i = vy_i + 2.0 * jnp.sum(fy * dy, axis=1)
                                vz_i = vz_i + 2.0 * jnp.sum(fz * dz, axis=1)
                                plgpu.atomic_add(fw_o[0], (jj,), -jnp.sum(fx, axis=0), mask=mj)
                                plgpu.atomic_add(fw_o[1], (jj,), -jnp.sum(fy, axis=0), mask=mj)
                                plgpu.atomic_add(fw_o[2], (jj,), -jnp.sum(fz, axis=0), mask=mj)
                                return e_i, gq_i, gal_i, gc6_i, fx_i, fy_i, fz_i, vx_i, vy_i, vz_i
                            return lax.cond(jnp.sum(hit.astype(jnp.int32)) > 0, do_block, lambda a: a, acc)
                        return lax.fori_loop(0, E._cdiv(e - s, BT), tile_j, acc)
                    return lax.fori_loop(0, 2, part_fn, acc)
                return lax.cond(row_ok, do_row, lambda a: a, acc)

            z = jnp.zeros((BT,), dt)
            e_i, gq_i, gal_i, gc6_i, fx_i, fy_i, fz_i, vx_i, vy_i, vz_i = lax.fori_loop(
                0, W * W, row_fn, (z, z, z, z, z, z, z, z, z, z))
            plgpu.atomic_add(energy, (ii,), e_i, mask=mi)
            plgpu.atomic_add(gq, (ii,), gq_i, mask=mi)
            plgpu.atomic_add(gal, (ii,), gal_i, mask=mi)
            plgpu.atomic_add(gc6, (ii,), gc6_i, mask=mi)
            plgpu.atomic_add(fw_o[0], (ii,), fx_i, mask=mi)
            plgpu.atomic_add(fw_o[1], (ii,), fy_i, mask=mi)
            plgpu.atomic_add(fw_o[2], (ii,), fz_i, mask=mi)
            plgpu.atomic_add(fw_o[3], (ii,), vx_i, mask=mi)
            plgpu.atomic_add(fw_o[4], (ii,), vy_i, mask=mi)
            plgpu.atomic_add(fw_o[5], (ii,), vz_i, mask=mi)
            return carry_i
        lax.fori_loop(0, E._cdiv(c_end - c_start, BT), chunk_i, jnp.int32(0))


# =========================================================================== #
# Driver helper attached to FlashSO3LR when running Pallas-Triton
# =========================================================================== #
def should_use_pair(eng):
    """Whether pair-tiled Wst Pallas fits and applies for this FlashSO3LR engine."""
    flag = os.environ.get("SO3LR_PALLAS_PAIR", "auto").strip().lower()
    if flag in ("0", "false", "no", "off"):
        return False
    if eng.dtype != jnp.float32 or eng.P != 1 or eng.images or eng.staged:
        return False
    if eng.split or eng.blocks or not eng.keep_attention or eng.tile < eng.n:
        return False
    if flag in ("1", "true", "yes", "on"):
        return True
    # Check memory budget: Wst1+Wst2 per active attention layer in float32 must fit in <= 35% of free GPU RAM
    n_att = eng.statics["num_layers"] - (1 if eng._l0 is not None else 0)
    if n_att <= 0:
        return False
    pmax = max(1, eng.n * eng.K // 2)
    need_bytes = pmax * (n_att * (2 * eng.F + 4 * eng.nh) + 10) * 4
    try:
        stats = jax.local_devices()[0].memory_stats() or {}
        avail = stats.get("bytes_limit", 0) - stats.get("bytes_in_use", 0)
        if avail > 0 and need_bytes > 0.35 * avail:
            return False
    except Exception:
        pass
    return True


class PallasPair:
    """Pair-tiled Pallas-Triton attention driver (works on both NVIDIA and AMD ROCm)."""

    def __init__(self, eng):
        self.eng = eng
        self.mode = "fp16" if getattr(eng, "_pallas_fast_mode", pallas_precision() == "fast") else "tf32x3"
        self.scal_sub = eng.scal.at[1].multiply(TABLE_SUB).at[2].divide(TABLE_SUB)
        self.tables_sub = [[t[::TABLE_SUB] for t in ts] for ts in eng.tables]
        self._pp = None
        self._wst = {}

    def prep(self, pos3, nbr, cnt):
        eng = self.eng
        n, K, dt = eng.n, eng.K, eng.dtype
        pmax = max(1, n * K // 2)
        cm = jnp.minimum(cnt, K)
        m_lt = (jnp.arange(K, dtype=jnp.int32)[None, :] < cm[:, None]) & (nbr > jnp.arange(n, dtype=jnp.int32)[:, None])
        c_lt = jnp.sum(m_lt, axis=1, dtype=jnp.int32)
        off = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(c_lt, dtype=jnp.int32)])
        shp = jax.ShapeDtypeStruct
        warps = E._warps(2)
        progs, app = eng._row_grid(warps)
        r0 = eng._row_arg()
        pa, pb, uxp, uyp, uzp, rp, rtp, drtp, cep, dcep, pidx = pl.pallas_call(
            partial(_pair_prep_kernel, K=K, ZMAX=eng.zmax, PMAX=pmax, N=eng.nl, APP=app, BE=32),
            grid=(progs,), compiler_params=E._cp(warps),
            out_shape=(shp((pmax,), jnp.int32), shp((pmax,), jnp.int32),
                       shp((pmax,), dt), shp((pmax,), dt), shp((pmax,), dt), shp((pmax,), dt),
                       shp((pmax,), dt), shp((pmax,), dt), shp((pmax,), dt), shp((pmax,), dt),
                       shp((n, K), jnp.int32)),
        )(*pos3, nbr, cnt, off, eng.z, eng.rmin, self.scal_sub, eng._box(pos3[0]), r0)
        pidx = pl.pallas_call(
            partial(_pair_rev_pidx_kernel, K=K, PMAX=pmax, N=eng.nl, APP=app, BE=32),
            grid=(progs,), compiler_params=E._cp(warps),
            out_shape=shp((n, K), jnp.int32),
            input_output_aliases={5: 0},
        )(nbr, cnt, off, pb, r0, pidx)
        npairs = jnp.minimum(off[-1:], jnp.asarray([pmax], jnp.int32))
        self._pp = (pa, pb, uxp, uyp, uzp, rp, rtp, drtp, cep, dcep, pidx, npairs, pmax)
        self._wst = {}

    def attend(self, li, x_l, ev_l, pos3, nbr, cnt):
        eng = self.eng
        n, F, G, NH, M, MP, dt = eng.n, eng.F, eng.G, eng.nh, eng.M, eng.MP, eng.dtype
        pa, pb, uxp, uyp, uzp, rp, rtp, drtp, cep, dcep, pidx, npairs, pmax = self._pp
        p = eng.params[f"layers_{li}"]["attention_block"]
        sf = lambda nm, k: p[f"{nm}_layer_{k}"]
        t1v, t1d, t2v, t2d = self.tables_sub[li]
        q1, k1, v1, q2, k2 = eng._projections(li, x_l, (0, 1, 2, 3, 4))
        x1 = eng._x_in(li, x_l, eng.elem)
        ev1 = ev_l + 0.0
        shp = jax.ShapeDtypeStruct

        bp = 64
        ng = (pmax + bp - 1) // bp
        w_pair = E._warps(4)
        dt_wst = jnp.float16 if self.mode == "fp16" else dt
        s_pair, wst1, wst2 = pl.pallas_call(
            partial(_att_pair_fwd_wst_kernel, G=G, ND=NH, MP=MP, NH=NH, BP=bp, MODE=self.mode),
            grid=(ng,), compiler_params=E._cp(w_pair),
            out_shape=(shp((pmax, 4 * NH), dt), shp((pmax, F), dt_wst), shp((pmax, F), dt_wst)),
        )(q1, k1, q2, k2, ev_l, pa, pb, rtp, t1v, t1d, t2v, t2d,
          sf("spherical_filter1", 1)["kernel"], sf("spherical_filter1", 1)["bias"],
          sf("spherical_filter1", 2)["kernel"], sf("spherical_filter1", 2)["bias"],
          sf("spherical_filter2", 1)["kernel"], sf("spherical_filter2", 1)["bias"],
          sf("spherical_filter2", 2)["kernel"], sf("spherical_filter2", 2)["bias"],
          eng.mdeg, eng.cdeg, self.scal_sub, npairs)

        be_m = 16 if NH == 8 else 32
        w_m = E._warps(4 if NH == 8 else 2)
        progs, app = eng._row_grid(w_m)
        x1, ev1 = pl.pallas_call(
            partial(_att_msg_kernel, G=G, NH=NH, MP=MP, YS=eng.ys, N=eng.nl, APP=app, BE=be_m),
            grid=(progs,), compiler_params=E._cp(w_m),
            out_shape=(shp((n, F), dt), shp((n, M), dt)),
            input_output_aliases={10: 0, 11: 1},
        )(v1, s_pair, uxp, uyp, uzp, cep, nbr, cnt, pidx, eng.mdeg, x1, ev1, eng._row_arg())
        self._wst[li] = (s_pair, wst1, wst2, (q1, k1, v1, q2, k2))
        return x1, ev1

    def attention_backward(self, li, x_l, ev, pos3, nbr, cnt, gdx, gdev, g_ev, f3):
        eng = self.eng
        n, F, G, NH, M, MP, dt = eng.n, eng.F, eng.G, eng.nh, eng.M, eng.MP, eng.dtype
        pa, pb, uxp, uyp, uzp, rp, rtp, drtp, cep, dcep, pidx, npairs, pmax = self._pp
        s_pair, wst1, wst2, qkv = self._wst.pop(li)
        p = eng.params[f"layers_{li}"]["attention_block"]
        sf = lambda nm, k: p[f"{nm}_layer_{k}"]
        t1v, t1d, t2v, t2d = self.tables_sub[li]
        q1, k1, v1, q2, k2 = qkv
        shp = jax.ShapeDtypeStruct

        bp_b = 32 if NH == 8 else 64
        ng_b = (pmax + bp_b - 1) // bp_b
        w_pair = E._warps(4)
        # In Triton on Hopper, tf32x3 lowers faster AND more accurately than tf32 in the fused bwd kernel
        bwd_mode = "tf32x3" if self.mode == "tf32" else self.mode
        gs_pair, g_ev, fw = pl.pallas_call(
            partial(_att_bwd_pair_both_zerospill, G=G, ND=NH, MP=MP, NH=NH, YS=eng.ys, BP=bp_b, MODE=bwd_mode),
            grid=(ng_b,), compiler_params=E._cp(w_pair),
            out_shape=(shp((pmax, 4 * NH), dt), shp((n, M), dt), (shp((n,), dt),) * E.NFW),
            input_output_aliases={34: 1, **{35 + k: 2 + k for k in range(E.NFW)}},
        )(q1, k1, v1, q2, k2, ev, gdx, gdev, s_pair, pa, pb, uxp, uyp, uzp, rp, rtp, drtp, cep, dcep,
          t1v, t1d, t2v, t2d,
          sf("spherical_filter1", 1)["kernel"], sf("spherical_filter1", 1)["bias"], sf("spherical_filter1", 2)["kernel"],
          sf("spherical_filter2", 1)["kernel"], sf("spherical_filter2", 1)["bias"], sf("spherical_filter2", 2)["kernel"],
          eng.mdeg, eng.cdeg, eng.par, self.scal_sub, npairs,
          g_ev, tuple(f3))

        be_g = 32
        w_g = E._warps(2)
        progs, app = eng._row_grid(w_g)
        if NH >= 8:
            gq1, gk1, gv1, gq2, gk2 = pl.pallas_call(
                partial(_att_bwd_gather_head_kernel, G=G, NH=NH, N=eng.nl, APP=app, BE=be_g),
                grid=(progs, NH), compiler_params=E._cp(w_g),
                out_shape=(shp((n, F), dt),) * 5,
            )(q1, k1, gdx, q2, k2, s_pair, gs_pair, cep, wst1, wst2, nbr, cnt, pidx, eng._row_arg())
        else:
            gq1, gk1, gv1, gq2, gk2 = pl.pallas_call(
                partial(_att_bwd_gather_kernel, G=G, NH=NH, N=eng.nl, APP=app, BE=be_g),
                grid=(progs,), compiler_params=E._cp(w_g),
                out_shape=(shp((n, F), dt),) * 5,
            )(q1, k1, gdx, q2, k2, s_pair, gs_pair, cep, wst1, wst2, nbr, cnt, pidx, eng._row_arg())

        if li > 0:
            xt = eng._x_in(li, x_l, eng.elem)
            _, vjp = jax.vjp(lambda xx: eng._project(li, xx), xt)
            (gx,) = vjp([gq1, gk1, gv1, gq2, gk2])
            g_xin = gdx + gx
        else:
            g_xin = jnp.zeros((), dt)
        return (g_xin, g_ev, *fw)


def lr_newton(eng, pos3, grid, q, a0, c6, e_atom, f3):
    """Run Newton's 3rd law portable Pallas LR kernel (PAIR_SUB=8, cell-ordered).
    Uses zero-scratch cell-aligned [8x8] tile Newton LR when min(nc) >= 2*kc+1."""
    n, dt = eng.n, eng.dtype
    order, cell_start, cell_of = grid
    px_o, py_o, pz_o = pos3[0][order], pos3[1][order], pos3[2][order]
    z_o = eng.z[order] - 1
    al_t_o = eng.alphas[z_o]
    c6_t_o = eng.c6tab[z_o]
    al_o = al_t_o * a0[order]
    c6_o = c6_t_o * c6[order]
    q_o = q[order]
    lrs_sub = eng.lrs.at[1].multiply(PAIR_SUB).at[2].divide(PAIR_SUB)
    phi_vs, phi_ds = eng.phi_v[::PAIR_SUB], eng.phi_d[::PAIR_SUB]
    c6lr_vs = eng.c6lr_v[::PAIR_SUB] if eng.pme_disp is not None else eng.c6lr_v
    c6lr_ds = eng.c6lr_d[::PAIR_SUB] if eng.pme_disp is not None else eng.c6lr_d
    z1 = jnp.zeros((n,), dt)
    fwz = tuple(jnp.zeros((n,), dt) for _ in range(E.NFW))
    shp = jax.ShapeDtypeStruct
    ncell = eng.nc[0] * eng.nc[1] * eng.nc[2]
    if min(eng.nc) >= 2 * eng.kc + 1 and ncell <= 262144:
        eo, gqo, galo, gc6o, fwo = pl.pallas_call(
            partial(_lr_cell_newton_kernel, NX=eng.nc[0], NY=eng.nc[1], NZ=eng.nc[2], KC=eng.kc,
                    ELEC=eng.elec, DISP=eng.disp, DPME=eng.pme_disp is not None,
                    FAR=eng.r_tab < eng.reach, EL_SWITCH=eng.reach > 0.45 * eng.rc_lr,
                    DISP_SWITCH=eng.reach > eng.rc_lr - eng.statics["dispersion_energy_cutoff_lr_damping"],
                    BT=8),
            grid=(ncell,), compiler_params=E._cp(E._warps(1)),
            out_shape=(shp((n,), dt),) * 4 + ((shp((n,), dt),) * E.NFW,),
            input_output_aliases={13: 0, 14: 1, 15: 2, 16: 3, **{17 + k: 4 + k for k in range(E.NFW)}},
        )(px_o, py_o, pz_o, q_o, al_o, c6_o, cell_start, phi_vs, phi_ds, c6lr_vs, c6lr_ds, lrs_sub, eng._box(pos3[0]),
          z1 + 0.0, z1 + 0.0, z1 + 0.0, z1 + 0.0, fwz)
        most_out = jnp.zeros((), jnp.int32)
    else:
        co_o = cell_of[order]
        nprog = min(eng.lr_programs, eng.nl)
        scratch = jnp.zeros((nprog, eng.maxh), jnp.int32)
        eo, gqo, galo, gc6o, fwo, _, most = pl.pallas_call(
            partial(_lr_newton_kernel, N=eng.nl, NX=eng.nc[0], NY=eng.nc[1], NZ=eng.nc[2], KC=eng.kc,
                    MAXH=eng.maxh, ELEC=eng.elec, DISP=eng.disp, FAR=eng.r_tab < eng.reach,
                    EL_SWITCH=eng.reach > 0.45 * eng.rc_lr,
                    DISP_SWITCH=eng.reach > eng.rc_lr - eng.statics["dispersion_energy_cutoff_lr_damping"],
                    BL_LR=E.BL),
            grid=(nprog,), compiler_params=E._cp(2),
            out_shape=(shp((n,), dt),) * 4 + ((shp((n,), dt),) * E.NFW,
                                              shp((nprog, eng.maxh), jnp.int32), shp((nprog,), jnp.int32)),
            input_output_aliases={13: 0, 14: 1, 15: 2, 16: 3, **{17 + k: 4 + k for k in range(E.NFW)}, 11: 4 + E.NFW},
        )(px_o, py_o, pz_o, q_o, al_o, c6_o, cell_start, co_o, phi_vs, phi_ds, lrs_sub, scratch, eng._box(pos3[0]),
          z1 + 0.0, z1 + 0.0, z1 + 0.0, z1 + 0.0, fwz)
        most_out = jnp.max(most)
    e_out = e_atom.at[order].add(eo, unique_indices=True)
    gq_out = jnp.zeros_like(q).at[order].set(gqo, unique_indices=True)
    ga0_out = jnp.zeros_like(a0).at[order].set(galo * al_t_o, unique_indices=True)
    gc6_out = jnp.zeros_like(c6).at[order].set(gc6o * c6_t_o, unique_indices=True)
    fw_out = tuple(f.at[order].add(fo, unique_indices=True) for f, fo in zip(f3, fwo))
    return e_out, gq_out, ga0_out, gc6_out, fw_out, most_out


# =========================================================================== #
# Portable Pallas-Triton Fused 4-Point Lagrange PME Spread & Gather (NVIDIA + AMD ROCm)
# =========================================================================== #
def _pme_lag4_triton(u, n):
    dn = jnp.asarray(n, u.dtype)
    uw = u - dn * jnp.floor(u / dn)
    i0 = jnp.floor(uw)
    x = (uw - (i0 + 0.5)).astype(jnp.float32)
    x2 = x * x
    x3 = x2 * x
    inv48 = jnp.float32(1.0 / 48.0)
    w = (
        (-3.0 + 2.0 * x + 12.0 * x2 - 8.0 * x3) * inv48,
        (27.0 - 54.0 * x - 12.0 * x2 + 24.0 * x3) * inv48,
        (27.0 + 54.0 * x - 12.0 * x2 - 24.0 * x3) * inv48,
        (-3.0 - 2.0 * x + 12.0 * x2 + 8.0 * x3) * inv48,
    )
    dw = (
        (2.0 + 24.0 * x - 24.0 * x2) * inv48,
        (-54.0 - 24.0 * x + 72.0 * x2) * inv48,
        (54.0 - 24.0 * x - 72.0 * x2) * inv48,
        (-2.0 + 24.0 * x + 24.0 * x2) * inv48,
    )
    i0i = jnp.clip(i0.astype(jnp.int32), 0, n - 1)
    idx = tuple(E._rem(i0i + k - 1 + n, n) for k in range(4))
    return idx, w, dw


def _pme_spread_kernel(px, py, pz, w_in, box, rho_in, rho_out, *, N, N0, N1, N2, BA=128):
    pid = E._i32(pl.program_id(0))
    ii = pid * BA + jnp.arange(BA, dtype=jnp.int32)
    m = ii < N
    wi = plgpu.load(w_in.at[ii], mask=m, other=0.0)
    sx = jnp.asarray(N0, px.dtype) / box[0]
    sy = jnp.asarray(N1, py.dtype) / box[1]
    sz = jnp.asarray(N2, pz.dtype) / box[2]
    ix, wx, _ = _pme_lag4_triton(plgpu.load(px.at[ii], mask=m, other=0.0) * sx, N0)
    iy, wy, _ = _pme_lag4_triton(plgpu.load(py.at[ii], mask=m, other=0.0) * sy, N1)
    iz, wz, _ = _pme_lag4_triton(plgpu.load(pz.at[ii], mask=m, other=0.0) * sz, N2)
    for a in range(4):
        wa = wi * wx[a]
        ra = ix[a] * N1
        for b in range(4):
            wab = wa * wy[b]
            rab = (ra + iy[b]) * N2
            for c in range(4):
                plgpu.atomic_add(rho_out, (rab + iz[c],), wab * wz[c], mask=m)


def _pme_gather_kernel(px, py, pz, pot, box, inv_v_p, phi_o, gx_o, gy_o, gz_o, *, M, N0, N1, N2, BA=128):
    pid = E._i32(pl.program_id(0))
    ii = pid * BA + jnp.arange(BA, dtype=jnp.int32)
    m = ii < M
    sx = jnp.asarray(N0, px.dtype) / box[0]
    sy = jnp.asarray(N1, py.dtype) / box[1]
    sz = jnp.asarray(N2, pz.dtype) / box[2]
    ix, wx, dx = _pme_lag4_triton(plgpu.load(px.at[ii], mask=m, other=0.0) * sx, N0)
    iy, wy, dy = _pme_lag4_triton(plgpu.load(py.at[ii], mask=m, other=0.0) * sy, N1)
    iz, wz, dz = _pme_lag4_triton(plgpu.load(pz.at[ii], mask=m, other=0.0) * sz, N2)
    s_phi = jnp.zeros((BA,), jnp.float32)
    s_gx = jnp.zeros((BA,), jnp.float32)
    s_gy = jnp.zeros((BA,), jnp.float32)
    s_gz = jnp.zeros((BA,), jnp.float32)
    for a in range(4):
        bx = jnp.zeros((BA,), jnp.float32)
        by = jnp.zeros((BA,), jnp.float32)
        bz = jnp.zeros((BA,), jnp.float32)
        ra = ix[a] * N1
        for b in range(4):
            rab = (ra + iy[b]) * N2
            g0 = plgpu.load(pot.at[rab + iz[0]], mask=m, other=0.0)
            g1 = plgpu.load(pot.at[rab + iz[1]], mask=m, other=0.0)
            g2 = plgpu.load(pot.at[rab + iz[2]], mask=m, other=0.0)
            g3 = plgpu.load(pot.at[rab + iz[3]], mask=m, other=0.0)
            p0 = wz[0] * g0 + wz[1] * g1 + wz[2] * g2 + wz[3] * g3
            pz_v = dz[0] * g0 + dz[1] * g1 + dz[2] * g2 + dz[3] * g3
            bx = bx + wy[b] * p0
            by = by + dy[b] * p0
            bz = bz + wy[b] * pz_v
        s_phi = s_phi + wx[a] * bx
        s_gx = s_gx + dx[a] * bx
        s_gy = s_gy + wx[a] * by
        s_gz = s_gz + wx[a] * bz
    inv_v = inv_v_p[0]
    plgpu.store(phi_o.at[ii], s_phi * inv_v, mask=m)
    plgpu.store(gx_o.at[ii], s_gx * (sx.astype(jnp.float32) * inv_v), mask=m)
    plgpu.store(gy_o.at[ii], s_gy * (sy.astype(jnp.float32) * inv_v), mask=m)
    plgpu.store(gz_o.at[ii], s_gz * (sz.astype(jnp.float32) * inv_v), mask=m)


def pme_spread_pallas(pos3, w, L, shape):
    n = pos3[0].shape[0]
    n0, n1, n2 = (int(v) for v in shape)
    ba = 128
    box = jnp.stack([jnp.asarray(L[k], pos3[0].dtype) for k in range(3)])
    rho0 = jnp.zeros((n0 * n1 * n2,), jnp.float32)
    return pl.pallas_call(
        partial(_pme_spread_kernel, N=n, N0=n0, N1=n1, N2=n2, BA=ba),
        grid=((n + ba - 1) // ba,), compiler_params=E._cp(E._warps(4)),
        out_shape=jax.ShapeDtypeStruct((n0 * n1 * n2,), jnp.float32),
        input_output_aliases={5: 0},
    )(pos3[0], pos3[1], pos3[2], w.astype(jnp.float32), box, rho0)


def pme_gather_pallas(at, pot, L, shape, inv_v):
    m = at[0].shape[0]
    n0, n1, n2 = (int(v) for v in shape)
    ba = 128
    box = jnp.stack([jnp.asarray(L[k], at[0].dtype) for k in range(3)])
    S = jax.ShapeDtypeStruct
    return pl.pallas_call(
        partial(_pme_gather_kernel, M=m, N0=n0, N1=n1, N2=n2, BA=ba),
        grid=((m + ba - 1) // ba,), compiler_params=E._cp(E._warps(4)),
        out_shape=(S((m,), jnp.float32),) * 4,
    )(at[0], at[1], at[2], pot.astype(jnp.float32), box, jnp.asarray(inv_v, jnp.float32).reshape(1))
