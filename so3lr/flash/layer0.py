"""Layer 0's attention on element-pair tables (the engine's ``layer0_tables``).

Layer 0 sees ev = 0 and x_in = x0[element] (the embedding: per element, for the system's
total charge and spin), so each of its attention scores is a function of the two
elements and the distance alone and can be tabulated once per element pair, following
Symmetrix (https://github.com/wcwitt/symmetrix):

    alpha_h(a, j) = cut(r) / n_avg * (C_h(e_a, e_j) + P_h(e_a, e_j, rt))
    C_h(e, f)     = sum_g q_hg(e) k_hg(f) c_hg          (the spherical filter at ev = 0: a constant)
    P_h(e, f, .)  = sum_g q_hg(e) k_hg(f) R_hg(.)       (the radial filter, the engine's Hermite table)

and likewise beta for the degree channel (q2, k2, its filters). A cubic Hermite interpolant
is linear in its node values and derivatives, so the engine's radial tables contracted
over g give tables (one per element pair) that interpolate to the same values: layer 0's
energy, forces and dE/d(strain) are the engine's own to rounding (float64: 1e-12), with no
projections, no filter MLPs and nothing per pair. The messages are

    dx_a,h  = sum_f S_a,h,f v_h(f),   S_a,h,f = sum_{j of element f} alpha_h(a, j)
    dev_a,m = sum_j beta_{deg m}(a, j) Y_m(u_aj)

(S per atom, then a [T, F] product), and the backward takes, per atom, both directed edges of
each of its pairs (gather-only, deterministic: each atom writes only its own force and
per-axis virial sums), from P_a,f,h = sum_g dE/dx1_a,h,g v_h,g(f) and dE/dev1.

Kernels: Pallas-Triton (any precision), or with the engine's CUDA kernels on, CUDA
(``cuda/layer0.cu``: float32, one warp per atom, every sum a fixed-order shuffle reduction,
the tables on the CUDA kernels' coarser grid).
The tables are made with the engine, from its embedding of the system's elements.
"""
from __future__ import annotations

from functools import partial
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plgpu

from so3lr.flash import engine as E

MAX_ELEMENTS = 16             # elements a system may have for the tables (the CUDA kernels: built per power of two)
TABLE_SUB = 8                 # float32 subsampling (513 nodes for 4096 intervals, shared by Pallas and CUDA)
BE_L0, WARPS_L0 = 32, 2       # the Pallas kernels' edges per chunk and warps (the fastest measured)
HI = lax.Precision.HIGHEST


def problem(eng):
    """Why layer 0 cannot run on tables for this engine (None: it can)."""
    T = int(eng.x0_table.shape[0])
    if T > MAX_ELEMENTS:
        return f"{T} elements (the tables take at most {MAX_ELEMENTS})"
    return None


def ev_columns(degrees, ys):
    """((degree entry, ev column, harmonic component, parity), ...) of the model's ev columns."""
    out = []
    for e, (start, base) in enumerate(ys):
        d = int(degrees[e])
        out += [(e, start + i, base + i, float((-1) ** d)) for i in range(2 * d + 1)]
    return tuple(out)


def padded(T):
    """T elements rounded up to a power of two (at least 2): the Pallas forward's per-element
    rows (Triton reduces only those) and the CUDA kernels' build."""
    return max(2, 1 << (T - 1).bit_length())


def _col(x, hh, d):
    """Column d of a [BE, k] value (Pallas cannot slice values)."""
    return jnp.sum(jnp.where(hh[None, :] == d, x, 0.0), axis=1)


class _Edges(NamedTuple):
    """A chunk of an atom's edges: the neighbour and its element, the unit vector, distance,
    cutoff and its derivative, the floored distance's derivative, the table interval and
    the offset in it."""
    emask: jax.Array
    ok: jax.Array             # an edge inside the cutoff
    jj: jax.Array
    eb: jax.Array
    ux: jax.Array
    uy: jax.Array
    uz: jax.Array
    r: jax.Array
    ce: jax.Array
    dce: jax.Array
    drt: jax.Array
    i0: jax.Array
    u: jax.Array


def _atom_edges(a, px, py, pz, nbr, cnt, z, elem, rmin, scal, boxl, *, BE, KS, ZMAX):
    """(chunks, edges): atom a's neighbours in ``chunks`` chunks of BE, edges(c) chunk c's."""
    n_a = jnp.minimum(cnt[a], nbr.shape[1])
    spacing, n_int, rc = scal[1], scal[2], scal[3]
    ax, ay, az, za = px[a], py[a], pz[a], z[a]

    def edges(c):
        oe = c * BE + jnp.arange(BE)
        emask = oe < n_a
        jj, sh = E._edge(plgpu.load(nbr.at[a, oe], mask=emask, other=0), KS)
        ux, uy, uz, r, ce, dce = E._geometry(px, py, pz, jj, emask, ax, ay, az, boxl[0], boxl[1], boxl[2], rc, sh)
        rt, drt = E._floor(r, za, jj, emask, z, rmin, ZMAX)
        i0, u = E._table_coords(rt, spacing, n_int)
        eb = plgpu.load(elem.at[jj], mask=emask, other=0)
        return _Edges(emask, emask & (ce != 0.0), jj, eb, ux, uy, uz, r, ce, dce, drt, i0, u)
    return E._cdiv(n_a, BE), edges


def _term(tab, C, pidx, e, spacing, NH, NODES, deriv=False):
    """[alpha | beta] of edges e (element pairs pidx) before the cutoff and 1/n_avg: the
    constant plus the radial table (and its derivative in r)."""
    h2 = jnp.arange(2 * NH)
    row = pidx * NODES + e.i0
    dt = e.u.dtype

    def at(rr, off):
        return E._rows(tab, rr, off + h2, e.emask, dt)
    w = E._hermite(at(row, 0), at(row + 1, 0), at(row, 2 * NH), at(row + 1, 2 * NH), e.u, spacing, deriv)
    c = E._rows(C, pidx, h2, e.emask, dt)
    return (c + w[0], w[1]) if deriv else c + w


def _fwd_kernel(px, py, pz, nbr, cnt, z, elem, rmin, tab, C, scal, boxl, rows, S_out, dev_out,
                *, NH, T, TP, MP, M, ZMAX, NODES, COLS, BE, N, APP, KS):
    """Per atom: S[a, f, :] (alpha summed over the neighbours of element f) and dev[a]."""
    def atom(a):
        chunks, edges = _atom_edges(a, px, py, pz, nbr, cnt, z, elem, rmin, scal, boxl, BE=BE, KS=KS, ZMAX=ZMAX)
        inv_nc, spacing = scal[0], scal[1]
        dt = inv_nc.dtype
        k = E._consts(dt)
        mo = jnp.arange(MP)
        ea = elem[a]
        h2 = jnp.arange(2 * NH)

        def chunk(c, carry):
            accS, acc = carry
            e = edges(c)
            s = _term(tab, C, ea * T + e.eb, e, spacing, NH, NODES) * jnp.where(e.ok, e.ce * inv_nc, 0.0)[:, None]
            for f in range(T):
                accS = E._put_row(accS, f, jnp.sum(jnp.where((e.eb == f)[:, None], s, 0.0), axis=0))
            Yc = E._ylm_components(e.ux, e.uy, e.uz, k)
            bc = [_col(s, h2, NH + i) for i in range(NH)]
            acc = tuple(acc[i] + jnp.sum(bc[en] * Yc[cc]) for i, (en, m, cc, p) in enumerate(COLS))
            return accS, acc
        s0 = jnp.zeros((), dt)
        accS, acc = lax.fori_loop(0, chunks, chunk, (jnp.zeros((TP, 2 * NH), dt), (s0,) * len(COLS)))
        for f in range(T):                                   # alpha's half of each row
            plgpu.store(S_out.at[a, f * NH + h2], E._row(accS, f), mask=h2 < NH)
        dev = jnp.zeros((MP,), dt)
        for i, (en, m, cc, p) in enumerate(COLS):
            dev = jnp.where(mo == m, acc[i], dev)
        plgpu.store(dev_out.at[a, mo], dev, mask=mo < M)

    E._each_atom(rows, N, APP, atom)


def _bwd_kernel(px, py, pz, nbr, cnt, z, elem, rmin, tab, C, P, gdev, scal, fw_in, boxl, rows, fw_o,
                *, NH, T, TP, MP, M, ZMAX, NODES, COLS, BE, N, APP, KS):
    """Per atom: its force and per-axis virial sums from both directed edges of its pairs."""
    def atom(a):
        chunks, edges = _atom_edges(a, px, py, pz, nbr, cnt, z, elem, rmin, scal, boxl, BE=BE, KS=KS, ZMAX=ZMAX)
        inv_nc, spacing = scal[0], scal[1]
        dt = inv_nc.dtype
        k = E._consts(dt)
        mo = jnp.arange(MP)
        ea = elem[a]
        h2 = jnp.arange(2 * NH)
        hmask = (h2 < NH)[None, :]
        g_av = plgpu.load(gdev.at[a, mo], mask=mo < M, other=0.0)
        ga = [jnp.sum(jnp.where(mo == m, g_av, 0.0)) for (en, m, cc, p) in COLS]

        def chunk(c, fw):
            e = edges(c)
            jj, eb, m2 = e.jj, e.eb, e.emask[:, None]
            sc = jnp.where(e.ok, e.ce * inv_nc, 0.0)[:, None]
            dsc = jnp.where(e.ok, e.dce * inv_nc, 0.0)[:, None]
            dsr = jnp.where(e.ok, e.ce * inv_nc * e.drt, 0.0)[:, None]

            def term(pidx):
                """(value, d value / dr) of one directed edge's [alpha | beta]."""
                v, dw = _term(tab, C, pidx, e, spacing, NH, NODES, deriv=True)
                return v * sc, v * dsc + dw * dsr
            s1, ds1 = term(ea * T + eb)                     # a <- j (a the receiver)
            if T == 1:
                s2, ds2 = s1, ds1
            else:
                s2, ds2 = term(eb * T + ea)                 # j <- a
            Pa = plgpu.load(P.at[(jj * 0 + a)[:, None], (eb * NH)[:, None] + h2[None, :]], mask=m2 & hmask, other=0.0)
            Pj = plgpu.load(P.at[jj[:, None], (ea * NH + h2)[None, :]], mask=m2 & hmask, other=0.0)
            g_r = jnp.sum(Pa * ds1 + Pj * ds2, axis=1)
            ux, uy, uz, r = e.ux, e.uy, e.uz, e.r
            Yc = E._ylm_components(ux, uy, uz, k)
            b1 = [_col(s1, h2, NH + i) for i in range(NH)]
            b2 = [_col(s2, h2, NH + i) for i in range(NH)]
            zero = jnp.zeros_like(r)
            gb1, gb2, gY = [zero] * NH, [zero] * NH, [zero] * 24
            gj_all = plgpu.load(gdev.at[jj[:, None], mo[None, :]], mask=m2 & (mo < M)[None, :], other=0.0)
            for i, (en, m, cc, p) in enumerate(COLS):
                gj = _col(gj_all, mo, m)
                gb1[en] = gb1[en] + ga[i] * Yc[cc]
                gb2[en] = gb2[en] + p * gj * Yc[cc]            # Y_m(-u) = (-1)^l Y_m(u)
                gY[cc] = gY[cc] + ga[i] * b1[en] + p * gj * b2[en]
            for i in range(NH):
                g_r = g_r + gb1[i] * _col(ds1, h2, NH + i) + gb2[i] * _col(ds2, h2, NH + i)
            gx, gy, gz = E._ylm_vjp_cols(ux, uy, uz, gY)
            gu = gx * ux + gy * uy + gz * uz
            inv = jnp.where(e.emask, 1.0 / r, 0.0)
            fx = jnp.where(e.emask, g_r * ux + (gx - gu * ux) * inv, 0.0)
            fy = jnp.where(e.emask, g_r * uy + (gy - gu * uy) * inv, 0.0)
            fz = jnp.where(e.emask, g_r * uz + (gz - gu * uz) * inv, 0.0)
            return E._add_fw(fw, (fx, fy, fz), (r * ux, r * uy, r * uz))
        s0 = jnp.zeros((), dt)
        fw = lax.fori_loop(0, chunks, chunk, (s0,) * E.NFW)
        for o, i, v in zip(fw_o, fw_in, fw):
            o[a] = i[a] + v

    E._each_atom(rows, N, APP, atom)


class Layer0Tables:
    """Layer 0's attention of an engine on element-pair tables: ``forward`` -> (x1, ev1),
    ``backward`` -> the per-atom force and virial sums plus layer 0's terms."""

    def __init__(self, eng):
        self.eng = eng
        self.T = int(eng.x0_table.shape[0])
        self.TP = padded(self.T)
        self.NH = eng.nh
        self.nodes = eng.table_grid.size
        # contracted in float64 from the projections at full precision whatever the default
        with jax.default_matmul_precision("highest"):
            self._make()

    # ---- the tables ---------------------------------------------------------------
    def _make(self):
        eng = self.eng
        dt = eng.dtype
        p = eng.params["layers_0"]["attention_block"]
        T, NH, G = self.T, self.NH, eng.G
        # Float32 uses TABLE_SUB=8 (L2-resident and lower float32 Hermite derivative ripple,
        # built once and shared by Pallas and CUDA); float64 keeps full resolution.
        sub = TABLE_SUB if (dt == jnp.float32 and (eng.table_grid.size - 1) % TABLE_SUB == 0) else 1
        grid = eng.table_grid[::sub]
        nodes = grid.size
        self.sub = sub
        self.nodes = nodes
        self.scal = eng.scal.at[1].multiply(sub).at[2].divide(sub) if sub > 1 else eng.scal
        xt = eng._x_in(0, None, jnp.arange(T))
        self.x0 = jnp.asarray(xt, dt)                                   # [T, F]
        q1, k1, v1, q2, k2 = [np.asarray(o, np.float64).reshape(T, NH, G) for o in eng._project(0, xt)]
        self.v1 = jnp.asarray(v1, dt)                                   # [T, NH, G]

        def sf(name, k):
            return {kk: np.asarray(vv, np.float64) for kk, vv in p[f"{name}_layer_{k}"].items()}

        def const(name):                      # the spherical filter where every ev is 0
            ba = sf(name, 1)["bias"]
            hz = ba / (1.0 + np.exp(-ba))     # silu
            return (hz @ sf(name, 2)["kernel"] + sf(name, 2)["bias"]).reshape(NH, G)
        c1, c2 = const("spherical_filter1"), const("spherical_filter2")
        qk1 = q1[:, None] * k1[None, :]                                  # [T, T, NH, G]: receiver, sender
        qk2 = q2[:, None] * k2[None, :]
        # a row per (pair of elements, node): [values: heads | degree entries, derivatives:
        # heads | entries], from the engine's radial tables in float64 on its grid, a
        # [T^2, G] @ [G, 2 nodes] product per head
        tab = np.empty((T * T, nodes, 4 * NH))
        for i, (f, qk) in enumerate((("radial_filter1", qk1), ("radial_filter2", qk2))):
            v, d = E._radial_table(p, (f + "_layer_1", f + "_layer_2"), eng.statics["num_radial_basis_fn"], grid)
            vd = np.concatenate([np.asarray(v, np.float64), np.asarray(d, np.float64)]).reshape(2 * nodes, NH, G)
            out = np.matmul(qk.transpose(2, 0, 1, 3).reshape(NH, T * T, G), vd.transpose(1, 2, 0))
            out = out.reshape(NH, T * T, 2, nodes).transpose(1, 3, 2, 0)     # [T^2, nodes, value | derivative, NH]
            tab[:, :, i * NH:(i + 1) * NH] = out[:, :, 0]
            tab[:, :, (2 + i) * NH:(3 + i) * NH] = out[:, :, 1]
        self.tab = jnp.asarray(tab.reshape(T * T * nodes, 4 * NH), dt)
        self.C = jnp.asarray(np.concatenate([np.einsum("abhg,hg->abh", qk1, c1),
                                             np.einsum("abhg,hg->abh", qk2, c2)], -1).reshape(T * T, 2 * NH), dt)
        self.cols = ev_columns(eng.statics["degrees"], eng.ys)

    # ---- the kernels -----------------------------------------------------------------
    def _prefix(self):
        """The CUDA kernels' FFI names' prefix where they run layer 0 (``CudaKernels`` builds
        them with the engine's other kernels), else None."""
        ck = self.eng.cuda_kernels
        return None if ck is None else ck.l0_prefix

    def _cuda(self, name, out_shape, pos3, nbr, cnt, *extra, **kw):
        """layer0.cu's kernel ``name`` on this device's rows, on the CUDA kernels' grid."""
        from .cuda import _f64
        eng, ck = self.eng, self.eng.cuda_kernels
        px, py, pz = _f64(pos3)
        return jax.ffi.ffi_call(f"{ck.l0_prefix}_{name}", out_shape, **kw)(
            px, py, pz, eng._box(px), nbr, cnt, eng.z, eng.elem, eng.rmin, ck.l0_tab, self.C, ck.scal,
            eng._row_arg(), *extra, zmax=np.int64(eng.zmax), nodes=np.int64(ck.l0_nodes), NL=np.int64(eng.nl),
            KS=np.int64(eng.ks))

    def _pallas(self):
        eng = self.eng
        warps = E._warps(WARPS_L0)
        progs, app = eng._row_grid(warps)
        meta = dict(NH=self.NH, T=self.T, TP=self.TP, MP=eng.MP, M=eng.M, ZMAX=eng.zmax, NODES=self.nodes,
                    COLS=self.cols, BE=BE_L0, N=eng.nl, APP=app, KS=eng.ks)
        return progs, warps, meta

    def forward(self, pos3, nbr, cnt):
        """(x1, ev1): layer 0's input plus its messages, its ev messages (this device's rows;
        the others' are not written)."""
        eng = self.eng
        n, dt, NH, T = eng.n, eng.dtype, self.NH, self.T
        out_shape = (jax.ShapeDtypeStruct((n, T * NH), dt), jax.ShapeDtypeStruct((n, eng.M), dt))
        ck = eng.cuda_kernels
        if ck is not None and ck.l0_prefix is not None and ck._pp is not None:
            _, PG, PIDX, _ = ck._pp
            H = getattr(eng, "halo_H", 0) if ck.chunk is None else 0
            loc_out = (eng.P > 1) and (ck.chunk is None)
            n_out = eng.nl if loc_out else n
            el_in = ck._elem_win if H else eng.elem
            nbr_in = ck._nbr_w if H else nbr
            out_fused = (jax.ShapeDtypeStruct((n_out, eng.F), dt), jax.ShapeDtypeStruct((n_out, eng.M), dt))
            return jax.ffi.ffi_call(f"{ck.l0_prefix}_fwd_pg", out_fused)(
                nbr_in, PG, PIDX, cnt, el_in, ck.l0_tab_c, self.C, ck.scal, eng._row_arg(), self.x0, self.v1,
                nodes=np.int64(ck.l0_nodes), K=np.int64(eng.K), NL=np.int64(eng.nl),
                KS=np.int64(eng.ks), halo_H=np.int64(H), local_out=np.int64(int(loc_out)))
        if self._prefix() is not None:
            S, dev = self._cuda("fwd", out_shape, pos3, nbr, cnt)
        else:
            px, py, pz = pos3
            progs, warps, meta = self._pallas()
            S, dev = pl.pallas_call(partial(_fwd_kernel, **meta), grid=(progs,), compiler_params=E._cp(warps),
                                    out_shape=out_shape)(
                px, py, pz, nbr, cnt, eng.z, eng.elem, eng.rmin, self.tab, self.C, self.scal, eng._box(px),
                eng._row_arg())
        dx = jnp.einsum("nfh,fhg->nhg", S.reshape(n, T, NH), self.v1, precision=HI).reshape(n, -1)
        return eng._x_in(0, None, eng.elem) + dx, dev

    def project_gdx(self, gdx):
        """Project dE/dx1 [m, F] onto layer 0's per-element value vectors -> [m, T * NH]."""
        nw, dt, NH, T = gdx.shape[0], self.eng.dtype, self.NH, self.T
        use_x3 = (dt == jnp.float32 and not self.eng._in_spmd and jax.default_backend() == "gpu" and not E.is_rocm())
        prec = lax.DotAlgorithmPreset.TF32_TF32_F32_X3 if use_x3 else HI
        return jnp.einsum("nhg,fhg->nfh", gdx.reshape(nw, NH, -1).astype(dt), self.v1, precision=prec).reshape(nw, T * NH)

    def backward(self, gdx, gdev, fw, pos3, nbr, cnt, pre_projected=False):
        """The NFW per-atom sums fw (force, per-axis virial) plus layer 0's, from dE/dx1 and
        dE/dev1 (every row: each atom reads its neighbours'); this device's rows."""
        eng = self.eng
        n, dt = eng.n, eng.dtype
        P = gdx.astype(dt) if pre_projected else self.project_gdx(gdx)
        gdev = gdev.astype(dt)
        ck = eng.cuda_kernels
        if ck is not None and ck.l0_prefix is not None and ck._pp is not None:
            PI, PG, _, off = ck._pp
            H = getattr(eng, "halo_H", 0) if ck.chunk is None else 0
            pmax = ck._sized()["pmax"]
            el_in = ck._elem_win if H else eng.elem
            is_tup = isinstance(fw, tuple)
            fw_in = jnp.stack([f.astype(dt) for f in fw]) if is_tup else fw.astype(dt)
            out = jax.ffi.ffi_call(
                f"{ck.l0_prefix}_bwd_pair", jax.ShapeDtypeStruct((E.NFW, n), dt), input_output_aliases={10: 0})(
                PI, PG, off, el_in, ck.l0_mtab, self.C, ck.scal, eng._row_arg(), P, gdev,
                fw_in,
                nodes=np.int64(ck.l0_n_int), P=np.int64(pmax), NL=np.int64(eng.nl), halo_H=np.int64(H))
            return tuple(out[k].astype(f.dtype) for k, f in enumerate(fw)) if is_tup else out.astype(fw.dtype)
        if self._prefix() is not None:
            is_tup = isinstance(fw, tuple)
            fw_in = jnp.stack([f.astype(dt) for f in fw]) if is_tup else fw.astype(dt)
            out = self._cuda("bwd", jax.ShapeDtypeStruct((E.NFW, n), dt), pos3, nbr, cnt, P, gdev,
                             fw_in, input_output_aliases={15: 0})
            return tuple(out[k].astype(f.dtype) for k, f in enumerate(fw)) if is_tup else out.astype(fw.dtype)
        px, py, pz = pos3
        progs, warps, meta = self._pallas()
        out = pl.pallas_call(
            partial(_bwd_kernel, **meta), grid=(progs,), compiler_params=E._cp(warps),
            out_shape=((jax.ShapeDtypeStruct((n,), dt),) * E.NFW,),
            input_output_aliases={13 + k: k for k in range(E.NFW)},
        )(px, py, pz, nbr, cnt, eng.z, eng.elem, eng.rmin, self.tab, self.C, P, gdev, self.scal,
          tuple(f.astype(dt) for f in fw), eng._box(px), eng._row_arg())
        return tuple(o.astype(f.dtype) for o, f in zip(out[0], fw))

    def backward_carry(self, gdx, gdev, carry, pos3, nbr, cnt):
        """An attention backward pass's carry (dE/dx_in, dE/dev, then the per-atom sums) with
        layer 0's terms added: nothing below layer 0 takes its dE/dx_in or dE/dev."""
        return (carry[0], carry[1], *self.backward(gdx, gdev, carry[2:], pos3, nbr, cnt))
