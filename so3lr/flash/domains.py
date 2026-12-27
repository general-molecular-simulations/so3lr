"""Flash on systems larger than one GPU holds: a domain at a time, exactly.

The box is cut into ``splits`` domains along its axes and every force call makes three
sweeps over them on one GPU, each domain with a halo (the atoms within h of it):

1. per-atom values. Each domain with a halo of R = layers x cutoff gives its own atoms'
   local energy (with their halves of the repulsion), raw charges and a0, c6 ratios:
   exact, as an atom's features depend only on atoms within R of it.
2. the long range. With the charges equilibrated over the whole system, each domain with
   a halo of the long-range cutoff gives its own atoms' long-range energy, dE/d(q, a0,
   c6) and long-range forces.
3. forces. Each domain with a halo of R backpropagates its own atoms' terms (local
   energy; charges and ratios times dE/d(them)); the gradients with respect to every
   position in the domain and its halo are partial forces, summed over the domains.
   The repulsion's forces are taken for the own atoms, for whom they are complete.

Every domain is padded to one atom count with dummy atoms on a grid in the gap between
its halo and its periodic image, where they are farther than the cutoff from anything,
and the cut, gathers and scatters work on index arrays of that length (n where there is
no atom): one engine per sweep compiles once, for every domain and every MD step. The
atoms are sorted by domain once per call, and a domain's atoms with its halo are cut
from its own and its neighbours' (a domain is at least a halo wide), so the cuts cost
O(atoms) per sweep, not O(atoms x domains).

The whole system's per-atom arrays stay on the GPU (positions, domain index and the
per-atom values of the sweeps: about 60 bytes per atom with float64 positions and a
float32 model) and the domains take what is left. The cost per atom does not grow with
the system. The long range is real space only: a PME mesh needs the whole box. Atom
indices are int32, so a system has fewer than 2^31 - 1 atoms.

On several GPUs (``devices``) each holds the whole system's per-atom arrays and takes
every P-th domain, one thread per GPU; between the sweeps the per-atom values are summed
on the first GPU and copied back to every GPU.
"""
import gc
import math
import os
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .engine import (
    MAX_REBUILDS, FlashSO3LR, mode_kib, neighbour_rows, resolve_kernel_precision)

# Max fraction of free device memory reserved for cached Sweep-1 activations (and shard_map).
_DOMAINS_STATE_MEM_FRAC = 0.60
# SO3LR_DOMAINS_LEAN ("auto" | "1" | "0"): "auto" switches shard_map to recompute-in-Sweep-3
# ("lean") when k_dom saved states exceed the budget while 1 domain fits; "1" forces lean;
# "0" disables lean and falls back to threaded mode on budget/OOM.


def _is_oom(exc):
    msg = str(exc).lower()
    return "resource_exhausted" in msg or "out of memory" in msg


@partial(jax.jit, static_argnums=(0, 1))
def _zeros_4n(n, dt):
    return jnp.zeros((4, n), dt)


@partial(jax.jit, static_argnums=(0, 1))
def _zeros_n3(n, dt):
    return jnp.zeros((n, 3), dt)


@partial(jax.jit, donate_argnums=(0,))
def _scatter_set4(arr, idx, a, b, c, d):
    return arr.at[:, idx].set(jnp.stack([a, b, c, d], axis=0), mode="drop")


@partial(jax.jit, donate_argnums=(0, 1))
def _scatter_set_lr(lrs, f_parts, idx, e, gq, ga, gc, f):
    lrs = lrs.at[:, idx].set(jnp.stack([e, gq, ga, gc], axis=0), mode="drop")
    f_parts = f_parts.at[idx].set(f, mode="drop")
    return lrs, f_parts


@partial(jax.jit, donate_argnums=(0,))
def _scatter_add(arr, idx, val):
    return arr.at[idx].add(val, mode="drop")


@partial(jax.jit, static_argnums=(2,))
def _mine_ids_jit(own, ids, n):
    return jnp.where(own, ids, n)


@partial(jax.jit, static_argnums=(5,))
def _lr_prep_jit(q, a0, c6, ids, own, n):
    mine = jnp.where(own, ids, n)
    return (mine, q.at[ids].get(mode="fill", fill_value=0.0),
            a0.at[ids].get(mode="fill", fill_value=1.0), c6.at[ids].get(mode="fill", fill_value=1.0))


@partial(jax.jit, static_argnums=(6,))
def _forces_prep_jit(g_raw, ga0, gc6, ids, own, real, n):
    w = own.astype(g_raw.dtype)
    return (w, g_raw.at[ids].get(mode="fill", fill_value=0.0) * w,
            ga0.at[ids].get(mode="fill", fill_value=0.0) * w,
            gc6.at[ids].get(mode="fill", fill_value=0.0) * w,
            jnp.where(real, ids, n))


@partial(jax.jit, static_argnums=(2, 3))
def _equil_jit(raw_q, q_total, n, acc):
    return raw_q + (q_total - raw_q.astype(acc).sum().astype(raw_q.dtype)) / n


@partial(jax.jit, static_argnums=(1, 2))
def _center_jit(gq, n, acc):
    return gq - (gq.astype(acc).sum() / n).astype(gq.dtype)


def _halo(statics):
    """The local halo: an atom's features depend on atoms within layers x cutoff."""
    return int(statics["num_layers"]) * float(statics["cutoff"]) + 0.1


def _pad(m):
    """A row count with 2% to spare, rounded up to 1024: sizes only grow, so MD steps
    reuse the compiled programs."""
    return int(math.ceil(m * 1.02 / 1024) * 1024)


def _staged(eng, name, make, donate=()):
    """eng's staged program ``name``, made by make() (again after a widen, which drops
    the engine's programs)."""
    c = eng._stages()
    if name not in c:
        c[name] = eng._stage(make(), donate=donate)
    return c[name]


def pick_splits(n, box, statics, free_bytes, mode="fast", devices=1, kib_per_row=None):
    """Domains per side (the same along every axis) for n atoms spread evenly over the
    box: the fewest whose largest domain with its halo fits ``mode`` in free_bytes, or on
    several devices a few more if the atoms (halos included) of the device with the most
    domains are then fewer; (1, 1, 1) if the whole system fits (then call FlashSO3LR).
    kib_per_row: what a domain's engine holds per row, if measured (default: the
    whole-system engine's estimate for ``mode`` with a quarter more, which is about twice
    what the domain engines hold)."""
    halo = _halo(statics)
    hmax = max(halo, float(statics["long_range_cutoff"]) + 0.1)
    L = [float(v) for v in np.diag(np.asarray(box, np.float64).reshape(3, 3))]
    density = n / math.prod(L)
    per_atom = (kib_per_row or mode_kib(mode, statics) * 1.25) * 1024

    def atoms(k):                      # atoms of one domain with its halo
        return density * math.prod(v / k + 2.0 * halo if k > 1 else v for v in L)

    def allowed(k):                    # FlashDomains' rules for the domains' width
        return all(v / k >= hmax and v / k + 2.0 * hmax + 0.1 <= v for v in L)
    if atoms(1) * per_atom + (2 << 30) <= free_bytes:
        return (1, 1, 1)               # no need for domains: one FlashSO3LR call
    k0 = next((k for k in range(2, 64) if allowed(k) and atoms(k) * per_atom + (2 << 30) <= free_bytes), None)
    if k0 is None:
        raise ValueError("no domain split fits")
    ks = [k for k in range(k0, k0 + 4) if allowed(k)]
    k = min(ks, key=lambda k: -(-k ** 3 // devices) * atoms(k)) if devices > 1 else k0
    return (k, k, k)


class FlashDomains:
    """Energy and forces of FlashSO3LR for atoms ``z`` in the orthorhombic ``box``, a
    domain at a time (splits per axis; see the module docstring), on ``devices`` GPUs (a
    count or a list). ``engine_kw`` go to the domains' engines (memory options; no PME).
    The force calls run under ``matmul_precision`` (as the flash calculator and MD do):
    with TF32 the float32 energy depends on how the work is split."""

    def __init__(self, params, statics, z, box, *, splits, total_charge=0.0, total_spin=0.0,
                 equilibration_charge=None, devices=1, matmul_precision="highest", **engine_kw):
        if engine_kw.get("pme_electrostatics") or engine_kw.get("pme_dispersion"):
            raise NotImplementedError("PME with domains: the mesh needs the whole box")
        if engine_kw.get("devices", 1) != 1:
            raise ValueError("FlashDomains takes devices itself; its domains' engines run on one each")
        self.params, self.statics = params, statics
        all_devs = jax.local_devices()
        self.devices = all_devs[:max(devices, 0)] if isinstance(devices, int) else list(devices)
        if not self.devices or isinstance(devices, int) and len(self.devices) < devices:
            raise ValueError(f"devices={devices}: 1 to {len(all_devs)} here")
        self.splits = tuple(int(k) for k in splits)
        if len(self.splits) != 3 or min(self.splits) < 1 or max(self.splits) == 1:
            raise ValueError(f"splits {splits}: three positive counts, at least one above 1 "
                             "(one domain is the whole system: FlashSO3LR)")
        self.z = np.asarray(z).astype(np.int32)
        self.n = int(self.z.shape[0])
        if self.n >= 2 ** 31 - 1:
            raise ValueError(f"{self.n} atoms: domains index atoms with int32, fewer than 2^31 - 1")
        self.matmul_precision = matmul_precision
        box = np.asarray(box, np.float64).reshape(3, 3)
        if np.abs(box - np.diag(np.diag(box))).max() > 0:
            raise ValueError("needs an orthorhombic box")
        self.L = [float(v) for v in np.diag(box)]
        self.rc = float(statics["cutoff"])
        self.rc_lr = float(statics["long_range_cutoff"])
        self.halo = _halo(statics)
        self.halo_lr = self.rc_lr + 0.1
        hmax = max(self.halo, self.halo_lr)
        for L, k in zip(self.L, self.splits):
            if k > 1 and L / k + 2.0 * hmax + 0.1 > L:
                raise ValueError(f"a domain of {L / k:.1f} A with its halo overlaps itself in a box of "
                                 f"{L:.1f} A: fewer splits")
            if k > 1 and L / k < hmax:
                raise ValueError(f"domains of {L / k:.1f} A are narrower than the halo "
                                 f"({hmax:.1f} A): fewer splits")
        self.engine_kw = engine_kw
        self.dtype = statics.get("dtype", jnp.float32)
        self.total_charge, self.total_spin = float(total_charge), float(total_spin)
        self.q_total = float(total_charge if equilibration_charge is None else equilibration_charge)
        # the embedding depends on the element counts of the whole system: one table of
        # every element present, shared by the domains' engines
        self.zu, inv = np.unique(self.z, return_inverse=True)
        self.counts = np.bincount(inv)
        self._lut = np.zeros(int(self.zu.max()) + 1, np.int32)
        self._lut[self.zu] = np.arange(len(self.zu), dtype=np.int32)
        # per device: the parameters, embedding table, atomic numbers and element lookup
        self._dev = [dict() for _ in self.devices]
        # dummies on a grid wider than the cutoff: no two within it
        self.grid = max(5.0, self.rc + 0.5)
        self._engines, self._shape, self._cuts, self._dummy = {}, {}, {}, {}
        # each domain and its neighbours (flat ids, padded to max distinct neighbours, not always 27)
        self.nd = nd = math.prod(self.splits)
        max_nbrs = math.prod(min(3, k) for k in self.splits)
        self._all_nbrs = (max_nbrs == nd)
        offsets = [(i - 1, j - 1, k - 1) for i, j, k in np.ndindex(3, 3, 3)]
        self._nbrs = {}
        for d in self._domains():
            near = sorted({self._flat(tuple((d[a] + o[a]) % self.splits[a] for a in range(3))) for o in offsets})
            self._nbrs[d] = np.asarray(near + [nd] * (max_nbrs - len(near)), np.int32)
        self._m_pad = 0
        self.timings = {}
        self._pool = ThreadPoolExecutor(len(self.devices)) if len(self.devices) > 1 else None
        self._pool_finalizer = (weakref.finalize(self, self._pool.shutdown, wait=False)
                                if self._pool is not None else None)
        self._mesh = jax.sharding.Mesh(np.array(self.devices), ("d",)) if len(self.devices) > 1 else None
        self._psum_cache = {}
        self._sm = None
        self._sm_disabled = False
        self._sm_oom = False
        self._env_shard_map = os.environ.get("SO3LR_DOMAINS_SHARD_MAP", "1").strip().lower() not in (
            "0", "false", "no", "off")

    def close(self):
        """Shut down the multi-device worker pool, if any."""
        if self._pool is not None:
            if self._pool_finalizer is not None:
                self._pool_finalizer.detach()
                self._pool_finalizer = None
            self._pool.shutdown(wait=True)
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- devices ---------------------------------------------------------------------
    def _each(self, fn):
        """[fn(p) for each device p], one thread per device, each with its device as the
        default."""
        def run(p):
            # both contexts are thread-local: set in each worker
            with jax.default_device(self.devices[p]), jax.default_matmul_precision(self.matmul_precision):
                return fn(p)
        if len(self.devices) == 1:
            return [run(0)]
        return list(self._pool.map(run, range(len(self.devices))))

    def _on(self, p, name, make):
        """Device p's copy of something made once (make() on that device)."""
        if name not in self._dev[p]:
            self._dev[p][name] = jax.device_put(make(), self.devices[p])
        return self._dev[p][name]

    def _replicate(self, arr):
        """Replicate arr onto every device, returning one single-device array per device."""
        if len(self.devices) == 1:
            return [jax.device_put(arr, self.devices[0])]
        from jax.sharding import NamedSharding, PartitionSpec
        rep = jax.device_put(arr, NamedSharding(self._mesh, PartitionSpec()))
        by_dev = {s.device: s.data for s in rep.addressable_shards}
        return [by_dev[d] for d in self.devices]

    def _summed(self, parts, everywhere=True):
        """The sum of per-device arrays (parts[p] on device p), on every device (or the
        first), via a single NCCL psum across devices."""
        if len(parts) == 1:
            return parts
        from jax.sharding import NamedSharding, PartitionSpec
        key = (parts[0].shape, parts[0].dtype)
        if key not in self._psum_cache:
            spec = PartitionSpec("d")
            sharding = NamedSharding(self._mesh, spec)

            @jax.jit
            def _allreduce(x):
                return jax.shard_map(
                    lambda v: jax.lax.psum(v, "d"),
                    mesh=self._mesh, in_specs=spec, out_specs=spec, check_vma=False,
                )(x)
            self._psum_cache[key] = (sharding, _allreduce)
        sharding, fn = self._psum_cache[key]
        P = len(self.devices)
        gshape = (P * parts[0].shape[0],) + parts[0].shape[1:]
        arr = jax.make_array_from_single_device_arrays(gshape, sharding, list(parts))
        out = fn(arr)
        by_dev = {s.device: s.data for s in out.addressable_shards}
        return [by_dev[d] for d in self.devices] if everywhere else [by_dev[self.devices[0]]]

    # ---- domains and their atoms ------------------------------------------------
    def _domains(self):
        return list(np.ndindex(*self.splits))

    def _flat(self, d):
        return int(np.ravel_multi_index(d, self.splits))

    def _domain_of(self, R):
        dom = jnp.zeros((self.n,), jnp.int32)
        for ax in range(3):
            k, L = self.splits[ax], self.L[ax]
            if k > 1:
                d = jnp.clip(jnp.floor(jnp.remainder(R[:, ax], L) / (L / k)), 0, k - 1).astype(jnp.int32)
                dom = dom * k + d
        return dom

    def _inside(self, R, idx3, h):
        keep = jnp.ones((R.shape[0],), bool)
        for ax in range(3):
            k = self.splits[ax]
            if k > 1:
                L, D = self.L[ax], self.L[ax] / k
                keep = keep & (jnp.remainder(R[:, ax] - idx3[ax] * D + h, L) < D + 2.0 * h)
        return keep

    def _domain_index_fn(self):
        if "dom_index" not in self._cuts:
            nd = self.nd

            def fn(R):
                dom = self._domain_of(R)
                counts = jnp.bincount(dom, length=nd + 1).astype(jnp.int32)
                starts = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(counts)[:-1].astype(jnp.int32)])
                order = jnp.argsort(dom).astype(jnp.int32)
                return dom, order, starts, counts, jnp.max(counts)
            self._cuts["dom_index"] = jax.jit(fn)
        return self._cuts["dom_index"]

    def _cand_fn(self, M):
        key = ("cand", M)
        if key not in self._cuts:
            n = self.n

            def cand(order, starts, counts, nbrs):
                slot = jnp.arange(M, dtype=jnp.int32)
                at = starts[nbrs][:, None] + slot[None, :]
                ok = slot[None, :] < counts[nbrs][:, None]
                return jnp.where(ok, order[jnp.minimum(at, n - 1)], n).reshape(-1)
            self._cuts[key] = jax.jit(cand)
        return self._cuts[key]

    def _keep(self, R, cand, idx3, h):
        """Which of the neighbourhood's atoms (cand, n where none) are in domain idx3 or its
        halo h."""
        return self._inside(R.at[cand].get(mode="fill", fill_value=0.0), idx3, h) & (cand < self.n)

    def _count_fn(self):
        if "count" not in self._cuts:
            def count(R, cand, idx3, h):
                return jnp.sum(self._keep(R, cand, idx3, h), dtype=jnp.int32)
            self._cuts["count"] = jax.jit(count)
        return self._cuts["count"]

    def _count_all_fn(self):
        if "count_all" not in self._cuts:
            self._cuts["count_all"] = jax.jit(lambda R, i3, h: jnp.sum(self._inside(R, i3, h), dtype=jnp.int32))
        return self._cuts["count_all"]

    def _pack_cut(self, R, dom, z, lut, ids, m, idx3, flat, h, dummy, z_dummy, n_pad):
        """Shared tail for _cut_from_R and _cut_from_cand: shift positions into domain box,
        fill spare slots with dummy atoms, and build element/own/real masks."""
        splits, Ls = self.splits, self.L
        p = R.at[ids].get(mode="fill", fill_value=0.0)
        cols = []
        for ax in range(3):
            k, L = splits[ax], Ls[ax]
            shift = idx3[ax] * (L / k) - h if k > 1 else 0.0
            cols.append(jnp.remainder(p[:, ax] - shift, L))
        slot = jnp.arange(n_pad, dtype=jnp.int32)
        real = slot < m
        spare = dummy[jnp.clip(slot - m, 0, n_pad - 1)].astype(p.dtype)
        pos = jnp.where(real[:, None], jnp.stack(cols, -1), spare)
        zz = jnp.where(real, z.at[ids].get(mode="fill", fill_value=0), z_dummy)
        elem = lut[zz]
        own = real & (dom.at[ids].get(mode="fill", fill_value=-1) == flat)
        return ids, pos, zz, elem, own, real, m

    def _cut_from_R(self, R, dom, z, lut, idx3, flat, h, dummy, z_dummy, n_pad):
        """Cut domain idx3 with halo h directly from contiguous R (used when max_nbrs == nd)."""
        # Keep each domain's shift calculation and inside-mask out of cross-domain multi-output
        # tuple fusions (avoids a first-call XLA:GPU command-buffer race in jaxlib 0.10.1).
        R, idx3 = jax.lax.optimization_barrier((R, idx3))
        keep = jax.lax.optimization_barrier(self._inside(R, idx3, h))
        m = jnp.sum(keep, dtype=jnp.int32)
        ids = jnp.nonzero(keep, size=n_pad, fill_value=self.n)[0].astype(jnp.int32)
        return self._pack_cut(R, dom, z, lut, ids, m, idx3, flat, h, dummy, z_dummy, n_pad)

    def _cut_from_cand(self, R, dom, z, lut, cand, idx3, flat, h, dummy, z_dummy, n_pad):
        """Cut domain idx3 with halo h from neighbourhood candidates ``cand``."""
        R, idx3 = jax.lax.optimization_barrier((R, idx3))
        keep = jax.lax.optimization_barrier(self._keep(R, cand, idx3, h))
        m = jnp.sum(keep, dtype=jnp.int32)
        rows = jnp.nonzero(keep, size=n_pad, fill_value=cand.shape[0])[0]
        ids = jnp.concatenate([cand, jnp.full((1,), self.n, cand.dtype)])[rows].astype(jnp.int32)
        return self._pack_cut(R, dom, z, lut, ids, m, idx3, flat, h, dummy, z_dummy, n_pad)

    def _cut_sub_lr(self, ids1, pos1, z1, elem1, own1, real1, n_pad2, dummy2, z_dummy, lut_z_dummy):
        """Sub-filter Sweep 2 (halo_lr <= halo) directly from Sweep 1's n_pad1 rows (4x smaller)."""
        n, n_pad1 = self.n, ids1.shape[0]
        dh = self.halo - self.halo_lr
        keep2 = real1
        shift_vec = []
        for ax in range(3):
            k, L = self.splits[ax], self.L[ax]
            if k > 1:
                D = L / k
                keep2 = keep2 & (pos1[:, ax] >= dh) & (pos1[:, ax] < D + self.halo + self.halo_lr)
                shift_vec.append(dh)
            else:
                shift_vec.append(0.0)
        m2 = jnp.sum(keep2, dtype=jnp.int32)
        rows2 = jnp.nonzero(keep2, size=n_pad2, fill_value=n_pad1)[0]
        slot = jnp.arange(n_pad2, dtype=jnp.int32)
        real2 = slot < m2
        ids2 = jnp.where(real2, ids1.at[rows2].get(mode="fill", fill_value=n), n)
        p2_raw = pos1.at[rows2].get(mode="fill", fill_value=0.0) - jnp.asarray(shift_vec, pos1.dtype)[None, :]
        spare = dummy2[jnp.clip(slot - m2, 0, n_pad2 - 1)].astype(pos1.dtype)
        pos2 = jnp.where(real2[:, None], p2_raw, spare)
        z2 = jnp.where(real2, z1.at[rows2].get(mode="fill", fill_value=z_dummy), z_dummy)
        elem2 = jnp.where(real2, elem1.at[rows2].get(mode="fill", fill_value=lut_z_dummy), lut_z_dummy)
        own2 = real2 & own1.at[rows2].get(mode="fill", fill_value=False)
        return ids2, pos2, z2, elem2, own2, real2, m2

    def _cut(self, n_pad):
        """Jitted: domain idx3 with a halo h (of its neighbourhood cand) in n_pad rows --
        atom ids (n where there is none), positions in the domain's own box (dummies in
        the spare rows), atomic numbers, element indices, own/real masks, and count."""
        if n_pad not in self._cuts:
            def cut(R, dom, z, lut, cand, idx3, flat, h, dummy, z_dummy):
                return self._cut_from_cand(R, dom, z, lut, cand, idx3, flat, h, dummy, z_dummy, n_pad)
            self._cuts[n_pad] = jax.jit(cut)
        return self._cuts[n_pad]

    def _cut_all_jit(self, n_pad):
        key = ("cut_all", n_pad)
        if key not in self._cuts:
            def cut(R, dom, z, lut, idx3, flat, h, dummy, z_dummy):
                return self._cut_from_R(R, dom, z, lut, idx3, flat, h, dummy, z_dummy, n_pad)
            self._cuts[key] = jax.jit(cut)
        return self._cuts[key]

    def _plane(self, sub_L):
        """The gap's axis (the first split one), the other two, and the dummy sites along
        each of them per plane."""
        ax = next(a for a in range(3) if self.splits[a] > 1)
        o = [a for a in range(3) if a != ax]
        return ax, o, int(sub_L[o[0]] // self.grid), int(sub_L[o[1]] // self.grid)

    def _dummies(self, sub_L, h, count):
        """count positions in planes ``grid`` apart in the gap of the first split axis,
        the first and last plane rc + 0.5 A from the real atoms on either side."""
        ax, o, g1, g2 = self._plane(sub_L)
        D = self.L[ax] / self.splits[ax]
        k = np.arange(count)
        p = np.zeros((count, 3))
        p[:, ax] = D + 2.0 * h + self.rc + 0.5 + self.grid * (k // (g1 * g2))
        p[:, o[0]] = (k % g1) * self.grid + 1.0
        p[:, o[1]] = ((k // g1) % g2) * self.grid + 1.0
        return p

    def _engine(self, key, n_pad, sub_L, zz, p=0):
        """Device p's engine of a sweep (sweeps 1 and 3 share one), made again only when
        the padded size or the domain box grows."""
        old = self._engines.get((p, key))
        if old is None or old[0] != (n_pad, tuple(sub_L)):
            # a new engine starts from the old one's widened rows and scratch
            kw = dict(self.engine_kw, **(dict(max_neighbours=old[1].K, lr_scratch=old[1].maxh) if old else {}))
            # the old engine is freed before the new one is built (it holds itself in
            # cycles, through its jitted programs: collect them)
            del old
            self._engines.pop((p, key), None)
            gc.collect()
            params = self._on(p, "params", lambda: self.params)
            eng = FlashSO3LR(params, self.statics, np.asarray(zz), np.diag(sub_L),     # run staged, a domain at a time
                             total_charge=self.total_charge, total_spin=self.total_spin,
                             elements=(self.zu, self.counts), **dict(kw, staged=True))
            self._engines[(p, key)] = ((n_pad, tuple(sub_L)), eng)
        return self._engines[(p, key)][1]

    def _prepare_cands(self, Rs, indexes):
        """Build neighbourhood candidate lists and local/LR domain atom counts once per force call."""
        domains = self._domains()
        P = len(self.devices)
        rdtype = Rs[0].dtype
        idx3 = {d: np.asarray(d, rdtype) for d in domains}
        h_loc, h_lr = self.halo, self.halo_lr

        if self._all_nbrs:
            count_all = self._count_all_fn()

            def count_dev_all(p):
                my_doms = domains[p::P]
                cands, cs_loc, cs_lr = [], [], []
                for d in my_doms:
                    idx3_d = self._on(p, ("idx3", d, rdtype), lambda d=d: idx3[d])
                    cands.append((d, None, idx3_d))
                    cs_loc.append(count_all(Rs[p], idx3_d, h_loc))
                    cs_lr.append(count_all(Rs[p], idx3_d, h_lr))
                if not cs_loc:
                    return cands, [], []
                both = np.asarray(jnp.stack(cs_loc + cs_lr))
                k = len(cs_loc)
                return cands, [int(v) for v in both[:k]], [int(v) for v in both[k:]]

            dev_res = self._each(count_dev_all)
        else:
            count_fn = self._count_fn()
            cand_fn = self._cand_fn(self._m_pad)

            def count_dev(p):
                my_doms = domains[p::P]
                cands, cs_loc, cs_lr = [], [], []
                for d in my_doms:
                    nbrs_d = self._on(p, ("nbrs", d), lambda d=d: self._nbrs[d])
                    idx3_d = self._on(p, ("idx3", d, rdtype), lambda d=d: idx3[d])
                    c = cand_fn(*indexes[p], nbrs_d)
                    cands.append((d, c, idx3_d))
                    cs_loc.append(count_fn(Rs[p], c, idx3_d, h_loc))
                    cs_lr.append(count_fn(Rs[p], c, idx3_d, h_lr))
                if not cs_loc:
                    return cands, [], []
                both = np.asarray(jnp.stack(cs_loc + cs_lr))
                k = len(cs_loc)
                return cands, [int(v) for v in both[:k]], [int(v) for v in both[k:]]

            dev_res = self._each(count_dev)
        cands_by_dev = [r[0] for r in dev_res]
        counts_loc = sum((r[1] for r in dev_res), [])
        counts_lr = sum((r[2] for r in dev_res), [])
        return cands_by_dev, counts_loc, counts_lr

    def _update_shape(self, key, h, counts, rdtype):
        """Update padded size, gap, sub-box and dummy table for sweep ``key`` (monotonically)."""
        n_pad, gap0 = self._shape.get(key, (0, 0.0))
        if max(counts) > n_pad:
            n_pad = _pad(max(counts))

        def domain_box(gap):
            return [self.L[ax] / k + 2.0 * h + gap if k > 1 else self.L[ax] for ax, k in enumerate(self.splits)]
        _, _, g1, g2 = self._plane(domain_box(gap0))
        layers = max(1, -(-(n_pad - min(counts)) // (g1 * g2)))
        gap = max(gap0, 2.0 * self.rc + 1.0 + self.grid * (layers - 1))
        self._shape[key] = (n_pad, gap)
        sub_L = domain_box(gap)
        if (key, n_pad, gap) not in self._dummy or self._dummy[(key, n_pad, gap)].dtype != rdtype:
            self._dummy = {(key, n_pad, gap): self._dummies(sub_L, h, n_pad).astype(rdtype),
                           **{k: v for k, v in self._dummy.items() if k[0] != key}}
            for dm in self._dev:
                for dk in [k for k in dm if isinstance(k, tuple) and k[:2] == ("dummy", key)]:
                    dm.pop(dk, None)
        layers_cur = int(math.floor((gap - (2.0 * self.rc + 1.0)) / self.grid + 1e-6)) + 1
        cap = max(1, layers_cur) * g1 * g2
        return n_pad, gap, sub_L, cap

    def _sweep(self, Rs, doms, h, sweep, fn, prep, *, pre, save_cut=None):
        """fn(p, engine, positions, extra) for every domain with a halo h, each padded to
        the largest's atom count, device p taking every P-th domain; extra = prep(p, ids,
        own, real). Rs, doms: per device; pre = (cands_by_dev, counts) from _prepare_cands."""
        rdtype = Rs[0].dtype
        cands_by_dev, counts = pre
        key = 1 if sweep == 3 else sweep
        n_pad, gap, sub_L, _ = self._update_shape(key, h, counts, rdtype)
        cut = self._cut_all_jit(n_pad) if self._all_nbrs else self._cut(n_pad)

        def work(p):
            dummy = self._on(p, ("dummy", key, n_pad, gap), lambda: self._dummy[(key, n_pad, gap)])
            z = self._on(p, "z", lambda: self.z)
            lut = self._on(p, "lut", lambda: self._lut)
            for d, cand, idx3_d in cands_by_dev[p]:
                if self._all_nbrs:
                    ids, pos, zz, elem, own, real, m = cut(Rs[p], doms[p], z, lut, idx3_d, self._flat(d), h,
                                                           dummy, int(self.zu[0]))
                else:
                    ids, pos, zz, elem, own, real, m = cut(Rs[p], doms[p], z, lut, cand, idx3_d, self._flat(d), h,
                                                           dummy, int(self.zu[0]))
                eng = self._engine(key, n_pad, sub_L, zz, p)
                eng.z, eng.elem = zz, elem
                if save_cut is not None:
                    save_cut[p].append((eng, ids, pos, zz, elem, own, real))
                fn(p, eng, pos, prep(p, ids, own, real))
        self._each(work)

    # ---- shared kept-mode forward/backward helpers (threaded & shard_map) ------------
    @staticmethod
    def _fwd_layers(eng, pos3, nb, *, keep_state=True):
        """Run all forward layers + head_local; caller owns ``ck.clear()``.
        Returns ``(head, saved, x, max_cnt)`` with ``saved`` as a list when ``keep_state`` else None."""
        ck = eng.cuda_kernels
        nbr, cnt = nb[3], nb[4]
        pair_pp = eng._pallas_pair.prep(pos3, nbr, cnt) if eng._pallas_pair is not None else None
        x, ev = None, jnp.zeros((eng.n, eng.M), eng.dtype)
        saved = [] if keep_state else None
        for li in range(eng.statics["num_layers"]):
            if eng._pallas_pair is not None:
                out = eng._layer_forward(li, x, ev, pos3, nbr, cnt, pair_pp=pair_pp)
            else:
                out = eng._layer_forward(li, x, ev, pos3, nbr, cnt)
            if keep_state:
                # Layer 0 on element-pair tables never uses Wst/S; store None to avoid
                # donating aliased 0-sized placeholders across layers.
                if li == 0 and eng._l0 is not None and ck is not None and ck.chunk is None:
                    saved.append((x, ev, out[2], out[3], None, None))
                else:
                    saved.append((x, ev) + tuple(out[2:]))
            elif ck is not None:
                ck._proj.pop(li, None)
                ck._post_vjp.pop(li, None)
                ck._post_saved.pop(li, None)
            x, ev = out[:2]
        head = eng._head_local(x, pos3, nb)
        return head, saved, x, jnp.max(cnt)

    @staticmethod
    def _fwd_kept(eng, pos, *, keep_state=True):
        """Run kept-mode forward through all layers + head_local; returns (head, state, max_cnt)
        where state is (f3_sr, nbr, cnt, pp, saved, x) if keep_state else None."""
        ck = eng.cuda_kernels
        pos3 = eng._pos3(pos)
        nb = eng.build(pos3)
        try:
            head, saved, x, max_cnt = FlashDomains._fwd_layers(eng, pos3, nb, keep_state=keep_state)
            state = (head[4], nb[3], nb[4], nb[5:9] if len(nb) >= 9 else None, tuple(saved), x) if keep_state else None
            return head, state, max_cnt
        finally:
            if ck is not None:
                ck.clear()

    @staticmethod
    def _bwd_saved_cuda(eng, pos, f3_sr, nbr, cnt, pp, saved, x, w, gr, ga, gc):
        """Run backward-only pass over saved CUDA activations (fresh VJPs)."""
        ck = eng.cuda_kernels
        ck._pp = pp
        try:
            pos3 = eng._pos3(pos)
            bar = jax.lax.optimization_barrier
            f3 = jnp.stack([v * w for v in f3_sr]) if isinstance(f3_sr, tuple) else (f3_sr * w[None, :])
            g_x = eng._head_backward(x, gr, ga, gc, w_e=w)
            g_ev = jnp.zeros((eng.n, eng.M), eng.dtype)
            for li in reversed(range(eng.statics["num_layers"])):
                (x_l, ev_l, *kept), (g_x, g_ev) = bar((saved[li], (g_x, g_ev)))
                gdx, gdev = ck.post_backward(li, tuple(kept), g_x, g_ev, fresh=True)
                x_l, ev_l, gdx, gdev = bar((x_l, ev_l, gdx, gdev))
                g_xin, g_ev, f3 = ck.attention_backward(
                    li, x_l, ev_l, kept[2], kept[3], gdx, gdev, f3, pos3, nbr, cnt, fresh=True)
                g_x = eng._g_x_below(li, g_xin)
            return jnp.stack(f3[:3], -1) if isinstance(f3, tuple) else f3[:3].T
        finally:
            ck.clear()

    @staticmethod
    def _fwd_bwd_inline_cuda(eng, pos, w, gr, ga, gc):
        """Single-trace forward + backward on one domain using non-staged fused CUDA kernels
        (FusedPostV2, FusedHeadsFolded, BwdGatherProj, cached projections/post states)."""
        ck = eng.cuda_kernels
        pos3 = eng._pos3(pos)
        nb = eng.build(pos3)
        nbr, cnt = nb[3], nb[4]
        bar = jax.lax.optimization_barrier
        try:
            head, saved, x, _ = FlashDomains._fwd_layers(eng, pos3, nb, keep_state=True)
            f3_sr = head[4]
            f3 = (jnp.stack([v * w for v in f3_sr]) if isinstance(f3_sr, tuple)
                  else (f3_sr * w[None, :]))
            g_x = eng._head_backward(x, gr, ga, gc, w_e=w)
            g_ev = jnp.zeros((eng.n, eng.M), eng.dtype)
            for li in reversed(range(eng.statics["num_layers"])):
                (x_l, ev_l, *kept), (g_x, g_ev) = bar((saved[li], (g_x, g_ev)))
                g_x, g_ev, f3 = eng._layer_backward(
                    li, x_l, ev_l, tuple(kept), g_x, g_ev, f3, pos3, nbr, cnt)
            return jnp.stack(f3[:3], -1) if isinstance(f3, tuple) else f3[:3].T
        finally:
            if ck is not None:
                ck.clear()

    # ---- the three passes on one domain -------------------------------------------
    @staticmethod
    def _local_forward(eng, pos):
        """Per atom: energy without the long range, raw charge, a0 and c6 ratios."""
        if eng.keep_attention:
            def make_fwd():
                def fn(R):
                    head, _, max_cnt = FlashDomains._fwd_kept(eng, R, keep_state=False)
                    return head[:4], max_cnt
                return fn
            for _ in range(MAX_REBUILDS + 1):
                out, max_cnt = _staged(eng, "fwd_and_head", make_fwd)(pos)
                if int(max_cnt) <= eng.K:
                    return out
                del out
                eng.widen()
            raise RuntimeError(f"Flash domains: overflowed again after {MAX_REBUILDS} rebuilds")
        for _ in range(MAX_REBUILDS + 1):
            st = eng._forward_staged(pos)
            out = _staged(eng, "head_local", lambda: lambda x, R, nb: eng._head_local(x, eng._pos3(R), nb)[:4])(
                st["x"], pos, st["nb"])
            if int(jnp.max(st["nb"][4])) <= eng.K:
                return out
            del st, out
            eng.widen()
        raise RuntimeError(f"Flash domains: overflowed again after {MAX_REBUILDS} rebuilds")

    @staticmethod
    def _local_forward_keep(eng, pos):
        """Per atom values PLUS saved forward activations for Sweep 3 (CUDA kept mode)."""
        def make_fwd_keep():
            def fn(R):
                head, state, max_cnt = FlashDomains._fwd_kept(eng, R, keep_state=True)
                return head[:4], state, max_cnt
            return fn
        for _ in range(MAX_REBUILDS + 1):
            if eng.cuda_kernels is None or eng.cuda_kernels.chunk is not None:
                return FlashDomains._local_forward(eng, pos), None
            out, state, max_cnt = _staged(eng, "fwd_keep", make_fwd_keep)(pos)
            if int(max_cnt) <= eng.K:
                return out, state
            del out, state
            eng.widen()
        raise RuntimeError(f"Flash domains: overflowed again after {MAX_REBUILDS} rebuilds")

    @staticmethod
    def _local_forces_from_saved(eng, pos, f3_sr, nbr, cnt, pp, saved, x, w, g_raw, ga0, gc6):
        """Backward-only Sweep 3 reusing Sweep 1's saved forward activations."""
        def make_bwd_saved():
            def fn(R, f3_sr_, nbr_, cnt_, pp_, saved_, x_, w_, gr_, ga_, gc_):
                return FlashDomains._bwd_saved_cuda(eng, R, f3_sr_, nbr_, cnt_, pp_, saved_, x_, w_, gr_, ga_, gc_)
            return fn
        return _staged(eng, "bwd_saved", make_bwd_saved)(
            pos, f3_sr, nbr, cnt, pp, saved, x, w, g_raw, ga0, gc6)

    @staticmethod
    def _long_range(eng, pos, q, a0, c6):
        """Long-range energy per atom, dE/d(q, a0, c6) and forces [n, 3]."""
        def make():
            def lr(R, q, a0, c6):
                pos3 = eng._pos3(R)
                try:
                    e, gq, ga0, gc6, f3, most = eng._long_range(
                        pos3, eng.build_grid(pos3), q, a0, c6, jnp.zeros((eng.n,), eng.dtype), eng._fw_zeros())
                    return e, gq, ga0, gc6, jnp.stack(f3[:3], -1), most
                finally:
                    if eng.cuda_kernels is not None:
                        eng.cuda_kernels.clear()
            return lr
        for _ in range(MAX_REBUILDS + 1):
            e, gq, ga0, gc6, f, most = _staged(eng, "long_range", make)(pos, q, a0, c6)
            if int(most) <= eng.maxh:
                return e, gq, ga0, gc6, f
            # over the periodic images an atom can have more partners than n - 1
            eng.maxh = int(int(most) * 1.25) if eng.images else min(int(int(most) * 1.25), eng.n)
            eng._build_jit()
        raise RuntimeError(f"Flash domains: overflowed again after {MAX_REBUILDS} rebuilds")

    @staticmethod
    def _local_forces(eng, pos, w, g_raw, ga0, gc6):
        """Forces of sum_i w[i] e_local[i] + g_raw[i] raw_q[i] + ga0[i] a0[i] + gc6[i] c6[i],
        with the repulsion's forces of the atoms with w = 1 only."""
        if eng.keep_attention:
            def make_forces():
                def fn(R, w, gr, ga, gc):
                    pos3 = eng._pos3(R)
                    nb = eng.build(pos3)
                    nbr, cnt = nb[3], nb[4]
                    pair_pp = eng._pallas_pair.prep(pos3, nbr, cnt) if eng._pallas_pair is not None else None
                    try:
                        bar = jax.lax.optimization_barrier
                        x, ev = None, jnp.zeros((eng.n, eng.M), eng.dtype)
                        saved = []
                        for li in range(eng.statics["num_layers"]):
                            if eng._pallas_pair is not None:
                                out = eng._layer_forward(li, x, ev, pos3, nbr, cnt, pair_pp=pair_pp)
                            else:
                                out = eng._layer_forward(li, x, ev, pos3, nbr, cnt)
                            saved.append((x, ev) + tuple(out[2:]))
                            x, ev = out[:2]
                        f3 = tuple(v * w for v in eng._head_local(x, pos3, nb)[4])
                        g_x = eng._head_backward(x, gr, ga, gc, w_e=w)
                        g_ev = jnp.zeros((eng.n, eng.M), eng.dtype)
                        for li in reversed(range(eng.statics["num_layers"])):
                            (x_l, ev_l, *kept), (g_x, g_ev) = bar((saved[li], (g_x, g_ev)))
                            if eng._pallas_pair is not None:
                                g_x, g_ev, f3 = eng._layer_backward(
                                    li, x_l, ev_l, tuple(kept), g_x, g_ev, f3, pos3, nbr, cnt, pair_pp=pair_pp)
                            else:
                                g_x, g_ev, f3 = eng._layer_backward(
                                    li, x_l, ev_l, tuple(kept), g_x, g_ev, f3, pos3, nbr, cnt)
                        return jnp.stack(f3[:3], -1), jnp.max(cnt)
                    finally:
                        if eng.cuda_kernels is not None:
                            eng.cuda_kernels.clear()
                return fn
            for _ in range(MAX_REBUILDS + 1):
                f, max_cnt = _staged(eng, "forces_all", make_forces)(pos, w, g_raw, ga0, gc6)
                if int(max_cnt) <= eng.K:
                    return f
                eng.widen()
            raise RuntimeError(f"Flash domains: overflowed again after {MAX_REBUILDS} rebuilds")

        def make_head():
            def fn(x, R, nb, w, gr, ga, gc):
                f3 = eng._head_local(x, eng._pos3(R), nb)[4]
                f3 = tuple(v * w for v in f3)
                g_x = eng._head_backward(x, gr, ga, gc, w_e=w)
                return g_x, f3
            return fn

        def head(x, R, nb):
            g_x, f3 = _staged(eng, "head_domain_bwd", make_head)(x, R, nb, w, g_raw, ga0, gc6)
            return None, g_x, f3, jnp.int32(0)
        for _ in range(MAX_REBUILDS + 1):
            st = eng._forward_staged(pos)
            cnt = st["nb"][4]
            _, f3, _ = eng._backward_staged(pos, st, head)
            if int(jnp.max(cnt)) <= eng.K:
                return jnp.stack(f3[:3], -1)
            eng.widen()
        raise RuntimeError(f"Flash domains: overflowed again after {MAX_REBUILDS} rebuilds")

    # ---- fused multi-GPU shard_map fast path -----------------------------------------
    def _can_shard_map(self):
        P = len(self.devices)
        return (
            not self._sm_disabled
            and P > 1 and (self.nd % P == 0)
            and self.dtype == jnp.float32
            and self.engine_kw.get("keep_layer_inputs", True)
            and self._env_shard_map
        )

    def _measure_counts_on_dev0(self, R):
        """Measure domain atom counts (loc and lr, plus max_dom_size if needed) on device 0."""
        R0 = jax.device_put(R, self.devices[0])
        domains = self._domains()
        rdtype = R.dtype
        with jax.default_device(self.devices[0]):
            if self._all_nbrs:
                count_all = self._count_all_fn()
                cs_loc = [count_all(R0, jnp.asarray(d, rdtype), self.halo) for d in domains]
                cs_lr = [count_all(R0, jnp.asarray(d, rdtype), self.halo_lr) for d in domains]
            else:
                dom, order, starts, counts, m_max = self._domain_index_fn()(R0)
                m = int(m_max)
                if m > self._m_pad:
                    self._m_pad = _pad(m)
                cand_fn = self._cand_fn(self._m_pad)
                count_fn = self._count_fn()
                cs_loc, cs_lr = [], []
                for d in domains:
                    c = cand_fn(order, starts, counts, jnp.asarray(self._nbrs[d], jnp.int32))
                    i3 = jnp.asarray(d, rdtype)
                    cs_loc.append(count_fn(R0, c, i3, self.halo))
                    cs_lr.append(count_fn(R0, c, i3, self.halo_lr))
            both = np.asarray(jnp.stack(cs_loc + cs_lr))
            k = len(domains)
            return [int(v) for v in both[:k]], [int(v) for v in both[k:]]

    def _build_shard_map(self, R, counts_loc, counts_lr, K_override=None, *, force_lean=False):
        """Compile a single shard_map program executing all 3 sweeps across all devices
        with zero Python thread dispatch and zero mid-step host syncs."""
        from jax.sharding import NamedSharding, PartitionSpec
        from .cuda import cuda_precision, saved_state_bytes
        from .md import _free_bytes

        rdtype = R.dtype
        P = len(self.devices)
        k_dom = self.nd // P
        n, dt = self.n, self.dtype
        acc = jnp.promote_types(dt, rdtype)

        # Free any previous shard_map program before allocating new engines
        self._sm = None
        gc.collect()

        n_pad1, gap1, sub_L1, cap1 = self._update_shape(1, self.halo, counts_loc, rdtype)
        n_pad2, gap2, sub_L2, cap2 = self._update_shape(2, self.halo_lr, counts_lr, rdtype)

        z_dummy = int(self.zu[0])
        lut_z_dummy = int(self._lut[z_dummy])
        lean_env = os.environ.get("SO3LR_DOMAINS_LEAN", "auto").strip().lower()
        # Estimate saved-state footprint before building eng1 so lean mode builds eng1 once.
        K_est = max(int(K_override or self.engine_kw.get("max_neighbours") or neighbour_rows(self.rc)), 64)
        prec_est = cuda_precision(resolve_kernel_precision(self.engine_kw.get("kernel_precision"), self.dtype)[0])
        has_l0_est = (self.engine_kw.get("layer0_tables") is not False and not self.statics.get("legacy"))

        def _pick_lean(one_s, free_b):
            budget = _DOMAINS_STATE_MEM_FRAC * free_b
            work_scratch = one_s // 3
            kept_est = k_dom * one_s + work_scratch
            lean_est = one_s + work_scratch
            if lean_est >= budget:
                return None
            if force_lean or lean_env in ("1", "true", "yes", "on"):
                return True
            if lean_env in ("0", "false", "no", "off"):
                return None if kept_est >= budget else False
            return kept_est >= budget

        free_b = _free_bytes()
        one_state = saved_state_bytes(n_pad1, K_est, self.statics, prec_est, has_l0_est)
        use_lean = _pick_lean(one_state, free_b)
        if use_lean is None:
            self._sm_disabled = True
            self._sm_oom = True
            return None

        kw1 = dict(self.engine_kw, staged=(not use_lean))
        if K_override is not None:
            kw1["max_neighbours"] = K_override
        kw2 = dict(self.engine_kw, staged=True)
        with jax.default_device(self.devices[0]):
            params0 = self._on(0, "params", lambda: self.params)
            eng1 = FlashSO3LR(params0, self.statics, np.full((n_pad1,), z_dummy, np.int32), np.diag(sub_L1),
                              total_charge=self.total_charge, total_spin=self.total_spin,
                              elements=(self.zu, self.counts), **kw1)
            if eng1.cuda_kernels is None or eng1.cuda_kernels.chunk is not None:
                self._sm_disabled = True
                return None
            # Re-check budget only if actual (K, precision, l0) differed from the pre-build estimate.
            actual_tuple = (max(eng1.K, 64), eng1.cuda_kernels.precision, eng1._l0 is not None)
            if actual_tuple != (K_est, prec_est, has_l0_est):
                one_actual = saved_state_bytes(n_pad1, actual_tuple[0], self.statics, actual_tuple[1], actual_tuple[2])
                use_lean2 = _pick_lean(one_actual, free_b)
                if use_lean2 is None:
                    self._sm_disabled = True
                    self._sm_oom = True
                    return None
                if use_lean2 != use_lean:
                    use_lean = use_lean2
                    del eng1
                    gc.collect()
                    eng1 = FlashSO3LR(params0, self.statics, np.full((n_pad1,), z_dummy, np.int32), np.diag(sub_L1),
                                      total_charge=self.total_charge, total_spin=self.total_spin,
                                      elements=(self.zu, self.counts), **dict(kw1, staged=(not use_lean)))
                    if eng1.cuda_kernels is None or eng1.cuda_kernels.chunk is not None:
                        self._sm_disabled = True
                        return None
            eng2 = FlashSO3LR(params0, self.statics, np.full((n_pad2,), z_dummy, np.int32), np.diag(sub_L2),
                              total_charge=self.total_charge, total_spin=self.total_spin,
                              elements=(self.zu, self.counts), **kw2)
            if eng2.cuda_kernels is None:
                self._sm_disabled = True
                return None

        rep = NamedSharding(self._mesh, PartitionSpec())
        sh_d = NamedSharding(self._mesh, PartitionSpec("d"))

        domains = self._domains()
        my_idx3 = np.stack([np.stack([np.asarray(d, rdtype) for d in domains[p::P]], axis=0) for p in range(P)], axis=0)
        my_flat = np.stack([np.asarray([self._flat(d) for d in domains[p::P]], np.int32) for p in range(P)], axis=0)
        my_nbrs = np.stack([np.stack([self._nbrs[d] for d in domains[p::P]], axis=0) for p in range(P)], axis=0)

        z_rep = jax.device_put(jnp.asarray(self.z, jnp.int32), rep)
        lut_rep = jax.device_put(jnp.asarray(self._lut, jnp.int32), rep)
        d1_rep = jax.device_put(self._dummy[(1, n_pad1, gap1)], rep)
        d2_rep = jax.device_put(self._dummy[(2, n_pad2, gap2)], rep)
        idx3_sh = jax.device_put(jnp.asarray(my_idx3, rdtype), sh_d)
        flat_sh = jax.device_put(jnp.asarray(my_flat, jnp.int32), sh_d)
        nbrs_sh = jax.device_put(jnp.asarray(my_nbrs, jnp.int32), sh_d)

        all_nbrs = self._all_nbrs
        sub_lr = (self.halo_lr <= self.halo)
        m_pad = self._m_pad
        # Inside shard_map (P >= 2), JAX/XLA SPMD can degrade TF32_TF32_F32_X3 matmuls to
        # 10-bit TF32; mark both domain engines as SPMD so _mlp_prec_ctx, CudaKernels
        # _post/_heads/_proj and Layer0Tables.project_gdx all use HIGHEST.
        eng1._in_spmd = True
        eng2._in_spmd = True
        bar = jax.lax.optimization_barrier
        K1 = eng1.K
        nd = self.nd
        q_total = self.q_total
        h_loc, h_lr = self.halo, self.halo_lr

        def body(R_, z_, lut_, d1_, d2_, i3_s, fl_s, nb_s):
            if all_nbrs:
                dom = self._domain_of(R_)
                order = starts = counts = None
                m_dom_over = jnp.int32(0)
            else:
                dom = self._domain_of(R_)
                counts = jnp.bincount(dom, length=nd + 1).astype(jnp.int32)
                starts = jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(counts)[:-1].astype(jnp.int32)])
                order = jnp.argsort(dom).astype(jnp.int32)
                m_dom_over = (jnp.max(counts) > m_pad).astype(jnp.int32)

            slot_m = None if all_nbrs else jnp.arange(m_pad, dtype=jnp.int32)

            def _cut_dom(j, h_cut, d_pad, n_pad_cur):
                i3 = i3_s[0, j]
                fl = fl_s[0, j]
                if all_nbrs:
                    ids, pos, zc, elc, own, real, m = self._cut_from_R(
                        R_, dom, z_, lut_, i3, fl, h_cut, d_pad, z_dummy, n_pad_cur)
                    return ids, pos, zc, elc, own, real, m, None
                nbrs_j = nb_s[0, j]
                at = starts[nbrs_j][:, None] + slot_m[None, :]
                ok = slot_m[None, :] < counts[nbrs_j][:, None]
                cand = jnp.where(ok, order[jnp.minimum(at, n - 1)], n).reshape(-1)
                ids, pos, zc, elc, own, real, m = self._cut_from_cand(
                    R_, dom, z_, lut_, cand, i3, fl, h_cut, d_pad, z_dummy, n_pad_cur)
                return ids, pos, zc, elc, own, real, m, cand

            def _lr_domain(ids2, pos2, z2, elem2, own2, q_all, a0_all, c6_all, lrs_acc, fp_acc):
                mine2 = jnp.where(own2, ids2, n)
                qd = q_all.at[ids2].get(mode="fill", fill_value=0.0)
                ad = a0_all.at[ids2].get(mode="fill", fill_value=1.0)
                cd = c6_all.at[ids2].get(mode="fill", fill_value=1.0)
                with eng2._atoms(z2, elem2):
                    try:
                        pos3 = eng2._pos3(pos2)
                        e2, gq2, ga2, gc2, f3_2, _ = eng2._long_range(
                            pos3, eng2.build_grid(pos3), qd, ad, cd,
                            jnp.zeros((n_pad2,), dt), eng2._fw_zeros())
                        f2 = jnp.stack(f3_2[:3], -1)
                    finally:
                        if eng2.cuda_kernels is not None:
                            eng2.cuda_kernels.clear()
                lrs_acc = lrs_acc.at[:, mine2].set(jnp.stack([e2, gq2, ga2, gc2], axis=0), mode="drop")
                fp_acc = fp_acc.at[mine2].set(f2, mode="drop")
                return lrs_acc, fp_acc

            if use_lean:
                # Lean shard_map: lax.fori_loop over k_dom keeps XLA to one domain's activations
                # at a time instead of scheduling all k_dom domains' buffers concurrently.
                def _s1_step(j, carry):
                    out_c, mx1, mn1, mxc = carry
                    ids1, pos1, z1, elem1, own1, _, m1, _ = _cut_dom(j, h_loc, d1_, n_pad1)
                    with eng1._atoms(z1, elem1):
                        head, _, cnt_j = self._fwd_kept(eng1, pos1, keep_state=False)
                    e1, rq1, a1, c1 = head[:4]
                    mine1 = jnp.where(own1, ids1, n)
                    out_c = out_c.at[:, mine1].set(jnp.stack([e1, rq1, a1, c1], axis=0), mode="drop")
                    return out_c, jnp.maximum(mx1, m1), jnp.minimum(mn1, m1), jnp.maximum(mxc, cnt_j)

                out, max_m1, min_m1, max_cnt = jax.lax.fori_loop(
                    0, k_dom, _s1_step,
                    (jnp.zeros((4, n), dt), jnp.int32(0), jnp.int32(n_pad1), jnp.int32(0)))
                out = jax.lax.psum(out, "d")
                e_local, raw_q, a0, c6 = out[0], out[1], out[2], out[3]
                q = raw_q + (q_total - raw_q.astype(acc).sum().astype(dt)) / n

                def _s2_step(j, carry):
                    lrs_c, fp_c, mx2, mn2 = carry
                    ids2, pos2, z2, elem2, own2, _, m2, _ = _cut_dom(j, h_lr, d2_, n_pad2)
                    lrs_c, fp_c = _lr_domain(ids2, pos2, z2, elem2, own2, q, a0, c6, lrs_c, fp_c)
                    return lrs_c, fp_c, jnp.maximum(mx2, m2), jnp.minimum(mn2, m2)

                lrs, f_part, max_m2, min_m2 = jax.lax.fori_loop(
                    0, k_dom, _s2_step,
                    (jnp.zeros((4, n), dt), jnp.zeros((n, 3), dt), jnp.int32(0), jnp.int32(n_pad2)))
                lrs = jax.lax.psum(lrs, "d")
                e_lr, gq, ga0, gc6 = lrs[0], lrs[1], lrs[2], lrs[3]
                energy = e_local.astype(acc).sum() + e_lr.astype(acc).sum()
                g_raw = gq - (gq.astype(acc).sum() / n).astype(dt)

                def _s3_step(j, fp_c):
                    ids1, pos1, z1, elem1, own1, real1, _, _ = _cut_dom(j, h_loc, d1_, n_pad1)
                    w = own1.astype(dt)
                    gr = g_raw.at[ids1].get(mode="fill", fill_value=0.0) * w
                    ga = ga0.at[ids1].get(mode="fill", fill_value=0.0) * w
                    gc = gc6.at[ids1].get(mode="fill", fill_value=0.0) * w
                    rows = jnp.where(real1, ids1, n)
                    with eng1._atoms(z1, elem1):
                        f_loc = self._fwd_bwd_inline_cuda(eng1, pos1, w, gr, ga, gc)
                    return fp_c.at[rows].add(f_loc, mode="drop")

                f_part = jax.lax.fori_loop(0, k_dom, _s3_step, f_part)
            else:
                # ---- Kept shard_map: save Sweep 1 activations for backward-only Sweep 3 ----
                out = jnp.zeros((4, n), dt)
                s1_saved = []
                max_m1 = jnp.int32(0)
                min_m1 = jnp.int32(n_pad1)
                max_cnt = jnp.int32(0)
                for j in range(k_dom):
                    ids1, pos1, z1, elem1, own1, real1, m1, cand = _cut_dom(j, h_loc, d1_, n_pad1)
                    max_m1 = jnp.maximum(max_m1, m1)
                    min_m1 = jnp.minimum(min_m1, m1)
                    with eng1._atoms(z1, elem1):
                        head, state1, cnt_j = self._fwd_kept(eng1, pos1, keep_state=True)
                    e1, rq1, a1, c1 = head[:4]
                    max_cnt = jnp.maximum(max_cnt, cnt_j)
                    mine1 = jnp.where(own1, ids1, n)
                    out = out.at[:, mine1].set(jnp.stack([e1, rq1, a1, c1], axis=0), mode="drop")
                    if k_dom > 1:
                        out, state1 = bar((out, state1))
                    s1_saved.append((ids1, pos1, z1, elem1, own1, real1, state1, cand))

                out = jax.lax.psum(out, "d")
                e_local, raw_q, a0, c6 = out[0], out[1], out[2], out[3]
                q = raw_q + (q_total - raw_q.astype(acc).sum().astype(dt)) / n

                # ---- Sweep 2: long-range (sub-filtered from Sweep 1 when halo_lr <= halo) ----
                lrs = jnp.zeros((4, n), dt)
                f_part = jnp.zeros((n, 3), dt)
                max_m2 = jnp.int32(0)
                min_m2 = jnp.int32(n_pad2)
                for j in range(k_dom):
                    ids1, pos1, z1, elem1, own1, real1, _, cand = s1_saved[j]
                    if sub_lr:
                        ids2, pos2, z2, elem2, own2, real2, m2 = self._cut_sub_lr(
                            ids1, pos1, z1, elem1, own1, real1, n_pad2, d2_, z_dummy, lut_z_dummy)
                    elif all_nbrs:
                        ids2, pos2, z2, elem2, own2, real2, m2 = self._cut_from_R(
                            R_, dom, z_, lut_, i3_s[0, j], fl_s[0, j], h_lr, d2_, z_dummy, n_pad2)
                    else:
                        ids2, pos2, z2, elem2, own2, real2, m2 = self._cut_from_cand(
                            R_, dom, z_, lut_, cand, i3_s[0, j], fl_s[0, j], h_lr, d2_, z_dummy, n_pad2)
                    max_m2 = jnp.maximum(max_m2, m2)
                    min_m2 = jnp.minimum(min_m2, m2)
                    lrs, f_part = _lr_domain(ids2, pos2, z2, elem2, own2, q, a0, c6, lrs, f_part)
                    if k_dom > 1:
                        lrs, f_part = bar((lrs, f_part))

                lrs = jax.lax.psum(lrs, "d")
                e_lr, gq, ga0, gc6 = lrs[0], lrs[1], lrs[2], lrs[3]
                energy = e_local.astype(acc).sum() + e_lr.astype(acc).sum()
                g_raw = gq - (gq.astype(acc).sum() / n).astype(dt)

                # ---- Sweep 3: backward-only reusing Sweep 1's saved activations ----
                for j in range(k_dom):
                    ids1, pos1, z1, elem1, own1, real1, state1, _ = s1_saved[j]
                    if j > 0:
                        f_part, state1 = bar((f_part, state1))
                    w = own1.astype(dt)
                    gr = g_raw.at[ids1].get(mode="fill", fill_value=0.0) * w
                    ga = ga0.at[ids1].get(mode="fill", fill_value=0.0) * w
                    gc = gc6.at[ids1].get(mode="fill", fill_value=0.0) * w
                    rows = jnp.where(real1, ids1, n)
                    f3_sr, nbr, cnt, pp, saved, x = state1
                    with eng1._atoms(z1, elem1):
                        f_loc = self._bwd_saved_cuda(eng1, pos1, f3_sr, nbr, cnt, pp, saved, x, w, gr, ga, gc)
                    f_part = f_part.at[rows].add(f_loc, mode="drop")

            f = jax.lax.psum(f_part, "d")
            over = jax.lax.pmax(jnp.stack([
                (max_m1 > n_pad1).astype(jnp.int32),
                (max_m2 > n_pad2).astype(jnp.int32),
                (max_cnt > K1).astype(jnp.int32),
                ((n_pad1 - min_m1) > cap1).astype(jnp.int32),
                ((n_pad2 - min_m2) > cap2).astype(jnp.int32),
                m_dom_over,
            ]), "d")
            return energy, f, over

        spec_rep = PartitionSpec()
        spec_d = PartitionSpec("d")
        fn = jax.jit(jax.shard_map(
            body, mesh=self._mesh,
            in_specs=(spec_rep, spec_rep, spec_rep, spec_rep, spec_rep, spec_d, spec_d, spec_d),
            out_specs=(spec_rep, spec_rep, spec_rep),
            check_vma=False,
        ))
        self._sm = dict(
            rdtype=rdtype, rep=rep, fn=fn, K=K1, mode=("lean" if use_lean else "kept"),
            args=(z_rep, lut_rep, d1_rep, d2_rep, idx3_sh, flat_sh, nbrs_sh),
        )
        return self._sm

    def _energy_forces_shard_map(self, R):
        t0 = time.perf_counter()
        if self._sm is None or self._sm["rdtype"] != R.dtype:
            counts_loc, counts_lr = self._measure_counts_on_dev0(R)
            if self._build_shard_map(R, counts_loc, counts_lr) is None:
                return None
        lean_env = os.environ.get("SO3LR_DOMAINS_LEAN", "auto").strip().lower()
        for _ in range(MAX_REBUILDS + 2):
            sm = self._sm
            R_rep = jax.device_put(R, sm["rep"])
            try:
                energy, f, over = sm["fn"](R_rep, *sm["args"])
                over_arr = np.asarray(over.addressable_shards[0].data)
            except Exception as exc:
                if not _is_oom(exc):
                    raise
                # Runtime OOM fallback: kept -> lean -> threaded (never abort on tight estimate).
                K_cur, mode_cur = sm["K"], sm["mode"]
                self._sm = None
                gc.collect()
                if mode_cur == "kept" and lean_env not in ("0", "false", "no", "off"):
                    counts_loc, counts_lr = self._measure_counts_on_dev0(R)
                    if self._build_shard_map(R, counts_loc, counts_lr, K_override=K_cur, force_lean=True) is not None:
                        continue
                self._sm_disabled = True
                self._sm_oom = True
                return None
            if not over_arr.any():
                e0 = energy.addressable_shards[0].data
                f0 = f.addressable_shards[0].data
                self.timings = {"total": time.perf_counter() - t0}
                return e0, f0
            K_new = int(math.ceil(sm["K"] * 1.25 / 16) * 16) if over_arr[2] else sm["K"]
            counts_loc, counts_lr = self._measure_counts_on_dev0(R)
            if self._build_shard_map(R, counts_loc, counts_lr, K_override=K_new,
                                     force_lean=(sm["mode"] == "lean")) is None:
                return None
        raise RuntimeError(f"Flash domains: overflowed again after {MAX_REBUILDS} rebuilds")

    # ---- the force call --------------------------------------------------------------
    def energy_forces(self, R):
        """(energy, forces [n, 3]) at positions R [n, 3] (float64 keeps the displacements
        in float64, as FlashSO3LR), on the first device."""
        with jax.default_matmul_precision(self.matmul_precision):
            return self._energy_forces(R)

    def _energy_forces(self, R):
        R = jnp.asarray(R)
        R = R if R.dtype == jnp.float64 else R.astype(self.dtype)
        if self._can_shard_map():
            res = self._energy_forces_shard_map(R)
            if res is not None:
                return res
        n, dt = self.n, self.dtype
        acc = jnp.promote_types(dt, R.dtype)
        self.timings = {}
        clock = [time.perf_counter()]
        each = self._each

        def lap(phase, *arrays):
            jax.block_until_ready(arrays)
            now = time.perf_counter()
            self.timings[phase] = now - clock[0]
            clock[0] = now

        # the positions, each atom's domain and the atoms sorted by domain on every device
        Rs = self._replicate(R)
        if self._all_nbrs:
            if "dom_only" not in self._cuts:
                self._cuts["dom_only"] = jax.jit(self._domain_of)
            dom_fn = self._cuts["dom_only"]
            doms = each(lambda p: dom_fn(Rs[p]))
            indexes = [None] * len(self.devices)
        else:
            dom_idx_fn = self._domain_index_fn()
            di = each(lambda p: dom_idx_fn(Rs[p]))
            doms = [r[0] for r in di]
            indexes = [(r[1], r[2], r[3]) for r in di]
            m = int(di[0][4])
            if m > self._m_pad:
                self._m_pad = _pad(m)
        cands_by_dev, counts_loc, counts_lr = self._prepare_cands(Rs, indexes)

        # 1. each domain's own atoms' local energies, charges and ratios (row n: dropped)
        # Cache Sweep 1's cuts & forward activations only when the per-device domains fit
        # in device memory in kept CUDA mode (including k_dom == 1; skipped if shard_map
        # already fell back for memory) so Sweep 3 runs backward-only safely.
        P = len(self.devices)
        k_dom_max = -(-self.nd // P)
        n_pad1_est = max(self._shape.get(1, (0, 0.0))[0], _pad(max(counts_loc)))
        cache_fwd = False
        if not self._sm_oom and self.dtype == jnp.float32 and self.engine_kw.get("keep_layer_inputs", True):
            from .cuda import saved_state_bytes
            from .engine import neighbour_rows
            from .md import _free_bytes
            prec = self.engine_kw.get("kernel_precision")
            K_est = max(int(self.engine_kw.get("max_neighbours") or neighbour_rows(self.rc)), 64)
            one_b = saved_state_bytes(n_pad1_est, K_est, self.statics, prec)
            est_b = k_dom_max * one_b + one_b // 3
            cache_fwd = est_b < _DOMAINS_STATE_MEM_FRAC * _free_bytes()
        s1_cuts = [[] for _ in self.devices] if cache_fwd else None
        s1_states = [[] for _ in self.devices] if cache_fwd else None
        out = each(lambda p: _zeros_4n(n, dt))

        def per_atom(p, eng, pos, extra):
            if (cache_fwd and eng.cuda_kernels is not None and eng.cuda_kernels.chunk is None):
                k_before, ch_before = eng.K, eng.cuda_kernels.chunk
                (e, rq, a, c), state = self._local_forward_keep(eng, pos)
                k_after = eng.K
                ch_after = eng.cuda_kernels.chunk if eng.cuda_kernels is not None else None
                if (k_after, ch_after) != (k_before, ch_before):
                    # Earlier domains on this engine were built at the old (K, chunk): drop them
                    # now so Sweep 3 falls back cleanly instead of reading mismatched sizes.
                    for prev_i in range(len(s1_states[p])):
                        s1_states[p][prev_i] = None
                s1_states[p].append((k_after, ch_after, state) if state is not None else None)
            else:
                e, rq, a, c = self._local_forward(eng, pos)
                if cache_fwd:
                    s1_states[p].append(None)
            out[p] = _scatter_set4(out[p], extra[0], e, rq, a, c)
        self._sweep(Rs, doms, self.halo, 1, per_atom, lambda p, ids, own, real: [_mine_ids_jit(own, ids, n)],
                    pre=(cands_by_dev, counts_loc), save_cut=s1_cuts)
        out = self._summed(out)
        e_local = out[0][0]
        raw_q = [v[1] for v in out]
        a0 = [v[2] for v in out]
        c6 = [v[3] for v in out]
        del out
        lap("1. per-atom values", e_local, raw_q, a0, c6)

        # 2. the long range of each domain's own atoms, from the equilibrated charges
        q = each(lambda p: _equil_jit(raw_q[p], self.q_total, n, acc))
        del raw_q
        lrs = each(lambda p: _zeros_4n(n, dt))
        f_parts = each(lambda p: _zeros_n3(n, dt))

        def lr_prep(p, ids, own, real):
            return _lr_prep_jit(q[p], a0[p], c6[p], ids, own, n)

        def long_range(p, eng, pos, extra):
            mine, qd, ad, cd = extra
            e, gq, ga, gc, f = self._long_range(eng, pos, qd, ad, cd)
            lrs[p], f_parts[p] = _scatter_set_lr(lrs[p], f_parts[p], mine, e, gq, ga, gc, f)
        self._sweep(Rs, doms, self.halo_lr, 2, long_range, lr_prep, pre=(cands_by_dev, counts_lr))
        del q, a0, c6
        lrs = self._summed(lrs)
        e_lr = lrs[0][0]
        gq = [v[1] for v in lrs]
        ga0 = [v[2] for v in lrs]
        gc6 = [v[3] for v in lrs]
        del lrs
        energy = e_local.astype(acc).sum() + e_lr.astype(acc).sum()
        # dE/d(raw charge): through the shift that equilibrates the charges
        g_raw = each(lambda p: _center_jit(gq[p], n, acc))
        del e_local, e_lr, gq
        lap("2. long range", f_parts, g_raw)

        # 3. each domain backpropagates its own atoms' terms; the gradients with respect to
        # its halo too are partial forces, summed over the domains (and the devices, with the
        # long range's forces)
        def forces_prep(p, ids, own, real):
            return _forces_prep_jit(g_raw[p], ga0[p], gc6[p], ids, own, real, n)

        if cache_fwd:
            def work_bwd(p):
                for idx_c in range(len(s1_cuts[p])):
                    eng, ids, pos, zz, elem, own, real = s1_cuts[p][idx_c]
                    s1_cuts[p][idx_c] = None
                    eng.z, eng.elem = zz, elem
                    w, gr, ga, gc, rows = forces_prep(p, ids, own, real)
                    entry = s1_states[p][idx_c]
                    s1_states[p][idx_c] = None
                    if (entry is not None and eng.cuda_kernels is not None
                            and (eng.K, eng.cuda_kernels.chunk) == (entry[0], entry[1])
                            and entry[2][3] is not None):
                        f3_sr, nbr, cnt, pp, saved, x = entry[2]
                        del entry
                        f_loc = self._local_forces_from_saved(eng, pos, f3_sr, nbr, cnt, pp, saved, x, w, gr, ga, gc)
                        del f3_sr, nbr, cnt, pp, saved, x
                    else:
                        del entry
                        f_loc = self._local_forces(eng, pos, w, gr, ga, gc)
                    f_parts[p] = _scatter_add(f_parts[p], rows, f_loc)
            each(work_bwd)
            s1_cuts.clear()
            s1_states.clear()
        else:
            def forces(p, eng, pos, extra):
                w, gr, ga, gc, rows = extra
                f_parts[p] = _scatter_add(f_parts[p], rows, self._local_forces(eng, pos, w, gr, ga, gc))
            self._sweep(Rs, doms, self.halo, 3, forces, forces_prep, pre=(cands_by_dev, counts_loc))
        del g_raw, ga0, gc6, Rs, doms, indexes, cands_by_dev
        f = self._summed(f_parts, everywhere=False)[0]
        lap("3. forces", f)
        return energy, f

    energy_forces_staged = energy_forces
