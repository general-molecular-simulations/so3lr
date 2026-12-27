"""The CUDA kernels built with nvcc on first use, each library cached by its source (and the
headers), flags, the compiler's version, the GPU architecture and the JAX version
(``$SO3LR_CUDA_CACHE``, default ``~/.cache/so3lr/flash_cuda``). The attention kernels' tiles
are the largest whose shared memory fits the GPU's (``tiles`` / ``fast_tiles``).
``$SO3LR_CUDA_PRECISION`` (or ``$SO3LR_FLASH_PRECISION``) selects ``strict`` (TF32 x3
everywhere) or ``fast`` (FP16 attention + 22-bit FP16x3 per-atom MLPs).
``$SO3LR_CUDA_FLAGS`` adds nvcc options: ``-lineinfo``, or ``-DNOPAIR`` for a timing-only
long-range build (wrong results)."""
import ctypes
import functools
import glob
import hashlib
import itertools
import logging
import os
import shutil
import subprocess
import tempfile
from typing import NamedTuple

import jax

from ..check import is_rocm

logger = logging.getLogger("SO3LR")
HERE = os.path.dirname(os.path.abspath(__file__))
_UMASK = os.umask(0o022)
os.umask(_UMASK)


class BuildError(RuntimeError):
    """nvcc failed, or a built library does not load."""


def cuda_precision(precision=None, default="strict"):
    """Resolved CUDA precision mode: 'strict' (TF32 x3 everywhere) or 'fast' (FP16 attention
    + 22-bit FP16x3 per-atom MLPs)."""
    from ..engine import resolve_kernel_precision
    return resolve_kernel_precision(precision, default=default)[0]


# library: (source, flags) for a model variant. The attention kernels: producer warps fill a
# stage per tile of pairs, a consumer warp per channel and head takes it (double buffered:
# two stages). In strict mode (TF32 x3), four heads (so3lr-tauri-s/m, so3lr) run the forward
# one channel per CTA (two CTAs an SM where they fit) and the backward both channels in one
# CTA; eight heads (so3lr-tauri-l) run a channel per CTA in both, the backward's two channel
# CTAs writing two copies of the per-pair forces and ev gradients (``bwd_copies``). In fast
# mode (FP16 tensor cores, FP16 Wst, FP32 QKV/SC, rank 32), both channels fit in one CTA on GPUs
# with enough shared memory, falling back to channel-split tiles on smaller-smem GPUs
# (``fast_tiles``). Where the shared memory is smaller, the tiles are (``tiles``). The
# gather: two warps per atom (four with eight heads). The long range: fast math.
def kernel_flags(variant, precision=None, qk16=None, tilted=False):
    """{"geom", "post", "fwd", "bwd", "lr"}: (source, flags) for ``variant`` = (features,
    heads, components, hidden units, degrees as nibbles, rank) on this GPU. tilted: for a box
    that is not orthorhombic (cell.cuh), which the geometry and the long range alone see."""
    prec = cuda_precision(precision)
    extra = _extra_flags()
    if prec == "strict":
        NH, M = variant[1], variant[2]
        t = tiles(variant)
        v = _variant_defines(variant)
        lim_b, lim_sm, res_sm = smem()
        lim = min(lim_b, lim_sm - res_sm)
        df_b = 4 * t["bwd"].stages * t["bwd"].pairs * M
        b3_cache = 0
        if (t["bwd"].smem + 2 * df_b <= lim
                and t["bwd"].ctas * (t["bwd"].smem + 2 * df_b + res_sm) <= lim_sm):
            b3_cache = 2
        elif (t["bwd"].smem + df_b <= lim
                and t["bwd"].ctas * (t["bwd"].smem + df_b + res_sm) <= lim_sm):
            b3_cache = 1
        b3_f = [f"-DB3_CACHE_DF={b3_cache}", f"-DB3_SMEM_LIM={lim}"] if b3_cache else []
        fwd_npw = ["-DNPW=8"] if (NH == 8 and t["fwd"].pairs >= 32) else []
        bwd_npw = ["-DNPW=8"] if (NH == 8 and t["bwd"].pairs >= 32) else []
        fwd_f = v + t["fwd"].flags() + ["-DPREC=0", "-DWST_FMT=0", "-DQK16=0", "-DV16=0", "-DG16=0",
                                        "-DRAD16_F=0", "-DRAD16_D=0", "-DCHUNK_SCHED=8"] + fwd_npw + extra
        bwd_f = v + t["bwd"].flags() + ["-DPREC=0", "-DWST_FMT=0", "-DQK16=0", "-DV16=0", "-DG16=0",
                                        "-DRAD16_F=0", "-DRAD16_D=0",
                                        "-DGSPLIT=2", "-DGUNROLL=2", "-DGMINBLK=2"] + bwd_npw + b3_f + extra
    else:
        NH = variant[1]
        is_qk16 = True if qk16 is None else bool(qk16)
        tf = fast_tiles(variant)
        vf = _variant_defines(variant[:5] + (32,))
        pack_f = [f"-DQK16={int(is_qk16)}", "-DV16=1", "-DG16=1", "-DRAD16_F=2", "-DRAD16_D=2"]
        fwd_npw = ["-DNPW=8"] if (NH == 8 and not tf["fwd"].split) else []
        fwd_f = vf + tf["fwd"].flags() + ["-DPREC=3", "-DWST_FMT=1"] + pack_f + fwd_npw + ["-DCHUNK_SCHED=8"] + extra
        bwd_extra = []
        if not tf["bwd"].split:
            if tf["bwd"].v4:
                bwd_extra += ["-DUSE_BWD_V4", f"-DBWD_DU16={int(tf['bwd'].du16)}"]
            if NH == 8:
                bwd_extra.append("-DNPW=8")
            gsplit = 1 if NH == 4 else 2
            gminblk = 3 if is_qk16 else 2
            bwd_extra += [f"-DGSPLIT={gsplit}", "-DGUNROLL=2", f"-DGMINBLK={gminblk}"]
        else:
            bwd_extra += ["-DGSPLIT=2"]
        bwd_f = vf + tf["bwd"].flags() + ["-DPREC=3", "-DWST_FMT=1"] + pack_f + bwd_extra + extra
    return {
        "geom": ("geom.cu", _cell_flags(tilted) + extra),
        "post": ("post.cu", [f"-DVF={variant[0]}"] + extra),
        "fwd": ("attn_pair7.cu", fwd_f),
        "bwd": ("attn_bwd7.cu", bwd_f),
        "lr": ("lr.cu", ["--use_fast_math"] + _cell_flags(tilted) + extra),
    }


def layer0_flags(variant, elements, tilted=False):
    """(source, flags) of layer 0's table kernels (layer0.cu) for ``variant`` and systems of up
    to ``elements`` elements (a power of two: the per-atom sums per element are registers)."""
    return "layer0.cu", _variant_defines(variant) + [f"-DVT={elements}"] + _cell_flags(tilted) + _extra_flags()


def _cell_flags(tilted):
    return ["-DSO3LR_TRICLINIC"] if tilted else []


def _variant_defines(variant):
    F, NH, M, SH, degs, rank = variant
    return [f"-DVF={F}", f"-DVNH={NH}", f"-DVM={M}", f"-DVSH={SH}", f"-DVDEGS={degs:#x}", f"-DRANK={rank}"]


def _extra_flags():
    return os.environ.get("SO3LR_CUDA_FLAGS", "").split()


def bwd_copies(variant, precision=None):
    """The copies of the per-pair forces and ev gradients the backward of ``variant`` writes:
    one per channel where each channel runs in its own CTA."""
    prec = cuda_precision(precision)
    t = tiles(variant) if prec == "strict" else fast_tiles(variant)
    return 2 if t["bwd"].split else 1


class Tile(NamedTuple):
    """An attention kernel's tiles: pairs per tile, pipeline stages, a CTA per channel, CTAs an
    SM holds (the registers' bound), its shared memory per CTA in bytes, and (for fast-mode
    backward) whether ``bwd7_v4`` and FP16 ``S.DU`` are selected."""
    pairs: int
    stages: int
    split: bool
    ctas: int
    smem: int
    v4: bool = False
    du16: bool = False

    def flags(self):
        return (["-DCHSPLIT"] if self.split else []) + [f"-DTP={self.pairs}", f"-DNSTAGES={self.stages}",
                                                       f"-DCTAS={self.ctas}", f"-DSMEM={self.smem}"]


def fwd_smem(variant, pairs, stages, split):
    """The forward's shared memory per CTA in bytes (strict TF32 x3; attn_pair7.cu asserts the
    same): a channel's weights [FC][KD + 4], the stages of a tile of pairs (their [hz |
    coefficients] rows, records, cutoffs and scores), the filters' first layer, and channel bias.
    It always runs a CTA per channel (split, as bwd_smem's, is not read)."""
    F, NH, _, SH, _, R = variant
    FC, KD = 32 * NH, SH + R
    return 4 * (FC * (KD + 4) + 2 * (NH + 1) * SH + F) + stages * pairs * (4 * (KD + 4) + 20 + 8 * NH)


def bwd_smem(variant, pairs, stages, split):
    """The backward's total (dynamic + static) shared memory per CTA in bytes (strict TF32 x3;
    attn_bwd7.cu asserts the same): its channels' weights (V transposed, wb), the stages of a
    tile of pairs, the epilogue's partials, and the filters' first layer WA[NCH_B]. split: a
    CTA per channel."""
    _, NH, M, SH, _, R = variant
    FC, nch = 32 * NH, 1 if split else 2
    ncw = nch * NH                                       # consumer warps
    gfvs = ((M + 6 + 31) // 32) * 32
    w_bytes = 4 * nch * (FC * (R + 4) + SH * (FC + 4))
    stage = pairs * (4 * nch * (SH + R + 12) + 32 * NH + 48)
    epi = ((4 * pairs * (ncw * NH + 2 * ncw + 6 * NH + gfvs) + 15) // 16) * 16
    static = 4 * nch * (NH + 1) * SH
    return w_bytes + stages * stage + epi + static


def fwd_fast_smem(variant, pairs, stages, split):
    """Exact total (dynamic + static) shared memory per CTA in bytes for fast (PREC=3, R=32)
    att_pair_v3 (attn_pair7.cu asserts the same)."""
    F, NH, _, SH, _, _ = variant
    R = 32
    FC, nch = 32 * NH, 1 if split else 2
    kd_str = SH + R + 8
    bs_bytes = ((2 * nch * FC * kd_str + 15) // 16) * 16
    a_bytes = ((2 * nch * pairs * kd_str + 15) // 16) * 16
    stage = a_bytes + pairs * (20 + 8 * nch * NH)
    static = 4 * (2 * (NH + 1) * SH + nch * F)
    return bs_bytes + stages * stage + static


def bwd_fast_smem(variant, pairs, stages, split, v4=False, du16=True):
    """Exact total (dynamic + static) shared memory per CTA in bytes for fast (PREC=3, R=32)
    bwd7_v3 / bwd7_v4 (attn_bwd7.cu asserts the same)."""
    _, NH, M, SH, _, _ = variant
    R = 32
    FC, nch = 32 * NH, 1 if split else 2
    ncw = nch * NH
    kd_str = SH + R + 8
    gfvs = ((M + 6 + 31) // 32) * 32
    w_bytes = ((2 * nch * FC * kd_str + 15) // 16) * 16
    if v4:
        tp_str = pairs + 1
        epi_parts = 16 if (ncw == 16 and M % 16 == 0) else 8
        du_bytes = (2 * nch * pairs * (R + 8)) if du16 else (4 * nch * pairs * (R + 4))
        stage_raw = (2 * nch * pairs * (SH + 8) + du_bytes + 32 * NH * tp_str + 48 * pairs
                     + 6 * M * pairs)
        stage = ((stage_raw + 15) // 16) * 16
        epi_raw = 4 * (ncw * NH * tp_str + 2 * ncw * tp_str + pairs * NH * 6
                       + epi_parts * 3 * tp_str + gfvs * tp_str)
        epi = ((epi_raw + 15) // 16) * 16
        static = 4 * 2 * (NH + 1) * SH + 2 * 2 * 8 * (SH + 8)
    else:
        dz_elem = 2 if nch == 2 else 4
        stage = ((pairs * (dz_elem * nch * (SH + 8) + 4 * nch * (R + 4) + 32 * NH + 48) + 15) // 16) * 16
        epi = ((4 * pairs * (ncw * NH + 2 * ncw + 6 * NH + gfvs) + 15) // 16) * 16
        static = 4 * nch * (NH + 1) * SH + 2 * nch * 8 * (SH + 8)
    return w_bytes + stages * stage + epi + static


def tiles(variant):
    """{"fwd", "bwd"}: the strict (TF32 x3) attention kernels' Tile on this GPU, or None where
    none fits its shared memory. Of the tiles that fit a block (the largest first, two stages
    before one, the backward's channels in one CTA before a CTA each), the first of which an
    SM holds as many CTAs as the kernel is written for (two where a CTA has four heads), else
    the first."""
    return _tiles(variant, smem())


def fast_tiles(variant):
    """{"fwd", "bwd"}: the fast (FP16) attention kernels' Tile on this GPU, or None where none
    fits its shared memory. Falls back to channel-split tiles on GPUs with smaller per-block
    shared memory."""
    return _fast_tiles(variant, smem())


@functools.cache
def _tiles(variant, limits):
    per_block, per_sm, reserved = limits
    NH = variant[1]

    def pick(size, pairs, splits):
        first = None
        for split, stages, p in itertools.product(splits, (2, 1), pairs):
            nbytes = size(variant, p, stages, split)
            if nbytes <= min(per_block, per_sm - reserved):
                most = 2 if split and NH == 4 else 1
                t = Tile(p, stages, split, min(most, per_sm // (nbytes + reserved)), nbytes)
                if t.ctas == most:
                    return t
                first = first or t
        return first
    fwd = pick(fwd_smem, (64, 32, 16), (True,))
    bwd = pick(bwd_smem, (32, 16), (False, True) if NH == 4 else (True,))
    return None if fwd is None or bwd is None else {"fwd": fwd, "bwd": bwd}


@functools.cache
def _fast_bwd_mode(variant, limits):
    """Best fast-mode backward tile ``(split, v4, du16, ctas, smem)`` fitting ``limits``.
    Within ``bwd7_v4`` (for ``M == 6 * NH``), keeps FP32 ``S.DU`` wherever shared memory allows
    at the same CTA occupancy (e.g. >= 163 KB opt-in for ``NH=4`` and >= 227 KB for ``NH=8``),
    falling back to FP16 ``S.DU`` at 99 KB or ``bwd7_v3`` below 97 KB."""
    per_block, per_sm, reserved = limits
    lim = min(per_block, per_sm - reserved)
    NH, M = variant[1], variant[2]
    fits = []
    for split, v4, du16 in ((False, True, False), (False, True, True), (False, False, False), (True, False, False)):
        if v4 and M != 6 * NH:
            continue
        s = bwd_fast_smem(variant, 32, 2, split, v4=v4, du16=du16)
        if s <= lim:
            ctas = 2 if (NH == 4 and not split and per_sm >= 2 * (s + reserved)) else 1
            fits.append(((not split, v4, ctas, not du16), (split, v4, du16, ctas, s)))
    return max(fits)[1] if fits else None


@functools.cache
def _fast_tiles(variant, limits):
    per_block, per_sm, reserved = limits
    lim = min(per_block, per_sm - reserved)
    NH = variant[1]
    fwd_split = (NH == 8)
    fwd_s = fwd_fast_smem(variant, 32, 2, fwd_split)
    if lim < fwd_s:
        return None
    ctas_f = 2 if ((NH == 4 or fwd_split) and per_sm >= 2 * (fwd_s + reserved)) else 1
    fwd = Tile(32, 2, fwd_split, ctas_f, fwd_s)
    bwd = _fast_bwd_mode(variant, limits)
    if bwd is None:
        return None
    split, v4, du16, ctas, bwd_s = bwd
    return {"fwd": fwd, "bwd": Tile(32, 2, split, ctas, bwd_s, v4, du16)}


@functools.cache
def smem():
    """The first GPU's shared memory in bytes: per block (opt-in), per SM, and the reserve per
    block (the driver's attributes; the process's GPUs taken alike, as for the architecture)."""
    cu, dev = ctypes.CDLL("libcuda.so.1"), ctypes.c_int()
    if cu.cuInit(0) or cu.cuDeviceGet(ctypes.byref(dev), jax.local_devices()[0].local_hardware_id):
        raise BuildError("Flash CUDA kernels: no GPU for the CUDA driver")

    def attribute(a):
        v = ctypes.c_int()
        if cu.cuDeviceGetAttribute(ctypes.byref(v), a, dev):
            raise BuildError(f"Flash CUDA kernels: the GPU's attribute {a} not found (CUDA driver)")
        return v.value
    # CU_DEVICE_ATTRIBUTE_ MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, _PER_MULTIPROCESSOR, RESERVED_SHARED_MEMORY_PER_BLOCK
    return tuple(attribute(a) for a in (97, 81, 111))


def nvcc_path():
    for cand in (os.environ.get("SO3LR_NVCC"), os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc"),
                 shutil.which("nvcc"), "/usr/local/cuda/bin/nvcc"):
        if cand and os.path.isfile(cand):
            return cand
    raise RuntimeError("nvcc not found (set SO3LR_NVCC or CUDA_HOME)")


@functools.cache
def nvcc_version(nvcc):
    """nvcc's version banner: part of the cache key, so a toolkit upgraded in place rebuilds."""
    return subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout


def _sm(dev):
    major, minor = dev.compute_capability.split(".")
    return f"sm_{major}{minor}{'a' if major == '9' else ''}"


def arch():
    """The sm_XX of the first local GPU (sm_90a for compute capability 9)."""
    return _sm(jax.local_devices()[0])


def target(sm):
    """nvcc's flags for the GPUs a library runs on: ``sm``'s machine code alone where every
    local GPU is one; otherwise PTX too, which the others compile for themselves (nvcc then
    compiles everything twice)."""
    if all(_sm(d) == sm for d in jax.local_devices()):
        return [f"--gpu-architecture={sm.replace('sm_', 'compute_')}", f"--gpu-code={sm}"]
    return [f"-arch={sm}"]


@functools.cache
def problem():
    """Why the kernels cannot be built here (None: they can): no GPU, an AMD GPU, one of compute
    capability below 8.0 (the kernels' tensor-core products), no nvcc. Decided once per process."""
    try:
        dev = jax.local_devices()[0]
    except Exception as exc:
        return f"no JAX device ({exc})"
    if dev.platform != "gpu":
        return f"no GPU (this process has {dev.platform})"
    if is_rocm():
        return "an AMD GPU"
    cc = str(getattr(dev, "compute_capability", None))
    if not cc[:1].isdigit() or int(cc.split(".")[0]) < 8:
        return f"a GPU of compute capability {cc} (the kernels need 8.0 or newer)"
    try:
        smem()
    except (OSError, BuildError) as exc:
        return f"the GPU's shared memory unknown ({exc})"
    try:
        nvcc_path()
    except RuntimeError as exc:
        return str(exc)
    return None


def load_kernels(variant, precision=None, qk16=None, tilted=False):
    """{"geom", "post", "fwd", "bwd", "lr"}: the loaded libraries of a model variant on this
    GPU, built where the cache has none: all at once, under a lock (processes starting together
    on an empty cache build once), each keyed on its own source and flags (the shared libraries
    are reused across variants)."""
    libs = _load(kernel_flags(variant, precision, qk16=qk16, tilted=tilted))
    # Opt-in dynamic shared memory up front on JAX's local devices only (never touching
    # other visible GPUs) so CUDA Graph capture never calls cudaFuncSetAttribute.
    devs = sorted({d.local_hardware_id for d in jax.local_devices()})
    for lib_key, fn_name in (("fwd", "InitPair7Smem"), ("bwd", "InitBwd7Smem"), ("post", "InitPostSmem")):
        fn = getattr(libs[lib_key], fn_name, None)
        if fn is not None:
            fn.argtypes = [ctypes.c_int]
            fn.restype = ctypes.c_int
            for dev in devs:
                err = fn(dev)
                if err != 0:
                    raise BuildError(f"Flash CUDA kernels: {fn_name}(dev={dev}) failed with cudaError {err}")
    return libs


def load_layer0(variant, elements, tilted=False):
    """Layer 0's table kernels' library (layer0_flags), built where the cache has none."""
    return _load({"l0": layer0_flags(variant, elements, tilted)})["l0"]


def _load(specs):
    """{name: library} for specs {name: (source, flags)}, built where the cache has none."""
    why = problem()
    if why:
        raise RuntimeError(f"Flash CUDA kernels: {why}")
    nvcc, sm = nvcc_path(), arch()
    gpu = target(sm)
    root = os.environ.get("SO3LR_CUDA_CACHE", os.path.expanduser("~/.cache/so3lr/flash_cuda"))
    os.makedirs(root, exist_ok=True)
    headers = sorted(glob.glob(os.path.join(HERE, "*.cuh")))
    outs = {}
    for name, (src, flags) in specs.items():
        flags = gpu + flags
        h = hashlib.sha256()
        for path in [os.path.join(HERE, src)] + headers:
            with open(path, "rb") as f:
                h.update(f.read())
        h.update((" ".join(flags) + nvcc_version(nvcc) + jax.__version__).encode())
        outs[name] = (os.path.join(root, f"lib_{name}_{h.hexdigest()[:16]}.so"), src, flags)
    if not all(os.path.isfile(out) for out, _, _ in outs.values()):
        import fcntl
        with open(os.path.join(root, ".lock"), "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            _build({name: v for name, v in outs.items() if not os.path.isfile(v[0])}, nvcc, sm)
    libs = {}
    for name, (out, _, _) in outs.items():
        try:
            libs[name] = ctypes.cdll.LoadLibrary(out)
        except OSError as exc:
            raise BuildError(f"Flash CUDA kernels: cannot load {out} ({exc})") from exc
    return libs


def _build(todo, nvcc, sm):
    """nvcc on the libraries in todo {name: (path, source, flags)}, at once; each to its
    path when done."""
    inc = jax.ffi.include_dir()
    procs = {}
    try:
        for name, (out, src, flags) in todo.items():
            fd, tmp = tempfile.mkstemp(prefix=f"{os.path.basename(out)}.", suffix=".tmp", dir=os.path.dirname(out))
            os.close(fd)
            cmd = [nvcc, "-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC",
                   "-diag-suppress", "940,2473,177,550", f"-I{inc}", f"-I{HERE}", *flags,
                   os.path.join(HERE, src), "-o", tmp]
            logger.info("Flash: building CUDA kernel library %s (%s, once)", name, sm)
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            except BaseException:
                if os.path.exists(tmp):
                    os.remove(tmp)
                raise
            procs[name] = (proc, tmp, out, src)
        for proc, tmp, out, src in procs.values():
            _, err = proc.communicate()
            if proc.returncode != 0:
                raise BuildError(f"Flash CUDA kernels: nvcc failed for {src}:\n{err[-4000:]}")
            os.chmod(tmp, 0o777 & ~_UMASK)
            os.replace(tmp, out)
    finally:
        for proc, tmp, _, _ in procs.values():
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
