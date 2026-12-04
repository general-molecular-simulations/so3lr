"""The CUDA kernels built with nvcc on first use, each library cached by its source (and the
headers), flags, the compiler's version, the GPU architecture and the JAX version
(``$SO3LR_CUDA_CACHE``, default ``~/.cache/so3lr/flash_cuda``). The attention kernels' tiles
are the largest whose shared memory fits the GPU's (``tiles``). ``$SO3LR_CUDA_PRECISION``
(or ``$SO3LR_FLASH_PRECISION``) selects ``fast`` (default: FP16 attention + 22-bit FP16x3/TF32x3
per-atom MLPs) or ``strict`` (TF32 x3 everywhere). ``$SO3LR_CUDA_FLAGS``
adds nvcc options."""
import ctypes
import functools
import glob
import hashlib
import itertools
import logging
import os
import shutil
import subprocess
from typing import NamedTuple

import jax

from ..check import is_rocm

logger = logging.getLogger("SO3LR")
HERE = os.path.dirname(os.path.abspath(__file__))
PRECISIONS = ("strict", "fast")


class BuildError(RuntimeError):
    """nvcc failed, or a built library does not load."""


def cuda_precision(precision=None):
    """Resolved CUDA precision mode: 'fast' (default: FP16 attention + 22-bit per-atom MLPs)
    or 'strict' (TF32 x3 everywhere)."""
    if precision is None or precision == "auto":
        env = os.environ.get("SO3LR_CUDA_PRECISION") or os.environ.get("SO3LR_FLASH_PRECISION") or "fast"
        p = env.strip().lower()
    else:
        p = precision.strip().lower()
    if p not in PRECISIONS:
        raise ValueError(f"SO3LR_CUDA_PRECISION must be one of {', '.join(PRECISIONS)} (received {p!r})")
    return p


def kernel_flags(variant, precision=None):
    """{"geom", "fwd", "bwd", "lr"}: (source, flags) for ``variant`` = (features, heads,
    components, hidden units, degrees as nibbles, rank) on this GPU."""
    prec = cuda_precision(precision)
    extra = _extra_flags()
    if prec == "strict":
        t = tiles(variant)
        v = _variant_defines(variant)
        fwd_f = v + t["fwd"].flags() + ["-DPREC=0", "-DWST_FMT=0", "-DQKV16=0", "-DLDM", "-DCHUNK_SCHED=8"] + extra
        bwd_f = v + t["bwd"].flags() + ["-DPREC=0", "-DWST_FMT=0", "-DQKV16=0", "-DSC16=0",
                                        "-DGFV16=0", "-DGSPLIT=2", "-DGUNROLL=2", "-DGMINBLK=3", "-DLDM"] + extra
    else:
        NH = variant[1]
        tf = fast_tiles(variant)
        vf = _variant_defines(variant[:5] + (32,))
        fwd_f = vf + tf["fwd"].flags() + ["-DPREC=3", "-DWST_FMT=1", "-DQKV16=1", "-DCHUNK_SCHED=8"] + extra
        bwd_extra = []
        if NH == 4 and not tf["bwd"].split:
            bwd_extra += ["-DUSE_BWD_V4", "-DGUNROLL=2", "-DGMINBLK=3"]
        elif NH == 8 and not tf["bwd"].split:
            bwd_extra += (["-DUSE_BWD_V4"] if tf["bwd"].smem >= 220000 else []) + ["-DNPW=8", "-DGUNROLL=2", "-DGMINBLK=3"]
        bwd_f = vf + tf["bwd"].flags() + ["-DPREC=3", "-DWST_FMT=1", "-DQKV16=1", "-DSC16=1",
                                          "-DGFV16=0", "-DGSPLIT=2"] + bwd_extra + extra
    return {
        "geom": ("geom.cu", extra),
        "post": ("post.cu", extra),
        "fwd": ("attn_pair7.cu", fwd_f),
        "bwd": ("attn_bwd7.cu", bwd_f),
        "lr": ("lr.cu", ["--use_fast_math"] + extra),
    }


def layer0_flags(variant, elements):
    """(source, flags) of layer 0's table kernels (layer0.cu) for ``variant`` and systems of up
    to ``elements`` elements (a power of two: the per-atom sums per element are registers)."""
    return "layer0.cu", _variant_defines(variant) + [f"-DVT={elements}"] + _extra_flags()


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
    SM holds (the registers' bound), and its shared memory per CTA in bytes."""
    pairs: int
    stages: int
    split: bool
    ctas: int
    smem: int

    def flags(self):
        return (["-DCHSPLIT"] if self.split else []) + [f"-DTP={self.pairs}", f"-DNSTAGES={self.stages}",
                                                       f"-DCTAS={self.ctas}", f"-DSMEM={self.smem}"]


def fwd_smem(variant, pairs, stages, split):
    """The forward's shared memory per CTA in bytes (strict TF32 x3)."""
    _, NH, _, SH, _, R = variant
    FC, KD = 32 * NH, SH + R
    return 4 * (FC * (KD + 4) + 2 * (NH + 1) * SH) + stages * pairs * (4 * (KD + 4) + 20 + 8 * NH)


def bwd_smem(variant, pairs, stages, split):
    """The backward's shared memory per CTA in bytes (strict TF32 x3)."""
    _, NH, _, SH, _, R = variant
    FC, nch = 32 * NH, 1 if split else 2
    ncw = nch * NH
    stage = pairs * (4 * nch * (SH + R + 12) + 32 * NH + 48)
    epi = 4 * pairs * (ncw * NH + 2 * ncw + 10 * NH)
    return 4 * (nch * FC * (R + 4) + nch * SH * (FC + 4) + 2 * (NH + 1) * SH) + stages * stage + epi


def tiles(variant):
    """{"fwd", "bwd"}: the strict (TF32 x3) attention kernels' Tile on this GPU, or None where
    none fits its shared memory."""
    return _tiles(variant, smem())


def fast_tiles(variant):
    """{"fwd", "bwd"}: the FP16 attention kernels' Tile on this GPU, or None where none fits."""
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
def _fast_tiles(variant, limits):
    per_block, per_sm, reserved = limits
    lim = min(per_block, per_sm - reserved)
    NH = variant[1]
    if NH == 4:
        if lim < 64000:
            return None
        fwd = Tile(32, 2, False, 2 if per_sm >= 2 * (62000 + reserved) else 1, 61952)
        if lim >= 92000:
            bwd = Tile(32, 2, False, 2 if per_sm >= 2 * (93184 + reserved) else 1, 90624)
        else:
            bwd = Tile(32, 2, True, 1, 56000)
        return {"fwd": fwd, "bwd": bwd}
    # NH == 8 (so3lr-tauri-l)
    if lim < 118000:
        return None
    fwd = Tile(32, 2, True, 2 if per_sm >= 2 * (77000 + reserved) else 1, 76544)
    if lim >= 227000:
        bwd = Tile(32, 2, False, 1, 220160)
    elif lim >= 204800:
        bwd = Tile(32, 2, False, 1, 200448)
    else:
        bwd = Tile(32, 2, True, 1, 114000)
    return {"fwd": fwd, "bwd": bwd}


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


def arch():
    """The sm_XX of the first GPU (sm_90a for compute capability 9)."""
    major, minor = jax.devices()[0].compute_capability.split(".")
    return f"sm_{major}{minor}{'a' if major == '9' else ''}"


@functools.cache
def problem():
    """Why the kernels cannot be built here (None: they can): no GPU, an AMD GPU, one of compute
    capability below 8.0 (the kernels' tensor-core products), no nvcc. Decided once per process."""
    try:
        dev = jax.devices()[0]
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


def load_kernels(variant, precision=None):
    """{"geom", "fwd", "bwd", "lr"}: the loaded libraries of a model variant on this GPU, built
    where the cache has none."""
    libs = _load(kernel_flags(variant, precision))
    # Opt-in dynamic shared memory up front so CUDA Graph capture never calls cudaFuncSetAttribute.
    if hasattr(libs["fwd"], "InitPair7Smem"):
        err = libs["fwd"].InitPair7Smem()
        if err != 0:
            raise BuildError(f"Flash CUDA kernels: InitPair7Smem failed with cudaError {err}")
    if hasattr(libs["bwd"], "InitBwd7Smem"):
        err = libs["bwd"].InitBwd7Smem()
        if err != 0:
            raise BuildError(f"Flash CUDA kernels: InitBwd7Smem failed with cudaError {err}")
    if hasattr(libs["post"], "InitPostSmem"):
        err = libs["post"].InitPostSmem()
        if err != 0:
            raise BuildError(f"Flash CUDA kernels: InitPostSmem failed with cudaError {err}")
    return libs


def load_layer0(variant, elements):
    """Layer 0's table kernels' library (layer0_flags), built where the cache has none."""
    return _load({"l0": layer0_flags(variant, elements)})["l0"]


def _load(specs):
    """{name: library} for specs {name: (source, flags)}, built where the cache has none."""
    why = problem()
    if why:
        raise RuntimeError(f"Flash CUDA kernels: {why}")
    nvcc, sm = nvcc_path(), arch()
    root = os.environ.get("SO3LR_CUDA_CACHE", os.path.expanduser("~/.cache/so3lr/flash_cuda"))
    os.makedirs(root, exist_ok=True)
    headers = sorted(glob.glob(os.path.join(HERE, "*.cuh")))
    outs = {}
    for name, (src, flags) in specs.items():
        h = hashlib.sha256()
        for path in [os.path.join(HERE, src)] + headers:
            with open(path, "rb") as f:
                h.update(f.read())
        h.update((" ".join(flags) + nvcc_version(nvcc) + sm + jax.__version__).encode())
        outs[name] = (os.path.join(root, f"lib_{name}_{h.hexdigest()[:16]}.so"), src, flags)
    if not all(os.path.isfile(out) for out, _, _ in outs.values()):
        import fcntl
        with open(os.path.join(root, ".lock"), "w") as lock:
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
    for name, (out, src, flags) in todo.items():
        tmp = f"{out}.{os.getpid()}.tmp"
        cmd = [nvcc, "-O3", f"-arch={sm}", "-std=c++17", "--shared", "-Xcompiler", "-fPIC",
               "-diag-suppress", "940,2473,177,550", f"-I{inc}", f"-I{HERE}", *flags, os.path.join(HERE, src), "-o", tmp]
        logger.info("Flash: building CUDA kernel library %s (%s, once)", name, sm)
        procs[name] = (subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True), tmp, out, src)
    try:
        for proc, tmp, out, src in procs.values():
            _, err = proc.communicate()
            if proc.returncode != 0:
                raise BuildError(f"Flash CUDA kernels: nvcc failed for {src}:\n{err[-4000:]}")
            os.replace(tmp, out)
    finally:
        for proc, tmp, _, _ in procs.values():
            if proc.poll() is None:
                proc.kill()
            if os.path.exists(tmp):
                os.remove(tmp)
