"""The CPU engine's C++ kernels (OpenMP on Linux, native C++ thread pool on macOS, XLA FFI on the
CPU), built with the system's C++ compiler on first use and cached by the source, flags, the
compiler's version, the CPU model (``-march=native``; plus ``+sme2`` / ``+sme-f64f64`` where
supported) and the JAX version (``$SO3LR_CPU_CACHE``, default ``~/.cache/so3lr/flash_cpu``).
``$SO3LR_CXX`` names the compiler (default g++, then c++). The kernels are C++17 with GCC vector
extensions and ``__builtin_bit_cast``: GCC 11 or newer (11.3, 11.5, 12.3, 13.3 and 14.2 build
them; the system g++ 8.5 of RHEL 8 does not: load a newer GCC, or point ``$SO3LR_CXX`` at one),
or Apple clang on macOS. A first build takes a few minutes."""
import ctypes
import functools
import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading

try:
    import fcntl
except ImportError:
    fcntl = None

import jax

_UMASK = os.umask(0o022)
os.umask(_UMASK)
_LOAD_LOCK = threading.Lock()

logger = logging.getLogger("SO3LR")
HERE = os.path.dirname(os.path.abspath(__file__))
FLAGS = ["-O3", "-std=c++17", "-fPIC", "-fno-math-errno", "-fno-trapping-math", "-Wno-unknown-pragmas"]
SOURCES = ("attn.cc", "terms.cc", "rows.cc", "pme.cc", "post.cc", "serial.cc")
WIDTH_MACROS = ("VF", "VNH", "VM", "VSH")
_WIDTH_MACRO_RE = re.compile(rb"\b(?:VF|VNH|VM|VSH)\b")
SYMBOLS = {"attn_fwd": "AttnFwd", "attn_bwd": "AttnBwd", "l0_bwd": "L0Bwd", "rep": "Rep",
           "postproj_fwd": "PostProjFwd", "projpost_bwd": "ProjPostBwd",
           "postheads_fwd": "PostHeadsFwd", "headspost_bwd": "HeadsPostBwd"}
LR_SYMBOLS = ("F32", "F64", "D32")   # the long range, geometry: positions and model float32, float64, or 64 and 32


class BuildError(RuntimeError):
    """The compiler failed, or a built library does not load."""


def compiler():
    env = (os.environ.get("SO3LR_CXX") or "").strip()
    if env:
        return shutil.which(env)
    for name in ("g++", "c++"):
        cand = shutil.which(name)
        if cand:
            return cand
    return None


@functools.cache
def compiler_version(cxx):
    try:
        r = subprocess.run([cxx, "--version"], capture_output=True, text=True)
    except OSError:
        return ""
    return r.stdout if r.returncode == 0 else ""


@functools.cache
def sysctl(key):
    """Return the stripped stdout of ``sysctl -n <key>`` on macOS, or None if unavailable."""
    if sys.platform != "darwin":
        return None
    try:
        r = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True)
    except OSError:
        return None
    return r.stdout.strip() or None if r.returncode == 0 else None


@functools.cache
def cpu_model():
    """The CPU's model and instruction-set flags (the -march=native build runs on these only):
    x86's model name and flags, or ARM's implementer, part, variant and features."""
    import platform
    try:
        with open("/proc/cpuinfo") as f:
            lines = f.read().splitlines()
    except OSError:
        lines = []
    keys = ("model name", "flags", "CPU implementer", "CPU part", "CPU variant", "Features")
    seen = {}
    for ln in lines:
        k = ln.split(":")[0].strip()
        if k in keys and k not in seen:          # the first CPU's (the build's flags hold for its kind)
            seen[k] = ln
    if sys.platform == "darwin":
        parts = []
        for key in ("machdep.cpu.brand_string", "hw.optional.arm.FEAT_SME2", "hw.optional.arm.FEAT_SME_F64F64"):
            val = sysctl(key)
            if val:
                parts.append(f"{key}={val}")
        if parts:
            return "\n".join(parts)
    return "\n".join(seen.values()) or platform.processor() + platform.machine()


def problem():
    """Why the kernels cannot be built here (None: they can)."""
    return _problem((os.environ.get("SO3LR_CXX") or "").strip())


@functools.cache
def _problem(env_cxx):
    if not sys.platform.startswith(("linux", "darwin")):
        return f"the C++ kernels are built on Linux and macOS only (this is {sys.platform})"
    cxx = compiler()
    if cxx is None:
        if env_cxx:
            return f"SO3LR_CXX={env_cxx!r} not found (not an executable file or on PATH)"
        return "no C++ compiler (set SO3LR_CXX, or install g++)"
    major = gcc_major(cxx)
    if major is not None and major < MIN_GCC:
        return (f"{cxx} is GCC {major}, and the kernels need GCC {MIN_GCC} or newer (load a newer GCC, or point "
                f"SO3LR_CXX at one)")
    return None


def jax_started():
    """Whether JAX has already initialized its backends in this process."""
    try:
        from jax._src import xla_bridge
        return bool(xla_bridge.backends_are_initialized())
    except (ImportError, AttributeError):
        return True


MIN_GCC = 11          # the kernels use __builtin_bit_cast, which GCC has from 11 on


def gcc_major(cxx):
    """GCC's major version of the compiler cxx, None where it is not GCC (clang) or does not say."""
    try:
        first = compiler_version(cxx).splitlines()[0]
    except (IndexError, OSError):
        return None
    if "clang" in first.lower():
        return None
    m = (re.search(r"\([^)]*(?:gcc|ubuntu|debian|suse)[^)]*\)\s+(\d+)\.", first, re.IGNORECASE)
         or re.match(r"(?:\S*-)?g\+\+\S*\s.*?\s(\d+)\.\d+", first))
    return int(m.group(1)) if m else None


def cache_root():
    """Where the built kernels go ($SO3LR_CPU_CACHE, default ~/.cache/so3lr/flash_cpu)."""
    return os.environ.get("SO3LR_CPU_CACHE", os.path.expanduser("~/.cache/so3lr/flash_cpu"))


def compile_cache():
    """$SO3LR_CPU_COMPILE_CACHE=<dir> (opt-in): JAX's persistent compilation cache for the
    process, in a directory of <dir> per CPU model and JAX version (the programs are compiled
    for this CPU), every compile cached (min compile time 0). A process's first CPU-engine call
    then takes ~1.6 s instead of ~3.5 s at 42 atoms once the cache holds its programs, with the
    same results bit for bit. It is JAX's process-wide setting (it caches the
    process's other compiles too), so it is set only on request and only where the process has
    no cache directory of its own. Returns the directory in use (None: none)."""
    d = os.environ.get("SO3LR_CPU_COMPILE_CACHE")
    if jax.config.jax_compilation_cache_dir or not d:
        return jax.config.jax_compilation_cache_dir or None
    key = hashlib.sha256((cpu_model() + jax.__version__).encode()).hexdigest()[:12]
    path = os.path.join(os.path.expanduser(d), key)
    jax.config.update("jax_compilation_cache_dir", path)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    return path


def _disk_cache(filename, compute):
    """Read a small probe text file from cache_root(), computing and atomically writing on miss."""
    root = cache_root()
    path = os.path.join(root, filename)
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        pass
    val = compute()
    tmp = None
    try:
        os.makedirs(root, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{filename}.", suffix=".tmp", dir=root)
        with os.fdopen(fd, "w") as f:
            f.write(val)
        os.chmod(tmp, 0o666 & ~_UMASK)
        os.replace(tmp, path)
        tmp = None
    except OSError:
        pass
    finally:
        if tmp is not None:
            try:
                os.remove(tmp)
            except OSError:
                pass
    return val


def _sme_enabled():
    return os.environ.get("SO3LR_CPU_SME", "1").strip().lower() not in ("0", "false", "off", "no")


def platform_flags(cxx):
    """-march=native (plus +sme2/+sme-f64f64 where supported and $SO3LR_CPU_SME is enabled) and
    OpenMP where the compiler takes them (Apple's clang has no OpenMP: the kernels then use
    serial.cc's native C++ thread pool). The probe compiles test programs (a second or two in a new
    process), so its answer is kept in the cache, by the compiler's path and version, the CPU, and
    $SO3LR_CPU_SME."""
    return _platform_flags(cxx, "1" if _sme_enabled() else "0")


@functools.cache
def _platform_flags(cxx, sme_env):
    key = hashlib.sha256((cxx + compiler_version(cxx) + cpu_model() + f"sme={sme_env}").encode()).hexdigest()[:16]
    return tuple(_disk_cache(f"flags_{key}.txt", lambda: " ".join(_probe_flags(cxx, sme_env)) + "\n").split())


def _probe_flags(cxx, sme_env="1"):
    import platform
    flags = []
    with tempfile.TemporaryDirectory() as d:
        plain, omp = os.path.join(d, "a.cc"), os.path.join(d, "b.cc")
        with open(plain, "w") as f:
            f.write("int main() { return 0; }\n")
        with open(omp, "w") as f:
            f.write("#include <omp.h>\nint main() { return omp_get_max_threads() > 0 ? 0 : 1; }\n")

        def builds(extra, src, run=False):
            out = os.path.join(d, "t")
            if subprocess.run([cxx, *extra, src, "-o", out], capture_output=True).returncode != 0:
                return False
            return True if not run else subprocess.run([out], capture_output=True).returncode == 0

        for cand in ("-march=native", "-mcpu=native"):
            if builds([cand], plain):
                flags.append(cand)
                break
        can_sme = (sme_env != "0" and "-march=native" in flags
                   and platform.machine().lower() in ("arm64", "aarch64")
                   and (sys.platform != "darwin" or sysctl("hw.optional.arm.FEAT_SME2") == "1"))
        if can_sme:
            sme_src, sme64_src = os.path.join(d, "sme.cc"), os.path.join(d, "sme64.cc")
            with open(sme_src, "w") as f:
                f.write('#include <arm_sme.h>\n'
                        '__arm_locally_streaming __arm_new("za") static int f() { svzero_za(); return (int)svcntw(); }\n'
                        'int main() { return f() == 16 ? 0 : 1; }\n')
            if builds(["-O2", "-march=native+sme2"], sme_src, run=True):
                with open(sme64_src, "w") as f:
                    f.write('#include <arm_sme.h>\n'
                            '__arm_locally_streaming __arm_new("za") static double f() { svbool_t p = svptrue_b64(); '
                            'svzero_za(); svmopa_za64_f64_m(0, p, p, svdup_f64(2.0), svdup_f64(3.0)); '
                            'double o[8]; svst1_hor_za64(0, 0, p, o); return o[0]; }\n'
                            'int main() { return (svcntsd() == 8 && f() == 6.0) ? 0 : 1; }\n')
                if builds(["-O2", "-march=native+sme2+sme-f64f64"], sme64_src, run=True):
                    flags[flags.index("-march=native")] = "-march=native+sme2+sme-f64f64"
                    flags.append("-DSO3LR_SME2_F64=1")
                else:
                    flags[flags.index("-march=native")] = "-march=native+sme2"
        if builds(["-fopenmp"], omp):
            flags.append("-fopenmp")
        elif builds(["-fopenmp-simd"], plain):
            flags.append("-fopenmp-simd")             # the simd pragmas without the runtime
    if "-fopenmp" not in flags:
        logger.info("CPU engine: %s has no OpenMP; using native C++ thread pool", cxx)
    return tuple(flags)


def load(variant):
    """The FFI target prefix of the kernels of ``variant`` = (features, heads, components,
    hidden units), built where the cache has none and registered for the CPU:
    ``{prefix}_attn_fwd_F32`` etc. (SYMBOLS, LR_SYMBOLS); and the library (its ``so3lr_rows``, the
    neighbour rows, through ctypes)."""
    why = problem()
    if why:
        raise BuildError(f"CPU kernels: {why}")
    with _LOAD_LOCK:
        return _load(tuple(int(v) for v in variant))


@functools.cache
def _local_deps(src):
    """Local headers in HERE transitively included by src (src first, headers sorted)."""
    seen, stack = {src}, [src]
    while stack:
        path = stack.pop()
        with open(path) as f:
            for ln in f:
                s = ln.lstrip()
                if s.startswith('#include "'):
                    inc = s.split('"', 2)[1]
                    cand = os.path.join(HERE, inc)
                    if cand not in seen and os.path.isfile(cand):
                        seen.add(cand)
                        stack.append(cand)
    return (src,) + tuple(sorted(seen - {src}))


@functools.cache
def _ffi_header_hash():
    """Hash of JAX's XLA FFI C++ headers (stable across JAX patch releases that do not change FFI)."""
    try:
        inc_dir = jax.ffi.include_dir()
        files = []
        for base, _, names in os.walk(inc_dir):
            for n in names:
                if n.endswith((".h", ".hpp")):
                    p = os.path.join(base, n)
                    files.append((os.path.relpath(p, inc_dir), p))
        if files:
            h = hashlib.sha256()
            for rel, p in sorted(files):
                h.update(rel.encode())
                with open(p, "rb") as f:
                    h.update(f.read())
            return h.hexdigest()
    except Exception:
        pass
    return jax.__version__


@functools.cache
def _target_key(cxx, pflags):
    """Resolved CPU codegen target for the cache key (avoids kernel-only /proc/cpuinfo flags),
    cached on disk alongside platform_flags so warm processes skip spawning the compiler."""
    if "-march=native" not in pflags:
        return cpu_model()
    key = hashlib.sha256((cxx + compiler_version(cxx) + cpu_model()).encode()).hexdigest()[:16]

    def probe():
        try:
            r = subprocess.run([cxx, "-march=native", "-Q", "--help=target"], capture_output=True, text=True)
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout
        except OSError:
            pass
        return cpu_model()
    return _disk_cache(f"target_{key}.txt", probe)


@functools.cache
def _source_defines(src):
    """Derive width macros (VF, VNH, VM, VSH) used by src and its transitive local headers."""
    found = set()
    for path in _local_deps(src):
        with open(path, "rb") as f:
            found.update(m.decode() for m in _WIDTH_MACRO_RE.findall(f.read()))
    return tuple(k for k in WIDTH_MACROS if k in found)


def _object_plan(variant, cxx, pflags, extra_flags, root):
    """Per-source (src, compile_flags, obj_path) and shared-library key for variant."""
    F, NH, M, SH = variant
    vmap = {"VF": F, "VNH": NH, "VM": M, "VSH": SH}
    base_flags = FLAGS + list(pflags)
    ver = compiler_version(cxx)
    target = _target_key(cxx, pflags)
    ffi_h = _ffi_header_hash()
    obj_dir = os.path.join(root, "obj")
    plan = []
    lh = hashlib.sha256()
    for name in SOURCES:
        src = os.path.join(HERE, name)
        defs = [f"-D{k}={vmap[k]}" for k in _source_defines(src)]
        cflags = base_flags + defs + extra_flags
        h = hashlib.sha256()
        for path in _local_deps(src):
            h.update(os.path.basename(path).encode())
            with open(path, "rb") as f:
                h.update(f.read())
        h.update((" ".join(cflags) + ver + target + ffi_h).encode())
        okey = h.hexdigest()[:16]
        obj = os.path.join(obj_dir, f"{os.path.splitext(name)[0]}_{okey}.o")
        plan.append((src, cflags, obj))
        lh.update(f"{name}:{okey}:".encode())
    link_flags = [f for f in base_flags + extra_flags if not f.startswith("-D")] + ["-shared"]
    lh.update((" ".join(link_flags) + ver + target).encode())
    return plan, link_flags, lh.hexdigest()[:16]


_REGISTERED = {}       # process-level guard against duplicate dlopen / FFI registration after _load.cache_clear()


@functools.cache
def _load(variant):
    cxx = compiler()
    pflags = platform_flags(cxx)
    extra_flags = os.environ.get("SO3LR_CPU_FLAGS", "").split()
    root = cache_root()
    plan, link_flags, key = _object_plan(variant, cxx, pflags, extra_flags, root)
    out = os.path.join(root, f"lib_cpu_{key}.so")
    if not os.path.isfile(out):
        try:
            os.makedirs(os.path.join(root, "obj"), exist_ok=True)
            _build(cxx, plan, link_flags, out, os.path.join(root, f"{key}.lock"))
        except OSError as exc:
            raise BuildError(f"CPU kernels: cannot write cache {root} ({exc})") from exc
    if key in _REGISTERED:
        return _REGISTERED[key]
    # OpenMP's threads sleep between calls instead of spinning (XLA's own pool runs the rest),
    # after a short spin (libgomp's GOMP_SPINCOUNT, which PASSIVE's zero gives way to; ~0.1 ms): a
    # call runs ~45 parallel regions back to back, and waking a sleeping team costs ~70 us at 32
    # threads (unpinned teams: an empty region 72 -> 7 us). It pays where the team
    # is smaller than the CPUs, so not pinned (192 atoms on 12 threads 3.85 -> 3.02 ms, 42 atoms
    # 1.65 -> 1.48), and changes nothing measurable for pinned teams (1.5k, 12k on 32 cores). Set
    # before the library loads libgomp; the user's own setting wins.
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("GOMP_SPINCOUNT", "10000")
    keep_memory()
    try:
        lib = ctypes.cdll.LoadLibrary(out)
    except OSError as exc:
        raise BuildError(f"CPU kernels: cannot load {out} ({exc})") from exc
    prefix = f"so3lr_cpu_{key}"
    targets = [(f"{prefix}_{name}_{sfx}", sym + sfx) for name, sym in SYMBOLS.items() for sfx in ("F32", "F64")]
    targets += [(f"{prefix}_rows_{sfx}", "Rows" + sfx) for sfx in ("F32", "F64")]
    targets += [(f"{prefix}_{name}_{sfx}", sym + sfx) for sfx in LR_SYMBOLS
                for name, sym in (("lr", "Lr"), ("geox_bwd", "GeoXBwd"), ("pme_mesh", "PmeMesh"),
                                  ("geol0_fwd", "GeoL0Fwd"))]
    # each target twice: called directly, and on the library's own thread (serial.cc's server)
    # under SERVER_SUFFIX (CpuSO3LR takes those for large systems: use_server)
    lib.so3lr_serial_slot.restype = ctypes.c_void_p
    lib.so3lr_serial_slot.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
    lib.so3lr_serial_init.argtypes = [ctypes.c_int]
    lib.so3lr_serial_init(int(os.environ.get("SO3LR_CPU_SERVER_HOME", "1") != "0"))
    slot = 0
    for server in (0, 1):
        for target, sym in targets:
            fn = ctypes.cast(getattr(lib, sym), ctypes.c_void_p).value
            # every target through its slot (serial.cc): the run-time team (so3lr_team_set) too
            fn = lib.so3lr_serial_slot(slot, fn, server)
            slot += 1
            if not fn:
                raise BuildError(f"CPU kernels: no serial slot for {target}")
            if server:
                target = target.replace(prefix, prefix + SERVER_SUFFIX, 1)
            jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(fn), platform="cpu")
    lib.so3lr_rows.restype = ctypes.c_int
    lib.so3lr_rows.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_double, ctypes.c_int,
                               ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.so3lr_attn_hybrid.restype = ctypes.c_int
    lib.so3lr_attn_hybrid.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.so3lr_sched_size.restype = ctypes.c_int64
    lib.so3lr_sched_size.argtypes = [ctypes.c_int64, ctypes.c_int64]
    lib.so3lr_sched.restype = ctypes.c_int64
    lib.so3lr_sched.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p,
                                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                ctypes.c_int64]
    lib.so3lr_sched_check.restype = ctypes.c_int64
    lib.so3lr_sched_check.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                      ctypes.c_void_p, ctypes.c_void_p]
    lib.so3lr_server_warm.argtypes = [ctypes.c_int]
    lib.so3lr_pin_compact.argtypes = [ctypes.c_int]
    lib.so3lr_team_set.restype = ctypes.c_int
    lib.so3lr_team_set.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.so3lr_team_calls.restype = ctypes.c_int64
    for name in ("so3lr_rows", "so3lr_sched"):     # the same on the server (serial.cc)
        srv = getattr(lib, name + "_srv")
        srv.restype, srv.argtypes = getattr(lib, name).restype, getattr(lib, name).argtypes
    _REGISTERED[key] = (prefix, lib)
    return prefix, lib


@functools.cache
def keep_memory():
    """glibc keeps freed memory for reuse instead of returning it to the system (no mmap for
    large blocks, no trimming): the engine's per-call buffers (the kept filters are ~30 KB an
    atom) are then not page-faulted in again every call, which cost a third of an MD step at
    12k atoms. Linux/glibc only; SO3LR_CPU_KEEP_MEMORY=0 leaves malloc as it is."""
    if os.environ.get("SO3LR_CPU_KEEP_MEMORY", "1") == "0" or not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL("libc.so.6")
        M_TRIM_THRESHOLD, M_TOP_PAD, M_MMAP_MAX = -1, -2, -4
        # trim threshold -1: glibc takes the int as a size_t, so SIZE_MAX (never trim). 2**31 - 1
        # (2 GiB) was too small from ~30k atoms on: at 98k atoms a call's ~6 GiB of scratch was
        # trimmed after every call and page-faulted in again by the next (a 560-580 ms gap in a
        # 1.3-2.5 s call)
        ok = (libc.mallopt(M_MMAP_MAX, 0) == 1 and libc.mallopt(M_TRIM_THRESHOLD, -1) == 1
              and libc.mallopt(M_TOP_PAD, 1 << 28) == 1)
    except (OSError, AttributeError):
        return False
    if ok:
        logger.info("CPU engine: malloc keeps freed memory (SO3LR_CPU_KEEP_MEMORY=0: off)")
    return ok


def release_memory():
    """The heap's free pages given back to the system (glibc's malloc_trim(0)), for the next call
    to fault them in again where its threads run: a call's scratch pages stay on the NUMA nodes of
    the team that first touched them (keep_memory keeps them), so after the engine changes its team
    (one socket instead of two, CpuSO3LR._tune) half of them would sit on the other socket. True
    where it ran (Linux/glibc)."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(ctypes.c_size_t(0))
        return True
    except (OSError, AttributeError):
        return False


SERVER_SUFFIX = "_srv"
SERVER_ATOMS = 4096
SUBSET_SERVER_ATOMS = 1024


def use_server(n, threads, subset=False):
    """Whether an engine of n atoms whose kernels run on `threads` threads calls them on the
    library's own thread (serial.cc; FFI targets under prefix + SERVER_SUFFIX):
    $SO3LR_CPU_SERIAL=server always (more than one thread), off never, auto (default) from
    SERVER_ATOMS atoms on, or from SUBSET_SERVER_ATOMS where the team is a pinned subset of the
    CPUs' cores (subset: cpu.py's one-socket team; the server then sits on its first core, XLA's
    threads anywhere in the mask): 1.5k water MD with a one-socket team on a 48 + 19-core mask, a
    step ~15% faster on the server than called directly, 3k ~10%; on a 64 + 64-core node the same
    within its noise. It pays where XLA's threads take turns at the kernels the most: 98k water on
    both sockets (68-78 cores), where the long range ran 60-100 ms in half the calls (~340 ms a
    call) against ~11 ms on the server (~230-250 ms a call); at 12k it changes little by itself,
    nor on 8-24 cores; small systems gain nothing from it (1.5k water on 32 cores: ~2% slower)."""
    v = os.environ.get("SO3LR_CPU_SERIAL", "auto").strip().lower()
    if v not in ("auto", "server", "off", "0", "1"):
        raise ValueError(f"SO3LR_CPU_SERIAL must be auto, server or off (not {v!r})")
    if threads <= 1 or v in ("off", "0"):
        return False
    if v in ("server", "1"):
        return True
    if not sys.platform.startswith("linux"):
        return False
    return n >= SERVER_ATOMS or (subset and n >= SUBSET_SERVER_ATOMS)


_ARENA = {}


def single_arena():
    """One glibc malloc arena for the process's threads (mallopt M_ARENA_MAX 1), set before
    JAX starts its CPU client. XLA runs each call on its client's threads, and each thread
    allocating has an arena of its own; an arena other than the main one cannot grow past 64
    MiB, so the call's scratch (~80 KiB an atom: 974 MiB at 12k atoms) is mmapped there and
    munmapped after every call, whatever keep_memory sets. The next call then waits for that
    munmap before it starts (60-75 ms at 12k atoms, 10-14 ms at 1.5k: 40% of an MD step), and
    pages in its scratch again. With one arena the scratch is the main arena's, kept between
    calls. It must run before JAX's CPU client exists (the threads take their arenas when they
    start; later it changes nothing, and is not done):
    so3lr.flash.cpu and So3lrEngine(engine="cpu") call it on import and construction (importing
    jax_md starts the client: so3lr.engine imports it late). It is the process's malloc for
    every thread after. True: set in time (or $MALLOC_ARENA_MAX set); False: too late; None: not
    glibc, or SO3LR_CPU_KEEP_MEMORY=0 (which leaves malloc as it is)."""
    if "done" in _ARENA:
        return _ARENA["done"]
    ok = None
    if os.environ.get("MALLOC_ARENA_MAX") or "arena_max" in os.environ.get("GLIBC_TUNABLES", ""):
        ok = True                                   # the user's own setting
    elif os.environ.get("SO3LR_CPU_KEEP_MEMORY", "1") != "0" and sys.platform.startswith("linux"):
        if jax_started():
            ok = False                              # too late to help: malloc left as it is
        else:
            try:
                M_ARENA_MAX = -8
                ok = True if ctypes.CDLL("libc.so.6").mallopt(M_ARENA_MAX, 1) == 1 else None
            except (OSError, AttributeError):
                pass
    _ARENA["done"] = ok
    return ok


INTERLEAVE_SOCKET_ATOMS = 64    # numa_interleave: below this many atoms per core of all the sockets, one socket's nodes
INTERLEAVE_ATOMS = 32768        # and from here none (first touch): attn.cc's halo path starts here on two sockets
INTERLEAVE_SOCKET_NODES = 4     # and none where the first socket spans fewer NUMA nodes (measured gains: NPS4 only)
_INTERLEAVE = {}
_SET_MEMPOLICY = {"x86_64": 238, "aarch64": 237}      # the syscall's number (glibc has no wrapper)


def _cpu_topology(cpus):
    """{cpu: (socket, core, NUMA node)} for the CPUs, from sysfs; None where it cannot be read."""
    out = {}
    try:
        for c in cpus:
            d = f"/sys/devices/system/cpu/cpu{c}"
            with open(f"{d}/topology/physical_package_id") as f:
                p = int(f.read())
            with open(f"{d}/topology/core_id") as f:
                core = int(f.read())
            nodes = [int(x[4:]) for x in os.listdir(d) if x.startswith("node") and x[4:].isdigit()]
            out[c] = (p, core, nodes[0] if nodes else 0)
    except (OSError, ValueError):
        return None
    return out


def _set_interleave(nodes):
    """This thread's pages from now on interleaved over the NUMA nodes (set_mempolicy
    MPOL_INTERLEAVE; the threads it starts after inherit it): True where it took."""
    import platform
    nr = _SET_MEMPOLICY.get(platform.machine())
    if nr is None or max(nodes) >= 1024:
        return False
    mask = (ctypes.c_ulong * 16)()
    for nd in nodes:
        mask[nd // 64] |= 1 << (nd % 64)
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        fn = libc.syscall
        fn.restype = ctypes.c_long
        fn.argtypes = [ctypes.c_long, ctypes.c_long, ctypes.c_void_p, ctypes.c_ulong]
        return fn(nr, 3, ctypes.byref(mask), 1025) == 0     # 3: MPOL_INTERLEAVE
    except (OSError, AttributeError):
        return False


def numa_interleave(n):
    """For a run of n atoms (int, None to skip, or a zero-argument callable returning int or
    None, evaluated only in ``auto`` mode after cheap platform/env/JAX/topology gates pass so
    explicit ``socket``/``all`` modes avoid reading the input file), before JAX starts its CPU
    client: the process's pages interleaved over NUMA nodes (set_mempolicy, which every thread
    started after inherits: XLA's, the kernels' teams), where its CPUs span several. With first
    touch a kernel's per-atom pages stay
    wherever they were first written, and XLA reuses its scratch for arrays of other shapes, so
    a page faulted for one thread's rows serves another's: on a two-socket node of 2x 64 cores in
    NPS4 (8 nodes), 35-57% of each kernel's pages sat on the node of the thread that used them at 12k
    water on 64 threads. Interleaved (the same bits; MD steps, whole node, first touch -> this):
    - below INTERLEAVE_SOCKET_ATOMS per core of all the sockets, over the first socket's nodes
      (the kernels' one-socket team's: cpu.team picks it there): 1.5k T-M 11.3-14.3 -> 8.8-9.2 ms,
      6k 26.0 -> 24.5;
    - from there to INTERLEAVE_ATOMS, over all the nodes (the gather path reads every thread's
      rows; the tuner may then take both sockets): 12k T-M 50.3 -> 41.5 ms (median of 3),
      T-S 30.7 -> 26.4, T-L 131.9 -> 100.0; 28k T-M 98.5 -> 83.4;
    - from INTERLEAVE_ATOMS none: the halo path's pages are each thread's own rows, which first
      touch places (41k-98k: level, or up to 5% slower interleaved);
    - none where the first socket spans fewer than INTERLEAVE_SOCKET_NODES nodes: with one or two
      nodes a socket no gain was measured, and first touch is kept.
    $SO3LR_CPU_INTERLEAVE: auto (default), socket (the first socket's nodes at any size), all
    (all the nodes at any size), 0 (none). Nothing where JAX has started, off Linux, with one node,
    where $SO3LR_CPU_THREADS is set (a shared node) or $SO3LR_CPU_PIN=0; $SO3LR_CPU_SOCKETS=1
    takes the first socket's nodes and all all the nodes (below INTERLEAVE_ATOMS). The CLI calls
    it (check.prepare_cpu_engine): it is the whole process's memory policy, so So3lrEngine does
    not. Returns the nodes (also numa_interleave_nodes()), or None."""
    if "nodes" in _INTERLEAVE or n is None or not sys.platform.startswith("linux"):
        return _INTERLEAVE.get("nodes")
    mode = os.environ.get("SO3LR_CPU_INTERLEAVE", "auto").strip().lower()
    if mode in ("0", "off", "none"):
        return None
    if mode not in ("auto", "socket", "all"):
        raise ValueError(f"SO3LR_CPU_INTERLEAVE must be auto, socket, all or 0 (not {mode!r})")
    if os.environ.get("SO3LR_CPU_THREADS") or os.environ.get("SO3LR_CPU_PIN", "1").strip() == "0":
        return None
    if jax_started():
        return None
    try:
        cpus = os.sched_getaffinity(0)
    except AttributeError:
        return None
    topo = _cpu_topology(cpus)
    if not topo:
        return None
    every = sorted({nd for _, _, nd in topo.values()})
    if len(every) < 2:
        return None
    cores, nodes = {}, {}
    for p, core, nd in topo.values():
        cores.setdefault(p, set()).add(core)
        nodes.setdefault(p, set()).add(nd)
    first = max(cores, key=lambda p: (len(cores[p]), -p))           # pin.h's ordered_cpus: the first socket
    if mode == "auto" and len(nodes[first]) < INTERLEAVE_SOCKET_NODES:
        # fewer nodes a socket (one or two): no gain measured there, first touch kept
        return None
    one = sorted(nodes[first])
    socks = os.environ.get("SO3LR_CPU_SOCKETS", "auto").strip().lower()
    if mode == "socket":
        want = one
    elif mode == "all":
        want = every
    else:
        if callable(n):
            n = n()
            if n is None:
                return None
        if n >= INTERLEAVE_ATOMS:
            return None
        elif socks == "1" or (socks != "all" and len(cores[first]) >= 32
                              and n < INTERLEAVE_SOCKET_ATOMS * sum(map(len, cores.values()))):
            want = one
        else:
            want = every
    if len(want) < 2 or not _set_interleave(want):
        return None
    _INTERLEAVE["nodes"] = want
    _INTERLEAVE["sockets"] = len({p for p in nodes if nodes[p] & set(want)})
    return want


def numa_interleave_nodes():
    """The NUMA nodes numa_interleave interleaved this process's pages over, or None."""
    return _INTERLEAVE.get("nodes")


def numa_interleave_wide():
    """Whether numa_interleave spread this process's pages over the nodes of more than one
    socket (cpu.team then starts on all of them: a one-socket team would read half its pages
    from the other socket)."""
    return _INTERLEAVE.get("sockets", 0) > 1


def _produce(target, lock_path, cmd, label, live=None, live_lock=None, cancel=None):
    """Run cmd to produce target once, guarded by flock and atomic rename."""
    if os.path.isfile(target) or (cancel is not None and cancel.is_set()):
        return
    with open(lock_path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if os.path.isfile(target) or (cancel is not None and cancel.is_set()):
            return
        target_dir = os.path.dirname(target) or "."
        fd, tmp = tempfile.mkstemp(prefix=f".{os.path.basename(target)}.", suffix=".tmp", dir=target_dir)
        os.close(fd)
        proc = None
        try:
            proc = subprocess.Popen([*cmd, "-o", tmp], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if live is not None:
                with live_lock:
                    live.add(proc)
                    if cancel is not None and cancel.is_set():
                        proc.kill()
            _, err = proc.communicate()
            if cancel is not None and cancel.is_set():
                return
            if proc.returncode != 0:
                raise BuildError(f"CPU kernels: {label} failed:\n{err[-4000:]}")
            os.chmod(tmp, (0o777 if target.endswith(".so") else 0o666) & ~_UMASK)
            os.replace(tmp, target)
            tmp = None
        finally:
            if proc is not None:
                if live is not None:
                    with live_lock:
                        live.discard(proc)
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
            if tmp is not None:
                try:
                    os.remove(tmp)
                except OSError:
                    pass


def _build(cxx, plan, link_flags, out, lock_path):
    """Compile any missing per-source objects in a rolling pool (shared across variants), then
    link into out atomically under its per-library lock. Cancels/kills in-flight compilers on
    failure or interrupt."""
    from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
    inc = f"-I{jax.ffi.include_dir()}"
    missing = [(src, cflags, obj) for src, cflags, obj in plan if not os.path.isfile(obj)]
    if missing:
        logger.info("CPU engine: building %d/%d C++ kernel objects for %s: %s",
                    len(missing), len(plan), out, " ".join(os.path.basename(s) for s, _, _ in missing))
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
        live, live_lock, cancel = set(), threading.Lock(), threading.Event()
        pool = ThreadPoolExecutor(max_workers=min(cpus, len(missing)))
        try:
            futs = [pool.submit(_produce, obj, f"{obj}.lock", [cxx, *cflags, inc, "-c", src],
                                f"the compiler on {os.path.basename(src)}", live, live_lock, cancel)
                    for src, cflags, obj in missing]
            done, pending = wait(futs, return_when=FIRST_EXCEPTION)
            for fut in done:
                fut.result()
            for fut in pending:
                fut.result()
        except BaseException:
            cancel.set()
            pool.shutdown(wait=False, cancel_futures=True)
            with live_lock:
                procs = list(live)
            for proc in procs:
                try:
                    proc.kill()
                    proc.wait()
                except OSError:
                    pass
            raise
        else:
            pool.shutdown(wait=True)
    objs = [obj for _, _, obj in plan]
    _produce(out, lock_path, [cxx, *link_flags, *objs], "the link")
