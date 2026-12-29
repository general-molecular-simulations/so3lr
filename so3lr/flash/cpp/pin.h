// The CPU engine's OpenMP teams pinned (shared by the kernels): the worker threads (not the master,
// XLA's thread) each to a CPU of the master's
// affinity mask (not the master's own), one per physical core first, nearby cores in a row. A
// team that was asleep (OMP_WAIT_POLICY=PASSIVE) is woken onto CPUs near the waker, often two
// threads on a core while others idle, for longer than a call. A team that spans the mask's cores
// is pinned; a smaller one to the mask's first cores where the engine sized it (compact(), below),
// else left to the scheduler (several engines or processes sharing the CPUs: they would all pin
// to the same cores). The pins stay with the pool's threads (they run only OpenMP work).
// SO3LR_CPU_PIN=0: off. Never OMP_PROC_BIND: it pins the master too, and with it Python's thread
// and every XLA thread.
//
// Use: by the master before the region, `const cpupin::Plan& pins = cpupin::plan(threads);`, and
// first thing in the region `cpupin::pin(pins, t);`. The plan is the master's thread's, cached for its
// mask, CPU and team size (a syscall a region).
// Also here: cpupin::scratch and KeptBuf, per-thread mmap arrays kept between calls (a malloc in a
// parallel region queues the team on the process's one malloc arena); the atoms' split over a team
// that the per-atom kernels share with the attention (run_atoms, run_blocks); a barrier of part of
// a team (Barrier); and small shared env/thread helpers (env_int, nthreads).
#pragma once
#include "omp_shim.h"
#include "sched.h"

#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <new>
#include <thread>
#include <vector>
#if defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#if defined(__clang__) && defined(__has_include) && !defined(CPUPIN_MAC_FUTEX)
#if __has_include(<os/os_sync_wait_on_address.h>)
#include <os/os_sync_wait_on_address.h>
#define CPUPIN_MAC_FUTEX 1
#endif
#endif
#endif
#if defined(__linux__)
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif
#if defined(__linux__) && defined(_OPENMP)
#include <pthread.h>
#include <sched.h>
#endif

namespace cpupin {

#if defined(__APPLE__) && defined(__aarch64__)
constexpr size_t CACHE_LINE = 128;
#else
constexpr size_t CACHE_LINE = 64;
#endif

#if defined(__APPLE__)
constexpr int BARRIER_SPIN = 2000;
constexpr int PME_BARRIER_SPIN = 2000;
#else
constexpr int BARRIER_SPIN = 4000;
constexpr int PME_BARRIER_SPIN = 100000;
#endif

inline void relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield");
#endif
}

// Striped condvar fallback for platforms without native futex (macOS < 14.4, Homebrew GCC on macOS,
// or non-Linux non-Apple builds): zero busy-spin when idle, lost-wakeup free via bucket mutex.
struct alignas(CACHE_LINE) WaitBucket {
  std::mutex mu;
  std::condition_variable cv;
};
inline WaitBucket& wait_bucket(const void* addr) {
  static auto* buckets = new WaitBucket[64];
  const size_t h = (reinterpret_cast<uintptr_t>(addr) >> 6) & 63u;
  return buckets[h];
}

template <typename T>
inline void futex_wait(std::atomic<T>* addr, T expected) {
  static_assert(sizeof(T) == 4 || sizeof(T) == 8, "futex_wait supports 32- or 64-bit atomics");
#if defined(__linux__)
  // Linux SYS_futex waits on a 32-bit word; 64-bit callers place the changing sequence counter in
  // the low 32 bits (little-endian).
  syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAIT_PRIVATE, (uint32_t)expected, nullptr, nullptr, 0);
  return;
#elif defined(CPUPIN_MAC_FUTEX) && CPUPIN_MAC_FUTEX
  if (__builtin_available(macOS 14.4, *)) {
    os_sync_wait_on_address(addr, (uint64_t)expected, sizeof(T), OS_SYNC_WAIT_ON_ADDRESS_NONE);
    return;
  }
#endif
  auto& b = wait_bucket(addr);
  std::unique_lock<std::mutex> lk(b.mu);
  if (addr->load(std::memory_order_seq_cst) == expected) b.cv.wait(lk);
}

template <typename T>
inline void futex_wake_all(std::atomic<T>* addr) {
  static_assert(sizeof(T) == 4 || sizeof(T) == 8, "futex_wake_all supports 32- or 64-bit atomics");
#if defined(__linux__)
  syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
  return;
#elif defined(CPUPIN_MAC_FUTEX) && CPUPIN_MAC_FUTEX
  if (__builtin_available(macOS 14.4, *)) {
    os_sync_wake_by_address_all(addr, sizeof(T), OS_SYNC_WAKE_BY_ADDRESS_NONE);
    return;
  }
#endif
  auto& b = wait_bucket(addr);
  { std::lock_guard<std::mutex> lk(b.mu); }
  b.cv.notify_all();
}

// Wait until *a == want: spin `spin` times, then sleep via futex_wait.
inline void wait_for(std::atomic<uint32_t>& a, uint32_t want, int spin) {
  for (int s = 0; s < spin; ++s) {
    if (a.load(std::memory_order_acquire) == want) return;
    relax();
  }
  for (;;) {
    const uint32_t v = a.load(std::memory_order_acquire);
    if (v == want) return;
    futex_wait(&a, v);
  }
}

// RAII USER_INTERACTIVE QoS scope for calling threads on macOS (avoids permanently mutating XLA/Python
// thread QoS; nested guards are no-ops).
struct QosGuard {
#if defined(__APPLE__)
  pthread_override_t ov = nullptr;
  static inline int& depth() { static thread_local int d = 0; return d; }
  QosGuard() {
    if (depth()++ == 0 && qos_class_self() != QOS_CLASS_USER_INTERACTIVE)
      ov = pthread_override_qos_class_start_np(pthread_self(), QOS_CLASS_USER_INTERACTIVE, 0);
  }
  ~QosGuard() {
    if (--depth() == 0 && ov) pthread_override_qos_class_end_np(ov);
  }
  QosGuard(const QosGuard&) = delete;
  QosGuard& operator=(const QosGuard&) = delete;
#endif
};

inline int nthreads(int64_t threads) { return threads > 0 ? (int)threads : omp_get_max_threads(); }

inline int64_t env_int(const char* name, int64_t dflt) {
  const char* e = std::getenv(name);
  return e && *e ? (int64_t)std::atoll(e) : dflt;
}

struct Plan {
  bool on = false;
  std::vector<int> cpus;                   // the workers' CPUs: worker t (t >= 1) on cpus[(t - 1) % size]
#if defined(__linux__) && defined(_OPENMP)
  cpu_set_t master_mask{};                 // the master's affinity mask (restored when switching to unpinned)
#endif
};

#if defined(__linux__) && defined(_OPENMP)
inline int sysfs_int(int cpu, const char* what) {
  char path[128];
  std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/%s", cpu, what);
  FILE* f = std::fopen(path, "r");
  int v = -1;
  if (f) { if (std::fscanf(f, "%d", &v) != 1) v = -1; std::fclose(f); }
  return v;
}

// Process-wide sysfs topology table built once via std::call_once so per-thread plan()/team_pkgs()
// caches never re-open sysfs files across XLA threads or affinity changes.
struct CpuTopo { int pkg, core; };
inline CpuTopo read_cpu_topo(int c) {
  int pkg = sysfs_int(c, "physical_package_id"), core = sysfs_int(c, "core_id");
  return {pkg < 0 ? 0 : pkg, core < 0 ? c : core};
}

inline const std::vector<CpuTopo>& sysfs_topo() {
  static std::once_flag once;
  static std::vector<CpuTopo> tab;
  std::call_once(once, [] {
    long nconf = sysconf(_SC_NPROCESSORS_CONF);
    int n = (nconf > 0 && nconf < CPU_SETSIZE) ? (int)nconf : CPU_SETSIZE;
    tab.resize((size_t)n);
    for (int c = 0; c < n; ++c) tab[(size_t)c] = read_cpu_topo(c);
  });
  return tab;
}

inline CpuTopo cpu_topo(int c) {
  const auto& tab = sysfs_topo();
  return (c >= 0 && (size_t)c < tab.size()) ? tab[(size_t)c] : read_cpu_topo(c);
}

// the CPUs of a mask ordered: one per physical core first (by package, the package with the
// most of the mask's cores first, then by core: a core's chiplet's cores in a row), then the
// cores' second hardware threads; and the number of cores. The packages by size: a team of one
// socket's cores (cpu.py's one-socket team, the first cores of the order) is then the larger
// socket's where the mask splits unevenly (batch jobs get e.g. 46 + 21 cores).
inline void ordered_cpus(const cpu_set_t& set, std::vector<int>& out, int& cores) {
  struct C { int cpu, pkg, core, rank, size; };
  std::vector<C> v;
  for (int c = 0; c < CPU_SETSIZE; ++c)
    if (CPU_ISSET(c, &set)) {
      const CpuTopo tp = cpu_topo(c);
      v.push_back({c, tp.pkg, tp.core, 0, 0});
    }
  std::sort(v.begin(), v.end(), [](const C& a, const C& b) {
    return a.pkg != b.pkg ? a.pkg < b.pkg : (a.core != b.core ? a.core < b.core : a.cpu < b.cpu); });
  for (size_t i = 1; i < v.size(); ++i)
    if (v[i].pkg == v[i - 1].pkg && v[i].core == v[i - 1].core) v[i].rank = v[i - 1].rank + 1;
  for (const C& c : v)                                 // each package's cores in the mask
    if (c.rank == 0)
      for (C& d : v) d.size += d.pkg == c.pkg;
  std::stable_sort(v.begin(), v.end(), [](const C& a, const C& b) {
    return a.rank != b.rank ? a.rank < b.rank : (a.size != b.size ? a.size > b.size : a.pkg < b.pkg); });
  out.clear();
  cores = 0;
  for (const C& c : v) { out.push_back(c.cpu); cores += c.rank == 0; }
}

inline bool enabled() {
  static const bool on = [] { const char* e = std::getenv("SO3LR_CPU_PIN"); return !(e && e[0] == '0'); }();
  return on;
}
#endif

// Teams smaller than the mask's cores pinned too, to the first `threads` cores of the order (one
// socket first, its cores in order: whole chiplets where the team is a multiple of theirs), when
// the engine sized the team itself (cpu.py sets it: the atoms' cap, the one-socket choice); 0
// (default, and where the user set SO3LR_CPU_THREADS below the mask's cores, i.e. CPUs shared
// with other engines or processes): left to the scheduler. Unpinned, such a team doubles up on
// cores: 1.5k water MD on a 128-core node, 96 threads, ~1.9x slower a step unpinned than pinned.
// Teams of fewer than COMPACT_MIN threads stay unpinned even so: XLA starts small systems' kernels
// from several threads at once, each with a team of its own, and small teams pinned to the same
// first cores then queue on them (42 atoms on 3 threads ~17% slower a call pinned, 192 atoms on 12
// ~4%; 1.5k water MD on 16 threads ~6% slower a step pinned; on 32 slightly faster). cpu.py's
// COMPACT_MIN is the same number.
constexpr int COMPACT_MIN = 32;
inline std::atomic<int>& compact() {
  static std::atomic<int> on{0};
  return on;
}

// by the master, before the region: the plan for a team of `threads` (cached per master thread for
// its last mask, CPU and team size: one sched_getaffinity a call)
inline const Plan& plan(int threads) {
  static const Plan off{};
#if defined(__linux__) && defined(_OPENMP)
  if (threads <= 1 || !enabled()) return off;
  struct Cache {
    cpu_set_t set;
    int master = -2, threads = -1, cores = 0, compact = -1;
    bool topo = false;
    std::vector<int> ordered;
    Plan plan;
  };
  static thread_local Cache c;
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) != 0) return off;
  const int master = sched_getcpu();
  if (!c.topo || !CPU_EQUAL(&set, &c.set)) {
    ordered_cpus(set, c.ordered, c.cores);
    c.set = set;
    c.topo = true;
    c.master = -2;
  }
  const int cmp = compact().load(std::memory_order_relaxed);
  if (c.master != master || c.threads != threads || c.compact != cmp) {
    c.plan = Plan();
    c.plan.master_mask = set;
    if (threads >= c.cores) {
      for (int cpu : c.ordered)
        if (cpu != master) c.plan.cpus.push_back(cpu);
    } else if (cmp && threads >= COMPACT_MIN) {
      // the first `threads` cores of the order, the master's left out (it is the server's home,
      // ordered[0], on the server); a master outside them (XLA's thread, called directly)
      // leaves the last of them free
      for (int i = 0; i < threads && (int)c.plan.cpus.size() < threads - 1; ++i)
        if (c.ordered[(size_t)i] != master) c.plan.cpus.push_back(c.ordered[(size_t)i]);
    }
    c.plan.on = !c.plan.cpus.empty();
    c.master = master;
    c.threads = threads;
    c.compact = cmp;
  }
  return c.plan;
#else
  (void)threads;
  return off;
#endif
}

// by each thread t of the team, first thing in the region
inline void pin(const Plan& pl, int t) {
#if defined(__linux__) && defined(_OPENMP)
  if (t == 0) return;
  static thread_local int pinned = -1;
  if (!pl.on) {
    if (pinned != -1 && CPU_COUNT(&pl.master_mask) > 0 &&
        pthread_setaffinity_np(pthread_self(), sizeof(pl.master_mask), &pl.master_mask) == 0)
      pinned = -1;
    return;
  }
  const int cpu = pl.cpus[(size_t)(t - 1) % pl.cpus.size()];
  if (pinned == cpu) return;
  cpu_set_t one;
  CPU_ZERO(&one);
  CPU_SET(cpu, &one);
  if (pthread_setaffinity_np(pthread_self(), sizeof(one), &one) == 0) pinned = cpu;
#else
  (void)pl; (void)t;
#endif
}

// bad_alloc, or an abort in builds without exceptions (WebAssembly)
[[noreturn]] inline void out_of_memory() {
#ifdef __cpp_exceptions
  throw std::bad_alloc();
#else
  std::abort();
#endif
}

// Memory straight from mmap, for the arrays the threads keep between calls (scratch, tvector).
// Not malloc's: the first call makes them while XLA's scratch for the call (~1 GB at 12k atoms)
// is live, and kept malloc blocks above it would split it from the heap's top, so that a later
// call's scratch no longer fits where it was and the heap grows by most of a scratch (+0.7 GiB
// RSS at 12k atoms; with mmap's the heap stays put). For small arrays only: XLA starts kernels
// from several threads (5 over 60 calls at 12k atoms), each with a team of its own, so a thread's
// arrays exist that many times over.
template <typename X>
struct MmapAlloc {
  using value_type = X;
  MmapAlloc() = default;
  template <typename U>
  MmapAlloc(const MmapAlloc<U>&) {}
  X* allocate(size_t n) {
    void* p = mmap(nullptr, n * sizeof(X), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) out_of_memory();
    return static_cast<X*>(p);
  }
  void deallocate(X* p, size_t n) { munmap(p, n * sizeof(X)); }
  template <typename U>
  bool operator==(const MmapAlloc<U>&) const { return true; }
  template <typename U>
  bool operator!=(const MmapAlloc<U>&) const { return false; }
};
template <typename X>
using tvector = std::vector<X, MmapAlloc<X>>;

// Round element count up to a stride whose byte size is an odd multiple of 128 B, preventing
// multi-array L1D cache-set aliasing on 4 KiB and 16 KiB set-associative caches.
template <typename X>
inline size_t stagger_stride(size_t n) {
  const size_t blk = 256 / sizeof(X);
  return ((n + blk - 1) & ~(blk - 1)) + (128 / sizeof(X));
}

// the calling thread's own array of at least n X, kept (grown, never shrunk) between calls; Tag
// tells a caller's arrays apart. Its contents are left from the last use (not zeroed).
template <typename X, typename Tag>
inline X* scratch(size_t n) {
  static thread_local tvector<X> v;
  if (v.size() < n) v.resize(n);
  return v.data();
}

// Grow-only, page-aligned mmap buffer kept between calls (never zeroed, avoids heap fragmentation
// around XLA's per-call scratch).
struct KeptBuf {
  void* p = nullptr;
  size_t cap = 0;
  KeptBuf() = default;
  KeptBuf(const KeptBuf&) = delete;
  KeptBuf& operator=(const KeptBuf&) = delete;
  ~KeptBuf() { if (p) munmap(p, cap); }
  void* get_bytes(size_t bytes) {
    const size_t need = std::max<size_t>(64, (bytes + 4095) & ~(size_t)4095);
    if (need <= cap) return p;
    if (p) munmap(p, cap);
    p = nullptr;
    cap = 0;
    void* q = mmap(nullptr, need, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (q == MAP_FAILED) out_of_memory();
    p = q;
    cap = need;
    return p;
  }
  template <typename X>
  X* get(size_t count) { return static_cast<X*>(get_bytes(count * sizeof(X))); }
};

// [lo, hi) of thread t of k in a static contiguous split of [0, count)
inline void split(int count, int t, int k, int& lo, int& hi) {
  lo = (int)((int64_t)count * t / k);
  hi = (int)((int64_t)count * (t + 1) / k);
}

// The atoms' split over a team, the same in every per-atom kernel: thread t's atoms are those of
// its run in the attention's gather passes (attn.cc's Runs: chunks of sched::RUN_CHUNK atoms, run t the
// chunks [nch t / R, nch (t + 1) / R), R = min(threads, nch)). With the teams pinned alike (worker
// t on the t-th CPU), each thread then finds the rows the kernel before it wrote for its atoms in
// its own core's L2, its chiplet's L3 and its NUMA node, not in another chiplet's or socket's (an
// atom's rows move between kernels only where a run's chunks are stolen). Kernels in fixed blocks
// of atoms (sums in a fixed order) keep their blocks: block b goes to the thread whose run holds
// its first atom.
inline int run_start(int n, int t, int nt) {          // run t's first atom (t >= the runs: n)
  const int nch = (n + sched::RUN_CHUNK - 1) / sched::RUN_CHUNK, R = std::max(1, std::min(nt, nch));
  return (int)sched::run_lo(n, R, t);                 // the one definition (sched.h), attn.cc's Runs too
}
inline void run_atoms(int n, int t, int nt, int& lo, int& hi) {
  lo = run_start(n, t, nt);
  hi = run_start(n, t + 1, nt);
}
inline void run_blocks(int n, int B, int t, int nt, int& b0, int& b1) {
  b0 = (run_start(n, t, nt) + B - 1) / B;
  b1 = (run_start(n, t + 1, nt) + B - 1) / B;
}

// The cache lines of [p, p + bytes) fetched for writing (PREFETCHW) some time before a kernel
// stores to them: its outputs' lines are mostly still in other cores' caches (the kernels that read
// them in the last step: an atom's rows are read by its partners' threads, ~30-40% of them on
// other chiplets at 12k atoms on 48 cores), and a store must first take the line from them (a
// read for ownership through the fabric: ~110 ns from another chiplet, ~200-330 from the other
// socket, against 13 in the own chiplet's L3). Fetched early, the transfer runs while the kernel
// computes. A small effect, ~1% of the MD step on one socket (12k water, medians of 3, the other
// changes held) and within the noise on two: the stores are only a part of what moves, the reads
// of the partners' rows the larger (with proj_fwd's rows not written at all, a timing-only
// ablation, the attention's passes were ~1.5 ms a layer faster: those rows' lines then stay shared
// in the readers' caches).
inline void prefetchw_span(void* p, size_t bytes) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(p), e = a + bytes;
  for (uintptr_t c = a & ~(uintptr_t)(CACHE_LINE - 1); c < e; c += CACHE_LINE)
    __builtin_prefetch(reinterpret_cast<void*>(c), 1, 3);
}

// The socket (package) of each thread of a team of `threads`, thread t on the t-th CPU of the
// calling thread's mask in the order above (the plans' order, the master on the first): empty where
// the team spans one socket. A copy (the caller keeps it for its region) of the calling thread's
// cache for its last mask and team size (several masters, e.g. engines run at once, each its own).
inline std::vector<int> team_pkgs(int threads) {
#if defined(__linux__) && defined(_OPENMP)
  static thread_local cpu_set_t last;
  static thread_local int last_threads = -1;
  static thread_local std::vector<int> pk;
  static thread_local bool multi = false;
  cpu_set_t set;
  CPU_ZERO(&set);
  if (threads <= 1 || sched_getaffinity(0, sizeof(set), &set) != 0) return {};
  if (last_threads != threads || !CPU_EQUAL(&set, &last)) {
    std::vector<int> ordered;
    int cores = 0;
    ordered_cpus(set, ordered, cores);
    pk.assign((size_t)threads, 0);
    multi = false;
    for (int t = 0; t < threads && !ordered.empty(); ++t) {
      pk[(size_t)t] = cpu_topo(ordered[std::min<size_t>((size_t)t, ordered.size() - 1)]).pkg;
      multi = multi || pk[(size_t)t] != pk[0];
    }
    last = set;
    last_threads = threads;
  }
  return multi ? pk : std::vector<int>();
#else
  (void)threads;
  return {};
#endif
}

// fn(u) for each of R runs in the order thread t takes them: its own, then those of the threads on
// its socket (t + 1, t + 2, ... with wrap-around, as on one socket), then the other sockets' (pkg:
// each run's socket, team_pkgs; null: one socket, the order t, t + 1, ... of before). Before, the
// last threads of a socket stole from the other socket first, and a chunk stolen there is all
// cross-socket fills (its rows, its slots, its outputs' lines: ~200-330 ns each against 13 in the
// own chiplet's L3 and ~110 in another chiplet's). 12k water MD step on 38 + 36 cores with the
// per-atom kernels' stealing and prefetchw (Steal, prefetchw_span): ~4% faster than with the old
// order (medians of 3), ~7% faster than before both. Without them (the static per-atom split) the
// order was within the noise. (Tried: nearest first, t + 1, t - 1, t + 2, ..., with the per-atom
// stealing: 4% faster on two sockets, 2% slower on one.)
template <typename Fn>
inline void steal_order(int t, int R, const int* pkg, Fn&& fn) {
  if (t < 0 || t >= R) t = ((t % R) + R) % R;
  fn(t);
  for (int pass = 0; pass < (pkg ? 2 : 1); ++pass)
    for (int d = 1; d < R; ++d) {
      const int u = (t + d) % R;
      if (pkg && ((pkg[u] == pkg[t]) != (pass == 0))) continue;
      fn(u);
    }
}

// The blocks of a per-atom kernel claimed like attn.cc's runs: thread t first takes the blocks of
// its run of the split above (run_blocks), one at a time, then what is left of the others' runs.
// The static split alone leaves the team waiting for its slowest thread, and the cores are not
// equally fast: on two sockets (12k water, 48 threads, per-thread timings) a thread of a chiplet whose
// eight cores all run the team took 0.62-0.71 ms for proj_fwd's blocks, one of a chiplet with four
// 0.37-0.40; the slowest thread of a region was 15-50% above the mean (heads_fwd 1.06 vs 0.70 ms).
// With stealing (12k water on 37 + 40 cores, a call's regions a layer): proj_fwd 0.93 -> 0.79 ms,
// proj_bwd 1.11 -> 0.81, heads_fwd 1.22 -> 0.89, post_bwd 0.68 -> 0.55; heads_bwd 0.69 -> 0.79
// (the kept rows of the blocks heads_fwd's thieves took are then in their caches; on one socket of
// 48 cores 0.74 -> 1.01, the others 0.01-0.21 ms faster each). The MD step (12k water, medians of
// 3): ~2% faster on 47 cores of one socket, ~4% on 47 + 28. A block's results do not depend on
// which thread computes it (no sums across blocks in the region), so the outputs are the same bits
// whoever takes it (12k water, float32: the same digest as without stealing). The cursors are the
// master's, made per region (Steal st(n, B, threads) before it; st.claim(t, fn) in it).
struct Steal {
  struct alignas(CACHE_LINE) Cur { std::atomic<int> v{0}; };
  int n, B, R;
  std::vector<Cur> cur;
  std::vector<int> pkgs;                   // each run's socket (team_pkgs; empty: one)
  const int* pkg;
  Steal(int n_, int B_, int threads)
      : n(n_), B(B_), R(std::max(1, threads)), cur(std::max(1, threads)), pkgs(team_pkgs(std::max(1, threads))),
        pkg(pkgs.empty() ? nullptr : pkgs.data()) {}
  Steal(const Steal&) = delete;
  Steal& operator=(const Steal&) = delete;
  template <typename Fn>
  void claim(int t, Fn&& fn) {
    steal_order(t, R, pkg, [&](int u) {
      int b0, b1;
      run_blocks(n, B, u, R, b0, b1);
      if (b0 >= b1) return;
      std::atomic<int>& v = cur[u].v;
      if (u != t && v.load(std::memory_order_relaxed) >= b1 - b0) return;
      for (;;) {
        const int b = b0 + v.fetch_add(1, std::memory_order_relaxed);
        if (b >= b1) break;
        fn(b);
      }
    });
  }
};

// A barrier of some of a team's threads (the first k of a region whose other threads have
// nothing to do: they go on to the region's end), as attn.cc's: spins a little, then sleeps
// (futex). Not OpenMP's: that one waits for the whole team.
struct alignas(CACHE_LINE) Barrier {
  std::atomic<uint32_t> count{0};
  alignas(CACHE_LINE) std::atomic<uint32_t> gen{0};
  alignas(CACHE_LINE) std::atomic<uint32_t> waiters{0};
  void wait(int k, int spin = BARRIER_SPIN) {
    if (k <= 1) return;
    const uint32_t g = gen.load(std::memory_order_acquire);
    if (count.fetch_add(1, std::memory_order_acq_rel) == (uint32_t)(k - 1)) {
      count.store(0, std::memory_order_relaxed);
      gen.store(g + 1, std::memory_order_seq_cst);
      if (waiters.load(std::memory_order_seq_cst) > 0) futex_wake_all(&gen);
      return;
    }
    for (int s = 0; s < spin; ++s) {
      if (gen.load(std::memory_order_acquire) != g) return;
      relax();
    }
    while (gen.load(std::memory_order_acquire) == g) {
      waiters.fetch_add(1, std::memory_order_seq_cst);
      if (gen.load(std::memory_order_seq_cst) == g) futex_wait(&gen, g);
      waiters.fetch_sub(1, std::memory_order_relaxed);
    }
  }
};

}  // namespace cpupin
