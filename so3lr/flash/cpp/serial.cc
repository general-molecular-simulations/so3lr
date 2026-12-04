// The CPU engine's kernels on one thread of the library's own (the server; cpp/__init__.py
// registers every FFI target a second time, under the server prefix, through these wrappers, and
// CpuSO3LR picks the server's for large systems: cpp.use_server). XLA runs the kernels from
// whichever of its threads is free, and each such thread is an OpenMP master with a team (a
// libgomp pool) of its own over the same pinned CPUs. When the next kernel comes from another
// thread, its pool wakes onto cores where the last pool's threads still spin, and XLA starts
// independent kernels at once (the long range beside both PME meshes in the strain call): two or
// three threads a core. On an 82-core node a region whose master alternates cost ~200 us against
// ~17 us, and the long range took 2.2 ms in some calls and 20 ms in others (12k water). On the
// server each kernel runs whole, XLA's
// thread asleep until it is done: kernels one at a time, all from one master, one team whose
// threads stay the same, pinned the same, warm. The server sits on the first of the process's
// CPUs in pin.h's order (its mask stays the process's: the teams' plans read it), so worker t is
// on the t-th CPU in every kernel, the attention's included ($SO3LR_CPU_SERVER_HOME=0: not). The
// hand-off costs two futex wake-ups a kernel (~10 us): small systems call the kernels directly.
// Only the execute stage is handed off (the others return at once). Slots: a wrapper per
// registered target, made at compile time (NSLOT of them), filled at load (so3lr_serial_slot).
// Every target, called directly or on the server, goes through its slot, which also gives the
// kernel its run-time team (g_team, so3lr_team_set).
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "pin.h"
#include "xla/ffi/api/c_api.h"
#if defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#include <time.h>
#endif
#if defined(__linux__)
#include <climits>
#include <linux/futex.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {

using Handler = XLA_FFI_Error* (*)(XLA_FFI_CallFrame*);
constexpr int NSLOT = 160;
Handler g_slot[NSLOT] = {};
int g_slot_mode[NSLOT] = {};                  // 0 direct, 1 on the server
bool g_home = true;
int g_spin = 2000;                            // the server's spins for the next kernel ($SO3LR_CPU_SERVER_SPIN)

#ifndef _OPENMP
// Persistent native C++ thread pool for compilers without OpenMP (Apple clang): spawns workers
// once with 4 MiB stacks and USER_INTERACTIVE QoS, briefly spins across back-to-back kernels
// within an MD step, and sleeps via macOS futex (os_sync_wait_on_address) when idle or waiting
// on a preempted worker.
thread_local int g_omp_tid = 0;
thread_local int g_omp_nt = 1;
thread_local bool g_in_par = false;

inline void mac_futex_wait(std::atomic<uint32_t>* addr, uint32_t val) {
#if defined(CPUPIN_MAC_FUTEX)
  if (__builtin_available(macOS 14.4, *)) {
    os_sync_wait_on_address(addr, val, sizeof(uint32_t), OS_SYNC_WAIT_ON_ADDRESS_NONE);
    return;
  }
#endif
  (void)addr; (void)val;
  std::this_thread::yield();
}
inline void mac_futex_wake_all(std::atomic<uint32_t>* addr) {
#if defined(CPUPIN_MAC_FUTEX)
  if (__builtin_available(macOS 14.4, *)) {
    os_sync_wake_by_address_all(addr, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_NONE);
    return;
  }
#endif
  (void)addr;
}

struct ParPool {
  std::mutex run_mu;
  int nworkers = 0;
  alignas(cpupin::CACHE_LINE) std::atomic<uint32_t> gen{0};
  alignas(cpupin::CACHE_LINE) std::atomic<uint32_t> done{0};
  alignas(cpupin::CACHE_LINE) std::atomic<int> sleeping{0};
  alignas(cpupin::CACHE_LINE) std::atomic<int> master_wait{0};
  void (*cur_fn)(void*, int, int) = nullptr;
  void* cur_ctx = nullptr;
  int cur_nt = 1;
  uint64_t spin_ns = 35000;

  ParPool() {
    if (const char* e = std::getenv("SO3LR_MAC_SPIN_US")) spin_ns = (uint64_t)std::max(0, std::atoi(e)) * 1000ULL;
  }
  struct StartArg { ParPool* pool; int id; uint32_t init_gen; };
  static void* worker_entry(void* p) {
    StartArg* a = static_cast<StartArg*>(p);
    ParPool* pool = a->pool;
    const int id = a->id;
    const uint32_t ig = a->init_gen;
    delete a;
    pool->worker_loop(id, ig);
    return nullptr;
  }
  void ensure(int nw, uint32_t init_gen) {
    while (nworkers < nw) {
      const int id = ++nworkers;
#if defined(__APPLE__)
      pthread_t th;
      pthread_attr_t attr;
      pthread_attr_init(&attr);
      pthread_attr_setstacksize(&attr, 4 * 1024 * 1024);
      pthread_create(&th, &attr, worker_entry, new StartArg{this, id, init_gen});
      pthread_detach(th);
      pthread_attr_destroy(&attr);
#else
      std::thread([this, id, init_gen]() { worker_loop(id, init_gen); }).detach();
#endif
    }
  }
  void worker_loop(int id, uint32_t my_gen) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    bool did_work = false;
    for (;;) {
      uint32_t g = gen.load(std::memory_order_acquire);
      if (g == my_gen) {
#if defined(__APPLE__)
        if (did_work && spin_ns > 0) {
          const uint64_t t0 = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
          do {
            for (int k = 0; k < 256; ++k) {
              g = gen.load(std::memory_order_acquire);
              if (g != my_gen) break;
#if defined(__aarch64__)
              asm volatile("yield");
#endif
            }
          } while (g == my_gen && (clock_gettime_nsec_np(CLOCK_UPTIME_RAW) - t0) < spin_ns);
        }
#else
        if (did_work) {
          for (int k = 0; k < 8000; ++k) {
            g = gen.load(std::memory_order_acquire);
            if (g != my_gen) break;
#if defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
          }
        }
#endif
        while ((g = gen.load(std::memory_order_acquire)) == my_gen) {
          sleeping.fetch_add(1, std::memory_order_seq_cst);
          if (gen.load(std::memory_order_seq_cst) == my_gen) mac_futex_wait(&gen, my_gen);
          sleeping.fetch_sub(1, std::memory_order_relaxed);
        }
      }
      my_gen = g;
      const int nt = cur_nt;
      if (id < nt) {
        did_work = true;
        g_omp_tid = id; g_omp_nt = nt; g_in_par = true;
        cur_fn(cur_ctx, id, nt);
        g_in_par = false; g_omp_tid = 0; g_omp_nt = 1;
        if (done.fetch_add(1, std::memory_order_acq_rel) == (uint32_t)(nt - 2)) {
          if (master_wait.load(std::memory_order_seq_cst)) mac_futex_wake_all(&done);
        }
      } else {
        did_work = false;
      }
    }
  }
  void run(int nt, void (*fn)(void*, int, int), void* ctx) {
#if defined(__APPLE__)
    static thread_local bool qos_set = false;
    if (!qos_set) {
      pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
      qos_set = true;
    }
#endif
    if (nt <= 1 || g_in_par) {
      const int pt = g_omp_tid, pn = g_omp_nt;
      g_omp_tid = 0; g_omp_nt = 1;
      fn(ctx, 0, 1);
      g_omp_tid = pt; g_omp_nt = pn;
      return;
    }
    std::lock_guard<std::mutex> lk(run_mu);
    const uint32_t prev_g = gen.load(std::memory_order_relaxed);
    ensure(nt - 1, prev_g);
    cur_fn = fn;
    cur_ctx = ctx;
    cur_nt = nt;
    done.store(0, std::memory_order_relaxed);
    gen.store(prev_g + 1, std::memory_order_seq_cst);
    if (sleeping.load(std::memory_order_seq_cst) > 0) mac_futex_wake_all(&gen);
    g_omp_tid = 0; g_omp_nt = nt; g_in_par = true;
    fn(ctx, 0, nt);
    g_in_par = false; g_omp_tid = 0; g_omp_nt = 1;
    const uint32_t want = (uint32_t)(nt - 1);
    for (int k = 0; k < 4000; ++k) {
      if (done.load(std::memory_order_acquire) >= want) return;
#if defined(__aarch64__)
      asm volatile("yield");
#elif defined(__x86_64__) || defined(__i386__)
      __builtin_ia32_pause();
#endif
    }
    master_wait.store(1, std::memory_order_seq_cst);
    uint32_t d;
    while ((d = done.load(std::memory_order_seq_cst)) < want) mac_futex_wait(&done, d);
    master_wait.store(0, std::memory_order_relaxed);
  }
  static ParPool& get() {
    static ParPool* p = new ParPool();
    return *p;
  }
};
#endif

#if defined(__linux__)
inline void relax() {
#if defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield");
#endif
}
inline void fwait(std::atomic<int>* a, int v) {
  syscall(SYS_futex, reinterpret_cast<int*>(a), FUTEX_WAIT_PRIVATE, v, nullptr, nullptr, 0);
}
inline void fwake(std::atomic<int>* a) {
  syscall(SYS_futex, reinterpret_cast<int*>(a), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

// wait until *a == want: spin `spin` times, then sleep
inline void wait_for(std::atomic<int>& a, int want, int spin) {
  for (int s = 0; s < spin; ++s) {
    if (a.load(std::memory_order_acquire) == want) return;
    relax();
  }
  for (;;) {
    const int v = a.load(std::memory_order_acquire);
    if (v == want) return;
    fwait(&a, v);
  }
}
#endif

// the index of the call's "threads" attribute (every kernel has one; -1: none)
inline int64_t threads_index(const XLA_FFI_CallFrame* f) {
  const XLA_FFI_Attrs& a = f->attrs;
  for (int64_t i = 0; i < a.size; ++i) {
    const XLA_FFI_ByteSpan* nm = a.names[i];
    if (a.types[i] == XLA_FFI_AttrType_SCALAR && nm->len == 7 && std::memcmp(nm->ptr, "threads", 7) == 0 &&
        static_cast<const XLA_FFI_Scalar*>(a.attrs[i])->dtype == XLA_FFI_DataType_S64)
      return i;
  }
  return -1;
}
// the call's "threads" attribute (-1: none)
inline int64_t threads_attr(const XLA_FFI_CallFrame* f) {
  const int64_t i = threads_index(f);
  return i < 0 ? -1 : *static_cast<const int64_t*>(static_cast<const XLA_FFI_Scalar*>(f->attrs.attrs[i])->value);
}

// Run-time teams: a call whose "threads" attribute is k runs with g_team[k] threads instead where
// that is set (so3lr_team_set; 0: k). The attribute is fixed when the program is traced, and the
// engine's choice between one socket and all its cores (cpu.py's CpuSO3LR._tune) is made by timing
// calls of the compiled program: the kernel gets a copy of XLA's call frame whose "threads" points
// at the run-time value (XLA's own frame and attribute storage are not written). Every kernel of a
// call sees the same value (cpu.py sets it between calls, none in flight).
constexpr int NTEAM = 4096;
std::atomic<int> g_team[NTEAM];
std::atomic<int64_t> g_team_calls{0};         // kernel calls run on a run-time team (so3lr_team_calls)

inline XLA_FFI_Error* run_handler(Handler h, XLA_FFI_CallFrame* f) {
#if defined(__APPLE__)
  static thread_local bool qos_set = false;
  if (!qos_set) {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    qos_set = true;
  }
#endif
  const int64_t i = threads_index(f);
  if (i < 0) return h(f);
  const int64_t k = *static_cast<const int64_t*>(static_cast<const XLA_FFI_Scalar*>(f->attrs.attrs[i])->value);
  const int t = k > 0 && k < NTEAM ? g_team[k].load(std::memory_order_relaxed) : 0;
  constexpr int64_t MAXATTR = 64;
  if (t <= 0 || t == k || f->attrs.size > MAXATTR) return h(f);
  int64_t value = t;
  XLA_FFI_Scalar scalar{XLA_FFI_DataType_S64, &value};
  void* attrs[MAXATTR];
  for (int64_t a = 0; a < f->attrs.size; ++a) attrs[a] = f->attrs.attrs[a];
  attrs[i] = &scalar;
  XLA_FFI_CallFrame g = *f;
  g.attrs.attrs = attrs;
  g_team_calls.fetch_add(1, std::memory_order_relaxed);
  XLA_FFI_Error* r = h(&g);
  f->future = g.future;
  return r;
}

// The server: one thread, made on first use (with the affinity and memory policy of the XLA
// thread that first calls: the process's), running one posted kernel at a time. The caller sleeps
// while it runs (a spinning caller would take a core from the team); the server spins briefly for
// the next kernel, then sleeps: XLA's thread, woken when a kernel is done, needs a CPU to run the
// ops between kernels and to post the next, and every other CPU holds a team thread still spinning
// (12k water on 74 cores, MD steps: 200000 spins 55-61 ms, 2000 57-58, none 55-60; on 37 cores
// 57.5-65 / 56.3-57.2 / 56.4-56.9).
struct Server {
  std::mutex callers;
  alignas(64) std::atomic<int> state{0};      // 0 idle, 1 posted, 2 done
  void (*job)(void*) = nullptr;               // the posted work and its argument
  void* arg = nullptr;
  int home = -1;                             // the CPU the server keeps to (-1: none)
#if defined(__linux__)
  cpu_set_t mask;
#else
  std::mutex mu;
  std::condition_variable cv;
#endif

  Server() {
#if defined(__linux__) && defined(_OPENMP)
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0 && cpupin::enabled() && g_home) {
      std::vector<int> ordered;
      int cores = 0;
      cpupin::ordered_cpus(mask, ordered, cores);
      if (cores > 1 && !ordered.empty()) home = ordered[0];
    }
#endif
    std::thread([this] { loop(); }).detach();
  }
  // onto the home CPU (pinned to it for a moment), the mask then the process's again: it stays
  // there (no team's worker is pinned to the master's CPU), and the plans see the whole mask
  void go_home() {
#if defined(__linux__)
    if (home < 0 || sched_getcpu() == home) return;
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(home, &one);
    if (pthread_setaffinity_np(pthread_self(), sizeof(one), &one) == 0)
      pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
#endif
  }
  void loop() {
    for (;;) {
#if defined(__linux__)
      wait_for(state, 1, g_spin);
      go_home();
      job(arg);
      state.store(2, std::memory_order_release);
      fwake(&state);
#else
      {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return state.load(std::memory_order_acquire) == 1; });
      }
      job(arg);
      {
        std::lock_guard<std::mutex> lk(mu);
        state.store(2, std::memory_order_release);
      }
      cv.notify_one();
#endif
    }
  }
  // fn() on the server, this thread asleep until it is done
  template <typename Fn>
  void call(Fn&& fn) {
    std::lock_guard<std::mutex> g(callers);
    job = [](void* a) { (*static_cast<Fn*>(a))(); };
    arg = &fn;
#if defined(__linux__)
    state.store(1, std::memory_order_release);
    fwake(&state);
    wait_for(state, 2, 0);
    state.store(0, std::memory_order_relaxed);
#else
    {
      std::lock_guard<std::mutex> lk(mu);
      state.store(1, std::memory_order_release);
    }
    cv.notify_one();
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return state.load(std::memory_order_acquire) == 2; });
    }
    state.store(0, std::memory_order_relaxed);
#endif
  }
  XLA_FFI_Error* run(Handler h, XLA_FFI_CallFrame* f) {
    XLA_FFI_Error* ret = nullptr;
    call([&] { ret = run_handler(h, f); });
    return ret;
  }
  static Server& get() {
    static Server* s = new Server();          // never destroyed: the thread outlives static destructors
    return *s;
  }
};

inline XLA_FFI_Error* dispatch(int slot, XLA_FFI_CallFrame* f) {
  const Handler h = g_slot[slot];
  if (f->stage != XLA_FFI_ExecutionStage_EXECUTE) return h(f);
  if (g_slot_mode[slot] == 1 && threads_attr(f) > 1) return Server::get().run(h, f);
  return run_handler(h, f);
}

template <int I>
XLA_FFI_Error* slot_fn(XLA_FFI_CallFrame* f) { return dispatch(I, f); }

template <int... I>
struct Table {
  static constexpr Handler fns[sizeof...(I)] = {&slot_fn<I>...};
};
template <int... I>
constexpr Table<I...> table_of(std::integer_sequence<int, I...>) { return {}; }
using Wrappers = decltype(table_of(std::make_integer_sequence<int, NSLOT>()));

}  // namespace

// slot i's wrapper of the handler fn, run directly (mode 0) or on the server (1); null: slot out
// of range
extern "C" void* so3lr_serial_slot(int i, void* fn, int mode) {
  if (i < 0 || i >= NSLOT) return nullptr;
  g_slot[i] = reinterpret_cast<Handler>(fn);
  g_slot_mode[i] = mode;
  return reinterpret_cast<void*>(Wrappers::fns[i]);
}
// home: the server keeps to the first CPU (before any kernel runs)
extern "C" void so3lr_serial_init(int home) {
  g_home = home != 0;
  g_spin = (int)cpupin::env_int("SO3LR_CPU_SERVER_SPIN", g_spin);
}
// teams smaller than the mask's cores pinned to its first cores (1) or left to the scheduler (0):
// pin.h's cpupin::compact, set by cpu.py before an engine's first kernel
extern "C" void so3lr_pin_compact(int on) { cpupin::compact().store(on ? 1 : 0); }
// calls traced with "threads" = traced run with `threads` threads from now on (0: traced); the
// previous value
extern "C" int so3lr_team_set(int traced, int threads) {
  if (traced <= 0 || traced >= NTEAM) return 0;
  return g_team[traced].exchange(threads == traced ? 0 : std::max(threads, 0));
}
// kernel calls run on a run-time team so far (tests)
extern "C" int64_t so3lr_team_calls() { return g_team_calls.load(); }

// The server and its team made now (the engine's construction, before XLA runs a call): their
// threads, stacks and libgomp's team structures are then not allocated in the middle of the first
// call, while XLA's scratch for it is live (pin.h's MmapAlloc: a block kept above the scratch can
// make the heap grow by most of a scratch on a later call)
extern "C" void so3lr_server_warm(int threads) {
  Server::get().call([&] {
    const cpupin::Plan& pins = cpupin::plan(threads);
    par::run(threads, [&](int, int) { cpupin::pin(pins); });
  });
}

#ifndef _OPENMP
extern "C" int so3lr_omp_tid() { return g_omp_tid; }
extern "C" int so3lr_omp_nt() { return g_omp_nt; }
extern "C" void so3lr_par_run(int nt, void (*fn)(void*, int, int), void* ctx) { ParPool::get().run(nt, fn, ctx); }
#endif

// rows.cc's host-side builders (cpu.py calls them through ctypes from Python's thread) on the
// server: a team started from another thread is a second libgomp pool, and once a process has more
// OpenMP threads than CPUs libgomp spins 1000 times (not GOMP_SPINCOUNT) before a thread sleeps,
// so that every region of the server's team then starts with its threads asleep (12k water on 88
// cores: ~76 us a region to wake them, ~110 for the last, against ~13 warm)
extern "C" int so3lr_rows(const double* R, int n, const double* box, double cut, int K, int threads, int32_t* nbr,
                          int32_t* cnt, int32_t* rev, int32_t* pidx);
extern "C" int64_t so3lr_sched(const double* R, int n, const double* box, double cut, const int32_t* nbr,
                               const int32_t* cnt, const int32_t* rev, int K, int threads, int32_t* out, int64_t len);
extern "C" int so3lr_rows_srv(const double* R, int n, const double* box, double cut, int K, int threads,
                              int32_t* nbr, int32_t* cnt, int32_t* rev, int32_t* pidx) {
  int r = 0;
  Server::get().call([&] { r = so3lr_rows(R, n, box, cut, K, threads, nbr, cnt, rev, pidx); });
  return r;
}
extern "C" int64_t so3lr_sched_srv(const double* R, int n, const double* box, double cut, const int32_t* nbr,
                                   const int32_t* cnt, const int32_t* rev, int K, int threads, int32_t* out,
                                   int64_t len) {
  int64_t r = 0;
  Server::get().call([&] { r = so3lr_sched(R, n, box, cut, nbr, cnt, rev, K, threads, out, len); });
  return r;
}
