// Read-only tables shared by the processes of a node ($SO3LR_SHARE_TABLES=<dir>, which so3lr many
// sets for its workers: a directory on tmpfs, removed when it ends). Each worker has the same
// radial tables (attn.cc's tab, [nodes, 4, F]: ~8 MB a layer at T-M's width) in a buffer of its
// own, and four workers on one 16 MB L3 evict each other's rows: with tables a quarter the size,
// a 45-atom molecule's call on every core of a 2x 64-core node took 4.2 ms against 5.1. share() gives the kernels one copy a NUMA node instead: a file in <dir> named by the
// table's contents (FNV-1a) and the node, written once under a temporary name and renamed (a
// reader sees whole files only), compared byte for byte with the process's own buffer once, then
// mapped read-only.
// The same values: the same bits. Any failure: the process's own buffer, as without it.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace shro {

constexpr size_t MIN_BYTES = 1 << 20;   // smaller tables stay the process's own

inline const char* dir() {
  static const char* d = [] {
    const char* e = std::getenv("SO3LR_SHARE_TABLES");
    return (e && *e) ? e : static_cast<const char*>(nullptr);
  }();
  return d;
}

inline uint64_t fnv1a(const unsigned char* p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
  return h;
}

// a few spans of a and b equal (a call's check that the buffer at a cached address is still the
// table that was shared from it)
inline bool spans_equal(const void* a, const void* b, size_t n) {
  const size_t k = n < 256 ? n : 256;
  const char *x = static_cast<const char*>(a), *y = static_cast<const char*>(b);
  return std::memcmp(x, y, k) == 0 && std::memcmp(x + (n - k) / 2, y + (n - k) / 2, k) == 0 &&
         std::memcmp(x + n - k, y + n - k, k) == 0;
}

#if defined(__linux__)
inline const void* map_file(const char* path, size_t bytes) {
  const int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return nullptr;
  struct stat st;
  void* m = MAP_FAILED;
  if (fstat(fd, &st) == 0 && (size_t)st.st_size == bytes)
    m = mmap(nullptr, bytes, PROT_READ, MAP_SHARED, fd, 0);
  close(fd);
  return m == MAP_FAILED ? nullptr : m;
}

inline bool write_file(const char* path, const void* src, size_t bytes) {
  char tmp[600];
  std::snprintf(tmp, sizeof(tmp), "%s.%d.tmp", path, (int)getpid());
  const int fd = open(tmp, O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
  if (fd < 0) return false;
  const char* p = static_cast<const char*>(src);
  size_t left = bytes;
  while (left > 0) {
    const ssize_t w = write(fd, p, left);
    if (w <= 0) { close(fd); unlink(tmp); return false; }
    p += w;
    left -= (size_t)w;
  }
  close(fd);
  if (rename(tmp, path) != 0) { unlink(tmp); return false; }
  return true;
}
#endif

template <typename T>
inline const T* share(const T* src, size_t count) {
#if defined(__linux__)
  const char* d = dir();
  const size_t bytes = count * sizeof(T);
  if (!d || !src || bytes < MIN_BYTES) return src;
  struct Entry { const void* src; size_t bytes; const void* shared; };
  static std::mutex mu;
  static std::vector<Entry> cache;                       // buffers seen (the last CACHE_MAX), by address
  static std::vector<Entry> maps;                        // the files mapped, one mapping each
  constexpr size_t CACHE_MAX = 64;
  std::lock_guard<std::mutex> lock(mu);
  for (Entry& e : cache)
    if (e.src == src && e.bytes == bytes) {
      if (!e.shared) return src;                         // not shared before: its own (no retry a call)
      if (spans_equal(src, e.shared, bytes)) return static_cast<const T*>(e.shared);
      e.src = nullptr;                                   // another array now at that address
    }
  auto remember = [&](const void* shared) {
    if (cache.size() >= CACHE_MAX) cache.erase(cache.begin());
    cache.push_back({src, bytes, shared});
  };
  // a new engine's buffer with a table already mapped (the same model's): that mapping, with no
  // hash and no file (each engine had added a hash of the table and a mapping of its own)
  for (const Entry& e : maps)
    if (e.bytes == bytes && spans_equal(src, e.shared, bytes) && std::memcmp(src, e.shared, bytes) == 0) {
      remember(e.shared);
      return static_cast<const T*>(e.shared);
    }
  // a copy a NUMA node, written by its first process (tmpfs pages are placed where they are first
  // written): one copy for the node's 128 workers made every read but one node's remote, and
  // that node's memory the bottleneck (a 45-atom molecule's call 5.0 -> 8.6 ms)
  unsigned cpu = 0, node = 0;
  if (syscall(SYS_getcpu, &cpu, &node, nullptr) != 0) node = 0;
  char path[512];
  std::snprintf(path, sizeof(path), "%s/so3lr_tab_%016llx_%zu_n%u", d,
                (unsigned long long)fnv1a(reinterpret_cast<const unsigned char*>(src), bytes), bytes, node);
  const void* m = map_file(path, bytes);
  if (!m && write_file(path, src, bytes)) m = map_file(path, bytes);
  if (!m) m = map_file(path, bytes);                     // another process's rename won the race
  if (m && std::memcmp(m, src, bytes) != 0) { munmap(const_cast<void*>(m), bytes); m = nullptr; }
  if (m) maps.push_back({nullptr, bytes, m});
  remember(m);
  return m ? static_cast<const T*>(m) : src;
#else
  (void)count;
  return src;
#endif
}

}  // namespace shro
