// macOS compatibility layer for building FEXCore (spike quality).
// Force-included (-include) into every FEXCore translation unit, plus shim headers
// under include/ that stand in for Linux-only headers. Nothing here changes codegen.
#pragma once
#ifdef __APPLE__
#include <errno.h>
#include <fcntl.h>
#include <malloc/malloc.h>
#include <os/os_sync_wait_on_address.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

// ---- mmap / madvise flags that do not exist on macOS (ignored or approximated)
#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0 // callers pass an address hint; macOS never replaces without MAP_FIXED
#endif
#ifndef MAP_NORESERVE
#define MAP_NORESERVE 0
#endif
#ifndef MAP_STACK
#define MAP_STACK 0
#endif
#ifndef MAP_GROWSDOWN
#define MAP_GROWSDOWN 0
#endif
#ifndef MAP_POPULATE
#define MAP_POPULATE 0
#endif
#ifndef MADV_HUGEPAGE
#define MADV_HUGEPAGE MADV_NORMAL
#define MADV_NOHUGEPAGE MADV_NORMAL
#endif
#ifndef MADV_DONTDUMP
#define MADV_DONTDUMP MADV_NORMAL
#endif
#ifndef MAP_ANONYMOUS
#define MAP_ANONYMOUS MAP_ANON
#endif
#ifndef O_PATH
#define O_PATH 0
#endif

// ---- Linux syscall numbers FEXCore issues directly; routed through fex_macos_syscall
#define FEX_MACOS_SYS_BASE 0x7f000
#define SYS_futex (FEX_MACOS_SYS_BASE + 1)
#define SYS_rt_sigprocmask (FEX_MACOS_SYS_BASE + 2)
#define SYS_gettid (FEX_MACOS_SYS_BASE + 3)
#define SYS_getcpu (FEX_MACOS_SYS_BASE + 4)
#define SYS_tgkill (FEX_MACOS_SYS_BASE + 5)
#define SYS_renameat2 (FEX_MACOS_SYS_BASE + 6)
#define SYS_getrandom (FEX_MACOS_SYS_BASE + 7)
#define SYS_memfd_create (FEX_MACOS_SYS_BASE + 8)

#define FUTEX_WAIT 0
#define FUTEX_WAKE 1
#define FUTEX_WAIT_BITSET 9
#define FUTEX_WAKE_BITSET 10
#define FUTEX_PRIVATE_FLAG 128
#define FUTEX_CLOCK_REALTIME 256

#ifdef __cplusplus
extern "C" {
#endif
static inline long fex_macos_syscall(long nr, ...) {
  va_list ap;
  va_start(ap, nr);
  long ret = -1;
  switch (nr) {
  case SYS_futex: {
    uint32_t* addr = va_arg(ap, uint32_t*);
    int op = va_arg(ap, int) & ~(FUTEX_PRIVATE_FLAG | FUTEX_CLOCK_REALTIME);
    uint32_t val = va_arg(ap, uint32_t);
    const struct timespec* ts = va_arg(ap, const struct timespec*);
    if (op == FUTEX_WAIT || op == FUTEX_WAIT_BITSET) {
      // Bitsets are ignored: every waker wakes every waiter, callers re-check their condition.
      if (ts && op == FUTEX_WAIT) {
        uint64_t ns = (uint64_t)ts->tv_sec * 1000000000ull + (uint64_t)ts->tv_nsec;
        ret = os_sync_wait_on_address_with_timeout(addr, val, 4, OS_SYNC_WAIT_ON_ADDRESS_NONE, OS_CLOCK_MACH_ABSOLUTE_TIME, ns);
      } else {
        ret = os_sync_wait_on_address(addr, val, 4, OS_SYNC_WAIT_ON_ADDRESS_NONE);
      }
      ret = ret < 0 ? -1 : 0;
    } else if (op == FUTEX_WAKE || op == FUTEX_WAKE_BITSET) {
      os_sync_wake_by_address_all(addr, 4, OS_SYNC_WAKE_BY_ADDRESS_NONE);
      ret = 0;
    } else {
      errno = ENOSYS;
    }
    break;
  }
  case SYS_rt_sigprocmask: {
    int how = va_arg(ap, int);
    const uint64_t* set = va_arg(ap, const uint64_t*);
    uint64_t* old = va_arg(ap, uint64_t*);
    sigset_t s = set ? (sigset_t)*set : 0, o = 0;
    ret = pthread_sigmask(how, set ? &s : NULL, &o);
    if (old) *old = o;
    break;
  }
  case SYS_gettid: {
    uint64_t tid = 0;
    pthread_threadid_np(NULL, &tid);
    ret = (long)(tid & 0x7fffffff);
    break;
  }
  case SYS_getcpu: {
    uint32_t* cpu = va_arg(ap, uint32_t*);
    uint32_t* node = va_arg(ap, uint32_t*);
    if (cpu) *cpu = 0;
    if (node) *node = 0;
    ret = 0;
    break;
  }
  case SYS_getrandom: {
    void* buf = va_arg(ap, void*);
    size_t len = va_arg(ap, size_t);
    arc4random_buf(buf, len);
    ret = (long)len;
    break;
  }
  default: errno = ENOSYS; break;
  }
  va_end(ap);
  return ret;
}

static inline void* memalign(size_t align, size_t size) {
  void* p = NULL;
  if (align < sizeof(void*)) align = sizeof(void*);
  return posix_memalign(&p, align, size) == 0 ? p : NULL;
}
static inline size_t malloc_usable_size(void* p) { return malloc_size(p); }
static inline int prctl(int op, ...) { (void)op; errno = EINVAL; return -1; }
#ifdef __cplusplus
}
#endif
#define syscall fex_macos_syscall

#define PR_SET_VMA 0x53564d41
#define PR_SET_VMA_ANON_NAME 0
#endif // __APPLE__

#ifdef __APPLE__
// ---- glibc extras
#include <math.h>
static inline void sincos(double x, double* s, double* c) { __sincos(x, s, c); }
static inline void sincosf(float x, float* s, float* c) { __sincosf(x, s, c); }
// mremap does not exist on macOS. Only FEXCore's on-disk code cache loader uses it; that feature stays off.
#define MREMAP_MAYMOVE 1
#define MREMAP_FIXED 2
#define MREMAP_DONTUNMAP 4
static inline void* mremap(void* a, size_t o, size_t n, int f, ...) { (void)a; (void)o; (void)n; (void)f; errno = ENOSYS; return MAP_FAILED; }
#endif

#ifdef __APPLE__
// getdents64: only used by FEXCore's cache-directory cleanup helpers. Report "no entries".
static inline ssize_t getdents64(int fd, void* buf, size_t len) { (void)fd; (void)buf; (void)len; return 0; }
#endif

#ifdef __APPLE__
// glibc's aligned_alloc accepts any power-of-two alignment and any size. macOS returns NULL
// unless the alignment is at least sizeof(void*) (and historically a divisor of the size).
// fextl containers call it with alignof(T), e.g. 4 for uint32_t.
static inline void* fex_macos_aligned_alloc(size_t align, size_t size) {
  void* p = NULL;
  if (align < sizeof(void*)) align = sizeof(void*);
  return posix_memalign(&p, align, size ? size : 1) == 0 ? p : NULL;
}
#define aligned_alloc fex_macos_aligned_alloc
#endif
