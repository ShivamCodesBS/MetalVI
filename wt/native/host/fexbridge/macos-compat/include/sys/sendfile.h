/* macOS shim: Linux-style sendfile(out, in, offset*, count) as a read/write loop. */
#pragma once
#include <unistd.h>
static inline ssize_t fex_linux_sendfile(int out, int in, off_t* off, size_t count) {
  (void)off; char buf[65536]; size_t done = 0;
  while (done < count) { ssize_t r = read(in, buf, count - done < sizeof buf ? count - done : sizeof buf); if (r <= 0) break;
    ssize_t w = write(out, buf, (size_t)r); if (w != r) return -1; done += (size_t)r; }
  return (ssize_t)done;
}
#define sendfile fex_linux_sendfile
