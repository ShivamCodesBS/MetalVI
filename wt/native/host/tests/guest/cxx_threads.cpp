// Exceptions on several threads at once: the dispatch state is per thread.
#include <windows.h>
#include <cstdio>
#include <stdexcept>
#include <string>

static int failures;
#define CHECK(cond, name) do { if (cond) std::printf("PASS %s\n", name); else { std::printf("FAIL %s\n", name); ++failures; } } while (0)

struct Counter {
    long *n;
    explicit Counter(long *p) : n(p) {}
    ~Counter() { ++*n; }
};

__attribute__((noinline)) static void leaf(int id, int i, long *dtors) {
    Counter c(dtors);
    if (i % 3 == 0) throw id * 100000 + i;
    if (i % 3 == 1) throw std::runtime_error(std::to_string(id) + ":" + std::to_string(i));
    throw static_cast<long long>(i);
}
__attribute__((noinline)) static void mid(int id, int i, long *dtors) {
    Counter c(dtors);
    leaf(id, i, dtors);
}

struct Result { int id; long ok; long dtors; };

static DWORD WINAPI worker(void *param) {
    Result *r = static_cast<Result *>(param);
    for (int i = 0; i < 600; ++i) {
        try {
            mid(r->id, i, &r->dtors);
        } catch (int v) {
            r->ok += v == r->id * 100000 + i;
        } catch (const std::exception &e) {
            r->ok += e.what() == std::to_string(r->id) + ":" + std::to_string(i);
        } catch (long long v) {
            r->ok += v == i;
        }
    }
    return 0;
}

int main() {
    const int N = 6;
    Result results[N];
    HANDLE threads[N];
    for (int t = 0; t < N; ++t) {
        results[t] = Result{ t + 1, 0, 0 };
        threads[t] = CreateThread(nullptr, 0, worker, &results[t], 0, nullptr);
    }
    bool started = true, joined = true, all = true;
    for (int t = 0; t < N; ++t) {
        started &= threads[t] != nullptr;
        if (threads[t]) joined &= WaitForSingleObject(threads[t], 60000) == WAIT_OBJECT_0;
        all &= results[t].ok == 600 && results[t].dtors == 1200;
    }
    CHECK(started, "threads created");
    CHECK(joined, "threads finished");
    CHECK(all, "every thread caught each of its 600 exceptions with both destructors run");
    std::printf("%s cxx_threads (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
