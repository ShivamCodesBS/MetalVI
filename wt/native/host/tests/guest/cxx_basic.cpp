// C++ exceptions through the MinGW-w64 runtime (libgcc's SEH unwinder):
// _Unwind_RaiseException -> RaiseException, __gxx_personality_seh0 ->
// RtlLookupFunctionEntry / RtlVirtualUnwind / RtlUnwindEx.
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

static int failures;
#define CHECK(cond, name) do { if (cond) std::printf("PASS %s\n", name); else { std::printf("FAIL %s\n", name); ++failures; } } while (0)

static int dtor_count;
struct Guard {
    int id;
    explicit Guard(int i) : id(i) {}
    ~Guard() { dtor_count += id; }
};

__attribute__((noinline)) static void thrower(int v) {
    Guard g(1);
    if (v > 0) throw v;
    std::puts("     (no throw this time)");
}
__attribute__((noinline)) static void middle(int v) {
    Guard g(10);
    thrower(v);
    std::puts("     (no throw this time)");
}
__attribute__((noinline)) static void outer(int v) {
    Guard g(100);
    middle(v);
}

struct Base { virtual ~Base() {} virtual const char *name() const { return "Base"; } };
struct Derived : Base { const char *name() const override { return "Derived"; } };

__attribute__((noinline)) static void throw_derived() { throw Derived(); }
__attribute__((noinline)) static void throw_runtime(const char *m) { throw std::runtime_error(m); }

__attribute__((noinline)) static int rethrower() {
    try {
        throw_runtime("first");
    } catch (const std::exception &e) {
        Guard g(1000);
        throw;
    }
    return 0;
}

__attribute__((noinline)) static int nested() {
    int r = 0;
    try {
        try {
            throw 7;
        } catch (int v) {
            r += v;
            try {
                throw std::string("inner");
            } catch (const std::string &s) {
                r += (int)s.size();
            }
            throw 100L;
        }
    } catch (long v) {
        r += (int)v;
    }
    return r;
}

// Callee-saved registers must come back with the values the catching frame had.
__attribute__((noinline)) static long long regs(long long a, long long b, long long c, long long d, long long e, long long f) {
    volatile long long sink = 0;
    long long x = a * 3, y = b * 5, z = c * 7, w = d * 11, u = e * 13, v = f * 17;
    double p = (double)a * 1.5, q = (double)b * 2.5;
    try {
        outer((int)a);
    } catch (int k) {
        sink = k;
    }
    return x + y + z + w + u + v + (long long)(p + q) + sink;
}

int main() {
    // 1. throw through three frames, destructors run innermost first
    dtor_count = 0;
    int caught = 0;
    try {
        outer(42);
    } catch (int v) {
        caught = v;
    }
    CHECK(caught == 42, "throw int across three frames");
    CHECK(dtor_count == 111, "destructors ran during unwind");

    // 2. no throw: normal path still works
    dtor_count = 0;
    try { outer(0); } catch (...) { caught = -1; }
    CHECK(caught == 42 && dtor_count == 111, "no-throw path");

    // 3. catch by base reference
    const char *n = "";
    try { throw_derived(); } catch (const Base &b) { n = b.name(); }
    CHECK(std::strcmp(n, "Derived") == 0, "catch derived by base reference");

    // 4. std::exception with what()
    std::string what;
    try { throw_runtime("boom"); } catch (const std::exception &e) { what = e.what(); }
    CHECK(what == "boom", "std::runtime_error what()");

    // 5. rethrow with a cleanup in the catch block
    dtor_count = 0; what.clear();
    try { rethrower(); } catch (const std::runtime_error &e) { what = e.what(); }
    CHECK(what == "first" && dtor_count == 1000, "rethrow");

    // 6. nested try blocks, exception thrown from inside a catch
    CHECK(nested() == 7 + 5 + 100, "nested try / throw from catch");

    // 7. catch (...)
    int any = 0;
    try { throw_runtime("x"); } catch (...) { any = 1; }
    CHECK(any == 1, "catch (...)");

    // 8. handler type mismatch skips to the right clause
    int which = 0;
    try { outer(5); } catch (const char *) { which = 1; } catch (double) { which = 2; } catch (int) { which = 3; }
    CHECK(which == 3, "handler selection by type");

    // 9. callee-saved registers and xmm restored in the catching frame
    long long want = 2 * 3 + 3 * 5 + 4 * 7 + 5 * 11 + 6 * 13 + 7 * 17 + (long long)(2 * 1.5 + 3 * 2.5) + 2;
    CHECK(regs(2, 3, 4, 5, 6, 7) == want, "nonvolatile registers restored");

    // 10. many throws in a loop (stack is really unwound each time)
    long sum = 0;
    for (int i = 1; i <= 2000; ++i) {
        try { outer(i); } catch (int v) { sum += v; }
    }
    CHECK(sum == 2000L * 2001 / 2, "2000 throws in a loop");

    std::printf("%s cxx_basic (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
