// C++ exceptions in the Microsoft ABI, handled by the real __CxxFrameHandler3
// and _CxxThrowException from the game's vcruntime140.dll: the same code path
// the game takes (throw -> RaiseException(0xE06D7363) -> __CxxFrameHandler3 ->
// RtlUnwindEx with a STATUS_UNWIND_CONSOLIDATE record -> catch funclet).
//
// Built with clang for x86_64-pc-windows-msvc, without any Microsoft headers
// or libraries: everything external is declared here and imported from the
// DLLs directly.
extern "C" {
int __stdio_common_vfprintf(unsigned long long options, void *stream, const char *format, void *locale, __builtin_va_list args);
void *__acrt_iob_func(unsigned index);
int fflush(void *stream);
[[noreturn]] void exit(int code);
int strcmp(const char *a, const char *b);
}

static int print(const char *format, ...) {
    __builtin_va_list args;
    __builtin_va_start(args, format);
    int n = __stdio_common_vfprintf(0, __acrt_iob_func(1), format, nullptr, args);
    __builtin_va_end(args);
    return n;
}

static int failures;
#define CHECK(cond, name) do { if (cond) print("PASS %s\n", name); else { print("FAIL %s\n", name); ++failures; } } while (0)

static int dtor_count;
struct Guard {
    int id;
    explicit Guard(int i) : id(i) {}
    ~Guard() { dtor_count += id; }
};

struct Error {
    int code;
    explicit Error(int c) : code(c) {}
    virtual ~Error() {}
    virtual const char *name() const { return "Error"; }
};
struct DerivedError : Error {
    explicit DerivedError(int c) : Error(c) {}
    const char *name() const override { return "DerivedError"; }
};

__declspec(noinline) static void thrower(int v) {
    Guard g(1);
    if (v > 0) throw v;
    print("     (no throw this time)\n");
}
__declspec(noinline) static void middle(int v) {
    Guard g(10);
    thrower(v);
}
__declspec(noinline) static void outer(int v) {
    Guard g(100);
    middle(v);
}
__declspec(noinline) static void throw_derived(int c) { throw DerivedError(c); }

__declspec(noinline) static int rethrower() {
    try {
        throw_derived(5);
    } catch (const Error &) {
        Guard g(1000);
        throw;
    }
    return 0;
}

__declspec(noinline) static int nested() {
    int r = 0;
    try {
        try {
            throw 7;
        } catch (int v) {
            r += v;
            try {
                throw_derived(30);
            } catch (const DerivedError &e) {
                r += e.code;
            }
            throw 100LL;   // a new exception out of a catch block
        }
    } catch (long long v) {
        r += static_cast<int>(v);
    }
    return r;
}

// Callee-saved state must be that of the catching frame when the catch block runs.
__declspec(noinline) static long long regs(long long a, long long b, long long c, long long d, long long e, long long f) {
    volatile long long sink = 0;
    long long x = a * 3, y = b * 5, z = c * 7, w = d * 11, u = e * 13, v = f * 17;
    double p = static_cast<double>(a) * 1.5, q = static_cast<double>(b) * 2.5;
    try {
        outer(static_cast<int>(a));
    } catch (int k) {
        sink = k;
    }
    return x + y + z + w + u + v + static_cast<long long>(p + q) + sink;
}

static int test_main() {
    dtor_count = 0;
    int caught = 0;
    try {
        outer(42);
    } catch (int v) {
        caught = v;
    }
    CHECK(caught == 42, "throw int across three frames (__CxxFrameHandler3)");
    CHECK(dtor_count == 111, "destructors ran during unwind");

    dtor_count = 0;
    try { outer(0); } catch (...) { caught = -1; }
    CHECK(caught == 42 && dtor_count == 111, "no-throw path");

    const char *n = "";
    int code = 0;
    try { throw_derived(77); } catch (const Error &e) { n = e.name(); code = e.code; }
    CHECK(strcmp(n, "DerivedError") == 0 && code == 77, "catch derived by base reference");

    dtor_count = 0; code = 0;
    try { rethrower(); } catch (const DerivedError &e) { code = e.code; }
    CHECK(code == 5 && dtor_count == 1000, "rethrow from a catch block");

    CHECK(nested() == 7 + 30 + 100, "nested try / new exception thrown from a catch block");

    int any = 0;
    try { throw_derived(1); } catch (...) { any = 1; }
    CHECK(any == 1, "catch (...)");

    int which = 0;
    try { outer(5); } catch (const char *) { which = 1; } catch (double) { which = 2; } catch (int) { which = 3; }
    CHECK(which == 3, "handler selection by type");

    long long want = 2 * 3 + 3 * 5 + 4 * 7 + 5 * 11 + 6 * 13 + 7 * 17 + static_cast<long long>(2 * 1.5 + 3 * 2.5) + 2;
    CHECK(regs(2, 3, 4, 5, 6, 7) == want, "nonvolatile registers restored in the catching frame");

    long long sum = 0;
    for (int i = 1; i <= 2000; ++i) {
        try { outer(i); } catch (int v) { sum += v; }
    }
    CHECK(sum == 2000LL * 2001 / 2, "2000 throws in a loop");

    print("%s msvc_cxx (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}

extern "C" int mainCRTStartup() {
    int r = test_main();
    fflush(nullptr);
    exit(r);
}
