// An uncaught Microsoft-ABI C++ exception. There is no C runtime startup code
// in this program and so no top-level filter: the host must report the
// exception itself, name the C++ type from the ThrowInfo, and exit with its
// unhandled-exception code (89).
extern "C" {
int __stdio_common_vfprintf(unsigned long long options, void *stream, const char *format, void *locale, __builtin_va_list args);
void *__acrt_iob_func(unsigned index);
int fflush(void *stream);
[[noreturn]] void exit(int code);
}

static int print(const char *format, ...) {
    __builtin_va_list args;
    __builtin_va_start(args, format);
    int n = __stdio_common_vfprintf(0, __acrt_iob_func(1), format, nullptr, args);
    __builtin_va_end(args);
    return n;
}

namespace app {
struct Error {
    int code;
    explicit Error(int c) : code(c) {}
    virtual ~Error() {}
};
struct DerivedError : Error {
    explicit DerivedError(int c) : Error(c) {}
};
}

__declspec(noinline) static void thrower() { throw app::DerivedError(3); }

extern "C" int mainCRTStartup() {
    print("NOTE throwing app::DerivedError with no handler\n");
    fflush(nullptr);
    thrower();
    print("FAIL thrower returned\n");
    fflush(nullptr);
    exit(1);
}
