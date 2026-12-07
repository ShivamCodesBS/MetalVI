// A C++ exception nobody catches. Expected under xhost: the unhandled report
// (code 0x20474343, the GCC exception code), then the MinGW CRT's top-level
// filter continues it so that libstdc++ can call std::terminate, which aborts.
#include <cstdio>
#include <stdexcept>

__attribute__((noinline)) static void thrower() { throw std::runtime_error("nobody catches this"); }

int main() {
    std::puts("NOTE throwing a C++ exception with no handler");
    std::fflush(stdout);
    thrower();
    std::puts("FAIL thrower returned");
    return 1;
}
