// An exception thrown from a callback that a host-implemented function
// (qsort, from the UCRT) is calling: guest -> host -> guest.
//
// On Windows the exception propagates through qsort to the catch below. Under
// xhost the search stops at the host frame (host frames have no Windows unwind
// data and are never interpreted), the exception is reported as unhandled and
// the process ends. That is the documented limitation; run.sh accepts either
// outcome and says which one it saw.
#include <cstdio>
#include <cstdlib>

static int failures;
#define CHECK(cond, name) do { if (cond) std::printf("PASS %s\n", name); else { std::printf("FAIL %s\n", name); ++failures; } } while (0)

static int caught_inside;
static bool escape;

static int compare(const void *a, const void *b) {
    int x = *static_cast<const int *>(a), y = *static_cast<const int *>(b);
    // Thrown and caught inside the callback: never reaches the host frame.
    try {
        if (x == y) throw x;
    } catch (int) {
        ++caught_inside;
    }
    if (escape && (x == 3 || y == 3)) throw 99;
    return (x > y) - (x < y);
}

int main() {
    int v[] = { 5, 3, 9, 3, 1, 7, 3, 2 };
    std::qsort(v, 8, sizeof v[0], compare);
    bool sorted = true;
    for (int i = 1; i < 8; ++i) sorted &= v[i - 1] <= v[i];
    CHECK(sorted, "qsort with a guest comparator");
    CHECK(caught_inside > 0, "exception thrown and caught inside the callback");

    std::puts("NOTE the next throw has to cross a host frame (qsort)");
    std::fflush(stdout);
    escape = true;
    int got = 0;
    try {
        std::qsort(v, 8, sizeof v[0], compare);
    } catch (int e) {
        got = e;
    }
    CHECK(got == 99, "exception propagated through qsort");
    std::printf("%s cxx_callback (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
