/* A program that walks its own stack with the Rtl* unwinding primitives. */
#include <windows.h>
#include <stdio.h>
#include <string.h>

static int failures;
#define CHECK(cond, name) do { if (cond) printf("PASS %s\n", name); else { printf("FAIL %s\n", name); ++failures; } } while (0)

extern IMAGE_DOS_HEADER __ImageBase;

#define MAX_FRAMES 32
static DWORD64 pcs[MAX_FRAMES], frames[MAX_FRAMES];
static int walked;
static CONTEXT captured;
static void *ret_walk, *ret_f3, *ret_f2, *ret_f1;
static void *bt[MAX_FRAMES];
static USHORT bt_count;
static ULONG bt_hash;

/* Frame 0 is this function (at the capture point); the walk ends when the
 * caller is no longer inside an image (the host, or on Windows: Rip == 0). */
__attribute__((noinline)) static void walk(void) {
    CONTEXT ctx;
    ret_walk = __builtin_return_address(0);
    RtlCaptureContext(&ctx);
    captured = ctx;
    walked = 0;
    while (walked < MAX_FRAMES && ctx.Rip != 0) {
        DWORD64 base = 0, frame = 0;
        PVOID data = NULL;
        PVOID image = NULL;
        if (!RtlPcToFileHeader((PVOID)ctx.Rip, &image)) break;
        PRUNTIME_FUNCTION fe = RtlLookupFunctionEntry(ctx.Rip, &base, NULL);
        pcs[walked] = ctx.Rip;
        if (!fe) { /* leaf */
            frames[walked++] = ctx.Rsp;
            ctx.Rip = *(DWORD64 *)ctx.Rsp;
            ctx.Rsp += 8;
            continue;
        }
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, ctx.Rip, fe, &ctx, &data, &frame, NULL);
        frames[walked++] = frame;
    }
    bt_count = RtlCaptureStackBackTrace(0, MAX_FRAMES, bt, &bt_hash);
}

/* Different frame shapes on the way down: plain, large (stack probe + big
 * allocation), dynamic (alloca, so a frame pointer), and one with live
 * floating-point values across the call (xmm saves). */
__attribute__((noinline)) static int f3(int x) {
    ret_f3 = __builtin_return_address(0);
    walk();
    return x + 1;
}
__attribute__((noinline)) static int f2(int n) {
    ret_f2 = __builtin_return_address(0);
    volatile char *dyn = __builtin_alloca((size_t)n * 16 + 32);
    dyn[0] = 1;
    int r = f3(n);
    return r + dyn[0];
}
__attribute__((noinline)) static double f1(double a, double b, int n) {
    ret_f1 = __builtin_return_address(0);
    volatile char big[20000];
    big[0] = 2; big[19999] = 3;
    double p = a * b, q = a + b, s = a - b, t = a / b;
    int r = f2(n);
    return p + q + s + t + r + big[0] + big[19999];
}

static int in_function(DWORD64 pc, void *fn) {
    DWORD64 b1 = 0, b2 = 0;
    PRUNTIME_FUNCTION a = RtlLookupFunctionEntry(pc, &b1, NULL);
    PRUNTIME_FUNCTION b = RtlLookupFunctionEntry((DWORD64)(ULONG_PTR)fn, &b2, NULL);
    return a != NULL && a == b && b1 == b2;
}

int main(void) {
    volatile int n = 3;
    double r = f1(6.0, 3.0, n);
    CHECK(r == 18.0 + 9.0 + 3.0 + 2.0 + (3 + 1 + 1) + 2 + 3, "the functions themselves still compute correctly");

    CHECK(captured.ContextFlags == (CONTEXT_FULL | CONTEXT_SEGMENTS), "RtlCaptureContext: ContextFlags");
    CHECK(in_function(captured.Rip, walk), "RtlCaptureContext: Rip is in the caller");
    CHECK(captured.Rsp % 16 == 0 && captured.Rsp > (DWORD64)(ULONG_PTR)&failures, "RtlCaptureContext: Rsp looks like a stack pointer");
    CHECK(captured.SegCs != 0 && (captured.MxCsr & 0x1F80) == 0x1F80, "RtlCaptureContext: segment and MxCsr captured");

    CHECK(walked >= 5, "walk found at least five frames");
    CHECK(in_function(pcs[0], walk), "frame 0 is walk");
    CHECK(pcs[1] == (DWORD64)(ULONG_PTR)ret_walk && in_function(pcs[1], f3), "frame 1 is f3 at walk's return address");
    CHECK(pcs[2] == (DWORD64)(ULONG_PTR)ret_f3 && in_function(pcs[2], f2), "frame 2 is f2 (alloca frame) at f3's return address");
    CHECK(pcs[3] == (DWORD64)(ULONG_PTR)ret_f2 && in_function(pcs[3], f1), "frame 3 is f1 (20000-byte frame) at f2's return address");
    CHECK(pcs[4] == (DWORD64)(ULONG_PTR)ret_f1 && in_function(pcs[4], main), "frame 4 is main at f1's return address");
    int increasing = 1;
    for (int i = 1; i < walked && i < 5; ++i) increasing &= frames[i] > frames[i - 1];
    CHECK(increasing, "establisher frames increase towards the stack base");
    CHECK(frames[3] - frames[2] >= 20000 || frames[4] - frames[3] >= 20000, "the large frame is accounted for");

    CHECK(bt_count >= 4, "RtlCaptureStackBackTrace returned frames");
    CHECK(in_function((DWORD64)(ULONG_PTR)bt[0], walk), "back trace frame 0 is in the calling function");
    CHECK(bt[1] == ret_walk && bt[2] == ret_f3 && bt[3] == ret_f2 && bt[4] == ret_f1, "back trace matches the return addresses");
    ULONG sum = 0;
    for (int i = 0; i < bt_count; ++i) sum += (ULONG)(ULONG_PTR)bt[i];
    CHECK(sum == bt_hash, "back trace hash is the sum of the frames");
    void *two[2] = { 0, 0 };
    /* Called from main: frame 0 is in main; its caller is the CRT startup code. */
    CHECK(RtlCaptureStackBackTrace(1, 1, two, NULL) == 1 && two[0] != NULL && !in_function((DWORD64)(ULONG_PTR)two[0], main) && two[1] == NULL,
          "RtlCaptureStackBackTrace honours skip and capture counts");

    PVOID image = (PVOID)1;
    CHECK(RtlPcToFileHeader((PVOID)(ULONG_PTR)main, &image) == (PVOID)&__ImageBase && image == (PVOID)&__ImageBase, "RtlPcToFileHeader finds this image");
    image = (PVOID)1;
    CHECK(RtlPcToFileHeader((PVOID)&n, &image) == NULL && image == NULL, "RtlPcToFileHeader: a stack address is in no image");
    DWORD64 base = 0;
    CHECK(RtlLookupFunctionEntry((DWORD64)(ULONG_PTR)&n, &base, NULL) == NULL, "RtlLookupFunctionEntry: no entry for a stack address");
    PRUNTIME_FUNCTION fe = RtlLookupFunctionEntry((DWORD64)(ULONG_PTR)main, &base, NULL);
    CHECK(fe != NULL && base == (DWORD64)(ULONG_PTR)&__ImageBase && base + fe->BeginAddress <= (DWORD64)(ULONG_PTR)main &&
          (DWORD64)(ULONG_PTR)main < base + fe->EndAddress, "RtlLookupFunctionEntry: entry covers main");

    printf("%s unwind_walk (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
