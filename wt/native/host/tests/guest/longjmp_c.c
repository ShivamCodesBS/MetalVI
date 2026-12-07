/* setjmp / longjmp as the Visual C++ runtime implements them on x64:
 * __intrinsic_setjmp records the caller's frame, and longjmp unwinds to it with
 * RtlUnwindEx and a STATUS_LONGJUMP record, running __finally blocks on the way.
 * Both come from vcruntime140.dll, like the game's. */
#include <windows.h>
#include <stdio.h>
#include "seh_frames.h"

static int failures;
#define CHECK(cond, name) do { if (cond) printf("PASS %s\n", name); else { printf("FAIL %s\n", name); ++failures; } } while (0)

typedef struct { unsigned long long part[2]; } __attribute__((aligned(16))) vc_jmp_slot;
typedef vc_jmp_slot vc_jmp_buf[16];
int __intrinsic_setjmp(vc_jmp_buf env, void *frame) __attribute__((returns_twice));
void vc_longjmp(vc_jmp_buf env, int value) __asm__("longjmp") __attribute__((noreturn));
#define vc_setjmp(env) __intrinsic_setjmp((env), __builtin_frame_address(0))

static vc_jmp_buf env;
static int finally_calls, finally_abnormal;
long seh_user_filter(void *ep, void *frame) { (void)ep; (void)frame; return EXCEPTION_CONTINUE_SEARCH; }
void seh_user_finally(unsigned char abnormal, void *frame) { (void)frame; ++finally_calls; finally_abnormal += abnormal; }

__attribute__((noinline)) static void deep(int n, int value) {
    volatile char pad[48];
    pad[0] = (char)n;
    if (n == 0) vc_longjmp(env, value);
    deep(n - 1, value);
    pad[1] = 0;
}
static void deep_body(void *arg) { deep(3, (int)(ULONG_PTR)arg); }

int main(void) {
    volatile int stage = 0;
    volatile long long keep = 0x1122334455667788LL;
    double d = 1.5;

    int r = vc_setjmp(env);
    if (r == 0) {
        stage = 1;
        deep(5, 42);
        puts("FAIL deep returned");
        return 1;
    }
    CHECK(r == 42 && stage == 1, "longjmp returns the value at setjmp");
    CHECK(keep == 0x1122334455667788LL && d * 2 == 3.0, "locals of the setjmp frame are intact");

    volatile int sum = 0, i = 0;
    for (i = 0; i < 300; i = i + 1) {
        r = vc_setjmp(env);
        if (r == 0) deep(i % 7, i + 1);
        sum = sum + r;
    }
    CHECK(sum == 300 * 301 / 2, "300 longjmps in a loop");

    r = vc_setjmp(env);
    if (r == 0) deep(2, 0);
    CHECK(r == 1, "longjmp(env, 0) makes setjmp return 1");

    finally_calls = finally_abnormal = 0;
    r = vc_setjmp(env);
    if (r == 0) {
        try_finally(deep_body, (void *)7);
        puts("FAIL try_finally returned");
    }
    CHECK(r == 7 && finally_calls == 1 && finally_abnormal == 1, "longjmp runs __finally blocks it unwinds through");

    printf("%s longjmp_c (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
