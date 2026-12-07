/* Structured exception handling from C: RaiseException, __try/__except/__finally
 * frames handled by the real __C_specific_handler (imported from vcruntime140.dll,
 * the same one the game uses), vectored handlers and the top-level filter. */
#include <windows.h>
#include <stdio.h>
#include "seh_frames.h"

static int failures;
#define CHECK(cond, name) do { if (cond) printf("PASS %s\n", name); else { printf("FAIL %s\n", name); ++failures; } } while (0)

#define CODE_A 0xE0001001u
#define CODE_B 0xE0001002u
#define CODE_C 0xE0001003u

/* ---- what the user filter / finally hooks do is chosen per test ---- */
static long (*filter_impl)(EXCEPTION_POINTERS *);
static int filter_calls, finally_calls, finally_abnormal;
static void (*finally_impl)(void);

long seh_user_filter(void *ep, void *frame) { (void)frame; ++filter_calls; return filter_impl((EXCEPTION_POINTERS *)ep); }
void seh_user_finally(unsigned char abnormal, void *frame) {
    (void)frame;
    ++finally_calls;
    finally_abnormal += abnormal;
    if (abnormal && finally_impl) finally_impl();
}

/* ---- bodies ---- */
static int after_raise;
__attribute__((noinline)) static void raise_code(void *arg) {
    RaiseException((DWORD)(ULONG_PTR)arg, 0, 0, NULL);
    ++after_raise;
}
__attribute__((noinline)) static void raise_noncontinuable(void *arg) {
    RaiseException((DWORD)(ULONG_PTR)arg, EXCEPTION_NONCONTINUABLE, 0, NULL);
    ++after_raise;
}
__attribute__((noinline)) static void raise_with_args(void *arg) {
    ULONG_PTR args[20];
    for (int i = 0; i < 20; ++i) args[i] = 0x1000 + i;
    RaiseException(CODE_A, 0, (DWORD)(ULONG_PTR)arg, args);
}
__attribute__((noinline)) static void no_raise(void *arg) { *(int *)arg = 7; }
static unsigned inner_result;
static void finally_then_raise(void *arg) { try_finally(raise_code, arg); }
static void filter_frame_raise(void *arg) { inner_result = try_except_filter(raise_code, arg); }
static void filter_frame_raise_noncontinuable(void *arg) { inner_result = try_except_filter(raise_noncontinuable, arg); }
static void handle_then_raise_b(void *arg) { inner_result = try_except_all(raise_code, arg); RaiseException(CODE_B, 0, 0, NULL); }

/* ---- filters ---- */
static EXCEPTION_RECORD seen;
static DWORD64 seen_rip;
static int seen_same_function;
static long filter_record(EXCEPTION_POINTERS *ep) {
    seen = *ep->ExceptionRecord;
    seen_rip = ep->ContextRecord->Rip;
    DWORD64 b1, b2;
    seen_same_function = RtlLookupFunctionEntry(seen_rip, &b1, NULL) == RtlLookupFunctionEntry((DWORD64)(ULONG_PTR)raise_with_args, &b2, NULL);
    return EXCEPTION_EXECUTE_HANDLER;
}
static long filter_continue_a(EXCEPTION_POINTERS *ep) {
    return ep->ExceptionRecord->ExceptionCode == CODE_A ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
}
static long filter_search(EXCEPTION_POINTERS *ep) { (void)ep; return EXCEPTION_CONTINUE_SEARCH; }
static long filter_only_b(EXCEPTION_POINTERS *ep) { return ep->ExceptionRecord->ExceptionCode == CODE_B ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH; }
static void finally_raises_c(void) { RaiseException(CODE_C, 0, 0, NULL); }

/* ---- vectored handler ---- */
static int veh_calls;
static LONG CALLBACK veh(EXCEPTION_POINTERS *ep) {
    ++veh_calls;
    return ep->ExceptionRecord->ExceptionCode == CODE_C ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
}

static LONG WINAPI top_filter(EXCEPTION_POINTERS *ep) { (void)ep; return EXCEPTION_CONTINUE_SEARCH; }

int main(void) {
    int value = 0;
    void *A = (void *)(ULONG_PTR)CODE_A, *B = (void *)(ULONG_PTR)CODE_B;

    CHECK(try_except_all(no_raise, &value) == 0 && value == 7, "__try body without exception");

    CHECK(try_except_all(raise_code, A) == CODE_A, "__except(EXECUTE_HANDLER) receives the exception code");
    CHECK(after_raise == 0, "code after the raise did not run");

    /* record contents and the context the filter sees */
    filter_impl = filter_record;
    CHECK(try_except_filter(raise_with_args, (void *)3) == CODE_A, "filter expression selects the handler");
    CHECK(seen.ExceptionCode == CODE_A && seen.ExceptionFlags == 0 && seen.ExceptionRecord == NULL, "record: code, flags, chain");
    CHECK(seen.NumberParameters == 3 && seen.ExceptionInformation[0] == 0x1000 && seen.ExceptionInformation[2] == 0x1002, "record: parameters");
    CHECK(seen.ExceptionAddress != NULL, "record: address");
    CHECK(seen_same_function, "context Rip is inside the function that raised");
    (void)try_except_filter(raise_with_args, (void *)40);
    CHECK(seen.NumberParameters == EXCEPTION_MAXIMUM_PARAMETERS && seen.ExceptionInformation[14] == 0x100E, "more than 15 parameters are clamped");

    /* continue execution from a filter */
    filter_impl = filter_continue_a; filter_calls = 0; after_raise = 0;
    CHECK(try_except_filter(raise_code, A) == 0 && after_raise == 1 && filter_calls == 1,
          "filter returns CONTINUE_EXECUTION: RaiseException returns");

    /* ... which is refused for a noncontinuable exception: STATUS_NONCONTINUABLE_EXCEPTION
       is raised instead, and the outer frame catches that */
    after_raise = 0; inner_result = 0x1234;
    CHECK(try_except_all(filter_frame_raise_noncontinuable, A) == 0xC0000025u && after_raise == 0 && inner_result == 0x1234,
          "continuing a noncontinuable exception raises STATUS_NONCONTINUABLE_EXCEPTION");

    /* filter declines: the next frame out gets it */
    filter_impl = filter_search; filter_calls = 0; inner_result = 0x1234;
    CHECK(try_except_all(filter_frame_raise, A) == CODE_A && filter_calls == 1 && inner_result == 0x1234,
          "filter returns CONTINUE_SEARCH: outer frame handles");

    /* filter chooses by code */
    filter_impl = filter_only_b; inner_result = 0x1234;
    CHECK(try_except_all(filter_frame_raise, A) == CODE_A && inner_result == 0x1234, "filter by code: not mine");
    CHECK(try_except_all(filter_frame_raise, B) == 0 && inner_result == CODE_B, "filter by code: mine");

    /* __finally */
    finally_calls = finally_abnormal = 0; value = 0;
    try_finally(no_raise, &value);
    CHECK(value == 7 && finally_calls == 1 && finally_abnormal == 0, "__finally on normal exit");
    finally_calls = finally_abnormal = 0;
    CHECK(try_except_all(finally_then_raise, A) == CODE_A && finally_calls == 1 && finally_abnormal == 1,
          "__finally runs during the unwind, AbnormalTermination() is true");

    /* handle one exception, then raise another from the same frame */
    inner_result = 0;
    CHECK(try_except_all(handle_then_raise_b, A) == CODE_B && inner_result == CODE_A, "second exception after a handled one");

    /* an exception raised by a __finally block during an unwind replaces the
       one being unwound (collided unwind), and the block is not run twice */
    finally_calls = finally_abnormal = 0; finally_impl = finally_raises_c;
    CHECK(try_except_all(finally_then_raise, A) == CODE_C, "exception raised inside __finally during unwind is caught");
    CHECK(finally_calls == 1 && finally_abnormal == 1, "the __finally block ran exactly once");
    finally_impl = NULL;

    /* vectored handlers */
    PVOID h = AddVectoredExceptionHandler(1, veh);
    CHECK(h != NULL, "AddVectoredExceptionHandler");
    after_raise = 0;
    raise_code((void *)(ULONG_PTR)CODE_C);
    CHECK(veh_calls == 1 && after_raise == 1, "vectored handler continues an exception no frame handles");
    CHECK(try_except_all(raise_code, A) == CODE_A && veh_calls == 2, "vectored handler runs before frame handlers");
    CHECK(RemoveVectoredExceptionHandler(h) != 0, "RemoveVectoredExceptionHandler");
    CHECK(try_except_all(raise_code, A) == CODE_A && veh_calls == 2, "removed vectored handler is not called");
    CHECK(RemoveVectoredExceptionHandler(h) == 0, "removing twice fails");

    /* top-level filter bookkeeping (the CRT installed its own at startup) */
    LPTOP_LEVEL_EXCEPTION_FILTER previous = SetUnhandledExceptionFilter(top_filter);
    CHECK(SetUnhandledExceptionFilter(previous) == top_filter, "SetUnhandledExceptionFilter returns the previous filter");

    printf("%s seh_c (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
