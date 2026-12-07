/* Hardware faults as structured exceptions: access violations, breakpoint,
 * integer divide by zero, caught and continued by __try/__except frames.
 *
 * Under xhost this needs the signal handler in crash.rs to hand guest faults
 * to seh::dispatch_fault; without that hook the first fault is reported as a
 * host crash and run.sh marks this program as "needs hook". */
#include <windows.h>
#include <stdio.h>
#include "seh_frames.h"

static int failures;
#define CHECK(cond, name) do { if (cond) printf("PASS %s\n", name); else { printf("FAIL %s\n", name); ++failures; } } while (0)

static long (*filter_impl)(EXCEPTION_POINTERS *);
long seh_user_filter(void *ep, void *frame) { (void)frame; return filter_impl((EXCEPTION_POINTERS *)ep); }
static int finally_calls;
void seh_user_finally(unsigned char abnormal, void *frame) { (void)frame; finally_calls += abnormal; }

static volatile int sink;
static int good = 0x321;
static const int read_only = 5;

__attribute__((noinline)) static void read_from(void *p) { sink = *(volatile int *)p; }
__attribute__((noinline)) static void write_to(void *p) { *(volatile int *)p = 1; sink = 2; }
__attribute__((noinline)) static void breakpoint(void *p) { (void)p; __asm__ volatile("int3"); sink = 3; }
__attribute__((noinline)) static void divide(void *p) { volatile int zero = 0; sink = 100 / (zero + (int)(ULONG_PTR)p); }
static void read_under_finally(void *p) { try_finally(read_from, p); }

static EXCEPTION_RECORD seen;
static long filter_record(EXCEPTION_POINTERS *ep) { seen = *ep->ExceptionRecord; return EXCEPTION_EXECUTE_HANDLER; }
/* Fix the pointer register the faulting instruction used and run it again. */
static long filter_fix_pointer(EXCEPTION_POINTERS *ep) {
    CONTEXT *c = ep->ContextRecord;
    DWORD64 bad = ep->ExceptionRecord->ExceptionInformation[1];
    DWORD64 *regs[] = { &c->Rax, &c->Rcx, &c->Rdx, &c->Rbx, &c->Rsi, &c->Rdi, &c->R8, &c->R9, &c->R10, &c->R11 };
    int fixed = 0;
    for (unsigned i = 0; i < sizeof regs / sizeof regs[0]; ++i)
        if (*regs[i] == bad) { *regs[i] = (DWORD64)(ULONG_PTR)&good; ++fixed; }
    return fixed ? EXCEPTION_CONTINUE_EXECUTION : EXCEPTION_CONTINUE_SEARCH;
}
static DWORD64 bp_rip;
static long filter_skip_breakpoint(EXCEPTION_POINTERS *ep) {
    if (ep->ExceptionRecord->ExceptionCode != EXCEPTION_BREAKPOINT) return EXCEPTION_CONTINUE_SEARCH;
    bp_rip = ep->ContextRecord->Rip;
    ep->ContextRecord->Rip += 1; /* Rip is at the int3, as on Windows */
    return EXCEPTION_CONTINUE_EXECUTION;
}

int main(void) {
    void *bad = (void *)(ULONG_PTR)0x10;

    puts("NOTE the next line needs guest fault dispatch (crash.rs hook)");
    fflush(stdout);
    CHECK(try_except_all(read_from, bad) == EXCEPTION_ACCESS_VIOLATION, "read of a bad pointer is caught as EXCEPTION_ACCESS_VIOLATION");

    filter_impl = filter_record;
    CHECK(try_except_filter(read_from, bad) == EXCEPTION_ACCESS_VIOLATION && seen.NumberParameters == 2 &&
          seen.ExceptionInformation[0] == 0 && seen.ExceptionInformation[1] == 0x10, "read fault: flag 0 and the address");
    CHECK(seen.ExceptionFlags == 0, "hardware exceptions are continuable");
    CHECK(try_except_filter(write_to, bad) == EXCEPTION_ACCESS_VIOLATION && seen.ExceptionInformation[0] == 1 &&
          seen.ExceptionInformation[1] == 0x10, "write fault on an unmapped page: flag 1");
    CHECK(try_except_filter(write_to, (void *)&read_only) == EXCEPTION_ACCESS_VIOLATION && seen.ExceptionInformation[0] == 1 &&
          seen.ExceptionInformation[1] == (ULONG_PTR)&read_only, "write fault on read-only data: flag 1");

    filter_impl = filter_fix_pointer; sink = 0;
    CHECK(try_except_filter(read_from, bad) == 0 && sink == 0x321, "filter repairs the register and continues execution");

    filter_impl = filter_skip_breakpoint; sink = 0;
    CHECK(try_except_filter(breakpoint, NULL) == 0 && sink == 3, "breakpoint skipped by a filter");
    CHECK(try_except_all(breakpoint, NULL) == EXCEPTION_BREAKPOINT, "breakpoint caught");

    CHECK(try_except_all(divide, NULL) == EXCEPTION_INT_DIVIDE_BY_ZERO, "integer divide by zero caught");
    sink = 0; divide((void *)(ULONG_PTR)4);
    CHECK(sink == 25, "division still works afterwards");

    finally_calls = 0;
    CHECK(try_except_all(read_under_finally, bad) == EXCEPTION_ACCESS_VIOLATION && finally_calls == 1, "__finally runs when a fault unwinds through it");

    /* many faults in a row: every catch leaves the signal handler through the unwind */
    int caught = 0;
    for (int i = 0; i < 200; ++i) caught += try_except_all(read_from, bad) == EXCEPTION_ACCESS_VIOLATION;
    CHECK(caught == 200, "200 faults caught in a loop");

    printf("%s seh_fault (%d failures)\n", failures ? "FAILED" : "OK", failures);
    return failures ? 1 : 0;
}
