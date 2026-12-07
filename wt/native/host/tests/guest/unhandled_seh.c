/* An exception nobody handles. Expected under xhost: the diagnostic
 * "UNHANDLED guest exception 0xe0000bad", the top-level filter is consulted
 * (the MinGW CRT installs one that declines unknown codes), and the process
 * exits with the host's unhandled-exception code (89). */
#include <windows.h>
#include <stdio.h>

__attribute__((noinline)) static void level2(void) {
    ULONG_PTR args[2] = { 0x1111, 0x2222 };
    RaiseException(0xE0000BADu, EXCEPTION_NONCONTINUABLE, 2, args);
    puts("FAIL execution continued after an unhandled noncontinuable exception");
}
__attribute__((noinline)) static void level1(void) { level2(); puts("FAIL level2 returned"); }

int main(void) {
    puts("NOTE raising an exception with no handler");
    fflush(stdout);
    level1();
    puts("FAIL level1 returned");
    return 1;
}
