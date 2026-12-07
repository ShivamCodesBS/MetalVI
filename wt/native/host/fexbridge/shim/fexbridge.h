// The C face of FEXCore for the host: one context a process, one thread state a host thread.
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

// Indices of the guest's general registers in the array `fexb_gregs` returns (FEXCore's order).
enum { FEXB_RAX, FEXB_RCX, FEXB_RDX, FEXB_RBX, FEXB_RSP, FEXB_RBP, FEXB_RSI, FEXB_RDI, FEXB_R8, FEXB_R9, FEXB_R10, FEXB_R11, FEXB_R12, FEXB_R13, FEXB_R14, FEXB_R15 };

// The guest called the host: `stub` is the address of the stub's `syscall` instruction (the
// stub is `mov r10, rcx; syscall; ret`, so the first argument is in R10), `gregs` the guest's
// sixteen general registers, `xmm` the low 128 bits of its sixteen vector registers (16 bytes
// each). The handler leaves its result in gregs[FEXB_RAX] (or the first vector register).
typedef void (*fexb_service)(void* user, uint64_t stub, uint64_t* gregs, void* xmm, void* thread);

// Once a process. `tso`: FEXCore emulates x86's store order. `callback_return`: the address of
// two guest bytes 0F 3E, where a guest function called from the host returns to. 0 on success.
int fexb_init(int tso, fexb_service service, void* user, uint64_t callback_return);
// A guest thread state for the calling host thread; `stack_top`: the top of its guest stack.
void* fexb_thread_new(uint64_t stack_top);
// The thread state and its call-return stack are freed (on the thread that made it, when no
// guest code of it runs any more).
void fexb_thread_free(void* thread);

// MWAITX ran: `ecx` and `ebx` are its hints and timeout (ECX bit 1: EBX is a timeout in TSC
// ticks). The embedder waits a little; rip is stepped over the instruction after.
typedef void (*fexb_wait)(uint32_t ecx, uint32_t ebx);
// Guest code that cannot run: `kind` FEXB_NO_CODE (FEXCore made no code for the block at
// `rip`) or FEXB_BREAK (the block's code raises `signal` with x86 trap `trapno` at `rip`,
// `address` the faulting address where there is one). The handler's answer: 0, the process
// ends; for a FEXB_BREAK only, a guest address the thread goes on at instead (the guest state
// is whole in the thread's state while the handler runs: the embedder keeps the fault and
// names a stub that raises it as a guest exception). A FEXB_NO_CODE always ends the process.
enum { FEXB_NO_CODE = 0, FEXB_BREAK = 1 };
typedef uint64_t (*fexb_fault)(int kind, uint64_t rip, int signal, int trapno, uint64_t address);
// Before any guest code runs; either may be null (no wait: MWAITX only steps over itself;
// no fault handler: the bridge prints the address and ends the process).
void fexb_set_hooks(fexb_wait wait, fexb_fault fault);
// The host calls guest code at `rip` (Win64 convention: four register arguments, the rest on
// the guest stack) and gets RAX back.
uint64_t fexb_call(void* thread, uint64_t rip, const uint64_t* args, int count);
uint64_t* fexb_gregs(void* thread);
// The GS base (the TEB's address under Windows).
void fexb_set_gs(void* thread, uint64_t base);
// Guest code in [start, start + length) changed: translations of it are dropped.
void fexb_invalidate(void* thread, uint64_t start, uint64_t length);
// A bus error in translated code (an atomic or store-ordered access to an address that is not
// aligned for it): FEXCore repairs it. `pc` and `gprs` (x0 to x30) are the host's, from the
// signal context; on 1 the handler adds `*adjust` to the host pc and returns from the signal.
// 0: not translated code, or not such an access.
int fexb_unaligned(void* thread, uint64_t pc, uint64_t* gprs, int32_t* adjust);
// Translates the block of guest code at `rip` without running it.
void fexb_compile(void* thread, uint64_t rip);
// Messages FEXCore has logged so far (errors and warnings are printed, the first of them).
uint64_t fexb_messages(void);
// How many guest-to-host calls the context has handled.
uint64_t fexb_service_calls(void);

#ifdef __cplusplus
}
#endif
