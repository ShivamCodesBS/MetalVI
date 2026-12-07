// The C face of guest exceptions on FEXCore (context.cpp): a thread's register state, the
// resume of another guest context from inside a service, a fault in translated code.
#pragma once
#include "fexbridge.h"

#ifdef __cplusplus
extern "C" {
#endif

// A guest thread's registers as exceptions see them. EFLAGS is x86's (reconstructed from
// FEXCore's compacted flags); xmm the low 128 bits of each vector register.
typedef struct {
  uint64_t gregs[16];
  uint64_t rip;
  uint32_t eflags;
  uint32_t mxcsr;
  uint16_t fcw;
  uint16_t pad[3];
  uint64_t xmm[16][2];
} fexb_state;

void fexb_state_get(void* thread, fexb_state* out);
void fexb_state_set(void* thread, const fexb_state* in);
// Inside a service: loads `in` and leaves every host frame down to the service that runs in
// the translator entry owning `in`'s stack, which then returns to the guest at `in->rip`. Does
// not return; 0 when no service is running on the thread.
int fexb_resume(void* thread, const fexb_state* in);
// The host frame address of that service (host frames below it go with the resume); 0: none.
uint64_t fexb_resume_frame(void* thread, uint64_t rsp);
// The guest RSP at which a walk out of the outermost frame of the next fexb_call (with `count`
// arguments) arrives: just above the return address the callback entry writes.
uint64_t fexb_call_return_rsp(void* thread, int count);
// A fault at host `pc` (x: x0 to x30, cpsr, v: the 32 vector registers, from the signal
// context): when it is translated code, the guest state at the faulting instruction is written
// into the thread state (read it with fexb_state_get) and 1 returned.
int fexb_fault_state(void* thread, uint64_t pc, const uint64_t* x, uint64_t cpsr, const void* v);
// After fexb_fault_state: the thread leaves the signal for the dispatcher, which goes on at
// guest `rip` with the thread state. Rewrites pc, sp, x1 and x28 of the signal context. 0: the
// faulting block's stack could not be told (nothing changed).
int fexb_fault_redirect(void* thread, uint64_t rip, uint64_t* pc, uint64_t* sp, uint64_t* x);

#ifdef __cplusplus
}

// Called by fexbridge.cpp's HandleSyscall around the service: 1 when the service resumed
// another context (rip set, the `syscall` is not to be stepped over).
int fexb_context_service(fexb_service service, void* user, uint64_t stub, uint64_t* gregs, void* xmm, void* thread);
#endif
