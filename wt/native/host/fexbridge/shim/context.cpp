// Guest exceptions on FEXCore: a thread's whole register state read and written, a service
// that leaves for another guest context, and a fault in translated code turned back into the
// guest state at its instruction.
//
// Resuming. A host service runs inside FEXCore's dispatcher (the guest's `syscall` ->
// HandleSyscall -> the host), and a service can call the guest again (a nested callback entry
// of the JIT, with its own host frames), which can call another service, and so on. To resume a
// guest context (an exception continued, an unwind that reached its target) the host frames of
// every entry deeper than the one that owns the context's frames must go, and the service that
// runs inside that entry must return to its dispatcher with the new state, which then goes on
// at the new rip. So every service call is an "activation" here (fexb_context_service, called
// by HandleSyscall): a jump buffer and the guest's RSP at the call. A guest context belongs to
// the outermost activation whose RSP is at or below the context's (the frames of entry k lie
// between the call that made entry k+1 and the top of entry k). fexb_resume loads the state
// and jumps there; that activation's HandleSyscall then returns without stepping rip.
//
// The jump restores the host's callee-saved registers as they were at that service's call,
// which holds the dispatcher's state register, its call-return stack pointer and its stack.
// The nested callback entries left behind each counted themselves in SignalHandlerRefCounter;
// the count is restored too.
//
// shortcut: the host frames between are abandoned without running destructors (a longjmp), as
// the x86-64 build's context restore does: no host lock may be held across a guest call that an
// exception can leave.
#include "context.h"

#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>

#include <csetjmp>
#include <cstring>

using namespace FEXCore;

// (fexbridge.cpp.)
FEXCore::Context::Context* fexb_context_ctx();
const FEXCore::SignalDelegatorConfig* fexb_context_config();

namespace {

struct Activation {
  jmp_buf Buffer;
  uint64_t Rsp;
  uint32_t RefCounter;
  uint64_t HostFrame;
};

constexpr int MaxActivations = 128;
thread_local Activation Activations[MaxActivations];
thread_local int Depth;

Core::InternalThreadState* ThreadOf(void* thread) {
  return static_cast<Core::InternalThreadState*>(thread);
}

// The activation a guest context with this RSP is resumed in: the outermost whose service was
// called at or below it; the innermost when the context lies below every one of them.
int ActivationFor(uint64_t Rsp) {
  for (int i = 0; i < Depth; i++) {
    if (Rsp >= Activations[i].Rsp) {
      return i;
    }
  }
  return Depth - 1;
}

} // namespace

// Called by HandleSyscall around the service. 1: the service resumed another context (rip is
// set; the caller must not step over the `syscall`).
int fexb_context_service(fexb_service Service, void* User, uint64_t Stub, uint64_t* Gregs, void* Xmm, void* Thread) {
  if (Depth >= MaxActivations) {
    // (Too deep to be resumed into: such a service cannot be the target of an exception.)
    Service(User, Stub, Gregs, Xmm, Thread);
    return 0;
  }
  volatile int Me = Depth;
  auto& A = Activations[Me];
  A.Rsp = Gregs[FEXB_RSP];
  A.RefCounter = ThreadOf(Thread)->CurrentFrame->SignalHandlerRefCounter;
  A.HostFrame = reinterpret_cast<uint64_t>(__builtin_frame_address(0));
  Depth = Me + 1;
  if (_setjmp(A.Buffer) != 0) {
    Depth = Me;
    return 1;
  }
  Service(User, Stub, Gregs, Xmm, Thread);
  Depth = Me;
  return 0;
}

extern "C" void fexb_state_get(void* thread, fexb_state* Out) {
  auto* Thread = ThreadOf(thread);
  auto& S = Thread->CurrentFrame->State;
  memcpy(Out->gregs, S.gregs, sizeof Out->gregs);
  Out->rip = S.rip;
  Out->eflags = fexb_context_ctx()->ReconstructCompactedEFLAGS(Thread, false, nullptr, 0);
  Out->mxcsr = S.mxcsr;
  Out->fcw = S.FCW;
  memset(Out->pad, 0, sizeof Out->pad);
  fexb_context_ctx()->ReconstructXMMRegisters(Thread, reinterpret_cast<__uint128_t*>(Out->xmm), nullptr);
}

extern "C" void fexb_state_set(void* thread, const fexb_state* In) {
  auto* Thread = ThreadOf(thread);
  auto& S = Thread->CurrentFrame->State;
  memcpy(S.gregs, In->gregs, sizeof In->gregs);
  S.rip = In->rip;
  // (Bit 1 and IF are always set in FEXCore's flags.)
  fexb_context_ctx()->SetFlagsFromCompactedEFLAGS(Thread, In->eflags | 0x202);
  // shortcut: MXCSR is written to the state only; a rounding mode that differs from the one in
  // force is not loaded into the host's FPCR until the guest next writes MXCSR.
  S.mxcsr = In->mxcsr;
  S.FCW = In->fcw;
  fexb_context_ctx()->SetXMMRegistersFromState(Thread, reinterpret_cast<const __uint128_t*>(In->xmm), nullptr);
}

extern "C" uint64_t fexb_resume_frame(void* thread, uint64_t rsp) {
  (void)thread;
  return Depth == 0 ? 0 : Activations[ActivationFor(rsp)].HostFrame;
}

extern "C" int fexb_resume(void* thread, const fexb_state* In) {
  if (Depth == 0) {
    return 0;
  }
  const int i = ActivationFor(In->gregs[FEXB_RSP]);
  fexb_state_set(thread, In);
  ThreadOf(thread)->CurrentFrame->SignalHandlerRefCounter = Activations[i].RefCounter;
  _longjmp(Activations[i].Buffer, 1);
}

extern "C" uint64_t fexb_call_return_rsp(void* thread, int count) {
  // (The same arithmetic as fexb_call's, which must stay in step with it: the stack as the
  // guest has it now, home space and a red zone, the arguments past the fourth, 16-byte
  // alignment, then FEXCore's callback entry takes 16 bytes and writes the return address
  // at the new top.)
  const uint64_t Before = ThreadOf(thread)->CurrentFrame->State.gregs[X86State::REG_RSP];
  const uint64_t Extra = count > 4 ? static_cast<uint64_t>(count - 4) : 0;
  const uint64_t Top = ((Before - 0x80 - 0x20 - Extra * 8) & ~0xFull) - 8;
  return Top - 16 + 8;
}

namespace {
// How far below the dispatcher's own stack pointer the JIT block of the faulting code keeps
// its spill slots: decoded from the block's entry (Arm64JITCore::EmitEntryPoint: `adr x0,
// header; str x0, [x28, #InlineJITBlockHeader]`, the optional trap-flag check, which branches
// to its end with a `cbz`, then `sub sp, sp, #size` when the block spills). -1: not that shape.
int64_t SpillBytes(const uint32_t* Code) {
  if ((Code[0] & 0x9F00001F) != 0x10000000) { // adr x0
    return -1;
  }
  const uint32_t* P = Code + 2;
  if ((P[0] & 0xFFC00000) == 0x39400000 && (P[1] & 0x7F000000) == 0x34000000) { // ldrb; cbz
    int64_t Offset = static_cast<int32_t>((P[1] >> 5) & 0x7FFFF) << 13 >> 11;
    P = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(P + 1) + Offset);
  }
  if ((P[0] & 0xFF8003FF) == 0xD10003FF) { // sub sp, sp, #imm{, lsl 12}
    const int64_t Imm = (P[0] >> 10) & 0xFFF;
    return (P[0] & (1u << 22)) ? Imm << 12 : Imm;
  }
  // (A spill area too large for an immediate is a constant in x0 then `sub sp, sp, x0`: not
  // decoded, refused.)
  if ((P[0] & 0xFF80001F) == 0xD2800000) {
    return -1;
  }
  return 0;
}
} // namespace

extern "C" int fexb_fault_state(void* thread, uint64_t pc, const uint64_t* x, uint64_t cpsr, const void* v) {
  auto* Thread = ThreadOf(thread);
  auto* CTX = fexb_context_ctx();
  if (!CTX || !Thread || !CTX->IsAddressInCodeBuffer(Thread, pc)) {
    return 0;
  }
  auto& S = Thread->CurrentFrame->State;
  const uint64_t Block = S.InlineJITBlockHeader;
  if (Block == 0 || pc < Block) {
    return 0;
  }
  // (The ARM64EC frontend's ReconstructThreadState: rip from the block's table of host pcs,
  // the guest registers FEXCore keeps in host registers, the flags out of NZCV and the PF/AF
  // registers.)
  const auto* Config = fexb_context_config();
  S.rip = CTX->RestoreRIPFromHostPC(Thread, pc);
  for (size_t i = 0; i < Config->SRAGPRCount; i++) {
    S.gregs[i] = x[Config->SRAGPRMapping[i]];
  }
  for (size_t i = 0; i < Config->SRAFPRCount; i++) {
    memcpy(S.xmm.sse.data[i], static_cast<const uint8_t*>(v) + 16 * Config->SRAFPRMapping[i], 16);
  }
  const uint32_t EFlags = CTX->ReconstructCompactedEFLAGS(Thread, true, x, cpsr);
  CTX->SetFlagsFromCompactedEFLAGS(Thread, EFlags);
  return 1;
}

extern "C" int fexb_fault_redirect(void* thread, uint64_t rip, uint64_t* pc, uint64_t* sp, uint64_t* x) {
  auto* Thread = ThreadOf(thread);
  const uint64_t Block = Thread->CurrentFrame->State.InlineJITBlockHeader;
  const int64_t Spill = SpillBytes(reinterpret_cast<const uint32_t*>(Block + sizeof(uint32_t)));
  if (Spill < 0) {
    return 0;
  }
  Thread->CurrentFrame->State.rip = rip;
  // (Back to the dispatcher's loop with the block's spill slots given back, the guest
  // registers loaded again from the state; x1 zero: no single-instruction block first.)
  *sp += static_cast<uint64_t>(Spill);
  *pc = fexb_context_config()->AbsoluteLoopTopAddressFillSRA;
  x[1] = 0;
  x[28] = reinterpret_cast<uint64_t>(Thread->CurrentFrame);
  return 1;
}
