// FEXCore driven the way the host's CPU seam needs it (after the spike's fex_harness.cpp):
//   host -> guest: Context::HandleCallback(thread, rip); the guest returns to the two bytes
//     0F 3E that FEXCore pushes as the return address, and control comes back here;
//   guest -> host: a stub `mov r10, rcx; syscall; ret`; SyscallHandler::HandleSyscall(frame).
#include "fexbridge.h"
#include "context.h"

#include <FEXCore/Config/Config.h>
#include <FEXCore/Core/Context.h>
#include <FEXCore/Core/CoreState.h>
#include <FEXCore/Core/HostFeatures.h>
#include <FEXCore/Core/SignalDelegator.h>
#include <FEXCore/Core/X86Enums.h>
#include <FEXCore/Debug/InternalThreadState.h>
#include <FEXCore/HLE/SyscallHandler.h>
#include <FEXCore/Utils/Allocator.h>
#include <FEXCore/Utils/LogManager.h>
#include <FEXCore/Utils/AllocatorHooks.h>
#include <FEXCore/Utils/ArchHelpers/Arm64.h>

#include <atomic>
#include <cstdio>
#include <cstring>
#include <sys/mman.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <sys/sysctl.h>
#include <unistd.h>

using namespace FEXCore;

namespace {

bool SysctlFlag(const char* Name) {
  int v = 0;
  size_t l = sizeof v;
  return sysctlbyname(Name, &v, &l, nullptr, 0) == 0 && v != 0;
}

HostFeatures MakeHostFeatures() {
  HostFeatures F {};
  F.DCacheLineLog2 = 4;
  F.SupportsCacheMaintenanceOps = false;
  F.SupportsAES = SysctlFlag("hw.optional.arm.FEAT_AES");
  F.SupportsAES256 = false;
  F.SupportsCRC = SysctlFlag("hw.optional.armv8_crc32");
  F.SupportsAtomics = SysctlFlag("hw.optional.arm.FEAT_LSE");
  F.SupportsRCPC = SysctlFlag("hw.optional.arm.FEAT_LRCPC");
  F.SupportsTSOImm9 = SysctlFlag("hw.optional.arm.FEAT_LRCPC2");
  F.SupportsSHA = SysctlFlag("hw.optional.arm.FEAT_SHA256");
  F.SupportsPMULL_128Bit = SysctlFlag("hw.optional.arm.FEAT_PMULL");
  F.SupportsCSSC = SysctlFlag("hw.optional.arm.FEAT_CSSC");
  F.SupportsFCMA = SysctlFlag("hw.optional.arm.FEAT_FCMA");
  F.SupportsFlagM = SysctlFlag("hw.optional.arm.FEAT_FlagM");
  F.SupportsFlagM2 = SysctlFlag("hw.optional.arm.FEAT_FlagM2");
  F.SupportsRPRES = SysctlFlag("hw.optional.arm.FEAT_RPRES");
  F.SupportsFRINTTS = SysctlFlag("hw.optional.arm.FEAT_FRINTTS");
  F.SupportsI8MM = SysctlFlag("hw.optional.arm.FEAT_I8MM");
  F.SupportsDotProd = SysctlFlag("hw.optional.arm.FEAT_DotProd");
  F.SupportsAFP = SysctlFlag("hw.optional.arm.FEAT_AFP");
  F.SupportsBF16 = SysctlFlag("hw.optional.arm.FEAT_BF16");
  F.SupportsECV = SysctlFlag("hw.optional.arm.FEAT_ECV");
  F.SupportsWFXT = SysctlFlag("hw.optional.arm.FEAT_WFxT");
  F.SupportsPreserveAllABI = FEX_HAS_PRESERVE_ALL_ATTR;
  // x86's CLZERO (a 64-byte line zeroed) is `dc zva` where that zeroes 64 bytes and is
  // allowed (DCZID_EL0: the low four bits the log2 of the block's words, bit 4 "prohibited").
  // Without it FEXCore makes no code for a block that holds one, and the title's large-object
  // clears are loops of it.
  uint64_t Dczid = 0;
  __asm__("mrs %0, dczid_el0" : "=r"(Dczid));
  F.SupportsCLZERO = (Dczid & 0x1f) == 4;
  // AVX and AVX2 are lowered to pairs of 128-bit NEON operations (no 256-bit SVE on Apple).
  F.SupportsAVXInst = true;
  // EXTRQ and INSERTQ are translated whatever this says; it is CPUID's SSE4a bit (an AMD
  // console title: the x86-64 host's Rosetta does not report it either, and the title runs).
  F.SupportsSSE4a = true;
  F.ProcessFeatures.HostType = HostFeatures::HostTypeEnum::Linux;
  F.ProcessFeatures.Is64BitMode = 1;
  // CPUID's core counts come from this list's length: default sixteen (`teb::LOGICAL_PROCESSORS`),
  // or clamped to an even count in 2..=16 when `XH_GUEST_CORES` is set.
  size_t GuestCores = 16;
  if (const char* Env = getenv("XH_GUEST_CORES")) {
    char* End = nullptr;
    long Parsed = strtol(Env, &End, 10);
    if (End != Env && Parsed > 0) {
      if (Parsed < 2) Parsed = 2;
      if (Parsed > 16) Parsed = 16;
      GuestCores = static_cast<size_t>((Parsed + 1) & ~1L);
    }
  }
  F.CPUMIDRs.assign(GuestCores, 0x611f0000);
  return F;
}

fexb_service Service;
fexb_wait Wait;
fexb_fault Fault;
void* ServiceUser;
uint64_t CallbackReturn;
std::atomic<uint64_t> ServiceCalls;
fextl::unique_ptr<Context::Context> CTX;
Core::CPUState::gdt_segment Segments[32] {};

class Delegator final : public SignalDelegator {
public:
  uintptr_t GetThunkCallbackRET() const override {
    return CallbackReturn;
  }
};

class Services final : public HLE::SyscallHandler, public Allocator::FEXAllocOperators {
public:
  void HandleSyscall(Core::CpuStateFrame* Frame) override {
    auto& S = Frame->State;
    static thread_local uint32_t LocalServiceCalls = 0;
    if ((++LocalServiceCalls & 0xfff) == 0) {
      ServiceCalls.fetch_add(0x1000, std::memory_order_relaxed);
    }
    // FEXCore leaves rip on the `syscall`; the handler steps over its two bytes. It does so
    // after the service: a service that calls back into the guest leaves rip at the callback's
    // return, and resuming there would end the outer call too.
    const uint64_t Stub = S.rip;
    // MWAITX comes here too (the local FEX patch 0003): rip is on its three bytes.
    const auto* Code = reinterpret_cast<const uint8_t*>(Stub);
    if (Code[0] == 0x0f && Code[1] == 0x01 && Code[2] == 0xfb) {
      if (Wait) {
        Wait(static_cast<uint32_t>(S.gregs[X86State::REG_RCX]), static_cast<uint32_t>(S.gregs[X86State::REG_RBX]));
      } else {
        __asm__ volatile("yield");
      }
      S.rip = Stub + 3;
      return;
    }
    // (A service that resumed another guest context, an exception's, has set rip: context.cpp.)
    if (fexb_context_service(Service, ServiceUser, Stub, S.gregs, &S.xmm, Frame->Thread)) {
      return;
    }
    S.rip = Stub + 2;
  }
  HLE::ExecutableRangeInfo QueryGuestExecutableRange(Core::InternalThreadState*, uint64_t) override {
    // shortcut: everything executable, nothing self-modifying (the host tells of writes to
    // code with fexb_invalidate).
    return {0, ~0ull, false};
  }
  std::optional<ExecutableFileSectionInfo> LookupExecutableFileSection(Core::InternalThreadState*, uint64_t) override {
    return std::nullopt;
  }
};

Delegator SignalDelegation;

std::atomic<uint64_t> Messages;

void MsgHandler(LogMan::DebugLevels Level, const char* Message) {
  // (The guard page of a MAP_JIT code buffer cannot be protected on macOS: known, harmless.)
  if (strstr(Message, "Failed to mprotect last page")) {
    return;
  }
  // (The local patches' own lines, "xenora: ...", are rare and always printed.)
  if (strncmp(Message, "xenora:", 7) == 0 || Messages.fetch_add(1, std::memory_order_relaxed) < 60) {
    fprintf(stderr, "[FEX %u] %s\n", static_cast<unsigned>(Level), Message);
  }
}
void AssertHandler(const char* Message) {
  fprintf(stderr, "[FEX ASSERT] %s\n", Message);
}

// What the embedder's handler answered (0 when there is none, after the bridge's own line).
uint64_t Untranslatable(int Kind, uint64_t Rip, int Signal, int TrapNo, uint64_t Address) {
  if (Fault) {
    return Fault(Kind, Rip, Signal, TrapNo, Address);
  }
  fprintf(stderr, "[fexbridge] guest code at %#llx cannot run (%s, signal %d, trap %d, address %#llx)\n", (unsigned long long)Rip,
          Kind == FEXB_NO_CODE ? "no code for its block" : "its block raises a fault", Signal, TrapNo, (unsigned long long)Address);
  return 0;
}

void NoCode(Core::InternalThreadState*, uint64_t GuestRIP) {
  Untranslatable(FEXB_NO_CODE, GuestRIP, 0, 0, 0);
  fflush(stderr);
  _exit(91);
}

} // namespace

// Pointers.SynchronousExceptionHandler: where translated code that raises an x86 fault (an
// int3, an invalid or unimplemented instruction, a #GP, a #PF on execution) goes: the block
// has given its stack back (the JIT's Break), the dispatcher has spilled the guest registers
// into the state and jumps here (no return address: `fexb_synchronous_fault` below). FEXCore's
// Linux frontend turns it into a guest signal. Here the embedder's handler either names a
// guest address to go on at (its stub that raises the fault as a guest exception, as Windows
// would: the title's own handlers see its failed assertions), and the answer is the
// dispatcher's loop top, which loads the guest registers from the state again and goes on at
// the state's rip; or the process ends.
const FEXCore::SignalDelegatorConfig* fexb_context_config();
extern "C" uint64_t fexb_synchronous_fault_c(Core::CpuStateFrame* Frame) {
  const auto& D = Frame->SynchronousFaultData;
  const uint64_t Next = Untranslatable(FEXB_BREAK, Frame->State.rip, D.Signal, D.TrapNo, D.FaultAddress);
  if (Next == 0) {
    fflush(stderr);
    _exit(91);
  }
  Frame->State.rip = Next;
  return fexb_context_config()->AbsoluteLoopTopAddressFillSRA;
}

// (x1: the state frame, also in the dispatcher's state register x28, which the C function
// preserves as it does sp. The loop top is entered as fexb_fault_redirect enters it: x1 zero,
// no single-instruction block first.)
extern "C" void fexb_synchronous_fault();
__asm__(R"(
  .text
  .balign 4
  .globl _fexb_synchronous_fault
_fexb_synchronous_fault:
  mov x0, x1
  bl _fexb_synchronous_fault_c
  mov x1, #0
  br x0
)");


extern "C" int fexb_init(int tso, fexb_service service, void* user, uint64_t callback_return) {
  if (CTX) {
    return 2;
  }
  Service = service;
  ServiceUser = user;
  CallbackReturn = callback_return;
  LogMan::Throw::InstallHandler(AssertHandler);
  LogMan::Msg::InstallHandler(MsgHandler);
  Config::Initialize();
  Config::ReloadMetaLayer(); // defaults; explicit settings come after it
  Config::Set(Config::CONFIG_IS64BIT_MODE, "1");
  Config::Set(Config::CONFIG_TSOENABLED, tso ? "1" : "0");
  Config::Set(Config::CONFIG_MULTIBLOCK, "1");
  Config::Set(Config::CONFIG_SMCCHECKS, "0");
  Config::Set(Config::CONFIG_MONOHACKS, "0");
  Config::Set(Config::CONFIG_X87REDUCEDPRECISION, "1");
  // (xenora) A LOCK-prefixed instruction whose operand lies across a 16-byte boundary cannot
  // be one arm64 atomic: it faults and FEXCore emulates it with a compare-and-swap for each
  // half (`fexb_unaligned`), which another thread's emulated instruction on the same operand
  // can come between: an update is lost (`lock xadd`, `lock add/or/and/inc/dec`; a guest's own
  // `lock cmpxchg` loop sees the failure and tries again). With this on, the emulations take
  // one process-wide lock, so they are atomic to one another, which is what x86 gives the
  // title. (xhost's test `the_titles_interlocked_forms_are_atomic_under_translation`.)
  Config::Set(Config::CONFIG_STRICTINPROCESSSPLITLOCKS, "1");
  if (const char* L2 = getenv("XH_FEX_L2_CACHE"); L2 && strcmp(L2, "1") == 0) {
    Config::Set(Config::CONFIG_DISABLEL2CACHE, "0");
    fprintf(stderr, "[fexbridge] XH_FEX_L2_CACHE=1: shared L2 JIT block cache enabled\n");
  }
  if (const char* Relaxed = getenv("XH_FEX_RELAXED_TSO"); Relaxed && strcmp(Relaxed, "1") == 0) {
    Config::Set(Config::CONFIG_VECTORTSOENABLED, "0");
    Config::Set(Config::CONFIG_MEMCPYSETTSOENABLED, "0");
    Config::Set(Config::CONFIG_HALFBARRIERTSOENABLED, "1");
    fprintf(stderr, "[fexbridge] XH_FEX_RELAXED_TSO=1: vector/memcpy TSO off, half-barrier TSO on\n");
  }
  auto Features = MakeHostFeatures();
  CTX = Context::Context::CreateNewContext(Features);
  CTX->SetSignalDelegator(&SignalDelegation);
  CTX->SetSyscallHandler(new Services);
  Context::XenoraNoCodeHook = NoCode;
  if (!CTX->InitCore()) {
    CTX.reset();
    return 1;
  }
  auto& GDT = Segments[Core::CPUState::DEFAULT_USER_CS];
  Core::CPUState::SetGDTBase(&GDT, 0);
  Core::CPUState::SetGDTLimit(&GDT, 0xF'FFFFU);
  GDT.L = 1;
  GDT.D = 0;
  return 0;
}

extern "C" void* fexb_thread_new(uint64_t stack_top) {
  auto* Thread = CTX->CreateThread();
  auto* Frame = Thread->CurrentFrame;
  auto& GDT = Segments[Core::CPUState::DEFAULT_USER_CS];
  Frame->State.segment_arrays[Core::CPUState::SEGMENT_ARRAY_INDEX_GDT] = &Segments[0];
  Frame->State.segment_arrays[Core::CPUState::SEGMENT_ARRAY_INDEX_LDT] = &Segments[0];
  Frame->State.cs_idx = Core::CPUState::DEFAULT_USER_CS << 3;
  Frame->State.cs_cached = Core::CPUState::CalculateGDTBase(GDT);
  Frame->State.gregs[X86State::REG_RSP] = stack_top & ~0xFull;
  Frame->Pointers.ThunkCallbackRet = CallbackReturn;
  Frame->Pointers.SynchronousExceptionHandler = reinterpret_cast<uint64_t>(&fexb_synchronous_fault);
  // The call-return prediction stack (the embedder owns this allocation).
  const size_t Guard = 16384, CRS = Core::InternalThreadState::CALLRET_STACK_SIZE;
  auto* Alloc = static_cast<uint8_t*>(mmap(nullptr, CRS + 2 * Guard, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0));
  if (Alloc == MAP_FAILED) {
    return nullptr;
  }
  mprotect(Alloc + Guard, CRS, PROT_READ | PROT_WRITE);
  Thread->CallRetStackBase = Alloc + Guard;
  Frame->State.callret_sp = reinterpret_cast<uint64_t>(Alloc) + Guard + CRS / 4;
  return Thread;
}

extern "C" void fexb_set_hooks(fexb_wait wait, fexb_fault fault) {
  Wait = wait;
  Fault = fault;
}

extern "C" void fexb_thread_free(void* thread) {
  auto* Thread = static_cast<Core::InternalThreadState*>(thread);
  const size_t Guard = 16384, CRS = Core::InternalThreadState::CALLRET_STACK_SIZE;
  munmap(static_cast<uint8_t*>(Thread->CallRetStackBase) - Guard, CRS + 2 * Guard);
  Thread->CallRetStackBase = nullptr;
  CTX->DestroyThread(Thread);
}

extern "C" uint64_t fexb_call(void* thread, uint64_t rip, const uint64_t* args, int count) {
  auto* Thread = static_cast<Core::InternalThreadState*>(thread);
  auto& S = Thread->CurrentFrame->State;
  static const unsigned Registers[4] = {X86State::REG_RCX, X86State::REG_RDX, X86State::REG_R8, X86State::REG_R9};
  for (int i = 0; i < count && i < 4; i++) {
    S.gregs[Registers[i]] = args[i];
  }
  // Win64: 32 bytes of home space above the return address, then the fifth argument on;
  // the stack is 16-byte aligned before the call. A nested call (the guest called the host,
  // which calls the guest again) builds below the stack as the guest left it.
  const uint64_t Before = S.gregs[X86State::REG_RSP];
  const uint64_t Extra = count > 4 ? static_cast<uint64_t>(count - 4) : 0;
  // FEXCore's callback entry takes 16 bytes off RSP and puts the return address at the new
  // top (Dispatcher.cpp, the JIT callback): the guest must enter with RSP = 8 mod 16, so the
  // value handed over is 8 mod 16 too, and the fifth argument lies 0x28 above the entry RSP.
  uint64_t Top = ((Before - 0x80 - 0x20 - Extra * 8) & ~0xFull) - 8;
  for (uint64_t i = 0; i < Extra; i++) {
    memcpy(reinterpret_cast<void*>(Top - 16 + 0x28 + i * 8), &args[4 + i], 8);
  }
  S.gregs[X86State::REG_RSP] = Top;
  CTX->HandleCallback(Thread, rip);
  S.gregs[X86State::REG_RSP] = Before;
  return S.gregs[X86State::REG_RAX];
}

extern "C" uint64_t* fexb_gregs(void* thread) {
  return static_cast<Core::InternalThreadState*>(thread)->CurrentFrame->State.gregs;
}

extern "C" void fexb_set_gs(void* thread, uint64_t base) {
  static_cast<Core::InternalThreadState*>(thread)->CurrentFrame->State.gs_cached = base;
}

extern "C" void fexb_invalidate(void* thread, uint64_t start, uint64_t length) {
  CTX->InvalidateCodeBuffersCodeRange(start, length);
  CTX->InvalidateThreadCachedCodeRange(static_cast<Core::InternalThreadState*>(thread), start, length);
}

// (xenora) Whether `pc` lies in anonymous executable memory: FEXCore's code buffers are
// the only such memory in this process (images are file-backed). FEXCore's own test asks
// only the thread's current code buffer (and its signal-handler ones), but a thread still on
// an older buffer runs blocks other threads compiled into the newest one (shared code
// buffers): their unaligned atomics were taken for faults outside translated code (runs wa4,
// wv2: signal 10, the end of the run). Signal-safe: one kernel call.
extern "C" int fexb_is_jit(uint64_t pc) {
  mach_vm_address_t Address = pc;
  mach_vm_size_t Size = 0;
  vm_region_extended_info_data_t Info {};
  mach_msg_type_number_t Count = VM_REGION_EXTENDED_INFO_COUNT;
  mach_port_t Object = MACH_PORT_NULL;
  if (mach_vm_region(mach_task_self(), &Address, &Size, VM_REGION_EXTENDED_INFO, reinterpret_cast<vm_region_info_t>(&Info), &Count, &Object) != KERN_SUCCESS) {
    return 0;
  }
  return Address <= pc && pc < Address + Size && (Info.protection & VM_PROT_EXECUTE) && !Info.external_pager;
}

// (xenora) What the last repair on this thread answered: 1 repaired, 0 FEXCore did not
// handle the instruction (no atomic or ordered access: not an alignment fault), -1 the pc is
// not translated code, -2 no state.
static thread_local int LastUnaligned = -3;
static thread_local uint64_t LastUnalignedPC = 0;
extern "C" int fexb_last_unaligned(void) {
  return LastUnaligned;
}
extern "C" uint64_t fexb_last_unaligned_pc(void) {
  return LastUnalignedPC;
}

// (xenora) The last 64 repairs: host pc, the instruction word there before and after (a
// repair may backpatch it), for a fatal fault's report.
static constexpr int RepairRing = 64;
static std::atomic<uint64_t> RepairPC[RepairRing];
static std::atomic<uint64_t> RepairWords[RepairRing];
static std::atomic<uint64_t> RepairNext {0};
extern "C" uint64_t fexb_repairs(uint64_t* pcs, uint64_t* words, uint64_t most) {
  const uint64_t Next = RepairNext.load(std::memory_order_relaxed);
  uint64_t N = 0;
  for (uint64_t Back = 1; Back <= Next && Back <= RepairRing && N < most; ++Back, ++N) {
    const auto I = (Next - Back) % RepairRing;
    pcs[N] = RepairPC[I].load(std::memory_order_relaxed);
    words[N] = RepairWords[I].load(std::memory_order_relaxed);
  }
  return N;
}

extern "C" int fexb_unaligned(void* thread, uint64_t pc, uint64_t* gprs, int32_t* adjust) {
  auto* Thread = static_cast<Core::InternalThreadState*>(thread);
  if (!CTX || !Thread) {
    LastUnaligned = -2;
    return 0;
  }
  if (!CTX->IsAddressInCodeBuffer(Thread, pc) && !fexb_is_jit(pc)) {
    LastUnaligned = -1;
    return 0;
  }
  LastUnaligned = 0;
  LastUnalignedPC = pc;
  const uint32_t Before = *reinterpret_cast<const uint32_t*>(pc);
  // (FEXCore patches the instruction that faulted: the code buffer must be writable here.)
  [[maybe_unused]] FEXCore::Allocator::JITWriteScope WriteScope;
  const auto Result = ArchHelpers::Arm64::HandleUnalignedAccess(Thread, ArchHelpers::Arm64::UnalignedHandlerType::HalfBarrier, pc, gprs, true);
  if (!Result.has_value()) {
    return 0;
  }
  *adjust = *Result;
  LastUnaligned = 1;
  {
    const uint32_t After = *reinterpret_cast<const uint32_t*>(pc);
    const auto I = RepairNext.fetch_add(1, std::memory_order_relaxed) % RepairRing;
    RepairPC[I].store(pc, std::memory_order_relaxed);
    RepairWords[I].store(uint64_t(Before) << 32 | After, std::memory_order_relaxed);
  }
  return 1;
}

extern "C" void fexb_compile(void* thread, uint64_t rip) {
  CTX->CompileRIP(static_cast<Core::InternalThreadState*>(thread), rip);
}

extern "C" uint64_t fexb_messages(void) {
  return Messages.load(std::memory_order_relaxed);
}

extern "C" uint64_t fexb_service_calls(void) {
  return ServiceCalls.load(std::memory_order_relaxed);
}

// For context.cpp (guest exceptions): the translator and its dispatcher's signal configuration.
FEXCore::Context::Context* fexb_context_ctx() {
  return CTX.get();
}
const FEXCore::SignalDelegatorConfig* fexb_context_config() {
  return &SignalDelegation.GetConfig();
}
