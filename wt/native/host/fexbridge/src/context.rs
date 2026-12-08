//! Guest exceptions on FEXCore (`shim/context.cpp`): a thread's whole register state, the
//! resume of another guest context from inside a service, and a fault in translated code
//! turned back into the guest state at its instruction.

use std::ffi::c_void;

use crate::Thread;

/// A guest thread's registers as exceptions see them: x86 EFLAGS (rebuilt from FEXCore's
/// compacted flags), MXCSR, the x87 control word and the low 128 bits of each vector register.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    /// RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI, R8 to R15.
    pub gregs: [u64; 16],
    pub rip: u64,
    pub eflags: u32,
    pub mxcsr: u32,
    pub fcw: u16,
    pub pad: [u16; 3],
    pub xmm: [[u64; 2]; 16],
}

unsafe extern "C" {
    fn fexb_state_get(thread: *mut c_void, out: *mut State);
    fn fexb_state_set(thread: *mut c_void, state: *const State);
    fn fexb_resume(thread: *mut c_void, state: *const State) -> i32;
    fn fexb_resume_frame(thread: *mut c_void, rsp: u64) -> u64;
    fn fexb_call_return_rsp(thread: *mut c_void, count: i32) -> u64;
    fn fexb_fault_state(
        thread: *mut c_void,
        pc: u64,
        x: *const u64,
        cpsr: u64,
        v: *const c_void,
    ) -> i32;
    fn fexb_fault_redirect(
        thread: *mut c_void,
        rip: u64,
        pc: *mut u64,
        sp: *mut u64,
        x: *mut u64,
    ) -> i32;
}

impl Thread {
    /// The thread's registers. Inside a service: as the guest had them at its `syscall` (which
    /// put its return rip in RCX and the flags in R11).
    pub fn state(self) -> State {
        let mut state = State::default();
        // SAFETY: a live thread state.
        unsafe { fexb_state_get(self.0, &mut state) };
        state
    }

    /// Writes the thread's registers (they take effect when the guest next runs).
    pub fn set_state(self, state: &State) {
        // SAFETY: a live thread state.
        unsafe { fexb_state_set(self.0, state) }
    }

    /// From inside a service: loads `state` and leaves every host frame down to the service
    /// running in the translator entry that owns `state`'s stack, which returns to the guest
    /// at `state.rip`. Returns only when no service is running on the thread.
    ///
    /// # Safety
    /// On this state's own thread; the host frames left behind are abandoned without running
    /// destructors (no lock or allocation of theirs may matter).
    pub unsafe fn resume(self, state: &State) {
        // SAFETY: the caller's.
        unsafe { fexb_resume(self.0, state) };
    }

    /// The host frame address of the service [`Thread::resume`] would return into for a stack
    /// pointer (frames below it go); `None` outside every service.
    pub fn resume_frame(self, rsp: u64) -> Option<u64> {
        // SAFETY: reads this thread's own records.
        Some(unsafe { fexb_resume_frame(self.0, rsp) }).filter(|&f| f != 0)
    }

    /// The guest RSP a walk out of the outermost guest frame of the next [`Thread::call`] with
    /// `count` arguments arrives at (just above the return address the callback entry writes).
    pub fn call_return_rsp(self, count: usize) -> u64 {
        // SAFETY: a live thread state.
        unsafe { fexb_call_return_rsp(self.0, count as i32) }
    }

    /// A fault at host `pc` (`x`: x0 to x30, `cpsr`, `v`: the 32 vector registers, 16 bytes
    /// each, from the signal context): if it is in translated code the thread state becomes the
    /// guest's at the faulting instruction (read it with [`Thread::state`]) and this is true.
    ///
    /// # Safety
    /// From the fault's signal handler on this state's thread, with that signal's registers.
    pub unsafe fn fault_state(self, pc: u64, x: &[u64; 31], cpsr: u64, v: *const [u8; 16]) -> bool {
        // SAFETY: the caller's.
        unsafe { fexb_fault_state(self.0, pc, x.as_ptr(), cpsr, v.cast()) != 0 }
    }

    /// After [`Thread::fault_state`]: the signal returns into the dispatcher, which goes on at
    /// guest `rip` with the thread state. Rewrites `pc`, `sp`, x1 and x28; false (nothing
    /// changed) when the faulting block's stack could not be told.
    ///
    /// # Safety
    /// As [`Thread::fault_state`]; `pc`, `sp` and `x` are then written back to the context.
    pub unsafe fn fault_redirect(
        self,
        rip: u64,
        pc: &mut u64,
        sp: &mut u64,
        x: &mut [u64; 31],
    ) -> bool {
        // SAFETY: the caller's.
        unsafe { fexb_fault_redirect(self.0, rip, pc, sp, x.as_mut_ptr()) != 0 }
    }
}
