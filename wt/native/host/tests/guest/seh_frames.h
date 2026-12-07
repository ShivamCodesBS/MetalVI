/* __try / __except / __finally frames for GCC, which has no syntax for them.
 *
 * Each function below is written in assembly with the unwind data and the
 * C scope table that MSVC would emit, and names __C_specific_handler as its
 * language handler. The scope table is
 *     { count; { begin, end, handler, target } ... }      (all image-relative)
 * where for __except `handler` is a filter function (or the constant 1 for
 * EXCEPTION_EXECUTE_HANDLER) and `target` the address of the __except block,
 * and for __finally `handler` is the termination handler and `target` is 0.
 *
 * Filters are `long filter(EXCEPTION_POINTERS *, void *frame)`; termination
 * handlers are `void handler(unsigned char abnormal, void *frame)`.
 */
#ifndef SEH_FRAMES_H
#define SEH_FRAMES_H

typedef void (*seh_body)(void *);
typedef long (*seh_filter)(void *exception_pointers, void *frame);

/* __try { body(arg); return 0; } __except (EXCEPTION_EXECUTE_HANDLER) { return GetExceptionCode(); }
 * Returns 0xBAD0 if rbx (set before the call) did not survive the unwind. */
unsigned try_except_all(seh_body body, void *arg);
/* Same with `__except (seh_user_filter(GetExceptionInformation(), frame))`. */
unsigned try_except_filter(seh_body body, void *arg);
/* __try { body(arg); } __finally { seh_user_finally(AbnormalTermination(), frame); } */
void try_finally(seh_body body, void *arg);

long seh_user_filter(void *exception_pointers, void *frame);
void seh_user_finally(unsigned char abnormal, void *frame);

__asm__(
    ".text\n"
    ".intel_syntax noprefix\n"

    ".globl try_except_all\n"
    ".def try_except_all; .scl 2; .type 32; .endef\n"
    ".seh_proc try_except_all\n"
    "try_except_all:\n"
    "    push rbx\n"
    "    .seh_pushreg rbx\n"
    "    sub rsp, 0x20\n"
    "    .seh_stackalloc 0x20\n"
    "    .seh_endprologue\n"
    "    mov ebx, 0x5EED0001\n"
    "    mov rax, rcx\n"
    "    mov rcx, rdx\n"
    ".Ltea_begin:\n"
    "    call rax\n"
    "    nop\n"
    ".Ltea_end:\n"
    "    xor eax, eax\n"
    "    jmp .Ltea_out\n"
    ".Ltea_except:\n"                      /* eax = exception code */
    "    cmp ebx, 0x5EED0001\n"
    "    je .Ltea_out\n"
    "    mov eax, 0xBAD0\n"
    ".Ltea_out:\n"
    "    add rsp, 0x20\n"
    "    pop rbx\n"
    "    ret\n"
    "    .seh_handler __C_specific_handler, @except\n"
    "    .seh_handlerdata\n"
    "    .long 1\n"
    "    .rva .Ltea_begin, .Ltea_end\n"
    "    .long 1\n"
    "    .rva .Ltea_except\n"
    "    .text\n"
    "    .seh_endproc\n"

    ".globl try_except_filter\n"
    ".def try_except_filter; .scl 2; .type 32; .endef\n"
    ".seh_proc try_except_filter\n"
    "try_except_filter:\n"
    "    push rbx\n"
    "    .seh_pushreg rbx\n"
    "    sub rsp, 0x20\n"
    "    .seh_stackalloc 0x20\n"
    "    .seh_endprologue\n"
    "    mov ebx, 0x5EED0002\n"
    "    mov rax, rcx\n"
    "    mov rcx, rdx\n"
    ".Ltef_begin:\n"
    "    call rax\n"
    "    nop\n"
    ".Ltef_end:\n"
    "    xor eax, eax\n"
    "    jmp .Ltef_out\n"
    ".Ltef_except:\n"
    "    cmp ebx, 0x5EED0002\n"
    "    je .Ltef_out\n"
    "    mov eax, 0xBAD0\n"
    ".Ltef_out:\n"
    "    add rsp, 0x20\n"
    "    pop rbx\n"
    "    ret\n"
    "    .seh_handler __C_specific_handler, @except\n"
    "    .seh_handlerdata\n"
    "    .long 1\n"
    "    .rva .Ltef_begin, .Ltef_end, seh_user_filter, .Ltef_except\n"
    "    .text\n"
    "    .seh_endproc\n"

    ".globl try_finally\n"
    ".def try_finally; .scl 2; .type 32; .endef\n"
    ".seh_proc try_finally\n"
    "try_finally:\n"
    "    sub rsp, 0x28\n"
    "    .seh_stackalloc 0x28\n"
    "    .seh_endprologue\n"
    "    mov rax, rcx\n"
    "    mov rcx, rdx\n"
    ".Ltf_begin:\n"
    "    call rax\n"
    "    nop\n"
    ".Ltf_end:\n"
    "    xor ecx, ecx\n"                   /* normal exit: run the finally block inline */
    "    mov rdx, rsp\n"
    "    call seh_user_finally\n"
    "    add rsp, 0x28\n"
    "    ret\n"
    "    .seh_handler __C_specific_handler, @unwind\n"
    "    .seh_handlerdata\n"
    "    .long 1\n"
    "    .rva .Ltf_begin, .Ltf_end, seh_user_finally\n"
    "    .long 0\n"
    "    .text\n"
    "    .seh_endproc\n"

    ".att_syntax prefix\n"
);

#endif
