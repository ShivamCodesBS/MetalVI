/* The few runtime pieces an MSVC-ABI program expects from the static part of
 * the Visual C++ runtime, which is not available here: a stand-in for the
 * type_info vtable that every RTTI type descriptor points at (the exception
 * machinery compares descriptors by name, never through this table), the
 * floating-point marker symbol, and operator new/delete on top of malloc. */
#include <stddef.h>

void *malloc(size_t);
void free(void *);

void *const xh_type_info_vftable[4] __asm__("??_7type_info@@6B@") = { 0, 0, 0, 0 };
int _fltused = 0x9875;

void *xh_new(size_t n) __asm__("??2@YAPEAX_K@Z");
void *xh_new(size_t n) { return malloc(n ? n : 1); }
void xh_delete(void *p) __asm__("??3@YAXPEAX@Z");
void xh_delete(void *p) { free(p); }
void xh_delete_sized(void *p, size_t n) __asm__("??3@YAXPEAX_K@Z");
void xh_delete_sized(void *p, size_t n) { (void)n; free(p); }
