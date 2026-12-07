/* Guest-side stand-ins for imports the MinGW-w64 runtime needs but the host
 * does not provide yet. The game itself gets these from its bundled
 * vcruntime140.dll or never calls them, so no host service family owns them;
 * a statically linked MinGW program imports them from the UCRT and kernel32.
 * Defining both `name` and `__imp_name` here keeps the linker from pulling
 * the import-library member, so the test never reaches the host for them.
 *
 * Build with -fno-builtin so the loops below are not turned back into calls
 * to the functions they implement. */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#pragma GCC diagnostic ignored "-Wattributes"

#define EXPORT_IMP(name) void *__imp_##name = (void *)name

void *memcpy(void *d, const void *s, size_t n) {
    unsigned char *dp = d; const unsigned char *sp = s;
    while (n--) *dp++ = *sp++;
    return d;
}
void *memmove(void *d, const void *s, size_t n) {
    unsigned char *dp = d; const unsigned char *sp = s;
    if (dp < sp) { while (n--) *dp++ = *sp++; }
    else { dp += n; sp += n; while (n--) *--dp = *--sp; }
    return d;
}
void *memset(void *d, int c, size_t n) {
    unsigned char *dp = d;
    while (n--) *dp++ = (unsigned char)c;
    return d;
}
int memcmp(const void *a, const void *b, size_t n) {
    const unsigned char *ap = a, *bp = b;
    for (; n--; ++ap, ++bp) if (*ap != *bp) return *ap < *bp ? -1 : 1;
    return 0;
}
void *memchr(const void *s, int c, size_t n) {
    const unsigned char *p = s;
    for (; n--; ++p) if (*p == (unsigned char)c) return (void *)p;
    return NULL;
}
char *strchr(const char *s, int c) {
    for (;; ++s) { if (*s == (char)c) return (char *)s; if (!*s) return NULL; }
}
size_t strnlen(const char *s, size_t max) {
    size_t n = 0;
    while (n < max && s[n]) ++n;
    return n;
}
char *_strdup(const char *s) {
    size_t n = 0;
    while (s[n]) ++n;
    char *p = malloc(n + 1);
    if (p) memcpy(p, s, n + 1);
    return p;
}
EXPORT_IMP(memcpy); EXPORT_IMP(memmove); EXPORT_IMP(memset); EXPORT_IMP(memcmp); EXPORT_IMP(memchr);
EXPORT_IMP(strchr); EXPORT_IMP(strnlen); EXPORT_IMP(_strdup);

int puts(const char *s) {
    size_t n = 0;
    while (s[n]) ++n;
    fwrite(s, 1, n, stdout);
    fwrite("\n", 1, 1, stdout);
    return 0;
}
static int fmode_value;
int *__p__fmode(void) { return &fmode_value; }
int _setmode(int fd, int mode) { (void)fd; (void)mode; return 0x4000; /* _O_TEXT */ }
char *getenv(const char *name) { (void)name; return NULL; }
static char *empty_environment[1];
static char **environ_value = empty_environment;
char ***__p__environ(void) { return &environ_value; }
EXPORT_IMP(puts); EXPORT_IMP(__p__fmode); EXPORT_IMP(_setmode); EXPORT_IMP(getenv); EXPORT_IMP(__p__environ);

/* Thread-local slots exactly where kernel32 keeps them: TEB.TlsSlots (0x1480), 64 entries. */
static long tls_next;
static inline void **teb_tls(void) {
    void *teb;
    __asm__("movq %%gs:0x30, %0" : "=r"(teb));
    return (void **)((char *)teb + 0x1480);
}
unsigned long TlsAlloc(void) {
    long i = __sync_fetch_and_add(&tls_next, 1);
    return i < 64 ? (unsigned long)i : 0xFFFFFFFFul;
}
void *TlsGetValue(unsigned long i) { return i < 64 ? teb_tls()[i] : NULL; }
int TlsSetValue(unsigned long i, void *v) { if (i >= 64) return 0; teb_tls()[i] = v; return 1; }
int TlsFree(unsigned long i) { (void)i; return 1; }
EXPORT_IMP(TlsAlloc); EXPORT_IMP(TlsGetValue); EXPORT_IMP(TlsSetValue); EXPORT_IMP(TlsFree);
