// Probe of the Rosetta 2 behaviours the host runtime depends on.
// Build: clang -arch x86_64 -O1 -o rosetta_probe rosetta_probe.c -lpthread
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <cpuid.h>

static volatile uint64_t fault_rip, fault_rax, fault_rcx;
static volatile int fault_sig;
static void on_sig(int sig, siginfo_t *si, void *uc_) {
    ucontext_t *uc = uc_;
    fault_sig = sig;
    fault_rip = uc->uc_mcontext->__ss.__rip;
    fault_rax = uc->uc_mcontext->__ss.__rax;
    fault_rcx = uc->uc_mcontext->__ss.__rcx;
    // Simulate "ret": pop the return address and resume there, with a marker in rax.
    uint64_t *sp = (uint64_t *)uc->uc_mcontext->__ss.__rsp;
    uc->uc_mcontext->__ss.__rip = sp[0];
    uc->uc_mcontext->__ss.__rsp = (uint64_t)(sp + 1);
    uc->uc_mcontext->__ss.__rax = 0x5157;
}

// Run raw machine code (must end in ret) from an RWX page.
static uint8_t *codepage;
static int try_code(const char *name, const uint8_t *code, size_t n) {
    // Fresh page per snippet so stale translations of rewritten code cannot interfere.
    codepage = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    memset(codepage, 0xCC, 4096);
    memcpy(codepage, code, n);
    if (getenv("PROBE_VERBOSE")) fprintf(stderr, "[run %s]\n", name);
    codepage[n] = 0xC3;
    mprotect(codepage, 4096, PROT_READ | PROT_EXEC);
    fault_sig = 0;
    uint64_t r = ((uint64_t (*)(void))codepage)();
    if (!fault_sig) { printf("  %-12s ok\n", name); return 0; }
    printf("  %-12s SIGNAL %d at +%lld  (handler saw rax=%#llx rcx=%#llx; resumed with rax=%#llx)\n", name, fault_sig,
           (long long)(fault_rip - (uint64_t)codepage), (unsigned long long)fault_rax, (unsigned long long)fault_rcx, (unsigned long long)r);
    return fault_sig;
}

static uint64_t rd_gs(int off) { uint64_t v; __asm__("movq %%gs:(%1), %0" : "=r"(v) : "r"((uint64_t)off)); return v; }
static void wr_gs(int off, uint64_t v) { __asm__("movq %0, %%gs:(%1)" : : "r"(v), "r"((uint64_t)off)); }

static void *thr(void *arg) {
    printf("  thread: gs:0x30=%#llx gs:0x58=%#llx (fresh)\n", (unsigned long long)rd_gs(0x30), (unsigned long long)rd_gs(0x58));
    wr_gs(0x30, 0x1111); wr_gs(0x58, 0x2222);
    char *p = malloc(100); snprintf(p, 100, "%f", 1.5); free(p);
    usleep(1000);
    printf("  thread: after libc use gs:0x30=%#llx gs:0x58=%#llx\n", (unsigned long long)rd_gs(0x30), (unsigned long long)rd_gs(0x58));
    return NULL;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    int translated = 0; size_t sz = sizeof translated;
    sysctlbyname("sysctl.proc_translated", &translated, &sz, NULL, 0);
    printf("translated=%d pagesize=%ld\n", translated, sysconf(_SC_PAGESIZE));

    unsigned a, b, c, d; char vendor[13] = {0};
    __cpuid(0, a, b, c, d); memcpy(vendor, &b, 4); memcpy(vendor + 4, &d, 4); memcpy(vendor + 8, &c, 4);
    printf("cpuid vendor=%s maxleaf=%u\n", vendor, a);
    __cpuid(1, a, b, c, d);
    printf("leaf1 ecx=%08x edx=%08x  sse4.2=%d avx=%d fma=%d f16c=%d popcnt=%d aes=%d pclmul=%d osxsave=%d\n", c, d,
           !!(c & (1 << 20)), !!(c & (1 << 28)), !!(c & (1 << 12)), !!(c & (1 << 29)), !!(c & (1 << 23)), !!(c & (1 << 25)), !!(c & 2), !!(c & (1 << 27)));
    __cpuid_count(7, 0, a, b, c, d);
    printf("leaf7 ebx=%08x  avx2=%d bmi1=%d bmi2=%d adx=%d clwb=%d avx512f=%d\n", b, !!(b & (1 << 5)), !!(b & (1 << 3)), !!(b & (1 << 8)), !!(b & (1 << 19)), !!(b & (1 << 24)), !!(b & (1 << 16)));
    __cpuid(0x80000001, a, b, c, d);
    printf("leaf80000001 ecx=%08x  lzcnt=%d sse4a=%d\n", c, !!(c & (1 << 5)), !!(c & (1 << 6)));

    // Fixed mapping at the game's preferred base.
    void *want = (void *)0x140000000ULL; size_t img = 0xB06D000;
    void *m = mmap(want, img, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
    printf("mmap fixed 0x140000000 +%#zx -> %p %s\n", img, m, m == want ? "OK" : "FAILED");
    if (m == want) {
        int r = mprotect((char *)m + 0x1000, 0x5F40000, PROT_READ | PROT_EXEC);
        printf("  mprotect RX 4K-aligned: %d\n", r);
        r = mprotect((char *)m + 0x5F41000, 0x1000, PROT_READ);
        printf("  mprotect single 4K page: %d\n", r);
    }
    void *hi = mmap((void *)0x7FF000000000ULL, 1 << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0);
    printf("mmap high 0x7FF000000000 -> %p\n", hi);
    void *big = mmap(NULL, 64ULL << 30, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    printf("reserve 64 GiB PROT_NONE -> %p\n", big);

    codepage = mmap(NULL, 4096, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON, -1, 0);
    printf("RWX page -> %p\n", (void *)codepage);

    struct sigaction sa = {0}; sa.sa_sigaction = on_sig; sa.sa_flags = SA_SIGINFO;
    sigaction(SIGILL, &sa, NULL); sigaction(SIGSEGV, &sa, NULL); sigaction(SIGBUS, &sa, NULL); sigaction(SIGTRAP, &sa, NULL);

    printf("instruction support:\n");
#define T(name, ...) do { static const uint8_t code[] = {__VA_ARGS__}; try_code(name, code, sizeof code); } while (0)
    T("nop", 0x90);
    T("vpaddd ymm", 0xC5, 0xFD, 0xFE, 0xC1);                 // AVX2
    T("vfmadd231ps", 0xC4, 0xE2, 0x75, 0xB8, 0xC2);          // FMA3
    T("vcvtph2ps", 0xC4, 0xE2, 0x7D, 0x13, 0xC1);            // F16C
    T("andn", 0xC4, 0xE2, 0x78, 0xF2, 0xC1);                 // BMI1
    T("pext", 0xC4, 0xE2, 0xFA, 0xF5, 0xC1);                 // BMI2
    T("lzcnt", 0xF3, 0x48, 0x0F, 0xBD, 0xC1);
    T("popcnt", 0xF3, 0x48, 0x0F, 0xB8, 0xC1);
    T("adcx", 0xB8, 0x34, 0x12, 0x00, 0x00, 0xB9, 0x77, 0x00, 0x00, 0x00, 0x66, 0x48, 0x0F, 0x38, 0xF6, 0xC1);
    T("mulx", 0xC4, 0xE2, 0xFB, 0xF6, 0xC1);
    T("adox", 0xF3, 0x48, 0x0F, 0x38, 0xF6, 0xC1);
    T("aesenc", 0x66, 0x0F, 0x38, 0xDC, 0xC1);
    T("vaesenc", 0xC4, 0xE2, 0x71, 0xDC, 0xC2);
    T("vpclmulqdq", 0xC4, 0xE3, 0x71, 0x44, 0xC2, 0x00);
    T("vpgatherdd", 0x48, 0x8D, 0x04, 0x24, 0xC5, 0xF5, 0xEF, 0xC9, 0xC5, 0xED, 0x76, 0xD2, 0xC4, 0xE2, 0x6D, 0x90, 0x1C, 0x08); // lea rax,[rsp]; vpxor ymm1; vpcmpeqd ymm2; vpgatherdd ymm3,[rax+ymm1],ymm2
    T("xgetbv", 0x31, 0xC9, 0x0F, 0x01, 0xD0);
    T("rdtsc", 0x0F, 0x31);
    T("rdtscp", 0x0F, 0x01, 0xF9);
    T("pause", 0xF3, 0x90);
    T("cmpxchg16b", 0x48, 0x8D, 0x74, 0x24, 0xC0, 0xF0, 0x48, 0x0F, 0xC7, 0x0E); // lea rsi,[rsp-0x40]; lock cmpxchg16b [rsi]
    T("fld1/fstp", 0xD9, 0xE8, 0xDD, 0xD8);                  // x87
    T("clwb", 0x48, 0x8D, 0x04, 0x24, 0x66, 0x0F, 0xAE, 0x30);
    T("clflushopt", 0x48, 0x8D, 0x04, 0x24, 0x66, 0x0F, 0xAE, 0x38);
    T("prefetchw", 0x48, 0x8D, 0x04, 0x24, 0x0F, 0x0D, 0x08);
    // AMD-only
    T("insertq", 0xF2, 0x0F, 0x79, 0xC1);                    // SSE4a insertq xmm0,xmm1
    T("extrq", 0x66, 0x0F, 0x79, 0xC1);
    T("clzero", 0x48, 0x8D, 0x44, 0x24, 0x80, 0x48, 0x83, 0xE0, 0xC0, 0x48, 0x2D, 0x00, 0x01, 0x00, 0x00, 0x0F, 0x01, 0xFC); // rax = aligned scratch below rsp; clzero
    T("monitorx", 0x48, 0x8D, 0x04, 0x24, 0x31, 0xC9, 0x31, 0xD2, 0x0F, 0x01, 0xFA);
    T("mwaitx", 0x31, 0xC0, 0x31, 0xC9, 0x31, 0xDB, 0x0F, 0x01, 0xFB);
    T("int 0x29", 0xCD, 0x29);
    T("int3", 0xCC);
    T("ud2", 0x0F, 0x0B);

    printf("gs slots (main): gs:0x30=%#llx gs:0x58=%#llx gs:0x10=%#llx gs:0x60=%#llx gs:0x0=%#llx\n",
           (unsigned long long)rd_gs(0x30), (unsigned long long)rd_gs(0x58), (unsigned long long)rd_gs(0x10), (unsigned long long)rd_gs(0x60), (unsigned long long)rd_gs(0));
    wr_gs(0x30, 0xAAAA0000); wr_gs(0x58, 0xBBBB0000);
    pthread_t t; pthread_create(&t, NULL, thr, NULL); pthread_join(t, NULL);
    char buf[64]; snprintf(buf, sizeof buf, "%g %s", 3.25, strerror(2)); FILE *f = fopen("/dev/null", "w"); fprintf(f, "%s", buf); fclose(f);
    printf("gs slots (main, after libc/pthread use): gs:0x30=%#llx gs:0x58=%#llx\n", (unsigned long long)rd_gs(0x30), (unsigned long long)rd_gs(0x58));
    return 0;
}
