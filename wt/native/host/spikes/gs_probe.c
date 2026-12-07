// Do writes to %gs:0x30 / %gs:0x58 (pthread TSD slots 6 and 11) persist under Rosetta?
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
#include <pthread.h>
static inline uint64_t rd30(void) { uint64_t v; __asm__ volatile("movq %%gs:0x30, %0" : "=r"(v)); return v; }
static inline uint64_t rd58(void) { uint64_t v; __asm__ volatile("movq %%gs:0x58, %0" : "=r"(v)); return v; }
static inline void wr30(uint64_t v) { __asm__ volatile("movq %0, %%gs:0x30" : : "r"(v) : "memory"); }
static inline void wr58(uint64_t v) { __asm__ volatile("movq %0, %%gs:0x58" : : "r"(v) : "memory"); }
extern void *pthread_getspecific(pthread_key_t);
static void show(const char *when) { fprintf(stderr, "%-28s gs:0x30=%#llx gs:0x58=%#llx  getspecific(6)=%p (11)=%p\n", when,
    (unsigned long long)rd30(), (unsigned long long)rd58(), pthread_getspecific(6), pthread_getspecific(11)); }
static void *thr(void *a) {
    show("thread fresh"); wr30(0x1111); wr58(0x2222); show("thread after write");
    free(malloc(1 << 20)); usleep(2000); sched_yield(); show("thread after libc+sleep");
    return NULL;
}
int main(void) {
    show("main fresh");
    wr30(0xAAAA0000); wr58(0xBBBB0000);
    show("main after write");
    usleep(1000); show("main after usleep");
    pthread_t t; pthread_create(&t, NULL, thr, NULL); pthread_join(t, NULL);
    show("main after thread");
    // absolute-address form used by compilers: mov rax, gs:[0x58] (65 48 8B 04 25 58 00 00 00)
    uint64_t v; __asm__ volatile(".byte 0x65,0x48,0x8B,0x04,0x25,0x58,0x00,0x00,0x00" : "=a"(v));
    fprintf(stderr, "abs-form read gs:[0x58] = %#llx\n", (unsigned long long)v);
    return 0;
}
