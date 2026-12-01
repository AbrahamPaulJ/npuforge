// ulexec: start an ELF program that the kernel is not allowed to execve.
//
// Usage: libulexec.so <elf> [args...]
//
// An app targeting API 29 or later may not execve() a file in its data
// directory (SELinux denies execute_no_trans on app_data_file), but it may
// still mmap such a file PROT_EXEC (that is how dlopen from filesDir works).
// This program, itself shipped in jniLibs and started from nativeLibraryDir,
// maps <elf> the way the kernel would, builds a fresh argc/argv/envp/auxv
// block on its own stack and jumps to the entry point. npuforge uses it to
// start the glibc loader (ld-linux-aarch64.so.1) of the downloaded older-chip
// bundle, which then loads box64; nothing from the bundle needs to be in the
// APK.
//
// Limits: <elf> must be a static or self-relocating AArch64 ELF without
// PT_INTERP (an ELF interpreter such as ld.so, or a static PIE). Bionic's
// signal handlers are reset before the jump, because bionic code must not run
// once the new program has replaced the thread pointer. A SIGSYS handler that
// uses no bionic state stays installed: see on_sigsys for why.
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <stddef.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/ucontext.h>
#include <unistd.h>
#include <alloca.h>

static uintptr_t page;

static uintptr_t down(uintptr_t x) { return x & ~(page - 1); }
static uintptr_t up(uintptr_t x) { return (x + page - 1) & ~(page - 1); }

static void die(const char *what) {
    fprintf(stderr, "ulexec: %s: %s\n", what, strerror(errno));
    exit(127);
}

// Raw syscalls only: this runs after the jump, under the new program's thread pointer,
// so it must not touch bionic state (errno, TLS, stdio).
__attribute__((no_stack_protector)) static long raw3(long n, long a, long b, long c) {
    register long x8 __asm__("x8") = n;
    register long x0 __asm__("x0") = a;
    register long x1 __asm__("x1") = b;
    register long x2 __asm__("x2") = c;
    __asm__ volatile("svc 0" : "+r"(x0) : "r"(x8), "r"(x1), "r"(x2) : "memory");
    return x0;
}

__attribute__((no_stack_protector)) static int put_hex(char *p, unsigned long v) {
    int n = 0;
    for (int s = 60; s >= 0; s -= 4) p[n++] = "0123456789abcdef"[(v >> s) & 15];
    return n;
}

// ULEXEC_DEBUG=1: report a fatal signal raised before the program installs its own handler
// (pc, lr, fault address) and dump /proc/self/maps, so the faulting module can be found.
__attribute__((no_stack_protector)) static void on_fatal(int sig, siginfo_t *si, void *ctx) {
    ucontext_t *uc = ctx;
    char msg[160];
    int n = 0;
    const char *h = "ulexec: fatal signal ";
    while (*h) msg[n++] = *h++;
    msg[n++] = (char)('0' + sig / 10);
    msg[n++] = (char)('0' + sig % 10);
    h = " pc=";
    while (*h) msg[n++] = *h++;
    n += put_hex(msg + n, uc->uc_mcontext.pc);
    h = " lr=";
    while (*h) msg[n++] = *h++;
    n += put_hex(msg + n, uc->uc_mcontext.regs[30]);
    h = " addr=";
    while (*h) msg[n++] = *h++;
    n += put_hex(msg + n, (unsigned long)si->si_addr);
    msg[n++] = '\n';
    raw3(64, 2, (long)msg, n);
    long fd = raw3(56 /* openat */, -100, (long)"/proc/self/maps", 0);
    if (fd >= 0) {
        char buf[4096];
        long r;
        while ((r = raw3(63 /* read */, fd, (long)buf, sizeof buf)) > 0) raw3(64, 2, (long)buf, r);
        raw3(57 /* close */, fd, 0, 0);
    }
    raw3(94, 128 + sig, 0, 0);
}

static unsigned char reported[64];

// The app's seccomp filter (inherited by every child of an app process) answers a
// syscall bionic never makes with SIGSYS instead of an error, and the syscall is not
// executed. glibc makes several such calls at startup and has a fallback for each when
// the kernel says ENOSYS: set_robust_list (99) in its thread setup, clone3 before
// clone, faccessat2 before faccessat. So the handler makes the blocked call return
// -ENOSYS and resumes after it, naming each syscall number once on stderr
// ("ulexec: seccomp blocked syscall 99, returning ENOSYS").
__attribute__((no_stack_protector)) static void on_sigsys(int sig, siginfo_t *si, void *ctx) {
    (void)sig;
    unsigned nr = (unsigned)si->si_syscall;
    if (nr >= sizeof reported * 8 || !(reported[nr / 8] & (1u << (nr % 8)))) {
        if (nr < sizeof reported * 8) reported[nr / 8] |= (unsigned char)(1u << (nr % 8));
        char msg[80] = "ulexec: seccomp blocked syscall ";
        int len = 32;
        char digits[12];
        int nd = 0;
        unsigned v = nr;
        do { digits[nd++] = (char)('0' + v % 10); v /= 10; } while (v && nd < 11);
        while (nd) msg[len++] = digits[--nd];
        const char *tail = ", returning ENOSYS\n";
        while (*tail) msg[len++] = *tail++;
        raw3(64 /* write */, 2, (long)msg, len);
    }
    ((ucontext_t *)ctx)->uc_mcontext.regs[0] = (unsigned long)-ENOSYS;
}

// The program may install its own SIGSYS handler (box64 does, for the x86 program) and
// would then die of the next blocked syscall instead of getting ENOSYS. A second seccomp
// filter makes every later rt_sigaction(SIGSYS, act != NULL) a no-op that reports success,
// so on_sigsys stays in place. Filters stack: the app's own filter still decides every
// other syscall.
static void keep_sigsys_handler(void) {
    struct sock_filter f[] = {
        /* 0 */ BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, arch)),
        /* 1 */ BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, AUDIT_ARCH_AARCH64, 0, 9),
        /* 2 */ BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        /* 3 */ BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_rt_sigaction, 0, 7),
        /* 4 */ BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[0])),
        /* 5 */ BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SIGSYS, 0, 5),
        /* 6 */ BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[1])),
        /* 7 */ BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, 0, 0, 2),
        /* 8 */ BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[1]) + 4),
        /* 9 */ BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, 0, 1, 0),
        /* 10 */ BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | 0),
        /* 11 */ BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog prog = {.len = (unsigned short)(sizeof f / sizeof f[0]), .filter = f};
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 || prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) != 0)
        fprintf(stderr, "ulexec: could not pin the SIGSYS handler: %s\n", strerror(errno));
}

static int prot_of(uint32_t f) {
    return ((f & PF_R) ? PROT_READ : 0) | ((f & PF_W) ? PROT_WRITE : 0) | ((f & PF_X) ? PROT_EXEC : 0);
}

int main(int argc, char **argv, char **envp) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <elf> [args...]\n", argv[0]);
        return 2;
    }
    page = (uintptr_t)sysconf(_SC_PAGESIZE);
    int fd = open(argv[1], O_RDONLY | O_CLOEXEC);
    if (fd < 0) die(argv[1]);
    Elf64_Ehdr eh;
    if (pread(fd, &eh, sizeof eh, 0) != (ssize_t)sizeof eh) die("read ELF header");
    if (memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 || eh.e_ident[EI_CLASS] != ELFCLASS64 ||
        eh.e_machine != EM_AARCH64 || (eh.e_type != ET_DYN && eh.e_type != ET_EXEC) ||
        eh.e_phentsize != sizeof(Elf64_Phdr)) {
        fprintf(stderr, "ulexec: %s is not an AArch64 ELF program\n", argv[1]);
        return 126;
    }
    Elf64_Phdr *ph = alloca(eh.e_phnum * sizeof(Elf64_Phdr));
    if (pread(fd, ph, eh.e_phnum * sizeof(Elf64_Phdr), (off_t)eh.e_phoff) !=
        (ssize_t)(eh.e_phnum * sizeof(Elf64_Phdr))) die("read program headers");

    uintptr_t lo = UINTPTR_MAX, hi = 0;
    for (int i = 0; i < eh.e_phnum; i++) {
        if (ph[i].p_type == PT_INTERP) {
            fprintf(stderr, "ulexec: %s needs an interpreter; start the interpreter instead\n", argv[1]);
            return 126;
        }
        if (ph[i].p_type != PT_LOAD) continue;
        if (down(ph[i].p_vaddr) < lo) lo = down(ph[i].p_vaddr);
        if (up(ph[i].p_vaddr + ph[i].p_memsz) > hi) hi = up(ph[i].p_vaddr + ph[i].p_memsz);
    }
    if (hi <= lo) {
        fprintf(stderr, "ulexec: no loadable segment\n");
        return 126;
    }

    // Reserve the whole image, then map each segment over the reservation.
    void *want = eh.e_type == ET_EXEC ? (void *)lo : NULL;
    void *res = mmap(want, hi - lo, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | (want ? MAP_FIXED : 0), -1, 0);
    if (res == MAP_FAILED) die("reserve");
    uintptr_t bias = (uintptr_t)res - lo;
    uintptr_t phdr = 0;
    for (int i = 0; i < eh.e_phnum; i++) {
        Elf64_Phdr *p = &ph[i];
        if (p->p_type == PT_PHDR) phdr = bias + p->p_vaddr;
        if (p->p_type != PT_LOAD) continue;
        if (!phdr && eh.e_phoff >= p->p_offset && eh.e_phoff < p->p_offset + p->p_filesz)
            phdr = bias + p->p_vaddr + (eh.e_phoff - p->p_offset);
        int prot = prot_of(p->p_flags);
        uintptr_t seg = bias + p->p_vaddr;
        uintptr_t file_end = seg + p->p_filesz;
        uintptr_t mem_end = seg + p->p_memsz;
        int zero_tail = p->p_memsz > p->p_filesz && (file_end & (page - 1)) != 0;
        if (p->p_filesz > 0) {
            if (mmap((void *)down(seg), up(file_end) - down(seg), prot | (zero_tail ? PROT_WRITE : 0),
                     MAP_PRIVATE | MAP_FIXED, fd, (off_t)down(p->p_offset)) == MAP_FAILED)
                die("map segment");
        }
        if (p->p_memsz > p->p_filesz) {
            if (zero_tail) {
                memset((void *)file_end, 0, up(file_end) - file_end);
                if (mprotect((void *)down(seg), up(file_end) - down(seg), prot) != 0) die("mprotect");
            }
            uintptr_t bss = p->p_filesz > 0 ? up(file_end) : down(seg);
            if (up(mem_end) > bss &&
                mmap((void *)bss, up(mem_end) - bss, prot, MAP_PRIVATE | MAP_FIXED | MAP_ANONYMOUS, -1, 0) ==
                    MAP_FAILED)
                die("map bss");
        }
    }
    close(fd);

    // This process's own auxiliary vector, with the program fields replaced.
    Elf64_auxv_t aux[64];
    int naux = 0;
    {
        int afd = open("/proc/self/auxv", O_RDONLY | O_CLOEXEC);
        if (afd < 0) die("/proc/self/auxv");
        ssize_t n = read(afd, aux, sizeof aux - sizeof aux[0]);
        close(afd);
        if (n <= 0) die("read auxv");
        naux = (int)(n / sizeof aux[0]);
    }
    int have_execfn = 0;
    for (int i = 0; i < naux; i++) {
        switch (aux[i].a_type) {
            case AT_PHDR: aux[i].a_un.a_val = phdr; break;
            case AT_PHNUM: aux[i].a_un.a_val = eh.e_phnum; break;
            case AT_PHENT: aux[i].a_un.a_val = sizeof(Elf64_Phdr); break;
            case AT_ENTRY: aux[i].a_un.a_val = bias + eh.e_entry; break;
            case AT_BASE: aux[i].a_un.a_val = 0; break;
            case AT_EXECFN: aux[i].a_un.a_val = (uintptr_t)argv[1]; have_execfn = 1; break;
            default: break;
        }
        if (aux[i].a_type == AT_NULL) { naux = i; break; }
    }
    (void)have_execfn;

    // argc, argv[1..], NULL, envp..., NULL, auxv..., AT_NULL. The strings stay where
    // the kernel put them, above this frame; nothing returns into this frame again.
    int nenv = 0;
    while (envp[nenv]) nenv++;
    size_t words = 1 + (size_t)(argc - 1) + 1 + (size_t)nenv + 1 + 2 * ((size_t)naux + 1);
    uintptr_t *blk = alloca(words * sizeof(uintptr_t) + 64);
    blk = (uintptr_t *)(((uintptr_t)blk + 15) & ~(uintptr_t)15);
    size_t k = 0;
    blk[k++] = (uintptr_t)(argc - 1);
    for (int i = 1; i < argc; i++) blk[k++] = (uintptr_t)argv[i];
    blk[k++] = 0;
    for (int i = 0; i < nenv; i++) blk[k++] = (uintptr_t)envp[i];
    blk[k++] = 0;
    for (int i = 0; i < naux; i++) {
        blk[k++] = aux[i].a_type;
        blk[k++] = aux[i].a_un.a_val;
    }
    blk[k++] = AT_NULL;
    blk[k++] = 0;

    // Bionic's handlers (debuggerd) would run bionic code under the new program's TLS.
    stack_t ss = {.ss_flags = SS_DISABLE};
    sigaltstack(&ss, NULL);
    for (int s = 1; s < 65; s++) {
        if (s == SIGKILL || s == SIGSTOP) continue;
        signal(s, SIG_DFL);
    }
    // A process started from an app inherits the app thread's blocked-signal mask across
    // execve; a program that expects to catch SIGSEGV (box64 does) then dies of it instead.
    sigset_t none;
    sigemptyset(&none);
    sigprocmask(SIG_SETMASK, &none, NULL);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_sigsys;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSYS, &sa, NULL);
    keep_sigsys_handler();
    const char *dbg = getenv("ULEXEC_DEBUG");
    if (dbg && *dbg == '1') {
        sa.sa_sigaction = on_fatal;
        sigaction(SIGSEGV, &sa, NULL);
        sigaction(SIGBUS, &sa, NULL);
        sigaction(SIGILL, &sa, NULL);
        sigaction(SIGABRT, &sa, NULL);
    }
    fflush(NULL);

    uintptr_t entry = bias + eh.e_entry;
    __asm__ volatile(
        "mov sp, %0\n"
        "mov x0, xzr\n"
        "mov x30, xzr\n"
        "br %1\n"
        :
        : "r"(blk), "r"(entry)
        : "memory");
    __builtin_unreachable();
}
