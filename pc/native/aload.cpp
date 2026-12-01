// aload: a minimal loader for Android aarch64 ELF objects (NDK-built shared libraries and
// PIE executables) inside a STATIC bionic aarch64 process, so the app's own template libs
// (and its own converter executables) run on an x86_64 PC under qemu-aarch64 user mode.
//
// Why not glibc's loader: the template libs need bionic (libc.so/libm.so/libdl.so with
// version LIBC) and some use Android's pre-standard RELR tags (DT_ANDROID_RELR,
// 0x6fffe000), which glibc ignores, leaving relative pointers unrelocated. A static
// bionic process has the real Android C library linked in, so aload only has to map the
// segments, apply the relocations and bind each import to this process's own definition
// (aload_syms.h). There is no Android userland involved beyond the NDK's libc.a.
//
// Supported: ET_DYN objects, PT_LOAD mapping, RELA/JMPREL relocations (RELATIVE, ABS64,
// GLOB_DAT, JUMP_SLOT, IRELATIVE), standard and Android RELR, DT_INIT/INIT_ARRAY and
// PREINIT_ARRAY, GNU and SysV hash lookup. Not supported (refused with a message): TLS
// relocations, Android packed RELA (APS2), imports missing from aload_syms.h.
#include <elf.h>
#include <fcntl.h>
#include <link.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>

#include <string>
#include <vector>

#include "aload.h"

extern "C" {
struct al_sym {
  const char* name;
  void* addr;
};
extern const struct al_sym al_syms[];
}

namespace {

constexpr uint64_t kAndroidRelr = 0x6fffe000, kAndroidRelrSz = 0x6fffe001;
constexpr uint64_t kAndroidRel = 0x6000000f, kAndroidRelSz = 0x60000010;
constexpr uint64_t kAndroidRela = 0x60000011, kAndroidRelaSz = 0x60000012;

struct Obj {
  std::string path;
  uintptr_t bias = 0;
  const Elf64_Phdr* phdr = nullptr;
  size_t phnum = 0;
  const Elf64_Dyn* dyn = nullptr;
  const Elf64_Sym* syms = nullptr;
  const char* strs = nullptr;
  const uint32_t* gnu = nullptr;
  const uint32_t* sysv = nullptr;
  uintptr_t entry = 0;
};

std::vector<Obj*> g_objs;
std::string g_err;
size_t g_page = 4096;

uintptr_t pageStart(uintptr_t a) { return a & ~(uintptr_t)(g_page - 1); }
uintptr_t pageEnd(uintptr_t a) { return pageStart(a + g_page - 1); }

int protOf(uint32_t f) {
  return ((f & PF_R) ? PROT_READ : 0) | ((f & PF_W) ? PROT_WRITE : 0) | ((f & PF_X) ? PROT_EXEC : 0);
}

const void* table(const char* name) {
  for (const al_sym* s = al_syms; s->name; s++)
    if (strcmp(s->name, name) == 0) return s->addr;
  return nullptr;
}

uint32_t gnuHash(const char* s) {
  uint32_t h = 5381;
  for (; *s; s++) h = h * 33 + (uint8_t)*s;
  return h;
}

uint32_t sysvHash(const char* s) {
  uint32_t h = 0, g;
  for (; *s; s++) {
    h = (h << 4) + (uint8_t)*s;
    g = h & 0xf0000000;
    if (g) h ^= g >> 24;
    h &= ~g;
  }
  return h;
}

const Elf64_Sym* findDefined(const Obj* o, const char* name) {
  if (o->gnu) {
    const uint32_t* h = o->gnu;
    uint32_t nbucket = h[0], symoffset = h[1], bloomSize = h[2];
    const uint64_t* bloom = (const uint64_t*)(h + 4);
    const uint32_t* buckets = (const uint32_t*)(bloom + bloomSize);
    const uint32_t* chain = buckets + nbucket;
    uint32_t hash = gnuHash(name);
    uint32_t idx = buckets[hash % nbucket];
    if (idx < symoffset) return nullptr;
    for (;; idx++) {
      uint32_t h2 = chain[idx - symoffset];
      const Elf64_Sym* s = &o->syms[idx];
      if ((hash | 1) == (h2 | 1) && strcmp(name, o->strs + s->st_name) == 0 && s->st_shndx != SHN_UNDEF)
        return s;
      if (h2 & 1) break;
    }
    return nullptr;
  }
  if (o->sysv) {
    uint32_t nbucket = o->sysv[0];
    const uint32_t* bucket = o->sysv + 2;
    const uint32_t* chain = bucket + nbucket;
    for (uint32_t i = bucket[sysvHash(name) % nbucket]; i; i = chain[i]) {
      const Elf64_Sym* s = &o->syms[i];
      if (strcmp(name, o->strs + s->st_name) == 0 && s->st_shndx != SHN_UNDEF) return s;
    }
  }
  return nullptr;
}

bool fail(const std::string& m) {
  g_err = m;
  return false;
}

// Binds symbol index `idx` of `o`: its own definition, else this process's bionic
// (aload_syms.h), else an earlier loaded object's export.
bool resolve(Obj* o, uint32_t idx, uintptr_t* out, std::vector<std::string>* missing) {
  const Elf64_Sym* s = &o->syms[idx];
  const char* name = o->strs + s->st_name;
  if (s->st_shndx != SHN_UNDEF) {
    if (ELF64_ST_TYPE(s->st_info) == STT_TLS) return fail(std::string("TLS symbol ") + name + " is not supported");
    *out = o->bias + s->st_value;
    return true;
  }
  if (const void* p = table(name)) {
    *out = (uintptr_t)p;
    return true;
  }
  for (Obj* other : g_objs) {
    if (const Elf64_Sym* d = findDefined(other, name)) {
      *out = other->bias + d->st_value;
      return true;
    }
  }
  if (ELF64_ST_BIND(s->st_info) == STB_WEAK) {
    *out = 0;
    return true;
  }
  missing->push_back(name);
  *out = 0;
  return true;
}

bool relocateRela(Obj* o, const Elf64_Rela* r, size_t n, std::vector<std::string>* missing) {
  for (size_t i = 0; i < n; i++, r++) {
    uint32_t type = ELF64_R_TYPE(r->r_info);
    uint32_t symIdx = ELF64_R_SYM(r->r_info);
    uint64_t* where = (uint64_t*)(o->bias + r->r_offset);
    uintptr_t s = 0;
    switch (type) {
      case R_AARCH64_NONE:
        break;
      case R_AARCH64_RELATIVE:
        *where = o->bias + r->r_addend;
        break;
      case R_AARCH64_ABS64:
      case R_AARCH64_GLOB_DAT:
      case R_AARCH64_JUMP_SLOT:
        if (!resolve(o, symIdx, &s, missing)) return false;
        *where = s + r->r_addend;
        break;
      case R_AARCH64_IRELATIVE: {
        typedef uintptr_t (*Resolver)(uint64_t);
        *where = ((Resolver)(o->bias + r->r_addend))(getauxval(AT_HWCAP));
        break;
      }
      default:
        return fail("unsupported relocation type " + std::to_string(type) + " in " + o->path);
    }
  }
  return true;
}

void relocateRelr(Obj* o, const uint64_t* r, size_t n) {
  uint64_t* where = nullptr;
  for (size_t i = 0; i < n; i++) {
    uint64_t e = r[i];
    if ((e & 1) == 0) {
      where = (uint64_t*)(o->bias + e);
      *where++ += o->bias;
    } else {
      uint64_t bits = e >> 1;
      for (int k = 0; bits; k++, bits >>= 1)
        if (bits & 1) where[k] += o->bias;
      where += 63;
    }
  }
}

typedef void (*InitFn)(int, char**, char**);

void callArray(uintptr_t arr, size_t bytes, int argc, char** argv, char** envp) {
  if (!arr) return;
  uintptr_t* a = (uintptr_t*)arr;
  for (size_t i = 0; i < bytes / sizeof(uintptr_t); i++)
    if (a[i] != 0 && a[i] != (uintptr_t)-1) ((InitFn)a[i])(argc, argv, envp);
}

int g_argc = 0;
char** g_argv = nullptr;
char** g_envp = nullptr;

Obj* load(const char* path) {
  g_page = (size_t)sysconf(_SC_PAGESIZE);
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return fail(std::string("cannot open ") + path), nullptr;
  Elf64_Ehdr eh;
  if (pread(fd, &eh, sizeof eh, 0) != (ssize_t)sizeof eh || memcmp(eh.e_ident, ELFMAG, SELFMAG) != 0 ||
      eh.e_ident[EI_CLASS] != ELFCLASS64 || eh.e_machine != EM_AARCH64 || eh.e_type != ET_DYN) {
    close(fd);
    return fail(std::string(path) + " is not an aarch64 ET_DYN ELF"), nullptr;
  }
  std::vector<Elf64_Phdr> ph(eh.e_phnum);
  if (pread(fd, ph.data(), ph.size() * sizeof(Elf64_Phdr), eh.e_phoff) != (ssize_t)(ph.size() * sizeof(Elf64_Phdr))) {
    close(fd);
    return fail(std::string("short read of program headers in ") + path), nullptr;
  }
  uintptr_t lo = UINTPTR_MAX, hi = 0;
  for (auto& p : ph) {
    if (p.p_type != PT_LOAD) continue;
    lo = std::min<uintptr_t>(lo, pageStart(p.p_vaddr));
    hi = std::max<uintptr_t>(hi, pageEnd(p.p_vaddr + p.p_memsz));
  }
  if (lo >= hi) {
    close(fd);
    return fail(std::string("no PT_LOAD in ") + path), nullptr;
  }
  void* res = mmap(nullptr, hi - lo, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (res == MAP_FAILED) {
    close(fd);
    return fail("cannot reserve address space"), nullptr;
  }
  Obj* o = new Obj;
  o->path = path;
  o->bias = (uintptr_t)res - lo;
  for (auto& p : ph) {
    if (p.p_type != PT_LOAD) continue;
    // Writable while relocating; final protections are applied afterwards.
    int prot = protOf(p.p_flags) | PROT_READ | PROT_WRITE;
    uintptr_t segStart = o->bias + p.p_vaddr;
    uintptr_t mapStart = pageStart(segStart);
    uintptr_t fileStart = pageStart(p.p_offset);
    size_t fileLen = p.p_offset + p.p_filesz - fileStart;
    if (p.p_filesz) {
      if (mmap((void*)mapStart, fileLen, prot, MAP_PRIVATE | MAP_FIXED, fd, fileStart) == MAP_FAILED) {
        close(fd);
        return fail(std::string("cannot map a segment of ") + path), nullptr;
      }
    }
    uintptr_t fileEnd = segStart + p.p_filesz, memEnd = segStart + p.p_memsz;
    if (memEnd > fileEnd) {
      uintptr_t zeroPageEnd = pageEnd(fileEnd);
      if (p.p_filesz) memset((void*)fileEnd, 0, std::min(zeroPageEnd, memEnd) - fileEnd);
      uintptr_t anonStart = p.p_filesz ? zeroPageEnd : pageStart(segStart);
      if (pageEnd(memEnd) > anonStart &&
          mmap((void*)anonStart, pageEnd(memEnd) - anonStart, prot, MAP_PRIVATE | MAP_FIXED | MAP_ANONYMOUS, -1, 0) ==
              MAP_FAILED) {
        close(fd);
        return fail(std::string("cannot map the bss of ") + path), nullptr;
      }
    }
  }
  close(fd);
  for (auto& p : ph) {
    if (p.p_type == PT_DYNAMIC) o->dyn = (const Elf64_Dyn*)(o->bias + p.p_vaddr);
    if (p.p_type == PT_PHDR) o->phdr = (const Elf64_Phdr*)(o->bias + p.p_vaddr);
    if (p.p_type == PT_TLS && p.p_memsz != 0) return fail(std::string(path) + " has thread-local storage"), nullptr;
  }
  if (!o->phdr) {
    for (auto& p : ph)
      if (p.p_type == PT_LOAD && eh.e_phoff >= p.p_offset && eh.e_phoff < p.p_offset + p.p_filesz)
        o->phdr = (const Elf64_Phdr*)(o->bias + p.p_vaddr + (eh.e_phoff - p.p_offset));
  }
  o->phnum = eh.e_phnum;
  o->entry = eh.e_entry ? o->bias + eh.e_entry : 0;
  if (!o->dyn) return fail(std::string(path) + " has no PT_DYNAMIC"), nullptr;

  uintptr_t rela = 0, relaSz = 0, jmprel = 0, pltSz = 0, relr = 0, relrSz = 0;
  uintptr_t init = 0, initArr = 0, initArrSz = 0, preArr = 0, preArrSz = 0;
  for (const Elf64_Dyn* d = o->dyn; d->d_tag != DT_NULL; d++) {
    uint64_t v = d->d_un.d_val;
    switch ((uint64_t)d->d_tag) {
      case DT_SYMTAB: o->syms = (const Elf64_Sym*)(o->bias + v); break;
      case DT_STRTAB: o->strs = (const char*)(o->bias + v); break;
      case DT_GNU_HASH: o->gnu = (const uint32_t*)(o->bias + v); break;
      case DT_HASH: o->sysv = (const uint32_t*)(o->bias + v); break;
      case DT_RELA: rela = o->bias + v; break;
      case DT_RELASZ: relaSz = v; break;
      case DT_JMPREL: jmprel = o->bias + v; break;
      case DT_PLTRELSZ: pltSz = v; break;
      case DT_RELR: case kAndroidRelr: relr = o->bias + v; break;
      case DT_RELRSZ: case kAndroidRelrSz: relrSz = v; break;
      case DT_INIT: init = o->bias + v; break;
      case DT_INIT_ARRAY: initArr = o->bias + v; break;
      case DT_INIT_ARRAYSZ: initArrSz = v; break;
      case DT_PREINIT_ARRAY: preArr = o->bias + v; break;
      case DT_PREINIT_ARRAYSZ: preArrSz = v; break;
      case DT_REL: case kAndroidRel: case kAndroidRela: case kAndroidRelSz: case kAndroidRelaSz:
        return fail(std::string(path) + " uses REL or Android packed relocations, which aload does not support"),
               nullptr;
      default: break;
    }
  }
  if (!o->syms || !o->strs) return fail(std::string(path) + " has no dynamic symbol table"), nullptr;

  std::vector<std::string> missing;
  if (relr) relocateRelr(o, (const uint64_t*)relr, relrSz / sizeof(uint64_t));
  if (rela && !relocateRela(o, (const Elf64_Rela*)rela, relaSz / sizeof(Elf64_Rela), &missing)) return nullptr;
  if (jmprel && !relocateRela(o, (const Elf64_Rela*)jmprel, pltSz / sizeof(Elf64_Rela), &missing)) return nullptr;
  if (!missing.empty()) {
    std::string m = std::string(path) + " imports symbols aload does not provide (add them to aload_syms.h):";
    for (auto& s : missing) m += " " + s;
    return fail(m), nullptr;
  }
  for (auto& p : ph) {
    if (p.p_type != PT_LOAD) continue;
    uintptr_t segStart = o->bias + p.p_vaddr;
    mprotect((void*)pageStart(segStart), pageEnd(segStart + p.p_memsz) - pageStart(segStart), protOf(p.p_flags));
  }
  g_objs.push_back(o);
  // Constructors, as bionic's linker runs them: preinit (executables), DT_INIT, init array.
  callArray(preArr, preArrSz, g_argc, g_argv, g_envp);
  if (init) ((void (*)())init)();
  callArray(initArr, initArrSz, g_argc, g_argv, g_envp);
  return o;
}

}  // namespace

extern "C" {

void* al_dlopen(const char* path, int) { return load(path); }

void* al_dlsym(void* h, const char* name) {
  if (!h) return nullptr;
  Obj* o = (Obj*)h;
  const Elf64_Sym* s = findDefined(o, name);
  if (!s) {
    g_err = std::string(name) + " not found in " + o->path;
    return nullptr;
  }
  return (void*)(o->bias + s->st_value);
}

char* al_dlerror() {
  static std::string last;
  if (g_err.empty()) return nullptr;
  last.swap(g_err);
  g_err.clear();
  return (char*)last.c_str();
}

int al_dlclose(void*) { return 0; }

// Unwinding inside a loaded object needs its PT_GNU_EH_FRAME: report the loaded objects
// after this process's own image.
int al_dl_iterate_phdr(int (*cb)(struct dl_phdr_info*, size_t, void*), void* data) {
  int rc = dl_iterate_phdr(cb, data);
  if (rc) return rc;
  for (Obj* o : g_objs) {
    struct dl_phdr_info info;
    memset(&info, 0, sizeof info);
    info.dlpi_addr = o->bias;
    info.dlpi_name = o->path.c_str();
    info.dlpi_phdr = o->phdr;
    info.dlpi_phnum = (ElfW(Half))o->phnum;
    rc = cb(&info, sizeof info, data);
    if (rc) return rc;
  }
  return 0;
}

// What a dynamically linked bionic executable's _start calls once the linker is done
// (crtbegin_dynamic: __libc_init(raw_args, NULL, &main, &structors)).
void al___libc_init(void* rawArgs, void (*)(void), int (*slingshot)(int, char**, char**), void*) {
  long* a = (long*)rawArgs;
  int argc = (int)a[0];
  char** argv = (char**)(a + 1);
  char** envp = argv + argc + 1;
  fflush(nullptr);
  exit(slingshot(argc, argv, envp));
}

int al_run(const char* path, int argc, char** argv, char** envp) {
  g_argc = argc;
  g_argv = argv;
  g_envp = envp;
  Obj* o = load(path);
  if (!o) {
    fprintf(stderr, "aload: %s\n", g_err.c_str());
    return 127;
  }
  if (!o->entry) {
    fprintf(stderr, "aload: %s has no entry point\n", path);
    return 127;
  }
  // A fresh stack laid out as the kernel would: argc, argv, NULL, envp, NULL, auxv end.
  size_t nenv = 0;
  while (envp && envp[nenv]) nenv++;
  size_t stackSize = 8u << 20;
  char* stack = (char*)mmap(nullptr, stackSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (stack == MAP_FAILED) return 127;
  size_t words = 1 + (size_t)argc + 1 + nenv + 1 + 2;
  uintptr_t sp = ((uintptr_t)stack + stackSize - (words + 2) * 8) & ~(uintptr_t)15;
  uint64_t* w = (uint64_t*)sp;
  size_t k = 0;
  w[k++] = (uint64_t)argc;
  for (int i = 0; i < argc; i++) w[k++] = (uint64_t)argv[i];
  w[k++] = 0;
  for (size_t i = 0; i < nenv; i++) w[k++] = (uint64_t)envp[i];
  w[k++] = 0;
  w[k++] = AT_NULL;
  w[k++] = 0;
  fflush(nullptr);
  // _start reads its arguments from sp and never returns (al___libc_init exits).
  __asm__ volatile("mov sp, %0\n\tmov x0, #0\n\tbr %1" ::"r"(sp), "r"(o->entry) : "memory", "x0");
  __builtin_unreachable();
}

}  // extern "C"
