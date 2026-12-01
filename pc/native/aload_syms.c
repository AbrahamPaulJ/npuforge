/* The import table aload binds against (aload_syms.h). Deliberately includes no headers:
 * every symbol is declared as an opaque object only to take its address, which is all a
 * GOT or PLT slot needs. Built with -fno-builtin so the compiler does not compare these
 * declarations with its own idea of malloc or memcpy. */
#define X(n) extern char n;
#define O(n) extern char al_##n;
#include "aload_syms.h"
#undef X
#undef O

struct al_sym {
  const char* name;
  void* addr;
};

#define X(n) {#n, (void*)&n},
#define O(n) {#n, (void*)&al_##n},
const struct al_sym al_syms[] = {
#include "aload_syms.h"
    {0, 0},
};
#undef X
#undef O
