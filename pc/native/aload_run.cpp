// aload_run: run an NDK-built aarch64 PIE executable (for example the APK's
// libtplconv.so or libcomponentconv.so) on a PC under qemu-aarch64:
//
//   qemu-aarch64 aload_run <android-executable> [args...]
//
// pc/verify_packs.sh uses it to produce reference packs with the app's own converters.
#include <stdio.h>

#include "aload.h"

extern char** environ;

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s <android-aarch64-executable> [args...]\n", argv[0]);
    return 2;
  }
  return al_run(argv[1], argc - 1, argv + 1, environ);
}
