#!/bin/bash
# Build the native tools npuforge-pc runs (Linux x86_64 host; WSL is fine).
#
#   x86_64:           tplconv, componentconv        the app's weight writers, same source and
#                                                    flags as the APK (-O2 -ffp-contract=off)
#   x86_64:           libgraphrec_replay_x86.so      QAIRT's x86 generator replays a recording
#   aarch64, static:  graphrec_record                runs the APK's ARM template lib (through
#                                                    aload) and records its graph with weights
#                     aload_run                      runs an APK executable (pack checks)
#
# The two aarch64 tools are static bionic executables built with the Android NDK; they run
# on the PC under qemu-aarch64 user mode (docs/PC.md, "How it works").
#
# Needs: g++ (C++17), QNN_SDK_ROOT (QAIRT 2.50.0.260828, for the QNN headers only),
# ANDROID_NDK_ROOT (r27c was used). Output: $OUT (default pc/build/bin).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
: "${QNN_SDK_ROOT:?set QNN_SDK_ROOT to the QAIRT 2.50.0.260828 root}"
: "${ANDROID_NDK_ROOT:?set ANDROID_NDK_ROOT to the Android NDK root (r27c)}"
OUT=${OUT:-$HERE/build/bin}
mkdir -p "$OUT"
NDK=$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin
CXX=${CXX:-g++}

# ⚠ -ffp-contract=off is what keeps LoRA arithmetic identical to the phone and to the
# Python reference (CLAUDE.md). The C++ runtime is linked in; glibc stays the host's (the
# QAIRT x86 files need glibc 2.34 or later anyway).
"$CXX" -O2 -std=c++17 -ffp-contract=off -static-libstdc++ -static-libgcc -pthread \
  "$REPO/native/tplconv.cpp" -o "$OUT/tplconv"
"$CXX" -O2 -std=c++17 -ffp-contract=off -static-libstdc++ -static-libgcc -pthread \
  "$REPO/native/componentconv.cpp" -o "$OUT/componentconv"

"$CXX" -O2 -std=c++17 -Wall -I"$QNN_SDK_ROOT/include/QNN" -I"$REPO/native/graphrec" \
  -shared -fPIC -fvisibility=hidden -static-libstdc++ -static-libgcc \
  -o "$OUT/libgraphrec_replay_x86.so" "$REPO/native/graphrec/graphrec_replay.cpp"

# aarch64, static bionic. graphrec_record.cpp is the app's recorder, unchanged; its dlopen
# family is redirected to aload, which loads the Android template lib into this process.
AFLAGS="-O2 -static -Wall"
"$NDK/aarch64-linux-android31-clang" -O2 -fno-builtin -w -c "$HERE/native/aload_syms.c" -o "$OUT/aload_syms.o"
"$NDK/aarch64-linux-android31-clang++" $AFLAGS -std=c++17 -c "$HERE/native/aload.cpp" -o "$OUT/aload.o"
"$NDK/aarch64-linux-android31-clang++" $AFLAGS -std=c++17 \
  -I"$QNN_SDK_ROOT/include/QNN" -I"$REPO/native/graphrec" -I"$HERE/native" \
  -include aload.h -Ddlopen=al_dlopen -Ddlsym=al_dlsym -Ddlerror=al_dlerror -Ddlclose=al_dlclose \
  "$REPO/native/graphrec/graphrec_record.cpp" "$OUT/aload.o" "$OUT/aload_syms.o" \
  -static-libstdc++ -o "$OUT/graphrec_record"
"$NDK/aarch64-linux-android31-clang++" $AFLAGS -std=c++17 -I"$HERE/native" \
  "$HERE/native/aload_run.cpp" "$OUT/aload.o" "$OUT/aload_syms.o" -static-libstdc++ -o "$OUT/aload_run"
rm -f "$OUT/aload.o" "$OUT/aload_syms.o"
ls -la "$OUT"
