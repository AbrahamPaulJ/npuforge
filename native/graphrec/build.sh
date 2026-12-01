#!/bin/bash
# Build graphrec (Linux/WSL host):
#   out/graphrec_record              aarch64 Android recorder (runs an ARM model lib against a fake QNN interface);
#                                    the app ships it as jniLibs/arm64-v8a/libgraphrec_record.so (docs/BUILD.md)
#   out/libgraphrec_replay_arm.so    aarch64 Android replay model lib (for the on-device generator)
#   out/libgraphrec_replay_x86.so    x86_64 Linux replay model lib (for QAIRT's x86 generator, natively or under box64)
#   out/graphrec_record_x86          x86_64 Linux recorder (records x86 model libs; host checks)
# Needs QNN_SDK_ROOT (QAIRT 2.50.0.260828) and ANDROID_NDK_ROOT (r27c), plus a host g++.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
: "${QNN_SDK_ROOT:?set QNN_SDK_ROOT to the QAIRT root}"
: "${ANDROID_NDK_ROOT:?set ANDROID_NDK_ROOT to the NDK root}"
NDK=$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin
OUT=${OUT:-$HERE/out}; mkdir -p "$OUT"
INC="-I$QNN_SDK_ROOT/include/QNN -I$HERE"
FLAGS="-O2 -std=c++17 -Wall"
# Android outputs: 16 KB ELF alignment, like the app's other native executables.
PAGE="-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384"
$NDK/aarch64-linux-android31-clang++ $FLAGS $PAGE $INC -o "$OUT/graphrec_record" "$HERE/graphrec_record.cpp" -ldl -static-libstdc++
$NDK/aarch64-linux-android31-clang++ $FLAGS $PAGE $INC -shared -fPIC -fvisibility=hidden \
  -o "$OUT/libgraphrec_replay_arm.so" "$HERE/graphrec_replay.cpp" -static-libstdc++
g++ $FLAGS $INC -shared -fPIC -fvisibility=hidden \
  -o "$OUT/libgraphrec_replay_x86.so" "$HERE/graphrec_replay.cpp" -static-libstdc++ -static-libgcc
g++ $FLAGS $INC -o "$OUT/graphrec_record_x86" "$HERE/graphrec_record.cpp" -ldl
ls -la "$OUT"
