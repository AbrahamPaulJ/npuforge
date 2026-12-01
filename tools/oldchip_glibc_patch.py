"""Patch the aarch64 glibc of the older-chip bundle for Android's app seccomp filter.

An Android app process, and everything it starts, runs under a seccomp filter that
answers syscalls bionic never makes with SIGSYS. glibc 2.39 makes two of them:
set_robust_list (99) and rseq (293). In the main thread ulexec's SIGSYS handler turns
them into ENOSYS, which glibc tolerates. But glibc's new threads call set_robust_list
in start_thread while every signal is still blocked, and a seccomp SIGSYS that arrives
blocked kills the process (exit 159) before any handler can run.

This rewrites the `svc #0` that follows each `mov x8, #99` / `mov x8, #293` into
`mov x0, #-38` (-ENOSYS), the answer glibc already handles: no robust futex list
(nothing in the QNN compiler uses robust mutexes) and no rseq. The same approach as
Termux's glibc packages. The expected number of sites is checked so a different glibc
build fails loudly instead of half-patched.

Usage: python3 -I oldchip_glibc_patch.py <libc.so.6> <ld-linux-aarch64.so.1>  (in place)
"""
import struct
import sys

SVC0 = 0xD4000001
MOVN_X0_37 = 0x928004A0  # mov x0, #-38
MOV_X8 = {99: 0xD2800C68, 293: 0xD28024A8}
# (set_robust_list, rseq) sites per file for Ubuntu glibc 2.39-0ubuntu8.12 arm64
EXPECTED = {"libc.so.6": (2, 1), "ld-linux-aarch64.so.1": (1, 1)}


def patch(path: str) -> tuple:
    data = bytearray(open(path, "rb").read())
    words = len(data) // 4
    found = {99: 0, 293: 0}
    for i in range(words):
        w = struct.unpack_from("<I", data, i * 4)[0]
        for nr, mov in MOV_X8.items():
            if w != mov:
                continue
            for j in range(i + 1, min(i + 9, words)):
                if struct.unpack_from("<I", data, j * 4)[0] == SVC0:
                    struct.pack_into("<I", data, j * 4, MOVN_X0_37)
                    found[nr] += 1
                    break
    open(path, "wb").write(data)
    return found[99], found[293]


def main() -> int:
    for path in sys.argv[1:]:
        name = path.replace("\\", "/").rsplit("/", 1)[-1]
        got = patch(path)
        want = EXPECTED.get(name)
        print(f"{name}: set_robust_list sites {got[0]}, rseq sites {got[1]}")
        if want is not None and got != want:
            print(f"{name}: expected {want}; glibc build changed, review the patch", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
