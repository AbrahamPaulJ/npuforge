# Can a phone compile for an older chip? (1 December 2026)

Question (plan item 2a): can a v79/v81 phone build HTP contexts for v69, v73,
v73 with 2 MB VTCM, or v75, so one export serves older chips and newer?

Probe: a tiny two-conv W8A16 graph (QAIRT 2.50), compiled on the S25 Ultra
(SM8750, soc_id 618), every output read with `qnn-context-binary-utility`.
Scripts: the session scratchpad `archprobe/` (not kept in the repo).

| Arm | Result |
|---|---|
| PC (x86 Linux) generator, config v73 / soc 43 | **dspArch 73, socModel 43.** The host honours the config. |
| Phone generator (npuforge's own libs), config v73 | dspArch 79, socModel 69 (repeats the 2026-09-28 finding) |
| Phone generator, FastRPC libs or skels unreachable | `Device Creation failure` |
| `HTP_OFFLINE_PREPARE=1` (string in libQnnHtp.so) | dspArch 79; with no DSP, Device Creation failure |
| `QNN_FORCE_FIREWHEEL_SOCID` = 43, 519, 557, 457, 614 | dspArch 79 every time |
| Own QNN-API program, `QnnDevice_create` with explicit `QNN_DEVICE_CONFIG_OPTION_PLATFORM_INFO` (arch 73/75/69, soc 43/57/36) | dspArch 79 / socModel 69; the platform info is ignored. **Graph VTCM is honoured** (2 MB requested, context says 2). No DSP: `Failed to parse platform config: 14001` |
| QAIRT's aarch64 Ubuntu (glibc) generator, run on the phone through a bundled glibc loader | Reads `/sys/devices/soc0/soc_id`; rejects SoC model 69. With the file hidden by an LD_PRELOAD shim: `No Snapdragon SOC detected`. With a faked id it accepts: it then loads the skel over FastRPC (`Failed to load skel`, `Failed to parse default platform info: 14001`) |

Conclusion: every ARM build of the HTP backend obtains its platform info from
the live DSP and compiles for that arch. Only the x86 backend prepares offline
from the configured arch. The phone can only choose graph options (VTCM,
optimisation level), not the target arch.

Consequences:
- A v79 phone cannot produce v73 or v75 contexts with QAIRT's ARM libraries.
- It can produce **2 MB VTCM contexts for its own arch**, which matters only if
  the phone itself is a 2 MB VTCM chip (SM8635).

Remaining arm (being tried): the x86 generator under x86-64 emulation (box64)
on the phone. The result is recorded below when it is known.

## Result: the x86 generator under box64 on the phone works

Setup: Debian sid `box64` 0.4.3 arm64 (glibc build, dynarec), started through
the bundled Ubuntu noble aarch64 glibc loader (`ld-linux-aarch64.so.1
--library-path`) from `adb shell`. QAIRT 2.50 x86 `qnn-context-binary-generator`,
x86 `libQnnHtp.so` (101.6 MB, the only HTP library the x86 host run loads),
`libQnnHtpNetRunExtensions.so`, and x86 `libc++`, `libc++abi`, `libunwind`,
`libatomic`, `libstdc++`, `libgcc_s` from WSL, found via
`BOX64_LD_LIBRARY_PATH`. box64 wraps libc/libm/libpthread/libdl/librt natively
and emulates the rest. No DSP access is involved; no root.

| Model, config | Phone (box64) | PC (WSL, i5-13420H, native x86) |
|---|---|---|
| tiny, v73 / soc 43 | dspArch 73, socModel 43, vtcm 8; **md5 identical to the PC build**; 2.8 s, peak RSS 541 MB | 0.24 s, 82 MB |
| tiny, v75 / soc 57 | dspArch 75, socModel 57; 2.8 s | |
| tiny, v69 / soc 36 | dspArch 69, socModel 36; 2.0 s | |
| tiny, v73 / soc 43, vtcm 2 | dspArch 73, socModel 43, vtcmSize 2; 2.8 s | |
| 24-conv 320-ch W8A16 test graph, v73 | md5 identical to the PC build; 2.9 to 3.1 s, 0.66 to 0.71 GB | 2.9 to 3.6 s, 0.26 GB |
| SD1.5 VAE decoder (`qnn_vae_decoder_249` x86 lib), v73 / soc 43 | dspArch 73, socModel 43; **md5 identical to the PC build** (60.1 MB); **56 s, peak RSS 2.29 GB** | 81 s, 1.81 GB |

So the phone, emulating, honours the configured arch exactly like the PC and
produces byte-identical contexts. On the S25 Ultra the emulated compile of a
real graph was faster than this PC's native one (56 s against 81 s); the cost is
about 2.5 s of startup and about 0.5 GB more peak memory. The phone was in use
(about 0.2 to 1.3 GB free, swap active) and the run finished anyway. Repeat
runs of the same config are byte-identical.

Not measured: an SD1.5 UNet (the phone's native ARM compile peaks near 4.8 GB;
add about 0.5 GB for box64), and anything inside an app process. In an app,
box64 and the glibc loader would have to ship as `jniLibs` (exec from app data
is blocked for targetSdk 29 and later), and the app seccomp filter and
SELinux execmem rules for box64's dynarec are untested. The app would also need
x86 builds of whatever it feeds the backend (x86 model libs or an x86 build of
its own converter), since the whole process is x86.

Shipping size: box64 binary 28.4 MB (Debian generic build), aarch64 glibc
2.8 MB, x86 generator 7.4 MB, x86 `libQnnHtp.so` 101.6 MB, x86 runtime libs
about 4.5 MB; the bundle compresses to 56 MB. Licences: box64 MIT, glibc LGPL,
LLVM libc++/libunwind Apache 2.0 with LLVM exception, libstdc++/libgcc_s GPL with
the runtime exception; redistribution of QAIRT's x86 `libQnnHtp.so` in an APK is
a NOTICE question (the ARM HTP libs are already shipped).
