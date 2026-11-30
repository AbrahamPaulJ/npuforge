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

## Result: graph recorder and replayer (graphrec)

Goal: compile npuforge's existing ARM template libs with the x86 backend, which
cannot load them. Sources: `native/graphrec/` (not wired into the app).

- `graphrec_record` (aarch64 Android) dlopens a model lib and calls
  `QnnModel_composeGraphs` with a fake QNN interface. It records `graphCreate`,
  `tensorCreateGraphTensor`/`tensorCreateContextTensor` (assigns ids and writes them
  back), `backendValidateOpConfig` (returns success, kept as a per-node flag) and
  `graphAddNode`, in call order, streaming static bytes to the file as they arrive.
  Every other slot logs its name and returns NOT_SUPPORTED. Template libs read their
  pack from `QNN_TPL_PACK` as usual.
- `libgraphrec_replay_{x86,arm}.so` is itself a model lib. Given to the stock
  `qnn-context-binary-generator --model`, its `QnnModel_composeGraphs` maps
  `$GRAPHREC_FILE` and reissues the calls against the real backend. Backend
  extensions, `htp_config.json` (vtcm_mb, O, dsp_arch, soc_model), device creation,
  finalize and getBinary are therefore the generator's own; graph configs are matched
  by graph name as in QnnModel. Names, dims, encodings and static data point into the
  mapping; pages of large static tensors are dropped after creation.
- Format `QGRREC01`: GRAPH, TENSOR (metadata, then static data 64-byte aligned), NODE
  (params, inputs, outputs; a node tensor refers to its creation record when metadata
  and data pointer match), END with counts. Tensor v1 and v2; encodings undefined,
  scale-offset, axis-scale-offset, bw-scale-offset, bw-axis-scale-offset, block,
  blockwise-expansion; string scalars.

### Tiny two-conv graph (QAIRT 2.50, W8A16)

Recorded on the phone from the ARM lib: 13 tensors, 2 nodes, 76,496 bytes, 0.26 s,
3 MB. The file is byte-identical to the recording of the x86 build made on the PC.
Replayed on the PC with the x86 generator for v73 / soc 43: **md5 identical to the
direct x86 build** (`24fc441b`) and to a second direct build; dspArch 73, socModel
43, vtcm 8; 0.39 s, 80 MB.

### SD1.5 VAE decoder template (from the installed APK)

Pack: the app's `libtplconv.so` with `assets/components_sd15/vae_decoder`, fed the
fp16-fix SDXL VAE renamed to checkpoint keys (same architecture as the SD1.5 VAE; the
phone was on mobile data, so no SD1.5 VAE was pushed). The weights are therefore not
an SD1.5 VAE: a compile test, not an image. Pack 98,990,848 bytes, 2.4 s.

Record: 435 tensors (all with undefined encoding, a float graph), 174 nodes,
94.4 MB static, recording 99,109,456 bytes, 0.6 s, peak RSS 101 MB. Re-recording
gives the same md5. No unexpected interface calls.

On-device generator (dspArch 79, socModel 69), original lib + pack against replay,
peak RSS 1,753 to 1,755 MB direct and 1,663 to 1,666 MB replay:

| Run | Direct | Replay |
|---|---|---|
| 1 | 40.1 s, `cc58416f` (110,436,464 B) | 71.8 s, `cc58416f`: **identical** |
| 2 | 75.5 s, `32ba92f0` (110,436,464 B) | 62.0 s, `6e06ad13` (110,436,464 B, 8,471,841 bytes differ) |
| 3 | 65.6 s, `4427a073` (110,432,368 B); 43.0 s, `32ba92f0` | 47.0 s, `fc5d3f2c` (110,420,080 B) |

The on-device compile of this graph is not deterministic: four direct compiles of
the original lib gave three different files in two sizes. This is more than the
about 2 bytes measured between UNet compiles. The replay matched a direct compile
exactly once and otherwise varies the same way. Wall times varied 40 to 76 s for the
same direct compile (phone in use).

x86 generator under box64 on the phone, replay lib, same recording:

| Config | Result |
|---|---|
| v73 / soc 43 | **dspArch 73, socModel 43, vtcm 8**; 110,055,552 B; 69.9 s, peak RSS 2,046 MB |
| v79 / soc 69 | dspArch 79, socModel 69; 110,305,408 B (no on-device compile had this size); 101.7 s, 2,068 MB |

MemAvailable stayed at 2.8 GB or more during every phone run.

### UNet-scale check on the PC (x86 only)

No 2.50 x86 UNet lib exists here, so the QAIRT 2.49 ControlNet-input SD1.5 UNet
x86 lib (`qnn_control_unet_arcontrol_249`, 874.6 MB, embedded weights) was used.
Record: 8,991 tensors (1,732 axis-scale-offset, 4,299 scale-offset, 2,960 undefined),
3,634 nodes, 821 MB static, recording 866,468,192 bytes, 2.2 s, 854 MB peak.
x86 generator, v73 / soc 43: replay 299.7 s, peak 3.90 GB; direct 250.5 s,
5.87 GB; **both 880,832,000 bytes, md5 identical** (`4e160c93`), dspArch 73,
socModel 43, one graph output.

x86-64 trap found on the way: `QnnModel_composeGraphs` takes the interface struct by
value, and x86-64 copies it onto the stack, so a lib built with an older
`QnnInterface.h` (2.49: 72 slots, 2.50: 75) reads `debug` and the log arguments at its
own offsets. With the recorder's 75-slot struct the 2.49 lib read `debug` as true and
composed every activation as a graph output (3,634 outputs); the replay of that
recording then failed in finalize ("graph requires estimated allocation of 8591105 KB,
limit is 3670016 KB"). `GRAPHREC_IFACE_SLOTS=72` passes the lib's own size. AArch64
passes a struct this large by reference, so ARM recordings are unaffected. The stock
2.50 generator composed the 2.49 x86 VAE lib with one graph output (the VAE row in
the box64 table above), so that measurement stands.

### Not done, limits

- SD1.5 UNet template on the phone: needs a 2 GB SD1.5 checkpoint pushed; the phone
  was on mobile data (`wifi_on` 0) and has no SD1.5 checkpoint in shared storage.
  The axis-scale-offset path is so far exercised only by the PC UNet check.
- Not implemented: `graphCreateSubgraph` and all other slots (NOT_SUPPORTED, logged);
  vector, float-block, mapped, microscaling and array-of encodings, memhandle tensors
  and op config versions other than 1 stop the recorder with a message. Graph configs
  seen at record time are counted, not stored (the recorder passes none). Context
  tensors are implemented but untested.

Consequence: the recording is an arch-neutral intermediate. A phone can record a
template plus pack in under a second and compile it for another arch through box64
and the x86 backend, without an x86 build of the model lib or of `tplconv`. Added
size: `libgraphrec_replay_x86.so` 355 KB, `graphrec_record` 590 KB. Untested inside
an app process.
