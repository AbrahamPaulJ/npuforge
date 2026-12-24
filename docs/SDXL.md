# SDXL on-device INT8 conversion

SDXL UNet weight conversion, QNN compilation, ZIP import and image generation
completed on a Samsung Galaxy S25 Ultra (SM-S938B, SM8750, HTP v79) on
2026-09-15. The current configuration is O=3 with source-destructive memory
reuse disabled. SD1.5 retains its separate template and conversion path.

The current app converts checkpoint-owned CLIP-L and CLIP-G as well as the
UNet, and builds the VAE encoder and decoder on the phone from the fp16-fix
VAE (not the checkpoint's; [SDXL components](SDXL-COMPONENTS.md)). The latest
test APK received a successful field report after allocator, workspace and LoRA
compatibility fixes. No post-fix per-device logs accompanied that confirmation.

[SDXL investigation](SDXL-INVESTIGATION.md) records the Pony CLIP-only and
full-component Illustrious results, historical Vivo/Nubia failures and the
changes addressing them. These results do not establish universal device or
checkpoint compatibility.

## Phone measurements, 1 December 2026

S25 Ultra (SM8750, v79), npuforge 1.0.12-preview built from `f43af7f` (VAE
built on the phone), WAI-REALISM-Illustrious v1.0 (SHA-256 `1e6eb29c...`),
text-to-image, epsilon, Nightmare Mobile 1.6.359
([notes/2026-12-01-phone-tests.md](../notes/2026-12-01-phone-tests.md) §2). The
phone was fast charging from 11 %, thermally throttled at times and in use by
its owner, so the times are not an idle-phone benchmark.

| Stage | Time | Peak RSS | Storage heap peak |
|---|---|---|---|
| Copy checkpoint, check | 16.0 s | | |
| CLIP-L and CLIP-G | 18.9 s | | |
| SDXL VAE source download (334.6 MB) | 58.4 s | | |
| VAE encoder weights + compile | 0.7 s + 349.5 s | 3.03 GiB | 3,948 MiB |
| VAE decoder weights + compile | 1.3 s + 870.9 s | 4.06 GiB | 7,077 MiB |
| UNet weights (tplconv) | 210.8 s | 5.03 GiB | |
| UNet compile | 2,083.7 s (34.7 min) | 5.87 GiB | 12,640 MiB |
| Save zip | 15.0 s | | |
| **Total** | **3,627.8 s (60 min 28 s)** | | |

Lowest MemAvailable 2.19 GiB, lowest swap free 9.34 of 12 GiB, lowest free
storage 8.8 GiB. Export 3,913,466,591 B: `unet.bin` 2,657,755,360 B, phone-built
`vae_decoder.bin` 153,706,608 B and `vae_encoder.bin` 102,807,720 B, all
dspArch 79 / socModel 69 / 8 MB VTCM, float32 I/O.

**Why the UNet compile took 34.7 min is not known.** A whole plain SDXL
conversion recorded in September took 437 s at O=3; the compiler kept about
10 cores busy when sampled at 29 min and nothing in the report points at a
failure. A repeat on an idle, cool phone will separate the template from the
conditions.

Renders (1024 x 1024, 28 steps, CFG 6): UNet calls 572 to 791 ms (two per
step), 42 to 50 s per render once warm (the first three, with the model load
and a hotter phone, 74 to 91 s). VAE decode 1.6 to 2.5 s with the phone-built
decoder, 1.2 to 1.3 s with Mr.J's. With Mr.J's decoder the renders show the
grey dots testers reported; with the phone-built decoder they do not
([SDXL components](SDXL-COMPONENTS.md#validation)).

## Historical compiler-configuration results

These runs predate checkpoint-owned component conversion. Checkpoint: `mopMixtureOfPerverts_instaV1`. Shared VAE source:
`madebyollin/sdxl-vae-fp16-fix`, already converted with QAIRT 2.50.

| Run | Conversion measurement | Generation |
|---|---|---|
| O=1, reuse disabled | Compiler exited 0; approximately 254 seconds compiling only | 20 seconds |
| O=3, reuse disabled | User reported 437 seconds total conversion | 15 seconds |

Both screenshots show QNN, 1024 × 1024, 8 steps, CFG 1, LCM and Karras, with
recognizable generated images. Seeds differ: O=1 used 3445391806; O=3 used
2262025881. The observed generation time fell by 25%, but these are individual
runs, not a controlled repeated benchmark. Total conversion and compiler-only
times must not be compared as the same measurement.

During O=3 conversion the user observed 41% phone RAM usage. This is a snapshot,
not peak RAM. The O=1 allocator log peaked at 11,220 MiB of storage-backed
allocations; that is allocated file backing, not resident RAM. No continuous
peak-RAM measurement was captured for either successful run.

## Model contract and checkpoint components

- UNet uses W8A16: INT8 weights, 16-bit activations, no INT4 overrides.
- Batch one; four-channel 128 × 128 latents for 1024 × 1024 images.
- Masked 231-token conditioning, identified by `qnn_context.txt` containing
  `231_masked_v1`; output also carries the `SDXL` marker.
- QAIRT 2.50.0.260828, 8 MB VTCM, burst profile; the config names v75 /
  soc_model 57, but an on-phone compile builds for the phone's own arch
  ([LIMITS.md](LIMITS.md), checked 28 September 2026).
- New conversions write checkpoint-owned MNN CLIP-L/CLIP-G and embeddings.
  The VAE is not the checkpoint's: the stock SDXL VAE overflows in HTP's FP16
  arithmetic (black images), so the encoder/decoder are compiled on the phone,
  once, from `madebyollin/sdxl-vae-fp16-fix` through the same VAE templates and
  cached ([LIMITS.md](LIMITS.md), checkpoint components). Up to 1.0.12 they
  were Mr.J's precompiled v75 contexts, which fail on v73 phones and cause the
  grey dots in dark details.
- CLIP-L stores FP16 weights; CLIP-G uses the verified MNN INT8 representation.
  VAE graph arithmetic on HTP is FP16, with float32 planar external tensors.
  This does not establish compatibility with VAEs requiring float32 arithmetic.

The historical successful phone exports used shared components and were about
3.5 GB. The expanded component pipeline now has a successful user-reported
Illustrious text-to-image result; image-to-image still needs validation. Legacy shared-component backups are
retained but are not inputs to new SDXL conversions. See
[component conversion and authoring](SDXL-COMPONENTS.md).

### Pony CLIP-only test: reported success, 16 September 2026

The diagnostic `v6-Pony-CLIP-test.zip` received a successful phone report. This diagnostic package
replaced seven CLIP files with Pony's checkpoint-owned weights: `clip.mnn`,
`clip_2.mnn`, `clip_2.mnn.weight`, both token-embedding files and both
position-embedding files. SHA-256 checks verified that its UNet, VAE encoder and
decoder, tokenizer and model markers match the exact baseline phone export.

This supports shared CLIP substitution as the cause of this Pony failure.
The local exporter passed strict checkpoint loading, reference-encoder
comparisons and host MNN checks using the emitted embedding files. It preserves
the existing FP16 CLIP-L and INT8 CLIP-G formats and runtime padding behavior.
Native on-phone component conversion is implemented separately from this
diagnostic and was subsequently tested with Illustrious, below. Device
compilation and adapter coverage remain separate evidence; see
[the investigation](SDXL-INVESTIGATION.md) for current status.

### Full-component Illustrious test: reported success, 16 September 2026

A successful full app conversion of `waiIllustriousSDXL_v170` was reported,
with a recognizable generated image. The supplied screenshot records
1024 × 1024, 30 steps, CFG 7, seed 418928922 and 45.8 seconds on NPU. This
supports conversion and text-to-image for this checkpoint; it does not isolate
CLIP versus VAE effects or establish compatibility with every derivative.
No conversion timing or peak-memory measurement was supplied. Other derivatives
and image-to-image remain to be validated.

## Why earlier compilation ran out of memory

Repeated native aborts occurred along this preparation path:

```text
GraphPrepare::sequencing_stage
  -> link_source_destructive_operands
  -> FancyAllocator::allow_tensor_overlap
  -> FancyAllocator::link_blocks
  -> hash-table rehash / vector growth
  -> operator new -> libc / Scudo
```

Disassembly matched the table layout and growth to the supplied SDK's
`HTP/core/minihash.h`: eight-byte block-ID entries, with old and new storage
coexisting during rehash. This identified memory-reuse bookkeeping at the
failing allocation, not a convolution activation buffer. The exact failed
request size was not captured, and this does not prove every allocation in
that stage is excessive or that the SDK has a general algorithmic defect.

Reducing O=3 to O=2 and O=1 alone did not resolve failures. Foreground service
priority did not prevent allocation failure either. A 64 KiB file-backed
allocator alone also failed in the same linking path.

The successful configuration in `app/src/main/assets/template_sdxl/htp_config.json`
keeps O=3 and sets:

```json
"finalize_config": {
  "source_destructive_ops": 0,
  "source_destructive_custom_ops": 0
}
```

The SDK documents the generic `finalize_config` key/value interface. These two
specific option names were found in the supplied binary, not documented as
public settings. Source-destructive operations permit input/output memory reuse.
The configuration was present on the successful O=1 phone run; with the same
settings retained, the user completed O=3 conversion and generation. This is
end-to-end evidence for this configuration, not a trace proving every internal
option branch or compatibility with another SDK revision. Disabling reuse may
increase inference memory; its isolated cost has not been measured.

## Storage-backed compiler allocations

`native/compiler_heap.c` is preloaded into SDXL compiler subprocesses,
including their VAE and UNet compilation stages, and into the SD1.5 UNet
compiles on phones reporting under 10 GiB ([LIMITS.md](LIMITS.md)). It hooks C and C++ allocation
APIs and backs ordinary allocations with unlinked, preallocated files using
`MAP_SHARED`, except for an optional anonymous share (below). Direct SDK
mappings and GPU/NPU-owned buffers are outside this interception path.

The kernel can reclaim and reload file-backed pages. This requires free storage
and incurs I/O; it does not create physical RAM or eliminate allocation failures.

Storage need, measured on the S25 Ultra (2026-12-01): heap files peaked at
12,640 MiB for the UNet compile, 7,077 MiB for the VAE decoder and 3,948 MiB for
the encoder. Each storage-backed compile now checks free space first (SDXL UNet
14 GB, SDXL VAE 8 GB; `Converter.heapStorageNeed`); the earlier check asked for
about 1.3 GB.

Flash writes are the open cost. File-backed heap pages are ordinary dirty page
cache, which the phone writes back within seconds, and the compiler churns its
memory: an SDXL UNet compile on the S25 Ultra wrote 309.7 GB in 36.6 min in the
app ([notes/2026-12-01-phone-tests-3.md](../notes/2026-12-01-phone-tests-3.md))
and 300.2 GB in 1,196 s from the shell, against a 12,640 MiB heap peak. Most of
it is scratch: in 10 min the compiler allocated 152 GB in blocks over 1 MiB and
freed 143.7 GB of it within a second, with about 8 GB live. A shell compile of an
Anima DiT part at 1024 px (not an app feature) wrote 637 GB in 42 min before it
was stopped ([notes/2026-12-01-phone-tests-2.md](../notes/2026-12-01-phone-tests-2.md)).

Anonymous share (`QNN_COMPILER_HEAP_ANON_MIB`, `QNN_COMPILER_HEAP_SLAB_ANON_MIB`,
`QNN_COMPILER_HEAP_PUNCH`; unset = every mapping on files): mappings stay
anonymous (RAM and compressed swap) up to the budget, slabs up to their own cap,
and only the rest is file-backed. With 6,000 MiB (4,000 for slabs) the UNet
compile wrote 24.6 to 24.9 GB by 400 s of compiler CPU against 164.2 GB for all
files, and reached the last phase in 600 s with 46.5 GB written (all files:
1,090 s, 278.8 GB). **No compile with a share has finished**: on the in-use
phone each was stopped by the shell test's 1.5 GB MemAvailable guard when the
last phase takes about 2 GB outside the heap, so the output has not been
compared. The plain allocator (no preload) hit the same guard at 55 s.
A 4,000 MiB share wrote nearly as much as all files, and two runs vanished at
about 460 s without an exit record, most likely killed with adb's own process
group when adbd restarted (inferred; an in-app compile is not in it). Measurements and the per-variant table:
[notes/2026-12-01-heap-writes.md](../notes/2026-12-01-heap-writes.md). The app
has the plan (`Converter.heapPlan`, MemTotal minus 5 GiB, retry with all files
after a kill) but keeps it off (`HEAP_RAM_SHARE = false`), so its compiles are
all on files as before. A preview built with `-PheapRamTest=true`
([BUILD.md](BUILD.md)) turns it on for a test, without the retry.
Every tool run's bytes written and read are in the conversion report
("Storage I/O of ...").

The current allocator handles three size ranges:

- Requests below 8 KiB use 32 small-object size classes, starting at 16 bytes,
  in shared 8 MiB slabs. Compact slot metadata, recycled slots and an address
  index avoid per-object mappings. At most one empty slab per small size class
  is retained; additional empty slabs are released.
- Blocks from 8 KiB through 1 MiB share 8 MiB backing slabs and metadata.
  Empty slabs release their mappings and backing.
- Requests outside the supported pooling size/alignment classes use individual
  mappings.

Each slab or mapping is anonymous or file-backed when it is created, by the
budget above; freed blocks reuse their slab's backing. `QNN_COMPILER_HEAP_PUNCH=1`
drops the pages of freed file-backed pooled blocks (`MADV_REMOVE`); it made no
measurable difference to the UNet compile's writes. A summary line every 60 s and
at exit gives allocation totals per range, lifetimes of freed blocks and peaks by
backing.

Indexed ownership lookup uses 4,096 buckets. Process exit releases remaining
unlinked backing files. The build must preserve `-fno-builtin` and the `LIBC`
symbol versions in `compiler_heap.map`.

The earlier allocator left requests below 8 KiB with libc/Scudo. Vivo reports
reached exactly 65,530 mappings, mostly Scudo secondary allocations, despite
having ample advertised RAM. A later Nubia native trace identified a failing
40-byte C++ allocation. Small-object pooling addresses that remaining path.
In a host stress test, 300,000 live 40-byte objects used three backing slabs;
total process mappings rose from 48 to 54. Host behavior does not by itself
establish successful compilation on every phone.

A subsequent test APK 2 failure occurred during VAE decoder compilation, before
UNet LoRA merging. The compiler reported `openat` ENOENT for a backing file in
`cache/work/vae_decoder`, with only 1,136 mappings and ample available storage.
A host reproduction matched this failure after deleting an allocator's open
backing directory. Active files now live in
`noBackupFilesDir/conversion-work`, outside reclaimable cache, and are explicitly
cleaned by the service. The report cannot identify who removed the original
cache directory. [Android app-specific storage](https://developer.android.com/training/data-storage/app-specific)

The latest test build received a successful report after this workspace change
and the LoRA compatibility fix. Per-device post-fix logs and continuous memory
measurements remain outstanding. See
[the investigation](SDXL-INVESTIGATION.md) for the complete evidence sequence.

Historical profiling also found that a linear ownership list consumed 93.71%
of sampled CPU time in `free`; indexing reduced it to 1.07% in a later short
sample. These are profile samples, not end-to-end speed benchmarks.

## Template preparation and reproducibility

The template was authored once on a workstation; converting a user's checkpoint
uses the existing recipe and performs weight conversion and QNN compilation on
the phone. No workstation conversion is required per checkpoint.

The template has 19,464 pack entries: 9,060 mapped entries, 7,800 injected zero
biases and 2,604 constants. Recipe discovery matched all 1,680 source tensors.
The recorded phone weight pack was 2,583,972,032 bytes. Calibration used an FP32
export and 30 rows from three trajectories, covering 77/154/231 active tokens
and timesteps 0–999. Latents were clipped to [-7.2, 7.2] by that calibration
pipeline. Coverage across other checkpoint families is not established.

⚠ The UNet ONNX export, the calibration row generator and the authoring
`plan.json` behind this template are **not in the repository** and never were;
`tools/` starts after export. A new SDXL template needs them from the original
authoring host, or a re-export from the input contract (`sample`, `timestamp`
int32, `encoder_hidden_states` [1,231,2048], `encoder_attention_mask` [1,231],
`text_embeds` [1,1280], `time_ids` [1,6]). The re-export is correct when recipe
discovery again matches all 1,680 source tensors with 0 ambiguous.

SDXL attention uses 64-channel heads (ten or twenty per tested layer).
Native/Python recipe application derives slice width from recipe dimensions
and source stride; SD1.5 retains its eight-head discovery default. LoRA merges
in checkpoint space before slicing. For SDXL recipe discovery, use
`tools/tpl_recipe.py discover` with `--head-dim 64`.

Generated `libqnn_model.so`, binary recipes/packs, checkpoints, donor ZIPs and
QAIRT binaries are not uploaded with these source changes. Supply the SDXL
artifacts described in [BUILD.md](BUILD.md) to produce a working APK. Local
registration code was built with `-O0 -g0`; those C++ flags are separate from
QNN's O=3 graph preparation setting.

## Verification scope

The MOP phone runs establish the original compiler configuration on the tested
Samsung device. The Pony diagnostic separately checked local CLIP export and
received a successful phone report. Illustrious then supplied a full-component
SDXL result. Historical Nubia tests established DMD2 F16/F32 conversion and
recognizable generation before the component update; the latest test build has
separate reported success after the regression fixes.

Native/Python tests cover LoRA mapping and merge parity, including ResNet and
sampling layers, mixed files with unmatched tensors, bounded-cache recomputation
and F16/F32 weights. Extra unsupported tensors now warn while recognized UNet
layers merge. Native readers also accept BF16 checkpoints and adapters by
expanding their values to FP32; graph precision is unchanged. Kohya text-encoder
LoRA (`lora_te1_`, `lora_te2_`) is merged into CLIP-L and CLIP-G, host-tested only
([LIMITS.md](LIMITS.md) §Text-encoder LoRA).

Crash diagnostics include signal-time mapping counts, compact process status,
available RAM/storage and native tombstone summaries when Android retains them.
These diagnostics help separate resource failures from checkpoint or adapter
problems. Repeated quality comparisons, image-to-image, inference peak memory
and a broader device matrix remain open work.
