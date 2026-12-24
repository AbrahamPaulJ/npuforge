# NPUforge handoff

NPUforge converts SD1.5 and SDXL checkpoints into Qualcomm NPU packages on
Android. Public overview: [README.md](README.md). Documentation index:
[CLAUDE.md](CLAUDE.md). Measured limits: [docs/LIMITS.md](docs/LIMITS.md).
Priorities: [ROADMAP.md](ROADMAP.md). Session history: `notes/`.

## State, 24 December 2026

**1.0.14 (versionCode 15) is the latest published release** (2026-12-24), with
PC kit 2 on Hugging Face (`AbrahamPJ/npuforge-pc-kit`, commit `947791ae`). It
merges `nf-fixes-1`, `nf-sdxl-nofp16`, `nf-fixes-2` and the review fixes: what
is new is in [README.md](README.md#new-in-1014). Host tests, unit tests, lint
and the kit's tests passed. **Still owed:** one conversion and render on the S25
with 1.0.14, and one PC conversion of a real checkpoint with kit 2. The APK was
built before the commit messages were rewritten for publishing: its file name
said `86705db`, the same tree as `c88c7af`; everything after that is docs. The
SD1.5 template is unchanged: the per-channel one (`tools/tpl_retype.py`) needs a
phone render first.

## State, 2 December 2026

**v1.0.13** (published 2026-12-02, versionCode 14, APK
built from f79864c, signed `90:1E:78:F6...6A:C2:6B`; tag on 3ea2b43, docs only
after the build). `main` was fast-forwarded to `sdxl-swap`. It needs Nightmare
1.6.362 (published 2026-12-02 with the sampler fix) for the DMD2
`lcm_trailing` default. Replies with the release link were posted on issues
#9 to #12, which stay open until the reporters answer. 1.0.13 is installed on
the S25 over 1.0.12. Not done before the release: an in-app SDXL conversion with
the shipped code (the Storage I/O lines). 1.0.13 carries everything since 1.0.12: the SDXL VAE
built on the phone from fp16-fix (fixes the v73 decode failure and the grey
dots), *Build for* older chips (SD1.5: v75, v73, v73 2 MB, v69, the x86
compiler under box64 with downloaded tools), the integer SD1.5 VAE for chips
without FP16, SD1.5 extra sizes (512x768, 768x512) and a 231-token patch,
text-encoder LoRA merging, refusal of pre-v69 chips, folder export, LoRA
default 1.0 with a speed-LoRA `config.json`, free-storage gates for
storage-backed compiles, and the PC conversion kit (`pc/`, [docs/PC.md](docs/PC.md)).
Most of it is now phone-measured on the S25 Ultra (numbers below); what is not
is listed under "Untested". The phone has both the signed 1.0.13 and the
`com.abrah.npuforge.preview` build of `0169258` (heap RAM share off). Nightmare
Mobile 1.6.362 is installed there, untouched by this session's tests.

## Numbers (phone: S25 Ultra, SM8750, v79; Nightmare Mobile 1.6.359)

| What | Result | Source |
|---|---|---|
| SD1.5 conversion in the app, DreamShaper 8 | 176.6 s; 20-step render 3.5 to 4.0 s | notes/2026-12-01-oldchip-e2e.md |
| *Build for* v73 (8 MB) | 203.6 s; renders bit-identical to the phone's own export | same |
| *Build for* "v73, 2 MB" (integer VAE) | 715.9 s; renders 48.7 to 49.6 dB vs own export; UNet 200 vs 99 ms a call | notes/2026-12-01-phone-tests.md §1 |
| SDXL conversion in the app, WAI-REALISM-Illustrious v1.0, VAE built too | 3,627.8 s (UNet compile 34.7 min, cause unknown; warm, charging, in-use phone) | same §2 |
| SDXL grey dots | Mr.J's decoder 2 to 16 dot blobs per portrait; phone-built decoder none | same §2.2 |
| SDXL storage heap peaks | UNet 12,640 MiB, VAE decoder 7,077 MiB, encoder 3,948 MiB | same §2.1 |
| SD1.5 extra sizes | compiles 341.8 / 339.4 s vs 173.9 s main; peak +39 % (512x768) / +27 %; renders 5.3 to 5.6 s | notes/2026-12-01-phone-tests-2.md A |
| SD1.5 231-token patch | compiled 164.6 s, +1 % memory, 3.2 MB; renders in Nightmare 1.6.364+ (164 vs 143-149 ms a step) | same; docs/LIMITS.md |
| Anima DiT part1, shell compile | 512 px: 691 s; 1024 px: stopped after 42 min, 637 GB written | same B |
| Anima DiT part1 at 512x768, shell compile | stopped at about 20 min; 90.6 GB written by 320 s (about 280 MB/s) | notes/2026-12-01-anima-512x768.md |
| Anima 1024 in Nightmare 1.6.362, Euler 10 steps | ggml 3.6 to 3.9 s/step; AnimaForge 2.50 FP16 v75 4.6 to 4.9; official 2.28 7.6 to 8.0 | notes/2026-12-02-animaforge-in-nightmare.md |

Simulator-only results that matter for decisions: per-channel FC weights
(`pcb`) +1.9 dB at no cost, int16 3x3 convs +5.8 to 6.6 dB for +541 MB
([docs/PIPELINE.md](docs/PIPELINE.md)); speed LoRAs merge completely, the Swap
run-time path feeds 70 to 92 % of them ([docs/LIMITS.md](docs/LIMITS.md) §LoRA
behavior).

## In progress elsewhere

Nothing was running on 2026-12-02: no agents, no rented boxes. Nothing is owed
by Nightmare: both items it owed for full npuforge support landed that day.
Nightmare Mobile 1.6.364 renders npuforge's 231-token SD1.5 patch at 512x512
(docs/LIMITS.md §SD1.5 extra sizes), and it feeds the Swap graph's run-time
LoRA inputs exactly as packed (750 of 750 targets, 10.7 dB from no LoRA;
notes/2026-12-01-speed-loras.md §9g). README, LIMITS and the app's
`extra_sizes_note` say so; the string ships with 1.0.14.

MOSS-Image on QNN was studied on a host and stopped (no port; 8.5 GB for 42
int8 blocks at 1024, 61 min to compile one block): notes/2026-12-01-moss-qnn-blocks.md.

## Next step

An SDXL UNet compile writes about 300 GB to flash with the all-files heap
(app 309.7 GB in 36.6 min; shell 300.2 GB in 1,196 s). Since 1.0.13 the heap can
keep an anonymous share (`QNN_COMPILER_HEAP_ANON_MIB`) and `Converter.heapPlan`
has a plan for it, **switched off** because no compile with it finished (about
6.6x fewer writes through two thirds of the compile, then stopped by the shell
guard, or gone at about 460 s, most likely with an adbd restart;
[notes/2026-12-01-heap-writes.md](notes/2026-12-01-heap-writes.md)). Next, on the
phone: one in-app SDXL conversion with a normal build (read the "Storage I/O"
lines, keep its `unet.bin`), then the same one with the test build
`assemblePreview -PheapRamTest=true` (never shared), and count the differing
bytes. Steps: ROADMAP §2. The test switch (2026-12-24) has not been built into an APK or run yet.
Released in the order in [ROADMAP.md](ROADMAP.md) §1: Nightmare
1.6.362 (published 2026-12-02, carries the few-step sampler fix), then npuforge 1.0.13 (published 2026-12-02).

## Untested

- A correct render on a real SM8635 or SM8735 (integer VAE), v73 or v69 phone. An SM8735
  converted SD1.5 with 1.0.13 (GitHub #16), but its Local Dream pictures ignored the prompt.
- Any PC-built SDXL, Swap or older-arch export on a phone (a PC-built SD1.5
  v79 export rendered bit-identically, notes/2026-12-01-phone-tests-3.md §3).
- Folder export through MediaStore on a phone; text-encoder LoRA on a phone.
- img2img or inpaint with the phone-built SDXL VAE encoder.
- Baked speed LoRAs rendered with the new `config.json` defaults
  (DMD2 `lcm_trailing` needs Nightmare 1.6.362, the first published build with it).

## Do not redo

- **Grey dots**: they are Mr.J's quantized decoder, confirmed in the simulator
  and on the phone. Not QAIRT 2.50, not HTP FP16. QAIRT 2.28 cannot even build
  the FP16 SDXL decoder.
- **Making the phone's ARM QNN libraries compile for an older arch**: every arm
  was tried (config, platform-info device config, firewheel SoC ids, the
  aarch64 Linux generator); they always build for the live DSP. Only the x86
  backend honours `dsp_arch` (notes/2026-12-01-older-chip-builds.md).
- **The SDXL Swap UNet under box64 on the S25**: it hung the phone after
  27 min. Shell compiles must raise their own `oom_score_adj` (800) and stop on
  swap growth, not only on MemAvailable.
- **Anima on the phone** with the storage-backed heap, any size Nightmare would
  use: 1024 wrote 637 GB in 42 min; 512x768 90.6 GB by 320 s. The user skipped
  512x768 (2026-12-02). A phone shell's `$(( ))` is 32-bit: compare byte
  counters in MB with awk, or a write cap never fires.
- **QNN Anima for speed on the S25**: ggml is faster at 1024 than both the
  official and the AnimaForge pack (ROADMAP §5).
- **Float32 graph I/O on chips without FP16**: any float32 boundary adds a
  Convert the SoC 85 validator rejects. Use uint16 I/O.
- **The direct 512x768 graph**: 13 dB worse on the simulator; the shipped one
  is the transposed 768x512 graph.
- **Per-channel weights with a per-tensor bias**: compiles, runs, simulates at
  about 16 dB. The bias must be per-channel.
- **The local MistoonAnime file**: corrupt. Use the public copy (SHA-256
  `da52bf6d...`).
- **Context checksums as a gate**: recompiles differ in bytes; gate on weight
  packs and numerical outputs.
- **zstd level 19 for context patches**: larger than level 3 here and 40 to 80
  times slower.
- Re-running a test suite only to re-time it.

## Rebuild and verify

Signing properties live outside the repository in
`<.secrets>\npuforge-keystore\`; never print them or copy them in.

```powershell
.\gradlew.bat :app:testDebugUnitTest          # 90 tests, 1 skip on Windows (no exec bit)
.\gradlew.bat :app:assemblePreview            # share test builds as this, never the debug APK
$env:NPUFORGE_SIGNING_PROPERTIES = '<.secrets>\npuforge-keystore\signing.properties'
.\gradlew.bat :app:assembleRelease :app:lintRelease --no-daemon
```

Host regressions (Linux or WSL, Python 3.10 to 3.12): see
[docs/TESTING.md](docs/TESTING.md), `python -m unittest discover -s tests -p 'test_*.py' -v`.
Generated template assets (`template/res/*.zst`, `components_sd15/vae_*_int`,
`template_sdxl_swap/` and others) are untracked; [docs/BUILD.md](docs/BUILD.md)
lists what a working APK needs. PC kit: `pc/build_kit.sh`, checks in
`pc/verify_packs.sh`.

## Source map

| Area | Entry point |
|---|---|
| CI: host tests, app compile, unit tests, lint | `.github/workflows/app-tests.yml`, `.github/ci/` |
| Conversion lifecycle, SDXL VAE step, targets | `ConvertService.kt` |
| Stages, compile, storage gates, variants, ZIP / folder assembly, manifest | `Converter.kt` (`stageCompile`, `heapStorageNeed`, `stageExtraSizes`, `stageLongPromptPatch`, `assemble`, `manifestJson`) |
| SDXL VAE built on the phone | `SdxlVae.kt` |
| Older chips, integer VAE choice, chip refusal | `OldChip.kt` (`Target`, `integerVae`, `unsupportedChip`, `allowsSdxl`) |
| Speed-LoRA `config.json` | `SpeedLora.kt` |
| Checkpoint family, prediction metadata, requirements | `CheckpointInfo.kt` |
| UI | `MainActivity.kt` |
| Native weight writers | `native/tplconv.cpp`, `native/componentconv.cpp` (references `tools/tpl_apply.py`, `tools/te_lora_merge.py`) |
| Graph record and replay for other archs | `native/graphrec/`, `native/ulexec/` |
| Storage-backed compiler allocator | `native/compiler_heap.c` |
| zstd patches | `native/zstdpatch.c`, `native/zstd/` |
| PC conversion | `pc/npuforge_pc.py`, `pc/native/aload.cpp` |
| Unit tests | `app/src/test/java/com/abrah/npuforge/` (`VariantsTest`, `HeapStorageTest`, `ChipCheckTest`, `ExportFormatTest`, `SpeedLoraTest`, `OldChipTest`, `ManifestTest`, ...) |
