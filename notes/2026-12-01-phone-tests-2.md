# Phone tests 2: SD1.5 extra sizes, 231-token graph, Anima on the phone (2026-12-01)

Phone: S25 Ultra (SM8750, HTP v79, 12 GB class, about 11 GB visible to Linux).
App: npuforge 1.0.12-preview built from 0169258 (`assemblePreview`), installed
over the preview package. Generator: Nightmare Mobile 1.6.359.

Labels used below:

- **measured**: read on the phone in this session (app conversion report,
  `/proc` sampler, logcat, files on disk).
- **inferred**: worked out from measurements, not observed directly.

The phone was in normal use by its owner during parts of the session (Instagram,
a browser, the Claude app in front), so memory headroom numbers include that
load.

## Test A: SD1.5 extra sizes (512x768, 768x512) and 231-token prompts

Checkpoint: DreamShaper 8 (`DreamShaper_8_pruned.safetensors`, Lykon/DreamShaper),
fetched on the phone with curl. Build for: this phone (v79).

### Conversion 1: extra sizes 512x768 and 768x512 (measured)

| Stage | Time | Peak RSS (VmHWM) |
|---|---|---|
| Main UNet compile | 173.9 s | 4.90 GiB |
| 512x768 UNet compile | 341.8 s | 6.83 GiB |
| 768x512 UNet compile | 339.4 s | 6.20 GiB |
| Whole conversion | 16 min 46 s | |

- Patches in the export: `512x768.patch` 7,231,854 B, `768x512.patch`
  4,362,340 B. Export zip 1,315,828,760 B.
- Lowest MemAvailable during the conversion: about 0.75 GB (the two variant
  compiles, with the phone in use). No kill, no swap storm, but this is the
  closest to the edge of anything in this session.
- Both variant contexts are 888,097,344 B. Same size is a coincidence of the
  layout, not a duplicate: applying each patch to `unet.bin` on the phone gives
  different files (md5 prefixes `36b9ea2813ec` and `cb244b8728eb`, first
  difference at byte 350). Each patch applies in about 1.6 s with the app's
  `libzstdpatch.so` (measured).

### Conversion 2: 231-token prompts only (measured)

| Stage | Time | Peak RSS (VmHWM) |
|---|---|---|
| Main UNet compile | 179.7 s | 4.79 GiB |
| 231-token UNet compile | 164.6 s | 4.85 GiB |
| Whole conversion | 8 min 28 s (508.8 s) | |

- `231_masked.patch` 3,228,767 B; patched context 882,510,760 B (base
  881,535,552 B). Applies cleanly on the phone.
- Lowest RAM available reported by the app: 2.28 GB.
- `swap_features.json` carries `long_prompt: {text_tokens: 231, chunk: 77,
  patch: 231_masked.patch, mask: encoder_attention_mask}`. Not rendered:
  Nightmare does not read it yet (as the app says).

### App cost text against the measurements

The app says each extra model takes "about as long again or longer, up to about
30% more memory than the main build (measured on a PC, not yet on a phone),
about 1 GB of free storage while it builds and 3 to 8 MB in the export".

- Time: the size variants took 1.95x the main compile (inferred ratio from
  341.8 / 173.9). The 231-token variant took 0.92x. "About as long again or
  longer" is right for sizes; for 231 it is "about as long again".
- Memory: the size variants peaked 27 % (768x512) and 39 % (512x768) above the
  main compile. **512x768 exceeds the "up to about 30%" text.** The 231-token
  variant peaked 1 % above.
- Export size: 3.2 to 7.2 MB, inside "3 to 8 MB".

### Renders in Nightmare (measured)

Imported `DreamShaper_8_pruned.zip` through Nightmare's inbox (import 38 s).
Nightmare listed three resolutions: 512x512 (base `unet.bin`), 512x768 and
768x512 (`.patch`). Rendered through the local API, 20 steps, default CFG,
txt2img, three neutral prompts with fixed seeds:

- `a lighthouse on a cliff at sunset, detailed`, seed 42
- `portrait photo of an old sailor, wrinkled face, grey beard, dramatic light`, seed 1234
- `still life of apples and a ceramic jug on a wooden table, soft window light`, seed 777

| Size | UNet call mean (40 calls) | VAE decode | Run time (app) | First run after a size switch (wall) |
|---|---|---|---|---|
| 512x512 | 71 to 76 ms | 289 to 316 ms | 3.5 to 3.75 s | 7.0 s |
| 512x768 | 109 to 113 ms | 305 to 313 ms (x2) | 5.3 to 5.5 s (one 8.3 s run, a single 1,090 ms UNet call) | 8.9 to 12.9 s |
| 768x512 | 107 to 115 ms | 299 to 318 ms (x2) | 5.4 to 5.6 s | 10.5 s |

- Switching size relaunches the backend with `--patch <size>.patch`; returning
  to 512x512 relaunches without it. The relaunch costs about 3.5 to 5 s of
  wall time (wall minus the app's run time).
- Non-square renders decode the VAE twice (two calls of about 300 ms each),
  so the VAE is tiled or split for these sizes (inferred from the call count).
- Per UNet call, 1.5x the pixels cost 1.45 to 1.55x the time.

Image check (by eye, all nine renders): no corruption, no tiling seams, no
stretched or squashed subjects. The 512x768 sailor portrait is a coherent,
centred head-and-shoulders portrait: the portrait accuracy problem seen in the
simulator does not show on the phone with the transposed graph. Composition
differs from 512x512 for the same seed, as expected for a different latent
size; subject, style and colour match.

Saved: renders and contact sheets in the work folder `2026-12-01-phone3/A/`.

### Observation: Convert did nothing (not reproduced)

Two Convert taps for the 231-token conversion only scrolled the form back to the
top and started no service (no foreground-service start in logcat, no tool
process). At that moment the "Build for" row showed **v75 (8 Gen 3)** selected
instead of "This phone"; it is not known how it got selected (the owner was also
using the phone). After selecting "This phone (v79)", one tap started the
conversion at once. The code path for an SD1.5 conversion with an older-chip
target calls `ConvertService.start` directly, so a v75 target should still have
started a service (and the older-chip download). Not investigated further:
reproducing it would start an older-chip build.

## Test B: Anima part1 compiled on the phone from the shell

No app integration yet, so this ran from `adb shell` with the app's own
installed binaries, set up as `Converter.stageCompile` sets them up:
`libqnncontextgen.so` with `libQnnHtp.so`, `LD_PRELOAD=libcompiler_heap.so`,
`QNN_COMPILER_HEAP_DIR`, `LD_LIBRARY_PATH` including `/vendor/lib64`,
`ADSP_LIBRARY_PATH` pointing at a world-readable copy of the skels,
`QNN_TPL_PACK`, and the v79 HTP config (soc 69, VTCM 8 MB, O3, burst,
`source_destructive` 0).

Safety: every heavy process ran under a watchdog script that set and read back
`oom_score_adj` 800 in the same shell, sampled every 2 s, and would SIGKILL on
MemAvailable < 1.2 GB, swap growth > 3 GB or `/data` free < 1.5 GB. The watchdog
never fired; the one kill below was manual.

Checkpoint: Anima turbo v1.0 (4,182,230,656 B), packed with tplconv built with
the source-prefix patch (`tplconv-source-prefix.diff`, aliases recipe sources
under `net.`, `model.diffusion_model.`, `diffusion_model.` or no prefix).

### Pack (measured)

| Part | Time | Peak RSS | Output |
|---|---|---|---|
| part1 512 | 10 s | 1.45 GiB | 1,972,210,368 B, 460 entries |
| part1 1024 | 12 s | 1.71 GiB | 1,973,807,808 B, 460 entries |

tplconv reported "284 recipe sources found under another key prefix": the
patch is what makes this checkpoint pack at all.

### Step 1: part1 at 512 (measured): compiles, comfortable

| | Phone (this session) | Host (earlier, for reference) |
|---|---|---|
| Compile time | 691 s | 260 s |
| Peak RSS of the compiler | 4.49 GiB | 12.4 GB (no storage heap) |
| Storage heap peak | 9,509 MiB | n/a |
| Lowest MemAvailable | 3.25 GB | |
| Largest swap growth | 1.24 GB | |
| `/data` free drop | 22.6 GB to 11.1 GB at the lowest | |
| Context | `unet_part.bin` 2,006,387,232 B | |

rc 0, no warnings in the log. The 512 context cannot be rendered: Nightmare's
Anima QNN path is fixed at 1024 (`ANIMA_NPU_RES`), as the backend forces 1024
for Anima. It was deleted after recording its size and md5 prefix
(`83be7abbbc8dba53`).

### Step 2: part1 at 1024 (measured): stopped at thrash, not compiled

Stopped by hand after 2,507 s (host: 775 s for the whole compile). At that
point:

- Storage heap: 13,265 MiB live, 13,496 MiB peak; 36.6 million small
  allocations. Peak compiler RSS 5.46 GiB; lowest MemAvailable 4.26 GB;
  largest swap growth 2.63 GB (the watchdog limit is 3 GB); lowest `/data`
  free 8.44 GB. Memory was not the problem.
- **The compiler was I/O bound on its own heap files.** From about 1,500 s on
  the resident set fell to 0.9 to 2.8 GiB while 10 to 13 GiB of heap stayed
  live, the process sat in state D, and it used about 0.5 to 1 core. In a 20 s
  window it took 12,583 major page faults, read 566 MB and wrote 1.40 GB
  (70 MB/s).
- **Total written by the compiler process: 637 GB** (`/proc/<pid>/io`
  `write_bytes`, 637,423,247,360 B at about 2,450 s), against 15.6 GB read.
  That is about 260 MB/s averaged over the run, 47x the heap's own peak size.
  This is flash wear, not just time: a few such compiles are a measurable
  share of a phone's rated write endurance (inferred; the rating for this
  phone's storage was not looked up).

The task said to stop at the first sign of thrash; this was it, and the write
volume made continuing a cost to the phone rather than only to time. Remaining
time to finish was unknown (the resident set had just climbed back to 5.4 GiB,
which may have been a new phase).

### Step 3: not possible

The assembly and render steps needed a 1024 part1 (and part2): Nightmare only
runs Anima on the NPU at 1024, and the 512 context it could not load. The
official `xororz/anima-qnn` pack (about 4.3 GB) was therefore not downloaded,
and there is no speed or look comparison against it or against Nightmare's
ggml Anima engine.

### What this says about Anima conversion on a phone (inferred)

- At 512, a phone compile of one Anima part is practical: about 11.5 minutes
  and about 11.5 GB of temporary storage. Two parts would be about 23 minutes.
- At 1024 (the only size Nightmare uses), the storage heap keeps memory safe
  but turns the compile into hundreds of GB of writes. Not shippable as it is.
- The same heap is what the app uses for SDXL UNet compiles (heap budget
  14 GB). Whether those also write hundreds of GB was not measured here; it is
  worth one measurement before anything else, because the same mechanism
  (dirty shared file pages written back while the compiler keeps touching
  them) would apply.

## Bugs and proposed fixes (no app code changed)

1. **512x768 variant compile peaks 39 % above the main compile; the app says
   "up to about 30%".** Measured 6.83 GiB vs 4.90 GiB, with MemAvailable down
   to about 0.75 GB on an 11 GB phone in use. The variant compiles run without
   the storage heap on this phone. Fix: change the text to "up to about 40%"
   and, in `Converter.stageCompile`, use the storage heap for `unet_<variant>`
   compiles when MemAvailable at the start of the variant is below about
   1.4x the main compile's measured peak (the main peak is already in the
   diagnostic).
2. **Storage heap write volume is invisible.** The conversion report records
   peak RSS but not bytes written. Fix: sample `/proc/<pid>/io` `write_bytes`
   with the existing HWM sampler and log it per stage, then measure one SDXL
   UNet compile on a phone before shipping more heap-backed work. If SDXL is
   also in the hundreds of GB, look at the heap's dirty-page behaviour (for
   example: reuse freed slabs before growing, keep the small-object pools in
   anonymous memory and back only large blocks with files).
3. **Convert with an older-chip target selected started nothing** (observed
   once, not reproduced; details above). Fix to investigate: log in the button
   handler which branch it took, so a silent no-op shows up in the
   troubleshooting log.
4. **The size-variant cost text ("about as long again or longer")** matches
   (1.95x measured); the 231-token one is "about as long again" (0.92x). The
   shared text is fine as it is.

## Phone state after the tests (measured)

- Removed: both exports, the DreamShaper checkpoint, today's two conversion
  reports, the imported Nightmare model, the Nightmare inbox folder created for
  the import, and the shell work folder (Anima checkpoint, packs, contexts, DSP
  copies, scripts).
- Nightmare: selected model back to cuteyukimix, local API off (it was off
  before), installed models as before.
- The signed npuforge release was not touched.
- `/data` free: 29 GB before the session (`df -h`), 28 GB after
  (29,804,400 KiB). No test file is left; the 1 GB difference is not
  attributed (the phone was in use, and the preview APK was reinstalled).

Saved results (renders, contact sheets, conversion reports, sampler and
compiler logs, 5.8 MB) are in the work folder `2026-12-01-phone3/`.
