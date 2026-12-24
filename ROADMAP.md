# Roadmap

The pipeline converts checkpoint-owned UNet, CLIP and (for SD1.5) VAE weights
for SD1.5 and SDXL on the phone, builds the SDXL VAE on the phone from
fp16-fix, and can build SD1.5 exports for older chips. Measured results are in
[docs/LIMITS.md](docs/LIMITS.md); the current state and next step are in
[HANDOFF.md](HANDOFF.md). Last revised 24 December 2026.

## Current priorities (1 December 2026)

### 1. Release order

1. **Done: Nightmare Mobile 1.6.362** (published 2026-12-02) with the few-step
   sampler fix: its Euler, Euler A and DPM++ SDE trailing timesteps were off by
   one step (no t = 999 at 4 to 8 steps), which hurt distilled speed LoRAs
   ([notes/2026-12-01-speed-loras.md](notes/2026-12-01-speed-loras.md) §3).
2. **Done: npuforge 1.0.13** (published 2026-12-02; everything since 1.0.12): SDXL VAE
   built on the phone (removes the grey dots and the v73 decode failure),
   *Build for* older chips with the integer VAE, SD1.5 extra sizes and the
   231-token patch, the pre-v69 chip refusal, folder export, LoRA default 1.0
   and the speed-LoRA `config.json`, the free-storage gates.
3. **Done in 1.0.13: the DMD2 `config.json` names `lcm_trailing`**, Nightmare
   1.6.362's sampler on the timesteps DMD2 was distilled on (999/749/499/249;
   LCM gives 999/759/499/259 at 4 steps). Older Nightmare drops the unknown
   `default_scheduler`, so 1.0.13 must not ship before 1.6.362 (published 2026-12-02; 1.6.360 and 1.6.361 were never published).

4. **Prepared, not published: npuforge 1.0.14** (2026-12-24, branch `nf-next`):
   F64 checkpoints, 4 MB builds for the 8s Gen 3, SDXL refused up front without
   fp16, 9-channel SDXL refused, `conv_in` LoRAs on inpaint checkpoints. Waits
   for one S25 conversion and render. An integer SDXL VAE export needs a
   Nightmare Mobile that reads the VAE's tensor type; none is published, so no
   such export may be handed out before.

### 2. Finish the SDXL compile with part of the heap in RAM (all files: 0.3 TB per conversion)

With every heap page on files the SDXL UNet compile writes about 300 GB (app
309.7 GB in 36.6 min, shell 300.2 GB in 1,196 s; S25 Ultra). The ordinary
allocator runs out of headroom on a 12 GB phone in use after 55 s. An anonymous
share for blocks over 1 MiB (the scratch) cut writes about 6.6x and reached the
compile's last phase in 600 s with 46.5 GB written, but no such compile has
finished: the last phase takes about 2 GB outside the heap and the test's 1.5 GB
MemAvailable guard stopped three runs there; a 4,000 MiB share wrote nearly as
much as all files, and two runs vanished at about 460 s with no exit record
(notes/2026-12-01-heap-writes.md). Those two were most likely the test method,
not the allocator (inferred, 2026-12-24): they ran from adb shell, and when
Android restarts adbd, init kills every process adbd started, compiler and
watchdog together. A compile started by the app is not in that group.

The app has the plan (`Converter.heapPlan`, fallback to all files after a kill)
but keeps it off (`HEAP_RAM_SHARE`); bytes written per tool are in the report.
Next, in this order, all on the phone and in the app:

1. Convert one SDXL checkpoint with a normal build (all files). Read its
   "Storage I/O" lines and keep the exported `unet.bin`.
2. Convert the same checkpoint with the test build (`-PheapRamTest=true`,
   [docs/BUILD.md](docs/BUILD.md); never shared) on an idle phone. It does not
   retry on files after a kill, so a failed test does not add another 0.3 TB.
3. If it finishes, count the bytes that differ between the two `unet.bin` files
   (same size first, then `cmp -l a b | wc -l`). An MD5 comparison says nothing
   here: two normal compiles already differ, by 2 bytes measured on SD1.5 UNets
   ([docs/LIMITS.md](docs/LIMITS.md)). The figure for SDXL is not measured.
4. If Android kills it in the last phase, give `native/compiler_heap.c` a
   free-memory floor (new mappings go to files while MemAvailable is under it),
   with the value taken from that run's report (it samples RAM every 5 s and the
   drop took about 2 s, so the true low can be below its last line). Not written
   yet on purpose: in the all-files run MemAvailable fell a further 1.2 GiB after
   the 2 GB drop, so a guessed floor would either act for most of the compile or
   too late.

Switch the plan on only after 3.

### 3. Speed LoRAs (rented-host run in progress)

Merging is complete (788/788 modules for seven public SDXL speed LoRAs); the
open questions are the plain template's activation ranges with a baked
distilled LoRA, and why a Swap export's run-time DMD2 barely changes the image.
The running box measures, in order: a GPU fp32 ablation (conv modules dropped,
strength 0.8, the off-by-one schedule), the Swap v2.1 LoRA path in the x86
simulator, and a plain template with DMD2 baked. Then a phone test: DMD2 baked
at 1.0 and 0.8, LCM at 4 and 8 steps, CFG 1.0, against DPM++ 2M at 20 steps.
Until then the docs say: bake speed LoRAs into a plain export.

### 4. MOSS-Image DiT blocks on QNN (stopped)

Question: would a QNN build of the MOSS-Image DiT beat Nightmare's
ggml-hexagon engine on the S25 Ultra? Host results
([notes/2026-12-01-moss-qnn-blocks.md](notes/2026-12-01-moss-qnn-blocks.md)):
FP16-activation blocks are accurate on the simulator (66.8 to 71.1 dB), W8A16
from `qairt-quantizer` is broken (3.8 dB), int4 weights with FP16 activations
do not exist on QAIRT 2.50. All 42 int8-weight blocks would need about 8.5 GB
at 1024 plus 0.9 to 1.2 GB of attention scratch per block, and one 1024 block
took 61 minutes to compile. Stopped on 2026-12-01 before phone timing: no
port; MOSS stays on ggml-hexagon.

### 5. Anima: not a phone conversion, and QNN does not beat ggml on the S25

An FP16 Anima template works on the host (velocity SNR 51 to 52 dB on the
simulator; [notes/2026-12-01-anima-template.md](notes/2026-12-01-anima-template.md)).
Phone conversion is out at every size Nightmare would use, for the same reason
as SDXL: the storage-backed heap rewrites its files. 1024 px: 637 GB written in
42 min, not finished. 512x768: 90.6 GB written by 320 s, about 0.3 TB per DiT
part (projected), so the user skipped 512x768 on 2026-12-02
([notes/2026-12-01-anima-512x768.md](notes/2026-12-01-anima-512x768.md); its
v79 Turbo v1.1 contexts are in the private HF repo, never rendered on a phone).
Speed on the S25 at 1024, Euler 10 steps (2026-12-02,
[notes/2026-12-02-animaforge-in-nightmare.md](notes/2026-12-02-animaforge-in-nightmare.md)):
Nightmare's ggml engine 3.6 to 3.9 s/step (43 to 48 s a render), an AnimaForge
QAIRT 2.50 FP16 v75 pack 4.6 to 4.9 s/step (61 s), the official 2.28 pack 7.6
to 8.0 s/step (87 to 92 s). By the speed goal, QNN Anima is not worth more work
on v79 unless a v79-compiled context closes that gap (unmeasured). Still open if
it is picked up: the HTP last-step loss (37 dB against 46 dB emulated, the same
at 512 and 512x768), the `tplconv` key-prefix patch with a test, FP8
checkpoints, Anima LoRA keys.

### 6. Older chips: what is untested on phones

- **SDXL for older chips via the PC** (`pc/npuforge_pc.py`): compiles on a host
  for v75 and v79; no PC export of any kind has been loaded on a phone yet. The
  app cannot build SDXL for an older chip (the SDXL UNet under box64 outgrew a
  12 GB phone).
- **Integer SD1.5 VAE on a real SM8635 or SM8735**: renders on the v79 phone at
  48.7 to 49.6 dB against the FP16 VAE; load, speed and numerics on those chips
  need a tester. The 8s Gen 3 has 4 MB of VTCM, so it now has a "v73, 4 MB"
  target, which compiles for SoC 68 on a PC (2026-12-24); score it (host
  simulator first) before saying it is faster than the "v73, 2 MB" build,
  which is 3.5 times slower to convert than 8 MB and about twice as slow to
  run on a v79.
- Inpaint and Swap UNets for chips without fp16 compile on a PC (2026-12-24:
  inpaint for SoC 85 and for SoC 68 with 2 MB, Swap for SoC 85 and for SoC 68
  with 4 MB; [docs/PC.md](docs/PC.md)). No phone has loaded one. Not compiled:
  the Swap UNet for SoC 68 with 2 MB, the build that could fail, because the
  HTP compiler once refused a Slice of a graph input larger than VTCM ("not
  sufficiently tiled to fit in TCM", 2026-09-29) and the Swap UNet's
  ControlNet `res_0` input is about 2.6 MB (projection from the templates).

### 7. Smaller follow-ups from the 1 December phone tests

- The extra-size variant compiles peak 27 to 39 % above the main UNet and took
  MemAvailable to about 0.75 GB on a 12 GB phone in use; use the storage-backed
  heap for a variant when MemAvailable at its start is below about 1.4 times
  the main compile's peak.
- Repeat the SDXL conversion on an idle, cool phone (60 min 28 s with a
  34.7 min UNet compile on a warm, charging, in-use phone; cause unknown).
- *Convert* once did nothing with a v75 target selected (observed once, not
  reproduced; cause not found). The likeliest reading is a disabled button:
  after the Activity is recreated the form and its target come back, but the
  checkpoint report does not until the inspect ends. 1.0.14 logs it
  (logcat tags `ConvertScreen` and `ConvertService`): why the button is
  disabled, which branch a tap takes, the service start, a start with no
  checkpoint and a cancellation's cause. Read those lines if it happens again.

### 8. Per-channel template weights (later)

`pcb` (per-channel int8 FC weights with per-channel biases) gains about 1.9 dB
on SD1.5 at no size or compile-memory cost; adding int16 norm gammas gains 3.1
dB, and int16 3x3 convs 5.8 to 6.6 dB for +541 MB of context and +43 % host
compile memory (simulator only; [docs/PIPELINE.md](docs/PIPELINE.md#weight-formats-where-the-templates-error-is-2026-12-01)).
The `pcb` artifacts were not kept. The re-typing tool is in the repository now
(`tools/tpl_retype.py`, host-tested on a synthetic template), so shipping it needs
one Linux host run with the plain SD1.5 template source
([docs/TEMPLATE-AUTHORING.md](docs/TEMPLATE-AUTHORING.md) section 4b). That run makes
a new recipe, model lib and the three graph-variant patches, and checks them on the
simulator. A phone compile and render comparison follow. The int16 norm and 3x3 arms
also need converter rules 8 and 9 in the app.

## Standing priorities

### Reproducible device and checkpoint matrix

Record the app version, device/SoC, checkpoint and adapter identifiers,
conversion report, generation settings and output for each test. Still
missing: devices with earlier Vivo/Nubia failures on the current build, SDXL
derivatives beyond Illustrious, img2img with the converted VAE encoder (SD1.5
and the phone-built SDXL encoder), a controlled same-seed comparison with and
without an adapter, and peak memory and storage on lower-memory devices.
Completion means published, scoped results rather than a blanket compatibility
claim.

### SDK and template distribution

Resolve the QAIRT runtime redistribution terms and template provenance before
distributing a production bundle or proposing commercial use. The source
repository's MIT licence does not relicense SDK binaries, generated artifacts
or checkpoints. [NOTICE](NOTICE) records the current restrictions, including
the non-commercial template derivation chain.

### Component and adapter fidelity

Kohya text-encoder LoRA merges into the checkpoint-owned CLIPs, with a
byte-for-byte Python reference ([LIMITS.md](docs/LIMITS.md) §Text-encoder LoRA).
On tiny synthetic CLIPs that reference agrees with diffusers and PEFT.
Still needed: a run of `tools/te_lora_check.py` (a real export's output against
diffusers with the same LoRA, on a Linux host, with its negative controls; see
[TESTING.md](docs/TESTING.md)), and a phone conversion and render with a
text-encoder LoRA.
Additional adapter formats require their actual merge arithmetic; accepting an
unfamiliar tensor name does not implement that format. BF16 graph execution is
deferred; BF16 inputs are read as FP32.

### SD1.5 inpainting

The 9-channel template is built and phone-verified
([SD15-INPAINT.md](docs/SD15-INPAINT.md)), and add-difference for 4-channel
checkpoints works with the hosted difference. Remaining: whether Fancy-Ai runs
a 9-channel UNet and a float32 SD1.5 VAE; a compressed difference to cut the
1.7 GB download; a phone conversion of an inpaint checkpoint with a LoRA that
has a `conv_in` module (its 4-channel delta now goes into channels 0 to 3,
host-tested in `tests/test_inpaint_lora.py`); a removal fixture and a
non-photoreal checkpoint.

### SDXL Swap inpaint: the add-difference does not transfer

Inpaint is in the SDXL Swap template but not offered: an Illustrious inpaint
export rendered blotchy fills (2026-10-05). **The cause is the difference
itself, not the phone** (RTX 4090, diffusers, 2026-12-01;
`notes/2026-12-01-gpu-quality.md`): Illustrious-XL v1.0 plus the hosted
difference renders oversaturated mosaic fills at strength 1.0 and smeared grey
fills at 0.75, in fp16 and fp32 alike, while the official SDXL inpainting UNet
and Illustrious's own 4-channel latent-blend inpainting are clean. Options,
none chosen: keep 9-channel inpaint unoffered for SDXL and rely on Nightmare's
latent-blend inpaint; offer it only for checkpoints close to SDXL base (needs
a test); or find an Illustrious-native inpaint source for the difference.

## Superseded plans

- **SD1.5 rebuilt under QAIRT 2.28 for chips without FP16** (decided
  2026-10-10). Replaced on 2026-12-01 by an integer VAE under QAIRT 2.50. Host
  compiles for SoC 85 (SM8735) showed the FP16 requirement is a per-op check,
  not a property of every 2.50 context: the SD1.5 UNet template compiles for
  SoC 85 and 68 as it is, and only the FP16 VAE fails. The plan's "w8a16 VAE
  with float32 I/O" could not have worked: any float32 graph boundary inserts
  a Convert node that the SoC 85 validator rejects, so the VAE needs uint16
  I/O (which Nightmare reads since 1.6.033).
  [notes/2026-12-01-fp16-free-vae.md](notes/2026-12-01-fp16-free-vae.md),
  [notes/2026-12-01-integer-vae.md](notes/2026-12-01-integer-vae.md).
- **Fixed compiler targets** (SD1.5 v73, SDXL v75). The phone compiler always
  builds for the phone's own arch whatever the config says (2026-09-28); only
  QAIRT's x86 backend compiles for a configured arch, which is what *Build for*
  runs under box64 ([LIMITS.md](docs/LIMITS.md#builds-for-older-chips)).
- **"Current graphs are fixed at 512 x 512."** A size or text-length variant is
  a different model lib over the same recipe and pack, shipped as a zstd patch
  (docs/LIMITS.md §SD1.5 extra sizes).

## Research proposals

### Checkpoint calibration coverage

There is currently no measured SD1.5 checkpoint that the template's fixed
activation ranges fail: the historical MistoonAnime noise came from a corrupt
local file, and the genuine file scores like DreamShaper 8 in the HTP
simulator (2026-12-01, docs/LIMITS.md §MistoonAnime). The template's error is
in its weight format, not its activation ranges
([PIPELINE.md](docs/PIPELINE.md#weight-formats-where-the-templates-error-is-2026-12-01)).
The Pony SDXL case was resolved by replacing shared CLIPs, and Raehoshi v11's
broken plain SDXL export (#9, clean in fp16 diffusers, clean as a Swap export)
is the open case. Before adding a separate template:

1. Compare checkpoint-owned components and fixed-tensor UNet outputs.
2. Measure where the quantized graph first diverges from its floating reference.
3. Survey a broader checkpoint population before choosing calibration data.
4. Verify any calibration change against the known working checkpoints.

`tools/span_probe.py` supplies a low-bandwidth weight-span diagnostic; weight
spans alone do not establish activation clipping or a safe rejection threshold.
Details and the historical measurements are in
[docs/CHECKPOINT-FAMILIES.md](docs/CHECKPOINT-FAMILIES.md).

### Workflow improvements

- Document the Fancy-Ai/Nightmare Mobile import contract before extending
  output compatibility to other generation apps.
- Resume completed stages after an interruption.
- A new resolution beyond the SD1.5 variants needs its own simulator check
  (the direct 512 x 768 graph lost 13 dB and 1024 x 256 had a local error
  blob) and a phone compile-memory measurement.

## Approaches not selected

| Approach | Existing evidence |
|---|---|
| Runtime LoRA through `UPDATEABLE_STATIC` | Historical inference measurement increased from 83 to 281 ms/pass; 24 updated tensors incurred the same cost as 768. Merging before conversion avoids that runtime path. |
| Full workstation quantization on the phone | The original SD1.5 authoring run required over 11 GB RAM plus swap and approximately 2 h 20 m for 400 calibration passes. The reusable template/recipe split avoids repeating it per checkpoint. |
| QNN context checksum as a correctness test | Recompiling the same pack can produce different context bytes with identical renders. Compare deterministic weight packs and numerical outputs instead. |
| Shared CLIP/VAE weights as a universal substitute | The successful Pony CLIP-only replacement demonstrated a real conditioning mismatch. Both families now use checkpoint-owned CLIPs; SDXL uses fp16-fix for its VAE because HTP's FP16 arithmetic needs it. |
| Rejecting an entire adapter for extra unmatched tensors | This rejected previously usable DMD2 adapters. The converter now warns, merges recognized layers and reports unsupported content. |
| Fancy-Ai's FP16 direct graph wholesale | 6.6 to 8.6 dB more accurate on the simulator, but +61 % context, +50 % compile memory and an 8x spill-fill buffer; the gain is in the weight format, which per-channel re-typing recovers inside the template (PIPELINE.md). |
| The SDXL Swap UNet compiled for an older chip on the phone (box64) | 27 min into graph optimisation at 6.6 GB resident plus 2.1 to 2.9 GB swap on a 12 GB phone, which then hung; the PC route replaces it. |

These decisions can be revisited when new measurements identify a specific
benefit and preserve the existing working cases.
