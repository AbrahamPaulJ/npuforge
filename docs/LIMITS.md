# Scope and limitations

This page distinguishes implemented behavior from measured device results.
The current implementation includes the compiler, workspace and LoRA fixes
reported working in test APK 3. That latest confirmation did not include
post-fix device-specific logs, so it does not establish support for every
Vivo/Nubia device or checkpoint.

## Output application compatibility

Output models work only with [Fancy-Ai](https://github.com/Mr-J-369/Fancy-Ai)
and [Nightmare Mobile](https://github.com/AbrahamPaulJ/nightmare-mobile). Their custom-model import
path implements the exported component filenames, conditioning interfaces and
QNN context contract. Device/runtime requirements apply in both apps.

*Export as* on the Convert tab picks the container. **Zip** (the default) is
`Download/npuforge/<name>.zip`, stored, for an app's import button.
**Folder** writes the same files and markers to `Download/npuforge/<name>/`
(`<name>_2` and so on when that folder exists), deleting each work file once
it is written, as the zip does. Neither Nightmare Mobile's nor Local Dream's
import button picks a folder; Nightmare lists one moved into
`Download/Nightmare/models/` (its models folder set to `Download/Nightmare`,
read from `CustomModels.scan`), and the move costs no space, where a zip
import needs room for the zip and its unpacked copy. Local Dream lists a
folder in its models directory only with a marker: `SDXL` is in SDXL exports,
`npucustom` is not in SD1.5 ones. Host-tested only (unit tests of the shared
writer); the MediaStore folder path has not run on a phone yet.

## Current conversion contract

|                               | SD1.5                                                  | SDXL                                                        |
|-------------------------------|--------------------------------------------------------|-------------------------------------------------------------|
| Input                         | Single-file `.safetensors`, supported LDM layout       | Single-file `.safetensors`, supported SDXL-base layout      |
| Input weight dtypes           | F16/F32/BF16/F64                                       | F16/F32/BF16/F64                                            |
| Image size                    | 512 × 512; optional 512 × 768 / 768 × 512 patches      | 1024 × 1024                                                 |
| Checkpoint-owned components   | UNet, CLIP and embeddings, VAE encoder and decoder     | UNet, CLIP-L/CLIP-G and embeddings, VAE encoder and decoder |
| Compiler target               | Phone's own arch; config v73 / soc43, 8 MB VTCM         | Phone's own arch; config v75 / soc57, 8 MB VTCM             |
| Runtime                       | QAIRT 2.50.0.260828                                    | QAIRT 2.50.0.260828                                         |
| Full-component phone evidence | S25 Ultra, in the app (2026-12-01): DreamShaper 8 converted in 176.6 s and rendered in Nightmare Mobile 1.6.359 | S25 Ultra, in the app (2026-12-01): WAI-REALISM-Illustrious v1.0 converted in 60 min 28 s and rendered in Nightmare Mobile 1.6.359; earlier field reports for Illustrious |

The graph templates and tokenizer are shared; component weights come from the
selected checkpoint, with one exception: the SDXL VAE. Its weights are
`madebyollin/sdxl-vae-fp16-fix` (MIT), not the checkpoint's, because HTP
computes the VAE in FP16 and the stock SDXL VAE overflows there (black images,
September 2026). From the version after 1.0.12 the app builds both SDXL VAE
contexts **on the phone, once, for the phone's own arch**: it downloads the
fp16-fix source (334.6 MB, SHA-256 pinned), writes packs through the
`components_sdxl/vae_*` templates, compiles them, caches them in
`filesDir/vae_sdxl` with a stamp (recipe, QAIRT version, SoC) and deletes the
source. Phone measurements, S25 Ultra (v79):

| Run | Encoder compile | Decoder compile | Contexts |
|---|---|---|---|
| Idle phone, shell with the app's libraries and templates | 236 s, 3.2 GB peak RSS | 658 s, 4.4 GB | 103 MB, 154 MB |
| In the app, phone charging from 11 %, warm and in use (`notes/2026-12-01-phone-tests.md`) | 349.5 s, 3.03 GiB; storage heap 3,948 MiB | 870.9 s, 4.06 GiB; storage heap 7,077 MiB | 102.8 MB, 153.7 MB |

The whole VAE build in the app, download included, took 21.4 min. Up to
1.0.12 every SDXL export carried Mr.J's precompiled v75 contexts, which cannot
load on v73 phones: the UNet ran and the decode failed with `Request feature
arch with value 75 unsupported` (Nightmare #160, SM8735). A cache without a
matching stamp, such as those downloaded contexts, is rebuilt; a VAE zip
imported in the Utility tab is used as is. The import replaces the cached pair
only when the zip holds both files whole (`SdxlVae.importZip`): before
2026-12-24 a zip with one of the two, or one cut off by a failed download,
overwrote the cached files and left them marked ready. Both VAE graphs are included, even
for a text-to-image workload that uses only the decoder; the phone-built
encoder has not yet been exercised by an img2img or inpaint render. Phones
without fp16 (SM8735, SM8635, SM7635, SM7675, SM7750) cannot compile the FP16 SDXL VAE: QAIRT rejects
its float32 to float16 `Convert` node at graph compose
(`MODEL_GRAPH_OP_VALIDATION_ERROR`, reported on an 8s Gen 4 with 1.0.13; the
x86 compiler gives the same error for a small FP16 graph when only the SoC
model changes from 43 to 85, `notes/2026-12-01-fp16-free-vae.md`). Memory is
not the cause: the graph is rejected at compose, before its heap matters. Up
to 1.0.13 the app reached that error only after copying the checkpoint,
writing the CLIPs and downloading the VAE source. 1.0.14 refuses
SDXL on these phones on the convert screen and in the service, before any
download or build (`OldChip.phoneTakesSdxl`, 2026-12-24). An SDXL VAE zip
imported in the Utility tab does not lift the refusal: an fp16 VAE cannot run
there, and the app does not read whether an imported one is integer.
An SDXL **Swap** UNet compiled on an SM8735 has run there, about 2 s a step
(Nightmare #160): all its inputs and outputs are integers. A **plain** SDXL
UNet is refused for SoC 85 like the VAE, for its six float32 inputs and
outputs (0xc26 on their `Convert` ops, x86 compiler, 2026-12-24); with those
as 16-bit integers it compiles for SoC 85 and for SoC 68 with 4 MB. An integer
SDXL VAE exists since the same day and compiles for both. **No phone has
loaded it**, and Nightmare's SDXL VAE path copies float32 without reading the
type: a version without that change must not get an integer SDXL VAE. Sizes,
times and quality:
[notes/2026-12-24-sdxl-without-fp16.md](../notes/2026-12-24-sdxl-without-fp16.md).

**Grey dots in SDXL renders come from Mr.J's decoder, not from the phone-built
one** (phone, S25 Ultra, Nightmare Mobile 1.6.359, 2026-12-01). Six portraits
from WAI-REALISM-Illustrious v1.0 were decoded twice from the same UNet and
seeds: with Mr.J's decoder, grey-blue blobs 5 to 15 px across, lifted 30 to 57
levels, appear in nostrils, pupils, eye corners, a hair shadow and between the
lips (2 to 16 blobs of 4 px or more per image), as testers reported; with the
FP16 decoder the app builds on the phone, the same places are dark and smooth
and the detector finds none. The x86 HTP simulator had shown the same split
first (`notes/2026-12-01-gpu-quality.md` B2): Mr.J's context is a quantized
graph (8-bit weights, 16-bit activations from fixed ranges) that clips the
outlier activations of the darkest pixels. **Exports converted with 1.0.12 or
earlier carry Mr.J's decoder and keep the dots until they are converted again**
(inferred from the download code those versions used). The phone-built
decoder is slower: 1.6 to 2.5 s per 1024 px decode against 1.2 to 1.3 s.

### Prediction type

Prediction type is a checkpoint/runtime contract, not a QAIRT version or graph
conversion option. NPuForge reads `modelspec.prediction_type` when it is `v` or
`epsilon` (also the common `v_prediction` spelling), then ComfyUI's
`modelspec.predict_key`, then the empty `v_pred` tensor that ComfyUI writes
into a v-prediction checkpoint and that NoobAI-XL V-Pred carries as its only
sign. The conversion screen always exposes an override because these optional
signs are absent or wrong in some community checkpoints. A checkpoint that says
nothing defaults to epsilon, preserving exports made before 1.0.8.

A v-prediction export contains an empty root entry named `V_PRED`. Compatible
LocalDream-based runtimes use it to launch with `--use_v_pred`; epsilon exports
do not contain the marker. This does not alter the QNN graph. See
[Prediction types](PREDICTION-TYPES.md).

### Downloads

| File | When | Source |
|---|---|---|
| SDXL VAE source (fp16-fix), 334.6 MB | First SDXL conversion on a phone, then compiled there and deleted | `huggingface.co/madebyollin/sdxl-vae-fp16-fix` (pinned commit), or a VAE zip imported in the Utility tab |
| SD1.5 inpainting difference, 1.72 GB | First plain-SD1.5 → inpainting conversion | `huggingface.co/AbrahamPJ/npuforge-sd15-inpaint-diff`, or a copy chosen with *Use downloaded file* |
| Older-chip tools, 56.1 MB | First build for an older chip ([below](#builds-for-older-chips)) | Hugging Face `AbrahamPJ/npuforge-oldchip-tools`, pinned commit `aec34ead`; or import `npuforge-oldchip-1.zip` in the Utility tab |

Downloads resume a partial file and alternate between huggingface.co and
`hf-mirror.com`, starting from the source chosen in the Utility tab (*Download
source*); until one is chosen, a mainland-China timezone starts with the mirror. The mirror was added for a field report from China
(27 September 2026: "downloads a little, then stops, dozens of times"); the
previous VAE download had no timeout, retry or resume. The mirror path is
checked from outside China only (it redirects to huggingface.co there); an
in-China result is still needed.

SD2, diffusers-layout checkpoints and arbitrary architectures are
unsupported. Anima (a 2B DiT) is not an app feature: an FP16 template exists
on a host, one DiT part compiles on the phone at 512 px (691 s, shell), and
the 1024 px part that Nightmare needs did not finish on the phone (flash
writes, [below](#device-and-resource-limits)); a PC is the route for it
([ROADMAP.md](../ROADMAP.md)). Required component names, shapes and dtypes must match the bundled
graphs. Standard architecture compatibility does not guarantee image quality:
the UNet retains the template's calibration rather than being recalibrated for
each checkpoint. VAE internal arithmetic is FP16 despite float32 external I/O;
a checkpoint requiring float32 VAE arithmetic may not work faithfully.
BF16 checkpoint and adapter inputs are expanded into FP32 before the existing
weight conversion; this does not enable BF16 graph execution. F64 tensors (some
CivitAI SD1.5 files mix them in) are read as FP32, each value rounded to the
nearest float32, so they convert exactly like an F32 file holding those values;
a finite value beyond float32 range is refused when read, so the int8 UNet
weights (whose integer rules have no non-finite check) cannot take it in as an
infinity. Tensors the conversion does not read (schedule buffers, `position_ids`,
`model_ema.*`) are not checked, whatever their dtype.

See [SD1.5 components](SD15-COMPONENTS.md),
[SDXL components](SDXL-COMPONENTS.md) and [SDXL.md](SDXL.md) for contracts.

### SD1.5 inpainting checkpoints

A checkpoint whose `conv_in` takes 9 channels selects the separate inpaint
template (`template_inpaint/`) and exports an `INPAINT` marker file. Host and
phone measurements are in [SD15-INPAINT.md](SD15-INPAINT.md): weight packs
match byte-for-byte, and phone renders of two inpaint checkpoints score
29.9–32.3 dB inside the mask against their own-calibrated builds. A test APK
converted DreamShaper 8 inpainting in-app and the export inpainted correctly in
Nightmare Mobile 1.6.033, the first version that reads the `INPAINT` marker and
runs npuforge's float32 SD1.5 VAE (earlier versions fail every npuforge SD1.5
export at `vae_encode`). Fancy-Ai inpaint support is unknown.

An ordinary 4-channel checkpoint can also be converted into an inpainting model
(add-difference): the app downloads the SD1.5 inpainting difference listed
under Downloads and adds it after any LoRA
([SD15-INPAINT.md](SD15-INPAINT.md#in-the-app)). A LoRA baked into a native
9-channel inpaint checkpoint may carry a `conv_in` module trained on a
4-channel UNet, so its delta is 4 input channels wide: that delta goes into
channels 0 to 3 (the latent) and channels 4 to 8 (mask and masked image) keep
the checkpoint's weights. Any other shape mismatch still stops the conversion.
This is host-tested only (`tests/test_inpaint_lora.py`, `tplconv` against
`tools/lora_merge.py`), not yet run on a phone; 1.0.13 and earlier stop the
conversion with `lora delta ... does not fit weight`. Few adapters train
`conv_in` at all (kohya's conv LoRAs leave it out; LyCORIS-style full adapters
can include it).

### SDXL inpainting checkpoints are refused

Every SDXL template, plain and Swap, maps a 4-channel `conv_in`; there is no
9-channel SDXL template. An SDXL checkpoint whose `conv_in` is wider (a
9-channel inpainting UNet, or any other width) is refused when the file is
inspected, in the app (`CheckpointInfo.convInRefusal`, so Convert stays
disabled) and in the PC kit (`plan()`), with the same message: convert the
regular version of the model and inpaint with it in the generating app.
Before this check (reported by a tester, TG-040) such a file passed
inspection as SDXL and an SDXL Swap conversion stopped in tplconv on
`unet_conv_in_a_weight: source size or permutation rank mismatch`; with the
PC kit's `--kind swap --features inp --experimental` the 9-wide inpaint
difference would have been added on top of the UNet's own inpaint weights,
with matching shapes and no error. Host-tested only (unit tests); no phone has
inspected such a file with this build. Mapping a native 9-channel UNet into
SDXL Swap's `inp` branch (channels 0-3 to the sample conv, 4-8 to the inpaint
conv, no difference added) is an open option, not built.

### SD1.5 extra sizes and 231-token prompts

**Status: compiled and measured on a phone; the two sizes render in Nightmare
Mobile (measured in 1.6.359), and 231-token prompts in Nightmare Mobile 1.6.364
or newer.** Sizes: S25 Ultra (v79), npuforge 1.0.12-preview built from
`0169258`, DreamShaper 8, Nightmare Mobile 1.6.359, 2026-12-01
([notes/2026-12-01-phone-tests-2.md](../notes/2026-12-01-phone-tests-2.md)).
231-token prompts: S25 Ultra (v79), an npuforge 1.0.13 export, Nightmare
Mobile 1.6.363 (released as 1.6.364), 2026-12-02 (below).
Host and simulator measurements:
[notes/2026-12-01-sd15-512x768-231tok.md](../notes/2026-12-01-sd15-512x768-231tok.md).

A plain SD1.5 conversion can carry, beside its 512 × 512, 77-token `unet.bin`:

| Choice | Export entry | Manifest key | Patch in the export (phone) | Simulator accuracy (v73) |
|---|---|---|---|---|
| 512 × 768 (portrait) | `512x768.patch` | `sizes` | 7,231,854 B | 40.9 dB, same as 512 × 512 (40.5 dB) |
| 768 × 512 (landscape) | `768x512.patch` | `sizes` | 4,362,340 B | 40.9 dB |
| 231-token prompts | `231_masked.patch` | `long_prompt` | 3,228,767 B | matches the 77-token graph to 61 dB on short prompts |

- **How:** each choice is a different model lib for the same recipe and weight
  pack (`template/res/<variant>.zst`, a zstd patch of the template lib, 1.1 MB
  in the APK in all). The phone rebuilds the lib with `libzstdpatch.so`,
  compiles the same pack through it, and stores the result as a zstd patch of
  `unet.bin` (`zstdpatch diff`, level 3, content size and checksum in the
  frame). Each choice is **one more UNet compile** after the main one. A patch
  applies on the phone in about 1.6 s.
- **Compile cost on the phone** (measured, phone in normal use by its owner):

  | Compile | Time | Peak RSS (VmHWM) | Against the main compile |
  |---|---|---|---|
  | Main UNet, sizes run | 173.9 s | 4.90 GiB | |
  | 512 × 768 | 341.8 s | 6.83 GiB | 1.97x time, **+39 % memory** |
  | 768 × 512 | 339.4 s | 6.20 GiB | 1.95x time, +27 % memory |
  | Main UNet, 231-token run | 179.7 s | 4.79 GiB | |
  | 231-token | 164.6 s | 4.85 GiB | 0.92x time, +1 % memory |

  The conversion with both sizes took 16 min 46 s and the one with 231 tokens
  8 min 28 s. Lowest MemAvailable during the two size compiles was about
  0.75 GB on this 12 GB phone: no kill, but the closest to the edge of any run
  that day. On a phone of 10 GiB or more the variant compiles do not use the
  storage-backed allocator; phones under 10 GiB use it, as for the main UNet.
  The app's cost text says "up to about 40% more memory" (it said 30 % from the
  host figures before this measurement). Each variant also needs about 0.9 GB
  of extra storage while its context exists, until its patch is made.
- **Renders in Nightmare Mobile 1.6.359** (measured; 20 steps, default CFG,
  three prompts with fixed seeds). Nightmare listed 512 × 512, 512 × 768 and
  768 × 512 for the imported export.

  | Size | UNet call | VAE decode | Render (app's run time) |
  |---|---|---|---|
  | 512 × 512 | 71 to 76 ms | 289 to 316 ms | 3.5 to 3.75 s |
  | 512 × 768 | 109 to 113 ms | 2 calls of 305 to 313 ms | 5.3 to 5.5 s |
  | 768 × 512 | 107 to 115 ms | 2 calls of 299 to 318 ms | 5.4 to 5.6 s |

  Switching size relaunches Nightmare's backend with `--patch`, which costs 3.5
  to 5 s once. By eye, all nine renders are clean: no corruption, seams or
  stretched subjects, and the 512 × 768 portrait is coherent.
- **512 × 768 is the transposed landscape graph.** The direct portrait graph
  compiled to a program 13 dB less accurate on the simulator (27.2 dB, v73 and
  v79); the shipped variant runs the 768 × 512 graph on the transposed latent
  with transposed 3 × 3 kernels, which scores like 512 × 512 on the simulator
  and renders correctly on the phone. The direct graph was never compiled on a
  phone.
- **Only plain SD1.5.** Not for inpaint, Swap or SDXL: Nightmare applies
  resolution patches to plain SD1.5 models only, and no other template has
  variants. Sizes and 231-token prompts are not combined: the size patches are
  77-token graphs and the 231-token graph is 512 × 512 only.
- **VAE at other sizes:** Nightmare decodes them with its tiled 512 decoder
  (two decoder calls per non-square render on the phone). In fp32, tiling
  alone puts the decode 28 to 37 dB from a full-image decode (host), though no
  seam was visible on the host or in the phone renders.
- **231-token prompts render in Nightmare Mobile 1.6.364 or newer**
  (measured in 1.6.363, the build released as 1.6.364, on the S25 Ultra,
  2026-12-02). Nightmare reads the `long_prompt` block of
  `swap_features.json`, splits the prompt into chunks of 75 tokens (BOS,
  tokens, 49407 padding; at most three), runs its CLIP once per used chunk
  and binds `text_embedding` [1,231,768] and `encoder_attention_mask` [1,231]
  by name (1 over a used chunk, 0 elsewhere). It applies the patch to every
  512 × 512 launch when `231_masked.patch` is in the folder, with no relaunch
  per prompt; a folder without the file stays at 77 tokens, and 512 × 768 and
  768 × 512 always count 77. Measured with an npuforge 1.0.13 export
  (DreamShaper 8, *231-token prompts*, zip of 1,307,490,689 B, conversion
  about 7 min), 20 steps, seed 7:

  | Check | 231-token graph | 77-token graph |
  |---|---|---|
  | Short prompt | 27.8 dB against the 77-token render, no visible difference | |
  | A 105-token prompt ending "she wears a bright red wide-brimmed hat and a yellow raincoat" | the red comes through (drawn as a red umbrella); the yellow raincoat does not | no red (the prompt is cut at 77 tokens) |
  | UNet step | 164 ms | 143 to 149 ms |
  | Render | 4.3 s | 3.6 s |
  | Backend launch | 4.0 s | 3.0 s |

- **Other chips:** only v79 was compiled on a phone, and renders so far are
  v79 only; the host compiled v73 (and v79 for 512 × 768). Builds for older
  chips accept the choices, untested.

## LoRA behavior

Adapters are merged into the UNet weights before quantization and into the
checkpoint-owned CLIP weights before the text encoders are written. Their
strength is baked into the exported model, with no separate adapter computation
at inference. Multiple adapters can be stacked; each strength combination
produces a separate exported model. The app's strength slider spans −1.0 to 2.0.

| Implemented                                                                                          | Outside current support                                                       |
|------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|
| Standard kohya `lora_down`, `lora_up`, optional `alpha`                                              | General PEFT/diffusers adapter file layouts                                   |
| Attention, ResNet, input/output convolution, down/up sampling and time/additional embedding mappings | Arbitrary adapter naming schemes                                              |
| Linear and convolution down weights with a 1×1 up kernel                                             | Spatial up kernels and format-specific LoCon/LyCORIS/LoHa/DoRA/IA3 arithmetic |
| F16/F32/BF16/F64 adapters (F64 read as F32)                                                          | Other weight dtypes                                                           |
| UNet merging                                                                                         | Text-encoder LoRA in SD1.5 Swap and SDXL Swap exports (see below)             |
| Kohya text-encoder merging (`lora_te_`, `lora_te1_`, `lora_te2_`), host-tested only                  | Text-encoder embeddings, CLIP-G `text_projection`, PEFT `text_encoder.*` keys |

Kohya adapters may use module names derived from diffusers; that naming support
is distinct from accepting a PEFT/diffusers adapter file format. DMD2-related
ResNet and sampling mappings are implemented. Native and Python tests cover
those mappings with both F16 and F32 weights.

A newly added adapter starts at strength 1.0 (0.8 up to 1.0.12). Every export
with baked adapters lists them in the manifest's `baked_loras` (file name,
strength, the first 10 hex digits of the file's SHA-256, as CivitAI's AutoV2).
A baked speed LoRA, recognised by its file name or `ss_output_name` /
`modelspec.title` (`SpeedLora.recipeFor`: DMD2, LCM, Lightning with its step
count, Hyper-SD, Turbo), also gives the export a `config.json` with
`default_scheduler`, `default_steps` and `default_cfg`, the keys Nightmare
Mobile and Local Dream read: LCM Trailing (`lcm_trailing`), 8 steps, CFG 1
for DMD2; LCM, 8 steps, CFG 1 for LCM-LoRA; DPM++ 2M at the named step count,
CFG 1 for Lightning, Hyper-SD and Turbo (Hyper-SD's CFG variant: CFG 5).
`lcm_trailing` exists from Nightmare Mobile 1.6.362; an older Nightmare drops
an unknown `default_scheduler` and opens the export at its own default sampler
(steps and CFG still apply). Without `config.json` Nightmare opens an export at
DPM++ 2M, 20 steps, CFG 7.5, which gives a baked speed LoRA no speed-up
([notes/2026-12-01-speed-loras.md](../notes/2026-12-01-speed-loras.md)).
Host-tested only; no export with these defaults has been rendered on a phone.

**Speed LoRAs (DMD2, LCM, Lightning, Hyper-SD, Turbo): bake them into a plain
export.** Findings from the host, a rented GPU and the x86 HTP simulator
(2026-12-01, notes §9; SDXL base, no phone render of a baked export yet):

- **The bake is complete.** The seven public SDXL speed LoRAs checked (DMD2
  F32 and F16, Lightning 4- and 8-step, LCM-LoRA, Hyper-SDXL 8-step and
  12-step CFG) are kohya files, and the native merge maps 788 of 788 UNet
  modules with no unmatched tensor in each (host). In the simulator a baked
  DMD2 keeps its effect on the UNet output (gain 0.97 to 0.99, cosine 0.98
  to 0.99), with about 4 % extra output error at t = 499 from activation
  ranges calibrated without distilled trajectories (27.8 dB against 44.8 dB
  for the same pack without DMD2).
- **A Swap export's run-time LoRA carries only part of the effect.**
  Nightmare feeds only the template's 750 linear LoRA targets, which hold 70
  to 92 % of these LoRAs' weight change (the 3x3 convs are dropped without a
  message), and 28 of those targets (`time_emb_proj`, 1x1 `conv_shortcut`)
  have activation windows too narrow to pass a LoRA. In the simulator a Swap
  export delivers 27 to 42 % of DMD2's full per-call effect (cosine 0.63 to
  0.73). In emulated renders DMD2 stays recognisable with some ghosting;
  Lightning 4-step goes soft and washed. On the phone (2026-12-02, notes §9g)
  Nightmare 1.6.363 feeds the 750 targets exactly as packed: an Illustrious
  XL Swap export with DMD2 at 1.0 had 750 of 750 targets matched at rank 64,
  and the `lora_S` range equal to the emulation's (1.02e-3 / 9.8e-5 / 1.5e-5
  max / median / min). Its picture is 10.7 dB from the same seed without the
  LoRA (20 steps, CFG 7.5), so the remaining loss is the graph's (the unfed
  convs and the narrow windows), not the app's.
- **Sampler first.** In full precision DMD2 is right only on LCM-type
  sampling: on any Euler list it turns textured or washed out. Nightmare's
  LCM list (999/759/499/259 at 4 steps) is close to DMD2's own
  (999/749/499/249; 23.2 dB); LCM Trailing runs DMD2's own list. Lightning
  4-step needs the correct trailing list; Nightmare's Euler, Euler A and DPM++
  SDE were one step off (no t = 999) up to 1.6.359 and are fixed in 1.6.362.
  DPM++ 2M's list was already right, so the Lightning, Hyper-SD and Turbo
  defaults name it.
- **Speed comes only from fewer UNet calls**: 4 to 8 steps at CFG 1.0
  (which skips the unconditional pass) against 40 calls at 20 steps and
  CFG 7.5.
- Strength 0.8 is a needless partial distillation: in full precision it
  changes the picture (14.6 dB) without blurring it. New LoRAs start at 1.0.

### Text-encoder LoRA

**Host-tested only; not yet measured on a phone.** `componentconv` merges kohya
text-encoder modules into the checkpoint's CLIP tensors in checkpoint space,
before any graph rule reads them:

    W' = W + strength × (alpha / rank) × (up @ down)

The arithmetic is float32 (rank terms summed in order into a zero buffer, scaled
once, then added; stacked adapters in the order given). Each merged tensor is
then rounded to the checkpoint tensor's own dtype (F16 and BF16 round to nearest
even, F32 is unchanged; an F64 tensor was read as F32 and stays so), exactly as if the merged checkpoint had been saved and
then converted. A missing `alpha` means alpha = rank. The CLIP's usual encodings
(FP16 CLIP-L, INT8 CLIP-G) follow unchanged.

The key map is built forwards from each checkpoint key, as for the UNet:

| Checkpoint tensor                                                                         | Kohya module                                                  |
|-------------------------------------------------------------------------------------------|---------------------------------------------------------------|
| `cond_stage_model.transformer.text_model.encoder.layers.N.<m>.weight`                     | `lora_te_text_model_encoder_layers_N_<m>`                     |
| `conditioner.embedders.0.transformer.text_model.encoder.layers.N.<m>.weight`              | `lora_te1_text_model_encoder_layers_N_<m>`                    |
| `conditioner.embedders.1.model.transformer.resblocks.N.attn.in_proj_weight`, row thirds   | `lora_te2_text_model_encoder_layers_N_self_attn_{q,k,v}_proj` |
| `...resblocks.N.attn.out_proj.weight`, `mlp.c_fc.weight`, `mlp.c_proj.weight`             | `lora_te2_..._N_self_attn_out_proj`, `_mlp_fc1`, `_mlp_fc2`   |

`<m>` is `self_attn.{q,k,v,out}_proj`, `mlp.fc1` or `mlp.fc2` (with underscores
in the module name): the CLIP attention and MLP layers that kohya trains. CLIP-G
is stored in OpenCLIP naming with a fused q/k/v matrix, so the q, k and v deltas
land in rows 0 to 1279, 1280 to 2559 and 2560 to 3839 of `in_proj_weight`. A
typical SDXL kohya adapter has 264 text-encoder modules (72 CLIP-L, 192 CLIP-G).
All 264 have a checkpoint tensor in the key map, and a conversion merges 258.
Only tensors the exported graph reads are merged, and the SDXL graph takes
CLIP-L's penultimate output, so it never reads CLIP-L's twelfth layer (layer 11).
That layer's six modules (18 tensors) cannot change the output. The log counts
them as "modules for layers this graph does not read (no effect)", without a
warning. SD1.5 works the same way: the default clip skip 2 graph merges 66 of 72
modules, clip skip 1 merges all 72. "Unmatched" and the warning are left for
tensors that are really unsupported or have no checkpoint tensor.

`tools/te_lora_merge.py` is the Python reference. Converting its merged
checkpoint must give the same bytes as `componentconv --lora` on the original;
`tests/test_te_lora.py` checks this on synthetic CLIPs in F16, F32, BF16 and F64 with
every CLIP encoding, fused q/k/v slicing and stacked adapters, and on one
real-sized layer of each text encoder. The real SD1.5 and SDXL checkpoint key
sets, with kohya module names and shapes, check the key map (native against
Python), for all keys and for the keys the shipped graphs read. These are host
checks: no phone conversion or render with a text-encoder LoRA has been made, so
its effect on images is unmeasured here.

Both sides of that check were written in this repository from one reading of the
kohya format, so a shared misreading would pass it. Two checks use an independent
loader instead. `tests/test_te_lora_diffusers.py` applies one adapter with
diffusers and PEFT and with `tools/te_lora_merge.py` to tiny synthetic CLIPs (real
key names, three layers, random weights): on 24 December 2026 (transformers
5.17.0, diffusers 0.40.0, PEFT 0.21.2) the outputs agreed within 0.01% of the
LoRA's effect for the SD1.5 CLIP, CLIP-L and CLIP-G, and swapped q/v rows, the
opposite sign and half strength were caught. That covers the module names, the
fused row order, alpha / rank and the sign, not a real adapter or the MNN files.
For those, `tools/te_lora_check.py` compares the merged CLIP, run in MNN, with diffusers and PEFT applying the same
file to the same checkpoint and token ids: SD1.5 clip skip 1 or 2, SDXL's
penultimate CLIP-L and CLIP-G states and CLIP-G's pooled output. It reports how
much of the reference LoRA's effect the export carries (cosine and gain of the
output change). **It has not been run on a real checkpoint yet**: there is no
encoder-output measurement of an export, and its pass limits (cosine 0.95, gain 0.9 to 1.1) are starting
values. A run needs a Linux host with a real checkpoint and adapter. It counts
only together with its negative controls (`--native-lora` with half the strength,
the opposite sign and another adapter, with `--expect mismatch`).

**Swap exports do not bake text-encoder LoRA.** SD1.5 Swap and SDXL Swap reject
baked LoRAs, because the generating app applies the UNet half per render through
the graph's LoRA inputs. Baking only the text-encoder half into the exported CLIP
would leave it active on every render, with or without that LoRA chosen, and
would tie the export to one adapter's text conditioning. The generating app
cannot apply text-encoder LoRA per render yet; the measured route for that is a
merge into a cached CLIP copy at load ([SDXL-SWAP-TEMPLATE.md](SDXL-SWAP-TEMPLATE.md)).
Swap behavior is therefore unchanged.

**Extra unmatched or unsupported tensors warn; they do not reject the whole
adapter.** Recognized UNet and text-encoder layers continue to merge. An adapter
whose tensors are all text-encoder tensors is accepted when at least one module
matches the CLIP, and leaves the UNet unchanged. An adapter that matches neither
the UNet nor the CLIP still fails, as do invalid shapes that cannot be
multiplied, non-finite adapter weights and an alpha that is not one finite
value. A mixed-format file may therefore produce a partial merge; warning-only
behavior is not full support for its unsupported features.

The text-encoder merge decodes a whole CLIP tensor in float32 (the largest,
CLIP-G `mlp.c_fc`, is 26 MB) and frees it after the last graph rule that reads
it. The UNet merged-weight cache retains at most 128 MiB of payloads. Temporary merge
buffers and source mappings are additional memory; this is not a process-wide
RAM cap. Evicted tensors are recomputed with the same arithmetic.

Historical nubia NX789J reports include successful DMD2 F16/F32 conversion and
generation before the component update. The latest test build also received a
successful report after mapping and compatibility fixes. Controlled comparisons
of adapter effect and broader adapter coverage remain outstanding.

## Device and resource limits

- Android 13+ (`minSdk 33`) and ARM64 are required.
- A phone's brand, advertised RAM or newer chip number does not establish
  DSP/context compatibility; see the chip-specific entries below.
- SDXL compilation uses storage-backed allocations, including small-object
  pooling. Available storage and I/O performance matter alongside physical RAM.
  Backing allocation totals are not resident-memory measurements.
- **Free-storage gates.** A compile that uses the storage-backed allocator
  checks free space in its work directory first and stops with a message
  naming the amount: SDXL UNet 14 GB, SDXL VAE 8 GB, SD1.5 UNet on a low-RAM
  phone 5 GB (`Converter.heapStorageNeed`). Measured on the S25 Ultra
  (2026-12-01): the SDXL UNet compile's heap files peaked at 12,640 MiB and the
  SDXL VAE decoder's at 7,077 MiB (encoder 3,948 MiB), while the earlier check
  asked for about 1.3 GB; that run passed only because space had been freed
  first. The gates are those peaks plus margin, from one checkpoint. The SDXL
  VAE source download still checks only its own size plus 1 GB.
- **The copy of a checkpoint or LoRA checks its own size first** (the size the
  document provider gives; none given, the copy decides) and stops with the
  megabytes needed and free (`Converter.importNoRoom`). It adds no margin: it
  only refuses a copy that is certain to fail. ⚠ A conversion can still run
  out of space later (the weight pack, a compile without the storage-backed
  heap): the tool then fails with its own message and the report keeps what it
  could write. Before 2026-12-24 a disk that filled during a conversion could
  close the app with no message, because the report's own write error replaced
  the failure (`ReportLines`), and `tplconv` did not notice a failed write at
  all (it left a full-size pack with zeros and exit status 0).
- **An SDXL conversion with the all-files heap writes about 0.3 TB to the
  phone's flash.** Measured on the S25 Ultra in the app (WAI-REALISM-Illustrious
  v1.0, VAE already cached, 2026-12-01,
  [2026-12-01-phone-tests-3.md](../notes/2026-12-01-phone-tests-3.md)): the UNet
  compile wrote 309.7 GB in 36.6 min (24 GB read, 5.59 GiB peak RSS, heap peak
  12,640 MiB), the whole conversion 328 GB in 40 min 38 s; the compiler was
  waiting on I/O in 43% of samples (0.55 cores on average). From the shell the
  same compile wrote 300.2 GB in 1,196 s. Cause (kernel settings plus the
  heap's own counters): dirty pages are written back after 2 s or past 25 MiB,
  and the compiler churns its memory (152 GB of blocks over 1 MiB allocated in
  10 min, 143.7 GB of it freed within a second), so the scratch goes to flash.
  This also explains the 35 to 37 min UNet compile against 437 s reported in
  September. On a 12 GB phone in use, the ordinary allocator (RAM plus
  compressed swap) ran out of headroom (MemAvailable 1.5 GB) after 55 s. An
  anonymous share for the scratch blocks cut writes about 6.6x over the first
  two thirds of the compile and ran faster, but **no such compile has finished
  yet**: three were stopped by the test's MemAvailable guard in the last phase,
  which takes about 2 GB more, two vanished at about 460 s (most likely adbd
  restarting, which kills what adb shell started; inferred), and a smaller share wrote nearly as much as all
  files. The app therefore keeps the share off and still writes about 0.3 TB
  per SDXL conversion
  ([2026-12-01-heap-writes.md](../notes/2026-12-01-heap-writes.md)). The
  conversion report records each tool's bytes written ("Storage I/O of ...").
  Earlier, in a shell compile of one Anima DiT part at 1024 px (not an app
  feature; S25 Ultra, 2026-12-01,
  [notes/2026-12-01-phone-tests-2.md](../notes/2026-12-01-phone-tests-2.md)),
  the compiler with the same allocator became I/O bound on its own heap files
  (13.5 GiB heap peak, process in state D, 0.5 to 1 core busy) and had written
  637 GB (`/proc/<pid>/io` `write_bytes`) against 15.6 GB read when it was
  stopped by hand after 42 min, unfinished. That is flash wear, not only time.
- **An in-app SDXL conversion took 60 min 28 s** on the S25 Ultra
  (WAI-REALISM-Illustrious v1.0, 2026-12-01): copy 16.0 s, CLIPs 18.9 s, SDXL
  VAE 21.4 min including the download, UNet weights 210.8 s, **UNet compile
  34.7 min** at 5.87 GiB peak RSS, zip 15.0 s; lowest MemAvailable 2.19 GiB,
  lowest free storage 8.8 GiB. A plain SDXL conversion recorded in September
  took 437 s in all. The cause is unknown: the phone was fast charging from a
  low battery, thermally throttled at times and in use, and nothing in the
  report points at a failure. A repeat on an idle, cool phone is needed.
- **Low-RAM mode:** phones reporting under 10 GiB compile the SD1.5 UNet with the
  same allocator. Two reports from one 8 GB SM8450 (7.5 GB reported) showed the
  plain and inpaint UNet compiles with the same anonymous-memory profile, both
  peaking near 4.3 GB; the inpaint run was killed at 0.60 GB available, the plain
  run survived the same peak at 0.66 GB. On the S25 Ultra (shell, same app
  binaries, DreamShaper 8 pack) the allocator took the compiler's anonymous peak
  from 2.89 GB to 0.03 GB and lowest `MemAvailable` from 1.28 to 5.81 GB, cost
  70 s → 157 s and ~4.6 GB of temporary storage, and produced a context binary
  identical to a normal compile apart from the 2 bytes that differ between any
  two normal compiles. **Not yet run inside the app on an 8 GB phone.**
- The checkpoint and LoRA copies are deleted after the weight stage, before the
  compile, and each output is deleted once it is in the export ZIP. The
  low-RAM mode's ~4.6 GB storage figure above predates both changes; the
  2026-12-01 SDXL figures do not.
- **Converted models are specific to the phone's chip.** On the phone, the
  compiler builds each context for the device's own HTP arch, not the
  `dsp_arch` in `htp_config.json`: contexts compiled on the S25 Ultra report
  dspArch 79 / socModel 69 whether the config said v73 or v69 (checked with
  `qnn-context-binary-utility`, 28 September 2026). A context runs only on its
  arch or newer, so convert on the phone that will generate; an export made on
  an 8 Elite will not load on an 8 Gen 2. The configs' graph options (VTCM, O,
  finalize settings) do apply. A newer phone can build for an older chip
  through emulation instead ([Builds for older chips](#builds-for-older-chips)).
- **Snapdragon 8 Gen 1 / 8+ Gen 1 (SM8450/SM8475, v69): SD1.5 supported from
  1.0.5.** The compiler needs the device's HTP libraries; v1.0.3 removed V69,
  and the compiler then exited at once (field report, 27 September). 1.0.5
  restores them. Field result, 28 September: an 8 GB SM8450 converted SD1.5
  models and inpainted in Nightmare Mobile with the test build. SDXL is refused
  on these chips (`OldChip.sdxlNeedsNewerChip`): since 2026-12-24 when the
  checkpoint is picked, with Convert disabled, in the app's three languages.
  Before that the form offered to prepare the SDXL VAE, the service copied the
  whole checkpoint and only then refused, in English. Snapdragon 888 (v68)
  stays unsupported.
- **Chips known to be older than v69 are refused before a conversion starts**
  (`OldChip.unsupportedChip`): the v68 and v66 parts in QAIRT's device table
  (SM8350 / 888, SM8325, SM7325 / 778G, SM7350 / 780G, SM7315, SM8250 / 865
  and the v66 6- and 4-series). An SM8350 had copied the checkpoint and built
  the weights before failing at the compile with "Device Creation failure"
  (field report, 30 November). A chip the app does not know is still allowed
  to try; a "Device Creation failure" there is reported with the chip and its
  two likely causes (an unsupported NPU, or vendor DSP libraries missing or
  unreadable), with the tool log kept.
- **SM8735 (8s Gen 4) and SM8635 (8s Gen 3) take the integer SD1.5 VAE.**
  SM8735 is v73 without fp16 execution (Local Dream diagnostics, August 2026),
  and the FP16 VAE graphs failed there at their float32 to float16 node
  (`MODEL_GRAPH_OP_VALIDATION_ERROR`, three reports on 27 September). SD1.5
  conversions on these two chips now compile the integer VAE templates
  ([Builds for older chips](#builds-for-older-chips)). An integer-VAE export
  renders in Nightmare on a v79 phone. An SM8735 converted SD1.5 with 1.0.13
  and its log shows the integer VAE (`components_sd15/vae_encoder_int`,
  2 December, GitHub #16). No correct render on an SM8735 or SM8635 is shown
  yet: the only SM8735 renders, in Local Dream, ignored the prompt (#16). The
  fp16 refusals reported on an SM8735 (#11 on 1.0.12, #17 with no version
  given) match 1.0.12, which had no integer VAE. Another SoC without fp16
  still stops with a clear message.
  On an SM8635 the phone's own conversion compiles with 4 MB of VTCM
  (`OldChip.ownVtcmMb`, written into a copy of the template's config):
  every template config asks 8 MB, and an SM8635 refuses an 8 MB context
  ("vtcm size 8388608 unsupported", err 0x138d, field log). The SM8735 has
  8 MB (Nightmare Mobile's DeviceProbe, measured with `--device_info`) and
  keeps the configs as they are. No phone has compiled or loaded a 4 MB
  build yet (one compiled on a PC, 2026-12-24).
- **SM7635 (7s Gen 3), SM7675 (7+ Gen 3) and SM7750 (7 Gen 4) are treated as
  chips without fp16.** Measured (QAIRT 2.50's x86 compiler, 2026-12-24): it
  refuses the app's fp16 SD1.5 VAE for their SoC models 73, 70 and 86 with "The
  SocModel doesn't support FP16", exactly as for the SM8735 (85), and compiles
  the same file for the SM8550. So their own SD1.5 conversions take the integer
  VAE and SDXL is refused up front (`OldChip.hasFp16`). Not measured: anything
  on a phone, and an integer VAE or UNet compile for these SoC models. **Their
  VTCM size is unknown**, so the templates' 8 MB is kept (`OldChip.ownVtcmMb`);
  a chip with less would refuse it as the SM8635 does. They are offered no
  *Build for* targets.
- Active conversion inputs, backing files and outputs live under the app's
  `noBackupFilesDir/conversion-work`, outside Android's reclaimable cache.
  The service removes them explicitly after conversion.
- A foreground service, renewable wake lock and visible-screen keep-awake
  support long conversions. They do not prevent every allocation failure or
  process termination.

### Builds for older chips

A phone with a newer HTP than the target can build an export for an older
chip: *Build for* on the Convert tab, shown only when the phone is newer than
at least one target. Targets: v75 (8 Gen 3, SoC model 57), v73 (8 Gen 2, 43)
and v69 (8 Gen 1, 36), each with 8 MB VTCM; "v73, 4 MB" (8s Gen 3,
SoC model 68, 4 MB VTCM, no FP16); and "v73, 2 MB" (SoC model 68, 2 MB VTCM,
no FP16), the smallest v73 build. They are offered for SD1.5
models only: the SDXL UNet under box64 outgrew a 12 GB phone (below;
`OldChip.SDXL_MEASURED` stays false), and v69 will never take SDXL. SDXL for
an older chip is built on a PC instead ([PC conversion](PC.md); host-measured;
no PC-built SDXL or older-arch export has been loaded on a phone yet). An export built for
a target runs on that chip and newer ones; its name ends in the target
(`_v73`) and `swap_features.json` carries
`"target":{"id","dsp_arch","soc_model","vtcm_mb"}` before `detail`.

How: the phone's own QNN libraries always compile for the live DSP's arch
(table above), and only QAIRT's x86_64 backend compiles for a configured arch
([notes/2026-12-01-older-chip-builds.md](../notes/2026-12-01-older-chip-builds.md)).
So each compile records the template's graph with its weights
(`libgraphrec_record.so`, [native/graphrec](../native/graphrec)), then runs
the x86 `qnn-context-binary-generator` under box64 with the template's own
`htp_config.json` graph options and the target's `dsp_arch`, `soc_model`
and `vtcm_mb`. The SDXL VAE is cached per target (`filesDir/vae_sdxl_<id>`).

The x86 side is a separate 56.1 MB download (*older-chip tools*,
`npuforge-oldchip-1.zip`, 154.9 MB unpacked, SHA-256 pinned; built by
`tools/oldchip_bundle.sh`), hosted on Hugging Face `AbrahamPJ/npuforge-oldchip-tools`, pinned commit `aec34ead` (2026-12-01), or a file
imported in the Utility tab. Android denies an app `execve` of a file in its data
directory, so `libulexec.so` ([native/ulexec](../native/ulexec/ulexec.c))
maps the bundle's glibc loader and jumps to it. Three things were needed
inside the app (S25 Ultra, targetSdk 37, measured 2026-12-01):
`HOME` set (box64 0.4.3 dereferences `getpwuid()` otherwise and crashes);
a SIGSYS handler returning ENOSYS for system calls the app seccomp filter
forbids; and glibc patched so `set_robust_list` and `rseq` return ENOSYS
(`tools/oldchip_glibc_patch.py`), because glibc makes them with all signals
blocked and the filter then kills the thread.

Measured in the app sandbox (probe app with the same jniLibs and bundle
files, S25 Ultra, SD1.5 VAE decoder template and a real pack):

| Step | Result |
|---|---|
| Record the template lib with the pack | 0.08 s; recording byte-identical to the shell run |
| x86 compile for v73 / 43 / 8 MB | 37.3 s, peak RSS 2.04 GB; context reports dspArch 73, socModel 43 |
| x86 compile for v75 / 57 | 36.9 s, 2.05 GB; dspArch 75, socModel 57 |
| x86 compile for v69 / 36 | 27.0 s, 2.05 GB; dspArch 69, socModel 36 |
| Tiny two-conv graph, v73, direct and replayed | 1.8 s / 1.6 s; md5 identical to the PC's native x86 build |

The phone's own compile of the same graph takes 40 to 66 s at 1.75 GB.

Limits:
- **8s Gen 3 (SM8635, SoC 68) has 4 MB of VTCM.** A tester's SM8635 reported
  4 MB from its own HTP session (the DiT engine's log, 2026-12-22), and
  Nightmare Mobile lists the chip in `SOC_HAS_4MB_VTCM` (1.6.387). The 2 MB
  this app first gave it (2026-12-01) came from Nightmare 1.6.272's device
  sheet, which showed `FLOOR_VTCM_MB` = 2 because the SM8635 was then in
  none of its VTCM tables: an assumed floor, not a measurement. The
  "v73, 4 MB" target (`v73_4mb` in the PC kit) builds for it; "v73, 2 MB"
  stays as the smallest v73 build, since a context may ask for less VTCM than
  the chip has, but it compiles 3.5 times slower (below) and its contexts are
  bigger (integer decoder 98.7 MB at 2 MB against 60.2 MB at 8 MB, host
  compile). At 4 MB the integer VAE and the Swap UNet compile on a PC
  ([PC.md](PC.md), 2026-12-24); no phone has loaded them.
- **8s Gen 3 (SM8635) takes SD1.5 through an integer VAE.** The x86 compiler
  rejects the FP16 VAE graphs for SoC 68 (error 0xc26, the same failure as
  SM8735 below), so exports for the "v73, 4 MB" and "v73, 2 MB" targets, and
  SD1.5 exports converted on a phone without fp16 itself, use the
  integer VAE templates (`components_sd15/vae_{encoder,decoder}_int`: int8
  weights, uint16 activations and uint16 graph I/O with fixed scale/offset;
  `OldChip.integerVae`). Host measurements (2026-12-01,
  [notes/2026-12-01-integer-vae.md](../notes/2026-12-01-integer-vae.md)):
  decoder 44 to 53 dB mean, 40 to 50 dB worst PSNR against fp32 over seven
  SD1.5 checkpoints (three held out), about 9 to 18 dB below the FP16 VAE;
  both graphs and the plain SD1.5 UNet compile for SoC 85, SoC 68 (2 and
  8 MB) and SoC 43 with no FP16 kernels. The app has no integer SDXL VAE (the
  PC kit's is an experiment, above), so this target is SD1.5 only.
- **The "v73, 2 MB" export renders in Nightmare Mobile** (phone, S25 Ultra,
  DreamShaper 8, Nightmare 1.6.359, 2026-12-01,
  [notes/2026-12-01-phone-tests.md](../notes/2026-12-01-phone-tests.md)).
  Built in the app in 715.9 s (11 min 55 s), 3.5 times the 8 MB v73 target's
  203.6 s, because the compiler tiles much more with 2 MB of VTCM (the x86
  compiles of the decoder, 302.6 s, and the UNet, 276.4 s at 5.05 GiB, dominate);
  lowest MemAvailable 2.19 GiB. Its SoC 68 / 2 MB contexts, uint16-I/O VAE
  included, load and run on the v79 phone, and its renders score 49.62 and
  48.74 dB against the phone's own export for the same prompts and seeds (max
  difference 16 to 20 levels, 0.013 to 0.021 % of pixels off by more than 8).
  With the FP16 decoder swapped in, the render is bit-identical to the phone's
  own, so the whole difference is the integer decoder, within 1 to 2 dB of the
  host estimate. Not distinguishable at 1x. **Slower on this phone**: about
  200 ms per UNet call against 99 ms and 390 to 580 ms per decode against 290
  to 306 ms, so a 20-step render takes about 8.7 s against 4.7 s while the HTP
  runs at full clock. That is a 2 MB tiling run on an 8 MB v79 and says
  nothing about speed on a real SM8635. Not measured: a correct render on
  an SM8735 or SM8635 (the SM8735 renders in GitHub #16 ignored the prompt).
  The SD1.5 inpaint UNet compiles for SoC 85 (152.7 s) and SoC 68 with 2 MB
  (154.4 s), and the SD1.5 Swap UNet for SoC 85 (203.4 s against 201.5 s for
  SoC 43) and for SoC 68 with 4 MB (593 s beside other jobs), without an fp16
  kernel (x86 compiler, a 24-core share of a Xeon Gold 6342, 2026-12-24); none
  was loaded on a phone. Never compiled: the Swap UNet for SoC 68 with 2 MB.
- **Full SD1.5 export, measured in the app** (S25 Ultra, DreamShaper 8,
  2026-12-01, [notes/2026-12-01-oldchip-e2e.md](../notes/2026-12-01-oldchip-e2e.md)):
  *Build for v73* took 203.6 s against 176.6 s for the phone's own export,
  UNet compile 107.4 s at 4.13 GB peak (own: 87.8 s, 3.73 GB), lowest
  MemAvailable 2.32 GiB. All three contexts report dspArch 73 / socModel 43.
  Rendered in Nightmare Mobile 1.6.359 on the v79 phone, the v73 export gave
  images bit-identical to the phone's own export for two prompts, at the
  same speed. Not measured: a real v73 or v69 phone.
- That run needed one fix first: the bundle unpacked without execute bits and
  box64 refused the generator, so every target failed 4 s in. The app now
  sets them on install and before each compile (`OldChip.markExecutable`).
- **SDXL is not viable on a 12 GB phone.** The SDXL Swap UNet for v75, run
  from a shell: pack 123 s, recording 16.8 s, then the x86 compile was still
  in graph optimization after 27 min at 6.63 GB resident peak plus 2.1 to
  2.9 GB swapped, and the phone hung until forced off (the shell process had
  `oom_score_adj -1000`, so nothing could kill it). No context was written.
  A PC or rented x86 host runs the same generator: `pc/npuforge_pc.py`
  compiled plain SDXL for v75 and v79 on a rented host (3,042 s for both, at
  15.6 GB peak RSS; [PC.md](PC.md)), but no such export has been loaded on a
  v75 phone yet. A 16 GB phone is a projection, untested.
- The storage-backed compiler allocator is a bionic preload and does not
  apply under box64, so low-RAM phones (under 10 GiB) are not offered
  targets.
- Phones the app does not know (`OldChip.archOf`) see no selector.

### Recorded measurements

| Measurement                                                           | Scope                                                                                           |
|-----------------------------------------------------------------------|-------------------------------------------------------------------------------------------------|
| 117 seconds total conversion                                          | Original SD1.5 pipeline on Samsung SM-S938B; predates checkpoint-owned component conversion     |
| Approximately 4.8 GB peak compile RAM, 0.87 GB minimum `MemAvailable` | Historical SD1.5 run on the same 12 GB-class phone with normal apps open                        |
| 1.98 GB native weight-stage peak vs 5.07 GB Python                    | Historical SD1.5 comparison                                                                     |
| Approximately 4 GB free working storage; 1.3 GB finished model        | Historical SD1.5 pipeline; not current full-pipeline or SDXL requirements                       |
| 437 seconds total conversion, 15 seconds generation                   | Reported SDXL O=3 MOP run at 1024 × 1024, 8 steps, CFG 1, LCM/Karras; shared-component pipeline |
| 45.8 seconds generation                                               | Full-component `waiIllustriousSDXL_v170`, 1024 × 1024, 30 steps, CFG 7                          |
| 176.6 s conversion; 3.5 to 4.0 s per 512 × 512, 20-step render        | Phone, S25 Ultra, in the app, DreamShaper 8, Nightmare Mobile 1.6.359 (2026-12-01)              |
| 3,627.8 s conversion; 42 to 50 s per 1024 × 1024, 28-step render (warm) | Phone, S25 Ultra, in the app, WAI-REALISM-Illustrious v1.0, CFG 6, Nightmare Mobile 1.6.359; warm, charging, in-use phone (2026-12-01) |

The reported 41% phone RAM during the SDXL O=3 run was a snapshot, not a peak.
Neither a universal RAM bound nor reliable operation on 8 GB devices has been
established. Earlier Vivo/Nubia failures and the latest fixes are detailed in
[the investigation](SDXL-INVESTIGATION.md).

## Historical checkpoint-quality findings

### MistoonAnime: a corrupt file, not an anime failure

The historical MistoonAnime v3.0 conversion exited successfully and loaded, but
rendered saturated noise, and its maximum weight-span ratio against the
DreamShaper 8 template was 48 to 49 where photoreal checkpoints sit at 1.0 to
1.12. That was read as a UNet activation-range mismatch in anime checkpoints.

**The local file was corrupt** (found 2026-12-01,
`notes/2026-12-01-fp16-graph-ab.md`). It is 2,448,924,874 bytes and differs
from two public Hugging Face copies (2,132,635,618 bytes, SHA-256
`da52bf6d...`) from byte 312,053,358 onward: every UNet tensor, starting at
the VAE tensor `decoder.up.3.block.0.conv1.weight` that held the 516
non-finite values. PyTorch fp32 on the local file already predicts noise with a
spread of 0.04 to 0.08 instead of about 1.0, so it was broken before any
quantization. The genuine file has a maximum span ratio of 1.22 (photoreal
range) and through the DreamShaper 8 template scores 40.1 dB mean UNet SNR in
the QNN HTP simulator, no worse than DreamShaper 8 itself (39.2 dB).

So there is no measured SD1.5 checkpoint that the fixed activation ranges fail.
The same A/B found that the template's 16-bit activations cost only 0.3 to
0.6 dB on both checkpoints; its error is in the int8 weights (per-tensor
linears about 1.8 dB, int8 3x3 convs about 4.6 to 7 dB;
`notes/2026-12-01-fp16-graph-ab.md`). The historical MistoonAnime CLIP
comparison (0.363% median relative difference from stock SD1.5) was made on
the corrupt file and is not checked against the genuine one.

See [CHECKPOINT-FAMILIES.md](CHECKPOINT-FAMILIES.md) for the full measurements.

### Pony and Illustrious: SDXL components

A Pony diagnostic replaced only its seven CLIP files with checkpoint-owned
weights. Hash checks preserved the baseline UNet, both VAEs, tokenizer and model
markers. The reported successful output supports CLIP substitution as the
cause of that failure. The later full-component Illustrious result establishes
another working checkpoint; it does not isolate CLIP versus VAE effects or
establish compatibility with every derivative.

## Historical QAIRT 2.49 compatibility findings

Earlier SD1.5 experiments found an FP16 requirement in QAIRT 2.49 contexts that
some chips rejected. An 11-variant configuration sweep retained it; a 2.28
rebuild removed it. A five-prompt comparison recorded mean `extreme_frac`
0.0197 for 2.28 versus 0.0193 for 2.49, with approximately 12% greater latency.

These findings concern those SDK builds. They do not establish the same
behavior for current QAIRT 2.50. A load failure requires the actual device,
context and runtime diagnostics; “8 Gen 2 or newer” is not a support guarantee.

## Interpreting results

A successful weight stage, compilation and model load are separate from correct
image generation. Compare images or numerical outputs with a known reference
using the same checkpoint, conditioning, sampler, prediction type, seed and
steps. Correct latency alone is not evidence of correct model computation.
