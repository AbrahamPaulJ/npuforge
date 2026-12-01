# Phone tests: integer VAE in Nightmare, SDXL VAE built on the phone (1 December 2026)

Two questions, both on the S25 Ultra (SM8750, v79, 11.4 GB RAM):

1. Does a "Build for: v73, 2 MB" SD1.5 export (integer VAE, uint16 VAE I/O,
   new in `f43af7f`) load and render in Nightmare Mobile, and how close is it
   to the phone's own export?
2. Does the SDXL VAE that the app now compiles on the phone (FP16 fp16-fix
   template) decode without the grey dots that testers saw, and does Mr.J's
   old downloaded decoder show them on the phone too?

Setup (measured): `assemblePreview` built from `f43af7f` in 170.4 s
(`--no-daemon`), 166,227,229 bytes, installed over
the existing `com.abrah.npuforge.preview` (37.1 s streamed install over the
tailnet). The signed `com.abrah.npuforge` was not touched. Nightmare Mobile
1.6.359, driven headless through its `OpService` harness and local API, as in
[2026-12-01-oldchip-e2e.md](2026-12-01-oldchip-e2e.md). The branch moved to
`23964ec` (older-chip tools hosted) during the session; the APK under test is
`f43af7f`.

The phone was charging from about 11 % and was in use by its owner part of
the time, which matters for the render times (section 1.4).

## 1. Integer VAE: "Build for v73, 2 MB"

Checkpoint: DreamShaper 8 (`DreamShaper_8_pruned.safetensors`, 2,132,625,894
bytes, already on the phone from the earlier test). Defaults: text-to-image,
clip skip 2, epsilon. The older-chip tools imported earlier survived the
reinstall ("Installed." in the Utility tab); the x86 generator started without
an execute-bit error, so the bundle runs under this build (the first-import fix
and the per-run repair are both in it; which of the two made the files
executable was not separated).

### 1.1 Conversion (measured)

From the app's conversion report (stage markers, child start and exit, the
report's own VmHWM samples) and a 2 s phone-side sampler:

| Stage | v73, 2 MB (this run) | v73, 8 MB (earlier run) | This phone (earlier run) |
|---|---|---|---|
| Copy checkpoint, check | 2.7 s | 2.6 s | 2.2 s |
| CLIP | 1.9 s | 1.4 s | 1.2 s |
| VAE encoder weights | 0.9 s (`vae_encoder_int`, 111 entries, 34.4 MB pack) | 0.4 s | 0.4 s |
| VAE encoder compile (x86 under box64) | 90.5 s, 1.73 GiB | 23.4 s, 1.32 GB | 16.7 s, 1.00 GB |
| VAE decoder weights | 1.7 s (`vae_decoder_int`, 142 entries, 49.8 MB pack) | 0.7 s | 0.8 s |
| VAE decoder compile (x86 under box64) | 302.6 s, 3.33 GiB | 43.3 s, 1.99 GB | 36.5 s, 1.61 GB |
| UNet weights (tplconv) | 34.3 s, 1.83 GiB | 20.4 s, 1.83 GB | 26.0 s, 1.83 GB |
| UNet record + compile (x86 under box64) | 0.9 s + 276.4 s, 5.05 GiB | 0.5 s + 107.4 s, 4.13 GB | 87.8 s, 3.73 GB |
| Save zip | 3.2 s | 2.8 s | 4.3 s |
| **Total ("Done in")** | **715.9 s (11 min 55 s)** | 203.6 s | 176.6 s |
| Minimum MemAvailable | 2.19 GiB | 2.32 GiB | 3.09 GiB |

The 2 MB target costs 3.5 times the 8 MB one. The host build of the same
graphs showed the same ratio (decoder 229 s for SoC 68 at 2 MB against 50 s at
8 MB, notes/2026-12-01-integer-vae.md section 6): with 2 MB of VTCM the
compiler tiles much more. Swap stayed at about 9.6 to 10.9 GB free of 12 GB
throughout; nothing else on the phone was killed that I could see.

### 1.2 The export (measured)

- Name `DreamShaper_8_pruned_v73_2mb.zip`, 1,274,962,143 bytes (name field
  prefilled with `_v73_2mb`). Status line: "for v73, 2 MB (8s Gen 3)".
- `swap_features.json`:
  `{"schema":2,"producer":"npuforge 1.0.12-preview","template":"template","family":"sd15","kind":"plain","prediction":"eps","text_tokens":77,"size":512,"soc":"SM8750","target":{"id":"v73_2mb","dsp_arch":"v73","soc_model":68,"vtcm_mb":2},"detail":{},"features":[]}`
- `clip_v2.mnn`, `token_emb.bin` and `pos_emb.bin` are byte-identical to the
  phone's own export (same clip skip).
- Contexts, `qnn-context-binary-utility` 2.50.0.260828 (the phone's ARM build
  for all three; the WSL x86 build for the two VAE contexts, same result):

| Context | Size | dspArch / socModel / vtcm | Graph I/O |
|---|---|---|---|
| unet.bin | 888,764,976 B | 73 / 68 / 2 | `sample`, `text_embedding`, `output` UFIXED_POINT_16, `timestamp` INT_32 (as every SD1.5 UNet) |
| vae_decoder.bin | 98,529,400 B | 73 / 68 / 2 | `input` [1,4,64,64] UFIXED_POINT_16 scale 0.00257664 offset -35955; `output` [1,3,512,512] UFIXED_POINT_16 scale 9.41969e-05 offset -36479 |
| vae_encoder.bin | 51,386,472 B | 73 / 68 / 2 | `input` [1,3,512,512] UFIXED_POINT_16 scale 3.0518e-05 offset -32768; `mean` scale 0.00291749 offset -39089; `std` scale 3.9572e-07 offset 0 (all [1,4,64,64] UFIXED_POINT_16) |

The VAE scales and offsets equal the host table in
notes/2026-12-01-integer-vae.md section 6, as they must (the encodings live
in the template). The decoder (98.5 MB) is the size the host measured for the
2 MB build (98.7 MB).

### 1.3 Nightmare renders (measured)

Both zips imported with the headless `model_import` (128 s for the two,
"ok ... SD 1.5 512x512"). Rendered through the local API (`txt2img`, 512x512,
20 steps, model defaults for CFG and sampler), the same prompts and seeds as
the earlier test. The backend log names
`--model_dir .../DreamShaper_8_pruned_v73_2mb` and that directory holds the
export's contexts (md5 checked), so **a v73 / SoC 68 / 2 MB context set loads
and runs on the v79 phone, including the uint16-I/O VAE**. No error or
warning in the backend log.

| Prompt, seed | Native export | v73, 2 MB export | PSNR | max abs diff | pixels with a channel off by > 8 |
|---|---|---|---|---|---|
| "a lighthouse on a cliff at sunset, detailed", 42 | md5 `e3f44fbd` (same as the earlier test) | md5 `82fe51d5` | 49.62 dB | 20 | 0.013 % |
| "portrait photo of an old sailor, wrinkled face, grey beard, dramatic light", 1234 | md5 `17411145` (same as the earlier test) | md5 `b2713b3f` | 48.74 dB | 16 | 0.021 % |

Where the difference comes from (measured): with the native FP16
`vae_decoder.bin` copied into the v73, 2 MB model, the sailor render is
bit-identical to the native one (md5 `17411145`). So the SoC 68 / 2 MB UNet
computes exactly what the phone's own UNet does, and the whole 48.7 to 49.6 dB
is the integer decoder. That matches the host estimate for DreamShaper
(decoder 50.67 dB mean, 46.65 worst; section 4 of the integer-VAE note) to
within about 1 to 2 dB. At 1x the images are not distinguishable; the x10
difference map shows fine noise in the beard and foliage texture
(`npuforge-work/2026-12-01-phone2/t1/strip_*.jpg`).

### 1.4 Render time (measured, with a caveat)

Per-step times from the backend log (`unet graph execution time`, two calls a
step with CFG; `vae decoder graph execution time`), interleaving the two
models with fresh seeds:

| Pair | Native: run, UNet call mean, VAE | v73, 2 MB: run, UNet call mean, VAE |
|---|---|---|
| seed 30 | 4,572 ms, 99 ms, 306 ms | 8,710 ms, 200 ms, 583 ms |
| seed 31 | 4,786 ms, 99 ms, 289 ms | 8,610 ms, 198 ms, 390 ms |
| seed 32 (throttled) | 12,423 ms, 292 ms, 294 ms | 14,213 ms, 300 ms, 383 ms |

While the HTP runs at full clock, the 2 MB UNet is twice as slow per call as
the phone's own (about 200 against 99 ms) and the integer decoder takes 390 to
580 ms against 290 to 306 ms for the FP16 one, so a 20-step render takes
about 8.7 s against 4.7 s. Once the phone throttles (thermal status 1 while
fast charging from 11 %, skin 41 C), both UNets drop to about 300 ms a call
and the difference nearly disappears; the first render pair (3.7 s against
6.9 to 9.7 s) and a second set (all about 12.5 s) were taken across that
change and are not a clean comparison.

Inferred, not measured: on a real SM8635 the 2 MB VTCM build is the one that
fits its HTP, so the slowdown seen here (a 2 MB tiling run on a v79 with
8 MB) says nothing about the speed on that chip. No SM8635 or SM8735 phone
was used.

## 2. SDXL VAE built on the phone, grey dots

Checkpoint: WAI-REALISM-Illustrious v1.0, fetched on the phone with curl from
the Hugging Face mirror `Lzzyb/waiRealism_v10` (`waiREALISM_v10.safetensors`,
6,938,040,682 bytes, 9.5 min). Its SHA-256 `1e6eb29c...98d4487d` equals the
CivitAI file used in the GPU and simulator study (notes/2026-12-01-gpu-quality.md),
so it is the same checkpoint. Converted with the phone's own target (SDXL has no
*Build for*), text-to-image, epsilon. The preview had no SDXL VAE cached, so the
app asked "Prepare the SDXL VAE" and built it in this conversion.

### 2.1 Conversion (measured)

| Stage | Time | Peak VmHWM | Storage-backed compiler heap, peak |
|---|---|---|---|
| Copy checkpoint, check | 16.0 s | | |
| CLIP-L and CLIP-G | 18.9 s | | |
| SDXL VAE source download (334.6 MB, pinned fp16-fix) | 58.4 s | | |
| VAE encoder weights, compile | 0.7 s + 349.5 s | 3.03 GiB | 3,948 MiB |
| VAE decoder weights, compile | 1.3 s + 870.9 s | 4.06 GiB | 7,077 MiB |
| **SDXL VAE in all** | **1,281 s (21.4 min)** | | |
| UNet weights (tplconv) | 210.8 s | 5.03 GiB | |
| UNet compile | 2,083.7 s (34.7 min) | 5.87 GiB | 12,640 MiB |
| Save zip | 15.0 s | | |
| **Total ("Done in")** | **3,627.8 s (60 min 28 s)** | | |

Minimum MemAvailable 2.19 GiB, minimum swap free 9.34 of 12 GiB, minimum free
storage 8.82 GiB (sampler; the report's own minimum is 9.36 GB). The phone
stayed responsive and was in use by its owner during the conversion. The VAE
cache key in the report: `fp16fix-235745af;qairt-2.50.0.260828;tpl-1;soc-SM8750`.

Not explained: the UNet compile took 34.7 min, against about 7 min for a whole
plain SDXL conversion recorded in September (437 s at O=3). This run was on
a phone that was fast charging from a low battery, thermally throttled at
times (section 1.4) and in use; nothing in the report points at a failure,
and the compiler kept about 10 cores busy when sampled at 29 min. A repeat on an
idle, cool phone would tell whether this is the template or the conditions.

Export `waiREALISM_v10.zip`, 3,913,466,591 bytes; `qnn_context.txt`
`231_masked_v1`, `swap_features.json` with `"template":"template_sdxl"`,
`"text_tokens":231`, no `target`. Contexts (phone utility, 2.50.0.260828):

| Context | Size | dspArch / socModel / vtcm | I/O |
|---|---|---|---|
| unet.bin | 2,657,755,360 B | 79 / 69 / 8 | float32 |
| vae_decoder.bin (built on the phone) | 153,706,608 B | 79 / 69 / 8 | float32 [1,4,128,128] in, [1,3,1024,1024] out |
| vae_encoder.bin (built on the phone) | 102,807,720 B | 79 / 69 / 8 | float32 |
| Mr.J's `vae_decoder.bin` (HF `Mr-J-369/Fancy-AI`, 124,145,576 B, SHA-256 `f318fe66...`, md5 `c2c03dc7...`) | | 75 / 57 / 8 | float32, same shapes |

### 2.2 A/B in Nightmare (measured)

Imported with `model_import` (237 s, "SDXL 1024x1024, 3731 MB"). Six
portraits, 1024x1024, 28 steps, CFG 6, negative "worst quality, low quality,
blurry": the five prompts and seeds of the GPU study (p0 seed 11, p1 22, p2 33,
p3 44, p4 55) and one whole-face prompt with a dark background (p5, seed 66).
Each was rendered twice: with the export as converted, then with Mr.J's
decoder copied over `vae_decoder.bin` in the imported model (Nightmare
force-stopped in between so its result cache could not answer). Everything else
(UNet, CLIPs, seeds, prompts) is the same, so both decoders received the same
latent (inferred from identical seeds and contexts; the images agree to 38 to
43 dB everywhere except the defects below).

Dot detector: pixels with luma below 50 in one decode that are at least 20
levels brighter in the other, grouped into 8-connected blobs.

| Portrait | PSNR phone-built vs Mr.J | Blobs dark in phone-built, lifted in Mr.J (of 4 px or more) | Blobs the other way (4 px or more) |
|---|---|---|---|
| p0 | 42.43 dB | 18 (15) | 2 (0) |
| p1 | 42.78 dB | 17 (16) | 0 (0) |
| p2 | 42.42 dB | 13 (12) | 4 (0) |
| p3 | 40.79 dB | 4 (2) | 2 (0) |
| p4 | 41.35 dB | 14 (9) | 0 (0) |
| p5 | 38.11 dB | 12 (9) | 3 (0) |

Looking at the crops (`npuforge-work/2026-12-01-phone2/t2/crops/`, each
phone-built | Mr.J | difference):

- **Mr.J's decoder reproduces the testers' grey dots on the phone**: a
  grey-blue blob 5 to 15 px across, lifted 30 to 57 levels, in the darkest
  part of each nostril (p0, p1, p5: both nostrils), on pupils and at their rim
  (p0, p1, p3), in the dark corner under the upper lid (p2), in a hair shadow
  (p0) and in the dark line between the lips (p5).
- **The phone-built FP16 decoder shows none of them**: the same places are
  dark and smooth, and the detector finds no blob of 4 px or more where the
  phone-built decode is lifted against Mr.J's in any of the six images.
  Isolated-pixel counts are similar for both (for example p0 41 against 60,
  p5 372 against 377).

This confirms the HTP-simulator result (notes/2026-12-01-gpu-quality.md B2)
on real hardware: the dots come from Mr.J's quantized decoder, and the app's
current SDXL path (VAE compiled on the phone since `d4c9f07`) does not have
them. Phone exports converted with 1.0.12 or earlier carry Mr.J's decoder and
keep the dots until they are converted again (inferred from the download code
those versions used).

Decode time (backend log, `vae decoder graph execution time`): phone-built
FP16 decoder 1,632 to 2,450 ms per image, Mr.J's 1,163 to 1,291 ms. The FP16
decoder costs about 0.4 to 1.2 s more per 1024 px image. UNet calls ran at 572
to 791 ms (two per step), so a 28-step render took 42 to 50 s once warm (the
first three renders, 74 to 91 s, include the model load and a hotter phone).
The phone-built encoder was not exercised (no img2img or inpaint render).

## 3. Findings and proposed fixes (no code changed)

1. **The SDXL VAE free-space check is far below what the build uses.**
   `SdxlVae.kt:146` requires the download size plus 1 GB (about 1.3 GB), but
   the decoder compile's storage-backed heap peaked at 6.9 GiB here (encoder
   3.9 GiB), and the UNet compile that follows peaked at 12.3 GiB on top of the
   6.9 GB checkpoint copy. This run passed only because 22 GB had been freed
   first (free storage fell to 8.8 GiB). Proposed: before starting an SDXL
   conversion, require roughly checkpoint size + 13 GB free (or check before
   each compile: 8 GB before the VAE decoder, 13 GB before the UNet) and say so
   in the "Prepare the SDXL VAE" text, instead of failing inside the compiler
   on a fuller phone. The thresholds are this run's peaks plus margin, from one
   checkpoint.
2. **SDXL UNet compile 34.7 min** (section 2.1). Not a bug yet; repeat on an
   idle, cool phone before drawing a conclusion.
3. **The 2 MB VTCM target is slow to build and to run on a newer phone**:
   11 min 55 s to convert (3.5 times the 8 MB target) and about twice the UNet
   time per step on the v79. Expected for that tiling; the build-for text could
   say the 2 MB export is for the 8s Gen 3 only and slower elsewhere. Wording
   suggestion, not measured on an SM8635.

## Clean-up

Done: the test models (`DreamShaper_8_pruned`, `DreamShaper_8_pruned_v73_2mb`,
`waiREALISM_v10`) deleted from Nightmare with `model_delete`, its selection
restored to `cuteyukimix` and its local API switched off (it was off before;
no listener on 8820 afterwards), its import inbox empty. Deleted on the phone:
the three export zips in `Download/npuforge/` (including the two left by the
earlier test), `DreamShaper_8_pruned.safetensors`, `waiREALISM_v10.safetensors`,
`npuforge-oldchip-1.zip` (now hosted, commit `23964ec`), the two conversion
reports saved today and the scratch directory under `/data/local/tmp`. Free
storage at the end: 29 GB (25 GB at the start).
`com.abrah.npuforge.preview` is now the clean `f43af7f` preview build; it keeps
its imported older-chip tools and the SDXL VAE it built (about 256 MB, in its
own files). The signed release app was not touched. Older directories in
`/data/local/tmp` from earlier sessions (`graphrec`, `vaeprobe`, `archprobe`
and others) were left as they were.

Kept on the PC (`npuforge-work/2026-12-01-phone2/`, about 4.8 MB): test 1 renders
and difference strips (`t1/`), the context JSON of every context checked
(`ctx_v73_2mb/`, `ctx_sdxl/`), test 2 renders as JPEG and the crops (`t2/`).
The conversion reports and memory logs stayed in the session scratchpad.
