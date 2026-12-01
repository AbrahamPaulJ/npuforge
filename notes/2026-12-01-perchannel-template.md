# Per-channel template weights: re-typed SD1.5 and SDXL templates (1 December 2026)

Follow-up to [2026-12-01-fp16-graph-ab.md](2026-12-01-fp16-graph-ab.md), which found the
W8A16 template weight-limited. Host only: the phone was offline, so nothing here is a
phone measurement. QAIRT 2.50.0.260828, x86 `libQnnHtp.so` as compiler and simulator, on a
rented Vast.ai box (Threadripper PRO 7995WX, 251 GB, RTX 4090; shared with other jobs, so
times are under load). Scripts, logs and score tables: `npuforge-work/2026-12-01-perchan/`
beside the repository (not in it).

## Question

Can the existing templates be re-typed, without re-quantizing activations or changing graph
IO, so that their weights are closer to the checkpoint? What does each step cost in context
size and compile memory, and what has to change on the phone?

## Method

- **Re-typing, not re-conversion.** `perchan_patch.py` (proposed as `tools/tpl_retype.py`)
  edits the shipped pack-loading `model_tpl.cpp` and its `recipe.json`. Every activation
  tensor, its encoding, the graph IO and all other weights stay byte-for-byte the
  template's. Each rewrite is count-asserted.
- **Variants.** Each one adds to the previous column of changes:

  | name | change |
  |---|---|
  | `base` | shipped template |
  | `pcb` | 88 FullyConnected weights: per-tensor uint8 to symmetric per-output-channel int8 (rule `i8_axis`, axis 0); their biases per-channel int32 with scale `in_scale * s_w[c]` (rule `i32_axis_bias`, the conv convention) |
  | `pcbn` | `pcb` + 109 GroupNorm/LayerNorm gammas: per-tensor uint8 to symmetric per-tensor int16 (new rule `i16_scalar`) |
  | `pcbw16n` | `pcbn` + 52 3x3 conv weights: per-channel int8 to per-channel int16 (new rule `i16_axis`) |
  | `pcbf16n` | `pcbn` + 52 3x3 convs run in FP16: Dequantize, Conv2d with fp16 weight and bias (existing rule `float16`), Quantize back to the conv's original uint16 output encoding |

  SDXL (Swap v2.1 template, every feature dropped with `QNN_TPL_DROP`): 323 FC weights,
  256 norm gammas, 40 3x3 convs.
- **Reference.** diffusers fp16 and fp32 on the GPU. 512x512 (SD1.5) or 1024x1024 (SDXL),
  DDIM trailing, CFG 7.5 (SD1.5) or 7.0 (SDXL). UNet inputs are recorded from real
  pipelines at t = 999, 699, 399, 99 (cond and uncond).
  - SD1.5 rows are split. Dev: seed 12345, the earlier prompts, used while building the
    variants. Held-out test: seed 777, three new prompts, 14 rows, never looked at before
    the variants were fixed.
  - SNR = 10 log10(mean ref^2 / mean err^2) on the noise prediction.
- **Simulation.** `qnn-net-run --retrieve_context` on the v75 (SoC 57) contexts.
- **Weights-only emulation.** Each variant's weight rounding, applied to the checkpoint and
  run in PyTorch fp32. It isolates the weight format from activation and compute effects.
- **Trajectory.** One held-out prompt for 10 full DDIM steps through the simulator
  (cond + uncond each step), scored as per-step latent PSNR and decoded-image PSNR/SSIM
  against diffusers fp16.
- **Checkpoints.** DreamShaper 8 (the template's calibration checkpoint), MistoonAnime v3.0
  (public copy, sha256 `da52bf6d...`; not a calibration checkpoint) and SDXL base 1.0.

## Measured

### A trap: per-channel FC weights with a per-tensor bias

The first build kept the FC biases as they ship (int32, per-tensor, own scale), which the
HTP op-definition supplement lists as legal next to SFIXED_POINT_8 axis-0 weights. It
compiles and runs, and every arm built that way simulates at **about 16 dB** (DreamShaper 8
held-out: 15.9 to 16.4 dB, max abs error 1.3 to 1.9). Weights-only emulation of the same
weights says 42.3 dB.

Making the FC bias per-channel with scale `in_scale * s_w[c]` (`--fcbias axis`) fixes it.
Per-row FC biases are also how the converter's own `enable_per_row_quantized_bias` path
emits them. Any per-channel FC must therefore be checked in the simulator, not only for a
successful compile.

### UNet accuracy, held-out rows, mean SNR of the noise prediction (dB), v75 simulator

DreamShaper 8 (14 rows):

| arm | t=999 | t=699 | t=399 | t=99 | mean | min | x0 SNR | weights-only mean |
|---|---|---|---|---|---|---|---|---|
| base (shipped) | 47.3 | 43.1 | 36.7 | 31.6 | **39.6** | 31.2 | 30.5 | 40.4 |
| pcb | 47.8 | 45.1 | 39.7 | 34.0 | **41.6** | 33.5 | 32.4 | 42.3 |
| pcbn | 50.4 | 46.5 | 40.1 | 34.3 | **42.8** | 33.9 | 33.6 | 43.7 |
| pcbf16n (FP16 3x3) | 53.7 | 48.4 | 42.1 | 36.1 | **45.1** | 35.9 | 35.9 | 47.1 |
| pcbw16n (int16 3x3) | 54.9 | 48.7 | 42.1 | 36.1 | **45.5** | 35.8 | 36.3 | 47.1 |
| torch fp32 (floor) | 68.5 | 68.1 | 66.0 | 60.6 | 65.7 | 59.9 | 56.5 | |

MistoonAnime v3.0 (8 held-out cond rows):

| arm | t=999 | t=699 | t=399 | t=99 | mean | min | weights-only mean (14 rows) |
|---|---|---|---|---|---|---|---|
| base | 46.5 | 44.4 | 38.4 | 31.7 | **40.2** | 30.6 | 40.3 |
| pcb | 47.6 | 45.9 | 40.6 | 34.1 | **42.0** | 33.0 | 42.1 |
| pcbw16n | 56.8 | 50.6 | 43.3 | 36.7 | **46.8** | 35.8 | 48.3 |

- The dev split tells the same story (weights-only, DreamShaper 8: 39.8 / 41.6 / 42.8 /
  46.1 dB for base / pc / pcn / pcw16n). Nothing was tuned on the test split.
- Scoring against the fp32 reference changes every number by less than 0.1 dB.
- `pcbw16n` reaches Fancy-Ai's weight format exactly in weights-only emulation: 47.08 vs
  47.08 dB (DreamShaper 8), 48.30 vs 48.30 dB (MistoonAnime). The whole of that earlier
  gap is the FC per-channel weights, the 16-bit 3x3 convs and the norm gammas.
- In simulation, the fixed uint16 activations cost 0.1 to 1.6 dB on top of the weights.
  The cost grows as the weights get better, which is expected: the activation floor
  starts to show.
- FP16 3x3 (`pcbf16n`) and int16 3x3 (`pcbw16n`) are equal within 0.4 dB.

### SDXL (weights-only emulation, 14 rows, 1024px, mean SNR dB)

| template | base | + FC per-channel | + norm int16 | + 3x3 int16 |
|---|---|---|---|---|
| SDXL base 1.0 | 43.41 | 43.59 | 43.93 | **55.23** |

In SDXL the per-tensor FC weights barely matter. The 40 int8 3x3 convs are the error:
16-bit 3x3 weights gain about 11 dB.

SDXL in the v75 simulator, 2 cond rows only (row 0 at t=999, row 4 at t=99; 462-token
input with 77 real tokens and the mask; 54 to 67 min per call):

| arm | t=999 | t=99 | mean |
|---|---|---|---|
| base | 46.3 | 35.0 | 40.7 |
| pcb | 45.9 | 36.0 | 40.9 |
| pcbw16n | **54.3** | **39.5** | **46.9** |

Two rows are a small sample, but they agree with the emulation:
- per-channel FC alone is within noise for SDXL;
- 16-bit 3x3 convs plus int16 norms gain about 6 dB through the real uint16 activations.

### Trajectory (DreamShaper 8, held-out prompt 0, 10 steps)

Per-step latent PSNR (dB) against diffusers fp16, and the decoded 512x512 image:

| arm | step 1 | 3 | 5 | 7 | 10 | image PSNR / SSIM | mean eps SNR |
|---|---|---|---|---|---|---|---|
| diffusers fp32 | 72.5 | 69.0 | 66.3 | 56.3 | 44.7 | 38.3 / 0.984 | 37.5 |
| base | 58.6 | 48.1 | 37.5 | 31.0 | 25.6 | 22.1 / 0.702 | 16.7 |
| pcb | 60.3 | 49.4 | 38.2 | 30.9 | 24.8 | 21.1 / 0.694 | 17.5 |
| pcbw16n | 62.9 | 49.1 | 38.0 | 31.1 | 25.1 | 21.2 / 0.701 | 17.7 |

- The per-channel arms start 2 to 4 dB closer.
- After about 5 steps all three quantized trajectories have diverged from the fp16 one by
  the same amount (around 25 dB latent PSNR, 21 to 22 dB image PSNR). Even fp32 against
  fp16 ends at 38 dB.
- **One prompt over a full trajectory cannot separate these arms.** Small per-step
  differences are amplified chaotically, so the final-image PSNR measures divergence, not
  quality.
- The per-row SNR tables above are the quality measurement. A side-by-side strip (fp16,
  fp32, base, pcb, pcbw16n) is in `results/out/traj0_strip.png` in the work dir.
- In the strip, every arm keeps the composition: cabin, trees, lit windows, chimney.
  Details diverge. Base keeps the reference's porch steps; pcb and pcbw16n replace them
  with a snow mound and a different door. This is one sample of trajectory divergence, not
  evidence that either arm is worse.

### Cost

Context binaries (bytes; spill-fill buffer in parentheses), DreamShaper 8:

| arm | v75 (SoC 57) | v73 (SoC 43) | pack | host compile peak RSS |
|---|---|---|---|---|
| base | 880,589,400 (36.2 MB) | 880,876,120 (39.8 MB) | 863,626,496 | 5.96 GB |
| pcb | 880,585,304 (36.2 MB) | 880,872,024 (39.8 MB) | 866,185,088 | 5.95 GB |
| pcbn | 880,589,400 (36.2 MB) | not built (pcn: 880,872,024) | 866,285,248 | 5.99 GB |
| pcbw16n | 1,421,679,192 (37.6 MB) | 1,421,683,288 (39.8 MB) | 1,407,287,488 | 8.52 GB |
| pcbf16n | 1,421,566,872 (36.7 MB) | not built (pcf16: 1,421,849,496) | 1,406,457,984 | 8.51 GB |

- Host compile time was 50 to 125 s for every SD1.5 arm. It is dominated by box load, not
  by the variant.
- `tplconv`: 22 to 40 s and 1.97 GB RSS per pack (FP16 variant 15 s, 1.76 GB).
- The MistoonAnime contexts have the same sizes.
- **The cost step is the 3x3 convs, not the per-channel FC:**
  - `pcb` and `pcbn` add 0 bytes of context and no compile memory.
  - Either 16-bit 3x3 form adds 541 MB of context (+61%) and 2.6 GB host compile RSS
    (+43%).
  - Spill-fill stays at 36 to 40 MB in every case. Fancy-Ai's FP16 graph uses 314 MB: the
    FP16 activations, not the FP16 convs, are what cost it.

SDXL (Swap v2.1, all features dropped), SDXL base 1.0 weights:

| arm | v75 context | v75 spill-fill | v73 context | pack | host compile RSS (v75) |
|---|---|---|---|---|---|
| base | 2,668,447,088 | 238.1 MB | 2,668,492,144 | 2,584,462,144 | 18.2 GB |
| pcb | 2,668,459,376 | 236.7 MB | not built (pc: 2,668,471,664) | 2,599,750,400 | 18.3 GB |
| pcbw16n | 2,989,073,776 | 238.9 MB | not built | 2,919,862,720 | 19.9 GB |

- SDXL compiles took 756 to 906 s each.
- The x86 `-O0` model library took 296 to 529 s and 24 GB RSS (host-side, built once per
  template).
- `tplconv` took 85 to 156 s and 5.3 GB per SDXL pack.
- SDXL `pcbw16n` costs +320.6 MB of context (+12%) and +1.6 GB host compile RSS (+9%).

### Parity

- `base.json` regenerates the shipped `recipe.bin` byte-for-byte (SD1.5 and SDXL).
- **Every variant pack is byte-identical between native `tplconv` and the Python reference**
  (`tpl_apply.py`), for DreamShaper 8, MistoonAnime and SDXL. This covers the new int16 rules.
- The **shipped, unpatched** `tplconv` produces the `pcb` pack byte-identically for all
  three checkpoints. Per-channel FC needs no converter change.

## Inferred (not measured)

- **FP16 3x3 hybrid (`pcbf16n`) for SDXL:** in SD1.5 it measured the same as int16 3x3
  within 0.3 MB of context and 0.02 GB of compile RSS. The SDXL estimate is therefore the
  `pcbw16n` figures: about 2.99 GB context and about 19.9 GB host compile RSS. Its accuracy
  should match int16 3x3 within a fraction of a dB, as in SD1.5.
- **FP16 3x3 needs HTP FP16 convolution.** The x86 v73 compile succeeded. On phones, SoC 68
  (8s Gen 3) already lacks FP16 in the older-chip build path (docs/LIMITS.md). The int16
  form needs no FP16 and is the safer default.
- **Phone compile memory** should scale like the host's: +0% for `pcb`/`pcbn`, about +43%
  for SD1.5 16-bit 3x3, about +9% for SDXL. Phone RSS has not been measured.
- **Speed:** not measured. int16 3x3 weights double the bytes the HTP reads for those
  layers. `pcb`/`pcbn` should run at the shipped speed (same context size and spill-fill).

## What changes on the phone

1. **`pcb`, per-channel FC (+1.9 dB DreamShaper 8, +1.8 dB MistoonAnime):** a new
   `recipe.bin` and the matching `libqnn_model.so`.
   - Nothing else changes: `tpl_trim.pack` (template constants unchanged), `tplconv`, the
     graph IO, the context size and the compile memory all stay as they are.
   - The library and recipe must ship together. An old library with a new recipe aborts at
     compose ("pack has N axis encodings, graph wants 1"), which is loud, not silent.
2. **`pcbn`, + int16 norm gammas (+3.1 dB, same size):** also needs `tplconv` rule 9
   `i16_scalar`.
   - It is a 20-line addition in `native/tplconv.cpp` plus the Python reference; it is in
     the proposed patch.
   - An old `tplconv` stops with "unknown rule 9" rather than writing a wrong pack.
3. **`pcbw16n`, + int16 3x3 (+5.8 dB DreamShaper 8, +6.6 dB MistoonAnime held-out):** rule
   8 `i16_axis` as well.
   - SD1.5 cost: +541 MB of context and +43% compile memory.
   - It needs a free-space and memory check on low-RAM phones before it becomes the default.
4. **LoRA:** native LoRA merging works on float weights before the quantization rules, so
   the new rules quantize merged weights the same way. That holds by construction; it was
   not tested with a LoRA here.

## Files (work dir)

- `proposed.patch`: `git apply`-clean against `sdxl-swap`. It contains:
  - rules 8 `i16_axis` and 9 `i16_scalar` in `native/tplconv.cpp`, `tools/tpl_apply.py` and
    `tools/tpl_recipe_bin.py`;
  - the new `tools/tpl_retype.py` (the re-typing tool, with `--fc i8axis --fcbias axis
    --norm i16 --c3 w16|f16`).
- `i16_rules.patch`: the tool half only.
- `results/`: score tables, context info, build and pack logs, trajectory strip.
- No templates, packs or contexts are kept locally; they are rebuilt from the recipes with
  the scripts.

## Cost of this run

Vast.ai, one instance (destroyed), about 5.0 h at $1.389/h, about $6.9. Most of the time went to the
x86 simulator: each SD1.5 UNet call takes 8 to 17 min under load.
