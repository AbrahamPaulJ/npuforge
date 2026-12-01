# MOSS-Image DiT blocks on QNN (HTP v79): would a QNN port beat ggml-hexagon? (2026-12-01)

Question: would a QNN build of the MOSS-Image DiT (QAIRT 2.50.0.260828, HTP
v79, soc_model 69) run faster on the S25 Ultra (SM8750, 12 GB) than Nightmare
Mobile's ggml-hexagon engine? The whole model was not ported. A few DiT
blocks were exported, compiled and checked on a rented x86 host; phone timing
is the last step.

Labels:

- **measured (host)**: computed or compiled on the rented host (PyTorch
  reference, QAIRT converter/quantizer/context generator, HTP x86 simulator).
- **measured (phone)**: read on the phone.
- **projected**: arithmetic on measured numbers, not observed.

Baseline to beat (app, reported by the coordinator, not re-measured yet):
1024x1024 at 4 steps 60.8 s, at 8 steps 119.6 s, so about 14.7 s per step and
about 350 ms per DiT block (42 blocks, CFG doubles the passes). 512x512 is
about 4.3 s per step, about 100 ms per block.

Host: rented A40 box (64 cores, 501 GB RAM), 2 h 50 min, about 1.9 USD,
destroyed after the host work. Large contexts are kept in a private scratch
repository for the phone step.

## Model facts used (from the official pipeline code)

MOSS-Image-SFT transformer: 42 blocks, width 3072, 24 heads of 128, FFN 8192
(fused up/gate 16384), one shared modulation tensor [6, 3072] for all blocks,
RMSNorm (eps 1e-6) then `y*(1+scale)+shift`, separate q/k/v/o without bias,
per-head q/k RMSNorm, 4-axis RoPE (16 bands per axis, split-half rotation),
joint attention over image then text tokens with no mask, gated residuals,
activation `4*tanh(g/4)*sigmoid(g)*25*tanh(h/25)`. The CFG uncond branch
skips layer 22. Text encoder Qwen3.5-9B, VAE AutoencoderKLFlux2.

Sequence lengths: 1024x1024 gives 4096 image tokens plus 27 text tokens
(L = 4123); 512x512 gives 1024 + 27 (L = 1051).

Weights per block: 113.2 M parameters (4 x 3072^2 + 3072 x 16384 + 8192 x
3072), so 226 MB in fp16, 113 MB in int8, 57 MB in packed int4.

## Reference and captured inputs (measured, host)

- PyTorch reference block written from the official code; it matches the
  official block in fp32 at 118 to 150 dB SNR (exact up to rounding).
- Real block inputs captured from the official pipeline (bf16, CFG 3, 20
  steps, shift 5): 6 prompts with the same templated text length (27 tokens),
  seeds fixed, cond-branch input of block 15 at steps 0, 2, 5, 8, 11, 14, 17,
  19. Prompts p0 to p3 are calibration, p4 and p5 are held out for scoring.
  Capture took 236 s at 1024 and 81 s at 512 on an A40.
- References: block 15 alone (b1) and blocks 15 to 26 (bN, 12 blocks).
- Residual stream peak |x| per block (1024): about 1.8k at block 0, rising to
  about 61k at blocks 25 to 27, about 27k at block 41. Blocks 15 to 26 have
  q/k pre-norm peaks at or under about 100; block 41 reaches 1032/1328.

## Graph changes for HTP

- Gemm with `transB=1` for every linear (the converter turns it into
  FullyConnected); RMSNorm pattern fuses into the RmsNorm op.
- Folds: `q_norm` and `k_norm` weights carry `1/sqrt(128)` (q side); the
  hidden rows of up/gate are divided by 25 and the down weights multiplied by
  100 (keeps `tanh(h/25)` inside fp16 range); both gates multiplied by `1/s`
  where the block input is `x/s` (residual scaling for fp16).
- The modulation rows are taken with `Gather`; in one quantizer path this
  left an fp32 tensor that HTP rejects (validation error 0xc26), so the int4
  quantizer arm replaces `Gather` by `Slice + Reshape`.

## fp16 overflow and the residual scale (measured, host emulation)

Emulation of fp16 activations on the captured inputs (mean SNR over 16
held-out rows, dB; b1 = one block, bN = 12 blocks):

| Arm | 1024 b1 | 1024 bN | 512 b1 | 512 bN |
|---|---|---|---|---|
| fp16, s = 1 | 10.1 | -6.4 | 14.9 | -2.7 |
| fp16, s = 8 | 37.9 | 7.9 | 38.1 | 7.5 |
| fp16, s = 32 | 41.9 | 10.3 | 42.8 | 9.8 |
| fp16, s = 64 | 42.3 | 13.4 | | |
| fp16, s = 256 | 69.8 | 59.2 | | |
| fp16, s = 1024 | 60.4 | 53.2 | | |
| fp16, s = 8, RMSNorm in fp32 | 70.5 | 60.0 | | |

Cause: the square inside RMSNorm overflows fp16 once `|x/s|` passes 256 (the
residual reaches about 61k). `s = 256` keeps the peak at about 240 (square
about 57.6k, under 65504) and is as good as an fp32 norm; `s = 1024` loses a
little to subnormals. All fp16-activation contexts below use `s = 256`.
Blocks after 27 have lower peaks, so one `s` works across the model, but block
41's q/k pre-norm values were not checked separately.

## Weight precision (measured, host emulation, fp32 activations unless noted)

| Arm | 1024 b1 | 1024 bN | 512 b1 | 512 bN |
|---|---|---|---|---|
| int8 per output channel | 64.1 | 48.3 | 68.4 | 52.3 |
| int8 per channel, fp16 act, s = 256 | 63.0 | 48.0 | | |
| int4 LPBQ-like (block 64, int4 scale per block) | 42.8 | 26.8 | 47.0 | 29.2 |
| int4 per output channel | 38.7 | 22.1 | 43.0 | 25.2 |
| ggml Q4_0 (block 32) reference | 45.7 | 29.8 | | |

Q4_0 is included as the closest stand-in for a 4-bit ggml file; int4 per
channel is about 7 dB under it through 12 blocks, block-64 LPBQ about 3 dB.

## What QAIRT 2.50 accepts for v79 (measured, host)

From `htp_v2.json` (the backend-aware kernel table) and converter runs:

- **fp16 activations**: FullyConnected, MatMul and Conv2d take f16 or s8
  weights only. **int4 weights with fp16 activations are not supported**: the
  converter constant-folds s4 back to f16 (checked for LPBQ on Gemm, LPBQ on
  MatMul, int4 per channel, and with `--use_quantize_v2`). So arm (b) with
  fp16 activations does not exist on this toolchain.
- **16-bit activations**: int4 per channel (`AXIS_SCALE_OFFSET`, bitwidth 4)
  is in the table; block-wise expansion (LPBQ) is not.
- `--target_soc_model SM8750` is rejected ("not supported"); the context
  generator config uses `dsp_arch v79`, `soc_model 69`.

Arms built:

| Arm | Path | Result |
|---|---|---|
| fp16 | converter only, `s = 256` | builds |
| w8 (fp16 act, int8 per-channel weights) | converter with weight overrides | builds |
| w8a16 | converter with int8 overrides, then `qairt-quantizer` act 16 | builds; accuracy see below |
| int4 LPBQ + act16 (full overrides) | converter with dumped activation encodings plus LPBQ weights | converter accepts; **context generator segfaults** (signal 11, 0.3 s) |
| int4 LPBQ weights at convert, then quantizer act16 | converter folds LPBQ to f16 first, quantizer re-quantizes | builds, but as per-tensor int4 (see next row); LPBQ is lost |
| int4 via quantizer (`--weights_bitwidth 4`) | quantizer | builds, but FullyConnected weights come out **per-tensor** int4 (the per-channel flag only covers convolution weights; `w5` gets scale 12.55), so accuracy is unusable; kept as a speed proxy only |
| int4 per channel + act16 (full overrides) | converter with dumped activation encodings plus int4 per-channel weights | converter accepts; context generator still running after 91 min for one block (per-tensor int4 took 224 s); stopped, outcome unknown |

Compiler trap: with `vtcm_mb 8` (also the v79 default), some 16-bit-activation
graphs fail with "A single op, q::ForceFormat_Crouton, requires 0x836800 bytes
of TCM, which is greater than the TCM size of 0x800000" on the broadcast
modulation multiply `y*(1+scale)` (512 W8A16, and the 1024 control). Setting
`vtcm_mb 4` makes the same graph compile. The build script now retries at 4 MB.

## Context sizes and compile cost (measured, host)

Host: 64 cores, 501 GB RAM. Context generator is mostly single-threaded.
Spill-fill is the DDR scratch the graph needs while running (shareable
across contexts in one group).

| Context | Size (B) | MB per block | Spill-fill (MB) | Context generation | Peak RSS |
|---|---|---|---|---|---|
| 1024, 1 block, fp16 | 466,865,656 | 467 | 865 | 243 to 411 s | 4.4 to 5.9 GB |
| 1024, 1 block, w8 (fp16 act, int8 w) | 174,902,776 | 175 | 1,197 | 3,663 s | 6.1 GB |
| 1024, 1 block, w8a16 | 163,937,944 | 164 | 876 | 396 s (vtcm default) to 1,287 s (vtcm 8, O 3) | 4.6 to 16.1 GB |
| 1024, 1 block, int4 per-tensor + act16 | 124,669,448 | 125 | 641 | 224 s | 3.5 GB |
| 512, 1 block, fp16 | 286,436,856 | 286 | 81 | 282 s | 2.0 GB |
| 512, 1 block, w8 | 129,027,576 | 129 | 290 | 465 s | 1.9 GB |
| 512, 1 block, w8a16 | 135,323,288 | 135 | 184 | 142 s (vtcm 4) | 2.3 GB |
| 512, 1 block, int4 per-tensor + act16 | 103,165,448 | 103 | 164 | 140 s | 1.5 GB |
| 512, 12 blocks, w8 | 1,516,746,064 | 126 | 295 | 2,450 s | 19.2 GB |

| 512, 12 blocks, w8a16 | 1,597,201,632 | 133 | 198 | 2,149 s (vtcm 4) | 22.2 GB |

Not finished, stopped to release the host: 1024 12-block contexts (w8 at
vtcm 8 after 5,251 s and 34 GB; w8 at vtcm 4 after 2,723 s and 42 GB; w8a16
at vtcm 4 after 3,046 s and 82 GB, its vtcm 8 attempt failed after 1,103 s on
the TCM error). A 42-block 1024 build in this form would need several 12-block
compiles of more than 1.5 hours each on this kind of host.

Other host steps: ONNX export of 12 blocks 317 to 540 s (15 GB RSS); the
W8A16 quantizer 297 s for 1 block at 1024 and 2,060 s for 12 blocks (26.8 GB
RSS) on 12 calibration rows.

- Contexts are larger than the weights: the fp16 1-block context at 1024 is
  467 MB for 226 MB of weights, at 512 286 MB. The excess grows with sequence
  length, so it is per-shape data, not weights.
- The 12-block 512 context is 126 MB per block, slightly under the 1-block
  one, so per-block numbers scale.
- The 1024 spill-fill of about 0.9 to 1.2 GB per graph is the attention
  score matrix (24 heads x 4123 x 4123 x 2 B = 816 MB) materialized in DDR:
  QNN does not fuse this attention.

## Accuracy on the HTP x86 simulator (measured, host)

`qnn-net-run` with the x86 `libQnnHtp.so` on the compiled v79 context,
held-out rows, scored against the fp32 reference of the same block:

| Context | Rows | SNR (dB) | Cosine | Simulator time |
|---|---|---|---|---|
| 1024, 1 block, fp16, s = 8 | p4 step 8, p5 step 17 | 68.5, 71.1 | 1.000000 | 2302 s for 2 rows |
| 512, 1 block, fp16, s = 256 | p4 step 8 | 69.3 | 1.000000 | 133 s |
| 512, 1 block, w8 (fp16 act, int8 per-channel) | p4 step 8 | 66.8 | 0.9999999 | 155 s |
| 512, 1 block, w8a16 (quantizer, s = 8) | p4 step 8 | **3.8** | 0.835 | 237 s |
| 512, 1 block, w8a16 (quantizer, s = 256) | p4 step 8 | **3.8** | 0.835 | 231 s |

- fp16 on HTP does **not** overflow at s = 8 (68.5 to 71.1 dB, where the
  pure-fp16 emulation gave 37.9 dB): the HTP RmsNorm op evidently accumulates
  in higher precision, matching the "RMSNorm in fp32" emulation row. So the
  residual scale is a safety margin on HTP, not a requirement for one block.
- fp16 activations with int8 per-channel weights land where the emulation
  said (66.8 dB against 68.4 emulated at 512).
- **W8A16 from `qairt-quantizer` is broken**, identically at s = 8 and s =
  256, so it is not the fp16 range. Image tokens score -6.7 dB, text tokens
  +14.5 dB; returning the input unchanged would score 28.7 dB. The dumped
  encodings show the residual input calibrated to about +-44.5k (real units),
  which gives a 16-bit step of about 1.3, coarser than much of a block's
  update, but that alone does not explain a result worse than identity. Not
  debugged further: the per-tensor 16-bit residual is a structural problem
  for this model (outlier channel 1356 reaches about 41.6k) and the fp16
  activation arms are accurate. The W8A16 contexts are still valid for
  timing. The int4 + act16 arms reuse these activation encodings, so their
  accuracy on HTP is not measured either; only the emulation numbers above
  stand for int4.
- The simulator needs about 19 minutes per 1024 block row, so 12-block
  accuracy is left to the phone run (outputs are saved and scored against the
  same references).

## Residency (projected from measured context sizes)

The same block contexts serve the cond and uncond passes, so the resident set
is 42 blocks plus one shared spill-fill buffer:

| Arm | 1024: 42 blocks + spill-fill | 512: 42 blocks + spill-fill |
|---|---|---|
| fp16 | 19.6 + 0.9 GB: cannot be resident | 12.0 GB: cannot be resident |
| w8 (fp16 act, int8 w) | 7.3 + 1.2 GB | 5.3 + 0.3 GB (from the 12-block context) |
| w8a16 | 6.9 + 0.9 GB | 5.6 + 0.2 GB (from the 12-block context) |
| int4 + act16 | 5.2 + 0.6 GB | 4.3 + 0.2 GB |

The earlier Z-Image port needed 6 x 2.3 GB and kept 3 resident. At 1024 the
int8 arms need 7.8 to 8.5 GB of free memory, more than the phone usually has
with apps open (MemAvailable fell to about 0.75 GB during the 2026-12-01 SD1.5
compiles); int4 at about 5.8 GB is the only 1024 arm with a realistic chance,
and its accuracy on HTP is not established (per-tensor int4 only, see above).
The phone run loads 14, 28 and 42 copies of the 1-block 1024 context in one
spill-fill group to measure this directly.

## Phone timing (not run: study stopped)

The study was stopped on 2026-12-01 at "ready for phone", by the maintainer's
decision: the host results already point against a full port (memory at 1024,
compile cost, attention spilled to DDR), so the phone step was not worth its
time. Nothing below was run. The kit (contexts in a private scratch repository, inputs,
references and scripts in the work folder) runs, in order, with a 20 s pause
between runs and a MemAvailable watchdog (kill below 1.5 GB):

1. 1-block contexts, 6 warm inferences each, `--perf_profile burst`,
   `--profiling_level basic`: 512 and 1024 for fp16, w8, w8a16 and int4.
2. 12-block 512 contexts (w8, w8a16), 4 inferences each; outputs scored
   against the fp32 12-block reference (phone accuracy through 12 blocks).
3. Residency: 14, 28 and 42 copies of the 1024 w8 block, 42 copies of the
   1024 int4 block, 3 copies of the 512 12-block w8 context; minimum
   MemAvailable and per-graph execute time.
4. ggml baseline in the same session: Nightmare Mobile `dit_bench`
   (`t2i,4,moss_image_4step`, cat prompt, seed 12345), timing from logcat.

## Verdict (host only; study stopped before the phone step)

- Supported on QAIRT 2.50 for v79: fp16; fp16 activations with int8
  per-channel weights; 16-bit activations with int8 or int4 weights. Not
  supported: int4 weights with fp16 activations (folded to fp16), LPBQ with
  16-bit activations (context generator crash).
- Accurate on HTP (simulator): fp16 (69 to 71 dB per block) and fp16
  activations with int8 per-channel weights (66.8 dB per block; 48 dB through
  12 blocks in emulation). W8A16 from the default quantizer flow is broken
  (3.8 dB), and so are the int4 arms built on its encodings.
- Memory: fp16 cannot be resident at either size. The accurate compact arm
  (w8) needs about 8.5 GB at 1024 and about 5.6 GB at 512 for all 42 blocks.
- Compile cost: one 1024 block with fp16 activations and int8 weights took
  61 minutes to compile; 12 blocks at 1024 did not finish in 45 to 90 minutes
  per arm.
- So a full QNN port is only worth doing if the phone shows the w8 block
  clearly faster than ggml's about 350 ms (1024) or 100 ms (512) per block,
  and at 1024 only if 42 w8 blocks stay resident. Earlier evidence (QNN
  attention 3 to 25 times slower than ggml on DiT shapes, attention matrix
  spilled to DDR here at 0.9 to 1.2 GB per block) points against it; this is
  a projection: step 1 above was never measured.
- Decision (2026-12-01): no MOSS QNN port. Nightmare's ggml-hexagon engine stays
  the MOSS runtime; speed work goes into that engine instead.
