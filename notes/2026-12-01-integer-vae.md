# Integer SD1.5 VAE as checkpoint-owned templates (1 December 2026)

Follows notes/2026-12-01-fp16-free-vae.md (same day), which showed that SM8735
(SoC model 85) and SM8635 (68) reject the FP16 VAE graphs and that a W8A16
VAE with uint16 graph I/O passes their op validators. This session turned that
graph into templates the app can fill from any SD1.5 checkpoint, widened the
calibration, compiled for the target SoCs and wrote the app change as a
proposed patch (not applied).

Where the work ran: a rented GPU host (one RTX A5000, 56 cores) with
QAIRT 2.50.0.260828, diffusers 0.31, onnxruntime-gpu 1.19.2. No phone was
used. Labels below: **measured** (run on the host), **estimate** (a host model
of the HTP arithmetic, see the method), **inferred** (reasoned, not run).

## Result in one paragraph

Both integer VAE graphs (decoder 142 recipe entries, encoder 111) are
templates in the existing recipe format, with no new rule. The native writer
(`native/tplconv.cpp`, unchanged) produces packs byte-identical to the Python
reference (`tools/tpl_apply.py`) for all 8 checkpoints tried, encoder and
decoder (measured). Contexts compile for SoC 85, SoC 68 at 2 MB and 8 MB VTCM,
and SoC 43 (measured), with uint16 per-tensor scale/offset I/O that Nightmare
already handles (inferred from its source, section 7). Fixed activation
encodings from four calibration checkpoints give decoder image PSNR of 44 to 53
dB mean, 40 to 50 dB worst, on held-out renders of seven checkpoints including
three never seen in calibration (estimate; the x86 HTP simulator agrees with
it within 0.1 dB (decoder) and 0.5 dB (encoder) on the six rows it ran). The encoder's round trip is 51 to
55 dB mean. That is 9 to 18 dB below an FP16 VAE, and one checkpoint
(CounterfeitV3) loses 8 dB against encodings fitted to itself. Differences are
not visible at 1x in the worst rows (section 5). A second decoder template
calibrated on standard VAEs only gains 2 to 5 dB on them but drops NAI-derived
VAEs to 31 dB if chosen wrongly, so the proposed patch ships the single union
template. Margins only lose. The SD1.5 UNet template already compiles for
SoC 85 and 68 (measured), so the VAE was the only blocker for SD1.5 on those
chips. Still needed before shipping: a phone run on an SM8735 or SM8635 (load,
speed, real HTP numerics).

## 1. Data: calibration and held-out test sets

Measured (generated on the host with diffusers, fp32 VAE; scripts `gen.py`,
`photos.py`).

Checkpoints (VAE weight families differ, every VAE hash differs; max |w| of
the decoder in brackets):

| Tag | Checkpoint | Role | VAE |
|---|---|---|---|
| ds8 | DreamShaper 8 | calibration | standard (2.98) |
| rv51 | Realistic Vision 5.1 | calibration | standard (2.77) |
| cf3 | CounterfeitV3 | calibration (anime) | standard (2.3) |
| aom2 | AbyssOrangeMix2 SFW, baked VAE | calibration (anime) | NAI-derived (7.2) |
| meina10 | MeinaMix 10 | held out (anime) | standard (2.26) |
| ar181 | AbsoluteReality 1.8.1 | held out | standard (2.98) |
| anylora | AnyLoRA | held out (anime) | NAI-derived (7.2) |
| sd15ref | SD 1.5 reference | template weights only | 2.23 |

Decoder rows are the unscaled latents the app's generator hands the decoder:

- text-to-image final latents: prompts from a public prompt set plus 20
  hand-written stress prompts (snow, night, neon, text, saturated colour) and
  16 anime tag prompts; samplers DPM++ 2M Karras, Euler a, DDIM, Euler; 8 to 40
  steps; CFG 3 to 12; 512x512, 512x768 and 768x512 (a 64x64 latent crop of the
  non-square ones).
- img2img final latents (strength 0.3 to 0.8), starting from the checkpoint's
  own renders encoded by the fp32 VAE.
- previews (test only): intermediate x_t latents, two per run, for the
  Nightmare "show diffusion process" path. Reported separately and excluded
  from the headline figures because the UI does not use them.

Per calibration checkpoint: 64 text-to-image and 16 img2img calibration rows,
24 + 8 test rows and 12 preview rows. Held-out checkpoints: test rows only.
Prompts and seeds of the two splits are disjoint.

Encoder rows: 84 COCO val2017 photos centre-cropped to 512 (56 calibration,
28 test), a third of them also with a grey-filled inpaint mask region
(18 / 9), 12 synthetic images (flat colours, gradients, pure white/black,
high-frequency patterns; 7 / 5), and 16 / 8 of each checkpoint's own renders.
Calibration: 97 rows per checkpoint, 388 for the four. Test: 50 rows per
checkpoint.

## 2. Template build

Measured. Graph: `tools/vae_template.py export` of the SD1.5 reference VAE
(same wrapper as the FP16 templates: encoder outputs `mean`, `std`, unscaled).

1. Activation encodings: min/max of every float tensor over all calibration
   rows of the four calibration checkpoints (`stats.py`, `encodings.py`),
   written as a `--quantization_overrides` file (16-bit, asymmetric). The
   outputs of the four attention MatMul-by-weight nodes get no override: an
   explicit encoding there splits MatMul and bias, and the bias becomes a
   static uint16 tensor no recipe rule covers (measured on the first build).
2. `qnn-onnx-converter --act_bitwidth 16 --weights_bitwidth 8
   --bias_bitwidth 32 --use_per_channel_quantization --preserve_io layout
   --quantization_overrides ...` with 2 input rows (the overrides set every
   other range). Decoder 62 s, 4.3 GB peak; encoder 37 s, 2.5 GB (the earlier
   36-row calibration run took 1,926 s).
3. `vae_template.py recipe` (with the gate change below), `tpl_patch.py`,
   `qnn-model-lib-generator` for x86_64 and aarch64 (NDK r27c).

Decoder: 50 BOOL_8, 31 FLOAT_32 (scalar op parameters), 70 SFIXED_32,
36 SFIXED_8, 175 UFIXED_16, 36 UFIXED_8 entries in `model.cpp`; no FLOAT_16.

| | Decoder | Encoder |
|---|---|---|
| Recipe entries | 142: 36 `i8_axis` (conv), 36 `i32_axis_bias`, 34 `u8_asym` (attention FC, GroupNorm gamma), 34 `i32_scalar` (GroupNorm beta), 2 `template` | 111: 28, 28, 26, 26, 3 |
| Checkpoint tensors | 140 | 108 |
| Pack | 49,782,848 B | 34,383,744 B |
| Asset files | recipe.bin 20,507 B, tpl_trim.pack 320 B, requirements.json, sources.txt | 16,145 B, 448 B |
| libqnn_model.so x86_64 / aarch64 | 526,776 / 816,664 B | 428,472 / 728,296 B |

### Pack gate: why it is not byte-exact against the converter

The FP16 VAE templates require the checkpoint-reconstructed pack to equal the
converter's weights byte for byte. For the integer graphs it does not, by
design of the converter: its int32 biases come from float arithmetic the
checkpoint cannot reproduce exactly. Measured on the reference checkpoint:
GroupNorm beta (`i32_scalar`) differs by up to 128 units (encoder 124),
single conv-bias elements (`i32_axis_bias`) by 1 unit. Every int8 and uint8
value and every scale is identical. The proposed `vae_template.py` change
replaces the equality with a gate that allows exactly those two tolerances and
nothing else (the UNet templates already accept the same `i32_scalar`
difference, `tpl_apply.compare`).

### Native writer against the Python reference

Measured. `tplconv` (built `-O2 -std=c++17 -ffp-contract=off`) and
`tpl_apply.py apply` on each checkpoint:

| Graph | ds8 | rv51 | cf3 | aom2 | meina10 | ar181 | anylora | sd15ref |
|---|---|---|---|---|---|---|---|---|
| Decoder | identical | identical | identical | identical | identical | identical | identical | identical |
| Encoder | identical | identical | identical | identical | identical | identical | identical | identical |

The asset manifests list the same 140 / 108 checkpoint tensors as the FP16
templates, so `CheckpointInfo`'s requirement check needs no change (inferred
from the files).

## 3. Quality method

Estimate, not an HTP measurement. `fq_eval.py` runs the fp32 ONNX of each
checkpoint's own VAE in onnxruntime (CUDA) with fake quantization inserted:
every uint16 activation that survives into the converted graph (160 of 173
decoder tensors matched by name), the two uint8 attention inputs, and the
checkpoint's weights quantized by the recipe rules (conv int8 per channel,
attention FC and GroupNorm gamma uint8). Not modelled: HTP requantization,
LUT nonlinearities, GroupNorm statistics precision, int32 biases.

- Decoder score: PSNR of the 8-bit image (clip to [-1, 1], round to 0..255)
  against the fp32 VAE.
- Encoder score: PSNR of the fp32 decoder run on the estimated `mean` against
  the fp32 round trip ("round trip"); plus SNR of `mean` and `std`.
- FP16 baseline: the same ONNX converted to float16 in onnxruntime (I/O kept
  float32). This is not the app's FP16 HTP VAE, only a reference for what
  half precision costs.

The x86 HTP simulator (`qnn-net-run` with the x86 `libQnnHtp.so`) is the one
host tool that runs the real kernels. Measured with it on six rows (the
template's SoC 85 contexts built from each checkpoint's own native pack, float
input quantized by `qnn-net-run`, outputs dequantized), each the worst or the
median test row of its checkpoint:

| Row | HTP simulator | Estimate | Simulator time |
|---|---|---|---|
| Decoder, ds8, img2img 3 (worst) | 46.66 dB | 46.65 | 2,692 s |
| Decoder, ds8, img2img 7 (median) | 50.97 | 50.95 | 2,466 s |
| Decoder, cf3, txt2img 13 (worst overall) | 40.30 | 40.39 | 2,481 s |
| Decoder, cf3, txt2img 22 (median) | 44.07 | 44.14 | 2,514 s |
| Encoder, ds8, photo 15 (worst), round trip | 44.30 | 43.80 | 1,441 s |
| Encoder, ds8, photo 16 (median), round trip | 52.06 | 51.88 | 1,286 s |

So the estimate tracks the HTP arithmetic closely for these graphs, and the
whole chain (recipe, native pack, template library, SoC 85 compile, uint16
I/O) produces the expected numbers on the simulated HTP. The device itself
was not involved; the simulator says nothing about speed (it ran 20 to 45
minutes a row, 5 cores each).

## 4. Results

### Decoder (estimate; test rows, previews excluded)

Template encodings: union of the four calibration checkpoints, no margin.

| Checkpoint | Integer mean / worst (dB) | FP16 mean / worst | Previews, integer mean / worst |
|---|---|---|---|
| ds8 | 50.67 / 46.65 | 62.90 / 60.88 | 47.13 / 40.62 |
| rv51 | 48.72 / 43.00 | 62.75 / 59.77 | 46.74 / 40.50 |
| cf3 | 44.16 / 40.39 | 62.37 / 61.44 | 41.07 / 36.17 |
| aom2 | 52.76 / 48.23 | 61.60 / **14.56** (1 non-finite row) | 47.21 / 31.18 |
| meina10 (held out) | 47.56 / 42.39 | 62.61 / 61.07 | 39.12 / 36.54 |
| ar181 (held out) | 49.36 / 41.31 | 62.33 / 58.00 | 46.70 / 34.52 |
| anylora (held out) | 51.97 / 49.52 | 61.49 / **15.27** (1 non-finite row) | 44.33 / 33.97 |

img2img and text-to-image rows score alike (within 1 dB per checkpoint).
The float16 VAE overflows to NaN on one img2img row of each NAI-family
checkpoint (latent |max| 59); the integer VAE stays finite on every row of
every checkpoint. Whether the HTP FP16 VAE does the same was not tested.

### Encoder (estimate; 50 test rows)

| Checkpoint | Integer round trip mean / worst (dB) | FP16 round trip | `mean` SNR mean / worst | `std` SNR mean / worst |
|---|---|---|---|---|
| ds8 | 52.46 / 43.80 | 62.35 / 58.45 | 36.9 / 28.9 | 29.9 / 20.5 |
| rv51 | 53.93 / 48.84 | 62.86 / 59.02 | 39.0 / 32.4 | 30.5 / 21.9 |
| cf3 | 50.95 / 43.91 | 62.04 / 56.12 | 38.4 / 31.6 | 28.7 / 22.1 |
| aom2 | 54.12 / 49.64 | 63.41 / 60.02 | 39.0 / 32.8 | 26.8 / 13.1 |
| meina10 (held out) | 52.14 / 46.15 | 61.74 / 58.28 | 39.0 / 32.3 | 30.4 / 23.2 |
| ar181 (held out) | 52.02 / 44.89 | 62.39 / 58.44 | 37.4 / 29.0 | 30.3 / 21.4 |
| anylora (held out) | 54.59 / 45.96 | 63.90 / 58.15 | 37.8 / 30.3 | 26.8 / 15.0 |

By input kind the photos are the weak rows (ds8: photos 50.9 mean, 43.8
worst; the checkpoint's own renders 55.1 / 54.3). `std` matters only for
img2img noise (mean + std x noise); its SNR of 13 to 23 dB worst is on a
tensor whose range is [0, 0.026].

### Range coverage of the fixed encodings

Measured on fp32 activations (`rangecheck.py`): tensors of the test rows that
leave the template's range, and the worst overrun as a share of the span.

| Checkpoint | Decoder tensors over / worst | Encoder tensors over / worst |
|---|---|---|
| ds8 | 21 of 308 / 3.9% | 20 of 240 / 9.6% |
| rv51 | 2 / 2.4% | 31 / 15.6% |
| cf3 | 3 / 17.4% (the output) | 18 / 9.6% |
| aom2 | 126 / 19.2% | 42 / 16.2% |
| meina10 | 20 / 10.9% | 16 / 9.6% |
| ar181 | 14 / 6.5% | 20 / 9.6% |
| anylora | 200 / 28.4% | 20 / 9.8% |

The graph inputs never left their range (latent [-92.6, 76.2]).

### Do fixed encodings hold across checkpoints? (decoder, estimate)

Same converted graph, encodings varied (`variants.sh`, `family.sh`):

| Checkpoint | Own encodings | Union of 4 (template) | Leave this one out | Union, margin 1.25 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|
| ds8 | 52.79 / 49.38 | 50.67 / 46.65 | 50.95 / 47.03 | 49.66 / 45.45 | 48.68 / 44.27 | 46.93 / 42.29 |
| rv51 | 52.18 / 47.43 | 48.72 / 43.00 | 48.72 / 42.97 | 47.48 / 41.53 | 46.37 / 40.23 | 44.42 / 38.13 |
| cf3 | 52.27 / 49.58 | 44.16 / 40.39 | 44.16 / 40.37 | 42.51 / 38.68 | 41.14 / 37.30 | 38.96 / 35.17 |
| aom2 | 52.93 / 48.42 | 52.76 / 48.23 | **45.46 / 31.33** | 52.18 / 47.68 | 51.64 / 47.04 | 50.47 / 45.64 |
| meina10 | | 47.56 / 42.39 | (held out) | 46.17 / 40.76 | 44.89 / 39.38 | 42.79 / 37.14 |
| ar181 | | 49.36 / 41.31 | (held out) | 48.30 / 39.93 | 47.33 / 38.62 | 45.56 / 36.64 |
| anylora | | 51.97 / 49.52 | (held out) | 51.45 / 48.75 | 50.84 / 48.27 | 49.72 / 46.88 |

Two encoding families (decoder, estimate): "standard" from ds8, rv51 and
cf3 only (240 rows), applied to the standard-VAE checkpoints; "NAI" from aom2
only (80 rows), applied to the two NAI-derived ones.

| Checkpoint | Union of 4 (template) | Its family's encodings | Change |
|---|---|---|---|
| ds8 | 50.67 / 46.65 | 52.78 / 49.36 | +2.1 / +2.7 |
| rv51 | 48.72 / 43.00 | 51.38 / 46.54 | +2.7 / +3.5 |
| cf3 | 44.16 / 40.39 | 48.80 / 45.35 | +4.6 / +5.0 |
| meina10 (held out) | 47.56 / 42.39 | 51.03 / 47.06 | +3.5 / +4.7 |
| ar181 (held out) | 49.36 / 41.31 | 51.41 / 44.69 | +2.1 / +3.4 |
| aom2 (NAI) | 52.76 / 48.23 | 52.93 / 48.43 | +0.2 / +0.2 |
| anylora (NAI, held out) | 51.97 / 49.52 | 51.98 / 45.13 | 0 / -4.4 |

With the standard family alone, the held-out standard checkpoints come
within 0 to 2 dB of what own-checkpoint encodings give the calibration ones.
The NAI-only set is too narrow (anylora's latents clip at the graph input,
12% overrun); for NAI VAEs the union is the better choice. The aom2 VAE's
activations are what widen the union and cost the standard VAEs their 2 to
5 dB.

Built as a real second decoder template (`tpl_std`, converter run with the
standard-family overrides; measured: packs native vs Python identical for all
7 checkpoints, SoC 85 context 60.1 MB in 49 s, SoC 68 2 MB compiles; scores
estimated with its own converted graph):

| Checkpoint | Standard-family template | Union template |
|---|---|---|
| ds8 | 52.78 / 49.38 | 50.67 / 46.65 |
| rv51 | 51.38 / 46.60 | 48.72 / 43.00 |
| cf3 | 48.81 / 45.38 | 44.16 / 40.39 |
| meina10 (held out) | 51.03 / 47.04 | 47.56 / 42.39 |
| ar181 (held out) | 51.41 / 44.68 | 49.36 / 41.31 |
| aom2, if misselected | **45.45 / 31.33** | 52.76 / 48.23 |
| anylora, if misselected | **45.90 / 32.57** | 51.97 / 49.52 |

Its recipe differs from the union template's in 22 conv-bias entries (the
int32 bias scale is input scale x weight scale), so a second template is a
second `recipe.bin` (20 kB) and `libqnn_model.so` (0.8 MB), same
`tpl_trim.pack` and manifests. Choosing between them needs a property of the
checkpoint's VAE. The decoder's largest weight separates the two families in
this set (standard 2.26 to 2.98, NAI-derived 7.2 for both), but that rests on
two NAI checkpoints and five standard ones; other VAEs (kl-f8-anime2,
ClearVAE, merges) are untested. A wrong choice costs up to 17 dB on the
worst row.

Encoder, round trip mean / worst (estimate):

| Checkpoint | Own | Union (template) | Leave out | Margin 1.25 | 1.5 | 2.0 |
|---|---|---|---|---|---|---|
| ds8 | 52.54 / 43.53 | 52.46 / 43.80 | 52.44 / 43.40 | 52.43 / 43.74 | 52.23 / 43.08 | 52.31 / 45.05 |
| rv51 | 53.92 / 48.80 | 53.93 / 48.84 | 53.96 / 48.94 | 53.89 / 48.40 | 53.92 / 48.81 | 53.75 / 48.09 |
| cf3 | 50.97 / 43.73 | 50.95 / 43.91 | 50.87 / 42.41 | 50.94 / 43.87 | 50.78 / 43.68 | 50.78 / 43.56 |
| aom2 | 54.05 / 49.81 | 54.12 / 49.64 | 54.15 / 49.03 | 54.07 / 49.50 | 54.01 / 48.99 | 53.88 / 49.09 |
| meina10 | | 52.14 / 46.15 | (held out) | 52.05 / 45.60 | 52.05 / 46.17 | 51.87 / 45.38 |
| anylora | | 54.59 / 45.96 | (held out) | 54.52 / 45.98 | 54.46 / 45.82 | 54.34 / 46.14 |

The encoder does not care which encodings it gets: every variant is within
0.3 dB of the template on the mean.

Where the error comes from (estimate, template encodings, weights left in
float32, `--no-weights`):

| | ds8 | cf3 | aom2 |
|---|---|---|---|
| Decoder, activations only | 51.86 / 48.16 | 44.50 / 40.74 | 55.29 / 52.17 |
| Decoder, full (template) | 50.67 / 46.65 | 44.16 / 40.39 | 52.76 / 48.23 |
| Encoder, activations only | 62.35 / 58.27 | 61.50 / 56.12 | 63.12 / 58.47 |
| Encoder, full (template) | 52.46 / 43.80 | 50.95 / 43.91 | 54.12 / 49.64 |

The decoder's error is mostly the uint16 activation ranges (which is why the
encodings matter there); the encoder's is almost all int8 weights (its
activations-only score equals FP16). Better encoder accuracy would need
16-bit weights on some layers, not other encodings. Not tried.

Reading (inferred from the tables):

- Fixed encodings hold in the sense that no checkpoint breaks: the worst
  test row of any checkpoint is 40.4 dB, held-out ones included. They do not
  hold in the sense of matching per-checkpoint quality: fitting the encodings
  to the checkpoint itself gains 2 to 4 dB on ds8 and rv51 and 8 dB on cf3.
- The NAI-derived VAE has to be in the calibration set. Without it (aom2
  left out) its worst row drops to 31 dB; with it, anylora, never seen,
  scores 52.0 / 49.5.
- Margins do not help. Each widening costs 1 to 2 dB on every checkpoint;
  they only raise the worst preview rows. The overruns in the range table are
  real but cost less than the resolution a margin gives up. The template uses
  no margin.

## 5. Decoded images

Measured images, estimate arithmetic: `npuforge-work` strips, each fp32 |
integer | absolute difference x10, the worst and the median test row of every
checkpoint (`pick/`, 22 JPEGs). At 1x the integer images are not
distinguishable from the fp32 ones, including the worst decoder row overall
(cf3, 40.4 dB: an autumn lake, error concentrated on fine foliage edges) and
the worst encoder row (ds8 photo, 43.8 dB: error at a bright snow spray).

## 6. Compile targets

Measured. x86 `qnn-context-binary-generator` with the ds8 pack; graph config
`dsp_arch v73`; `qnn-context-binary-utility` on each context and the
embedded compiler options read by `flags.py`.

| Target | Decoder | Encoder | `relaxed_precision_flag` | `soc_type` |
|---|---|---|---|---|
| SoC 85, 8 MB | 60.1 MB, 51 s, 1.8 GB peak | 40.8 MB, 26 s, 1.0 GB | false | SM8735 |
| SoC 68, 2 MB | 98.7 MB, 229 s, 3.4 GB | 51.4 MB, 68 s, 1.5 GB | false | SM8635 |
| SoC 68, 8 MB | 60.2 MB, 50 s, 1.8 GB | 40.7 MB, 26 s, 1.0 GB | false | SM8635 |
| SoC 43, 8 MB | 60.1 MB, 50 s, 1.8 GB | 40.8 MB, 26 s, 1.0 GB | true | SM8550 |

All 8 contexts carry 0 fp16 kernel names. The 2 MB VTCM build is 64% larger
(decoder) because the compiler spills more tiling; its speed is unknown.

Graph I/O, identical in every context:

| Graph | Tensor | Type | Shape | scale | offset | Float range |
|---|---|---|---|---|---|---|
| Decoder | `input` | UFIXED_POINT_16 | [1, 4, 64, 64] | 0.00257664 | -35955 | [-92.64, 76.22] |
| Decoder | `output` | UFIXED_POINT_16 | [1, 3, 512, 512] | 9.41969e-05 | -36479 | [-3.436, 2.737] |
| Encoder | `input` | UFIXED_POINT_16 | [1, 3, 512, 512] | 3.0518e-05 | -32768 | [-1, 1] |
| Encoder | `mean` (output 0) | UFIXED_POINT_16 | [1, 4, 64, 64] | 0.00291749 | -39089 | [-114.04, 77.16] |
| Encoder | `std` (output 1) | UFIXED_POINT_16 | [1, 4, 64, 64] | 3.9572e-07 | 0 | [0, 0.0259] |

Every quantization is per tensor, `QNN_QUANTIZATION_ENCODING_SCALE_OFFSET`.
Because the encodings live in the template, these values are the same for
every checkpoint (the pack carries only weights).

The shipped SD1.5 UNet template (2,383-entry recipe, `template/`) with a ds8
pack also compiles for every one of these targets (measured: SoC 85 127 s,
5.85 GB peak; SoC 68 2 MB 174 s, 6.30 GB; SoC 68 8 MB 146 s, 5.98 GB; SoC 43
118 s), `relaxed_precision_flag` false on 85 and 68. Its one FLOAT_32 tensor
(the timestep projection Cast) does not trip the validator. The inpaint and
Swap UNet templates were not compiled for 85 or 68.

## 7. Runtime contract

What changes for a generating app, against the FP16 VAE contexts (which have
float32 I/O):

- `vae_decoder.bin` input and output, and `vae_encoder.bin` input and both
  outputs, are `QNN_DATATYPE_UFIXED_POINT_16`, NCHW, per-tensor scale/offset.
- Quantize a float x: `q = clamp(round(x / scale - offset), 0, 65535)`.
  Dequantize: `x = (q + offset) * scale`. Scale and offset come from the
  context's tensor metadata (`QnnSystemContext_getBinaryInfo`), not from a
  side file.
- Latent scaling (0.18215) stays outside the graph, as now; the decoder takes
  the unscaled latent, the encoder returns unscaled `mean` and `std`, in that
  order. File names, shapes and graph name (`model`) are unchanged.
- Values outside the range clamp: decoder inputs beyond [-92.6, 76.2]
  (larger than any latent seen, max |x| 59 in these tests) and decoder
  outputs beyond [-3.44, 2.74] (the app clips to [-1, 1] anyway).

Nightmare (read only, from its source; inferred, not run): it already
handles this. Its SD1.5 VAE path (patch 012, since 1.6.033) checks each
tensor's type: FLOAT_32 is copied, anything else is treated as uint16 and
quantized/dequantized with the formulas above using the scale and offset it
deep-copies from the context's binary info. It matches outputs by position
(0 = mean, 1 = std), takes mean + std x noise for img2img and the mean alone
for inpaint, checks only element counts, and has no marker that would reject
a uint16 VAE. So no Nightmare change is needed, and no export marker is
needed for this. Two caveats seen in that code: a UFIXED_8 tensor would
overflow its uint16 buffer (not produced here), and FLOAT_16 I/O is not
supported (not produced either).

## 8. App selection (proposed patch, not applied)

`npuforge-work/2026-12-01-intvae/patch/integer-vae-app.diff`
(applies cleanly to `c79d353`). Measured in a scratch worktree with the patch
applied: the app and its unit tests compile, and `OldChipTest` passes 10 of
12 (the new test included); one skipped, and `everyShippedTemplateConfigConverts`
fails there only because a fresh checkout has none of the untracked
generated template assets (it found 5 configs, needs 8).

- Assets: the two templates go to `components_sd15/vae_encoder_int/` and
  `components_sd15/vae_decoder_int/` (recipe.bin, tpl_trim.pack,
  requirements.json, sources.txt) and their `libqnn_model.so` wherever the
  FP16 VAE libraries are packaged (`docs/BUILD.md`). About 1.6 MB of
  libraries and 70 kB of assets.
- `OldChip.integerVae(target, socModel)`: true for a target without FP16
  (`V73_2MB`), or with no target when `Build.SOC_MODEL` is SM8735 or
  SM8635. `OldChip.vaeTemplateDirectory(...)` appends `_int`.
- `ConvertService`: the SD1.5 VAE loop takes its template directory from
  that function and records it in the diagnostic. SD1.5 inpaint and SD1.5
  Swap share `components_sd15`, so they follow automatically (their UNets
  are unverified on 85/68, above).
- `OldChip.targetsFor` no longer filters on `fp16`, so "Build for v73
  (2 MB)" appears on newer phones; `allowsSdxl` now also requires `fp16`, so
  that target stays SD1.5 only.
- `Converter`: the SM8735 FP16 error stays as the fallback for an unknown
  FP16-less SoC; its comment says so.
- `OldChipTest`: `aTargetWithoutFp16IsNeverOffered` becomes
  `aTargetWithoutFp16TakesTheIntegerVaeAndNoSdxl`; the offered-targets
  lists include `V73_2MB`.
- `tools/vae_template.py`: the integer tolerance gate (section 2) and the
  integer conversion flags in its docstring.

Not in the patch: a UI line telling the user the VAE is integer (lower
quality than FP16), and the `docs/LIMITS.md` text. Both should wait for the
phone run.

## 9. Not measured, next

- A phone. On an SM8735 or SM8635: convert one SD1.5 checkpoint with the
  patch, check that both VAE contexts load and decode in Nightmare, time them,
  and compare a render against the same seed on an FP16 phone. On any phone:
  a "Build for v73 (2 MB)" export.
- Whether a SoC 85 or 68 context loads on chips with FP16 (open since the
  previous note).
- The standard-family decoder template (section 4) as a second asset set,
  once more VAE families have been checked against a selection rule.
- Encoder: its error is int8 weights; 16-bit weights on the most sensitive
  layers would be the lever.
- Per-checkpoint encodings would recover 2 to 8 dB, but the encodings sit in
  the compiled model library, not in the pack; that would mean calibrating on
  the phone and a template whose activation ranges are patchable data.
  Not attempted.

## Cost

One rented instance (RTX A5000, 56 cores, 150 GB disk) for 1.82 hours at
$0.242 an hour: $0.44, plus about 31 GB of downloads (QAIRT, NDK, eight
checkpoints, COCO val2017, Python packages) at $0.0026 a GB, about $0.08.
About $0.52 in all. Destroyed at the end; nothing large was copied to the PC
(about 25 MB of results).

## Artifacts

`npuforge-work/2026-12-01-intvae/` (outside the repository):

| Path | What |
|---|---|
| `template/{dec,enc}/` | assets, x86_64 and aarch64 `libqnn_model.so`, `model.cpp`, `model_tpl.cpp`, `recipe.json`, gzipped `model_net.json`, converter and recipe logs |
| `template/ov_{dec,enc}.json`, `*_cover.txt` | the activation encodings (converter overrides) and the 2 converter input rows |
| `template_std/` | the standard-family decoder template (x86 library only) and its encodings |
| `unet_ctx/` | context JSON of the shipped SD1.5 UNet template on the four targets |
| `ctx/` | `qnn-context-binary-utility` JSON of every context (binaries not kept) |
| `eval/`, `eval_std/`, `var/` | per-row results (jsonl) and the variant encodings |
| `logs/`, `packlogs/` | build, variant, simulator (`simscore.log`) and pack-writer logs |
| `stats/` | per-row min/max of every tensor, every checkpoint |
| `data/` | generation metadata (prompts, seeds, samplers) and file lists; the tensors themselves were not kept |
| `pick/` | the comparison strips |
| `patch/` | the proposed patch and the patched files |
| `scripts/` | everything above (`gen.py`, `photos.py`, `stats.py`, `encodings.py`, `convert.sh`, `vae_template_q.py`, `build_all.sh`, `fq_eval.py`, `report.py`, `rangecheck.py`, `variants.sh`, `family.sh`, `compile.sh`, `armlib.sh`, `ctxinfo.py`, `flags.py`, `sim.sh`, `simrun.sh`, `unet_check.sh`, `pick.py`) |
