# SDXL quality questions on a rented GPU (1 December 2026)

Host: Vast.ai RTX 4090 (about 0.5 h; with two failed hosts before it, about
$0.55 in total). diffusers, Euler, 28 steps, CFG 6. Inputs verified by SHA-256:
the hosted SDXL inpaint difference (`2cc2aee6...`, matches `InpaintDiff.kt`),
WAI-REALISM-Illustrious v1.0 (`1e6eb29c...`), Raehoshi illust XL v11.0
(`0753c9dd...`), Illustrious-XL v1.0 (`735cf3fe...`). Scripts, images and
latents are outside the repository (`npuforge-work/2026-12-01-gpu/`).

## A. SDXL inpaint blotch (ROADMAP 7): the difference is the cause

Illustrious-XL v1.0 plus the difference, added in float32 the way
`tplconv --inpaint-diff` does (checkpoint `conv_in` zero-padded to 9 channels;
all 1680 keys matched; the mask half of `conv_in` equals the official inpaint
model's). Two source images, four masks, strengths 1.0 and 0.75, seeds 1 and 2.
The 2026-10-05 phone test's exact mask, prompt and seed were not recorded.

| Model | Strength 1.0 | Strength 0.75 |
|---|---|---|
| Illustrious + difference, fp16 | oversaturated orange/red/teal mosaic fill; colour shifts outside the mask too | smeared grey fill with a visible edge |
| Same, fp32 | same as fp16 | same as fp16 |
| Official SDXL inpainting UNet | clean | clean |
| Illustrious, 4-channel latent blend | clean | clean |

Measured: the failure appears in full-precision diffusers, so neither INT8
quantization nor the template calibration is needed to produce it.
Inference: add-difference from the SDXL base inpaint model does not carry over
to Illustrious-family checkpoints.

## B. Grey dots (2.50 VAE decoder): not reproduced on the GPU

Five WAI close-up portraits; latents saved before decoding.

- Original SDXL VAE: fp32 clean; in fp16 its activations (peak about 1e6)
  overflow and the output is all NaN.
- fp16-fix VAE and WAI's embedded VAE (which is the fp16-fix VAE): no NaN or
  overflow in fp16 or fp32, largest activation 3,728. fp16 and fp32 decodes
  are practically identical (isolated-pixel counts 18/45/59/59/467 against
  17/45/58/60/470; mean difference from the fp32 original-VAE decode 0.002).
  No dots at nostrils or eye corners.

Inference: the dots come from the phone side (the 2.50 context build or HTP
arithmetic). Caveat: GPU convolutions accumulate in fp32, so this does not rule
out an fp16 accumulation effect on HTP. Next: decode these saved latents with
the 2.50 and 2.28 decoder contexts in the QNN HTP simulator.

## C. Raehoshi v11 broken plain SDXL export (#9)

Seven fp16 references (four prompts, seeds 7 and 8): all clean, no NaN. The
checkpoint is epsilon-prediction with the fp16-fix VAE embedded. Inference:
the broken plain-SDXL phone export is not explained by the checkpoint's own
fp16 behaviour; the plain template's fixed activation encodings remain the
suspect (the Swap export of the same checkpoint is fine).

## Security note

The setup scripts twice wrote the Hugging Face token into a log on a rented
host (a `set -x`, then an error message after a Windows line ending in the
token file). Both hosts were destroyed. Rotating the token is advisable.

## B2. Grey dots in the HTP simulator

Host only, no phone. QAIRT 2.50.0.260828 x86 HTP backend (`qnn-net-run
--retrieve_context`), run on a rented Vast CPU box (EPYC 7713, 61-core quota,
about $2 in total) because a 1024 px decode takes over an hour there.
Inputs: the five saved latents from section B, divided by 0.13025 (neither
decoder graph includes the scaling). References: the GPU fp16-fix fp32 decode
(8-bit PNG) and an fp32 onnxruntime CPU decode of the same ONNX. Scripts,
PNGs, x8 difference maps and crops: `npuforge-work/2026-12-01-gpu/B2/`.

Decoders compared:

- **Mr.J's decoder**, the file npuforge 1.0.12 and earlier downloaded
  (`Mr-J-369/Fancy-AI/vae_decoder.bin`, 124,145,576 bytes), run as is:
  stamped v2.50.0.260828, v75 / soc 57, float32 NCHW I/O.
- **npuforge's template decoder** (what the app now compiles on the phone):
  `tools/vae_template.py` export of the fp16-fix VAE, 2.50 converter with
  `--float_bitwidth 16 --float_bias_bitwidth 16 --preserve_io`, contexts for
  v79 / soc 69 and v75 / soc 57 (152 to 153 MB, compile 271 to 300 s and
  6 GB on the box; 1390 s and 5.9 GB in WSL).

### Measured

The simulator emulates HTP reduced-precision arithmetic, not fp32: in a tiny
FP16 graph `(x+1)-x` gives 0 at x = 4096 and 2 at x = 2048, a 1x1 conv
summing to 63,300 returns 63,296, and larger results saturate (65,536 for the
conv, 131,072 for `x*x`) instead of becoming inf.

| Decoder | Image | PSNR vs GPU fp32 | Max abs error | Pixels off by > 0.1 | Isolated pixels (GPU fp32) |
|---|---|---|---|---|---|
| GPU fp16-fix fp16 (section B) | p0 / p1 | 62.5 / 62.9 dB | 0.012 / 0.016 | 0 / 0 | |
| npuforge template, v79 | p0 | 53.7 dB | 0.016 | 0 | 49 (48) |
| npuforge template, v79 | p1 | 50.8 dB | 0.016 | 0 | 62 (58) |
| npuforge template, v79 | p3 | 56.4 dB | 0.016 | 0 | 476 (471) |
| Mr.J, v75 | p0 | 42.1 dB | 0.208 | 381 | 56 (48) |
| Mr.J, v75 | p1 | 42.2 dB | 0.173 | 129 | 86 (58) |
| Mr.J, v75 | p3 | 40.9 dB | 0.126 | 79 | 497 (471) |

- **Mr.J's decoder reproduces the dots** in all three portraits: a dark
  grey, slightly blue spot 5 to 8 px across in the darkest part of each
  nostril, and spots at eye corners and pupils. Example (p1): reference
  RGB (9, 10, 9) becomes (42, 47, 52); a red nostril shadow (53, 9, 4)
  becomes (33, 36, 32). Crops: `B2/crops/*__mrj250__tpl250v79.png`.
- **npuforge's template decoder shows no dots**: no pixel off by more than
  0.1, at most 6 isolated pixels more than the GPU fp32 decode. Its lower PSNR
  comes from a uniform offset (mean abs error 0.0006 to 0.0021), not
  from local defects.
- v75 versus v79 makes no difference for the template: 64x64-latent crops
  (512 px, around the nostrils and eyes of p0 and p1) give identical numbers
  for both archs (61.7 to 62.7 dB against fp32 ONNX, 0 or 1 new isolated
  pixel).
- Mr.J's context is not an FP16 graph: its constant section is 50.1 MB
  against 103.5 MB for the FP16 template (about one byte per weight), its blob
  names `Quantize`, `ConvLayer.opt.convert_weights_to_signed.packed.tcm` and
  `ConvLayer.opt.bias_scale_shuff` kernels, and its float output lies on a
  uniform grid of step 1.02e-4 (11,891 distinct values in p1; the FP16
  template's output has 22,800, smallest step 6e-8).
- The stock SDXL VAE through the same FP16 template (64x64 crops) fails
  globally (15 to 20 dB, outputs from -18.6 to 10.1), not with dots.
- fp32 activations (onnxruntime, p1) at the four largest dots are 2 to 36
  times each tensor's 99.99th percentile in most tensors from
  `up_blocks.1.resnets.1` to `conv_norm_out` (80 of 217 tensors at 128 px or
  more have a maximum over 3 times their 99.99th percentile with a dot
  above 2 times it); control points on the cheek and forehead
  are at most 1.3 times. Largest: `conv_norm_out` output, maximum 1,567,
  99.99th percentile 43, dots at 22 to 36 times it.
- **QAIRT 2.28 cannot build this FP16 decoder**: the x86 compiler stops at
  `_decoder_mid_block_resnets_0_norm1` (`could not create op:
  q::InstanceNorm_sf.fp16.tcm`) for v79, v75, v73 and v69, O1 to O3,
  VTCM 0 or 8 MB, and also at a 64x64 latent. Without `fp16_relaxed_precision`
  it fails earlier at the float32-to-float16 `Convert`. The 2.28-converted
  model compiled by 2.50 was stopped after 3 h 10 min at 36 GB RSS (the
  2.50-converted one takes 5 min).
- Mr.J's `vae_qnn2.28.zip` (as hosted on 1 December) holds a decoder
  byte-identical to `vae_decoder.bin` (MD5 `c2c03dc7...`), stamped 2.50.
- Simulator wall time per 1024 px decode on the box: 4,280 to 4,517 s for the
  FP16 template, 9,254 to 11,336 s for Mr.J's; 936 to 1,506 s for a 512 px
  crop.

### Inferred

- The grey dots come from Mr.J's quantized decoder (16-bit fixed-point
  activations from calibrated ranges, 8-bit weights), not from QAIRT 2.50 or
  from HTP FP16 arithmetic. The darkest pixels carry the image's activation
  outliers; a fixed calibrated range clips them and the pixel is lifted toward
  grey. The same latents decode cleanly through an FP16 graph compiled by the
  same 2.50 compiler.
- The app's current SDXL VAE (FP16 template, compiled on the phone) should
  not show the dots. A phone decode with it is still untested.
- The "2.28 decoder" that cleared the dots for the testers cannot be an FP16
  build of this graph and is not the hosted `vae_qnn2.28.zip`; it was a
  different artifact (perhaps a quantized decoder with wider ranges). Not
  verified.
- The first diverging layer inside Mr.J's graph could not be located: only
  its compiled context exists, and `qnn-net-run --debug` needs the model
  library. The activation ranking above points at `up_blocks.1` through
  `conv_norm_out`.
