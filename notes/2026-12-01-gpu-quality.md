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
