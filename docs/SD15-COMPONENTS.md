# Checkpoint-owned SD1.5 components

SD1.5 now follows the same component ownership as SDXL: UNet, CLIP, embeddings
and VAE weights come from the selected checkpoint. The standard tokenizer is
bundled, and conversion does not download or read shared model weights. Legacy
component backup/restore remains available for existing archives.

The app selects `components_sd15` assets for SD1.5 and `components_sdxl` for SDXL.
Both paths check required tensor names, shapes and F16/F32/BF16/F64 dtypes (F64 is read as F32) before running
native conversion. Missing components are errors; donor substitution is not a
fallback. Native writers reject non-finite component weights and FP16 overflow.

## Runtime contract

- CLIP: `clip_v2.mnn`, `token_emb.bin`, `pos_emb.bin`. The graph preserves the
  existing SD1.5 **clip-skip 2** contract: 11 transformer layers followed by the
  checkpoint's final LayerNorm. This differs from SDXL CLIP-L's unnormalized
  penultimate hidden states. Input and output are float32 `[1,77,768]`.
- VAE encoder: float32 planar `[1,3,512,512]` image input; `mean` and `std`
  outputs `[1,4,64,64]`.
- VAE decoder: float32 planar `[1,4,64,64]` input to `[1,3,512,512]` output.
  The generator continues to apply latent scaling `0.18215` outside the graphs.
- Integer VAE, for chips without FP16 (SM8735, SM8635, SM7635, SM7675, SM7750, and the "v73, 4 MB"
  and "v73, 2 MB" build targets): `components_sd15/vae_{encoder,decoder}_int`, int8 weights,
  uint16 activations and **uint16 graph I/O** with a per-tensor scale and
  offset fixed in the template (read from the context's tensor metadata), same
  shapes, names and output order. Float32 I/O is impossible on those chips:
  any float32 boundary inserts a Convert node that their op validator rejects.
  Nightmare Mobile reads uint16 VAE I/O since 1.6.033. Phone result (S25 Ultra,
  2026-12-01): 48.7 to 49.6 dB against the FP16 decoder's render, slower;
  [LIMITS.md](LIMITS.md#builds-for-older-chips).
- QNN: QAIRT 2.50, 8 MB VTCM and the existing SD1.5 compiler settings; the config
  names v73/soc43, but on-phone compiles build for the phone's own HTP arch ([LIMITS.md](LIMITS.md)).
  VAE internal floating arithmetic is FP16 despite float32 external tensors.
- ZIP: existing seven flat filenames; no SDXL markers are added to SD1.5 output.

## Extra sizes and 231-token prompts

A plain SD1.5 export can add UNet patches for 512x768, 768x512 and 231-token
prompts ([LIMITS.md](LIMITS.md#sd15-extra-sizes-and-231-token-prompts); host and
simulator measurements in
[notes/2026-12-01-sd15-512x768-231tok.md](../notes/2026-12-01-sd15-512x768-231tok.md),
phone measurements in [notes/2026-12-01-phone-tests-2.md](../notes/2026-12-01-phone-tests-2.md)).

**Phone result** (S25 Ultra, DreamShaper 8, Nightmare Mobile 1.6.359,
2026-12-01): the 512x768 and 768x512 compiles took 341.8 s and 339.4 s against
173.9 s for the main UNet and peaked 39 % and 27 % above its 4.90 GiB; the
231-token compile took 164.6 s at +1 %. Patches in the export: 7.2, 4.4 and
3.2 MB. Nightmare listed all three sizes and rendered them cleanly: 20 steps in
3.5 to 3.75 s at 512x512, 5.3 to 5.6 s at 512x768 and 768x512. The 231-token
patch renders in Nightmare Mobile 1.6.364 or newer (measured in 1.6.363 with an
npuforge 1.0.13 export, 2026-12-02): 27.8 dB against the 77-token graph on a
short prompt with no visible difference, words past token 77 reach the picture,
and 164 vs 143 to 149 ms a UNet step at 512x512.

The components do not change:

- **CLIP** stays the 77-token graph. A 231-token prompt is three 77-token chunks
  (BOS, up to 75 tokens, padding 49407), each encoded separately with the
  model's clip skip and concatenated; unused chunks are zeros. The UNet's
  `encoder_attention_mask` [1,231] is 1.0 over every position of a used chunk
  and 0.0 elsewhere, the convention of Nightmare's SDXL `231_masked_v1` path.
  The empty uncond prompt is one chunk, mask [1,0,0] by chunk. This is the
  contract measured on the simulator; Nightmare Mobile implements it from
  1.6.364 (backend 062).
- **VAE** stays the 512 graphs. Nightmare decodes other sizes by tiling the 512
  decoder (64-latent tiles, at least 16 overlap; two decoder calls per
  non-square render on the phone). In fp32 that tiling alone is 28 to 37 dB
  from a full-image decode at 512x768 and 768x512 (host), with no visible seam
  on the host or in the phone renders; a dedicated decoder graph built the same
  way scored 73 to 76 dB on the simulator, but no app can use one today, so
  none is shipped.

## Authoring and assets

Generated artifacts remain ignored under `app/src/main/assets/components_sd15`:

```text
clip_recipe.bin
clip_requirements.json
tokenizer.json
vae_encoder/{libqnn_model.so,recipe.bin,tpl_trim.pack,requirements.json,sources.txt,htp_config.json}
vae_decoder/{libqnn_model.so,recipe.bin,tpl_trim.pack,requirements.json,sources.txt,htp_config.json}
vae_encoder_int/, vae_decoder_int/   (the integer VAE, same files; [BUILD.md](BUILD.md))
```

The source tools are shared with SDXL. See [CLIP authoring](CLIP-COMPONENTS.md)
and [VAE authoring](VAE-TEMPLATES.md) for family-specific commands. The native
CLIP recipe format and floating weight rules are unchanged.

Authoring uses the pinned [SD1.5 FP16 archive](https://huggingface.co/Comfy-Org/stable-diffusion-v1-5-archive).
Only its CLIP and VAE tensor ranges were fetched: 445 source tensors, about
394 MiB. The local reference is deliberately component-only and cannot be used
as a complete checkpoint in the app. Original header, source revision and HTTP
range checks are retained with the local validation artifacts. Generated
recipes remove learned reference weights; each conversion supplies its own.

## Local validation

- Native CLIP output matches all three reference files by full SHA-256 and size.
  MNN prompt/empty fixture relative RMSE is 0.262% / 0.442% against the original
  encoder using clip-skip 2. Host conversion took 1.49 seconds and 82 MiB peak
  RSS; these are not phone measurements.
- All 248 VAE parameters map uniquely; native, Python and QNN converter weight
  packs are byte-identical. Authoring now rejects ambiguous mappings, including
  distinct F32 weights that become identical after FP16 rounding.
- Both v73/soc43 HTP contexts compile successfully. Compiled metadata verifies
  the 512px planar float32 interfaces above: encoder context 75,774,136 bytes,
  decoder context 110,055,552 bytes.
- A 512px host fixture stayed finite in FP32 and FP16. Relative RMSE was
  0.4815% for encoder mean, 0.3982% for encoder std and 0.04780% for decoder
  output. This is a host arithmetic check, not phone QNN inference validation.
- At component integration, Android debug assembly and lint passed with no lint
  findings, alongside 28 existing Python/native tests and two VAE authoring
  cases. See [Testing](TESTING.md) for the current suite and commands.
- SDXL component assets remain byte-identical to the preceding APK.
- All 30 component asset files and both native writers were verified byte for
  byte inside the final debug APK.

## Quality limits

Own-component conversion prevents borrowing another model's trained weights.
It does not repair bad source weights. The earlier MistoonAnime failure was a
corrupt local file (non-finite VAE values and damaged UNet tensors from the
same byte onward; [LIMITS.md](LIMITS.md) §MistoonAnime); such a file should
report the invalid VAE instead of silently substituting another decoder.

Kohya text-encoder LoRA (`lora_te_*`) is merged into the CLIP weights before
`clip_v2.mnn` is written; it is host-tested only and not yet measured on a phone
([LIMITS.md](LIMITS.md) §Text-encoder LoRA). The clip skip 2 graph has no
twelfth layer, so that layer's six modules have no effect and the log says so. Clip skip is baked into the
exported `clip_v2.mnn`; the app offers 1 or 2 (default 2, the earlier contract;
[CLIP-COMPONENTS.md](CLIP-COMPONENTS.md) §SD1.5). VAEs requiring full float32 arithmetic are
not supported by these HTP templates. End-to-end phone conversion and rendering
with the expanded SD1.5 pipeline is measured for one checkpoint: DreamShaper 8,
converted in the app on the S25 Ultra in 176.6 s and rendered in Nightmare
Mobile 1.6.359 (2026-12-01, `notes/2026-12-01-oldchip-e2e.md`). Other
checkpoints, img2img with the converted encoder and text-encoder LoRA have no
phone result yet.
