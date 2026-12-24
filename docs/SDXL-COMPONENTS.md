# Checkpoint-owned SDXL components

The app converts SDXL UNet, CLIP-L, CLIP-G and token/position embeddings from
the selected single-file checkpoint. The VAE is the exception: both VAE
contexts are built from `madebyollin/sdxl-vae-fp16-fix` (MIT), compiled on the
phone once for its own arch and cached, because HTP computes the VAE in FP16
and the stock SDXL VAE overflows there (black images, September 2026). The
checkpoint's own VAE tensors are neither required nor read
(`CheckpointInfo` checks only the CLIP manifest for SDXL). The standard
tokenizer is shared.
[SD1.5 has the same component ownership](SD15-COMPONENTS.md), with its own
text-encoder graph and 512px VAE templates, and there the VAE is the
checkpoint's.

The user-confirmed Pony diagnostic showed that replacing the CLIPs fixed that
model while preserving its compiled UNet and VAE. The user subsequently confirmed
excellent `waiIllustriousSDXL_v170` output from the full app conversion pipeline.
This establishes a successful phone conversion and text-to-image result for that
checkpoint. Other derivatives, image-to-image and other phones still need testing.

## Runtime

1. Read the checkpoint header and validate required component names, shapes and
   F16/F32/BF16/F64 dtypes (F64 is read as F32). The foreground service repeats validation on the imported file.
2. `libcomponentconv.so` reconstructs both MNN graphs and four embedding files
   from `components_sdxl/clip_recipe.bin`. The recipe contains sparse graph bytes
   and tensor mappings, without learned donor payloads. Output weights come from
   the checkpoint, processed one row at a time.
3. VAE, only when no matching cached build exists (`SdxlVae`, stamp: fp16-fix
   SHA-256 prefix, QAIRT version, template version, SoC): download the pinned
   fp16-fix `sdxl.vae.safetensors` (334.6 MB), add the `first_stage_model.`
   prefix so the templates read it like a checkpoint, then `libtplconv.so`
   writes a weight pack for each VAE graph. Rule 6 writes IEEE FP16 with
   round-to-nearest-even; rule 7 writes FP32. Conv permutations and trailing
   singleton removal preserve the generated graph's tensor layout. Non-finite
   values and FP16 weight overflow fail conversion.
4. The QNN compiler builds each VAE context in a separate process with the
   storage-backed allocator (free-storage gate 8 GB), retaining only its output
   before starting the next graph; the contexts are cached in
   `filesDir/vae_sdxl` and copied into every later SDXL export. The existing
   UNet pipeline follows.
5. Assembly requires every output file and exports the existing flat ZIP names,
   `SDXL` marker and `231_masked_v1` contract. Temporary packs/checkpoints are
   removed before ZIP assembly to reduce peak storage.

CLIP-L uses 11 transformer layers and penultimate hidden output, with embedded
FP16 weights. CLIP-G uses all 32 layers, penultimate hidden output and per-token
final-layer-normalized projection. The verified MNN 3.6.1 export uses symmetric
per-channel INT8 external weights (`readType=0`), despite the original export
command requesting asymmetric quantization. The recipe writer inspects actual
format metadata rather than assuming the flag was honored.

VAE encoder input is planar float32 `[1,3,1024,1024]`; outputs are posterior mean
and standard deviation `[1,4,128,128]`. Decoder input is planar float32
`[1,4,128,128]`, output `[1,3,1024,1024]`. Latent scaling remains in the generator.

## Limits

- HTP runs floating graphs in FP16 internally. Float32 external tensors do not
  provide float32 VAE arithmetic, which is why the VAE is always fp16-fix and
  never the checkpoint's: a checkpoint whose VAE differs from SDXL's (a custom
  fine-tuned VAE) decodes with fp16-fix weights instead. The stock SDXL VAE
  through the same FP16 template fails globally on the simulator (15 to 20 dB,
  outputs from -18.6 to 10.1).
- Phones without FP16 (SM8735, SM8635, SM7635, SM7675, SM7750) cannot compile
  this VAE; SDXL stops there with a message, whether or not a VAE zip was imported. There is no integer SDXL VAE.
- The existing fixed UNet activation ranges and QNN device target are unchanged.
  Using a checkpoint's components does not prove every SDXL derivative works.
- Kohya text-encoder LoRA is merged into both CLIPs before they are written:
  `lora_te1_*` into CLIP-L, `lora_te2_*` into CLIP-G, whose q/k/v deltas go into
  the matching row thirds of the fused OpenCLIP `in_proj_weight`. The merged
  weights are then encoded as usual (FP16 CLIP-L, INT8 CLIP-G). Text-only
  adapters are accepted. Host-tested only, not yet measured on a phone
  ([LIMITS.md](LIMITS.md) §Text-encoder LoRA). SDXL Swap exports bake no LoRA,
  including its text-encoder half.
- Pruned checkpoints missing required CLIP/VAE weights are rejected. There is no
  automatic donor substitution.
- Legacy SDXL shared-component backup/restore remains available but is not used
  by new SDXL conversions.

## Build assets

Generated assets live under `app/src/main/assets/components_sdxl/` and are
gitignored. A complete local build needs:

```text
clip_recipe.bin
clip_requirements.json
tokenizer.json
vae_encoder/{libqnn_model.so,recipe.bin,tpl_trim.pack,requirements.json,sources.txt,htp_config.json}
vae_decoder/{libqnn_model.so,recipe.bin,tpl_trim.pack,requirements.json,sources.txt,htp_config.json}
```

`tools/export_clip_components.py` exports and checks both CLIPs in separate host
processes. `tools/clip_recipe.py` authors the sparse recipe from those MNN exports and
checks every learned payload against its source checkpoint before removing it.
`tools/vae_template.py` exports standard AutoencoderKL graphs and authors VAE
recipes. Its recipe command requires coverage of all 108 encoder and 140 decoder
parameters and exact equality with the QNN converter's original weight pack.

Use QAIRT 2.50 with preserved float32 I/O and FP16 weights and biases for VAE
authoring. HTP rejects mixed FP16 convolutions with FP32 biases. Patch both
generated graphs with `tools/tpl_patch.py`, then
build their ARM64 model libraries without embedded weights. Runtime graph
configuration uses the existing SDXL v75/soc57 target. See [BUILD.md](BUILD.md)
for SDK placement and native library packaging. Generated SDK/model binaries
and checkpoint weights must remain outside source control; see `NOTICE`.
Detailed reproduction: [CLIP authoring](CLIP-COMPONENTS.md) and
[VAE authoring](VAE-TEMPLATES.md).

## Validation

- Native CLIP conversion reproduces all seven verified Pony component files
  exactly by full-file SHA-256 and size. Host timing was 13.22 seconds with
  137 MiB peak RSS; this is not a phone benchmark.
- Native FP16/FP32 tests cover tie-to-even rounding, subnormals, signed zero,
  convolution layout, attention singleton dimensions and invalid values.
- Existing native and Python LoRA regressions pass after adding the float rules.
- At component integration, 30 Python/native tests passed, including 13 CLIP
  writer cases for quantization, QKV slicing, projection transpose and malformed
  inputs. The current suite and commands are documented in [Testing](TESTING.md).
- Both VAE native packs reproduce the QNN converter's weight bytes exactly.
- Both VAE contexts compile successfully with the host QNN HTP backend. Their
  compiled metadata preserves the float32 planar runtime interfaces above.
- A saved full-resolution Pony decoder fixture is finite in FP32 and FP16;
  FP16 relative RMSE versus FP32 is 0.0832%. This is a host arithmetic check,
  not a QNN device inference comparison.
- **Phone-built VAE against Mr.J's downloaded decoder** (the one 1.0.12 and
  earlier copied into every SDXL export). x86 HTP simulator, five WAI portrait
  latents: the template decoder scores 50.8 to 56.4 dB against a GPU fp32
  decode with no pixel off by more than 0.1 (its error is a uniform offset);
  Mr.J's scores 40.9 to 42.2 dB with 79 to 381 such pixels, in grey dots at
  nostrils, pupils and eye corners (`notes/2026-12-01-gpu-quality.md` B2).
  Phone, S25 Ultra, Nightmare Mobile 1.6.359, six portraits from
  WAI-REALISM-Illustrious v1.0, same UNet, seeds and latent, only the decoder
  swapped: Mr.J's decoder shows 2 to 16 lifted dark blobs of 4 px or more per
  image, the phone-built one none; the two agree to 38.1 to 42.8 dB elsewhere
  (`notes/2026-12-01-phone-tests.md` §2). Mr.J's context is a quantized graph
  (about one byte per weight, `Quantize` kernels), not an FP16 one; its fixed
  activation ranges clip the outlier activations of the darkest pixels
  (inferred from the simulator's activation ranking). Decode time on the phone:
  phone-built 1.6 to 2.5 s, Mr.J's 1.2 to 1.3 s per 1024 px image. The
  phone-built encoder has not yet been exercised by a render.
- QAIRT 2.28 cannot build this FP16 decoder (x86 compiler stops at the first
  mid-block GroupNorm, `q::InstanceNorm_sf.fp16.tcm`, for v69 to v79), so the
  "2.28 decoder" testers used to clear the dots was a different artifact, not
  identified.
- Kotlin compilation and full app lint pass with no lint issues.
- Debug APK assembly passes. Its component assets and native converter binaries
  match the local inputs byte for byte; native load segments use 16 KB alignment.
- The user reports excellent quality after full app conversion of `waiIllustriousSDXL_v170`. The supplied screenshot shows 1024 × 1024, 30 steps, CFG 7, seed 418928922 and 45.8 seconds on NPU. This validates conversion and text-to-image for this checkpoint; it does not isolate CLIP versus VAE effects or establish compatibility with every derivative.
  No conversion-duration or peak-memory measurement was supplied for this run.
