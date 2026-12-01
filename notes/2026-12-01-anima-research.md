# Anima on the NPU through QNN: research (1 December 2026)

Desk research only: no phone, no Vast. Public repositories were cloned (shallow) into
`npuforge-work/anima-research/` beside the repository and read statically; nothing from them was run.
Local Dream's public Anima QNN pack was inspected by HTTP range reads of its zip (file list,
`config.json`, the first 8 MB of `unet_part1.bin`), not downloaded in full.

Labels used below:

- **[checked]** read here in source code, configs or file listings.
- **[measured, source]** a number the named project or tester reports from its own run. Not reproduced here.
- **[claimed]** a statement without a measurement behind it, or from the tester's manual.
- **[inferred]** my arithmetic or reasoning; needs a measurement.

## 1. What Anima is

| Item | Value | Label |
|---|---|---|
| Authors | CircleStone Labs with Comfy Org, released on HF as `circlestone-labs/Anima` | [checked] |
| Base | Derivative of NVIDIA Cosmos-Predict2-2B-Text2Image | [checked] model card |
| DiT | diffusers `CosmosTransformer3DModel`: 28 blocks, 16 heads x 128 = hidden 2048, MLP ratio 4 (8192, GELU), adaLN-LoRA dim 256, patch (1,2,2), 16 latent channels plus a concatenated padding-mask channel (68 features per token), cross-attention to 512 x 1024 text tokens, 3D RoPE with NTK scale (1,4,4) | [checked] `Anima-Base-v1.0-Diffusers/transformer/config.json` |
| Block structure | per block: self-attention with per-head RMSNorm on q/k and RoPE, cross-attention, GELU MLP, 3 adaLN modulations | [checked] HexAnima PITFALLS and `megarun.cpp` constants (D=2048, ctx 1024 x 512, adaLN-LoRA 6144) |
| Text encoder | Qwen3-0.6B base (28 layers, hidden 1024, head_dim 128, FFN 3072), file `qwen_3_06b_base.safetensors` 1.19 GB | [checked] |
| LLM adapter | `AnimaTextConditioner`: 6 layers, dim 1024, 16 heads; learned T5-vocabulary (32128) query tokens cross-attend to the Qwen3 hidden states; output 512 x 1024 is the DiT context. Its weights live in the DiT checkpoint (`llm_adapter.*`), so fine-tunes carry their own copy | [checked] diffusers docs, Fancy-Ai detects checkpoints by `llm_adapter` |
| VAE | Qwen-Image VAE (`AutoencoderKLQwenImage`, Wan 2.1 family, causal 3D convs, base_dim 96, z_dim 16, 8x spatial), 254 MB; per-channel latent mean/std normalisation | [checked] |
| Scheduler | Flow matching Euler, shift 3.0 | [checked] |
| Variants in the official repo | `anima-preview`, `preview2`, `preview3-base`, `base-v1.0`, `aesthetic-v1.0/1.0b/1.1`, `turbo-v1.0/1.1`, all 4.18 GB BF16 (about 2.09B parameters) | [checked] HF file list |
| Turbo | distilled, CFG 1, 8 to 12 steps per the model card; community Turbo LoRAs run 4 steps | [claimed] model card, HexAnima README |
| 2.9B | Community `Anima-2.9B-preview-v1` (Gazingstars123): 28 blocks expanded to 40 by duplicating neighbours; not a CircleStone release. HexAnima measured that 12 of the 28 blocks are doubled (table `FROM2B` in `lora_fold.h`) | [checked] HexAnima source; [claimed] HF/ComfyUI wiki |
| Recommended size and steps | 512^2 to 1536^2; base/aesthetic 30 to 50 steps CFG 4 to 5 | [claimed] model card |
| Licence | CircleStone Labs Non-Commercial License, plus the NVIDIA Open Model License as a Cosmos derivative; outputs may be used commercially. The 2.9B fine-tune declares the same NC licence. Qwen3-0.6B and the Qwen-Image VAE are Apache-2.0 | [checked] model card |

Parameter count per block [inferred from the config]: self-attention 4 x 2048^2 = 16.8M, cross-attention
2 x 2048^2 + 2 x 1024 x 2048 = 12.6M, MLP 2 x 2048 x 8192 = 33.6M, adaLN-LoRA 3 x (2048 x 256 + 256 x 6144) = 6.3M:
about 69M per block, 1.94B for 28 blocks, 2.77B for 40. W8 weights are about 1.94 GB (2B) and 2.77 GB (2.9B);
FP16 about 3.9 GB and 5.5 GB.

Token counts (16 px per token: 8x VAE, 2x2 patch) and DiT FLOPs per call for the 2B model, without CFG
[inferred: linear 2 x 1.94e9 x T, self-attention 28 x 4 x T^2 x 2048, cross-attention 28 x 4 x T x 512 x 2048]:

| Size | Tokens T | Linear | Self-attention | Total per call |
|---|---|---|---|---|
| 512 x 512 | 1024 | 4.0 TFLOP | 0.24 | 4.3 TFLOP |
| 512 x 768 | 1536 | 6.0 | 0.54 | 6.7 |
| 832 x 1216 | 3952 | 15.3 | 3.6 | 19.4 |
| 1024 x 1024 | 4096 | 15.9 | 3.8 | 20.2 |
| 1536 x 1536 | 9216 | 35.8 | 19.5 | 56 |
| 2048 x 2048 | 16384 | 63.6 | 61.6 | 127 |

At 1024^2 attention is 20% of the work; at 2048^2 it is half.

## 2. Who runs Anima on a phone NPU now

### HexAnima (ayanoby), and the V73 fork (GrimmDev-Glitch)

- **Source:** public, MIT for the HexAnima code (`LICENSE`), Qualcomm runtime and SDK files under their own
  licences (`THIRD_PARTY.md`). Building the DSP kernels needs the Hexagon SDK. Upstream HEAD `12b51a7`
  (18 Nov 2026), fork HEAD `8412f38`. [checked]
- **Targets:** upstream is Snapdragon 8 Gen 1 / 8+ Gen 1 (V69). The fork ports the kernels to V73 (8 Gen 2).
  8 Elite (V79) support was withdrawn in 1.2.2: "the NPU matrix unit is sometimes silently unavailable after
  an interrupted run (garbage pictures) and large sizes come out as noise"; 1.8.3 still has
  `Compat.V79_ENABLED = false`. [checked] README, release notes
- **How the DiT runs:** custom Hexagon HMX "mega-kernels" (`hexagon/mega/`: `gemm2.c`, `blk.c`, `hmxacc.S`)
  loaded as an unsigned FastRPC skel (`libmega_skel`), no QNN. Weights are fp16 in a 32x32 tile layout, or
  q8 with per-column fp16 scales (2.9B models and LoRA-folded blocks), dequantised in the kernel; activations
  fp16/fp32. Blocks are split over DSP worker processes because one DSP process maps only about 13 weight
  buffers of 126 MB: 28 blocks as {10,10,8}, 40 blocks as {10,10,10,10}; a low-RAM mode streams blocks from
  flash through two buffers. Large pictures run attention in windows of 4096 tokens with keys streamed
  through VTCM. [checked] `megarun.cpp`, `animad.cpp`, PITFALLS
- **Text encoder and VAE:** QNN context binaries built with QAIRT 2.28 (`export/build_te.sh`,
  `tools/build_ctx.sh`): Qwen3 in FP16, 4 slices for 512 tokens, about 224 MB each; the VAE is **not** the
  Qwen-Image VAE but TAEHV (`taew2_1`, a tiny Wan 2.1 decoder) reduced to 2D, FP16, a fixed 512x768 graph that
  larger pictures are tiled through (17 MB context, 0.1 s). The README still says the text encoder runs on the
  CPU; the code runs it on the NPU when its contexts are installed and falls back to the CPU when a LoRA has
  text-encoder weights. The APK also carries QAIRT 2.51.200 stubs/skels for V73/75/79/81 (issue #13). [checked]
- **On-phone conversion of any Anima checkpoint:** about 20 s for 28 blocks, because there is no compiler step:
  the conversion is a re-layout into the kernel's tile format. LoRA folding (kohya, PEFT, LoKr, LoHa) takes
  12 to 13 s. [claimed] release notes 1.5.4, README
- **Numbers:**

| Claim | Label |
|---|---|
| V69, 512x768, 4 steps: about 7 s (2B), 12 s (2.9B), Xiaomi 12T Pro | [measured, HexAnima README] |
| V69, 2B: 1536^2 in 99 s (22 s/step); 2560x2048 in 5.5 min (80 s/step); 2.9B 1536^2 in 2.2 min | [measured, release notes] |
| V69 per block at 16384 / 32768 / 65536 tokens: 2.35 / 7.1 / 24 s | [measured, release notes] |
| V73 (Poco F6 Pro, 8 Gen 2): 2B turbo about 7 s, 2.9B turbo 10 to 12 s, 20-step base 85 to 100 s (512x768) | [measured, fork README] |
| V73: Anima turbo 1536^2 in about 50 s | [measured, fork release 1.9.4-v73] |
| V75 (vivo, SM8650, 16 GB) with the V73 kernels: 2.9B, 512x768, 4 steps, **7.4 s** after load; the 6th DSP session fails ("Too many users"), so 40 blocks run as 3 workers (14,14,12) | [measured, HexAnima issue #7] |

  The tester's manual says 7.4 s on 8 Gen 3 and 10 to 12 s on 8 Gen 2; that matches issue #7 and the fork
  README, but for the **2.9B** model. The manual's other claims (40 blocks over 3 to 4 workers, TE and VAE as
  QNN 2.28 contexts, V69 kernels giving wrong fp16 HMX results on V73 because "V73 stores through the
  conversion unit") are all in the sources above. [checked]
- **Their QNN history is directly relevant to npuforge.** Before the HMX kernels, HexAnima ran the 28 DiT
  blocks as QNN W8A16 contexts (QAIRT 2.28, one context per block, or 7 contexts of 4 blocks, 12% faster):
  [measured, PITFALLS, V69, 512x768 = 1536 tokens]
  - 89 ms per block through a persistent runner with burst power (2.5 s per step for 28 blocks).
  - About 330 MB per block context including activation scratch; one DSP session held about 10 single-block
    contexts (error 0x138d at the 11th) or 4 of the 4-block ones, so 3 processes were needed.
  - W8A16 block error on the output delta: 3.6% relative, cos 0.9994 (real weights, block 0); 6.5 to 8.3% on
    block 13 with synthetic data. FP16 compiled and ran on V69, "about 1.8x slower for matmul layers and 20x
    more accurate".
  - Per-block export, quantize and compile on the PC: about 40 s.
  - The HMX kernels then gave about 60 to 70 ms per block against QNN's 89 ms: their own estimate was
    "~25-30% end-to-end, NOT 2x". The kernels later also removed the QNN compile from per-checkpoint
    conversion.

### Local Dream (xororz): QNN Anima packs, the closest analogue to npuforge

- Local Dream 2.8.0 (29 June 2026) added Anima on QNN for 8 Gen 3 and newer, Turbo only (base merged with the
  Turbo LoRA), 1024x1024 fixed canvas cropped to the chosen aspect, like its SDXL. [checked] release notes,
  `PipelineAnima.hpp`, `RequestParser.hpp`
- Packs are on HF `xororz/anima-qnn`: nine checkpoints, each a 4.28 to 4.85 GB zip built with QNN 2.28 for
  8gen3. Contents [checked, zip listing]: `clip.bin` 1.17 GB (Qwen3-0.6B **plus the LLM adapter** in one graph:
  input embeddings [1,512,1024] + T5 ids/masks to context [1,512,1024]), `unet_part1.bin` 2.08 GB and
  `unet_part2.bin` 2.08 GB (the DiT split in two contexts; part 1 returns hidden state and the timestep
  embedding, part 2 recomputes adaLN and RoPE), `vae_decoder.bin` 48 MB, `vae_encoder.bin` 34 MB,
  `token_emb.bin` 311 MB (the Qwen3 embedding table), tokenizers, an `ANIMA` marker and `config.json` (Euler,
  10 steps, CFG 1). The context header reads `v2.28.0.241029232508`; graph inputs `sample`, `timestamp`,
  `encoder_hidden_states`. [checked]
- **The official packs are FP16 graphs, not W8A16.** The first 8 MB of `unet_part1.bin` carry the compiler
  record `v2.28.0.241029232508`, `soc_type=SM8650`, `min_arch=75`, `vtcm_size=8388608`, `O=3`, and only fp16
  kernels (`ConvLayer.fp16`, `rmsnorm_fp16`, `Cast_fp32_to_fp16`, `pack_fp16_pkweights_dynamic`, fp16
  layernorm, no quantized ops). 4.16 GB for about 1.94B DiT parameters is 2.1 bytes per parameter, which
  agrees. So: QAIRT 2.28, compiled for v75, FP16 weights and activations, no calibration. [checked] This is
  why the packs run on "8 Gen 3 and newer" (a v75 context, run on v75+) and not on 8 Gen 2.
- I/O contract [checked, Local Dream source and the moyu scripts below]: `clip` = `input_embedding[1,512,1024]`,
  `t5_ids[1,512]` int32, `t5_mask`, `qwen_mask` to `context[1,512,1024]`; `unet_part1` = `sample[1,16,128,128]`,
  `timestamp[1]`, `encoder_hidden_states[1,512,1024]` to `hidden[1,4096,2048]`, `emb[1,1,6144]` (blocks 0 to
  13); `unet_part2` = `hidden`, `emb`, `timestamp`, `context` to `output[1,16,128,128]` (blocks 14 to 27);
  `vae_decoder` `[1,16,128,128]` to `[1,3,1024,1024]`; `vae_encoder` to `mean`, `std`. Sampler: flow Euler,
  sigma = 3t / (1 + 2t), timestep = sigma, 10 steps, CFG 1, additive mask -1e4 (not -inf, avoids HTP NaN).
- Low-RAM options: load each stage on demand, and "DiT sequential loading" (never both halves resident) for
  12 GB phones; all contexts share one spill-fill buffer. [checked] strings and `PipelineAnima.hpp`
- Speed: no number in Local Dream's notes. Nightmare 1.4.96 (16 Sep 2026), which ran these packs, says
  "roughly 80 s a picture on an 8 Elite", 4.3 GB per checkpoint, 8 Gen 3 or newer. With 10 default steps that
  is at most about 8 s per step at 1024^2 including TE and VAE, so at least 2.5 effective TFLOPS. [measured,
  Nightmare release note; the per-step figure is inferred]
- Licence: Local Dream is non-commercial ("Other" on GitHub; CC BY-NC per this repo's CLAUDE.md). The packs
  hold converted Anima weights (NC).

### ggml Hexagon engines (not QNN)

- **happyyzy/stable-diffusion.cpp** (MIT): stable-diffusion.cpp plus ggml's Hexagon backend (`libggml-htp-vNN.so`
  DSP libraries), the DiT engine of Local Dream 3.0 alphas and of Nightmare. FP8, Q4_0/Q8_0 and ConvRot
  W4A8/W8A8 on HMX. Its README numbers on 8 Elite (v79), all on HTP: Z-Image Turbo 1024^2 8.24 s/it, 2048^2
  60.2 s/it; FLUX.2 Klein 4B 2048^2 42.5 s/it. [measured, happyyzy README] Local Dream 3.0.0-alpha.8 brought
  its seven DiT models to 8 Gen 2 / 8 Gen 3 with a W4A8 ConvRot kernel; alpha.6 added v85 (8 Elite Gen 6)
  NPU libraries. [checked] release notes. No Anima numbers in either.
- **Nightmare Mobile** (public README): Anima on the CPU on 8 Gen 1 / 8+ Gen 1 ("on testers' phones the NPU
  never finished a DiT step there"; the features page says about 15 to 20 min for 512^2 on 888-class phones);
  Anima Turbo on the DiT engine (sd.cpp + ggml Hexagon) on 8 Gen 2 / 8s Gen 3 and newer; 16-bit Anima files
  become Q8_0 on import. So "Nightmare runs Anima on CPU only" holds for 8 Gen 1-class chips, not newer ones.
  [checked] README, features page
- **Fancy-Ai** (Apache-2.0) runs Anima from safetensors/GGUF through its DiT engine (`DitEngine`,
  `DIT_MODEL_ANIMA = 7`) on Mr-J-369's ggml fork with the Hexagon backend (`GGML_HEXAGON_ARCH`, v73 to v85;
  HMX off on SM8635/SM8735). So it does use the NPU, through ggml, not QNN. [checked] `SdRuntime.kt`

### AnimaForge: an npuforge fork that already does this (lead from Telegram)

Telegram claims (relayed, unverified): AnimaForge is a closed-source fork of npuforge by the TurnipDream
developer; it converts any Anima checkpoint on the phone to an FP16 QNN model, using an official
`xororz/anima-qnn` package as the base and swapping the weights; it uses QAIRT 2.51.200.26102109, so its
contexts need the 2.51 runtime while Nightmare is on 2.50. Tester timings, 1024x1024: 4 steps about 22 s
with AnimaForge models against 28 s with Nightmare's DiT backend; 10 steps 37 s on 8 Elite Gen 5 and 56 s on
8 Gen 3; 6 steps about 21 s on 8 Elite Gen 5. Testers also say "pure QNN inference is faster than DiT
inference, though it uses more memory". [claimed]

What the published example packs show [checked, HTTP range reads of a tester's two public AnimaForge pack repos (3 zips and
1 zip), each 5.86 GB stored]:

- Same layout as Local Dream's pack (`ANIMA`, `clip.bin`, `unet_part1.bin`, `unet_part2.bin`,
  `vae_decoder.bin`, `vae_encoder.bin`, `token_emb.bin`, both tokenizers, the same `config.json`) **plus
  npuforge's schema-2 `swap_features.json`**: `{"schema":2,"producer":"npuforge 1.0.13-turnip"}` (anima8gen3)
  and `"AnimaForge 1.0.15-turnip"` (animaF16), `"template":"anima_unet"`, `"family":"anima"`,
  `"text_tokens":512`, `"size":1024`, `"soc":"SM8650"`. So the converter is npuforge's code, and the packs
  were made on an 8 Gen 3 phone.
- `clip.bin` (1,167,993,200 B), `vae_decoder.bin` (48,455,768 B), `vae_encoder.bin`, `token_emb.bin` and the
  tokenizers have exactly the official sizes: the shared components are taken from the official pack.
  Inferred consequence: the fine-tune's own `llm_adapter` weights (inside `clip.bin`) are not used, only the
  base model's.
- `unet_part1.bin` 2,155,684,488 B and `unet_part2.bin` 2,125,837,480 B (official: 2,077,514,432 and
  2,080,605,344). Their compiler record: **`v2.50.0.260828221209`** (QAIRT 2.50.0.260828, npuforge's version),
  `soc_type=SM8650`, `arch=75`, `min_arch=75`, `O=3`, `source_destructive_ops=false` (npuforge's SDXL
  finalize setting), `memory_alloc_limit=3584`, fp16 kernels only. So these were compiled **on the phone**
  with QAIRT 2.50 at FP16, from a two-part template with the official I/O contract.
- These packs therefore load on a QAIRT 2.50 runtime on v75 and newer. [inferred from the header]

What the AnimaForge 1.0.22 APK contains [checked, `AnimaForge-1.0.22-turnip-v85.apk`, 185,884,527 B, static
listing and strings only; versionName `1.0.22-turnip-v85`]:

- npuforge's native libraries under the same names: `libtplconv.so`, `libcomponentconv.so`,
  `libcompiler_heap.so`, `libqnncontextgen.so` (built against QAIRT 2.32 headers), plus the on-phone
  compiler `libQnnHtpPrepare.so` (88 MB) and runtime `libQnnHtp.so`, `libQnnHtpV85.so`, `V85Skel/Stub`, all
  **AISW 2.48.5** (`v2.48.5.260901221701`): this is a v85-only build (8 Elite Gen 6), and its QAIRT is
  neither the 2.51.200 of the Telegram claim nor 2.50. Other AnimaForge builds (the 1.0.13/1.0.15 that made
  the SM8650 packs) used 2.50.0.260828. So the QAIRT version follows the target arch per APK. [checked]
- Templates, npuforge's format exactly (`libqnn_model.so` pack-loading model library, `recipe.bin` TPLRCP1,
  `tpl_trim.pack`, `requirements.json`, `sources.txt`, `htp_config.json` with npuforge's
  `finalize_config` source-destructive settings, `vtcm_mb 0`, `O 3`, no device entry so the phone's own arch
  is used):
  - `components_anima/unet_part1`, `unet_part2`: 1024^2, 284 checkpoint tensors each
    (`model.diffusion_model.blocks.N.*`, accepting F16, F32 or BF16).
  - `components_anima512/unet_part1`, `unet_part2`: 512^2 (64x64 latent, 1024 tokens), same checkpoint
    contract, exported as `unet_part1_512.bin` / `unet_part2_512.bin` in the same zip; "the generating app
    picks the pair by canvas size". Its README: rebuilt 2026-11-14 from an `anima-turbo-v1.0-fp16` export
    (`tools/anima_export_unet_only.py --resolution 512 --weights-dtype fp32`), `tools/fix_anima_rank5.py`
    (rank-5 wraps; the first 512 pair failed HTP validation on a 5D LayerNorm without it), QAIRT 2.50
    `qnn-onnx-converter` with `float_bitwidth 16` and `preserve_io`, `tpl_patch`, and
    `anima_unet_template.py` with **`--residual-scale 32`**; docs referenced as `docs/ANIMA-UNET.md`.
  - `components_anima_swap/unet_part1a/1b/2a/2b`: an **Anima Swap** template in four parts with LoRA as graph
    inputs (`lora_targets.json`: rank 32, 224 slots per part, targets self/cross-attention q/k/v/out, MLP
    layer1/2 and the adaLN modulation linears; `output_proj` targets carry `mul 0.03125`, the 1/32 residual
    scale), like npuforge's SDXL Swap.
  - A bundled `assets/anima/anima-turbo-lora-v0.2.safetensors` (149 MB) for Turbo baking.
- So the template is not derived from the official context binary: it is an ONNX export of the DiT in the
  official two-part contract, made with npuforge's template tools (the README says "produced by
  tools/anima_unet_template.py on a cloud GPU, QAIRT 2.50.0.260828"); the official pack supplies only the
  shared clip/VAE/tokenizer files. FP16 needed a 1/32 residual-stream scale, presumably against fp16
  overflow in the residual. [checked strings; the overflow reason is inferred]

Speed reading of the tester numbers [inferred]: on 8 Elite Gen 5, 10 steps 37 s and 6 steps 21 s give about
4 s per step at 1024^2 and about 13 s of fixed cost (TE, VAE, loading). 20 TFLOP per step in 4 s is about
5 TFLOPS at FP16, in line with the best figures above. 8 Gen 3: 56 s for 10 steps.

### moyu_convertanima_qnn (PC-side scripts, from Telegram)

A Chinese PC toolchain (Oct 11, `moyu_convertanima_qnn-main.zip`, read statically) that reproduces Local
Dream's Anima pack from any checkpoint: ONNX export (`anima/model.py` with checkpoint-key aliases), real-
trajectory calibration on a GPU, `qairt-quantizer` W8A16 per-channel without `--preserve_io_datatype`, and
`qnn-context-binary-generator`, with QAIRT 2.32. Notes worth keeping [claimed, its README]:
- QAIRT 2.32's DLC reader stores zip entry sizes as int32: a `model.params.bin` over 2 GB fails silently, so
  the fp32 DiT DLC had to be cut into **4 parts** (blocks 7/14/21), 1.94 GB each; fp16 weights could not be
  quantized (`Tensor must be of type float to be quantizable`).
- rank-5 tensors in the DiT must be reshaped to rank 3 around the GELU chain and LayerNorm (HTP rejects rank
  5); constants need explicit INT16 encodings for the quantizer; RoPE must be static; Cast nodes on the data
  path break the converter.
- 2.32 on Windows rejects v75, so it compiles for `dsp_arch v73` (soc 57 is not in its enum).
- Stage 4 takes about 3 h 45 min to 3 h 55 min **per DiT part** on Windows (VTCM allocation alone about
  136 min), 16 to 18 h for all 7 graphs; quantization about 17 min per calibration sample on CPU, so it uses
  only 4 samples.
No quality or speed measurement of its W8A16 output is given.

### MediaTek (context only)

"玑绘 (Jihui)" runs Anima 2B (28 blocks) on the Dimensity 9400 NPU with on-device conversion:
https://modelscope.cn/models/ledi123456789/anima-npu-dimensity9400 . [claimed, Telegram] Out of scope.

### TurnipDream

Nothing public found: no GitHub repository or fork of Local Dream by that name, nothing on HF, Reddit or the
web under "TurnipDream" or "Turnip Dream". [checked, searches] Per Telegram it is by the same developer as
AnimaForge (an npuforge fork), and the `-turnip` suffix appears in AnimaForge's producer strings. What the
file names suggest [inferred]:
`libggml-htp-v79/v81/v85.so` is the DSP side of ggml's Hexagon backend, the same family as happyyzy's
sd.cpp in Local Dream 3.x (which added v85 libraries in 3.0.0-alpha.6); version 3.1.36 fits the Local
Dream 3.x numbering; "turnip" is the name of Mesa's open Adreno Vulkan driver, so the `_turnip` build may
bundle it for the GPU path. QAIRT 2.51.200 QNN libraries are also what HexAnima's APK and Nightmare ship as
runtime. Static inspection of the APK (manifest, `lib/`, strings) is needed to say more; it was not
available here.

### "Anima 2048x2048 in about 21 s"

[inferred] One 2B call at 2048^2 is about 127 TFLOP. Four steps at CFG 1 in 21 s would need about 24 TFLOPS
sustained, eight steps about 48. The best public phone DiT throughputs found are around 5 TFLOPS: HexAnima
V73 1536^2 turbo in about 50 s (about 225 TFLOP if 4 steps), HexAnima V69 2560x2048 at 80 s/step (about
2.2 TFLOPS), happyyzy Z-Image 2048^2 at 60 s/it on v79 (about 5 TFLOPS by my estimate of Z-Image's size).
So 21 s for a straight 2048^2 generation is 4 to 5x past anything measured publicly. It would fit:
a hires pipeline (most steps at 1024^2 or below, then one or two steps at 2048^2, or an NPU upscaler; HexAnima
has an optional "low-res first steps" mode), a 1 to 2 step distillation, a newer chip (8 Elite Gen 5/Gen 6
with int8 HMX and W4A8/W8A8 weights), or a time that excludes stages. Ask for the chip, steps and whether
the 2048 pass is native. The Telegram timings ("6 steps about 21 s on 8 Elite Gen 5" at **1024x1024** with
AnimaForge) suggest the "2048x2048 in 21 s" story is a garbled version of that 1024^2 figure. [inferred]

## 3. Feasibility of the npuforge approach

**Short answer, after the Telegram leads: yes, and it has already been done with npuforge's own code.**
AnimaForge's packs are an on-phone QAIRT 2.50 FP16 compile of a two-part Anima DiT template with the official
Local Dream I/O contract, weights from the user's checkpoint, shared CLIP/VAE contexts from the official
pack, and an npuforge schema-2 manifest. [checked, section 2] What follows is the detail for doing it in
npuforge proper, and where W8A16 could improve on it.

The idea: a QNN template of the Anima DiT built once on a host, each user checkpoint's weights packed on the
phone, compiled on the phone for its own arch, as npuforge does for SDXL.

**Size against HTP limits.** The 2B DiT at W8 is about 1.94 GB, smaller than the SDXL UNet pack (2.58 GB)
that npuforge already compiles and runs in one context. The S25 (v79) refused a 2.807 GB SDXL Swap context
with a 394 MB spill-fill ("context size estimate 4022411264", err 1002) and accepted 2.716 GB with 107 MB
(SDXL-SWAP-TEMPLATE.md). [measured, npuforge] So 2B W8 fits one context if the attention spill stays well
under about 1 GB [inferred]; 2.9B (2.77 GB W8) needs two contexts, and FP16 weights need at least two (Local
Dream's 2 x 2.08 GB). On V69/V75 the per-process mapping and session limits are lower (HexAnima: about 10 small
contexts per session on V69; the 6th concurrent session fails on SM8650). Splitting into N block groups is
easy for a DiT: the cut carries only the hidden state (T x 2048) and the conditioning vectors.

**A block-group template is a better fit than one monolithic graph** [inferred]. All 28 (or 40) blocks have
identical shapes, so one block-group graph (for example 4 or 7 blocks) compiled several times with different
packs covers both 2B and 2.9B, keeps each compile small (about 0.3 to 0.5 GB of weights) and makes the
per-process limits manageable. HexAnima measured 4-block groups 12% faster than single blocks on V69.

**Attention at large token counts.** At 1024^2 (4096 tokens) one self-attention score tensor is 16 x 4096^2
fp16 = 512 MB; at 1536^2 2.7 GB; at 2048^2 8.6 GB. [inferred] QNN materialises MatMul-Softmax-MatMul unless it
fuses it; 1024^2 should go through spill-fill (Local Dream does this size), 1536^2 needs query-chunked
attention written into the ONNX (several smaller MatMul/Softmax per head group), and 2048^2 is not realistic
in a static QNN graph on a phone. HexAnima needed custom windowed attention for its large sizes.

**Static shapes.** Every size is its own graph. Options:
1. A fixed 1024^2 canvas cropped to the aspect (Local Dream's Anima, npuforge's SDXL). The user dropped
   native resolutions for SDXL Swap because each size is a separate multi-GB context (SDXL-SWAP-TEMPLATE.md).
2. Several sizes as graphs in one context with HTP weight sharing (`QNN_HTP_CONTEXT_CONFIG_OPTION_WEIGHT_SHARING_ENABLED`,
   in QnnHtpContext.h since about 2.16; Genie uses it for LLM graphs of different sequence lengths). [checked
   header and version history] Whether it works with a pack-loading template library and an on-phone compile,
   and on which arches, is untested.
3. A small list of block-group graphs per size (for example 512x768 / 768x512 / 1024^2 / 832x1216 /
   1216x832), each a separate compile: compile time multiplies, weights are stored per size unless (2) works.

**Weight format: W8A16 template or a direct graph.** npuforge's FP16-graph A/B (notes/2026-12-01-fp16-graph-ab.md)
measured on SD1.5 that the fixed A16 activation encodings cost under 0.6 dB and that the error is the weight
format; Fancy-Ai's direct graph (int8 per-channel weights on linears, FP16 activations, no calibration) was
6.6 to 8.6 dB more accurate, at +61% context size and probably slower. For a DiT almost every weight is a
linear, so the direct-graph rule gives an all-int8-weight graph (about 2 GB, no FP16 3x3 convs to pay for)
that needs **no calibration and no template**: fine-tunes with shifted activation ranges cannot break fixed
encodings. [inferred] Its open questions are speed (FP16 activations against A16) and whether HTP accepts
int8 weights on every Anima linear. The W8A16 template stays the fallback if the direct graph is too slow.
Activation ranges in a DiT vary strongly with timestep through adaLN, so a calibrated A16 template needs
calibration rows across timesteps and sizes, and a transfer check on several fine-tunes. [inferred]

**Compile memory on a 12 GB phone.** SDXL UNet native compile on the S25: about 437 s total at O=3, with the
storage-backed compiler heap; SDXL Swap 52 min with a 15.1 GB storage-backed peak; SD1.5 UNet peak about
4.8 GB. Under box64 (older-chip builds) the SDXL Swap UNet ran out of a 12 GB phone; the SD1.5 v73 UNet
compiled at 4.13 GB. [measured, npuforge LIMITS/SDXL docs] A 2 GB DiT in one graph is SDXL-class; block
groups of 0.3 to 0.5 GB should compile at SD1.5-class memory, and so should also work through box64 for
older-chip builds. [inferred]

**Text encoder.** Qwen3-0.6B is the same for every checkpoint (the official one), so it compiles once per phone
and is cached, like the SDXL VAE. Qwen3 has massive residual activations (about 7000) that overflow fp16 when
squared; HexAnima's fix is a 1/64 pre-scale inside RMSNorm written so the converter still fuses it. [measured,
HexAnima: FP16 28 layers 70 ms on V69] The LLM adapter belongs to the checkpoint: a small per-checkpoint graph
(about 0.1B parameters), or the CPU (it runs once per prompt). The token embedding table (311 MB fp16) stays
on the CPU side. A CPU text encoder is acceptable for a first version (sd.cpp: 3.5 s warm on V69's phone).

**VAE.** Shared across checkpoints, so compile-once-and-cache. Choices: the real Qwen-Image VAE decoder made
2D for one frame, FP16, a fixed tile (for example a 64x64 latent tile, 512^2 pixels) with overlap; or TAEHV
(`taew2_1`, MIT, tiny, HexAnima's choice). Whether the Wan/Qwen-Image decoder overflows in HTP FP16 the way the
stock SDXL VAE does is unknown and is the first VAE test. Chips without fp16 (SM8735) need an integer VAE, as
for SD1.5.

**Speed expectation.** From HexAnima's QNN W8A16 figure (2.7 effective TFLOPS on V69), a QNN Anima would take
about 2 to 3 s per step at 512x768 on V69 and V73 [inferred]. At 1024^2 the testers report FP16 QNN (AnimaForge
packs) at 4 steps in about 22 s against 28 s for Nightmare's ggml DiT backend, about 4 s per step on 8 Elite
Gen 5 and about 5 s on 8 Gen 3 [claimed]. So FP16 QNN is already somewhat faster than the ggml path on v75+,
at the cost of about 4.2 GB of DiT contexts and more RAM.

**FP16 or W8A16.** [inferred, to measure]
- FP16 (the official and AnimaForge choice): no calibration, so every fine-tune converts safely; about
  4.2 GB of contexts per checkpoint in two parts, each close to SDXL-size (2.1 GB); needs fp16 HTP (v69+
  except SM8735-class chips). Proven on v75 phones with QAIRT 2.28 (official) and 2.50 (AnimaForge).
- W8A16: half the weights (about 1 GB per part, one context could hold all 28 blocks), and the DiT is all
  matmuls, so W8 should be faster where the step is weight-bandwidth bound. Costs: calibration from base
  Anima trajectories, a transfer risk across fine-tunes (adaLN makes activation ranges timestep-dependent),
  and a 2 GB DLC limit on the host (QAIRT 2.32, per moyu; check 2.50). HexAnima measured 3.6 to 8% per-block
  error at W8A16 on V69.
- Middle option, the Fancy-Ai rule: int8 per-channel weights with FP16 activations, no calibration. Half the
  size of FP16, no transfer risk; speed unknown.

**Licence.** Converting the user's own file on the phone distributes no Anima weights. A host-built template
must not bake Anima weights into the shipped library (npuforge templates take weights from the pack; check
that constant-folded tensors such as RoPE tables are the only constants). Calibration encodings from the base
model are derived data; check against the CircleStone NC licence and the NVIDIA Open Model License before
hosting.

## 4. Plan

The target is what AnimaForge shows works, done inside npuforge and improved where it is cheap: an Anima DiT
template with Local Dream's I/O contract (so Nightmare's existing Anima QNN pipeline loads the result),
weights from the user's checkpoint, compiled on the phone for its own arch with QAIRT 2.50.

**QAIRT version.** 2.50.0.260828 is enough: AnimaForge's published packs were compiled with it and are
loaded by a 2.50 runtime; the official packs are 2.28 and run on newer runtimes. Contexts from 2.51 would
need Nightmare to move to a 2.51 runtime first. [checked headers; the runtime rule is the usual QNN one: a
context needs a runtime at least as new as its compiler] AnimaForge's v85 build ships QAIRT 2.48.5 libraries
instead; whether 2.50 compiles for v85 on the phone is not checked. Export with the FP16 settings AnimaForge
documents: `float_bitwidth 16`, `preserve_io`, rank-5 wraps, and a 1/32 residual-stream scale.

### Phase 0: no new builds (about 1 day)

1. Done here: the AnimaForge APK's templates are npuforge-format FP16 two-part DiT templates (1024 and 512)
   plus a four-part Anima Swap; see section 2. Asking its developer for `docs/ANIMA-UNET.md` and the
   template tools (they are npuforge derivatives) could save most of Phase 1.
2. On the S25 (v79) and, if possible, an 8 Gen 3: time in Nightmare the official
   `anima_base_v1_turbo_qnn2.28_8gen3` pack, one tester-published AnimaForge pack and Nightmare's ggml Anima Turbo at
   1024^2, same seed and steps: DiT s/step, TE and VAE time, load time, peak RSS. This checks the tester
   numbers and that 2.50 FP16 packs run in Nightmare 2.50.
3. `qnn-context-binary-utility` on the full official and AnimaForge `unet_part1.bin`: tensor shapes, spill-fill
   size, graph names, to copy the exact contract.

### Phase 1: template authoring on Vast (about 3 to 5 days)

A CPU host with 128 GB RAM (the SDXL Swap host compile took 18 GiB per context; moyu reports hours per part
under 2.32 on Windows) and a GPU for reference trajectories.

1. **Export.** The DiT in two parts at 1024^2 with the official contract (`unet_part1`: blocks 0 to 13 plus
   prologue; `unet_part2`: blocks 14 to 27 plus final layer), static RoPE, rank-5 ops reshaped to rank 3,
   finite -1e4 mask. HexAnima's `anima_ref.py` (MIT) and the moyu `anima/model.py` (no licence file: use as a
   reference only) give the details. Check that QAIRT 2.50 still has the 2 GB DLC entry limit.
2. **FP16 template.** Recipe discovery for the Anima names (`net.blocks.N.*`, with the aliases
   `t_embedder.1.linear_1/2`, `x_embedder.proj.1`) into a pack-loading `libqnn_model.so`; npuforge's packs
   are int8 today, so FP16 pack entries are new work. Gate: a pack built by native `tplconv` from Anima
   base equals the Python reference byte for byte; host compile for v79, v75 and v73 gives contexts whose
   size matches AnimaForge's within a few percent; host compile time and peak RSS recorded.
3. **Accuracy.** Simulator against fp32 torch at t = 1.0, 0.7, 0.4, 0.1 (the scoring of the FP16 A/B note),
   for Anima base and two fine-tunes. Arms: FP16; int8 per-channel weights with FP16 activations; W8A16
   calibrated. W8A16 and int8 weights are only worth carrying forward if they keep within a few dB of FP16
   on the fine-tunes.
4. **Text encoder with the checkpoint's adapter.** The `clip` graph (Qwen3-0.6B + LLM adapter) as a second
   template whose adapter weights come from the checkpoint (AnimaForge reuses the base adapter). Qwen3 needs
   the 1/64 RMSNorm pre-scale against fp16 overflow if built in FP16 (HexAnima). The VAE contexts are
   shared and can stay the official ones, or be compiled once per phone like the SDXL VAE.
5. **Optional, later:** a 512x768 / 768x512 graph pair (fewer tokens, about 3x faster per step) as separate
   contexts or with HTP weight sharing; and 2.9B (40 blocks, three parts at FP16).

### Phase 2: app work (about 1 to 2 weeks)

1. Anima family detection in `CheckpointInfo.kt` (keys `net.blocks.*`, `llm_adapter.*`; 28 or 40 blocks),
   BF16/FP16/FP32 reading (BF16 is already read).
2. Conversion: pack two DiT parts (and the clip adapter), compile each on the phone. Each FP16 part is
   SDXL-UNet-sized: expect SDXL-class time and the storage-backed compiler heap (SDXL plain 437 s; SDXL Swap
   52 min with 15 GB of storage heap). Measure on the S25 and a 12 GB 8 Gen 3.
3. LoRA merge for Anima formats (kohya `lora_unet_blocks_N_*`, PEFT, LyCORIS LoKr/LoHa) and Turbo LoRA
   baking, reusing npuforge's merge path.
4. Export the official layout plus `swap_features.json` (`family: anima`), as AnimaForge does. Nightmare
   already reads both.
5. Chips: v75, v79, v81 natively. v73 (8 Gen 2) compiles natively on a v73 phone; the official packs do not
   run there (min_arch 75), so this would be new coverage. Older-chip builds through box64 are unlikely
   (the SDXL-size UNet did not fit a 12 GB phone under box64). v69 and SM8735 are out at FP16 size and
   without fp16 respectively; HexAnima covers V69/V73 already.

### Risks, in order

1. **Phone compile of two 2.1 GB FP16 graphs**: time (tens of minutes) and storage-backed heap; the 3584 MB
   `memory_alloc_limit` and the PD size estimate (about 4 GB failed on the S25) bound each part.
2. **RAM at run time**: about 4.2 GB of DiT contexts plus 1.2 GB clip; Local Dream needs low-RAM modes (and
   sequential DiT halves) on 12 GB phones.
3. **The fine-tune's LLM adapter** is ignored by AnimaForge; if a checkpoint trained it, prompts follow
   worse. Measurable on the host.
4. **Fixed 1024^2 canvas** only; other sizes cost a context each unless weight sharing works.
5. **W8A16 accuracy** across fine-tunes, if pursued.
6. **Licence**: converting the user's own file is fine; a hosted template must carry no Anima weights, and
   reusing Local Dream's official shared contexts inside npuforge exports needs Local Dream's (non-commercial)
   terms checked, or compile our own clip/VAE.

## Sources

- Anima model card and files: https://huggingface.co/circlestone-labs/Anima (README, tree API)
- Diffusers configs: https://huggingface.co/circlestone-labs/Anima-Base-v1.0-Diffusers (transformer,
  text_conditioner, vae, scheduler, text_encoder `config.json`); https://huggingface.co/docs/diffusers/main/api/pipelines/anima
- Anima 2.9B: https://huggingface.co/Gazingstars123/Anima-2.9B, https://comfyui-wiki.com/en/models/anima/anima-2-9b
- HexAnima: https://github.com/ayanoby/hexanima (README, `docs/PITFALLS.md`, `hexagon/mega/megarun.cpp`,
  `hexagon/mega/lora_fold.h`, `phone/animad.cpp`, `export/`, `tools/build_ctx.sh`, releases, issues #7 and #13)
- HexAnima V73 fork: https://github.com/GrimmDev-Glitch/hexanima (README, `docs/MAGE_V73_PORT.md`,
  `docs/upstream-issue-v73-offer.md`, releases)
- Local Dream: https://github.com/xororz/local-dream (release v2.8.0 and v3.0.0 alphas,
  `app/src/main/cpp/src/PipelineAnima.hpp`, `Config.hpp`); packs https://huggingface.co/xororz/anima-qnn
- happyyzy stable-diffusion.cpp: https://github.com/happyyzy/stable-diffusion.cpp (README)
- Nightmare Mobile: https://github.com/AbrahamPaulJ/nightmare-mobile (README, release v1.4.96),
  https://abrahampaulj.github.io/nightmare-mobile/features/
- Fancy-Ai: https://github.com/Mr-J-369/Fancy-Ai (`image/src/main/java/com/mrj/fancyai/sd/SdRuntime.kt`,
  releases); ggml fork https://github.com/Mr-J-369/ggml
- QNN HTP weight sharing: QAIRT 2.49 `include/QNN/HTP/QnnHtpContext.h` and the HTP API version history
  (local SDK copy)
- AnimaForge example packs: two public Hugging Face repos of AnimaForge packs posted by a tester (links kept outside the repo)
  (zip listings, `swap_features.json`, first 8 MB of `unet_part1.bin`)
- moyu_convertanima_qnn-main.zip and the AnimaForge APK: files posted in the user's Telegram group, kept in
  `npuforge-work/anima-research/tg/`
- Jihui (MediaTek): https://modelscope.cn/models/ledi123456789/anima-npu-dimensity9400
- npuforge: docs/SDXL.md, docs/LIMITS.md, docs/SDXL-SWAP-TEMPLATE.md, notes/2026-12-01-fp16-graph-ab.md
