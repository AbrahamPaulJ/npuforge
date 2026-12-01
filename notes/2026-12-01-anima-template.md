# Anima as an npuforge template: export, FP16 packs, accuracy, text encoder (1 December 2026)

Plan step 2 of [2026-12-01-anima-research.md](2026-12-01-anima-research.md). Everything here ran on a
rented Linux x86 host (EPYC 7B12 cgroup with about 122 CPUs, 503 GB RAM, one 48 GB GPU) with QAIRT
2.50.0.260828. No phone was used. Scripts, templates, logs and the proposed tplconv patch are in
`npuforge-work/2026-12-01-anima/` beside the repository; checkpoints, packs and context binaries stayed on
the rented host and were deleted with it.

Labels:

- **[measured]** run here, on the host (simulator, GPU emulation, compiler, file sizes).
- **[inferred]** arithmetic or reasoning from measurements; needs a phone run.
- **[read]** read from source code or from a context binary's metadata.

Checkpoints used: the official base (`circlestone-labs/Anima`, `anima-base-v1.0.safetensors`, keys
`net.*`), AnimaYume v1.5 base (`duongve/AnimaYume`, keys `net.*`) and WAI-ANIMA v1 base
(`Dustoevsky/WAI-ANIMA_v1base1.0`, a ComfyUI save, keys `model.diffusion_model.*`). All three are 685
BF16 tensors, 4.18 GB.

## 1. Result in one paragraph

An Anima DiT exported as Local Dream's two-part graphs (same names, shapes and float32 IO as the official
`unet_part1/2`) works as an npuforge FP16 template. Each part's recipe maps 284/285 checkpoint tensors with
the existing `float16` rule and keeps 2.2 MB of template constants. The Python reference writer, the
converter's own pack and native `tplconv` are byte-identical for base, AnimaYume and WAI. The only
`tplconv` change needed is key-prefix aliasing for ComfyUI saves (patch in the work directory) [measured].
FP16 needs a residual scale: the residual stream peaks at 273k to 308k, and in-graph gate scaling by 1/32
fixes it without touching the weights. Velocity SNR is about 53 dB in torch emulation and 51 to 52 dB on
the HTP simulator (512^2, 3 rows; 37 dB on the last step). Images from emulated fp16 match fp32 visually; int8 weights
lose about 9 dB and drift [measured]. Compiling a 1024 part on the host takes 12 to 15 min at 21 to 23 GB
peak RSS with a 580 MB spill-fill buffer, so the phone needs the storage-backed compiler heap [measured
host, inferred phone]. Fine-tunes do retrain the LLM adapter, and the base adapter changes their images
substantially, so a checkpoint-owned clip template (Qwen3 as template constants plus the checkpoint's
adapter) was built: 44 to 45 dB on the HTP simulator, compiled in 88 s at 7 GB [measured]. Nothing ran on a
phone.

## 2. The official contract (read from Local Dream's pack)

`anima_base_v1_turbo_qnn2.28_8gen3.zip` (v75, soc 57, QAIRT 2.28), metadata via
`qnn-context-binary-utility` [read]:

| Context | Inputs (all float32 unless noted) | Outputs | Size |
|---|---|---|---|
| `clip.bin` | `input_embedding [1,512,1024]`, `t5_ids [1,512]` int32, `t5_mask [1,512]`, `qwen_mask [1,512]` | `context [1,512,1024]` | 1.168 GB |
| `unet_part1.bin` | `sample [1,16,1,128,128]`, `encoder_hidden_states [1,512,1024]`, `timestamp [1]` | `emb [1,1,2048]`, `hidden [1,4096,2048]` | 2.078 GB |
| `unet_part2.bin` | `hidden`, `emb`, `context [1,512,1024]`, `timestamp [1]` | `output [1,16,1,128,128]` | 2.081 GB |

- `emb` is the 2048-wide RMS-normed timestep embedding (`t_embedding_norm`), not the 6144-wide adaLN-LoRA
  vector, so part2 recomputes the adaLN-LoRA vector from `timestamp` and carries its own copy of
  `t_embedder.1.linear_1/2` (both parts hold those two matrices). `timestamp` is sigma.
- `sample` and `output` are 5-D. The export reshapes to 4-D on entry and back on exit; no op in either
  graph has rank 5.
- That pack is the turbo checkpoint (default CFG 1, 10 steps in its `config.json`), not base.

## 3. Export

`scripts/anima_dit.py` is a from-scratch PyTorch DiT (named to mirror the checkpoint keys), checked against
diffusers 0.43 `CosmosTransformer3DModel` in fp32 at 512 and 1024 and sigma 0.97, 0.5 and 0.05: relative
error at most 3.8e-5, and part1 followed by part2 equals the full forward [measured, `ref_check.py`].
Details that matter:

- GELU is the exact (erf) form, not tanh.
- Patchify order is `c*4 + ph*2 + pw` over 17 channels (16 latent plus a zero padding-mask channel), so
  `x_embedder` is [2048, 68]. Unpatchify emits (p1, p2, c).
- RoPE: per head half [t 22 | h 21 | w 21], theta 10000 scaled per axis by `rope_scale` (1, 4, 4) from the
  diffusers config, applied in rotate-half form after the per-head q/k RMSNorm.
- No biases anywhere in the DiT.

`export_onnx.py` traces with the TorchScript exporter (opset 17), `dedupe_onnx.py` shares identical
constants, then `qnn-onnx-converter --float_bitwidth 16 --preserve_io`, `tpl_patch.py` and
`qnn-model-lib-generator` produce the pack-loading libraries.

### FP16 overflow: the residual scale is required

fp32 maxima over full runs (4 prompts, 30 Euler steps, shift 3, CFG 4.5, 1024^2) [measured]:

| Checkpoint | max abs residual stream | max abs gate x branch | max abs q/k before the per-head norm |
|---|---|---|---|
| base | 272,900 (blocks 12 to 20) | 256,600 (block 12 MLP) | 387 |
| AnimaYume v1.5 | 308,100 | 291,400 | 471 |
| WAI v1 | 280,200 | 263,100 | 389 |
| base at 512^2 | 286,100 | 269,600 | 381 |

The fp16 limit is 65,504. Without scaling, a torch fp16 run of the base DiT returned non-finite output on
all 24 held rows [measured]. The export therefore divides the sample by `s` on entry (so the residual stream
carries `x / s`) and multiplies every adaLN gate by `1/s` inside the graph. The weights are untouched:
the pack holds the checkpoint values, and no weight is pushed towards the fp16 subnormal range (AnimaForge
instead scales `output_proj`/`layer2` weights by 1/32). `hidden` between the parts is `x / s`.

| s | max abs residual in fp16 (base) | v SNR mean / min, 24 rows, base [measured] |
|---|---|---|
| 1 | inf | non-finite on every row |
| 8 | 33,152 (2x headroom) | 54.8 / 48.6 dB |
| 32 | 8,296 (8x headroom) | 53.4 / 48.5 dB |

**s = 32 was chosen** for the headroom: Yume already reaches 308k in fp32, 13 % above base. The cost against
s = 8 is 1.3 dB.

The branch products themselves (`gate x branch` up to 291k) only exist in unscaled form in the
instrumentation. In the graph the gate is multiplied by `1/s` before it meets the branch output, so the
largest real intermediate is the branch output (MLP 704, attention 235 in fp32) [measured].

Known remaining fp16 hazard [measured in emulation, unmeasured on HTP]: q/k reach 387 to 471 before the
per-head RMSNorm, and the square in the norm overflows fp16 for those elements. In the torch emulation those
heads' rows normalise to zero. The table above already includes that effect. Rewriting the norm as
`RMSNorm(x / 16)` removed the overflow but produced NaN everywhere: small-norm heads underflowed to a zero
mean and the scaled eps (1e-6 / 256) is zero in fp16. The DiT therefore keeps the plain pattern, which the
converter fuses into one RmsNorm op. Whether the HTP RmsNorm and LayerNorm kernels square in fp16 is what the
simulator run in section 5 measures.

## 4. Template and packs

Per part, at 1024^2 (512^2 identical apart from shapes) [measured]:

| Item | part1 | part2 |
|---|---|---|
| Static tensors in `model.cpp` | 460 | 459 |
| `float16` rule (checkpoint tensors) | 284 | 285 |
| `template` rule (RoPE tables, scalars, zero RmsNorm biases) | 176, 2.16 MB | 174, 2.12 MB |
| `recipe.bin` | 39 KB | 40 KB |
| `tpl_trim.pack` 1024 / 512 | 2.18 MB / 0.58 MB | 2.14 MB / 0.57 MB |
| Pack written for one checkpoint | 2.03 GB | 2.03 GB |
| x86 lib / aarch64 lib build (generator -O3) | 18 s / 25 s | 19 s / 26 s |
| Converter wall time, peak RSS | 137 s, 8.2 GB | 139 s, 8.2 GB |

part1 holds `x_embedder`, `t_embedder.1.linear_1/2`, `t_embedding_norm` and blocks 0 to 13; part2 holds
blocks 14 to 27, `t_embedder.1.linear_1/2` and the three `final_layer` matrices. Every checkpoint tensor is
mapped by value (the converter's fp16 bytes equal the RNE fp16 of the BF16 source), with identity or
2-D transpose permutations; no ambiguous or unmatched DiT tensor.

Before deduplication the TorchScript export copied four 1 MB RoPE tables into every block (59 MB of template
constants per part, 113.9 MB in the ONNX). `dedupe_onnx.py` shares them; the template part of the pack fell
from 59 MB to 2.2 MB.

### Pack format: no change needed

`tplconv`'s existing `float16` rule (rule 6: source to f32, permute, RNE to fp16, die on inf/NaN) is exactly
what the converter does for an FP16 graph. Gates [measured]:

- The Python reference writer (`anima_recipe.py apply`) for the base checkpoint is byte-identical to the
  converter's own identity pack, both parts and the clip template.
- Native `tplconv` (built with `-ffp-contract=off`) is byte-identical to the Python writer for base, Yume
  and WAI, both DiT parts and the clip template (8 packs, md5 compared).

What is missing is key aliasing. WAI is a ComfyUI save (`model.diffusion_model.*`) and stock `tplconv`
dies on it: `checkpoint has no tensor 'net.t_embedder.1.linear_1.weight'` [measured]. The proposed patch
(`npuforge-work/2026-12-01-anima/patch/tplconv-source-prefix.diff`, 49 lines) registers a missing recipe
source under the recipe's name when the checkpoint has it under another known prefix (`net.`,
`model.diffusion_model.`, `diffusion_model.`, none). Sources that exist are untouched, so SD1.5 and SDXL
conversions do not change [inferred: the alias pass only runs for missing names]. The Python writer has the
same rule (`resolve_sources`). With the patch, all 284/285/118 sources of WAI were found and the native pack
matched the Python one byte for byte [measured]. LoRA merging keys on the recipe's source name; Anima LoRA
key mapping is not part of this patch.

Not handled: FP8 (`F8_E4M3`) checkpoints, which some Civitai uploads use. `tplconv` rejects the dtype.

## 5. Contexts: compile cost and accuracy

### Compile (host, qnn-context-binary-generator x86, O=3, vtcm 8 MB, one compile per process)

[measured; eight compiles ran at once on the host, so wall times are upper bounds]

| Context | Size | Compile wall | Peak RSS | Spill-fill buffer |
|---|---|---|---|---|
| part1 1024 v75 | 2.084 GB | 694 s | 21.1 GB | 580.4 MB |
| part1 1024 v79 | 2.097 GB | 775 s | 21.9 GB | 580.6 MB |
| part2 1024 v75 | 2.111 GB | 887 s | 22.4 GB | 580.1 MB |
| part2 1024 v79 | 2.108 GB | 815 s | 22.7 GB | 583.1 MB |
| part1 512 v75 | 2.004 GB | 242 s | 12.4 GB | 60.0 MB |
| part1 512 v79 | 2.006 GB | 260 s | 12.4 GB | 87.0 MB |
| part2 512 v75 | 2.009 GB | 263 s | 12.5 GB | 87.9 MB |
| part2 512 v79 | 2.009 GB | 264 s | 12.5 GB | 88.5 MB |
| clip v75 | 1.165 GB | 88 s | 7.0 GB | 17.7 MB |
| clip v79 | 1.165 GB | 88 s | 7.0 GB | 18.4 MB |
| part1 1024 v79, O=2 | | 540 s | 19.6 GB | |
| part1 1024 v79, O=1 | 2.051 GB | 234 s | 19.5 GB | 632.6 MB |

Peak RSS scales with the token count, not the weights: 12.4 GB at 1024 tokens, 21 to 23 GB at 4096.
Lowering the optimisation level saves little memory (O=1: 19.5 GB). For comparison, the official contexts
are 2.078 / 2.081 GB, and the SDXL Swap UNet needed 18 GiB per context on a host and a 15.1 GB
storage-backed compiler heap on the phone (docs/SDXL-SWAP-TEMPLATE.md, docs/LIMITS.md). A 1024 Anima part
is in the same class [inferred]: it does not fit the phone's about 11 GB without the storage-backed heap,
and with it should take a similar time per part to the SDXL Swap compile (52 min), so about 1.5 to 2 hours
for both parts plus the clip [inferred, no phone run].

The first attempt converted with `--preserve_io datatype` only. The converter then changed the IO layouts
(`sample [1,1,128,128,16]`, `encoder_hidden_states [1,1024,512]`), which Local Dream's loader cannot feed.
That build (with the duplicated RoPE tables) also took 677 s and 21.1 GB peak RSS for part1 v75, with a
580 MB spill-fill buffer; the deduplicated build is the one in the table.

### Accuracy against fp32 PyTorch

Held rows: 4 prompts x steps 0, 6, 12, 18, 24 and 29 of the fp32 30-step trajectories (24 rows per
checkpoint at 1024^2; 12 rows for base at 512^2), conditional branch, velocity SNR.

| Arm | base 1024 | Yume 1024 | WAI 1024 | base 512 |
|---|---|---|---|---|
| fp16 weights and activations, s = 32 (torch emulation on GPU) | 53.4 / 48.5 | 52.7 / 47.4 | 52.9 / 47.3 | 51.2 / 43.8 |
| int8 per-channel weights + fp16 activations, s = 32 (emulation) | 44.0 / 35.5 | 44.4 / 36.6 | 43.7 / 35.3 | 43.3 / 34.0 |
| int8 weights, fp32 activations (emulation) | 44.5 / 35.6 | | | |

(mean / min dB over the rows [measured]). The last step (sigma 0.094) is always the worst row.

HTP x86 simulator (the compiled v79 contexts at 512^2, part1 then part2 chained, base, 3 rows) [measured]:

| Row (prompt 1) | sigma | HTP simulator v SNR | torch fp16 emulation v SNR |
|---|---|---|---|
| step 0 | 1.00 | 51.4 dB | 53.5 dB |
| step 12 | 0.82 | 51.8 dB | 54.7 dB |
| step 29 | 0.094 | 37.3 dB | 45.9 dB |

All outputs finite. The HTP kernels lose 2 to 3 dB against the torch emulation on most steps and 8.6 dB on
the last step, which lands at the level of the int8-weight arm for that one step. The cause is not
isolated (candidates: the fused LayerNorm/RmsNorm on the fp16 residual, softmax precision). One simulated
row costs about 820 s per part at 512^2 on this host; the 1024^2 contexts (4x the tokens) were not
simulated. An end-to-end simulated image was out of reach (60 calls x 2 parts x 820 s).

### Images through the official VAE

Full 30-step runs, CFG 4.5, seed per prompt, decoded with diffusers' Qwen-Image VAE in fp32. PSNR of the
8-bit image against the fp32 run of the same checkpoint, per prompt [measured]:

| Run | p0 | p1 | p2 | p3 |
|---|---|---|---|---|
| base fp16 s=32 | 32.2 | 29.3 | 28.4 | 27.3 |
| base int8 weights + fp16 | 19.6 | 26.3 | 20.5 | 21.2 |
| Yume fp16 s=32 | 24.6 | 41.0 | 31.0 | 31.1 |
| WAI fp16 s=32 | 25.3 | 25.8 | 25.5 | 23.0 |

Visually (a contact sheet inspected on the host and then deleted): every fp16 image is the same picture as
its fp32 reference with small detail differences; the int8-weight images keep composition but change small
features (a hair accessory, sword details). Trajectory PSNR of this size is dominated by divergence
accumulated over 30 CFG steps, so it is a ranking, not an absolute quality figure. Note for future
comparisons: prompt 0 (a schoolgirl prompt with no explicit terms) produced explicit images on WAI and a
suggestive one on base; replace it before images are shared.

**FP16 is the format to ship.** int8 weights lose about 9 dB of velocity SNR and visibly drift; their only
gain would be pack and context size.

### 512^2 and other sizes

At 512^2 the token count drops from 4096 to 1024. The weights are the same 2.03 GB per part, so the context
size barely changes (2.004 GB vs 2.084 GB for part1 v75). Compile time and peak RSS: see the compile table. Velocity SNR is
about 2 dB lower than at 1024 in emulation (51.2 vs 53.4 mean), consistent with the model card's 1024
recommendation. Every resolution is its own template (RoPE tables and reshapes are baked), just as the
official packs are fixed-size; the recipe and `float16` entries are identical across sizes, only the 0.6 to
2.2 MB template part differs [measured].

## 6. Text encoder: the checkpoint's adapter matters

### Measurement

Relative weight change of the fine-tunes' `llm_adapter.*` (118 tensors) against base, and the change of the
adapter output on 7 prompts (same Qwen3 hidden states, valid T5 tokens only) [measured, `adapter_diff.py`]:

| Fine-tune | adapter tensors: median / max rel change | identical tensors | context rel L2 | min token cosine |
|---|---|---|---|---|
| AnimaYume v1.5 | 0.21 % / 0.97 % | 41 of 118 (all norms, `embed`) | 0.21 to 0.33 | 0.65 to 0.94 |
| WAI v1 | 0.52 % / 1.06 % | 2 | 0.039 to 0.048 | 0.97 to 0.999 |

(DiT tensors for comparison: median 3.4 % Yume, 2.2 % WAI.) Small weight changes move the context a lot,
and they move the image: running each fine-tune's DiT with the base adapter (what the official `clip.bin`
gives) against its own adapter, 4 prompts, fp32 [measured]:

| | p0 | p1 | p2 | p3 |
|---|---|---|---|---|
| Yume, base adapter vs own, image PSNR | 13.4 | 25.5 | 16.5 | 20.6 |
| WAI, base adapter vs own | 11.9 | 21.7 | 22.8 | 18.6 |
| (base fp16 vs fp32, for scale) | 32.2 | 29.3 | 28.4 | 27.3 |

Visually the base adapter changes outfit, framing and pose on the character prompts and the lighting and
layout of the scenes: the fine-tune no longer produces what it produces in ComfyUI. **A checkpoint-owned
clip is needed** for fine-tunes that trained the adapter, which these two did.

### The clip template

`scripts/anima_te.py` builds Qwen3-0.6B (28 layers, GQA 16/8, q/k norms, RoPE theta 1e6, SwiGLU) plus
the adapter as one graph with the official `clip.bin` contract: right-padded 512 tokens, causal plus
key-padding mask for Qwen3, key masks in the adapter, output zeroed past the T5 length. Against the
diffusers text path (unpadded Qwen3, `AnimaTextConditioner`) in fp32: 56 to 115 dB on 7 prompts
[measured].

FP16 traps in the text side [measured, torch emulation]:

- Qwen3's residual carries a 7,292 outlier on the first token (the attention sink). Its square overflows
  fp16 inside RMSNorm, the norm returns zero for that token and the whole context collapses: 0.9 to 2.0 dB.
- The adapter's `out_proj` reaches 380 before the final norm: same overflow, 29 to 34 dB.
- Fix: those norms (Qwen3 `input_layernorm`, `post_attention_layernorm`, final `norm`, the adapter's final
  `norm`) normalise `x / 32` with eps / 1024. Result: 40.9 to 52.9 dB on 7 prompts for base and 46.4 to
  52.2 dB for Yume's own adapter. Not applied to norms with small inputs, where the division underflows
  (see the DiT q/k case).

Template [measured]: 690 static fp16 tensors; 118 `float16` entries from the checkpoint's adapter
(including the 32128 x 1024 T5 embedding), 572 `template` entries holding Qwen3 (0.88 GB `tpl_trim.pack`;
Qwen3's own token embedding stays on the CPU as `token_emb.bin`, as in Local Dream). Converter 94 s, 5.2 GB.
Pack per checkpoint 1.15 GB. Context 1.165 GB (official 1.168 GB), compile 87 s at 7.0 GB peak RSS for
v75 and v79, spill-fill 17.7 / 18.4 MB. HTP simulator vs the diffusers fp32 context [measured]:

| Row | HTP simulator (v79) | torch fp16 emulation |
|---|---|---|
| base, prompt 1 | 43.8 dB | 50.8 dB |
| base, prompt 4 | 44.2 dB | 40.9 dB |
| Yume (own adapter), prompt 2 | 45.2 dB | 51.4 dB |

Each simulated clip call took 278 s. A Qwen-only checkpoint of the same graph (extra outputs) showed the
Qwen3 part at 48.8 dB on the HTP simulator, so the remaining loss is spread over Qwen3 and the adapter.
The official `clip.bin` was not scored in the simulator.

## 7. What the app must do

1. **Template files per resolution and arch family**: for each part `libqnn_model.so` (aarch64),
   `recipe.bin`, `tpl_trim.pack` (2.2 MB at 1024), and for the clip the same with a 0.88 GB
   `tpl_trim.pack`. The DiT recipe is the same for every checkpoint; only Anima checkpoints with `llm_adapter.*`
   need the clip template.
2. **Convert**: `tplconv` with the source-prefix patch, three runs (part1, part2, clip). The base packs took
   18 to 22 s per part on the host [measured]; phone time unmeasured.
3. **Compile three contexts on the phone** with `O 3`, `vtcm_mb 8`, graph name `model`. Host peak RSS is in
   the compile table; the phone has about 11 GB available, so the SDXL storage-backed compiler heap applies
   if the phone peak tracks the host [inferred].
4. **Reuse from the official pack**: `vae_decoder.bin`, `token_emb.bin`, both tokenizers (the Qwen-Image
   VAE and Qwen3 embedding are checkpoint-independent). If a fine-tune's adapter is byte-identical to base,
   the official `clip.bin` can be used instead of compiling one [inferred].
5. **Spill-fill**: Nightmare's Anima path shares a spill-fill group between the parts, sized from a
   constant. The new 1024 contexts report 580 to 583 MB per part (512: 60 to 89 MB; clip 18 MB). The
   official 2.28 contexts report 0. Size the group from the context metadata.
6. **Scheduler**: these are base-type checkpoints (CFG about 4 to 5, 30 or more steps). The official turbo
   pack's defaults (CFG 1, 10 steps) do not apply.
7. **Detection**: prefixes `net.` and `model.diffusion_model.` both occur; FP8 files must be rejected with a
   clear message until `tplconv` reads F8_E4M3.

## 8. Traps hit

1. Vast offer advertised 128 cores; the container's `cpu.max` was 2.56 CPUs. Check
   `/sys/fs/cgroup/cpu.max` right after renting.
2. `pip install diffusers transformers` on the PyTorch 2.5 image pulled torch 2.15 (cu132). torchvision
   0.20 then failed (`operator torchvision::nms does not exist`), which surfaced as transformers being unable
   to import `PreTrainedModel`. Fix: upgrade torchvision, remove torchaudio.
3. `huggingface_hub` 2.5 in that environment failed every download inside httpx's zstd decoder
   (`process() takes no keyword arguments`), with or without xet. curl with a bearer header works.
4. QAIRT 2.50's converter in a uv Python 3.10 venv: `libPyIrGraph310` needs `libpython3.10.so.1.0` on
   `LD_LIBRARY_PATH`; the failure reads as a circular import.
5. torch 2.9 and later default to the dynamo ONNX exporter; pass `dynamo=False`.
6. `--preserve_io datatype` alone let the converter permute IO layouts (5-D `sample` to channels-last,
   `encoder_hidden_states` transposed). Use bare `--preserve_io` (layout and datatype).
7. The TorchScript export copied RoPE tables into every block; deduplicate constants before converting.
8. `qnn-model-lib-generator -t aarch64-android` needs `ndk-build` on `PATH` (not only `ANDROID_NDK_ROOT`).
   At this graph size the generator's -O3 is fine (25 s); the SDXL -O0 workaround is not needed.
9. Anima's residual stream exceeds fp16 by 4 to 5x: residual scale or nothing works.
10. RMSNorm squares overflow fp16 for the Qwen3 attention sink and the adapter output; pre-scaling fixes
    them, but pre-scaling a norm whose inputs are small (DiT q/k) underflows to NaN.
11. GELU is exact in Anima, not tanh (a first draft used tanh).
12. ComfyUI saves use `model.diffusion_model.*`; stock `tplconv` cannot read them.
13. `native/tplconv.cpp` is CRLF in the Windows checkout; patch tooling must normalise line endings.
14. The Qwen3 tokenizer returns zero tokens for an empty prompt and diffusers' text path then fails on a
    reshape; Local Dream pads to 512, so the phone path is unaffected.
15. The official Local Dream pack is the turbo checkpoint, and its `emb` is the 2048-wide normed timestep
    embedding, not the 6144 adaLN-LoRA vector that the research notes assumed.
16. `qnn-net-run` reads every raw input file as float32 and converts it to the tensor's type. Raw int32
    `t5_ids` were therefore read as tiny floats, every id became 0, and the simulated clip looked broken
    (-0.7 dB) while the graph was right. Write integer inputs as float32 for the simulator (or pass
    `--native_input_tensor_names`). The app writes int32 into the tensor directly and is unaffected.
17. Compiler peak RSS scales with tokens: 12.4 GB at 512^2, 21 to 23 GB at 1024^2 for the same weights.

## 9. Cost

One Vast instance for about 1 h 40 min at $1.87/h, plus about 10 minutes on a first instance that was
destroyed because its cgroup allowed only 2.56 CPUs. About $3.5 in total [inferred from the rental times].
All instances were destroyed. Host data (checkpoints, 2 GB packs, context binaries) was not copied back. The
work directory keeps the template files: recipes, trimmed packs (except the clip's 0.88 GB Qwen3 pack, which
`te_build.sh` regenerates), x86 and aarch64 libraries and `model_tpl.cpp` (61 MB in total), plus results
JSON and logs.

## 10. Next

1. Phone: compile the 1024 parts with the storage-backed compiler heap on a v79 and a v75 device, record time
   and peak memory, and render with Nightmare's existing Anima loader using these contexts and the new clip.
2. Find the HTP last-step loss (37 dB vs 46 dB emulated): simulate with LayerNorm and RmsNorm decomposed,
   and with s = 8.
3. Land the `tplconv` prefix patch with a unit test (a `model.diffusion_model.`-keyed fixture), and add
   F8_E4M3 reading if FP8 Anima checkpoints are common.
4. Anima LoRA: key mapping for `tplconv --lora` against `net.*` sources (not attempted).
