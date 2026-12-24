# SDXL speed LoRAs in npuforge exports: what merges, what Nightmare samples (1 December 2026)

Host only: no rented box and no phone. Header reads, mapping runs and delta arithmetic on
this PC (Windows Python 3.11 / numpy 2.3 / safetensors 0.8; the native mapping compiled in
WSL with `-ffp-contract=off`), plus reading npuforge and Nightmare Mobile code. Started
18:58, finished 19:14 (16 minutes; downloads 6 minutes, all compute under 2 minutes; the
Nightmare code read ran alongside, 5 minutes).
Downloads, scripts and outputs: `npuforge-work/2026-12-01-speedlora/` beside the repository
(3.8 GB, not in it). Labels: **[measured]** on this host, **[code]** read in source,
**[doc]** a measurement recorded elsewhere, **[inferred]**.

## Reports being explained

Nightmare and Local Dream groups, October 2026: "the DMD LoRA cannot cut the steps much";
"DMD LoRA doesn't work for SDXL from npuforge"; a lustify + DMD2 conversion on an 8 Gen 3
worked; a Hyper-SDXL-12steps-CFG LoRA conversion error (2026-10-07, no error text seen);
DMD, DMD2 and Lightning "did not speed up inference". Two more leads: DMD2 at run time on an
SDXL Swap export worked at 12 steps with npuforge 1.0.11 + Nightmare 1.6.109 but was "very
blurry, as if the LoRA does not take effect" with npuforge 1.0.12 (all features kept) +
Nightmare 1.6.140, LCM, 12 steps; and DMD2 baked at conversion gave poor eye detail.

## 1. Two paths, and what each does with a speed LoRA

| path | where the LoRA goes | coverage of a speed LoRA | user-visible warning |
|---|---|---|---|
| Plain SDXL export, LoRA picked in npuforge | merged into the UNet weights by `tplconv` before quantizing ([code] `native/tplconv.cpp` `LoraSet`) | **100 %** of modules and delta for all seven files (§2) [measured] | the native log's unmatched-tensor warning; none needed here |
| SDXL Swap export, LoRA picked in Nightmare per render | packed into the graph's `la_i` / `lb_i` / `lora_S` inputs by Nightmare `TemplateLora.packMerged` ([code] `SwapInputs.kt:213-254`, `TemplateLora.kt:161-235`) | the 750 linear targets only: **70 to 92 %** of the delta (§2) [measured] | **none**: unmatched UNet keys are counted into logcat and `.done` only; an error only when nothing matches ([code] `SwapInputs.kt:237-245`) |

- npuforge refuses to bake into a Swap export ([code] `ConvertService.kt:491-493`, the
  LoRA list is hidden when "Convert as SDXL Swap" is chosen, `MainActivity.kt:938-939`).
  So any LoRA on a Swap model is Nightmare's run-time path.
- Plain SDXL exports take no run-time LoRA in Nightmare: `<lora:>` prompt tags warn "This
  model takes no LoRAs" and the backend rejects `lora_dir` ([code] Nightmare `Fused.kt:2219-2223`,
  `backend/src/PipelineSdxl.hpp:278-281`). On a plain export, a speed LoRA must be baked.
- **npuforge's LoRA picker defaults every adapter to strength 0.8**
  ([code] `MainActivity.kt:391`, slider -1.0 to 2.0 in 0.1 steps). Speed LoRAs are made for
  1.0. The one historical DMD2 phone report in the docs used 0.8 (docs/RESULTS.md).
  Nightmare's picker defaults to 1.0 (`LoraSpec.FULL`).
- The Swap template has 38 rank-32 3x3 conv-LoRA inputs (`conv_targets.json`), but npuforge
  never offers them (`Converter.UNOFFERED` for SDXL_SWAP includes `conv`,
  `Converter.kt:96-98`) and Nightmare has no code that reads `conv_targets.json` [code].

## 2. File format and coverage (measured)

All seven files are **kohya format with diffusers module names** (`lora_unet_*`,
`.lora_down.weight` / `.lora_up.weight` / `.alpha`), 788 UNet modules, 2,364 tensors, no
text-encoder modules, rank 64, alpha 8 on every module (scale 0.125). The key sets are
identical across all seven. LCM-LoRA SDXL (HF `pytorch_lora_weights.safetensors`) carries
kohya `ss_`/`sshs_` metadata; SDXL-Lightning's LoRAs are kohya too. **The PEFT/diffusers
limitation in docs/LIMITS.md does not apply to these files.** A genuinely PEFT-format
SDXL LoRA (`unet.*.lora_A`) would fail loudly in npuforge ("matched no tensors -- wrong
LoRA format?", `tplconv.cpp:613`), not merge silently; Nightmare's Swap packer accepts
PEFT `unet.*` and `base_model.model.*` keys (`TemplateLora.kt:379-397`) [code].

| file (HF) | dtype | size | baked: matched / unmatched |
|---|---|---|---|
| `tianweiy/DMD2` `dmd2_sdxl_4step_lora` | F32 | 787 MB | 788 / 0 |
| `dmd2_sdxl_4step_lora_fp16` | F16 | 394 MB | 788 / 0 |
| `ByteDance/SDXL-Lightning` 4-step LoRA | F16 | 394 MB | 788 / 0 |
| SDXL-Lightning 8-step LoRA | F16 | 394 MB | 788 / 0 |
| `latent-consistency/lcm-lora-sdxl` | F16 | 394 MB | 788 / 0 |
| `ByteDance/Hyper-SD` Hyper-SDXL-8steps | F32 | 787 MB | 788 / 0 |
| Hyper-SDXL-12steps-CFG | F32 | 787 MB | 788 / 0 |

"Baked" is the real native `LoraSet::add` (`tplconv.cpp` included into a probe exactly as
`tests/test_lora_merge.py` does) over the 1,680 source keys in
`assets/template_sdxl/sources.txt`: 788 UNet modules matched, 0 text-encoder modules, 0
unmatched tensors, 788 checkpoint tensors receive a delta, for every file. The Python
reference map (`tools/lora_merge.diffusers_name`) gives the same 788.

Share of each LoRA's UNet delta energy, sum over modules of ||(alpha/rank) up @ down||_F^2 at
strength 1, computed exactly as sum((U^T U) * (D D^T)):

| LoRA | baked | Swap linear targets (fed) | Swap 3x3 conv targets (not fed) | attn | FF | ResNet 3x3 conv | samplers | time_emb_proj | conv_shortcut | proj_in/out |
|---|---|---|---|---|---|---|---|---|---|---|
| DMD2 (F32 and F16 identical) | 100 % | **92.2 %** | 7.8 % | 16.6 | 73.9 | 6.9 | 0.9 | 0.8 | 0.4 | 0.4 |
| Lightning 4-step | 100 % | **84.7 %** | 15.3 % | 12.2 | 63.7 | 12.3 | 3.1 | 5.4 | 2.5 | 0.9 |
| Lightning 8-step | 100 % | **70.2 %** | 29.8 % | 18.6 | 35.8 | 27.0 | 2.8 | 1.8 | 11.0 | 3.0 |
| LCM-LoRA SDXL | 100 % | **83.7 %** | 16.3 % | 9.1 | 69.3 | 14.5 | 1.7 | 1.4 | 2.2 | 1.7 |
| Hyper-SDXL 8-step | 100 % | **84.4 %** | 15.6 % | 18.6 | 58.0 | 14.0 | 1.6 | 1.5 | 3.0 | 3.3 |
| Hyper-SDXL 12-step CFG | 100 % | **78.8 %** | 21.2 % | 37.5 | 32.7 | 19.8 | 1.4 | 4.1 | 2.1 | 2.4 |

- The 788 modules are attention, FF, proj_in/out, ResNet conv1/conv2/conv_shortcut/
  time_emb_proj and the samplers. None of these LoRAs trains conv_in, conv_out,
  time_embedding or add_embedding.
- Swap linear = v2's 750 targets (attention q/k/v/out, FF, plus v2's `.w` targets
  time_emb_proj, 1x1 conv_shortcut, proj_in/out). At rank 64 these are exact for rank-64
  LoRAs. attn + FF alone (the v1 targets) reproduce the old SDXL-SWAP-TEMPLATE.md numbers:
  DMD2 90.6, LCM 78.4, Lightning 8-step 54.5.
- The 38 conv targets at rank 32 would carry **all** of the remaining delta: every one of
  these LoRAs' 3x3 conv deltas keeps at least 99.97 % of its energy in the top 32 singular
  values (mid and up-block spot checks: 0.9997 to 1.0000).
- Relative weight change at strength 1 on 18 range-fetched SDXL base tensors
  (`out/relchange.txt`): 0.01 to 2 % of ||W|| for most tensors, up to 4 to 5 %
  on `output_blocks.8.0.emb_layers.1` (time_emb_proj; 5.2 % for Hyper 12-step CFG). Speed
  LoRAs are small weight edits, so per-channel weight scales barely move. What they change
  is the trajectory the UNet is asked to run, and with it the activations.
- Energy share is a proxy for effect, not a render comparison (as noted in
  notes/2026-09-29-input-lora-cn-probe.md).

**Hyper-SDXL-12steps-CFG conversion error:** not reproduced. The mapping takes all 788
modules with finite alphas and no unmatched tensors. The F32 file is 787 MB, twice the
F16 files, and is copied into the work directory before merging. Without the error text,
storage, memory and an older build are all possible. The error text is needed.

## 3. Schedulers, timesteps and CFG in Nightmare's SDXL NPU path [code]

The spacing is fixed per family: `timestep_spacing = sdxl_ ? "trailing" : "leading"`
(Nightmare `backend/src/Pipeline.hpp:1454`). Samplers offered: DPM++ 2M / 2M SDE / 3M /
3M SDE, DPM++ SDE, Euler A, Euler, LCM (`ModelCatalog.kt:457-468`). Schedules are Normal,
Karras and Exponential (`:475-479`), and none is offered with LCM. TCD, DDIM, `sgm_uniform`
and `simple` do not exist for SDXL (the last two exist only for the DiT models).

| sampler | trailing timesteps, 4 steps | 8 steps | what the LoRAs need |
|---|---|---|---|
| Euler, Euler A, DPM++ SDE | **749, 499, 249, -1** | 874, 749 ... 124, -1 | Lightning: Euler trailing **999, 749, 499, 249** |
| DPM++ 2M / 3M (+SDE) | 999, 749, 499, 249 | 999, 874 ... 124 | the right list, but a multistep solver |
| LCM (original_inference_steps 50) | 999, 759, 499, 259 | 999, 879, 759, 639, 499, 379, 259, 139 | DMD2: LCM with exactly 999, 749, 499, 249; LCM-LoRA: LCM |
| none | | | Hyper-SD: TCD, or DDIM trailing |

- **Euler, Euler A and DPM++ SDE trailing are off by one step**:
  `round(1000 - (i + 1) * step_ratio - 1)` (`EulerDiscreteScheduler.hpp:141-149`;
  `EulerAncestralDiscreteScheduler.hpp:145-152` and `DPMSolverSDEScheduler.hpp:242-245`,
  agent-cited, same formula). diffusers' trailing is `round(arange(1000, 0, -ratio)) - 1`,
  which the DPM multistep scheduler implements correctly
  (`DPMSolverMultistepScheduler.hpp:122-131`). The Euler list never contains 999, and the
  initial noise sigma is the largest in the list (`:273-279`): sigma(749) about 4.1 instead
  of sigma(999) about 14.6 at 4 steps. The last timestep -1 is sent to the UNet as int32 -1.
  At 20 to 30 steps the error is one small step. At 4 to 8 steps it skips the
  highest-noise step the LoRA was distilled on. The same line is in upstream Local Dream.
- **LCM** is diffusers' LCMScheduler (`Pipeline.hpp:229-232`, `LCMScheduler.hpp:86-110`,
  linspace-floor over 50 origin steps). At 4 steps it gives 999, 759, 499, 259, close to but
  not DMD2's 999, 749, 499, 249. At 12 steps it runs DMD2 far outside its 4 training
  timesteps (usually tolerated in other UIs, unmeasured here).
- **CFG 1 skips the unconditional pass** only at exactly 1.0:
  `skip_uncond = canSkipUncond() && (req.cfg == 1.0f)` (`Pipeline.hpp:1628`; true for
  QNN, `PipelineQnn.hpp:19`). The uncond calls are guarded at `PipelineSdxl.hpp:351-358`
  and `:370-375`. Any other value, 1.05 included, runs two batch-1 UNet calls per step. CFG
  cannot go below 1.0 (`ModelCatalog.kt:597`).
- **Defaults**: SDXL and Swap entries, and imports without `config.json`, default to
  DPM++ 2M, 20 steps, CFG 7.5 (`ModelCatalog.kt:583`, `:594-595`; backend
  `RequestParser.hpp:34-36`). npuforge writes no `config.json` and no speed-LoRA marker.
  Only the community DMD2-merged plain entries default to LCM / 8 / 1.0
  (`ModelCatalog.kt:1034-1041`). A user who bakes DMD2 into a plain export therefore starts at
  20 steps and CFG 7.5: **40 UNet calls, no speed-up at all**, until they change three
  settings by hand.
- The speed-up is the call count, nothing else: each UNet call costs the same with or
  without a speed LoRA baked in. 20 steps at CFG 7.5 is 40 calls. 4 to 8 steps at CFG 1.0
  is 4 to 8 calls, 5 to 10 times faster. On Swap, keeping the LoRA feature adds about 31 %
  per call (docs/SDXL-SWAP-TEMPLATE.md, feature cost attribution), whether or not a LoRA is
  chosen.

## 4. Quantization ranges: evidence so far

- Plain SDXL template: activations calibrated once on xxmix9realisticsdxl, 30 rows from
  three trajectories, timesteps 0 to 999, CFG-guided sampling (docs/SDXL.md §Template
  preparation). No distilled trajectory, LCM sampler or CFG-1 run is in the rows [doc].
- Swap v2.1 (shipped since 1.0.11, `HANDOFF.md`): ranges are the union over Illustrious,
  base-wide Illustrious, SDXL base and NoobAI. Building that union widened 32,102 of
  102,484 ranges, by up to 18.8x in `up_blocks.0` attentions. Ranges therefore move a lot
  between checkpoint families [doc]. No speed LoRA was in any calibration row.
- The Swap LoRA path's accuracy on the phone: v1, LoRA gain 1.006 and cosine 0.986 against
  fp32. v2.0, LoRA gain 0.866 and **cosine 0.513** (an effect of 0.6 %, "below the base's own
  noise"). v2.1, the shipped template, **never scored** [doc,
  docs/SDXL-SWAP-TEMPLATE.md §7c].
- Nightmare's own A/B (Nightmare `docs/MODELS.md` §11, [doc]): DMD2 fp16, 8 steps, CFG 1, on
  the v2 (npuforge 1.0.11) and v3 (1.0.12, LoRA + CN + IP) Illustrious Swap exports.
  "Broken on BOTH": on the PC, DMD2 changes the picture completely (11.9 dB against no-LoRA);
  on the phone it barely does (28.2 dB; made before Nightmare's sampler fix, backend 060, at 8
  steps and CFG 1, and not what the path does now: §9g). The phone renders are blurry (Laplacian sharpness
  175 to 377 against 2,168 to 3,314 on the PC), and v2 and v3 agree at 35 to 45 dB. The packer
  matched 750 of 750 targets with 114 UNet keys unused, and `sMax` was 0.00102.
  ⚠ That run used Nightmare's `euler` (off by one, §3) while the PC reference used
  diffusers' correct trailing Euler, so it confounds the schedule with the LoRA path. The
  phone-against-phone LoRA/no-LoRA gap is the clean signal.
- No measurement of a **baked** speed LoRA's activations against the plain template's
  encodings exists. Baked DMD2 has phone reports only: renders labeled F16/F32 (strength
  0.8), a lustify + DMD2 conversion that worked, "poor eye detail". None is a same-seed
  comparison.

## 5. The 1.0.11 to 1.0.12 / 1.6.109 to 1.6.140 regression lead

No regression found in code [code]:
- npuforge: the Swap template assets (`template_sdxl_swap/`: `lora_targets.json`,
  `conv_targets.json`, the gated lib, recipe) last changed in a39f516 (1.0.11). 1.0.12
  (6d81200) only removed `cn` and `ip` from `UNOFFERED` and wrote the schema-2
  `swap_features.json`. The LoRA targets, rank 64, the `lora_S` window [0, 0.05] and the
  packing contract are unchanged. Keeping CN/IP gates subgraphs of the same quantized graph.
  It does not re-encode the LoRA inputs [inferred from the gated-lib design].
- Nightmare v1.6.109 to v1.6.140: `TemplateLora.kt` is unchanged. `SwapInputs.kt` changes are
  ControlNet hint geometry and message punctuation. Backend patches 025 to 027 cover stdout
  buffering and VAE eviction. Nothing touches LoRA packing, `lora_strength`, schedulers or
  CFG. New in that range: `<lora:name:w>` prompt tags.
- Nightmare's measured A/B above found the 1.0.11 and 1.0.12 exports failing the same way
  with DMD2. The "worked at 12 steps" report is unverified (different checkpoint, strength
  or sampler possible). The likelier reading is that the Swap path never reproduced
  DMD2 properly, and "usable at 12 steps" was mostly the base model converging over 12
  steps [inferred].

## 6. Verdict: likely causes, ranked

Plain (baked) exports:
1. **Settings, not merging** [code]. Nightmare gives a plain npuforge export DPM++ 2M, 20
   steps, CFG 7.5, and npuforge writes nothing to change that. Unless the user sets LCM,
   4 to 8 steps and CFG exactly 1.0, there is no speed-up (40 UNet calls). CFG 1.5 still
   runs two passes.
2. **Strength 0.8 by default** [code]. A speed LoRA at 0.8 is a partial distillation: it
   "cannot cut the steps much". The historical DMD2 report used 0.8.
3. **Schedule mismatch** [code]. Lightning needs Euler trailing, and Nightmare's Euler is
   off by one step (no t=999, wrong starting sigma). Hyper-SD has no TCD or DDIM. DMD2 on
   LCM gets 759/259 instead of 749/249 at 4 steps (minor). The DPM++ 2M Normal list is
   exact but the solver is multistep.
4. **Activation ranges** [inferred, unmeasured]. Calibration has no distilled or CFG-1
   trajectories. This could explain "poor eye detail". Speed LoRAs change weights by under
   about 5 % (measured), so any loss would come from activation ranges, not weight
   quantization.
5. Merge coverage is **not** a cause: 100 % merged for all seven files [measured]. The
   PEFT/diffusers format is not involved: all seven public files are kohya [measured].

SDXL Swap exports (run-time LoRA in Nightmare):
1. **The LoRA's effect is lost inside the graph** [doc + inferred]. Nightmare measured DMD2
   barely changing the phone image (28.2 dB to no-LoRA, against 11.9 dB on the PC) with
   92.2 % of the delta fed. The only accuracy score for the v2 LoRA path is cosine 0.513
   (v2.0), and the shipped v2.1 was never scored. Missing 8 % of the energy alone is
   unlikely to remove most of the effect. LoRA-path quantization is the prime suspect.
2. **Conv deltas never fed** [measured + code]. 7.8 % (DMD2) to 29.8 % (Lightning 8-step)
   of the delta is in 3x3 convs and samplers. The template has rank-32 inputs that would
   carry all of it, but npuforge does not offer `conv` and Nightmare has no feeder. The
   drop is silent.
3. The same settings and schedule issues as for plain exports, plus about 31 % per-call
   cost for the LoRA feature.

## 7. Proposed fixes (none applied)

npuforge:
- When an adapter is added, set strength 1.0 if its name or metadata looks like a speed
  LoRA (dmd, lightning, lcm, hyper, turbo, tcd), or change the default to 1.0.
- Write a `config.json` into a plain SDXL export with a baked speed LoRA. Nightmare already
  reads `default_scheduler` / `default_steps` / `default_cfg`
  (`CustomModels.kt:1950-1971`). DMD2: `lcm`, 4 to 8, 1.0. LCM-LoRA: `lcm`, 4 to 8, 1.0.
  Lightning and Hyper (non-CFG): `dpm`, steps per file, 1.0 until Nightmare's Euler is fixed.
  Hyper 12-step CFG: `dpm`, 12, CFG 5 to 8. Also add a `baked_loras` entry to the schema-2
  manifest so an importer can tell.
- SDXL Swap: offer the `conv` feature, which needs a Nightmare feeder first. The per-call
  cost of keeping conv was measured as small (conv + PAG + FreeU add almost nothing to the
  context; the latency share has not been attributed separately). Until then, the
  SDXL Swap note should say that distillation LoRAs belong in a plain export, baked.

Nightmare:
- Fix the trailing formula in `EulerDiscreteScheduler`, `EulerAncestralDiscreteScheduler`
  and `DPMSolverSDEScheduler` to `round(1000 - i * ratio) - 1` (as DPM multistep does). Add
  a unit test against diffusers' 4/8-step lists. Report it upstream too.
- Add an explicit DMD2 timestep preset (999/749/499/249 under LCM's step function), and
  TCD or DDIM-trailing for Hyper-SD.
- Swap: pack the 38 conv targets from `conv_targets.json` (rank 32, SVD of each delta),
  and show the user the dropped share, not just a logcat count. For example: "this LoRA
  trains layers this model cannot take: N % of its weight change is left out", when over
  5 % is dropped. A name or metadata check for speed LoRAs could suggest the plain baked
  route instead.
- When a speed LoRA is chosen and CFG is not exactly 1.0, or steps exceed 12, a one-line
  hint (CFG 1.0 skips the second UNet pass).

## 8. What the queued box run should measure (one box, sequential)

In order of cost, each with the expected reading:
1. **fp32 ablation, GPU only** (diffusers, SDXL base or Illustrious, fp16). DMD2 at LCM
   999/749/499/249, CFG 1, 3 prompts x 2 seeds, in four forms: full; minus the 38 conv
   modules (what Swap feeds); strength 0.8; and Nightmare's off-by-one Euler list.
   Report PSNR against full and Laplacian sharpness. This settles whether the conv
   drop, strength 0.8 or the schedule alone explains blur. Repeat at Lightning 4-step
   Euler trailing, correct against off by one. Minutes.
2. **Swap v2.1 LoRA path in the x86 simulator** (bundle from the private HF archive `v21/`,
   `qnn-net-run`, same feature subset as a 1.0.12 export). Feed the DMD2 pack from
   `pack_lora_sdxl2.py` (byte-identical to Nightmare's) on held-out DMD2 trajectory rows.
   Report LoRA effect gain and cosine against ORT fp32 with the same packed delta, per
   timestep. Then dump the LoRA-path intermediates (`x @ la`, after `lora_S`, after `lb`)
   and count values at the encoding limits. A cosine near v2.0's 0.5 confirms cause 1 for
   Swap. Then the same with `conv` kept and the conv pack fed.
3. **Plain template with DMD2 baked** (host `tplconv` with `--lora dmd2:1.0` on the
   calibration checkpoint, then the simulator). Score 4 LCM steps at CFG 1 against fp32
   diffusers per step, and count clipped activations against the template encodings.
   Compare with the same checkpoint at 20 steps DPM++ 2M CFG 7 (the calibrated regime).
   If DMD2 scores well below the control, add distilled CFG-1 rows to calibration.

Phone test (after the box):
- Plain export of one checkpoint with DMD2 baked at 1.0 and at 0.8. LCM at 4 and 8 steps,
  CFG exactly 1.0, fixed seeds. Report s/step and total time against the same export at
  DPM++ 2M, 20 steps, CFG 7.5. Expect about 5 to 10x fewer UNet calls in total time.
- Same checkpoint as a Swap export with DMD2 at run time, same settings: the 28.2 dB
  LoRA/no-LoRA gap again, on an 8 Gen 3 and the S25.
- Once Nightmare's Euler is fixed: Lightning 4-step baked, Euler at 4 steps, before and
  after the fix.
- Ask the Hyper-12-step-CFG reporter for the error text or conversion report.

## 9. Box run: GPU A/B, Swap LoRA-path emulation, simulator (1 December 2026)

One rented Vast.ai instance (RTX A4000 16 GB, about 31 effective CPUs by cgroup quota, 251 GB RAM,
shared host), reused from the PC-kit job and handed on to another job afterwards. Diffusers 0.31
with CUDA for the full-precision work; QAIRT 2.50.0.260828 x86 `libQnnHtp.so` as compiler and simulator, v75 contexts built by the PC kit
(`npuforge-pc`) from SDXL base 1.0. SDXL base 1.0 throughout, 1024x1024, CFG 1 (single pass).
Started 09:42 UTC, finished 13:57 UTC (4 h 15 min): A/B 9 min including setup; Swap export
and UNet compile 09:51 to 10:33; plain exports 10:06 to 10:31; six simulator calls in parallel 10:34 to
12:22 (107 min each); the plain t = 999 pair 12:24 to 13:56; every GPU emulation or row job 1 to 3 min
in between. Scripts, metrics and JPEG strips: `npuforge-work/2026-12-01-speedlora/box/`
beside the repository (not in it). **[measured]** = on the box; **[inferred]** = reasoning from it.

### 9a. Full-precision A/B: which cause matters (GPU)

Setup [measured]: fp16 UNet, LoRA merged by hand in fp32 (so the module set and strength are exact),
three neutral prompts (portrait, bicycle, fruit bowl) x seeds 1 and 2. Samplers are written out so
Nightmare's lists run exactly: LCM with diffusers' boundary condition and fresh noise per step; Euler
with Nightmare's sigma interpolation (t <= 0 reads sigma(0)) and initial sigma = the largest in the list.
"Swap-fed" keeps only the 750 linear targets of `lora_targets.json` (drops the 38 3x3 convs). PSNR is
the mean over the six images against the variant's correct full-strength reference; 22 variants x 6
images in 366 s. Laplacian variance turned out not to measure blur here (Euler-on-DMD2 texture
raises it), so the strips (`box/ab1/strip_dmd2.jpg`, `strip_lightning.jpg`) are the judgement.

| variant | timesteps | PSNR vs reference | looks like |
|---|---|---|---|
| **DMD2 reference**: strength 1.0, all 788 modules, LCM | 999, 749, 499, 249 | | clean photo |
| DMD2 strength 0.8 | same | 14.6 dB | same picture, slightly softer |
| DMD2 Swap-fed (no 3x3 convs) | same | 15.2 dB | clean, a little more contrast; composition shifts on some seeds |
| DMD2 Swap-fed at 0.8 | same | 14.2 dB | clean, softer |
| DMD2 on Nightmare's LCM list | 999, 759, 499, 259 | **23.2 dB** | nearly identical to the reference |
| DMD2 on Euler, correct trailing | 999, 749, 499, 249 | 11.5 dB | **over-sharpened, woven texture** |
| DMD2 on Nightmare's old Euler | 749, 499, 249, -1 | 10.2 dB | **washed out, grainy texture** |
| DMD2 on Nightmare's old Euler, 8 steps | 874 ... 124, -1 | 9.4 dB | heavy texture |
| DMD2 Swap-fed, old Euler 8 steps (Nightmare's own A/B setting) | same | 11.2 dB | heavy texture |
| DMD2 on Nightmare LCM, 12 steps | 999 ... 99 | 10.0 dB | over-contrasted, posterised, recognisable |
| no LoRA, LCM 4 | 999, 749, 499, 249 | (11.3 dB to the reference) | a blurred smear |
| Lightning 4-step **reference**, Euler trailing | 999, 749, 499, 249 | | clean |
| Lightning 4-step on old Euler | 749, 499, 249, -1 | 13.4 dB | **washed out, grainy, wrong layout** |
| Lightning 4-step Swap-fed | 999, 749, 499, 249 | 21.8 dB | clean |
| Lightning 4-step strength 0.8 | same | 23.1 dB | clean |
| Lightning 4-step on LCM | 999, 749, 499, 249 | 16.7 dB | softer |
| Lightning 8-step reference / old Euler / Swap-fed | 999 ... 124 / 874 ... -1 / correct | - / 15.0 / 21.9 dB | clean / acceptable, other layout / clean |

What this says [measured, full precision only]:
- **The sampler is the decisive cause.** DMD2 is only right on LCM; every Euler list, correct or
  Nightmare's, gives the textured or washed-out look at 4 and 8 steps. Lightning 4-step needs the
  correct trailing list; Nightmare's off-by-one list (no t = 999, start at sigma(749)) gives a
  washed-out, grainy picture. Lightning 8-step tolerates the old list better.
- Nightmare's LCM list (759/259 instead of 749/249) is harmless for DMD2 (23 dB, visually the same).
- Strength 0.8 and dropping the 3x3 convs each change the picture (14 to 15 dB, the composition of a
  4-step sample moves easily) but neither blurs it or removes the speed-up in full precision.
- At the UNet output the conv share matters more than its 7.8 % energy share suggests: on the
  t = 999 and t = 499 rows of the DMD2 trajectory, the Swap-fed delta moves eps by 3.1 % and 15.3 % of
  its norm against 4.5 % and 25.6 % for the full LoRA, cosine between the two effects 0.87 and 0.79.
- Nightmare's earlier A/B (DMD2, Euler 8 steps) therefore tested a setting that is wrong even on the
  PC: on Euler the PC picture changes completely too, but into texture, not into a DMD2 render.

### 9b. What the shipped Swap v2.1 graph does to the LoRA path (graph recording)

The PC kit records the template graph as the app composes it (`graphrec`, features: LoRA only). A
parser for the recording (`box/scripts/grdump.py`) lists every tensor's encoding [measured]:
- `la_i` / `lb_i` are u16 inputs on [-1, 1], but **the graph Converts both to u8 before each MatMul**
  (`..._la_i_reshape_converted_UFIXED_POINT_8`, [-1, 0.992], step 1/128). The path is
  `x @ la` (u16, calibrated window: median +-189 over the 722 live targets), `* lora_S` (u16, median
  +-0.26), `@ lb` (u16, median +-0.76), then added into the projection.
- **28 of the 50 `.w` targets have a dead window**: all 17 resnet `time_emb_proj` and all 11 1x1
  `conv_shortcut` targets carry +-0.004 on `x @ la`, `* S` and `@ lb` (calibration never fed a LoRA
  there). The 22 `proj_in` / `proj_out` targets have normal windows.
- `lora_S` is u16 on [0, 0.05], step 7.6e-7. DMD2's packed S: max 1.02e-3, median 9.8e-5, min 1.5e-5
  (20 steps at the smallest, about 2.5 % rounding).

Full-precision emulation of that path (`box/scripts/emul.py`: forward hooks add `S * (x @ la) @ lb` at
the 750 targets with the recorded encodings; base weights unquantized; same prompts and LCM steps)
[measured]:

| DMD2, PSNR vs Swap-fed fp (6 images) | dB |
|---|---|
| hooks, exact (sanity, fp16 rounding only) | 37.3 |
| u8 `la`/`lb` only | 37.8 |
| all windows | 19.8 |
| all windows except the 28 dead ones | 34.6 |
| u8 + all windows (the graph's path) | **19.8** |
| u8 + windows except the dead ones | 36.2 |

- u8 factors are harmless for these LoRAs: 0.8 % of `la` and 1.6 % of `lb` entries round to zero, the
  per-target delta error is 0.4 % (energy-weighted; Lightning 4-step 0.6 %).
- The loss comes from the **dead `time_emb_proj` / `conv_shortcut` windows**: `x @ la` saturates on
  practically every value there (99.99 % on the up_blocks.2 `conv_shortcut` targets) and the result is
  capped at +-0.004, so those 28 deltas are effectively dropped (feeding them zero gives the same
  numbers, 9c). They hold only 1.2 % of DMD2's delta energy but a large share of its effect. With
  them, DMD2 still renders as DMD2 with mild ghosting (bicycle wheel); Lightning 4-step (5.4 % of its
  energy in `time_emb_proj`, 2.5 % in `conv_shortcut`) drops to 17.5 dB against its Swap-fed fp
  render and sits closer to the no-LoRA render (21.4 dB) than to it: visibly soft and washed
  (`box/ab1/strip_emul2.jpg`). Without the dead windows: 46.9 dB.
- Elsewhere the LoRA path barely clips: `* S` never; `@ lb` on 4 targets (up_blocks.1 attentions.2
  block 1 attn2.q 1.6 % of values, its attn1.q 0.2 %, two up_blocks.0 targets under 0.1 %).

### 9c. Simulator: Swap v2.1 LoRA path at two DMD2 timesteps

Setup [measured]: a Swap export of SDXL base with only LoRA kept (`npuforge-pc convert --kind swap
--features lora --target v75`; the UNet compiled from the kit's recording in 1660 s, peak RSS 18.4 GB).
Rows: the latent of prompt 0, seed 1 at t = 999 and t = 499 of the DMD2 LCM trajectory, text fed as
Nightmare feeds it (462 tokens, 77 real, mask). DMD2 packed exactly as Nightmare's `packMerged` does
(rank 64, alpha/r and strength in the down factor, max-abs normalisation, S = mA * mB), and an
all-zero pack. Four `qnn-net-run` calls in parallel, 6438 to 6464 s each (about 4.7 cores and 5.7 GB
RSS per call). References: diffusers fp32 with the packed delta merged.

| row | zero LoRA vs fp32 | DMD2 run vs fp32 | DMD2 effect gain | effect cosine | emulation (9b) gain / cosine |
|---|---|---|---|---|---|
| t = 999 | 45.4 dB | 38.3 dB | 0.788 | 0.930 | 0.801 / 0.938 |
| t = 499 | 44.5 dB | 22.5 dB | **0.646** | **0.904** | 0.653 / 0.910 |

- The simulator agrees with the full-precision emulation within 0.013 in gain. In the emulation, the
  path without the dead windows scores gain 1.000 and cosine 1.000 at both rows, and the path with the
  28 dead targets fed zero scores exactly what the graph does (0.801 / 0.653). So **the dead windows
  account for practically all of the graph's LoRA loss**; the u8 factors, the other windows and the
  HTP arithmetic add almost nothing [measured].
- The v2.1 LoRA path scores cosine 0.90 to 0.93 on DMD2, not the 0.513 v2.0 scored on its held-out
  LoRA (§4).
- Against the **full** DMD2 (all 788 modules, fp32), the Swap run's effect has gain 0.42 / 0.27 and
  cosine 0.73 / 0.63 at t = 999 / 499. Two losses stack: the 38 3x3 convs are never fed (in fp32 the
  Swap-fed effect has 0.67 / 0.60 of the full effect's norm, cosine 0.87 / 0.79), and the dead
  windows remove another 20 to 35 % [measured].
- Nightmare's own phone A/B (§4: DMD2 on Illustrious Swap exports, Euler 8 steps, phone LoRA against
  no-LoRA 28.2 dB) is not what this graph computes for SDXL base: the emulated Swap path on the old
  Euler 8-step list still moves the picture to 15.3 dB against no LoRA (exact Swap-fed: 13.9 dB),
  into a washed, textured render (`box/ab1/strip_emul3.jpg`) [measured]. A near-null phone effect
  therefore points at the run-time side (what reaches `lora_S` / `la_i` / `lb_i` on the phone) or the
  phone's execution, not at the encodings [inferred; Illustrious weights and the phone's HTP were not
  run here]. A Nightmare-side dump of the fed `lora_S` and one `la_i` would settle it.
- Emulated renders on Nightmare's LCM 12-step list (the second report's setting): the graph's path
  gives 12.8 dB against the exact Swap-fed render, an over-contrasted but sharp DMD2 picture, not a
  blurred one [measured, emulation].

### 9d. Plain template with DMD2 baked

Pack: `npuforge-pc convert` with `--lora dmd2_sdxl_4step_lora_fp16:1.0` (all 788 modules, as the app
bakes), and a no-LoRA control; both v75, 1265 s and 1540 s run side by side, peak RSS 15.6 GB.

Activation windows [measured, fp32 on the GPU]: 484 module outputs of the plain template that map by
name to a diffusers module (resnet conv1/conv2/conv_shortcut/time_emb_proj/norms/block output,
attention proj_in, to_out, ff layers, norm3, conv_in, samplers, add_embedding), compared with that
tensor's fixed u16 window from the recording. Rows: the DMD2 LCM trajectory with DMD2 merged (2
prompts x 4 steps), the same latents through the base weights, and the base model's own 20-step
CFG 7.5 trajectory (cond pass, the calibrated regime):

| rows | values outside the window | tensors with any | tensors above 1e-4 |
|---|---|---|---|
| base, own CFG 7.5 trajectory | 4.4e-6 | 270 | 15 |
| base, DMD2 trajectory latents | 4.6e-6 | 215 | 27 |
| **DMD2 baked, DMD2 trajectory** | **1.4e-5** | 253 | **38** |

DMD2 about triples the clipped fraction, but it stays at 1.4 in 100,000 values; the worst new tensors
are `up_blocks.2.resnets.0.time_emb_proj` (0.16 %, 1.02x the window) and `up_blocks.2.resnets.2.conv2`
(0.15 %, 1.16x). Interior tensors (attention scores, GEGLU halves) are not covered by the name map.

Simulator [measured]: the same rows as 9c, fed as the plain template takes them (231 tokens, 77 real,
mask; float inputs), one call per pack per row: 6421 to 6443 s at t = 499 (beside the Swap calls),
5486 to 5524 s at t = 999 (afterwards, with another job starting on the box).
References: diffusers fp32 base, and fp32 with all 788 DMD2 modules merged.

| row | control pack vs fp32 base | DMD2-baked pack vs fp32 DMD2 | DMD2 effect gain | effect cosine |
|---|---|---|---|---|
| t = 999 | 47.1 dB | 40.1 dB | 0.971 | 0.982 |
| t = 499 | 44.8 dB | **27.8 dB** | **0.988** | **0.990** |

- **Baked, DMD2's effect survives quantization whole** (gain 0.99, cosine 0.99 at t = 499), against
  0.65 / 0.90 for the Swap path on its own reduced delta, and 0.27 / 0.63 for Swap against the full LoRA.
- But the DMD2-baked UNet carries an extra error of about 4 % of eps at t = 499 (27.8 dB against the
  control's 44.8 dB) that the base weights on the same latent do not have. Clamping the 484 mapped
  module outputs to their windows in fp32 reproduces part of it: 38.6 dB for DMD2 against 71.0 dB for
  the base at t = 499 (52 against 84 dB at t = 999); no single tensor dominates (the worst alone,
  `up_blocks.0.attentions.1` block 9 attn1 `to_out` and `add_embedding.linear_1`, cost 50 to 52 dB each).
  The rest sits in tensors the name map does not cover [measured for the mapped part; the rest
  inferred]. Weight ranges are not involved: `tplconv` recomputes per-channel weight scales from the
  merged weights (docs/PIPELINE.md). This is the measurable candidate for "poor eye detail" on baked
  DMD2; its image-level effect over 4 LCM steps is not measured.

### 9e. Revised verdict

Replacing §6 where the box measured it:

1. **Sampler and schedule come first, on both paths** [measured, fp]. DMD2 is right only on LCM
   (Nightmare's 4-step LCM list 999/759/499/259 is fine, 23 dB from the exact list). On any Euler list
   it turns into a textured or washed render. Lightning 4-step needs the correct trailing list:
   Nightmare's old Euler/Euler A/DPM++ SDE list (749/499/249/-1) gives a washed, grainy picture. The
   fixed Nightmare branch matters for Lightning; DMD2 should be steered to LCM, never Euler.
2. **Swap: the LoRA reaches the graph, but only part of DMD2 survives** [measured, simulator].
   Per call, the shipped v2.1 graph keeps 65 to 80 % of the packed delta's effect (cosine 0.90 to
   0.93). All of the loss is the 28 dead `time_emb_proj` / `conv_shortcut` windows. With the unfed 3x3
   convs on top, a Swap export delivers 27 to 42 % of DMD2's full per-call effect (cosine 0.63 to
   0.73). In emulated renders DMD2 stays a DMD2 picture with some ghosting; Lightning 4-step, with more
   of its delta in `time_emb_proj`, goes soft and washed [measured, emulation].
3. The phone A/B's near-null DMD2 effect (28.2 dB) is **not** reproduced by the graph: the same
   graph path still changes the Euler-8 render strongly in emulation. That A/B was made before
   Nightmare's sampler fix (backend 060), at 8 steps and CFG 1. The phone run-time inputs were
   checked on 2 December (§9g): they are fed exactly as packed, and the picture is 10.7 dB from
   no LoRA [measured].
4. Strength 0.8 and the conv drop alone do not blur anything in full precision; strength 0.8 remains
   a needless partial distillation [measured, fp].
5. Baked DMD2 keeps its effect (gain 0.99) but adds about 4 % output error at t = 499 from activation
   windows calibrated without distilled trajectories (part attributed, part inferred).

Fixes these numbers support (none applied):
- Swap template: give the 28 `.w` `time_emb_proj` / `conv_shortcut` targets real windows on `x @ la`,
  `* S` and `@ lb` (encoding overrides as wide as the live targets', or calibration rows with a LoRA
  that trains those layers), and offer `conv` with a Nightmare feeder. Both need a template rebuild
  and a new export. The emulation (`box/scripts/emurow.py`) predicts the simulator's gain within 0.013,
  so candidates can be screened on a GPU in seconds: giving the 28 targets the median live windows
  (+-189 / +-0.26 / +-0.76, u16) lifts DMD2's gain to 1.000 / 0.974 and cosine to 1.000 / 0.995 at
  t = 999 / 499 [measured, emulation only].
- Nightmare: LCM preset for DMD2 (or refuse Euler with a speed LoRA named dmd); the trailing fix for
  Lightning; a phone-side dump of `lora_S` and `la_0` for the 28.2 dB question (done, §9g: fed
  correctly).
- Plain template: a few DMD2/LCM CFG-1 calibration rows would widen the windows that DMD2 clips; the
  measurable target is the 27.8 dB at t = 499 against 44.8 dB for the control.

### 9f. Cost

Vast.ai, this job's share of the instance: 4.25 h x 0.2222 USD/h (GPU 0.20 + storage 0.022) =
0.94 USD; transfer 7.13 GB down + 0.12 GB up x 0.0052 USD/GB = 0.04 USD; **about 0.98 USD**. From
about 13:10 UTC another job shared the box, so the hourly share is an upper bound. Brought back
to this PC: 6.7 MB.

### 9g. Phone check of what Nightmare feeds (2 December 2026)

Done in the Nightmare session (its note to npuforge, folded in here). Nightmare 1.6.363 on the S25
Ultra (v79), Illustrious XL Swap export from the catalogue, DMD2 `dmd2_sdxl_4step_lora_fp16` at
1.0, 20 steps, CFG 7.5, seed 42, the app's own pack (`SwapInputs.packDir` ->
`TemplateLora.packMerged`):

| | §9b/§9c packing (box) | pulled from the phone's pack |
|---|---|---|
| targets | 750 | 750 / 750 matched, rank 64, 114 UNet keys unused (the 3x3 convs) |
| `lora_S` max / median / min | 1.02e-3 / 9.8e-5 / 1.5e-5 | 1.02e-3 / 9.79e-5 / 1.5e-5 (20 u16 steps at the min) |
| `la_0` / `lb_0` | max-abs normalised | absmax 1.000, every value non-zero |
| backend log | | "1651 written (1501 from <pack>, 10 zero)" |
| picture against no LoRA | 15.3 dB emulated (old Euler, 8 steps) | **10.7 dB**, a clearly different picture |

So the run-time inputs reach the graph exactly as packed, and nothing is owed on the Nightmare
side. The 28.2 dB phone A/B of §4 came before Nightmare's sampler fix (backend 060) and used 8
steps at CFG 1; it is not what the path does now. The remaining loss is the graph's: the unfed 3x3
convs and the dead windows of §9c [measured on the phone; the split between the two is the
simulator's].

## Files

`npuforge-work/2026-12-01-speedlora/`: `dl/` (the seven LoRAs), `hdr/` (their headers),
`base/base_sample.npz` (18 SDXL base tensors by range request), `out/energy_all.json`,
`out/relchange.txt`, `scripts/` (`hdr.py`, `energy.py`, `relchange.py`, `basefetch.py`,
`probe.cpp`: the native `LoraSet` harness, built in WSL as
`c++ -O2 -std=c++17 -ffp-contract=off`). Box run (§9): `box/scripts/` (`ab.py` A/B, `metrics.py`,
`gen_inputs.py` simulator rows and Nightmare-identical pack, `grdump.py` graphrec recording parser,
`windows.py` LoRA-path encodings, `emul.py` / `emurow.py` LoRA-path emulation, `sim.sh` /
`sim_plain.sh` simulator calls, `score_sim.py`, `gen_plain.py`, `plainclip.py`, `plainclamp.py`),
`box/results/` (logs, metrics, `windows.json`, gzipped tensor-encoding dumps of the Swap v2.1
LoRA-only and plain SDXL graphs), `box/ab1/` (metrics and JPEG strips).
