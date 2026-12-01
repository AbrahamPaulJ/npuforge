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
  on the phone it barely does (28.2 dB). The phone renders are blurry (Laplacian sharpness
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

## Files

`npuforge-work/2026-12-01-speedlora/`: `dl/` (the seven LoRAs), `hdr/` (their headers),
`base/base_sample.npz` (18 SDXL base tensors by range request), `out/energy_all.json`,
`out/relchange.txt`, `scripts/` (`hdr.py`, `energy.py`, `relchange.py`, `basefetch.py`,
`probe.cpp`: the native `LoraSet` harness, built in WSL as
`c++ -O2 -std=c++17 -ffp-contract=off`).
