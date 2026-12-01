# Roadmap

The current pipeline converts checkpoint-owned UNet, CLIP and both VAE
components for SD1.5 and SDXL. The latest test APK received a successful field
report after LoRA compatibility and compiler workspace fixes. Priorities below
extend that evidence while preserving the working path.

## Near-term priorities

### 1. Establish a reproducible device and checkpoint matrix

Record the app version, device/SoC, checkpoint and adapter identifiers,
conversion report, generation settings and output for each test. Cover:

- The latest build on devices with earlier Vivo/Nubia failures. Current field
  confirmation has no accompanying post-fix device-specific logs.
- SD1.5 with checkpoint-owned components, additional SDXL derivatives and
  image-to-image using the converted VAE encoder.
- DMD2 F16/F32 and representative style adapters, including a controlled
  same-seed comparison with and without the adapter.
- Continuous peak memory and temporary-storage use, including lower-memory
  devices. Historical SD1.5 figures are not SDXL requirements.

Completion means published, scoped results rather than a blanket compatibility
claim. Existing evidence is in [docs/LIMITS.md](docs/LIMITS.md) and
[docs/SDXL-INVESTIGATION.md](docs/SDXL-INVESTIGATION.md).

### 2. Clarify SDK and template distribution

Resolve the QAIRT runtime redistribution terms and template provenance before
distributing a production bundle or proposing commercial use. The source
repository's MIT licence does not relicense SDK binaries, generated artifacts
or checkpoints. [NOTICE](NOTICE) records the current restrictions, including
the non-commercial template derivation chain.

### 3. Evaluate device-specific compiler targets

Current targets are fixed: SD1.5 v73, SDXL v75/soc57, both with 8 MB VTCM.
Investigate supported device/SDK combinations before selecting architecture,
SoC and VTCM configuration automatically. A higher Snapdragon model number or
more RAM alone does not prove context compatibility. Each proposed target
needs compilation, loading, numerical and memory measurements.

### 4. Extend component and adapter fidelity

Kohya text-encoder LoRA now merges into the checkpoint-owned CLIPs, with a
byte-for-byte Python reference and regressions for existing UNet-only adapters
([LIMITS.md](docs/LIMITS.md) §Text-encoder LoRA). Still needed: an encoder-output
comparison against a reference CLIP with the same LoRA, and a phone conversion and
render with a text-encoder LoRA. Additional adapter formats require
their actual merge arithmetic; accepting an unfamiliar tensor name does not
implement that format.

BF16 support is deferred. F16/F32 remain the supported input dtypes.

### 5. Finish SD1.5 inpainting

The 9-channel template is built and phone-verified
([SD15-INPAINT.md](docs/SD15-INPAINT.md)). Remaining, in order:

1. Done with a debug test APK (`1.0.1-inpaint-test1`); a signed release still
   needs the collaborator's release key.
2. Done in Nightmare Mobile 1.6.033 (`INPAINT` marker, float32 SD1.5 VAE).
   Check whether Fancy-Ai can run a 9-channel UNet and a float32 SD1.5 VAE.
3. Add-difference for 4-channel checkpoints: done in the test APK with the
   official difference hosted on Hugging Face. A compressed (int8/low-rank)
   difference would cut the 1.7 GB download and needs its own measurement.
4. LoRA on `conv_in` for inpaint checkpoints: apply the 4-channel delta to
   channels 0–3 instead of rejecting it, with a parity test.
5. Score a removal/erase fixture and a non-photoreal checkpoint.

### 6. SD1.5 templates rebuilt under QAIRT 2.28 for v68–v73, with 512 × 768

Decided by the user, 2026-10-10: true SD1.5 support from v68 to v73 is a 2.28
template rebuild, chosen over a CPU (MNN) VAE. The CPU VAE was measured on the
S25 (DreamShaper 8 VAE, MNN, 4 threads, fp16 arithmetic): decode ~3.4 s and
encode ~1.8 s against the NPU's ~0.19 s / ~0.09 s, which roughly doubles a
~3.5 s 512² 20-step render.

Why 2.28: QAIRT 2.49 contexts declare an fp16 requirement that 2.28 contexts
do not, and chips without fp16 (SM8735, 8s Gen 4) reject them at load
(`Request feature fp16 enable with value 1 unsupported`). No compiler option
removes it (Local Dream's 11-variant sweep, 2026-08-15). A 2.28 build matched
2.49 quality once the activation encodings were pinned across the whole graph
(`../LocalDream/docs/CONVERSION.md` §3.5c); 2.28 measured ~12% slower.

Scope and traps:

- **Selected per SoC, v68–v73 only.** Compilation runs on the phone and builds
  for the phone's own arch, and 2.28 predates v81, so a 2.28 compiler cannot
  convert on an 8 Elite Gen 5. v75 and newer keep the 2.50 templates. A 2.28
  context built on an older phone still loads on newer chips under the
  consuming app's newer runtime, as Local Dream's 2.28 SD1.5 builds do on v79.
- **Every HTP context in the export**, not only the UNet: VAE contexts carry
  the same SDK stamp.
- **The VAE must become integer (w8a16, float32 I/O).** The current float16 VAE
  fails on chips without fp16 under any compiler (SM8735's three failures on
  27 September were the VAE encoder's float32→float16 node).
- **512 × 768** (and 768 × 512) as a second authored graph: current graphs are
  fixed at 512 × 512, and a resolution needs its own graph, compile-memory
  measurement and quality evidence.
- The inpaint and Swap (LoRA / ControlNet / IP-Adapter inputs) templates need
  the same rebuild; none of their graph inputs has been tried under 2.28.
- Prerequisites: the 2.28 SDK on the authoring host, and an SM8735 tester (none
  in-house). Cheapest first evidence: a UNet-only 2.50 compile on an SM8735 and
  a load test, which shows whether 2.50 still carries the fp16 requirement.

### 7. SDXL Swap inpaint fills render blotchy

Inpaint is in the SDXL Swap template but not offered: an Illustrious inpaint
export rendered blotchy, photographic fills at strength 1.0 and 0.75, while the
plain Swap export of the same checkpoint through the same backend was clean and
the VAE round trip was clean (2026-10-05).

**Cause found: the difference itself, not the phone** (RTX 4090, diffusers,
2026-12-01; `notes/2026-12-01-gpu-quality.md`). Illustrious-XL v1.0 plus the
hosted difference (`AbrahamPJ/npuforge-sdxl-inpaint-diff`, added in float32
exactly as `tplconv --inpaint-diff` does, all 1680 keys matched) renders
oversaturated orange/red/teal mosaic fills at strength 1.0 and smeared grey
fills at 0.75, in fp16 and fp32 alike, over two images, four masks and two
seeds. The official SDXL inpainting UNet and Illustrious's own 4-channel
(latent-blend) inpainting are clean on the same inputs. So add-difference from
the SDXL base inpaint model does not transfer to Illustrious-family
checkpoints. Options, none chosen: keep 9-channel inpaint unoffered for SDXL
and rely on Nightmare's 4-channel latent-blend inpaint; offer it only for
checkpoints close to SDXL base (needs a test on such a checkpoint); or find an
Illustrious-native inpaint source to take the difference from.

## Research proposals

### Checkpoint calibration coverage

There is currently no measured SD1.5 checkpoint that the template's fixed
activation ranges fail: the historical MistoonAnime noise came from a corrupt
local file, and the genuine file scores like DreamShaper 8 in the HTP simulator
(2026-12-01, docs/LIMITS.md §MistoonAnime). The Pony SDXL case was resolved by
replacing shared CLIPs, and Raehoshi v11's broken plain SDXL export (#9, clean
in fp16 diffusers) is the open case. Before adding a separate template:

1. Compare checkpoint-owned components and fixed-tensor UNet outputs.
2. Measure where the quantized graph first diverges from its floating reference.
3. Survey a broader checkpoint population before choosing calibration data.
4. Verify any calibration change against the known working checkpoints.

`tools/span_probe.py` supplies a low-bandwidth weight-span diagnostic. The
historical one-dimensional SD1.5 probe reads 0.89 MB of tensor data, but weight
spans alone do not establish activation clipping or a safe rejection threshold.
Keep this an investigative measurement, not an automatic conversion gate.

A proposed pack-driven activation-range experiment would move 3,623 activation
encodings out of the generated SD1.5 library, adding approximately 29 KB of
pack data. It has not been validated. Semantic ranges, such as Sigmoid outputs,
and lower-precision attention tensors require separate treatment. Details and
the historical measurements are in
[docs/CHECKPOINT-FAMILIES.md](docs/CHECKPOINT-FAMILIES.md).

### Workflow improvements

- Document the existing Fancy-Ai/Nightmare Mobile import contract before extending
  output compatibility to other generation apps.
- Investigate resuming completed stages after interruption.
- Measure compilation memory and quality before adding resolutions. Current
  graphs are fixed at 512 × 512 for SD1.5 and 1024 × 1024 for SDXL; a new
  resolution requires its own authored graph and evidence.

## Approaches not selected

| Approach                                                | Existing evidence                                                                                                                                                                                |
|---------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Runtime LoRA through `UPDATEABLE_STATIC`                | Historical inference measurement increased from 83 to 281 ms/pass; 24 updated tensors incurred the same cost as 768. Merging before conversion avoids that runtime path.                         |
| Full workstation quantization on the phone              | The original SD1.5 authoring run required over 11 GB RAM plus swap and approximately 2 h 20 m for 400 calibration passes. The reusable template/recipe split avoids repeating it per checkpoint. |
| QNN context checksum as a correctness test              | Recompiling the same pack can produce different context bytes with identical renders. Compare deterministic weight packs and numerical outputs instead.                                          |
| Shared CLIP/VAE weights as a universal substitute       | The successful Pony CLIP-only replacement demonstrated a real conditioning mismatch. Both families now use checkpoint-owned weights.                                                             |
| Rejecting an entire adapter for extra unmatched tensors | This rejected previously usable DMD2 adapters. The converter now warns, merges recognized layers and reports unsupported content.                                                                |

These decisions can be revisited when new measurements identify a specific
benefit and preserve the existing working cases.
