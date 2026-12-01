# npuforge development index

Read [HANDOFF.md](HANDOFF.md) for the current implementation and source map.
Read [README.md](README.md) for the public overview. This file is a navigation
aid; measured results and limitations belong in the topic documents below.

## Documentation

| Document | Contents |
|---|---|
| [docs/BUILD.md](docs/BUILD.md) | Toolchain, required external artifacts, native and Android builds |
| [docs/LIMITS.md](docs/LIMITS.md) | Supported inputs, LoRA behavior, device and quality limits |
| [docs/SDXL.md](docs/SDXL.md) | SDXL runtime contract, compiler configuration and phone measurements |
| [docs/SDXL-COMPONENTS.md](docs/SDXL-COMPONENTS.md) | Checkpoint-owned SDXL CLIP/VAE conversion and precision limits |
| [docs/PREDICTION-TYPES.md](docs/PREDICTION-TYPES.md) | Epsilon/v-prediction metadata, override and exported runtime marker |
| [docs/SD15-COMPONENTS.md](docs/SD15-COMPONENTS.md) | SD1.5 CLIP, clip-skip 2 and 512px VAE components |
| [docs/SD15-INPAINT.md](docs/SD15-INPAINT.md) | 9-channel inpaint template, add-difference measurement, phone renders |
| [docs/SD15-LORA-CN-TEMPLATE.md](docs/SD15-LORA-CN-TEMPLATE.md) | SD1.5 template with LoRA and ControlNet as graph inputs: contract, gates, accuracy, traps |
| [docs/SDXL-INPAINT-TEMPLATE.md](docs/SDXL-INPAINT-TEMPLATE.md) | Runbook for an SDXL 9-channel inpaint template (Linux host) |
| [docs/SDXL-SWAP-TEMPLATE.md](docs/SDXL-SWAP-TEMPLATE.md) | SDXL template with LoRA, ControlNet, IP-Adapter and inpaint as graph inputs: contract, decisions, tiny-model proof, rented-host runbook |
| [docs/SDXL-INVESTIGATION.md](docs/SDXL-INVESTIGATION.md) | Compiler allocation, workspace, LoRA and conditioning findings |
| [docs/PIPELINE.md](docs/PIPELINE.md) | Template derivation, tensor mapping and quantization measurements |
| [docs/PC.md](docs/PC.md) | PC (x86_64 Linux/WSL) conversion: `pc/` CLI, kit build, targets, byte-identity checks |
| [docs/ANDROID.md](docs/ANDROID.md) | Android packaging, native library and DSP loading requirements |
| [docs/CHECKPOINT-FAMILIES.md](docs/CHECKPOINT-FAMILIES.md) | Historical SD1.5 checkpoint measurements and calibration questions |
| [docs/TEMPLATE-AUTHORING.md](docs/TEMPLATE-AUTHORING.md) | External template authoring dependencies and reproduction steps |
| [ROADMAP.md](ROADMAP.md) | Priorities, deferred experiments and evidence needed |
| [NOTICE](NOTICE) | Third-party artifact provenance and distribution restrictions |

## Engineering constraints

- Native weight conversion must match the Python reference byte-for-byte.
  Preserve `-ffp-contract=off`; FMA contraction changes LoRA rounding.
- Compare a recipe-derived pack against the corresponding reference pack.
  A context-binary checksum or a successful compile is not an image-quality
  measurement.
- The app uses checkpoint-owned CLIP for both families and checkpoint-owned
  VAE for SD1.5; SDXL compiles the fp16-fix VAE on the phone once and caches it
  (`SdxlVae.kt`; up to 1.0.12 it downloaded Mr.J's v75-only contexts)
  ([docs/LIMITS.md](docs/LIMITS.md) §Downloads).
- Builds for older chips (`OldChip.kt`) run QAIRT's x86 compiler under box64
  via `libulexec.so` and a downloaded bundle; SoC 68 (8s Gen 3) lacks FP16 there
  ([docs/LIMITS.md](docs/LIMITS.md) §Builds for older chips).
- Share test builds as `assemblePreview`, never the debug APK: debug carries
  Local Dream's CC BY-NC backend and the DSP probe. SD1.5 exports need
  Nightmare Mobile 1.6.033 or later (float32 VAE; see docs/SD15-INPAINT.md).
- Signed releases: the keystore is in `.secrets/npuforge-keystore/` beside the
  repository (alias `npuforge-release`, SHA-256 `90:1E:78:F6:…:6A:C2:6B`,
  matching the published APKs). Set `NPUFORGE_SIGNING_PROPERTIES` to the
  absolute path of its `signing.properties`; a relative path resolves from
  `app/`. Never copy key material or passwords into the repository.
- Extra unmatched LoRA tensors warn and leave the recognized UNet and CLIP
  layers usable. Kohya text-encoder LoRA merges into the checkpoint-owned CLIPs
  (`componentconv`, reference `tools/te_lora_merge.py`; host-tested only, not
  on a phone yet); Swap exports bake no LoRA. BF16 is read as FP32.
- SDK libraries, generated templates/models and checkpoints stay excluded
  from source control. A fresh clone needs externally supplied artifacts for
  a working APK; see [docs/BUILD.md](docs/BUILD.md) and [NOTICE](NOTICE).
- Published documentation should distinguish host checks, historical phone
  measurements and reported field results. Avoid broad compatibility claims
  from a single checkpoint or device.
- Keep device serials, network endpoints, private paths, credentials and local
  diagnostic reports out of published changes. Review the actual diff before
  committing; historical repository rewriting requires separate coordination.

Use the repository's current Gradle and NDK configuration. Build commands and
test dependencies are maintained in [docs/BUILD.md](docs/BUILD.md).
