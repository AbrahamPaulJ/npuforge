# Testing

## Host regressions

Use Linux with Python 3.10–3.12, GCC/G++ and `/proc` available. The CI job uses
Ubuntu 24.04 and Python 3.12. Tests create synthetic tensors and temporary
files; no checkpoint, Qualcomm runtime, generated template, Android SDK or
device is needed.

On 2026-09-16, all **44 tests passed with no skips** in a source-only checkout
using Python 3.12.3 and the dependencies in `requirements-test.txt`. That run
contained no generated model assets or Qualcomm binaries.

From the repository root:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -p 'test_*.py' -v
```

Activate the environment before running tests: one test launches `python3` as
a subprocess. The suite compiles its native test executables automatically.
Keep the environment outside source control.

| Area                 | Coverage                                                                                                                                     |
|----------------------|----------------------------------------------------------------------------------------------------------------------------------------------|
| Weight conversion    | FP16/FP32 rounding, F64 inputs read as nearest FP32, convolution layout, attention reshaping, native/reference pack comparisons              |
| Full disk            | `tplconv` stops with `cannot write` when a pack write fails: a preloaded `fwrite` that runs out of space after a byte budget (seeks and the truncate still work, as on a full file system) and `/dev/full` as the output (Linux only) |
| PC kit precheck      | `pc/npuforge_pc.py` dtype check: F64 accepted, other dtypes refused; fp16 rejection log lines; SDXL `conv_in` refusal before any kit work; target table, `target_config` and `--target` lists with custom targets, also through `convert()` (standard library only, runs on Windows too) |
| PC kit prediction    | `detect_prediction`: `modelspec.prediction_type`, then `modelspec.predict_key`, then a `v_pred` tensor (the NoobAI-XL V-Pred header), unrecognised values skipped, nothing guessed (standard library only, runs on Windows too) |
| PC kit work folder   | whole conversions with the kit's tools replaced: `--work` loses nothing that was in the named folder (checkpoints, exports, a kept run) or put there during the run, `--work` and `--out` that are the same or nested are refused before anything is made, and a checkpoint inside the default work folder is refused (standard library only, runs on Windows too) |
| Cut-off checkpoint   | `read_header` and `CheckpointInfo.truncationRefusal`: a file shorter than its header describes is refused at once, a whole one is not (the PC half is standard library only, runs on Windows too) |
| PC kit downloads     | `download()` with hosts made in the test, no network: a connection that closes early keeps the partial file for the next host and the next run, a `.part` that is already complete is checked without a request (a `Range` past the end is HTTP 416), wrong bytes of the full size are removed (standard library only, runs on Windows too) |
| CLIP writer          | Quantization, QKV slicing, projection transpose, sparse recipe boundaries                                                                    |
| LoRA                 | F16/F32 mappings, convolution/ResNet/embedding layers, stacked adapters, cache eviction, warning-and-continue behavior for unmatched tensors; a 4-channel `conv_in` delta on a 9-channel inpaint `conv_in` (channels 0 to 3 only, the mask channels bit for bit, other mismatches still fatal) |
| Text-encoder LoRA    | `componentconv --lora` against `tools/te_lora_merge.py` byte for byte (F16/F32/BF16/F64 CLIPs, every encoding, fused q/k/v), real SD1.5/SDXL key maps for all keys and for the keys the shipped graphs read (compared with the shipped recipes when the generated assets are present) |
| Text-encoder LoRA check | The verdict logic of `tools/te_lora_check.py` on synthetic arrays: a correct merge passes; half strength, the opposite sign and another adapter fail; an empty reference, or two sides that differ without a LoRA, is inconclusive (numpy only, runs on Windows too) |
| Text-encoder LoRA against diffusers | `tools/te_lora_merge.py` against diffusers and PEFT on tiny synthetic CLIPs, with wrong rows, sign and strength as controls; skipped when torch, transformers, diffusers, PEFT or accelerate is missing, as in public CI (runs on Windows too) |
| VAE recipe authoring | Source attribution and ambiguous mappings after half-precision rounding                                                                      |
| Compiler allocator   | Pooled small objects, alignment, calloc/realloc, C++ allocation, cross-thread use, foreign pointers and crash reporting                      |
| App text             | `extra_sizes_note` in every shipped language names Nightmare Mobile 1.6.364 for 231-token prompts (512 × 512 only, the extra sizes at 77) with no stale "not yet" wording, and `Converter.kt` still writes the `long_prompt` block Nightmare parses; every language has every English text and plural with the same placeholders, `values-zh` equals `values-zh-rCN`, no em dash (standard library only, runs on Windows too) |
| zstdpatch            | `apply(diff(a, b)) == b` on synthetic files and edge cases, frame header (content size, checksum), wrong base and bad patch rejected, zstd CLI interop; with the generated template assets present, each `template/res/*.zst` applied to the shipped lib gives the measured size and SHA-256; with python-zstandard installed (no compiler needed), every `res/*.zst` applies to the lib beside it, whatever its hash, so a re-typed lib with stale variant patches fails by name |
| Template re-typing   | `tools/tpl_retype.py` (`pcb`) on a synthetic `model_tpl.cpp`: FC weights to per-channel int8 and their biases to per-channel int32 in the cpp and the recipe, a bias-free FC, untouched norms and activations, `--fcbias keep` refused, an FC input with no literal scale refused, `recipe.bin` encode/decode (and the shipped `template/recipe.bin` byte for byte; with the assets present, the asset copy equals it), the Python pack rule for the pair; with a C++ compiler, native `tplconv` byte parity |

The allocator tests use `LD_PRELOAD` in child processes. Their crash-report case
deliberately aborts a child and checks that the original signal is preserved.
These tests are skipped without Linux procfs or a C/C++ compiler; a passing run
with skips is not equivalent to the Linux CI run.

To run one area, for example:

```sh
python -m unittest discover -s tests -p 'test_lora*.py' -v
python -m unittest discover -s tests -p 'test_compiler_heap.py' -v
```

## Android build and lint

With the toolchain described in [Build](BUILD.md):

```sh
./gradlew :app:assembleDebug :app:lintDebug --console=plain
```

Build and lint establish compilation and static Android checks. They do not
run Qualcomm HTP compilation or verify that all external runtime/model assets
are present.

### Android on CI

`.github/workflows/app-tests.yml` checks a branch on GitHub's runners:

```sh
git push origin <branch>:refs/heads/ci/<name>      # every push to ci/** runs it
gh run list --branch ci/<name>                     # the run id
gh run view <id> --log-failed                      # what failed
```

Starting it by hand (`gh workflow run app-tests.yml --ref <branch>`) works once
the file is on `main`. Delete the `ci/` branch when done.

| Job | What |
|---|---|
| host tests (Python and native, Linux) | The host suite above; every skipped test by name and reason in the run's summary |
| Android compile, unit tests and lint | `testDebugUnitTest`, the five native tools for arm64 with the pinned NDK, then the release variant's compile and `lintRelease` |

No Qualcomm library, template, checkpoint or signing key is needed: compile, unit
tests and lint never open them. No APK is assembled, since one without those
files converts nothing. ⚠ So CI does not cover packaging, signing, a real
conversion or a render.

Measured 2026-12-24: 155 host tests (7 skipped) in under a minute, 90 app tests
(none skipped), the whole Android job in 3 min 13 s without a cache; lint 0
errors. The seven skips, to run on the PC when touching what they cover:

- the four of `test_te_lora_diffusers.TeLoraDiffusersTest`: torch, transformers,
  diffusers, PEFT and accelerate are not installed on CI;
- `test_tpl_retype.RetypeTest.test_asset_recipe_bin_is_the_tracked_one`,
  `test_zstdpatch.VariantPatchGuardTest.test_every_variant_patch_applies_to_the_lib_beside_it`
  (also needs python-zstandard) and
  `test_zstdpatch.ZstdpatchTest.test_shipped_variant_patches_rebuild_the_measured_libs`:
  the generated SD1.5 template assets are not in the repository.

⚠ Not measured on CI yet: the review of 2026-12-24 (ten commits after that run)
added 34 host tests and 32 app tests, so the next run should show 189 host
tests and 122 app tests. On the PC the new app tests passed in a standalone
Kotlin compile of the sources (no Gradle), and the new host tests ran on
Windows except `test_tplconv_full_disk`, which needs Linux with gcc and g++ and
has not run anywhere.

Only a run started by hand on `main` writes a cache (Gradle's); all others read it.

## Text-encoder LoRA against diffusers

`tools/te_lora_check.py` is not part of the suite: it needs a Linux host with
torch, transformers, diffusers, PEFT, accelerate, tokenizers and MNN, a real
checkpoint and a real kohya adapter with text-encoder modules. With a host build
of `componentconv` it makes both exports itself. Use the authoring environment of
[CLIP-COMPONENTS.md](CLIP-COMPONENTS.md) (transformers 4.46.1, diffusers 0.31.0,
MNN 3.6.1) with a PEFT release of that time, or current releases; run
`python -m unittest discover -s tests -p 'test_te_lora_diffusers.py' -v` first, which
proves the reference side on the installed versions (so far: transformers 5.17.0,
diffusers 0.40.0, PEFT 0.21.2). The reference adapter needs one alpha value for all
modules of a CLIP: diffusers does not scale attention layers per module, so the tool
refuses others (exit 2).

```sh
python tools/te_lora_check.py --family sdxl --checkpoint base.safetensors \
    --config CONFIG_DIR --tokenizer app/src/main/assets/components_sdxl/tokenizer.json \
    --componentconv ./componentconv --recipe-dir app/src/main/assets/components_sdxl \
    --lora adapter.safetensors:1.0 --report sdxl.json
```

`CONFIG_DIR` holds `text_encoder/config.json` and, for SDXL,
`text_encoder_2/config.json`. For SD1.5 use `components_sd15` (clip skip 2) or
`components_sd15/clip_skip1` with `--clip-skip 1`. Then repeat with the negative
controls: `--expect mismatch` with `--native-lora` set to `adapter.safetensors:0.5`,
`adapter.safetensors:-1.0` and another adapter. Exit status 0 means the expected
verdict, 1 the other one, 2 an inconclusive run or a setup error.

## Conversion and rendering checks

For native weight changes, compare the native weight pack with the Python
reference for the same recipe, checkpoint and adapters. Weight-pack bytes
should agree exactly. Synthetic tests cover this without external models;
representative full-checkpoint comparisons need separately supplied artifacts.

QNN context binary hashes are not a correctness test: repeated compilations can
produce different bytes. Compare compatible graph interfaces and inference
results using the same generation settings instead.

A phone check should record:

1. App/build version, device/SoC, Android version and available RAM/storage.
2. Checkpoint identity and family; adapter identity, dtype and strength.
3. Completion of CLIP, **both** VAE components, UNet and ZIP export.
4. Fancy-Ai or Nightmare Mobile version, sampler, prediction mode, seed, steps, CFG
   and size; output models currently work only in these two apps.
5. A generated result and the full conversion log, including any warnings.

Text-to-image exercises the decoder but does not establish image-to-image
encoder correctness. Check image-to-image separately when changing the VAE
encoder. One successful model or phone does not establish support for every
derivative or device. Current evidence is recorded in [SDXL](SDXL.md),
[SDXL components](SDXL-COMPONENTS.md) and [SD1.5 components](SD15-COMPONENTS.md).
