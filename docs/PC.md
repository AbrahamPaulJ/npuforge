# PC conversion

`pc/npuforge_pc.py` runs the app's conversion on an x86_64 Linux PC (WSL
included) and writes the same export zip the app writes, for any HTP target
QAIRT 2.50 compiles for. It needs no phone and no RAM headroom on a phone:
SDXL for older chips, which the app cannot build (`OldChip.SDXL_MEASURED`),
works here.

## Quick start

```sh
# Any x86_64 Linux or WSL (the kit carries its own glibc), Python 3.8+, unzip
curl -LO https://huggingface.co/AbrahamPJ/npuforge-pc-kit/resolve/60fed11861fea58ee14c4c026d52fbea88929969/npuforge-pc-kit-1.zip
sha256sum npuforge-pc-kit-1.zip
# 40b855f45f5360203ee3c41c1dcff02ca39bfe232e95e7088058f8d171e990c2 (109,115,236 bytes)
unzip -q npuforge-pc-kit-1.zip
K=./npuforge-pc-kit-1/npuforge-pc
$K targets
$K convert DreamShaper_8_pruned.safetensors --target v79 --out exports/
$K convert model.safetensors --target v79,v75,v73_4mb --kind inpaint --clip-skip 1
$K convert sdxl.safetensors --kind swap --features lora,cn,ip --target v79,v75
$K inspect exports/DreamShaper_8_pruned_v79.zip
```

One zip per target, named `<name>_<target>.zip`, ready to import into
Nightmare Mobile. Packs and graph recordings do not depend on the target, so a
multi-target run converts the weights once and repeats only the compile.

## Targets

| id | HTP | SoC model | VTCM | fp16 | Chips (examples) |
|---|---|---|---|---|---|
| `v85` | v85 | 103 | 8 MB | yes | 8 Elite Gen 6 (SM8975): **untested**, compiles on a PC and no phone has loaded one. The SD1.5 VAE encoder and Swap UNet were compiled; SDXL was not |
| `v81` | v81 | 87 | 8 MB | yes | Snapdragon 8 Elite Gen 5 |
| `v79` | v79 | 69 | 8 MB | yes | 8 Elite (SM8750) |
| `v75` | v75 | 57 | 8 MB | yes | 8 Gen 3 (SM8650) |
| `v73` | v73 | 43 | 8 MB | yes | 8 Gen 2 (SM8550) |
| `v73_4mb` | v73 | 68 | 4 MB | no | 8s Gen 3 (SM8635): integer SD1.5 VAE |
| `v73_2mb` | v73 | 68 | 2 MB | no | any v73 (2 MB floor): integer SD1.5 VAE; about 3.5x slower to compile than 8 MB |
| `v73_nofp16` | v73 | 85 | 8 MB | no | 8s Gen 4 (SM8735): integer SD1.5 VAE |
| `v69` | v69 | 36 | 8 MB | yes | 8 Gen 1 / 8+ Gen 1 |
| `v68` | v68 | 30 | 8 MB | no | 888; experimental, unsupported by the app: integer SD1.5 VAE |

`custom:arch=<n>,soc=<n>[,vtcm=<MB>][,fp16=0|1]` compiles for anything else
QAIRT 2.50 accepts, alone or in a list (`--target custom:arch=73,soc=68,vtcm=4,v79`:
a comma followed by `key=` stays inside the custom spec). Kit 1 as hosted cannot take a custom
spec: it split `--target` on every comma. A kit built from this tree can. Without `fp16=`, it is
off for the SoC models QAIRT refuses fp16 for: 68, 85, 73 (7s Gen 3, SM7635),
70 (7+ Gen 3, SM7675) and 86 (7 Gen 4, SM7750). The last three have no target
of their own because their VTCM is unknown: give `vtcm=` yourself, or the build
asks for 8 MB, which a chip with less refuses. SoC models and VTCM
come from `OldChip.kt` and the integer-VAE work; QAIRT's generator validates
them. The 8s Gen 3 has 4 MB of VTCM: a tester's SM8635 reported 4 MB from its
own HTP session (2026-12-22). The 2 MB that `v73_2mb` was first given for this
chip (2026-12-01) was an assumed floor copied from Nightmare Mobile's device
sheet, not a measurement; that target stays as the smallest v73 build. The 8s
Gen 4's 8 MB was measured with `--device_info` on an SM8735 phone (Nightmare
Mobile's DeviceProbe). An export runs on the
target chip and is expected to run on newer ones (as for the app's older-chip
builds); only the targets below were measured.

Refusals mirror the app: SDXL needs v73 or newer with fp16 (not v69, v68,
`v73_4mb`, `v73_2mb` or `v73_nofp16`; `--sdxl-int-vae` below lifts that for
the last three, as an experiment); SD1.5 on an fp16-less target uses the integer
VAE (`vae_encoder_int`, `vae_decoder_int`). v68 has no fp16 HTP operations:
the fp16 VAE failed to prepare for it (`QNN_Convert` and `GroupNorm` have no
v68 implementation), so it takes the integer VAE too.

## Options

| Option | App equivalent |
|---|---|
| `--kind plain` (default) | Text-to-image (SD1.5) or the SDXL model. An SDXL checkpoint whose `conv_in` is not 4 channels wide (a 9-channel SDXL inpainting UNet) is refused for every `--kind`, as in the app ([LIMITS.md](LIMITS.md#sdxl-inpainting-checkpoints-are-refused)) |
| `--kind inpaint` | SD1.5 *Inpainting*: a 9-channel checkpoint as is, or a plain one plus the inpainting difference (1.7 GB download, cached; `--inpaint-diff-file` for a local copy) |
| `--kind swap --features lora,cn,ip[,inp]` | Swap model; features not listed are dropped as in the app (`QNN_TPL_DROP`). Required here, because keeping `inp` downloads a 1.7 GB (SD1.5) or 5.1 GB (SDXL) difference; `none` keeps the bare model. SDXL `inp`, `conv`, `freeu`, `pag` and `couple` need `--experimental`, as in the app |
| `--lora FILE[:STRENGTH]` | UNet and text-encoder LoRA merge (repeatable; not for Swap) |
| `--clip-skip 1\|2` | SD1.5 clip skip (default 2) |
| `--sdxl-int-vae FOLDER` | None. Experimental: SDXL for a target without fp16, with the integer SDXL VAE's two recordings (`vae_encoder.qgr`, `vae_decoder.qgr`, not hosted). A plain UNet's float32 inputs and outputs become 16-bit integers. No phone has run the result |
| `--prediction auto\|eps\|v` | Prediction type; `auto` reads the checkpoint (`modelspec.prediction_type`, `modelspec.predict_key`, then a `v_pred` tensor, [Prediction types](PREDICTION-TYPES.md)), then falls back to eps |
| `--name`, `--out`, `--work`, `--keep-work`, `--cache` | Export name, folders; the SDXL VAE and downloads are cached per target in `~/.cache/npuforge-pc`. With `--work` the run makes its own folder (`npuforge-work-…`) inside the named one and deletes only that (kept with `--keep-work`); other files there are left alone. `--work` and `--out` must be separate folders, neither inside the other |

The manifest (`swap_features.json`) is the app's schema 2 with
`"producer":"npuforge-pc 1.0"`, `"soc":"pc-x86_64"` and the `target` block
the app writes for older-chip builds. Markers, file names and zip layout
(stored entries, flat names, markers first) match `Converter.assemble`.

## How it works

For each graph, as in `ConvertService`:

1. `componentconv` writes the checkpoint's text encoder(s) (MNN) and
   embeddings; `tplconv` writes the weight pack with the app's recipe. Both
   are the app's own native sources (`native/`), built for x86_64 with
   `-O2 -ffp-contract=off`.
2. The app's **aarch64** template library (`assets/<template>/libqnn_model.so`,
   the one the APK ships) composes the graph from that pack. On a PC it runs
   under `qemu-aarch64` inside `graphrec_record`, a static Android (bionic)
   executable with `aload` ([pc/native/aload.cpp](../pc/native/aload.cpp)),
   a small ELF loader that maps the library and binds its libc, libm and libdl
   imports to the executable's own static bionic. `graphrec_record` writes the
   composed graph, weights included, to a recording.
3. QAIRT's x86_64 `qnn-context-binary-generator` replays the recording
   through `libgraphrec_replay_x86.so` (`native/graphrec`) with the template's
   own `htp_config.json` graph options and the target's `dsp_arch`,
   `soc_model` and `vtcm_mb`, the path the app's older-chip builds take
   under box64 ([LIMITS.md](LIMITS.md#builds-for-older-chips)).

Running the APK's own template libraries removes the need for x86 builds of
every template (several template sources are not in the repository) and makes
the graph identical by construction.

## Building the kit

```sh
export QNN_SDK_ROOT=~/qairt/qairt/2.50.0.260828 ANDROID_NDK_ROOT=~/android-ndk-r27c
bash pc/build_native.sh             # x86_64 tplconv, componentconv, replay lib; aarch64 recorder
bash pc/build_kit.sh                # stages and zips pc/build/kit/npuforge-pc-kit-2.zip
```

`build_kit.sh` needs the app's complete assets (docs/BUILD.md), downloads the
pinned `qemu-user-static` Ubuntu package and copies the QAIRT x86_64 files
with their C++ runtime. The zip is deterministic for the same inputs; its
`manifest.json` lists every file's SHA-256. `pc/verify_packs.sh` compares the
kit's x86 converters with the APK's (`libtplconv.so`, `libcomponentconv.so`,
run under qemu through `aload_run`) on one checkpoint.

## Measurements

Host checks, 1 December 2026, and one phone check. Details in
[notes/2026-12-01-pc-conversion.md](../notes/2026-12-01-pc-conversion.md).

- **Phone (S25 Ultra, v79, Nightmare Mobile 1.6.359, 2026-12-01):** a
  DreamShaper 8 export made by the kit for v79 imported and rendered two
  prompts bit-identically to the phone's own export of the same checkpoint
  ([notes/2026-12-01-phone-tests-3.md](../notes/2026-12-01-phone-tests-3.md) §3).
  No PC-built SDXL, Swap, inpaint or older-arch export has been loaded on a
  phone yet. Never compiled, on any host: the SD1.5 Swap UNet for SoC 68 with
  2 MB (`v73_2mb`).

- Packs and CLIP files from the kit's x86 converters were byte-identical to the
  APK's own converters (run under qemu) for DreamShaper 8 and sd_xl_base_1.0,
  every template and VAE, with and without a Kohya LoRA. The DreamShaper 8 UNet
  pack matched the documented reference (md5 `042b99cf...`).
- Every context reported the configured `dspArch` / `socModel` / VTCM:
  v81, v79, v75, v73_2mb (integer VAE), v73_nofp16 (integer VAE), v69, v68.
  `v73_4mb`, first compiled 2026-12-24 (AbsoluteReality 1.8.1, on a busy machine): integer VAE
  encoder 44,120,168 bytes in 132 s, decoder 68,276,344 in 318 s, Swap UNet 888,676,616 in 593 s,
  no "not sufficiently tiled" warning. No phone has loaded them.
- `v85`, first compiled 2026-12-24: VAE encoder 77,195,448 bytes in 144 s, Swap UNet 888,680,752 in
  1286 s beside eight other jobs; both read dspArch 85, socModel 103, vtcm 8. ⚠ The SoC number
  decides the HTP, not `arch=`: `custom:arch=85,soc=87` gave a v81 context without a warning.
- 2026-12-24, a 24-core share of a Xeon Gold 6342 (rented), hosted kit zip:
  SDXL base for v75 and v73 in one run, 3750 s, peak RSS 15.6 GB, zips of
  3,916,694,905 and 3,916,412,241 bytes (UNet compile 1158 and 1238 s, VAE
  464 and 550 s, other compiles running beside it). SD1.5 Swap with LoRA,
  ControlNet and IP-Adapter for v73 and v73_nofp16: 612 s, 5.7 GB. SD1.5
  inpaint for v73_nofp16 and v73_2mb: 851 s, 5.5 GB. Contexts read back with
  the right arch, SoC and VTCM; none loaded on a phone.
- SD1.5, one target: 1014 s in WSL (8 vCPUs), 290 to 450 s on a 32-core host;
  peak RSS 5.0 to 5.5 GB. SDXL, v79 + v75: 3042 s on the 32-core host, peak
  RSS 15.6 GB (SDXL Swap 18.0 GB). Each extra target repeats only the compiles.
