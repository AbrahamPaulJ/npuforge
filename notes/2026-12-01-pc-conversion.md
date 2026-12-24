# PC conversion: npuforge on an x86_64 Linux PC (1 December 2026)

Goal: the app's conversion on a PC (Linux or WSL, command line), for any HTP
target, producing the zip the app produces. Code in `pc/`, user guide in
[docs/PC.md](../docs/PC.md). Everything below is a host measurement; **no PC
export has been loaded or rendered on a phone yet.**

## Design decisions

- **Graphs: the APK's own aarch64 template libraries, run under qemu.**
  Several templates have no model source in the repository (the SDXL source is
  in a private archive), and x86 builds of every template would have to be
  regenerated and kept in step with the app. Instead `graphrec_record` (the
  app's recorder, unchanged source) is built as a static Android bionic
  executable with `aload` (`pc/native/aload.cpp`): a small ELF loader that maps
  the Android `libqnn_model.so`, applies RELA and Android RELR relocations, and
  binds its libc/libm/libdl imports to the executable's own static bionic
  (table in `pc/native/aload_syms.h`). qemu-aarch64 user mode (Ubuntu
  qemu-user-static 8.2.2) runs it; the recording is replayed into QAIRT's x86
  generator with `libgraphrec_replay_x86.so`, the older-chip path.
- **Weight writers: the app's `tplconv.cpp` and `componentconv.cpp` built
  for x86_64** with `-O2 -std=c++17 -ffp-contract=off`.
- **Runtime: the kit carries glibc 2.39 and the C++ runtime** and runs every
  x86 program through its own `ld-linux-x86-64.so.2 --library-path`. The first
  kit used the host's glibc and failed on the Vast box (Ubuntu 22.04, glibc
  2.35): `GLIBC_2.38 not found` for tplconv, componentconv and the bundled
  libc++. Measured working after the change on Ubuntu 22.04 (Vast) and 24.04
  (WSL).
- **Manifest and zip** replicate `Converter.manifestJson` (schema 2) and
  `Converter.assemble`: `"producer":"npuforge-pc 1.0"`, `"soc":"pc-x86_64"`,
  the older-chip `target` block before `detail`, markers first, DEFLATED level 0
  entries, flat names. Exports are named `<name>_<target>.zip`.
- `--kind swap` requires `--features` (the app defaults to every feature;
  here `inp` would silently download 1.7 or 5.1 GB).

## Byte-identity checks (measured)

Reference: the APK's own `libtplconv.so` and `libcomponentconv.so` (aarch64),
run on the PC under qemu through `aload_run` against static bionic, same
assets, same checkpoint (`pc/verify_packs.sh`).

| Check | Result |
|---|---|
| DreamShaper 8 (SHA-256 879db523...), SD1.5 UNet pack, x86 tplconv | md5 `042b99cf38b37cecc15483f37118bb46`, equal to the documented reference and to the APK converter |
| Same, `template_swap` pack | identical (863,673,984 bytes) |
| Same, VAE encoder / decoder packs, fp16 and integer | all four identical |
| Same, CLIP (clip skip 2 and clip skip 1): clip_v2.mnn, pos_emb.bin, token_emb.bin | identical |
| DreamShaper 8 + detail-tweaker LoRA (Kohya, UNet and text encoder layers) at 0.8: UNet pack | identical, md5 `4ce944fac680f296adc9497816f6d8a0` (the `-ffp-contract=off` case) |
| Same LoRA: template_swap pack, all four VAE packs, CLIP (clip skip 2 and 1; clip_v2.mnn changes with the LoRA, md5 `b3bddf3a...`) | identical |
| sd_xl_base_1.0 (SHA-256 31e35c80...): template_sdxl and template_sdxl_swap packs (2.58 GB each); CLIP: clip.mnn, clip_2.mnn, clip_2.mnn.weight and four embedding files | identical (UNet md5 `0dd39d56...`, Swap `01ff5437...`) |
| sd_xl_base_1.0 + anime-detailer-xl LoRA (Kohya, UNet only) at 1.0: template_sdxl and template_sdxl_swap packs, CLIP | identical (UNet md5 `b6556eac...`, differs from the plain pack, so the LoRA merged) |
| Graph recording, ARM lib under qemu vs the x86 build of the same model.cpp (integer VAE encoder and decoder, same pack) | md5 identical (`788c66cd...`, `66a36444...`) |

The export's CLIP files equal the APK converter's, and `tokenizer.json` equals
the asset. Recordings and packs do not depend on the target, so one run
converts once and compiles per target.

An earlier recording comparison against an x86 lib from September (`p0`) did
not match. That lib was built from an older model source with QAIRT 2.4x, and
the APK's template lib reports `qaisw-v2.49.0`, so the pair was not comparable.
The integer VAE pair above, built from one source, is the valid check.

## Targets compiled (measured; `qnn-context-binary-utility`)

Every context in every export reported the configured arch, SoC model and VTCM.

| Model | Target | dspArch / socModel / VTCM | Notes |
|---|---|---|---|
| SD1.5 DreamShaper 8 | v79 | 79 / 69 / 8 | WSL |
| SD1.5, clip skip 1 | v73_2mb | 73 / 68 / 2 | integer VAE; WSL |
| SD1.5, clip skip 1 | v69 | 69 / 36 / 8 | WSL |
| SD1.5 + LoRA 0.8, prediction v | v75 | 75 / 57 / 8 | manifest `"prediction":"v"` |
| SD1.5 inpaint (plain + difference) | v79 | 79 / 69 / 8 | |
| SD1.5 inpaint | v73_nofp16 | 73 / 85 / 8 | integer VAE; SoC 85 accepted by QAIRT 2.50 |
| SD1.5 Swap lora,cn,ip,inp | v79 | 79 / 69 / 8 | manifest detail as the app |
| SD1.5 Swap none | v81 | 81 / 87 / 8 | |
| SD1.5 plain | v68 | 68 / 30 / 8 | integer VAE (see below) |
| SDXL base | v79 | 79 / 69 / 8 | |
| SDXL base | v75 | 75 / 57 / 8 | |
| SDXL Swap lora,cn,ip | v79 | 79 / 69 / 8 | `inp`, `conv`, `freeu`, `pag`, `couple` dropped |

v68 with the fp16 VAE failed: `no properties registered for q::QNN_Convert`
and `q::QNN_GroupNorm`, `Graph prepare failed` (vae_encoder). The v68 row is now
fp16-less, so it takes the integer VAE; the UNet compiled. Refusals checked:
SDXL for v69 and v73_2mb; `--kind swap` without `--features`; a LoRA with a
Swap model.

## Timings and memory (measured)

WSL (Ubuntu 24.04, 8 vCPUs and 8 GB RAM given to WSL, 48 GB swap):

| Run | Wall | Peak RSS |
|---|---|---|
| SD1.5 v79 | 1014 s | 5.2 GB |
| SD1.5 v73_2mb + v69, clip skip 1 | 1160 s | 5.4 GB |

Stages of the v79 run: CLIP 6.9 s, VAE packs 3 + 5 s, VAE recordings 2 + 1 s,
UNet pack 123 s (the kit zip was building at the same time; 130 s alone), UNet
recording under qemu 20.7 s, compiles: VAE encoder 52.6 s, VAE decoder 389.5 s,
UNet 403.1 s; zip 6.7 s. Second run, per target: v73_2mb 105.5 / 367.1 /
276.8 s, v69 25.7 / 40.5 / 151.6 s (encoder / decoder / UNet).

Vast (Threadripper 3970X, 32 cores, Ubuntu 22.04; runs partly overlapped, so
the later rows are upper bounds):

| Run | Wall | Peak RSS |
|---|---|---|
| SDXL v79 + v75 | 3042 s | 15.6 GB |
| SDXL Swap v79 (overlapping the SD1.5 runs) | 1998 s | 18.0 GB |
| SD1.5 + LoRA, v75 | 352 s | 5.2 GB |
| SD1.5 inpaint, v79 + v73_nofp16 | 619 s | 5.2 GB |
| SD1.5 Swap all features, v79 | 444 s | 5.5 GB |
| SD1.5 v68 | 290 s | 5.0 GB |

SDXL stages (v79): CLIP 18.0 s, UNet pack 182.1 s, UNet recording 80.7 s, SDXL
VAE encoder / decoder compile 155.6 / 363.6 s, UNet compile 823.2 s (v75:
907.1 s). The SDXL VAE is compiled once per target and cached.

Pack writing under qemu (APK converter) is 3 to 4 times slower than the x86
build (SD1.5 UNet 464 s vs 130 s), which is why the kit uses x86 converters
and keeps qemu for the graph composition only (UNet recording 20 s).

## Kit

`npuforge-pc-kit-1.zip`: 109,115,236 bytes, SHA-256
`40b855f45f5360203ee3c41c1dcff02ca39bfe232e95e7088058f8d171e990c2`, 124 files,
606.7 MB unpacked (`du -sm`: assets 449, qairt/lib 108, x86 12, arm 6,
bin 6 incl. qemu, licenses 1).
Contents and licences: `pc/KIT-README.md` (the kit's README) and NOTICE
section 7. Hosted publicly at https://huggingface.co/AbrahamPJ/npuforge-pc-kit,
pinned commit `60fed11861fea58ee14c4c026d52fbea88929969`; an anonymous download
of the pinned URL gave the same SHA-256 (measured). Building it takes about
4 minutes in WSL, mostly zip compression.

The tested kit on Vast differed from the hosted one only in `npuforge_pc.py`
(v68 moved to the integer VAE after the failure below); `assets_sha256` is the
same (`0060f5a0...`).

## Not done / open

- **No PC export has been loaded on a phone.** Compile success and the
  reported arch/SoC are host facts; loading and rendering on each target chip
  (especially v73_2mb, v73_nofp16, v69, v68 and SDXL v75) is unmeasured.
- The `v73_nofp16` VTCM size: 8 MB, still not measured by us. Nightmare
  Mobile's chip table (`DeviceProbe.kt`) says 8 MB, and so does a tester's
  SM8735 report (Nightmare Mobile GitHub #168), but the report does not say
  whether that figure was measured or came from the table. No `--device_info`
  reading of an SM8735 is on record (checked 2026-12-24).
- SD1.5 512x768 resolution assets appeared in the working tree during this
  session (another session's work, `assets/template/res/`); the kit was built
  from a snapshot without them, and the CLI does not offer other resolutions.
- Host RAM floor for SDXL: 18 GB peak RSS measured on a 251 GB host; a 16 GB
  PC would need swap. Not measured on a small machine.
