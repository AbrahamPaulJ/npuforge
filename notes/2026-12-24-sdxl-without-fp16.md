# SDXL for chips without fp16 (24 December 2026)

Follows [2026-12-01-integer-vae.md](2026-12-01-integer-vae.md) (the same for
SD1.5). GitHub #13: an 8s Gen 4 (SM8735, SoC 85) cannot take an SDXL export.

Where the work ran: a rented CPU machine (a 24-core share of a Xeon Gold 6342)
with the hosted kit and QAIRT 2.50.0.260828. **No phone was used.** Times were
taken with other jobs beside them. Labels: **measured** (run on that machine),
**estimate** (a model of the chip's arithmetic on the PC).

## Result

There were two blocks, not one, and both are gone on the compiler's side:

1. **A plain SDXL UNet** has six float32 inputs and outputs. Their `Convert`
   ops are refused for SoC 85 within 0.2 s (0xc26, "The SocModel doesn't
   support FP16"). Everything between them is integer already.
   `pc/graphrec_int_io.py` gives the graph the 16-bit integers behind those
   ops, under the same names. An SDXL Swap UNet has integer inputs and outputs
   and needs nothing; one made on an SM8735 has run there (Nightmare #160).
2. **The VAE is fp16.** An integer VAE (16-bit activations, 8-bit weights, and
   16-bit weights where they matter) compiles.

Not done: any load or render on a phone, the SDXL Swap UNet for SoC 68, and
hosting.
Nightmare's SDXL VAE path copies float32 without reading the tensor's type, so
**a version without that change must not import an SDXL model with an integer
VAE**: its buffers are half the size and the copy runs past them.

## Contexts (measured, 0 fp16 kernels and `relaxed_precision_flag=false` in all)

| Context | SoC | Bytes | Compile | Peak RSS |
|---|---|---|---|---|
| Plain SDXL UNet, integer inputs and outputs | 85, 8 MB | 2,662,637,200 | 18 min 01 s | 15.6 GB |
| Plain SDXL UNet, integer inputs and outputs | 68, 4 MB | 2,696,375,952 | 47 min 45 s | 17.2 GB |
| SDXL Swap UNet (LoRA, ControlNet, IP-Adapter), unchanged | 85, 8 MB | 2,710,683,776 | 26 min 34 s | 18.4 GB |
| SDXL VAE decoder, 16-bit weights in the small layers (version 3) | 85, 8 MB | 175,636,600 | 10 min 06 s | 8.9 GB |
| SDXL VAE encoder, 16-bit weights (version 3) | 85, 8 MB | 114,837,608 | 4 min 48 s | 5.2 GB |
| VAE decoder, all weights 8-bit (version 2) | 85, 8 MB | 123,637,880 | 4 min 39 s | 8.6 GB |
| VAE encoder, all weights 8-bit (version 1) | 85, 8 MB | 75,806,824 | 3 min 45 s | 4.9 GB |
| SDXL VAE decoder, version 3 | 68, 4 MB | 214,601,848 | 9 min 11 s | 8.2 GB |
| SDXL VAE encoder, version 3 | 68, 4 MB | 137,525,352 | 5 min 19 s | 4.6 GB |

The whole export with the changed kit (`--target v73_nofp16 --sdxl-int-vae`),
SDXL base 1.0, both at the same time:

| Export | Zip | Time | Peak RSS | UNet | Decoder | Encoder |
|---|---|---|---|---|---|---|
| Plain | 3,924,596,610 | 36 min 20 s | 15.7 GB | 2,662,637,200 | 157,196,408 | 105,564,264 |
| Swap (LoRA, ControlNet, IP-Adapter) | 3,972,436,423 | 44 min 46 s | 18.5 GB | 2,710,683,776 | 157,143,160 | 105,314,408 |

Its plain UNet is byte-identical to the one compiled on its own (SHA-256
480bb47e...). **Do not count on that:** the Swap UNet came out the same size
as before with other bytes, and those two decoders, from one recording with one
set of settings, differ even in size. They are also about
10 % smaller than the table's, which were compiled without the kit's
`finalize_config`. The recording itself is exact: recording its replay gives
the same bytes, for both graphs. So compare a remade VAE by its recording:

- `vae_decoder.qgr` 93,449,080 bytes, 74e418b213c2ebb959d8259196bc4ee15fd0c170020d3a8900137bdb28b2b05a
- `vae_encoder.qgr` 68,625,784 bytes, 36fd25cacbbe8eb7e63e97fb7c00c4d8752c9587900aae1d5df7d1746e8b3156

The contexts and zips were not kept. The two recordings were, in the work
folder's `qgr/`, with every checksum in `ivae/res/sums.txt` and `sums-v3.txt`.

## Quality of the VAE (estimate)

PSNR of the 8-bit picture against the float32 VAE, higher is closer. Held-out
rows: four pictures made by SDXL base itself, seven DIV2K photos and a flat
green frame. fp16 is an emulation in torch (weights and every layer's output
rounded to half precision), not the chip's own fp16.

| Decoder | SDXL renders (4) | Photos (7) | Flat green | Mean of 12 | Worst |
|---|---|---|---|---|---|
| 8-bit weights (version 2) | 38.8 to 42.9 | 37.6 to 41.2 | 35.7 | 39.6 | 35.7 |
| **16-bit in the small layers (version 3)** | 43.9 to 45.8 | 43.1 to 45.6 | 37.2 | **43.9** | 37.2 |
| fp16 | 59.9 to 63.0 | 58.4 to 61.6 | 64.0 | 60.6 | 58.4 |

| Encoder, round trip through the float32 decoder | Photos (7) | Flat green | Mean of 8 | Worst |
|---|---|---|---|---|
| 8-bit weights (version 1) | 31.2 to 38.6 | 50.9 | 36.8 | 31.2 |
| **16-bit weights (version 3)** | 41.6 to 49.6 | 63.7 | **47.9** | 41.6 |

At most 1 latent value in 65,536 clips. On two SDXL renders looked at beside
float32 and fp16, whole and at 3x on the spot that differs most, no difference
could be seen.

How it got there, so nobody repeats it:

- Version 1 took its ranges from photos only. SDXL's own latents go further
  (-27.8 against a floor of -25.3), so it clipped them. Version 2 adds six SDXL
  renders to the ranges: no more clipping, the same score.
- The guess that the artificial frames (black, white, red, noise, chequers)
  widen the ranges and cost the quality was wrong: without them 0.1 to 0.4 dB.
- 8-bit weights cost about 6 dB on the decoder. Part by part, on the weakest
  photo (37.6 dB): the last two stages at 16 bits +0.2 dB, the early
  convolutions +2.9, GroupNorm gamma a further +2.8, the attention weights +0.1.
  The two last stages are the slow, high-resolution ones, and stay at 8 bits.
- On the encoder all convolutions at 16 bits give +6.0 dB and gamma +1.9 more.

## Make it again

With the two recordings only step 6's `convert` line is needed: about 40
minutes on 24 cores and 24 GB. From nothing, about 1.5 hours more.
Work folder on the maintainer's PC: `LocalDream/swap-v73-2026-12-24/npuforge/`
(outside this repository). `ivae/res/` holds the exact ranges, logs, scores and
checksums, so the steps marked * can be skipped.

1. `ivae/ivae_setup.sh`: QAIRT, the Python packages, the VAE
   (`madebyollin/sdxl-vae-fp16-fix`, the kit's pinned file) and DIV2K's
   validation photos. QAIRT's server answers 403 to a HEAD request and serves a
   plain GET.
2. * `ivae/data.py`, then `ivae/gen_sdxl.py` (held-out renders) and
   `ivae/gen_calib.py` (renders for the ranges).
3. * `ivae/run_iv.sh` (ranges and version 1), `ivae/run_v2.sh` (version 2,
   writes `ov_dec2.json`). `ivae/stats.py` takes each tensor's range right
   after it is made: taking them at the end held 112 GB at 1024x1024.
4. `ivae/run_v3.sh`, version 3:

   ```sh
   bash scripts/run_v3.sh dec3all dec 'conv_in|mid_block|up_blocks\.[01]|post_quant' gamma fc
   bash scripts/run_v3.sh enc3 enc . gamma fc
   ```
5. `ivae/eval_v3.sh` and `ivae/fp16_eval.py` for the scores.
6. The kit takes the VAE as recordings: `graphrec_record` built for x86_64
   (`clang++ -stdlib=libc++ -I<QAIRT>/include/QNN graphrec_record.cpp -ldl`)
   run on each `libqnn_model.so`. Then
   `npuforge-pc convert MODEL --target v73_nofp16 --sdxl-int-vae FOLDER`.

## What a release would need

- A phone: load, speed and picture on a real SM8735.
- Nightmare: the SDXL VAE path has to read the tensor type, as its SD1.5 path does.
- The two recordings hosted and pinned like the kit's other downloads.
- The Android app: SDXL Swap needs only the integer VAE (its convert screen
  already lets SDXL through when an SDXL VAE zip was imported). Plain SDXL also
  needs `graphrec_int_io.py`'s step in the app, where the recorder writes the
  inputs and outputs.
