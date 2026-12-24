# AnimaForge pack in Nightmare: three Anima engines timed on the S25 Ultra (2 December 2026)

Question (plan step 2 of [2026-12-01-anima-research.md](2026-12-01-anima-research.md)): does an AnimaForge
FP16 pack compiled with QAIRT 2.50 load in Nightmare Mobile 1.6.362, and is it faster than the official
QAIRT 2.28 pack and Nightmare's ggml Anima engine?

Answer [measured phone]: it loads and renders a clean picture with no changes to the app. It is 1.65 times
faster per DiT step than the official pack (4.7 against 7.8 s/step) but slower than the ggml engine
(3.8 s/step), and a whole 10-step render takes 61 s, against 89 s for the official pack and 45 s for ggml.

Labels: **[measured phone]** read on the phone in this session (logcat, `/proc`, API answers);
**[inferred]** worked out from measurements. Raw logs, images and scripts: work folder
`npuforge-work/2026-12-02-animaforge/` beside the repository (`logs/`, `img/`, `scripts/`).

## Setup

- Phone: S25 Ultra (SM8750, HTP v79, 11.4 GB RAM), Nightmare 1.6.362. The phone's QNN runtime reports
  `qnn_2_51_0` in its DSP skel handle for both QNN packs [measured phone]. The owner was not using the
  phone heavily, but other apps were resident (MemAvailable at render start 3.0 to 6.3 GiB).
- Engines, all at 1024x1024:
  - **AnimaForge**: `anima_turboV11.zip` from a tester's public Hugging Face repository of AnimaForge packs
    (link kept outside the repository). `swap_features.json`: `"producer":"AnimaForge 1.0.15-turnip"`,
    `"template":"anima_unet"`, `"family":"anima"`, `"prediction":"eps"`, `"text_tokens":512`, `"size":1024`,
    `"soc":"SM8650"`. `unet_part1.bin` 2,155,253,760 B and `unet_part2.bin` 2,125,529,088 B; `clip.bin`,
    both VAEs, `token_emb.bin`, both tokenizers and `config.json` have the official pack's CRC32s, so only
    the two DiT halves differ.
  - **Official**: `anima_base_v1_turbo_qnn2.28_8gen3.zip` (Anima Base v1 Turbo), installed from
    Nightmare's catalogue (`model_install anima_base`, 951 s, 5,468 MB on disk).
  - **ggml**: Nightmare's built-in `anima_turbo_1_1` (DiT engine, Q8_0 `dit.gguf` converted on the phone,
    Qwen3-0.6B Q8_0, BF16 Wan VAE).
- Checkpoint match: the AnimaForge pack and the ggml engine use the same checkpoint (circlestone Anima
  Turbo v1.1). No official pack of Turbo v1.1 exists; the official pack is a different turbo merge of the
  same 2B architecture (same graph shapes), so its speed is comparable but its pictures are not.
- Import: the zip was downloaded on the phone with curl, its SHA-256 checked against the Hugging Face LFS
  object id (`0f900aed...0e21d94`, equal), extracted with the system `unzip` (CRC32 checked) into a new
  folder `Download/Nightmare/models/animaforge_turbo_v11/`. Nightmare listed it as
  `animaforge_turbo_v11 installed 5585 MB [imported Anima]` (the `unet_part1.bin` marker) with no other step.
  Nothing from the pack was executed outside Nightmare.
- Renders through the local API: prompt `safe, masterpiece, best quality, score_7, 1girl, red scarf, long
  black hair, standing in a snowy forest at dusk, looking at viewer, lantern light`, Euler, 10 steps, CFG 1.
  Round 1 seed 42 in the order AnimaForge, official, ggml; round 2 seed 43 in the reverse order, each after
  a 45 s pause. Every QNN render runs `--lowram` (the app's setting for Anima): text encoder, DiT halves and
  VAE are loaded and freed inside each render.

## Results [measured phone]

DiT s/step is the mean of steps 2 to 10 (the first step excluded).

| | AnimaForge (QAIRT 2.50, FP16, v75) | Official (QAIRT 2.28, v75) | ggml (Q8_0, HMX) |
|---|---|---|---|
| DiT s/step, round 1 / round 2 | **4.60 / 4.87** | 8.00 / 7.64 | **3.93 / 3.59** |
| Per DiT half (part1, part2) | 2.28, 2.29 s / 2.40, 2.41 s | 3.94, 3.94 s / 3.74, 3.80 s | one graph |
| Backend start to ready | 1.25 / 1.12 s | 1.11 / 1.12 s | 2.32 / 1.59 s (engine) |
| Text encoder | load 2.19 s, run 0.32 s (round 1) | load 2.06 s, run 0.33 s (round 1) | 1.70 / 0.95 s (incl. load 1.21 / 0.61 s) |
| DiT load (both halves) | 10.51 / 9.76 s | 8.16 / 8.32 s | 3.02 / 2.21 s |
| Sampling (10 steps, from DiT ready) | 46.0 / 48.5 s | 79.1 / 75.8 s | 42.7 / 38.4 s (incl. DiT load) |
| VAE decode | load 0.54 / 0.50 s, run 0.85 / 0.92 s | load 0.61 / 0.65 s, run 0.84 / 0.92 s | 2.87 / 2.76 s (incl. load 0.2 s) |
| Total, API server time | **61.4 / 60.6 s** | 92.0 / 86.6 s | **48.0 / 42.8 s** |
| Lowest MemAvailable during render | 1.18 / 1.09 GiB | 1.22 / 1.20 GiB | 2.64 / 2.11 GiB |
| Image | clean | clean | clean |

- In round 2 the QNN text encoder did not run (`CLIP: supplied by the caller`: the app reused the
  conditioning of the same prompt), so its text encoder figures are round 1 only.
- Peak RAM: the backend's own VmHWM was about 2.0 GiB for every engine and does not include the
  DSP-mapped context memory, so the lowest MemAvailable is the better comparison. Both QNN packs took the
  phone to about 1.1 to 1.2 GiB available; ggml left about 2.1 to 2.6 GiB [measured phone]. The starting
  values differ by up to 3 GiB between renders, so these are not exact per-engine footprints [inferred].
- Spill-fill: both packs ran with Nightmare's built-in shared group of 601,096,192 B; the AnimaForge pack
  needed no learned size and no retry.
- Thermal: skin (`sys-therm-0`) 42 to 49 C, NSP 43 to 54 C across round 2 (`logs/temps.txt`). The ggml steps
  rose within each render (3.4 to 4.4 s in round 1), the QNN ones less. The official pack's 7.6 to 8.0
  s/step is slower than the 6.89 s/step of `nightmare-mobile/docs/MODELS.md` (2026-09-16, 6 steps);
  heat is the likely reason, not checked [inferred].
- Images (`img/contact_sheet.png`): all six are clean, coherent pictures that follow the prompt. AnimaForge
  and ggml use the same checkpoint but produce different compositions for the same seed (the two backends
  draw the initial noise differently), so they cannot be compared pixel for pixel. The AnimaForge round 1
  picture has a small fake signature in a corner, which is the model's behaviour, not a pack defect.

## What this says

- A QAIRT 2.50 FP16 Anima pack compiled for v75 runs in Nightmare 1.6.362 on a v79 phone with no app
  change: the runtime is newer than the compiler, as the QNN rule needs [measured phone].
- Per DiT step the AnimaForge pack is 1.65 times faster than the official 2.28 pack (mean 4.74 against
  7.82 s). Both are FP16 two-part graphs with the same I/O, so the gain comes from the newer compiler or
  the template (residual scale, rank-5 wraps), not from precision [inferred]. Its DiT load is about 2 s
  longer (larger contexts: 2.16 + 2.13 GB against 2.08 + 2.08 GB).
- On this phone the ggml engine is still faster: 1.26 times per step and 1.34 times per render, with about
  1 GiB more memory left free. The tester claim (AnimaForge 4 steps about 22 s against 28 s on the DiT
  backend) was made on other phones (8 Elite Gen 5, 8 Gen 3) and is not reproduced on the S25 Ultra
  [measured phone for the S25 only].
- Open: the AnimaForge contexts were compiled for v75 (SM8650). A v79 compile of the same template, which
  npuforge's on-phone conversion would make, might close the gap to ggml; not measured.

## Session notes and failures

- The first curl download died twice with its adb session (no exit line, no lmkd line; the session's
  adb client had ended with exit 255). Launching through `setsid nohup ... < /dev/null` in a subshell made
  it independent of the session; `curl -C -` resumed each time. The download watcher then relaunched curl
  after the verified zip had been deleted (it saw 0 B as short); stopped after about 1.6 GB, nothing kept.
  Fix for next time: the watcher must stop once the file is verified.
- Repeating a request with the same seed returns Nightmare's cached result in 5 to 10 ms (same md5);
  round 2 therefore used seed 43.
- Windows PowerShell 5.1 strips inner double quotes from an inline `adb shell` string, which broke two
  `grep -E "a|b"` probes; every later phone command ran from a pushed script.

## Phone state afterwards [measured phone]

- Nightmare: backend stopped, `animaforge_turbo_v11` deleted with `model_delete` (folder gone),
  `cuteyukimix` selected again, local API off (it was off before; no listener on 8820). Its app-private API
  result store still holds this session's renders.
- The official `anima_base` (5,468 MB), installed by this session, was then deleted at the owner's request
  with `model_delete` (folder gone; no `anima_base` partial-download files left in `Download/Nightmare/downloads`).
- Removed: `/data/local/tmp/af` (scripts, logs), `Download/af_tmp` (the zip). `/data` free 41 GB before and 41 GB after.
- Phone time: 18:18 to 18:53 (35 min): downloads and install about 19 min, six renders plus pauses about
  14 min, restore 1 min.
