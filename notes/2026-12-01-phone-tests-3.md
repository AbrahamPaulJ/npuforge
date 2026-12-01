# Phone tests 3: flash writes of an SDXL conversion, Nightmare sampler fix, PC-made export (2026-12-01)

Phone: S25 Ultra (SM8750, HTP v79, 10.85 GiB visible to Linux, 12 GiB swap).
npuforge: `assemblePreview` from `318e15c` (21 s incremental build), installed over
the preview package (76 s streamed install). The signed release was not touched.
Nightmare Mobile: the installed 1.6.359 release build, and a dev build of branch
`fix-fewstep-schedules` (`0eca509`) for the "after" renders.

Labels: **measured** (read on the phone in this session: disk counters, `/proc`,
logcat, files) and **inferred** (worked out from measurements, not observed).
The owner used the phone during the session (Claude app, a browser, WhatsApp,
Telegram), so memory and timing numbers include that load.

## 1. Bytes written by an SDXL conversion in the app

### Method

- Checkpoint: WAI-REALISM-Illustrious v1.0 from the Hugging Face mirror
  `Lzzyb/waiRealism_v10` (6,938,040,682 B, SHA-256 `1e6eb29c...98d4487d`, the
  same file as the earlier tests), fetched on the phone with curl in 642 s.
- Converted in the app with defaults (text-to-image, epsilon, zip). The SDXL VAE
  was already cached from the earlier test (the run had 6 steps and no VAE
  stage), so **only copy, CLIP, UNet weights, UNet compile and the zip were
  measured; the VAE encoder and decoder compiles were not**.
- The app's compiler child runs as the app's uid and its `/proc/<pid>/io` is not
  readable from the shell, and the preview is not debuggable (no `run-as`). So a
  phone-side sampler read every 5 s: sectors read, written and discarded on the
  userdata partition (`sda59` in `/proc/diskstats`, the device under `/data`),
  MemAvailable, swap, `/data` free, temperatures, and `/proc/<pid>/status`
  and `/proc/<pid>/stat` of every process of the app. Idle baseline (62 s
  before the conversion, phone in use): 1.9 MB/s written, 6.6 MB/s read.
- The heap files are unlinked at creation, so their size cannot be listed; the
  heap's own log line (`storage-backed ... MiB live, ... MiB peak`, in logcat)
  gives it.
- Check of the method (measured, section 1.3): in the shell compile, where
  `/proc/<pid>/io` is readable, the compiler's `write_bytes` minus
  `cancelled_write_bytes` (65.89 GB) equals the `sda59` written delta over the
  same window (65.42 GB) within 1 %. The partition counter is a valid stand-in
  for the compiler's own writes while nothing else heavy runs.

### 1.1 Result (measured)

App: "Done in 40 min 38 sec". Per stage (sampler windows bracketed by the
process start and end; GB = 10^9 bytes):

| Stage | Time | Written | Read | Peak RSS (VmHWM) | Other |
|---|---|---|---|---|---|
| Copy checkpoint + CLIP | about 24 s | 7.2 GB (the 6.9 GB copy) | 7.2 GB | | |
| UNet weights (tplconv) | 192 s | 3.8 GB | 13.0 GB | 4.84 GiB | |
| **UNet compile** | **2,194 s (36.6 min)** | **309.7 GB** | 24.2 GB | 5.59 GiB | heap peak 12,640 MiB; 203 GB discarded |
| Save zip | about 40 s | 4.6 GB | 4.1 GB | | |
| **Whole conversion** | 2,438 s | **328 GB** | 64 GB | | |
| VAE encoder, VAE decoder | not run (cached) | not measured | | | |

UNet compile details:

- Mean write rate 142 MB/s; 200 to 240 MB/s in the write-heavy phases, with
  two quiet phases (minutes 15.7 to 17.7 and 28 to 31, under 20 MB/s) in which
  the compiler used one full core. Written volume is 24.5 times the heap's peak
  size.
- The compiler was in state D (uninterruptible, waiting for I/O) in 43 % of
  samples and used 0.55 cores on average (the compiler's own CPU time over
  wall time).
- Peak compiler RSS 5.59 GiB; lowest MemAvailable 3.34 GiB; swap use stayed
  under 0.1 GiB for the compiler. Temperatures: CPU up to 73 C, NPU (nsphvx)
  52.7 C, battery 38.2 C.
- Lowest `/data` free: 2.34 GiB, near the end of the compile while the heap was
  at its peak and `unet.bin` was being written. That includes the 6.9 GB
  downloaded checkpoint, which the app does not need; without it the low point
  would have been about 8.8 GiB, the same as the earlier test's 8.82 GiB. A
  watcher deleted the downloaded checkpoint when free space fell under 2.5 GiB;
  the conversion was not affected.
- Heap peak 12,640 MiB is the same figure as the earlier run of this
  conversion; the 34.7 min there and 36.6 min here agree too. The UNet compile
  time is reproducible on this phone, not a one-off of a hot, charging phone.

For scale (measured): the userdata partition had 1.21 TB written in the 3 h 57 min
since the phone's last boot before this test started, most of it the two Anima
compiles of the previous session. One SDXL conversion is about 0.33 TB. Phone
flash endurance is commonly specified in the hundreds of TB written to a few PB
for this capacity class (inferred, not looked up for this phone), so each SDXL
conversion is a noticeable fraction of a percent of the device's rated writes.

### 1.2 Why (measured settings, inferred mechanism)

The kernel's writeback settings on this phone, read from `/proc/sys/vm`:

| Setting | Value |
|---|---|
| `dirty_background_bytes` | 26,214,400 (25 MiB) |
| `dirty_bytes` | 104,857,600 (100 MiB) |
| `dirty_expire_centisecs` | 200 (2 s) |
| `dirty_writeback_centisecs` | 500 (5 s) |

`libcompiler_heap.so` backs allocations with `MAP_SHARED` mappings of unlinked
files. Those pages are ordinary dirty page cache. With these limits the kernel
starts writing at 25 MiB dirty, writes any page dirty for more than 2 s, and
blocks a writer that has 100 MiB dirty until writeback catches up (inferred
from the settings; this is how Linux dirty throttling works). A compiler that
keeps rewriting gigabytes of heap therefore writes most of what it touches to
flash within seconds, again each time it touches it, and spends much of its
time blocked on that I/O. This explains both the 310 GB and the 5x slower
compile than the 437 s reported in September (the cause of the slowdown is
inferred: the time in state D and 0.55 cores point at it).

The shell test (1.3) shows the other half: `write_bytes` 192 GB dirtied in 9.3
min, of which 126 GB was cancelled because the heap freed the file before
writeback reached it, and 66 GB reached flash. The heap's churn (slabs freed and
new files created) is large.

### 1.3 One mitigation tested: the September 15 allocator (shell, partial)

No environment knob exists: `QNN_COMPILER_HEAP_DIR` is the only variable
`native/compiler_heap.c` reads, and there is no cutoff variable. So the one cheap
test was whether the small-object pooling added on 16 September (`c50e86b`) is
what makes the heap write so much. The allocator as of `c3fbace` (15 September:
requests under 8 KiB stay with libc, larger ones file-backed) was built from git
history into a scratch `.so` (no repository change) and preloaded into the same
UNet compile run from `adb shell` with the app's installed binaries, set up as
`Converter.stageCompile` does, under a watchdog with `oom_score_adj` 800 (set
and read back), MemAvailable, swap and storage limits. The pack came from the
app's `libtplconv.so` on the same checkpoint (114 s, peak RSS 5.03 GiB, 19,464
entries, 2,583,972,032 B).

Measured, first 559 s (the run then died with the adb connection; it did not
finish):

| | Current allocator (app run) | Sep 15 allocator (shell) |
|---|---|---|
| Written to flash in the first 559 s | 106 GB | 65.9 GB (process `write_bytes` 192.0 GB, cancelled 126.1 GB) |
| Write rate in that window | 190 MB/s | 118 MB/s (bursts to 520 MB/s) |
| Peak compiler RSS | 5.59 GiB (whole run) | 7.16 GiB (anonymous up to 4.9 GiB) |
| Storage heap peak | 12,640 MiB for the run (the logcat buffer starts at minute 30, 8,240 MiB then) | 6,401 MiB at 9.3 min |

Conclusion (inferred from a partial run): the September allocator also writes
tens of GB in minutes. Small-object pooling is not the main cause; file-backed
`MAP_SHARED` memory under this phone's writeback settings is. Whether the
September allocator compiles faster overall is not known (the run did not
finish).

### 1.4 Proposed fixes (not implemented)

1. **Do not use file-backed memory for memory the compiler keeps rewriting.**
   On phones with enough RAM plus swap, run the SDXL compile with the normal
   allocator (anonymous memory, swapped to compressed RAM, no flash writes).
   This needs one measurement first: the SDXL UNet compile without the heap on
   a 12 GB phone (peak anonymous use is up to the heap's 12.6 GB). Not run here,
   because the phone was in use and a kill could take the owner's apps with it.
2. **If the heap stays, cap what it can write:** keep small and medium objects
   anonymous and back only large allocations with files (the September split is
   not enough by itself, section 1.3); reuse freed slabs instead of creating new
   files (126 of 192 GB dirtied in the shell run belonged to files freed soon
   after); consider `MADV_COLD`/`MADV_PAGEOUT` only for blocks known to be
   cold.
3. **Measure writes in the app:** the conversion report should log the
   compiler's `/proc/<pid>/io` (`write_bytes`, `cancelled_write_bytes`) per
   stage next to the VmHWM sampler; the app can read its own child's file.
4. **Say it to users until fixed:** an SDXL conversion writes about 0.3 TB to
   the phone's storage and takes about 40 min on an S25 Ultra.
5. Free-space check: the 14 GB gate before the UNet compile was enough here
   (8.8 GiB low point without the extra download).

## 2. Nightmare sampler fix, before and after

Builds: before = the installed 1.6.359 release; after = `assembleDev` of
`fix-fewstep-schedules` (`0eca509`) in the worktree, backend staged from the
worktree's own build (`libstable_diffusion_core.so` md5 `270a57a7...`, checked
inside the APK). Both are signed with the release key (same certificate digest,
checked with `apksigner`) and have the same versionCode, so `install -r` kept the
owner's data. 285 s dev build, 35 s install. Afterwards the original APK (pulled
from the phone first, md5 `9c80ef9c...`, equal to the copy in Downloads) was
reinstalled and its md5 checked on the phone.

Models: the WAI export from section 1 (imported through the headless
`model_import`, 303 s), and the catalogue's "rinFlanime v5 Wicked City DMD2"
(`community_rinflanime_v50_wicked_city_dmd2`, a plain SDXL with DMD2 merged,
v75 context; installed in 1,117 s over a slow link). No SDXL-Lightning model is in
the catalogue; DMD2 is the few-step model available. All renders 1024x1024
through the local API, same seed before and after.

### Results (measured)

| Render | UNet calls (before / after) | Before vs after |
|---|---|---|
| DMD2, fox, seed 101, Euler, 4 steps, CFG 1 | 4 / 4 | changed, 15.1 dB |
| DMD2, cafe, seed 202, Euler, 4 steps, CFG 1 | 4 / 4 | changed, 16.6 dB |
| DMD2, fox, LCM, 4 steps, CFG 1 (control) | 4 / 4 | **bit-identical** |
| DMD2, fox, LCM, 8 steps, CFG 1 (control, model default) | 8 / 8 | **bit-identical** |
| DMD2, fox, Euler, 4 steps, **CFG 1.0005** | **8 / 4** | changed; after equals the CFG 1 render bit for bit |
| WAI, lighthouse, seed 42, Euler, 4 steps, CFG 1 | 4 / 4 | changed, 18.6 dB |
| WAI, lighthouse, seed 42, Euler, 20 steps, CFG 6 | 40 / 40 | changed, 18.8 dB |
| WAI, still life, seed 777, Euler, 20 steps, CFG 6 | 40 / 40 | changed, 18.2 dB |
| DMD2, fox and cafe, LCM Trailing (DMD2), 4 steps | n/a / 4 | new sampler, renders |

- (c) One UNet call per step at CFG 1.0: yes in both builds (the old backend
  already skipped the unconditional pass at exactly 1.0). The fix shows at
  CFG 1.0005: two calls a step before, one after, and the after picture is the
  CFG 1 picture.
- The controls (LCM, whose timesteps did not change) are bit-identical, so the
  differences elsewhere come from the schedule change, not from the build.
- By eye (contact sheets in the work folder `t2/`): DMD2 at 4 Euler steps before
  the fix has a hatched, grainy texture (too little starting noise); after, it
  is cleaner but Euler is still not DMD2's sampler. LCM and LCM Trailing at 4
  steps give clean pictures with the same composition and small detail
  differences. WAI (not a few-step model) at 4 steps, CFG 1, is a grey fog in
  both, with more structure after. At 20 steps, CFG 6, both builds give good
  pictures; the composition shifts (lighthouse framing, objects on the table),
  so existing same-seed results from SDXL Euler, Euler A and DPM++ SDE on the
  Normal schedule will not reproduce after the fix.
- The anime DMD2 model added a human figure to some fox renders (prompt asked
  for a fox only); this is the model, not the sampler.
- Render times are not compared: the before renders took 24 to 42 s of server
  time for 4 steps and the after renders 12 to 17 s with the same UNet call
  times (about 0.5 to 0.7 s), so the difference is outside the UNet (first use
  of each prompt, backend start) and not attributed.

## 3. PC-made export in Nightmare

Export: `DreamShaper_8_pruned_v79.zip` made by `npuforge-pc 1.0` on the PC
(1,302,897,058 B, md5 `b85834e9...`; `swap_features.json` names
`"soc":"pc-x86_64"` and target v79 / soc 69 / 8 MB). Its `unet.bin` is
880,368,216 B and `vae_decoder.bin` 110,309,504 B.

- Push: a plain `adb push` over the tailnet died at about 0.8 GB (device offline).
  The chunked push (`nightmare-mobile/tools/chunk_push.ps1`, 39 chunks of 32 MB,
  per-chunk md5 on the phone, two chunks resent) took 1,180 s and the
  reassembled file's md5 matched (measured). The link ran at 0.4 to 3 MB/s.
- Import with the headless `model_import` in the original Nightmare 1.6.359:
  242 s, "SD 1.5 512x512, 1242 MB".
- Renders through the local API, 512x512, 20 steps, model defaults for CFG and
  sampler, the prompts and seeds of the earlier tests:

| Prompt, seed | PC-made export | Phone-made export (earlier sessions, same Nightmare 1.6.359) |
|---|---|---|
| "a lighthouse on a cliff at sunset, detailed", 42 | md5 `e3f44fbd`, 3,736 ms | md5 `e3f44fbd` |
| "portrait photo of an old sailor, wrinkled face, grey beard, dramatic light", 1234 | md5 `17411145`, 3,524 ms | md5 `17411145` |

**Bit-identical** (PSNR infinite) to the renders of the phone's own export
recorded in notes/2026-12-01-oldchip-e2e.md and notes/2026-12-01-phone-tests.md,
so no new phone conversion was made. UNet calls 69.8 ms mean (40 calls), VAE
decode 287 ms. Not explained, and not part of this test: the 512x512 renders of
the export from notes/2026-12-01-phone-tests-2.md (same prompts and seeds) differ
from both by 18 to 20 dB.

## Phone state after the tests (measured)

- Nightmare: the original 1.6.359 APK reinstalled (md5 on the phone equals the
  copy in Downloads), the three test models deleted with `model_delete`
  (`waiREALISM_v10`, the DMD2 catalogue model, `DreamShaper_8_pruned_v79`),
  `cuteyukimix` selected, local API off (it was off before; no listener on
  8820), the import inbox this session created removed. Its own API result
  store (app-private, keeps the last 20 runs) still holds this session's
  renders. `temp_clean` was run as a dry run only: what it lists is from
  earlier sessions.
- npuforge preview: rebuilt from `318e15c` and kept, with its cached SDXL VAE.
  The signed release was not touched.
- Deleted: both copies of the WAI checkpoint, the WAI export (consumed by the
  import), the PC export (consumed), `/data/local/tmp/p4` (scripts, template,
  pack, logs, the scratch allocator) and `/data/local/tmp/p4probe.sh`.
- Free storage on `/data` (`df -k`): 27,587,464 KiB (26.3 GiB) at the start,
  60,962,452 KiB (58.1 GiB) at the end. During the session, at the owner's
  request, another session deleted about 30.7 GB of Nightmare models and old
  developer files (MiniMax H3 fast, FLUX.2 Klein 9B, old `/data/local/tmp`
  folders), so most of the gain is theirs; the rest is consistent with this
  session leaving no test file behind (inferred: the two sessions' figures are
  rounded differently, so the split is not exact).

Saved on the PC (work folder `2026-12-01-phone4/`, 29 MB): the sampler log, the
logcat tail with the compiler heap lines, the shell compile's memory and
`/proc/<pid>/io` log, the scratch allocator source and build, the Nightmare
renders with their backend logs and contact sheets (`t2/`), the Task 3 renders
(`t3/`), and the scripts.
