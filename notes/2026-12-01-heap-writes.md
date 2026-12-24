# Flash writes of the SDXL UNet compile: allocator variants (2026-12-01 to 12-02)

Outcome: the anonymous share cuts writes several times over most of the compile,
but no compile with it finished on the phone, so the app keeps it **off**
(`Converter.HEAP_RAM_SHARE = false`): SDXL compiles keep the whole heap on files
as before, and the conversion report now records bytes written per tool.

Phone: S25 Ultra (SM8750, HTP v79), MemTotal 11,379,704 kB (10.85 GiB), 12 GiB
zram swap with RAM Plus writeback. The owner used the phone for all runs but the
last (Instagram, WhatsApp, Telegram, X), with 4.5 to 7.2 GB MemAvailable at the
start of each run, so memory numbers include that load.

Labels: **measured** (read on the phone: `/proc/<pid>/io`, `/proc/<pid>/status`,
`/proc/meminfo`, `/proc/diskstats`, files), **inferred** (worked out from
measurements) and **projected** (not run).

## Method

- Same inputs for every run: WAI-REALISM-Illustrious v1.0 (6,938,040,682 B,
  SHA-256 `1e6eb29c...98d4487d`) converted to a UNet pack by the app's own
  `libtplconv.so` (2,583,972,032 B), then the app's `libqnncontextgen.so` and
  `libQnnHtp.so` with the app's SDXL template and backend config, run from the
  shell exactly as `Converter.stageCompile` runs them. Only the preloaded
  allocator and its environment differ.
- Every run: `oom_score_adj` 800 (read back, inherited by the compiler) and a
  2 s watchdog that kills the compiler when MemAvailable falls below 1.5 GiB
  (1.0 GiB for a4000s2500),
  swap free below 2 GiB, swap use grows more than 6 GiB, `/data` free below
  15 GiB, or (some runs) net writes pass a cap.
- Bytes written = `write_bytes - cancelled_write_bytes` of the compiler. For the
  reference run the userdata partition (`sda59`) moved 299.1 GB against the
  process's 300.2 GB, so the process counter is what reached flash.
- Progress is compared by the compiler's CPU time (utime + stime, ticks of
  10 ms), because the variants run at different speeds and none of the RAM-share
  runs finished. Caveat (inferred): the file heap spends more of its CPU in the
  kernel on page cache and writeback, so the same tick count is a little less
  compile work for it. The comparison below therefore favours the file heap.

## Results

`new` is the patched `native/compiler_heap.c` (this change), `heap` the shipped
one. ANON = `QNN_COMPILER_HEAP_ANON_MIB`, SLAB = `QNN_COMPILER_HEAP_SLAB_ANON_MIB`,
PUNCH = `QNN_COMPILER_HEAP_PUNCH`.

| Run | Allocator | End | Net GB written at 20k / 40k / 55k CPU ticks | Peak RssAnon | Swap growth | Min MemAvailable |
|---|---|---|---|---|---|---|
| heapref | shipped heap, all files | **finished**, 1,196 s, rc 0 | 106.4 / 164.2 / 191.3; **300.2 total** | 0.05 GiB | 2.41 GiB | 2.08 GiB |
| noheap | ordinary allocator (Scudo) | guard kill at 55 s (MemAvailable 1.49 GB) | 0 (RssAnon 5.47 GB at 55 s, rising 0.25 GB/s) | 5.47 GB | 0.97 GiB | 1.43 GiB |
| hyb3000 | new, ANON 3000, first come | stopped by hand at 257 s | 92.2 GB at 19k ticks | 2.39 GB | 2.20 GiB | 3.77 GiB |
| small4000 | new, ANON 4000, slabs only (blocks over 1 MiB on files) | write cap at 511 s | 34.2 / 53.0 / -; 80.3 at 46k | 3.09 GB | 3.20 GiB | 3.19 GiB |
| split7000 | new, ANON 7000, SLAB 4000 | guard kill at 600 s | 9.7 / 24.6 / 27.9 | 4.59 GB | 4.43 GiB | 1.41 GiB |
| b5500s2500p | new, ANON 5500, SLAB 2500, PUNCH | stopped by hand at 290 s | 48.9 / - / - | 3.42 GB | 2.92 GiB | 2.15 GiB |
| b6000s4000p | new, ANON 6000, SLAB 4000, PUNCH | vanished at 462 s (compiler and watchdog gone, no exit record) | 10.6 / 24.8 / -; 28.8 at 44k | 4.07 GiB | 3.83 GiB | 1.98 GiB |
| appplan | APK build, ANON 5993, SLAB 4015, PUNCH (the app's plan) | guard kill at 601 s (MemAvailable 1.07 GB) | 9.4 / 24.9 / 37.6; 46.5 at 57k | 4.36 GB | 4.27 GiB | 1.02 GiB |
| a5000s4000 | APK build, ANON 5000, SLAB 4000, PUNCH | guard kill at 635 s (MemAvailable 1.51 GB) | 37.8 / 54.8 / 69.6; 78.9 at 59k | 3.42 GB | 3.84 GiB | 1.44 GiB |
| a4000s2500 | APK build, ANON 4000, SLAB 2500, no PUNCH, guard 1.0 GiB | vanished at 460 s (compiler and watchdog gone, no exit record, 4.7 GB MemAvailable) | 77.5 / 92.5 / -; 94.7 at 41k | 2.46 GiB | 3.52 GiB | 2.70 GiB |

Peak VmHWM was 5.2 to 6.3 GiB in every run, the file heap included (its RSS is
page cache of the heap files).

Measured findings:

1. **The ordinary allocator does not fit on this phone in use.** Anonymous RSS
   grew about 0.25 GB/s and MemAvailable reached the 1.5 GB guard at 55 s, with
   the heap's own accounting showing about 8 GB live by minute 5 in later runs.
2. **The writes are churn, mostly in blocks over 1 MiB.** In 10 min of split7000
   the compiler allocated 70.5 GB of small objects, 86.2 GB of 8 KiB to 1 MiB
   blocks and 152 GB of larger blocks; 143.7 GB of the larger blocks and 74 GB of
   the pooled blocks were freed within 1 s. Live heap stayed about 7.7 to
   8.2 GB until the last phase.
3. **First-come RAM share is worse than useless** (hyb3000): long-lived early
   data filled the budget and went to zram while the scratch blocks still went
   to files at about 360 MB/s.
4. **Giving the RAM share to blocks over 1 MiB first cuts writes about 6.6x up to
   40k ticks** (24.6 to 24.9 GB against 164.2 GB) and runs faster: the RAM-share
   runs reached 40k ticks in 413 to 416 s, the file heap in 556 s. Slabs capped
   at 2,500 MiB (b5500s2500p) or a 1,000 MiB share for large blocks (a5000s4000)
   both wrote 2 to 4 times more than the 6,000/4,000 split.
5. **Punching freed pooled file pages (MADV_REMOVE) made no measurable
   difference** at this split: 24.6 GB without (split7000) and 24.8 GB with
   (b6000s4000p) at 40k ticks; no punch failures were reported.
6. **No RAM-share compile finished.** split7000, appplan and a5000s4000 were all
   stopped by the MemAvailable guard at 57.4k, 56.9k and 58.6k CPU ticks
   (600 to 635 s), each by a drop of about 2.1 GB within 2 s while the
   compiler's own RSS fell and its swap did not grow. The file heap shows the
   same drop at its last phase (5.29 to 3.27 GiB at 1,095 s, then 2.08 GiB,
   81.6k ticks), where its heap goes from about 8 to 12.6 GiB with blocks of up
   to 344 MiB. Inferred: the drop is memory outside the heap's accounting in the
   compiler's last phase (not counted in RSS, so not a heap mapping; perhaps
   DSP-shared buffers), and the RAM share leaves about 2 GB less headroom for it.
   b6000s4000p (44k ticks, 462 s) and a4000s2500 (41k ticks, 460 s, with
   4.7 GB MemAvailable) disappeared together with their watchdog and left no
   exit record. logcat holds no lmkd kill, crash or signal for either; the
   compiler's last lines were QNN graph sequencing, and Samsung's per-process
   swap had just moved 17.6 GB of address space of it (`am_nandswap`). Not
   memory pressure in the a4000s2500 case. Most likely the test method
   (inferred on 2026-12-24, no log of these runs proves it): both were started
   from adb shell, and when Android restarts adbd (USB, network or screen-unlock
   change) init kills adbd's whole process group, so compiler and watchdog die
   together with no exit line and no lmkd entry. The same thing was seen on this
   phone with other long shell runs. An in-app compile is not in that group.
8. **A smaller share does not help.** a4000s2500 (4,000 MiB, slabs 2,500) wrote
   77.5 GB by 20k ticks, close to the file heap's rate (106.4 GB) and 8 times
   the 6,000/4,000 split's, because most long-lived small objects and the scratch
   no longer fit.
7. **At the last phase**, appplan had written 46.5 GB in 600 s; the file heap had
   written 278.8 GB by 1,090 s at the same point. Projected, not measured: the
   app's plan would finish around 650 to 700 s with roughly 55 to 70 GB written,
   if the last phase writes about what the file heap wrote in it (21 GB).

### Output check

The reference compile produced a 2,657,755,360 B context binary, MD5
`008c441ad820bc57266fdb5b033a724a`. **No RAM-share variant produced a binary**,
so byte identity is **not checked**. What is known: the allocator only changes
where the bytes live (anonymous zero pages or new zero-filled files), never the
values returned to the compiler; a difference could only come from the compiler
reading memory it did not write.

### Earlier app run versus shell

The same compile in the app took 2,194 s and wrote 309.7 GB
(notes/2026-12-01-phone-tests-3.md); from the shell with the same allocator
1,196 s and 300.2 GB. The writes match; the time differs by 1.8x for an unknown
reason (the app run also had the copy and CLIP stages and other load before it).

## What changed in the code

- `native/compiler_heap.c`: `QNN_COMPILER_HEAP_ANON_MIB` (anonymous mapping
  budget; unset or 0 = every mapping on files, as before),
  `QNN_COMPILER_HEAP_SLAB_ANON_MIB` (cap for the slab share of that budget),
  `QNN_COMPILER_HEAP_PUNCH=1` (MADV_REMOVE on freed file-backed pooled blocks and
  a kept empty small slab), a one-line summary every 60 s and at exit
  (allocation totals by range, lifetimes of freed blocks, peaks by backing).
  Without the variables the behaviour is the old heap's. Host tests:
  `tests/test_compiler_heap.py`, 10 pass in WSL.
- `ProcIo.kt`, `ConversionReport.kt`, `Converter.kt`: every tool run records
  "Storage I/O of <tool> (<s> s): wrote X GB to storage (write_bytes,
  cancelled_write_bytes), read Y GB" from the app's own `/proc/self/io` before
  and after (a reaped child's counters are added to its parent, so this includes
  the compiler; inferred from the kernel's accounting, **not yet checked on the
  phone**), plus the child's last sample. The report ends with the same line for
  the whole conversion.
- `Converter.heapPlan`: **off by default** (`HEAP_RAM_SHARE = false`), so every
  compile is as before. When switched on, SDXL UNet compiles get ANON = MemTotal
  - 5 GiB (5,993 MiB on this phone) and SLAB = 67 % of it (PUNCH dropped: no
  measured effect); SD1.5, the SDXL VAE and phones with under 512 MiB to spare
  keep everything on files. A compile killed with
  rc 137 (or rc 134 with an allocation failure) is retried with every byte on
  files, and a marker file turns the RAM share off for later compiles; so does an
  app death during such a compile (the attempt marker is still there at the next
  start). Unit tests: `HeapPlanTest`, `ProcIoTest`.
- Added 2026-12-24, not compiled or run yet: `BuildConfig.HEAP_RAM_TEST`, on only
  in a preview built with `-PheapRamTest=true` (docs/BUILD.md). It switches the
  plan on, ignores both marker files and does not retry on files after a kill.

## Not measured

- A RAM-share compile that finishes, in the shell or in the app, and its output
  against the reference binary.
- The in-app conversion with this build (plan off, logging on). The preview was
  rebuilt and installed (`install -r`, data kept; 74 unit tests, 1 skipped), but
  the phone was handed back to its owner before the conversion was started.
- Whether the app's `/proc/self/io` delta includes the compiler's writes.
- The SDXL VAE compiles with a RAM share; phones other than the S25 Ultra.
