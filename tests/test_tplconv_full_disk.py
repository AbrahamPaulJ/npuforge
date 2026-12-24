"""tplconv when the pack cannot be written (a full disk).

Before 2026-12-24 no fwrite of the pack was checked. On a full file system the large direct writes
failed, stdio dropped their bytes, the next seek succeeded and the closing ftruncate() stretched the
file to its full size: exit status 0 and a pack whose later weights were zero. The app and the PC kit
only ask for a pack that is not empty, so they compiled it. Three cases:

- a preloaded fwrite that reports ENOSPC once a byte budget is spent, while seeks and the truncate
  still work, as on a real full file system. Before the fix: exit status 0 and a full-size pack;
- the same preload with a budget that is never reached: the pack is complete (the control);
- /dev/full as the output, where every write fails. Before the fix the tool stopped there by
  accident, on "seek failed", without naming the write.

Needs Linux, a C and a C++ host compiler (runs in CI); skipped elsewhere."""
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

SHIM = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

/* An fwrite that runs out of space: once FULL_AFTER bytes went to files other than the standard
   streams, every further write fails with ENOSPC and writes nothing. */
size_t fwrite(const void* p, size_t size, size_t count, FILE* f) {
    static size_t (*real)(const void*, size_t, size_t, FILE*);
    static long long left = -1;
    if (!real) {
        const char* v = getenv("FULL_AFTER");
        real = (size_t (*)(const void*, size_t, size_t, FILE*))dlsym(RTLD_NEXT, "fwrite");
        left = v ? atoll(v) : -1;
    }
    if (left < 0 || f == stderr || f == stdout) return real(p, size, count, f);
    if ((long long)(size * count) > left) {
        left = 0;
        errno = ENOSPC;
        return 0;
    }
    left -= (long long)(size * count);
    return real(p, size, count, f);
}
"""

SMALL, LARGE = 16, 1 << 16  # float32 values: 64 bytes, then 256 KiB (a direct write past stdio's buffer)


@unittest.skipUnless(sys.platform.startswith("linux"), "requires Linux (LD_PRELOAD, /dev/full)")
class TplconvFullDiskTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
        cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if not cc or not cxx:
            raise unittest.SkipTest("C and C++ host compilers are required")
        cls.directory = tempfile.TemporaryDirectory(prefix="tplconv-full-disk-")
        cls.addClassCleanup(cls.directory.cleanup)
        cls.work = Path(cls.directory.name)
        cls.native = cls.work / "tplconv"
        cls.shim = cls.work / "libfull.so"
        (cls.work / "full.c").write_text(SHIM)
        for command in (
            [cxx, "-O2", "-std=c++17", "-ffp-contract=off", str(ROOT / "native/tplconv.cpp"), "-o", str(cls.native)],
            [cc, "-O2", "-fPIC", "-shared", str(cls.work / "full.c"), "-ldl", "-o", str(cls.shim)],
        ):
            result = subprocess.run(command, capture_output=True, text=True, timeout=300)
            if result.returncode:
                raise RuntimeError(result.stdout + result.stderr)

        cls.small = struct.pack("<%df" % SMALL, *[float(i) for i in range(SMALL)])
        cls.large = struct.pack("<%df" % LARGE, *[float(i % 251) - 125.0 for i in range(LARGE)])
        header = json.dumps({
            "first_stage_model.small": {"dtype": "F32", "shape": [SMALL], "data_offsets": [0, len(cls.small)]},
            "first_stage_model.large": {"dtype": "F32", "shape": [LARGE],
                                        "data_offsets": [len(cls.small), len(cls.small) + len(cls.large)]},
        }).encode()
        cls.checkpoint = cls.work / "input.safetensors"
        cls.checkpoint.write_bytes(struct.pack("<Q", len(header)) + header + cls.small + cls.large)
        recipe = cls.work / "recipe.json"
        recipe.write_text(json.dumps({"entries": [
            {"binvar": "small", "source": "first_stage_model.small", "rule": "float32", "dims": [SMALL], "perm": [0]},
            {"binvar": "large", "source": "first_stage_model.large", "rule": "float32", "dims": [LARGE], "perm": [0]},
        ]}))
        subprocess.run([sys.executable, str(ROOT / "tools/tpl_recipe_bin.py"), str(recipe),
                        str(cls.work / "recipe.bin")], check=True, capture_output=True)
        cls.template = cls.work / "template.pack"
        cls.template.write_bytes(b"TPLPACK1" + struct.pack("<I", 0))

    def convert(self, output, full_after=None):
        environment = dict(os.environ, LC_ALL="C")
        if full_after is not None:
            environment.update(LD_PRELOAD=str(self.shim), FULL_AFTER=str(full_after))
        return subprocess.run([str(self.native), str(self.work / "recipe.bin"), str(self.template),
                               str(self.checkpoint), str(output)],
                              env=environment, capture_output=True, text=True, timeout=60)

    def test_the_preload_passes_writes_below_its_budget(self):
        output = self.work / "control.pack"
        result = self.convert(output, full_after=1 << 30)
        self.assertEqual(result.returncode, 0, result.stderr)
        blob = output.read_bytes()
        self.assertEqual(blob[:12], b"TPLPACK1" + struct.pack("<I", 2))
        # The last entry ends the file: 256 KiB is a multiple of the 64-byte alignment.
        self.assertEqual(blob[-len(self.large):], self.large)

    def test_a_write_that_runs_out_of_space_fails_the_tool(self):
        complete = self.work / "complete.pack"
        self.assertEqual(self.convert(complete).returncode, 0)
        output = self.work / "full.pack"
        # Room for the header and the 64-byte entry, not for the 256 KiB one.
        result = self.convert(output, full_after=4096)
        self.assertNotEqual(result.returncode, 0, "a pack with unwritten weights was reported as written")
        self.assertIn("cannot write", result.stderr)
        self.assertIn("No space left on device", result.stderr)
        self.assertNotIn("wrote ", result.stderr)
        # What is left behind is not mistaken for the pack: it stops before the entry that failed.
        self.assertLess(output.stat().st_size, complete.stat().st_size)

    @unittest.skipUnless(os.path.exists("/dev/full"), "requires /dev/full")
    def test_dev_full_is_reported_as_a_failed_write(self):
        result = self.convert("/dev/full")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot write /dev/full", result.stderr)
        self.assertIn("No space left on device", result.stderr)


if __name__ == "__main__":
    unittest.main()
