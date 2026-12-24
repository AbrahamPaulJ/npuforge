"""zstdpatch (native/zstdpatch.c, vendored zstd 1.5.7): diff/apply round trips on synthetic
files, and the shipped SD1.5 template variants (template/res/*.zst) applied to the shipped
template lib. No model, Android build or device is needed; the template checks skip when the
generated template assets are not present (they are not in source control, docs/BUILD.md).

VariantPatchGuardTest needs no compiler, only python-zstandard: every res/*.zst must apply
to the libqnn_model.so beside it. A re-typed template lib (the per-channel `pcb` one,
docs/PIPELINE.md) shipped with the old variant patches fails here, by name, instead of
every extra-size and 231-token conversion failing on the phone."""
import hashlib
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = Path(os.environ.get("NPUFORGE_SD15_TEMPLATE", ROOT / "app/src/main/assets/template"))

# The shipped SD1.5 template lib, and each variant lib its res/<variant>.zst rebuilds:
# (size in bytes, SHA-256). Sizes are the ones measured on the authoring host
# (notes/2026-12-01-sd15-512x768-231tok.md); each patch also carries zstd's own XXH64
# checksum of its output, which apply verifies.
SHIPPED_LIB = (9_721_072, "cd9e13dbfe897a3307959ee1176e9bbaf323e055be94e59b3b30ad3f22c83943")
VARIANTS = {
    "512x768": (9_723_696, "a8a1ababe1c3baaf4d79eb6f91cd4bd986916e453e41f426b3742faec00b4777"),
    "768x512": (9_721_072, "e7fbe31ccf59fff489a418035b9213cb8fbf5c759ec7ea5db7913d7f0b8cbcc6"),
    "t231": (9_882_136, "90b9a616db4ea06e85307012793cdeaa1fca0552a4784132193fcb97686254ae"),
}

ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class ZstdpatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cc = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
        if not cc:
            raise unittest.SkipTest("a C host compiler is required")
        cls.build = tempfile.TemporaryDirectory(prefix="zstdpatch-tests-")
        cls.addClassCleanup(cls.build.cleanup)
        cls.dir = Path(cls.build.name)
        cls.tool = cls.dir / "zstdpatch"
        # -O1: the amalgamated zstd.c takes about a minute at -O2 and the tests do not need it.
        command = [cc, "-O1", "-std=gnu11", "-Wall", "-Wextra", "-pthread",
                   "-I", str(ROOT / "native/zstd"), str(ROOT / "native/zstdpatch.c"),
                   str(ROOT / "native/zstd/zstd.c"), "-o", str(cls.tool)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=600)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)

    def run_tool(self, *args, ok=True):
        result = subprocess.run([str(self.tool), *map(str, args)], capture_output=True, text=True, timeout=300)
        if ok and result.returncode:
            self.fail(result.stdout + result.stderr)
        return result

    def write(self, name, data):
        path = self.dir / name
        path.write_bytes(data)
        return path

    def roundtrip(self, a, b, level=None):
        base = self.write("a.bin", a)
        new = self.write("b.bin", b)
        patch = self.dir / "b.patch"
        out = self.dir / "b.out"
        for p in (patch, out):
            if p.exists():
                p.unlink()
        self.run_tool("diff", base, new, patch, *([level] if level else []))
        self.run_tool("apply", base, patch, out)
        self.assertEqual(out.read_bytes(), b)
        return patch.read_bytes()

    @staticmethod
    def fixture(seed=1, size=3 << 20):
        rng = random.Random(seed)
        # Weight-like content: runs of repeated small values and random bytes.
        chunks = []
        while sum(map(len, chunks)) < size:
            if rng.random() < 0.5:
                chunks.append(bytes([rng.randrange(256)]) * rng.randrange(16, 4096))
            else:
                chunks.append(rng.randbytes(rng.randrange(16, 4096)))
        return b"".join(chunks)[:size]

    @staticmethod
    def edited(a, seed=2):
        rng = random.Random(seed)
        b = bytearray(a)
        for _ in range(40):  # scattered overwrites
            at = rng.randrange(len(b) - 256)
            b[at:at + 64] = rng.randbytes(64)
        at = rng.randrange(len(b))
        b[at:at] = rng.randbytes(10_000)  # an insertion shifts everything after it
        cut = rng.randrange(len(b) // 2)
        moved = bytes(b[cut:cut + 50_000])  # a block moved to the end
        del b[cut:cut + 50_000]
        return bytes(b) + moved + rng.randbytes(1000)

    def test_apply_of_diff_is_the_new_file(self):
        a = self.fixture()
        b = self.edited(a)
        patch = self.roundtrip(a, b)
        self.assertLess(len(patch), len(b) // 20, "related files make a small patch")
        self.assertEqual(patch[:4], ZSTD_MAGIC)

    def test_round_trips_at_other_levels(self):
        a = self.fixture(seed=3, size=1 << 20)
        b = self.edited(a, seed=4)
        for level in (1, 19):
            self.roundtrip(a, b, level)

    def test_edge_cases_round_trip(self):
        a = self.fixture(seed=5, size=256 << 10)
        cases = {
            "identical": a,
            "unrelated": random.Random(6).randbytes(200_000),
            "one byte": b"x",
            "larger than the base": a + a + b"tail",
            "a prefix of the base": a[:1000],
        }
        for name, b in cases.items():
            with self.subTest(name):
                self.roundtrip(a, b)

    def test_frame_has_content_size_and_checksum(self):
        # Nightmare's applyZstdPatchToBuffer sizes its output from the frame header.
        patch = self.roundtrip(self.fixture(seed=7, size=100_000), self.fixture(seed=8, size=90_000))
        descriptor = patch[4]
        self.assertTrue(descriptor >> 6 or descriptor & 0x20, "content size present")
        self.assertTrue(descriptor & 0x04, "content checksum present")

    def test_apply_against_the_wrong_base_fails_without_output(self):
        a = self.fixture(seed=9, size=500_000)
        b = self.edited(a, seed=10)
        self.roundtrip(a, b)
        wrong = bytearray(a)
        for i in range(0, len(wrong), 997):
            wrong[i] ^= 0x5A
        wrong_base = self.write("wrong.bin", bytes(wrong))
        out = self.dir / "wrong.out"
        result = self.run_tool("apply", wrong_base, self.dir / "b.patch", out, ok=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(out.exists())

    def test_rejects_a_file_that_is_not_a_patch(self):
        base = self.write("base.bin", b"base" * 100)
        bogus = self.write("bogus.patch", b"not a zstd frame at all")
        result = self.run_tool("apply", base, bogus, self.dir / "bogus.out", ok=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.dir / "bogus.out").exists())

    @unittest.skipUnless(shutil.which("zstd"), "zstd CLI not installed")
    def test_interoperates_with_the_zstd_cli(self):
        a = self.fixture(seed=11, size=1 << 20)
        b = self.edited(a, seed=12)
        base = self.write("cli_a.bin", a)
        new = self.write("cli_b.bin", b)
        ours = self.dir / "ours.patch"
        self.run_tool("diff", base, new, ours)
        decoded = self.dir / "cli_decoded.bin"
        subprocess.run(["zstd", "-q", "-d", "-f", "--long=31", f"--patch-from={base}", str(ours),
                        "-o", str(decoded)], check=True, timeout=120)
        self.assertEqual(decoded.read_bytes(), b)
        theirs = self.dir / "theirs.zst"
        subprocess.run(["zstd", "-q", "-f", "-19", "--long=27", f"--patch-from={base}", str(new),
                        "-o", str(theirs)], check=True, timeout=120)
        out = self.dir / "theirs.out"
        self.run_tool("apply", base, theirs, out)
        self.assertEqual(out.read_bytes(), b)

    def test_shipped_variant_patches_rebuild_the_measured_libs(self):
        lib = TEMPLATE / "libqnn_model.so"
        res = TEMPLATE / "res"
        if not lib.is_file() or not res.is_dir():
            self.skipTest(f"generated SD1.5 template assets not present in {TEMPLATE}")
        self.assertEqual((lib.stat().st_size, sha256(lib)), SHIPPED_LIB,
                         "not the measured template lib: a new lib (for example a pcb re-type) needs its "
                         "res/*.zst re-diffed and SHIPPED_LIB and VARIANTS updated here")
        shipped = sorted(p.stem for p in res.glob("*.zst"))
        self.assertEqual(shipped, sorted(VARIANTS))
        for variant, expected in VARIANTS.items():
            with self.subTest(variant):
                out = self.dir / f"libqnn_model_{variant}.so"
                self.run_tool("apply", lib, res / f"{variant}.zst", out)
                self.assertEqual((out.stat().st_size, sha256(out)), expected)
                out.unlink()


class VariantPatchGuardTest(unittest.TestCase):
    """Hash-free: the variant patches must match whatever lib sits beside them."""

    def test_every_variant_patch_applies_to_the_lib_beside_it(self):
        try:
            import zstandard
        except ImportError:
            self.skipTest("python-zstandard not installed")
        lib = TEMPLATE / "libqnn_model.so"
        res = TEMPLATE / "res"
        if not lib.is_file() or not res.is_dir():
            self.skipTest(f"generated SD1.5 template assets not present in {TEMPLATE}")
        patches = sorted(res.glob("*.zst"))
        self.assertTrue(patches, f"no variant patches in {res}")
        base = zstandard.ZstdCompressionDict(lib.read_bytes(), dict_type=zstandard.DICT_TYPE_RAWCONTENT)
        for patch in patches:
            with self.subTest(patch.name):
                data = patch.read_bytes()
                self.assertEqual(data[:4], ZSTD_MAGIC)
                self.assertTrue(data[4] & 0x04, "the patch must carry a content checksum")
                # libzstd verifies the frame's XXH64 content checksum: the wrong base fails here.
                decoder = zstandard.ZstdDecompressor(dict_data=base, max_window_size=1 << 31)
                try:
                    out = decoder.decompress(data)
                except zstandard.ZstdError as error:
                    self.fail(f"res/{patch.name} does not apply to {lib.name} ({error}): a new template lib "
                              "needs every variant re-typed the same way, rebuilt and re-diffed")
                self.assertGreater(len(out), len(data))


if __name__ == "__main__":
    unittest.main()
