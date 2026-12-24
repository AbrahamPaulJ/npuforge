"""Exercise actual native VAE pack bytes, including IEEE half rounding and layout."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class FloatWeightsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.work = Path(cls.directory.name)
        cls.native = cls.work / "tplconv"
        subprocess.run(["c++", "-O2", "-std=c++17", "-ffp-contract=off",
                        str(ROOT / "native/tplconv.cpp"), "-o", str(cls.native)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def convert(self, values, shape, dtype, rule, dims, perm, truncate=0, axis=None):
        if dtype == "BF16":
            words = [struct.unpack("<I", struct.pack("<f", value))[0] for value in values]
            self.assertTrue(all(word & 0xffff == 0 for word in words),
                            "BF16 test values must be exactly representable")
            data = struct.pack("<" + "H" * len(words), *(word >> 16 for word in words))
        else:
            code = {"F16": "e", "F32": "f", "F64": "d"}[dtype]
            data = struct.pack("<" + code * len(values), *values)
        header = json.dumps({"first_stage_model.weight": {
            "dtype": dtype, "shape": shape, "data_offsets": [0, len(data)]}}).encode()
        checkpoint = self.work / "input.safetensors"
        checkpoint.write_bytes(struct.pack("<Q", len(header)) + header + data)
        if truncate:
            checkpoint.write_bytes(checkpoint.read_bytes()[:-truncate])
        recipe = self.work / "recipe.json"
        entry = {"binvar": "vae_weight", "source": "first_stage_model.weight",
                 "rule": rule, "dims": dims, "perm": perm}
        if axis is not None:
            entry["axis"] = axis
        recipe.write_text(json.dumps({"entries": [entry]}))
        subprocess.run(["python3", str(ROOT / "tools/tpl_recipe_bin.py"),
                        str(recipe), str(self.work / "recipe.bin")], check=True,
                       capture_output=True)
        template = self.work / "template.pack"
        template.write_bytes(b"TPLPACK1" + struct.pack("<I", 0))
        output = self.work / "output.pack"
        result = subprocess.run([str(self.native), str(self.work / "recipe.bin"),
                                 str(template), str(checkpoint), str(output)],
                                capture_output=True, text=True)
        if result.returncode:
            return result, None
        blob = output.read_bytes()
        self.assertEqual(blob[:12], b"TPLPACK1" + struct.pack("<I", 1))
        length = struct.unpack_from("<H", blob, 12)[0]
        pos = 14 + length
        pairs, offset, size = struct.unpack_from("<IQQ", blob, pos)
        self.assertEqual(pairs, 0, "floating weights must not carry quantization scales")
        return result, blob[offset:offset + size]

    def test_fp32_to_fp16_ieee_rounding(self):
        values = [0.0, -0.0, 2**-25, 3*2**-25, 2**-14, 65504.0,
                  1 + 2**-11, 1 + 3*2**-11, -1 - 2**-11, -1 - 3*2**-11]
        result, actual = self.convert(values, [10], "F32", "float16", [10], [0])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(actual, struct.pack("<10e", *values))

    def test_fp16_conv_weight_to_fp32_hwio(self):
        values = list(range(-8, 8))
        result, actual = self.convert(values, [2, 2, 2, 2], "F16", "float32",
                                      [2, 2, 2, 2], [2, 3, 1, 0])
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = [values[((o*2 + i)*2 + h)*2 + w]
                    for h in range(2) for w in range(2)
                    for i in range(2) for o in range(2)]
        self.assertEqual(actual, struct.pack("<16f", *expected))

    def test_bf16_expands_exactly_to_fp32_including_full_exponent_range(self):
        values = [0.0, -0.0, 2**-133, -2**-133, 2**-126, 1 + 2**-7,
                  -(1 + 2**-7), 2**127, (2 - 2**-7) * 2**127]
        result, actual = self.convert(values, [len(values)], "BF16", "float32",
                                      [len(values)], [0])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(actual, struct.pack("<" + "f" * len(values), *values))

    def test_bf16_vae_weights_match_fp32_control_for_both_output_precisions(self):
        values = [0.0, -0.0, 2**-24, -2**-24, 2**-14, 65280.0,
                  1 + 2**-7, -(1 + 2**-7)]
        for output in ("float16", "float32"):
            with self.subTest(output=output):
                result, actual = self.convert(values, [2, 2, 1, 2], "BF16", output,
                                              [1, 2, 2, 2], [2, 3, 1, 0])
                self.assertEqual(result.returncode, 0, result.stderr)
                result, reference = self.convert(values, [2, 2, 1, 2], "F32", output,
                                                 [1, 2, 2, 2], [2, 3, 1, 0])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(actual, reference)

    def test_f64_reads_as_nearest_f32_for_both_output_precisions(self):
        # CivitAI SD1.5 files can mix in F64 tensors: each value is rounded to the
        # nearest float32 first, so the pack equals one made from F32 storage.
        values = [0.1, 1 + 2**-30, 65504.0, -3.0e-8]
        narrowed = [struct.unpack("<f", struct.pack("<f", value))[0] for value in values]
        self.assertNotEqual(narrowed, values, "the fixture must need rounding")
        for output in ("float16", "float32"):
            with self.subTest(output=output):
                result, actual = self.convert(values, [len(values)], "F64", output,
                                              [len(values)], [0])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("1 F64 tensors read as float32", result.stderr)
                result, reference = self.convert(narrowed, [len(values)], "F32", output,
                                                 [len(values)], [0])
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(actual, reference)

    def test_f64_beyond_float32_range_fails_as_non_finite(self):
        edge = 2.0**128 - 2.0**103  # halfway from the largest float32 to 2**128: rounds to inf
        for value in (1e300, edge, -edge):
            with self.subTest(value=value):
                result, _ = self.convert([value], [1], "F64", "float32", [1], [0])
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("non-finite", result.stderr)
        # The int8 rule (UNet weights) has no non-finite check of its own: the F64
        # read itself must refuse, or the inf would be quantized silently.
        result, _ = self.convert([1.0, 1e300], [2], "F64", "i8_axis", [2], [0], axis=0)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("beyond float32 range", result.stderr)
        below = edge - 2.0**75  # the next double down rounds to the largest float32
        result, actual = self.convert([below, -below], [2], "F64", "float32", [2], [0])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(actual, struct.pack("<2I", 0x7f7fffff, 0xff7fffff))

    def test_attention_squeezes_only_trailing_singletons(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        result, actual = self.convert(values, [2, 3, 1, 1], "F32", "float16",
                                      [3, 2], [1, 0])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(actual, struct.pack("<6e", 1, 4, 2, 5, 3, 6))
        result, _ = self.convert(values, [2, 1, 1, 3], "F32", "float16",
                                 [3, 2], [1, 0])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("rank", result.stderr)

    def test_invalid_floating_weights_fail_conversion(self):
        for value, rule in [(float("nan"), "float16"), (65536.0, "float16"),
                            (float("inf"), "float32")]:
            with self.subTest(value=value, rule=rule):
                result, _ = self.convert([value], [1], "F32", rule, [1], [0])
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("non-finite", result.stderr)

    def test_truncated_checkpoint_fails_before_reading_tensor(self):
        result, _ = self.convert([1.0, 2.0], [2], "F32", "float16", [2], [0], truncate=4)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("tensor data exceeds checkpoint", result.stderr)


if __name__ == "__main__":
    unittest.main()
