"""A LoRA trained on a 4-channel UNet, baked into a 9-channel inpaint checkpoint.

Its conv_in delta is 4 input channels wide and the inpaint conv_in is 9: both
tplconv --lora and the Python reference (tools/lora_merge.py) add it to the
leading (latent) channels 0..3 and leave the mask channels 4..8 bit for bit as
they are, a -0.0 included. Any other shape mismatch still stops the merge.

The Python checks run anywhere with numpy and safetensors; the native ones need
a C++ host compiler (Linux and CI) and skip without one."""
import contextlib
import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from lora_merge import merge
from tpl_recipe_bin import main as write_recipe

U = "model.diffusion_model."
CONV = U + "input_blocks.0.0.weight"           # conv_in
RESNET = U + "input_blocks.1.0.in_layers.2.weight"  # down_blocks_0_resnets_0_conv1
STRENGTH, ALPHA, RANK = 0.75, 1.5, 2
SCALE = np.float32(STRENGTH * ALPHA / RANK)     # 0.5625, exact in float32


def base_weight(index=0):
    shape = (3, 9, 3, 3)
    weight = ((np.arange(np.prod(shape), dtype=np.float32) % 13 - 6) / 7 + index / 16)
    weight = weight.reshape(shape).astype(np.float16)
    # Signed zeros in a mask channel: `+ 0.0` would turn them into +0.0.
    weight[:, 5, 1, 1] = np.float16(-0.0)
    weight[0, 5, 0, 2] = np.float16(-0.0)
    return weight


def adapter(module, down_shape=(RANK, 4, 3, 3), outputs=3):
    down = ((np.arange(np.prod(down_shape), dtype=np.float32) % 11 - 5) / 31)
    down = down.reshape(down_shape).astype(np.float16)
    up = (np.array([0.37, -0.21, 0.13, 0.41, -0.29, 0.17, 0.23, -0.11, 0.07, 0.31],
                   dtype=np.float32)[:outputs * RANK]).reshape(outputs, RANK, 1, 1).astype(np.float16)
    return {module + ".lora_down.weight": down,
            module + ".lora_up.weight": up,
            module + ".alpha": np.array(ALPHA, dtype=np.float16)}


def expected_leading(weight, lora, module):
    """fp16(W[:, :4] + scale * (up @ down)), the rank-2 sum written out in float32."""
    down = lora[module + ".lora_down.weight"].astype(np.float32).reshape(RANK, -1)
    up = lora[module + ".lora_up.weight"].astype(np.float32).reshape(-1, RANK)
    delta = np.empty((up.shape[0], down.shape[1]), dtype=np.float32)
    for output in range(up.shape[0]):
        for column in range(down.shape[1]):
            delta[output, column] = np.float32(
                np.float32(up[output, 0] * down[0, column])
                + np.float32(up[output, 1] * down[1, column]))
    leading = weight[:, :4].astype(np.float32) + SCALE * delta.reshape(weight[:, :4].shape)
    return leading.astype(np.float16)


def recipes_for(key, shape):
    perm = [2, 3, 1, 0]
    dims = [shape[axis] for axis in perm]
    return [dict(binvar=f"{prefix}_{key}", source=key, rule=rule, dims=dims, perm=perm,
                 axis=len(dims) - 1)
            for rule, prefix in (("float32", "float"), ("i8_axis", "quant"))]


def read_pack(path):
    data = path.read_bytes()
    if data[:8] != b"TPLPACK1":
        raise AssertionError("bad pack magic")
    count = struct.unpack_from("<I", data, 8)[0]
    position, entries = 12, {}
    for _ in range(count):
        size = struct.unpack_from("<H", data, position)[0]
        position += 2
        name = data[position:position + size].decode()
        position += size
        pairs = struct.unpack_from("<I", data, position)[0]
        position += 4 + 8 * pairs
        offset, size = struct.unpack_from("<QQ", data, position)
        position += 16
        entries[name] = data[offset:offset + size]
    return entries


class InpaintConvInLoraTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = tempfile.TemporaryDirectory(prefix="inpaint-lora-test-")
        cls.addClassCleanup(cls.build.cleanup)
        cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        cls.binary = None
        if cxx:
            cls.binary = Path(cls.build.name) / "tplconv"
            subprocess.run([cxx, "-O2", "-std=c++17", "-ffp-contract=off",
                            str(ROOT / "native/tplconv.cpp"), "-o", str(cls.binary)],
                           check=True, capture_output=True, text=True, timeout=120)

    def need_native(self):
        if self.binary is None:
            self.skipTest("a C++ host compiler is required (runs on Linux and in CI)")

    def python_merge(self, directory, base, lora):
        save_file(base, str(directory / "base.safetensors"))
        save_file(lora, str(directory / "adapter.safetensors"))
        with contextlib.redirect_stdout(io.StringIO()):
            return merge(str(directory / "base.safetensors"),
                         str(directory / "adapter.safetensors"), STRENGTH)

    def native(self, directory, base, lora, recipes, name):
        checkpoint = directory / f"{name}.safetensors"
        save_file(base, str(checkpoint))
        recipe_json = directory / "recipe.json"
        recipe_json.write_text(json.dumps({"entries": recipes}))
        recipe = directory / "recipe.bin"
        with contextlib.redirect_stdout(io.StringIO()):
            write_recipe(str(recipe_json), str(recipe))
        template = directory / "template.pack"
        template.write_bytes(b"TPLPACK1" + struct.pack("<I", 0))
        output = directory / f"{name}.pack"
        command = [str(self.binary), str(recipe), str(template), str(checkpoint), str(output)]
        if lora is not None:
            path = directory / f"{name}-adapter.safetensors"
            save_file(lora, str(path))
            command += ["--lora", f"{path}:{STRENGTH}"]
        return subprocess.run(command, capture_output=True, text=True, timeout=30), output

    def test_python_adds_the_delta_to_channels_0_to_3_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = {CONV: base_weight()}
            lora = adapter("lora_unet_conv_in")
            merged = self.python_merge(Path(tmp), base, lora)[CONV]
            self.assertEqual(merged.dtype, np.float16)
            self.assertEqual(merged.shape, (3, 9, 3, 3))
            np.testing.assert_array_equal(
                merged[:, :4].view(np.uint16),
                expected_leading(base[CONV], lora, "lora_unet_conv_in").view(np.uint16))
            # Bit for bit, so the -0.0 entries of channel 5 are checked as -0.0.
            np.testing.assert_array_equal(merged[:, 4:].view(np.uint16),
                                          base[CONV][:, 4:].view(np.uint16))
            self.assertTrue(np.signbit(merged[:, 5, 1, 1]).all())
            self.assertFalse(np.array_equal(merged[:, :4], base[CONV][:, :4]))

    def test_native_pack_matches_the_python_merge_byte_for_byte(self):
        self.need_native()
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            base = {CONV: base_weight()}
            lora = adapter("lora_unet_conv_in")
            recipes = recipes_for(CONV, base[CONV].shape)
            result, actual = self.native(directory, base, lora, recipes, "lora")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("1 UNet modules matched", result.stderr)
            merged = self.python_merge(directory, base, lora)
            result, reference = self.native(directory, {CONV: merged[CONV]}, None, recipes, "reference")
            self.assertEqual(result.returncode, 0, result.stderr)
            # Float32 and quantized entries: weights and scales.
            self.assertEqual(actual.read_bytes(), reference.read_bytes())

            # And against the definition, not only the other implementation.
            expected = base[CONV].copy()
            expected[:, :4] = expected_leading(base[CONV], lora, "lora_unet_conv_in")
            packed = read_pack(actual)[f"float_{CONV}"]
            self.assertEqual(packed, expected.astype(np.float32).transpose(2, 3, 1, 0).tobytes())
            unpacked = np.frombuffer(packed, dtype=np.float32).reshape(3, 3, 9, 3).transpose(3, 2, 0, 1)
            self.assertTrue(np.signbit(unpacked[:, 5, 1, 1]).all())

    def mismatches(self):
        """(name, base, adapter): every one must still stop both merges."""
        return [
            # The leading-channel rule is conv_in's only, never another 9-wide conv.
            ("widened delta on a ResNet conv", {RESNET: base_weight(1)},
             adapter("lora_unet_down_blocks_0_resnets_0_conv1")),
            ("delta with a different output size", {CONV: base_weight()},
             adapter("lora_unet_conv_in", outputs=5)),
            ("1x1 delta against the 3x3 conv_in", {CONV: base_weight()},
             adapter("lora_unet_conv_in", down_shape=(RANK, 36, 1, 1))),
        ]

    def test_python_still_refuses_other_shape_mismatches(self):
        for name, base, lora in self.mismatches():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(SystemExit, "!= weight"):
                    self.python_merge(Path(tmp), base, lora)

    def test_native_still_refuses_other_shape_mismatches(self):
        self.need_native()
        for name, base, lora in self.mismatches():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                key = next(iter(base))
                result, _ = self.native(Path(tmp), base, lora, recipes_for(key, base[key].shape), "bad")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("does not fit weight", result.stderr)


if __name__ == "__main__":
    unittest.main()
