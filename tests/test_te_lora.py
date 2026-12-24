"""Text-encoder LoRA: native componentconv against the Python reference, byte for byte.

The reference (tools/te_lora_merge.py) writes a merged checkpoint; converting it with no
LoRA must give the same bytes as converting the base checkpoint with --lora. The real-name
tests use the actual SD1.5 / SDXL CLIP checkpoint keys and kohya module names and shapes,
with synthetic values.
"""
import contextlib
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import te_lora_merge  # noqa: E402

FLAGS = ["-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-fno-fast-math", "-ffp-contract=off"]
SD15 = "cond_stage_model.transformer.text_model."
CLIP_L = "conditioner.embedders.0.transformer.text_model."
CLIP_G = "conditioner.embedders.1.model."
HF_MEMBERS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "mlp.fc1", "mlp.fc2"]
KOHYA_MEMBERS = [m.replace(".", "_") for m in HF_MEMBERS]


def bfloat16_bits(values):
    """Exact BF16 fixtures: keep the top 16 bits of each float32."""
    return (np.asarray(values, np.float32).view(np.uint32) >> 16).astype("<u2")


def save(path, tensors, payload=True):
    """{name: (dtype, shape, array or None)}; BF16 arrays are uint16 bit patterns."""
    header, data = {}, bytearray()
    for name, (dtype, shape, values) in tensors.items():
        raw = b""
        if payload and values is not None:
            kind = {"F16": "<f2", "F32": "<f4", "BF16": "<u2", "F64": "<f8"}[dtype]
            raw = np.asarray(values).astype(kind).tobytes()
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    Path(path).write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(data))


def string(value):
    data = value.encode()
    return struct.pack("<H", len(data)) + data


class Recipe:
    """One-file CLIPRCP1 recipe; each rule gets its own output range."""

    def __init__(self):
        self.rules, self.size, self.exposed = [], 0, {}

    def add(self, name, shape, *, encoding=0, flags=0, rows=None, source_row=0, multiplier=1.0):
        source_rows, source_cols = (shape[0], 1) if len(shape) == 1 else shape
        rows = rows if rows is not None else source_rows
        out_rows, out_cols = (source_cols, rows) if flags & 1 else (rows, source_cols)
        offset = self.size
        self.size += out_rows * out_cols * (4 if encoding == 0 else 2 if encoding == 1 else 1)
        alpha = self.size
        self.size += out_rows * (4 if encoding == 2 else 8 if encoding == 3 else 0)
        self.rules.append(struct.pack("<BBBBQQIIIIIf", 0, encoding, flags, len(shape), offset, alpha,
                                      out_rows, out_cols, source_rows, source_cols, source_row, multiplier)
                          + string(name))
        return offset

    def expose(self, name, shape):
        """An FP32 copy of the whole tensor: the merged values appear verbatim."""
        self.exposed[name] = (self.add(name, shape), int(np.prod(shape)))

    def write(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "clip_recipe.bin").write_bytes(
            b"CLIPRCP1" + struct.pack("<I", 1) + string("out.bin") + struct.pack("<QI", self.size, 0)
            + struct.pack("<I", len(self.rules)) + b"".join(self.rules))
        return directory / "clip_recipe.bin"


def clip_tensors(prefix, layers, width, ff, dtype, values, openclip=False):
    """Checkpoint CLIP tensors with the real key layout; `values(shape)` makes the data."""
    out = {}
    def put(name, shape):
        out[prefix + name] = (dtype, shape, None if values is None else values(shape))
    for i in range(layers):
        if openclip:
            base = f"transformer.resblocks.{i}."
            put(base + "attn.in_proj_weight", [3 * width, width])
            put(base + "attn.in_proj_bias", [3 * width])
            put(base + "attn.out_proj.weight", [width, width])
            put(base + "attn.out_proj.bias", [width])
            for norm in ("ln_1", "ln_2"):
                put(base + norm + ".weight", [width])
                put(base + norm + ".bias", [width])
            put(base + "mlp.c_fc.weight", [ff, width])
            put(base + "mlp.c_fc.bias", [ff])
            put(base + "mlp.c_proj.weight", [width, ff])
            put(base + "mlp.c_proj.bias", [width])
        else:
            base = f"encoder.layers.{i}."
            for member in HF_MEMBERS[:4]:
                put(base + member + ".weight", [width, width])
                put(base + member + ".bias", [width])
            for norm in ("layer_norm1", "layer_norm2"):
                put(base + norm + ".weight", [width])
                put(base + norm + ".bias", [width])
            put(base + "mlp.fc1.weight", [ff, width])
            put(base + "mlp.fc1.bias", [ff])
            put(base + "mlp.fc2.weight", [width, ff])
            put(base + "mlp.fc2.bias", [width])
    if openclip:
        put("ln_final.weight", [width])
        put("ln_final.bias", [width])
        put("text_projection", [width, width])
        put("positional_embedding", [77, width])
    else:
        put("final_layer_norm.weight", [width])
        put("final_layer_norm.bias", [width])
        put("embeddings.position_embedding.weight", [77, width])
    return out


def kohya_modules(prefix, layers, width, ff, rank, rng, dtype="F16", alpha=None):
    """A kohya text-encoder adapter: {name: (dtype, shape, values)} for every module."""
    out = {}
    for i in range(layers):
        for member in KOHYA_MEMBERS:
            module = f"{prefix}text_model_encoder_layers_{i}_{member}"
            rows = ff if member == "mlp_fc1" else width
            cols = ff if member == "mlp_fc2" else width
            out[module + ".lora_down.weight"] = (dtype, [rank, cols], rng.normal(0, 0.3, (rank, cols)))
            out[module + ".lora_up.weight"] = (dtype, [rows, rank], rng.normal(0, 0.3, (rows, rank)))
            if alpha is not None:
                out[module + ".alpha"] = (dtype, [], np.array(alpha))
    return out


class TextEncoderLoraTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.build = tempfile.TemporaryDirectory()
        build = Path(cls.build.name)
        cls.binary = build / "componentconv"
        subprocess.run(["c++", *FLAGS, str(ROOT / "native/componentconv.cpp"), "-o", str(cls.binary)], check=True)
        probe = build / "te_probe.cpp"
        # Prints the native key map: checkpoint key, module, first row, rows, scale.
        probe.write_text(
            "#define main componentconv_main\n"
            f"#include {json.dumps(str(ROOT / 'native/componentconv.cpp'))}\n"
            "#undef main\n"
            "#include <fstream>\n"
            "int main(int argc, char** argv) {\n"
            "  try {\n"
            "    Checkpoint checkpoint(argv[1]);\n"
            "    std::vector<std::string> sources;\n"
            "    std::ifstream list(argv[2]);\n"
            "    for (std::string line; std::getline(list, line);) if (!line.empty()) sources.push_back(line);\n"
            "    std::sort(sources.begin(), sources.end());\n"
            "    TextLoras loras;\n"
            "    for (int i = 3; i < argc; ++i) loras.add(argv[i], checkpoint, sources);\n"
            "    for (const auto& key : sources) {\n"
            "      auto found = loras.byKey.find(key);\n"
            "      if (found == loras.byKey.end()) continue;\n"
            "      for (const auto& mod : found->second)\n"
            "        std::printf(\"MAP %s %s %llu %llu %.9g\\n\", key.c_str(), mod.module.c_str(),\n"
            "                    (unsigned long long)mod.row, (unsigned long long)mod.rows, mod.scale);\n"
            "    }\n"
            "  } catch (const std::exception& e) { std::fprintf(stderr, \"%s\\n\", e.what()); return 1; }\n"
            "}\n")
        cls.probe = build / "te_probe"
        subprocess.run(["c++", *FLAGS, "-Wno-unused-function", str(probe), "-o", str(cls.probe)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.build.cleanup()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.work = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def native(self, recipe_dir, checkpoint, out, *loras):
        args = [str(self.binary), str(recipe_dir), str(checkpoint), str(out)]
        for spec in loras:
            args += ["--lora", str(spec)]
        return subprocess.run(args, capture_output=True, text=True)

    def reference(self, checkpoint, specs, out, recipe):
        with contextlib.redirect_stdout(io.StringIO()) as log:
            merged = te_lora_merge.merge(str(checkpoint), [str(s) for s in specs], str(out), str(recipe))
        return merged, log.getvalue()

    def assert_reference_identity(self, recipe, checkpoint, specs, sources_dtype):
        """native(base, --lora) == native(reference-merged) byte for byte; returns both."""
        merged_ckpt = self.work / "merged.safetensors"
        merged, log = self.reference(checkpoint, specs, merged_ckpt, recipe.write(self.work / "recipe"))
        with_lora = self.native(self.work / "recipe", checkpoint, self.work / "a", *specs)
        self.assertEqual(with_lora.returncode, 0, with_lora.stderr)
        plain = self.native(self.work / "recipe", merged_ckpt, self.work / "b")
        self.assertEqual(plain.returncode, 0, plain.stderr)
        base = self.native(self.work / "recipe", checkpoint, self.work / "c")
        self.assertEqual(base.returncode, 0, base.stderr)
        native_bytes = (self.work / "a/out.bin").read_bytes()
        self.assertEqual(native_bytes, (self.work / "b/out.bin").read_bytes())
        self.assertNotEqual(native_bytes, (self.work / "c/out.bin").read_bytes())
        # The exposed FP32 copies hold the merged weights themselves.
        for name, (offset, count) in recipe.exposed.items():
            if name not in merged:
                continue
            values = merged[name]
            if sources_dtype[name] == "BF16":
                values = (values.astype(np.uint32) << 16).view(np.float32)
            self.assertEqual(native_bytes[offset:offset + 4 * count], values.astype("<f4").tobytes(), name)
        return merged, log, with_lora.stdout

    def test_synthetic_clips_match_reference_for_every_dtype_and_encoding(self):
        rng = np.random.default_rng(7)
        normal = lambda shape: rng.normal(0, 0.5, shape)
        tensors = {}
        tensors.update(clip_tensors(SD15, 2, 8, 16, "F16", normal))
        tensors.update(clip_tensors(CLIP_L, 2, 8, 16, "F32", normal))
        tensors.update(clip_tensors(CLIP_G, 2, 12, 24, "BF16", lambda s: bfloat16_bits(normal(s)), openclip=True))
        checkpoint = self.work / "base.safetensors"
        save(checkpoint, tensors)

        recipe = Recipe()
        cycle = [dict(encoding=1, flags=2), dict(encoding=2), dict(encoding=3), dict(encoding=0, flags=4),
                 dict(encoding=1, flags=1), dict(encoding=0, multiplier=0.125)]
        for n, (name, (dtype, shape, _)) in enumerate(sorted(tensors.items())):
            if name.endswith("in_proj_weight"):
                third = shape[0] // 3
                for part in range(3):  # the real CLIP-G recipe slices fused q/k/v by rows
                    recipe.add(name, shape, encoding=2, rows=third, source_row=part * third)
            elif len(shape) == 2:
                recipe.add(name, shape, **cycle[n % len(cycle)])
            else:
                recipe.add(name, shape, encoding=n % 2)
            recipe.expose(name, shape)

        first = self.work / "first.safetensors"
        adapter = {}
        adapter.update(kohya_modules("lora_te_", 2, 8, 16, 4, rng, alpha=2.0))
        adapter.update(kohya_modules("lora_te1_", 2, 8, 16, 4, rng, alpha=2.0))
        adapter.update(kohya_modules("lora_te2_", 2, 12, 24, 4, rng, alpha=2.0))
        adapter["lora_unet_down_blocks_0_attentions_0_proj_in.lora_down.weight"] = ("F16", [1, 2], np.ones((1, 2)))
        save(first, adapter)
        # Second adapter: F32, no alpha (alpha = rank), part of the modules, plus a layer the
        # checkpoint lacks and a DoRA extra; both must warn without failing.
        second = self.work / "second.safetensors"
        extra = kohya_modules("lora_te2_", 3, 12, 24, 2, rng, dtype="F32")
        extra.update({k: v for k, v in kohya_modules("lora_te_", 1, 8, 16, 2, rng, dtype="F32").items()
                      if "self_attn_k_proj" in k or "mlp_fc2" in k})
        extra["lora_te_text_model_encoder_layers_0_mlp_fc2.dora_scale"] = ("F32", [8], np.ones(8))
        save(second, extra)

        merged, log, native_log = self.assert_reference_identity(
            recipe, checkpoint, [f"{first}:0.75", f"{second}:-0.5"],
            {name: dtype for name, (dtype, _, _) in tensors.items()})
        self.assertIn("warning:", native_log)
        self.assertIn("warning:", log)
        self.assertIn(f"text-encoder LoRA {first} strength 0.750: 36 of 36 modules merged", native_log)
        self.assertIn("14 of 20 modules merged into the CLIP; 13 unmatched", native_log)

        # Independent float64 check of the reference itself, including the fused q/k/v rows.
        base = te_lora_merge.SafeTensors(checkpoint)
        lora = te_lora_merge.SafeTensors(first)
        lora2 = te_lora_merge.SafeTensors(second)
        key = CLIP_G + "transformer.resblocks.1.attn.in_proj_weight"
        expected = base.array(key).astype(np.float64)
        for adapter_file, strength, alpha, rank in ((lora, 0.75, 2.0, 4), (lora2, -0.5, 2.0, 2)):
            for part, letter in enumerate("qkv"):
                module = f"lora_te2_text_model_encoder_layers_1_self_attn_{letter}_proj"
                up = adapter_file.array(module + ".lora_up.weight").astype(np.float64)
                down = adapter_file.array(module + ".lora_down.weight").astype(np.float64)
                expected[part * 12:(part + 1) * 12] += strength * alpha / rank * (up @ down)
        actual = (merged[key].astype(np.uint32) << 16).view(np.float32)
        np.testing.assert_allclose(actual, expected, rtol=1e-2, atol=1e-2)
        self.assertGreater(np.abs(actual - base.array(key)).max(), 0.05)

    def test_f64_clip_and_adapter_match_reference(self):
        # CivitAI SD1.5 files can store the CLIP as F64: it is read as float32, and the
        # reference writes merged F64 tensors back as those float32 values, widened.
        rng = np.random.default_rng(17)
        tensors = clip_tensors(SD15, 2, 8, 16, "F64", lambda s: rng.normal(0, 0.5, s))
        checkpoint = self.work / "base.safetensors"
        save(checkpoint, tensors)
        recipe = Recipe()
        cycle = [dict(encoding=1, flags=2), dict(encoding=2), dict(encoding=3), dict(encoding=0, flags=4),
                 dict(encoding=1, flags=1), dict(encoding=0, multiplier=0.125)]
        for n, (name, (_, shape, _)) in enumerate(sorted(tensors.items())):
            if len(shape) == 2:
                recipe.add(name, shape, **cycle[n % len(cycle)])
            else:
                recipe.add(name, shape, encoding=n % 2)
            recipe.expose(name, shape)
        adapter = self.work / "f64.safetensors"
        save(adapter, kohya_modules("lora_te_", 2, 8, 16, 4, rng, dtype="F64", alpha=2.0))
        merged, _, native_log = self.assert_reference_identity(
            recipe, checkpoint, [f"{adapter}:0.75"], {name: "F64" for name in tensors})
        self.assertIn(f"{len(tensors)} F64 tensors read as float32", native_log)
        self.assertEqual(len(merged), 12)
        for name, values in merged.items():
            self.assertEqual(values.dtype, np.dtype("<f8"))
            np.testing.assert_array_equal(values, values.astype(np.float32).astype(np.float64), name)

    def test_text_encoder_only_adapter_is_accepted_and_unmatched_one_fails(self):
        rng = np.random.default_rng(3)
        tensors = clip_tensors(SD15, 1, 8, 16, "F16", lambda s: rng.normal(0, 0.5, s))
        checkpoint = self.work / "base.safetensors"
        save(checkpoint, tensors)
        recipe = Recipe()
        for name, (_, shape, _) in sorted(tensors.items()):
            recipe.expose(name, shape)
        only_text = self.work / "te.safetensors"
        save(only_text, kohya_modules("lora_te_", 1, 8, 16, 2, rng, alpha=1.0))
        self.assert_reference_identity(recipe, checkpoint, [f"{only_text}:1"],
                                       {name: "F16" for name in tensors})

        stray = self.work / "stray.safetensors"
        save(stray, {k.replace("layers_0", "layers_7"): v for k, v in kohya_modules("lora_te_", 1, 8, 16, 2, rng).items()})
        result = self.native(self.work / "recipe", checkpoint, self.work / "d", stray)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("matched no text-encoder tensors", result.stderr)
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit, "matched no text-encoder"):
            te_lora_merge.merge(str(checkpoint), [str(stray)])

        # An adapter with UNet tensors only is the UNet stage's business: nothing to merge here.
        unet = self.work / "unet.safetensors"
        save(unet, {"lora_unet_mid_block_attentions_0_proj_in.lora_down.weight": ("F16", [1, 2], np.ones((1, 2)))})
        result = self.native(self.work / "recipe", checkpoint, self.work / "e", unet)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("0 of 0 modules merged", result.stdout)

    def test_invalid_shapes_alpha_and_values_fail(self):
        rng = np.random.default_rng(5)
        tensors = clip_tensors(SD15, 1, 8, 16, "F32", lambda s: rng.normal(0, 0.5, s))
        checkpoint = self.work / "base.safetensors"
        save(checkpoint, tensors)
        recipe = Recipe()
        for name, (_, shape, _) in sorted(tensors.items()):
            recipe.expose(name, shape)
        recipe.write(self.work / "recipe")
        module = "lora_te_text_model_encoder_layers_0_mlp_fc1"
        good = kohya_modules("lora_te_", 1, 8, 16, 2, rng, alpha=1.0)
        for change, message in (
            ({module + ".lora_up.weight": ("F32", [8, 2], np.ones((8, 2)))}, "invalid text-encoder LoRA down/up shapes"),
            ({module + ".lora_down.weight": ("F32", [3, 8], np.ones((3, 8)))}, "invalid text-encoder LoRA down/up shapes"),
            ({module + ".alpha": ("F32", [2], np.ones(2))}, "alpha must be one finite value"),
            ({module + ".lora_up.weight": ("F32", [16, 2], np.full((16, 2), np.inf))}, "nonfinite text-encoder LoRA weight"),
        ):
            with self.subTest(message=message):
                path = self.work / "bad.safetensors"
                save(path, good | change)
                result = self.native(self.work / "recipe", checkpoint, self.work / "out", path)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit, message):
                    te_lora_merge.merge(str(checkpoint), [str(path)])

    # ---- real-world key sets: actual checkpoint names and shapes, kohya module names ----

    def native_map(self, checkpoint, sources, *specs):
        listing = self.work / "sources.txt"
        listing.write_text("\n".join(sorted(sources)) + "\n")
        result = subprocess.run([str(self.probe), str(checkpoint), str(listing), *map(str, specs)],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        rows = [line.split()[1:] for line in result.stdout.splitlines() if line.startswith("MAP ")]
        return [(k, m, int(r), int(n), float(np.float32(s))) for k, m, r, n, s in rows], result.stdout

    def reference_map(self, checkpoint, sources, *specs):
        base = te_lora_merge.SafeTensors(checkpoint)
        loras = [(te_lora_merge.SafeTensors(p), s) for p, s in map(te_lora_merge.parse_spec, map(str, specs))]
        mods, reports = te_lora_merge.plan(base, loras, sources)
        mapped = [(key, module, first, rows, float(scale))
                  for key in sorted(mods) for _, module, first, rows, scale in mods[key]]
        return mapped, reports

    def assert_shipped_recipe(self, directory, tensors, graph):
        """The shipped recipe (a generated asset, absent from a source-only checkout) reads
        the same LoRA-targeted checkpoint tensors as `graph`, and nothing the test lacks."""
        path = ROOT / "app/src/main/assets" / directory / "clip_recipe.bin"
        if not path.exists():
            return
        recipe = te_lora_merge.recipe_sources(path)
        self.assertEqual(recipe - set(tensors), set(), directory)
        targeted = lambda keys: {k for k in keys if te_lora_merge.text_targets(k, tensors[k][1])}
        self.assertEqual(targeted(recipe), targeted(graph), directory)

    def real_adapter(self, path, towers, rng, unet=True):
        tensors = {}
        for prefix, layers, width, ff in towers:
            tensors.update(kohya_modules(prefix, layers, width, ff, 1, rng, alpha=0.5))
        if unet:  # a real adapter also carries UNet modules; they are not this stage's
            module = "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn2_to_k"
            tensors[module + ".lora_down.weight"] = ("F16", [1, 768], rng.normal(0, 0.1, (1, 768)))
            tensors[module + ".lora_up.weight"] = ("F16", [640, 1], rng.normal(0, 0.1, (640, 1)))
            tensors[module + ".alpha"] = ("F16", [], np.array(0.5))
        save(path, tensors)

    def test_real_sd15_key_set(self):
        rng = np.random.default_rng(11)
        tensors = clip_tensors(SD15, 12, 768, 3072, "F16", None)
        tensors[SD15 + "embeddings.token_embedding.weight"] = ("F16", [49408, 768], None)
        tensors[SD15 + "embeddings.position_ids"] = ("I64", [1, 77], None)
        tensors["model.diffusion_model.input_blocks.1.1.proj_in.weight"] = ("F16", [320, 320, 1, 1], None)
        checkpoint = self.work / "sd15_header.safetensors"
        save(checkpoint, tensors, payload=False)  # the key map reads only the header
        adapter = self.work / "sd15_lora.safetensors"
        self.real_adapter(adapter, [("lora_te_", 12, 768, 3072)], rng)
        sources = set(tensors)

        native, log = self.native_map(checkpoint, sources, f"{adapter}:0.8")
        reference, reports = self.reference_map(checkpoint, sources, f"{adapter}:0.8")
        self.assertEqual(native, reference)
        self.assertEqual(len(native), 72)
        self.assertEqual(reports[0][:2], (72, 72))
        self.assertIn(("cond_stage_model.transformer.text_model.encoder.layers.11.mlp.fc2.weight",
                       "lora_te_text_model_encoder_layers_11_mlp_fc2", 0, 768, np.float32(0.8 * 0.5 / 1)), native)

        # The shipped clip-skip-2 graph has no layer 11: its six modules cannot change the
        # output, so they are noted as unread (no warning) and the rest merge.
        skip2 = {k for k in sources if ".layers.11." not in k}
        native, log = self.native_map(checkpoint, skip2, f"{adapter}:0.8")
        self.assertEqual(len(native), 66)
        self.assertIn("66 of 72 modules merged into the CLIP; 0 unmatched text-encoder tensors", log)
        self.assertIn("6 modules for layers this graph does not read (no effect; "
                      "first: 'lora_te_text_model_encoder_layers_11_mlp_fc1')", log)
        self.assertNotIn("warning:", log)
        reference, reports = self.reference_map(checkpoint, skip2, f"{adapter}:0.8")
        self.assertEqual(native, reference)
        self.assertEqual(reports[0][:3], (66, 72, []))
        self.assertEqual(reports[0][3], sorted(f"lora_te_text_model_encoder_layers_11_{m}" for m in KOHYA_MEMBERS))
        # With the generated assets present, the shipped recipes read exactly these layers.
        self.assert_shipped_recipe("components_sd15", tensors, skip2)
        self.assert_shipped_recipe("components_sd15/clip_skip1", tensors, sources)

    def test_real_sdxl_key_set_maps_clip_g_qkv_into_fused_rows(self):
        rng = np.random.default_rng(13)
        tensors = clip_tensors(CLIP_L, 12, 768, 3072, "F16", None)
        tensors.update(clip_tensors(CLIP_G, 32, 1280, 5120, "F16", None, openclip=True))
        tensors[CLIP_L + "embeddings.token_embedding.weight"] = ("F16", [49408, 768], None)
        tensors[CLIP_G + "token_embedding.weight"] = ("F16", [49408, 1280], None)
        tensors[CLIP_G + "logit_scale"] = ("F16", [], None)
        checkpoint = self.work / "sdxl_header.safetensors"
        save(checkpoint, tensors, payload=False)
        adapter = self.work / "sdxl_lora.safetensors"
        self.real_adapter(adapter, [("lora_te1_", 12, 768, 3072), ("lora_te2_", 32, 1280, 5120)], rng)
        sources = set(tensors)

        native, log = self.native_map(checkpoint, sources, f"{adapter}:1.25")
        reference, reports = self.reference_map(checkpoint, sources, f"{adapter}:1.25")
        self.assertEqual(native, reference)
        self.assertEqual(len(native), 72 + 192)
        self.assertEqual(reports[0][:2], (264, 264))
        self.assertIn("264 of 264 modules merged into the CLIP; 0 unmatched", log)
        fused = CLIP_G + "transformer.resblocks.31.attn.in_proj_weight"
        self.assertEqual([m for m in native if m[0] == fused], [
            (fused, f"lora_te2_text_model_encoder_layers_31_self_attn_{letter}_proj", row, 1280, 0.625)
            for letter, row in (("q", 0), ("k", 1280), ("v", 2560))])
        for member, module in (("attn.out_proj.weight", "self_attn_out_proj"), ("mlp.c_fc.weight", "mlp_fc1"),
                               ("mlp.c_proj.weight", "mlp_fc2")):
            key = CLIP_G + "transformer.resblocks.0." + member
            rows = 5120 if member == "mlp.c_fc.weight" else 1280
            self.assertIn((key, "lora_te2_text_model_encoder_layers_0_" + module, 0, rows, 0.625), native)
        self.assertIn((CLIP_L + "encoder.layers.3.self_attn.v_proj.weight",
                       "lora_te1_text_model_encoder_layers_3_self_attn_v_proj", 0, 768, 0.625), native)

        # The shipped SDXL graph takes CLIP-L's penultimate output, so it never reads CLIP-L
        # layer 11: a real conversion merges 258 modules and notes the other six as unread.
        sdxl_graph = {k for k in sources if not (k.startswith(CLIP_L) and ".layers.11." in k)}
        native, log = self.native_map(checkpoint, sdxl_graph, f"{adapter}:1.25")
        self.assertEqual(len(native), 258)
        self.assertIn("258 of 264 modules merged into the CLIP; 0 unmatched text-encoder tensors", log)
        self.assertIn("6 modules for layers this graph does not read (no effect; "
                      "first: 'lora_te1_text_model_encoder_layers_11_mlp_fc1')", log)
        self.assertNotIn("warning:", log)
        self.assertFalse([m for m in native if ".layers.11." in m[0] and m[0].startswith(CLIP_L)])
        self.assertIn((CLIP_G + "transformer.resblocks.31.mlp.c_proj.weight",
                       "lora_te2_text_model_encoder_layers_31_mlp_fc2", 0, 1280, 0.625), native)
        reference, reports = self.reference_map(checkpoint, sdxl_graph, f"{adapter}:1.25")
        self.assertEqual(native, reference)
        self.assertEqual(reports[0][:3], (258, 264, []))
        self.assertEqual(reports[0][3], sorted(f"lora_te1_text_model_encoder_layers_11_{m}" for m in KOHYA_MEMBERS))
        self.assert_shipped_recipe("components_sdxl", tensors, sdxl_graph)

        # An SD1.5 adapter on an SDXL checkpoint matches nothing in the CLIP; its UNet part decides.
        sd15 = self.work / "sd15_lora.safetensors"
        self.real_adapter(sd15, [("lora_te_", 12, 768, 3072)], rng)
        native, log = self.native_map(checkpoint, sources, sd15)
        self.assertEqual(native, [])
        self.assertIn("0 of 72 modules merged", log)

    def test_real_shapes_merge_byte_identical(self):
        """One real-sized layer per tower, with the shipped encodings: FP16 CLIP-L, INT8 CLIP-G."""
        rng = np.random.default_rng(17)
        normal = lambda shape: rng.normal(0, 0.02, shape)
        tensors = {}
        for prefix in (SD15, CLIP_L):
            for member in HF_MEMBERS:
                shape = [3072, 768] if member == "mlp.fc1" else [768, 3072] if member == "mlp.fc2" else [768, 768]
                tensors[prefix + f"encoder.layers.0.{member}.weight"] = ("F16", shape, normal(shape))
        for member, shape in (("attn.in_proj_weight", [3840, 1280]), ("attn.out_proj.weight", [1280, 1280]),
                              ("mlp.c_fc.weight", [5120, 1280]), ("mlp.c_proj.weight", [1280, 5120])):
            tensors[CLIP_G + "transformer.resblocks.0." + member] = ("F16", shape, normal(shape))
        checkpoint = self.work / "real.safetensors"
        save(checkpoint, tensors)
        recipe = Recipe()
        for name, (_, shape, _) in sorted(tensors.items()):
            if name.startswith(CLIP_G):
                rows = shape[0] // 3 if name.endswith("in_proj_weight") else shape[0]
                for row in range(0, shape[0], rows):
                    recipe.add(name, shape, encoding=2, rows=rows, source_row=row)
            else:
                recipe.add(name, shape, encoding=1, flags=2)
            if name.endswith(("q_proj.weight", "out_proj.weight")):  # FP32 copies are large
                recipe.expose(name, shape)
        adapter = self.work / "lora.safetensors"
        towers = [("lora_te_", 12, 768, 3072), ("lora_te1_", 12, 768, 3072), ("lora_te2_", 32, 1280, 5120)]
        lora = {}
        for prefix, layers, width, ff in towers:
            lora.update(kohya_modules(prefix, layers, width, ff, 8, rng, alpha=4.0))
        save(adapter, lora)
        _, _, log = self.assert_reference_identity(recipe, checkpoint, [f"{adapter}:0.8"],
                                                   {name: "F16" for name in tensors})
        self.assertIn("18 of 336 modules merged into the CLIP", log)


if __name__ == "__main__":
    unittest.main()
