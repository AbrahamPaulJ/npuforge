"""tools/te_lora_merge.py against diffusers + PEFT, on tiny synthetic CLIPs.

tests/test_te_lora.py proves componentconv equals tools/te_lora_merge.py. Both come from one
reading of the kohya format; here an independent loader applies the same adapter: diffusers
converts the kohya names and splits the fused OpenCLIP matrix, PEFT applies alpha / rank, the
strength and the sign. Real checkpoint key names, three layers, random float32 weights.
It also runs the reference side of tools/te_lora_check.py on the installed library versions.

Skipped where torch, transformers, diffusers, PEFT or accelerate is missing (public CI).
"""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
import te_lora_check as check  # noqa: E402
import te_lora_merge  # noqa: E402
import test_te_lora as fixtures  # noqa: E402

MISSING = [name for name in ("torch", "transformers", "diffusers", "peft", "accelerate", "safetensors")
           if importlib.util.find_spec(name) is None]
IDS = [check.fixture_ids([320, 1125, 539]), check.fixture_ids([])]
LAYERS, VOCAB = 3, 49408


@unittest.skipIf(MISSING, f"not installed: {', '.join(MISSING)}")
class TeLoraDiffusersTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        self.rng = np.random.default_rng(1)
        for name, width, act in (("text_encoder", 8, "quick_gelu"), ("text_encoder_2", 12, "gelu")):
            (self.work / name).mkdir()
            (self.work / name / "config.json").write_text(json.dumps(dict(
                model_type="clip_text_model", hidden_size=width, intermediate_size=2 * width,
                num_hidden_layers=LAYERS, num_attention_heads=2, max_position_embeddings=77, vocab_size=VOCAB,
                projection_dim=width, hidden_act=act, layer_norm_eps=1e-5,
                bos_token_id=0, eos_token_id=2, pad_token_id=1)))

    def values(self, shape):
        return self.rng.normal(0, 0.3, shape)

    def checkpoint(self, family):
        if family == "sd15":
            towers = [(fixtures.SD15, 8, "embeddings.token_embedding.weight", False)]
        else:
            towers = [(fixtures.CLIP_L, 8, "embeddings.token_embedding.weight", False),
                      (fixtures.CLIP_G, 12, "token_embedding.weight", True)]
        tensors = {}
        for prefix, width, tokens, openclip in towers:
            tensors.update(fixtures.clip_tensors(prefix, LAYERS, width, 2 * width, "F32", self.values, openclip))
            tensors[prefix + tokens] = ("F32", [VOCAB, width], self.values([VOCAB, width]))
        path = self.work / f"{family}.safetensors"
        fixtures.save(path, tensors)
        return path

    def adapter(self, name, prefix, width, alpha, keep=("",), rename=None):
        modules = fixtures.kohya_modules(prefix, LAYERS, width, 2 * width, 4, self.rng, dtype="F32", alpha=alpha)
        modules = {k: v for k, v in modules.items() if any(part in k for part in keep)}
        path = self.work / name
        fixtures.save(path, modules)
        if rename:
            fixtures.save(self.work / f"renamed_{name}", {rename(k): v for k, v in modules.items()})
        return path

    def effects(self, family, encoder, base, reference, native, clip_skip=2):
        """lora_effect per output: diffusers on `reference` against te_lora_merge on `native`."""
        merged = self.work / "merged.safetensors"
        with contextlib.redirect_stdout(io.StringIO()):
            te_lora_merge.merge(str(base), [native], str(merged))
        path, strength = te_lora_merge.parse_spec(reference)
        model = check.load_clip(base, self.work, family, encoder)
        plain = check.reference_outputs(model, family, encoder, clip_skip, IDS)
        layers = check.apply_reference_lora(model, family, encoder, path, strength)
        with_lora = check.reference_outputs(model, family, encoder, clip_skip, IDS)
        model = check.load_clip(merged, self.work, family, encoder)
        ours = check.reference_outputs(model, family, encoder, clip_skip, IDS)
        return layers, {k: check.lora_effect(plain[k], with_lora[k], plain[k], ours[k]) for k in plain}

    def assert_agrees(self, layers, effects):
        self.assertEqual(layers, 6 * LAYERS)
        for name, effect in effects.items():
            self.assertGreater(effect["reference_effect"], 0.01, name)
            self.assertLess(effect["residual"], 1e-4, name)

    def test_every_tower_agrees_with_diffusers(self):
        sd15, sdxl = self.checkpoint("sd15"), self.checkpoint("sdxl")
        # alpha 2 at rank 4 (scale 0.5), then no alpha (scale 1) with the sign turned
        for alpha, strength in ((2.0, 0.75), (None, -0.5)):
            for family, encoder, base, prefix, width, skips in (
                    ("sd15", 1, sd15, "lora_te_", 8, (1, 2)), ("sdxl", 1, sdxl, "lora_te1_", 8, (2,)),
                    ("sdxl", 2, sdxl, "lora_te2_", 12, (2,))):
                lora = self.adapter("lora.safetensors", prefix, width, alpha)
                spec = f"{lora}:{strength}"
                for skip in skips:
                    with self.subTest(tower=prefix, alpha=alpha, skip=skip, strength=strength):
                        self.assert_agrees(*self.effects(family, encoder, base, spec, spec, skip))

    def test_wrong_rows_sign_and_strength_are_caught(self):
        base = self.checkpoint("sdxl")
        swap = lambda k: (k.replace("_q_proj", "_x_proj").replace("_v_proj", "_q_proj").replace("_x_proj", "_v_proj"))
        lora = self.adapter("qkv.safetensors", "lora_te2_", 12, 2.0,
                            keep=("_self_attn_",), rename=swap)  # diffusers needs out_proj to know the format
        swapped = self.work / "renamed_qkv.safetensors"  # q and v in each other's rows
        self.assertEqual(self.verdict(base, f"{lora}:1.0", f"{lora}:1.0"), "match")
        for native in (f"{swapped}:1.0", f"{lora}:-1.0", f"{lora}:0.5"):
            with self.subTest(native=Path(native).name):
                self.assertEqual(self.verdict(base, f"{lora}:1.0", native), "mismatch")

    def verdict(self, base, reference, native):
        layers, effects = self.effects("sdxl", 2, base, reference, native)
        return check.verdict({name: (layers, effect) for name, effect in effects.items()})[0]

    def test_an_adapter_diffusers_would_misscale_is_refused(self):
        base = self.checkpoint("sdxl")
        modules = fixtures.kohya_modules("lora_te2_", LAYERS, 12, 24, 4, self.rng, dtype="F32", alpha=2.0)
        key = "lora_te2_text_model_encoder_layers_0_self_attn_q_proj.alpha"
        modules[key] = (modules[key][0], modules[key][1], np.asarray(modules[key][2]) * 0 + 1.0)
        lora = self.work / "mixed.safetensors"
        fixtures.save(lora, modules)
        model = check.load_clip(base, self.work, "sdxl", 2)
        with self.assertRaisesRegex(SystemExit, "not usable as the reference adapter"):
            check.apply_reference_lora(model, "sdxl", 2, lora, 1.0)

    def test_an_untrained_clip_gets_no_layers(self):
        base = self.checkpoint("sdxl")
        lora = self.adapter("only_g.safetensors", "lora_te2_", 12, 2.0)
        model = check.load_clip(base, self.work, "sdxl", 1)
        self.assertEqual(check.apply_reference_lora(model, "sdxl", 1, lora, 1.0), 0)


if __name__ == "__main__":
    unittest.main()
