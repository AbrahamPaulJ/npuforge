"""tools/te_lora_check.py: the numpy helpers that decide its verdict.

The tool itself needs torch, diffusers, PEFT and MNN and runs on a Linux host; these tests
need numpy only (they run on Windows too). They pin the graph layers it compares (SD1.5
clip skip, SDXL penultimate), the token ids it feeds both sides, and that the effect metrics
pass a correct merge and fail the negative controls: half strength, the opposite sign,
another adapter. A reference that applied nothing is inconclusive, never a passed control.
"""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import te_lora_check as check  # noqa: E402


class TeLoraCheckHelpersTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        self.base = rng.normal(0, 1, (4, 77, 64))
        self.delta = rng.normal(0, 0.05, self.base.shape)
        self.other = rng.normal(0, 0.05, self.base.shape)
        # Native outputs carry their own small quantization error, the same with and without LoRA.
        self.noise = rng.normal(0, 0.002, self.base.shape)
        self.native_base = self.base + self.noise

    def effect(self, native_delta, reference_delta=None):
        reference_delta = self.delta if reference_delta is None else reference_delta
        return check.lora_effect(self.base, self.base + reference_delta,
                                 self.native_base, self.native_base + native_delta)

    def test_fixture_ids_are_bos_body_eos_and_eos_padding(self):
        ids = check.fixture_ids([320, 1125, 539])
        self.assertEqual(len(ids), 77)
        self.assertEqual(ids[:5], [49406, 320, 1125, 539, 49407])
        self.assertEqual(set(ids[4:]), {49407})
        self.assertEqual(check.fixture_ids([]), [49406] + [49407] * 76)
        self.assertEqual(len(check.fixture_ids(range(75))), 77)
        with self.assertRaises(ValueError):
            check.fixture_ids(range(76))

    def test_reference_layers_follow_the_shipped_graphs(self):
        self.assertEqual(check.reference_layer("sd15", 1, 2), (-2, True))
        self.assertEqual(check.reference_layer("sd15", 1, 1), (-1, True))
        # SDXL: penultimate, no final norm, for both CLIPs (CLIP-L layer 11 is never read).
        self.assertEqual(check.reference_layer("sdxl", 1, 2), (-2, False))
        self.assertEqual(check.reference_layer("sdxl", 2, 1), (-2, False))
        for bad in (("sd15", 2, 2), ("sd15", 1, 3), ("sdxl", 3, 1), ("flux", 1, 1)):
            with self.assertRaises(ValueError):
                check.reference_layer(*bad)

    def test_encoders_name_the_componentconv_files(self):
        self.assertEqual(check.encoders("sd15"), [("clip_v2.mnn", "", 768, ("last_hidden_state",))])
        self.assertEqual([e[0] for e in check.encoders("sdxl")], ["clip.mnn", "clip_2.mnn"])
        self.assertEqual(check.encoders("sdxl")[1][1:], ("_2", 1280, ("last_hidden_state", "pooled_output")))

    def test_metrics(self):
        result = check.metrics(self.base, self.base)
        self.assertEqual(result["relative_rmse"], 0.0)
        self.assertAlmostEqual(result["cosine"], 1.0)
        self.assertAlmostEqual(check.metrics(-self.base, self.base)["cosine"], -1.0)
        self.assertAlmostEqual(check.metrics(2 * self.base, self.base)["relative_rmse"], 1.0)
        with self.assertRaises(ValueError):
            check.metrics(self.base[0], self.base)

    def test_a_correct_merge_passes(self):
        effect = self.effect(self.delta)
        self.assertEqual(check.judge(effect), [])
        self.assertAlmostEqual(effect["effect_gain"], 1.0, places=9)
        self.assertAlmostEqual(effect["effect_cosine"], 1.0, places=9)
        self.assertLess(effect["residual"], 1e-9)
        # Same absolute error with and without LoRA; only the reference norm differs a little.
        self.assertAlmostEqual(effect["error_ratio"], 1.0, places=2)
        # A little extra noise from re-quantizing the merged weights still passes.
        noisy = self.delta + np.random.default_rng(5).normal(0, 0.005, self.base.shape)
        self.assertEqual(check.judge(self.effect(noisy)), [])

    def test_negative_controls_fail(self):
        half = check.judge(self.effect(0.5 * self.delta))
        self.assertEqual(len(half), 1)
        self.assertIn("effect gain 0.5000 outside", half[0])
        flipped = check.judge(self.effect(-self.delta))
        self.assertTrue(any("effect cosine -1.0000" in reason for reason in flipped), flipped)
        self.assertTrue(any("effect gain -1.0000" in reason for reason in flipped), flipped)
        another = check.judge(self.effect(self.other))
        self.assertTrue(any(reason.startswith("effect cosine") for reason in another), another)
        # A LoRA merged into the wrong rows of a fused q/k/v matrix: a permuted effect.
        permuted = self.delta[:, :, np.r_[32:64, 0:32]]
        self.assertTrue(check.judge(self.effect(permuted)))
        # No native merge at all.
        self.assertTrue(check.judge(self.effect(np.zeros_like(self.delta))))

    def test_verdict_over_outputs(self):
        good, flipped = self.effect(self.delta), self.effect(-self.delta)
        self.assertEqual(check.verdict({"clip1": (66, good), "clip2": (192, good)}), ("match", []))
        result, reasons = check.verdict({"clip1": (66, good), "clip2": (192, flipped)})
        self.assertEqual(result, "mismatch")
        self.assertTrue(all(reason.startswith("clip2: ") for reason in reasons), reasons)

    def test_a_reference_that_applied_nothing_is_inconclusive(self):
        nothing = np.zeros_like(self.delta)
        # With --expect mismatch, a "mismatch" here would pass a negative control on no evidence.
        for native in (self.delta, -self.delta, nothing):
            effect = self.effect(native, nothing)
            self.assertEqual(check.verdict({"clip1": (0, effect)})[0], "inconclusive")
            result, reasons = check.verdict({"clip1": (66, effect), "clip2": (192, self.effect(-self.delta))})
            self.assertEqual(result, "inconclusive")
            self.assertIn("clip1: reference effect 0 is below", reasons[0])

    def test_a_clip_the_lora_does_not_train_must_not_move(self):
        nothing = np.zeros_like(self.delta)
        trained = (66, self.effect(self.delta))
        self.assertEqual(check.verdict({"clip1": trained, "clip2": (0, self.effect(nothing, nothing))}), ("match", []))
        result, reasons = check.verdict({"clip1": trained, "clip2": (0, self.effect(self.delta, nothing))})
        self.assertEqual(result, "mismatch")
        self.assertIn("clip2: native effect", reasons[0])

    def test_sides_that_differ_without_a_lora_are_inconclusive(self):
        # A wrong --clip-skip or recipe: a negative control must not pass on it.
        far = self.base + np.random.default_rng(3).normal(0, 0.5, self.base.shape)
        for native_delta in (self.delta, -self.delta):
            effect = check.lora_effect(self.base, self.base + self.delta, far, far + native_delta)
            result, reasons = check.verdict({"clip1": (66, effect)})
            self.assertEqual(result, "inconclusive")
            self.assertIn("without any LoRA", reasons[0])

    def test_alphas_diffusers_cannot_scale_per_module(self):
        self.assertIsNone(check.alpha_problem([8, 8, 8], [4.0, 4.0, 4.0]))
        self.assertIsNone(check.alpha_problem([8, 4, 8], [4.0, 4.0, 4.0]))  # scale alpha / own rank
        self.assertIsNone(check.alpha_problem([8, 8, 8], []))
        for ranks, alphas in (([8, 8, 8], [4.0, 1.0, 4.0]), ([8, 8, 8], [4.0, 4.0]), ([8, 4, 8], [])):
            self.assertIsNotNone(check.alpha_problem(ranks, alphas))

    def test_a_crash_is_a_setup_error_not_a_verdict(self):
        arguments = ["--checkpoint", "x", "--config", "x", "--tokenizer", "x", "--lora", "x", "--family", "sdxl"]
        with mock.patch.object(check, "check", side_effect=RuntimeError("boom")), \
                contextlib.redirect_stderr(io.StringIO()) as log:
            self.assertEqual(check.main(arguments), 2)
        self.assertIn("boom", log.getvalue())

    def test_nonfinite_native_output_fails(self):
        delta = self.delta.copy()
        delta[0, 0, 0] = np.nan
        self.assertIn("native output is not finite", check.judge(self.effect(delta)))

    def test_limits_are_adjustable(self):
        effect = self.effect(0.85 * self.delta)
        self.assertTrue(check.judge(effect))
        self.assertEqual(check.judge(effect, dict(check.LIMITS, min_gain=0.8)), [])


if __name__ == "__main__":
    unittest.main()
