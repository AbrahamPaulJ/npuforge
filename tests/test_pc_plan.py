"""pc/npuforge_pc.py plan(): an SDXL UNet whose conv_in is not 4 channels wide is refused before any
kit work (TG-040). A 9-channel SDXL inpainting checkpoint used to reach tplconv and stop on
"unet_conv_in_a_weight: source size or permutation rank mismatch"; as Swap with --features inp
--experimental it would have had the inpaint difference added on top of its own inpaint weights.
Mirrors CheckpointInfo.convInRefusal (app/src/test/.../CheckpointInfoConvInTest.kt)."""
import argparse
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("npuforge_pc", ROOT / "pc/npuforge_pc.py")
PC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PC)

CONV = "model.diffusion_model.input_blocks.0.0.weight"
SDXL_TE = "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight"
SD15_TE = "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight"


def header(text_encoder, channels):
    return {
        "__metadata__": {},
        text_encoder: {"dtype": "F16", "shape": [49408, 768], "data_offsets": [0, 0]},
        CONV: {"dtype": "F16", "shape": [320, channels, 3, 3], "data_offsets": [0, 0]},
    }


def plan(kind, head):
    args = argparse.Namespace(kind=kind, features=None, experimental=True, lora=None, clip_skip=2,
                              prediction="auto")
    # kit=None: the refusal must come before the kit is touched.
    return PC.plan(args, None, head)


class SdxlConvInRefusalTest(unittest.TestCase):
    def test_a_9_channel_sdxl_checkpoint_is_refused_for_every_kind(self):
        for kind in ("plain", "inpaint", "swap"):
            with self.subTest(kind=kind):
                with self.assertRaises(PC.Failure) as caught:
                    plan(kind, header(SDXL_TE, 9))
                self.assertIn("9-channel SDXL", str(caught.exception))

    def test_another_width_names_its_channel_count(self):
        with self.assertRaises(PC.Failure) as caught:
            plan("plain", header(SDXL_TE, 8))
        self.assertIn("takes 8 input channels", str(caught.exception))

    def test_a_9_channel_sd15_checkpoint_is_not_refused_by_this_check(self):
        # Past the check, plan() touches kit=None next: AttributeError, not this Failure.
        with self.assertRaises(AttributeError):
            plan("plain", header(SD15_TE, 9))

    def test_a_4_channel_sdxl_checkpoint_passes_the_check(self):
        with self.assertRaises(AttributeError):
            plan("plain", header(SDXL_TE, 4))


if __name__ == "__main__":
    unittest.main()
