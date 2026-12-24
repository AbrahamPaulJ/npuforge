"""PC kit (pc/npuforge_pc.py): the checkpoint precheck accepts F64 tensors, which the native
converters read as float32 (some CivitAI SD1.5 files mix them in), and still refuses other
dtypes. Standard library only; no QAIRT, model or device is needed."""
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("npuforge_pc", ROOT / "pc" / "npuforge_pc.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)

UNET = "model.diffusion_model.input_blocks.0.0.weight"
CLIP = "cond_stage_model.transformer.text_model.final_layer_norm.weight"
ENCODER = "first_stage_model.encoder.conv_in.weight"
DECODER = "first_stage_model.decoder.conv_out.weight"


class FakeKit:
    """The kit's read_asset over an in-memory set of assets, keyed by joined path."""

    def __init__(self, assets):
        self.assets = assets

    def read_asset(self, *parts):
        return self.assets[os.path.join(*parts)]


def manifest(name, shape):
    # The generated manifests (tools/clip_recipe.py, tools/vae_template.py) list these three.
    return json.dumps({"tensors": [{"name": name, "shape": shape,
                                    "dtypes": ["F16", "F32", "BF16"]}]}).encode()


MODEL = SimpleNamespace(template="tpl", components_dir="components", is_sdxl=False)
KIT = FakeKit({
    os.path.join("tpl", "sources.txt"): (UNET + "\n").encode(),
    os.path.join("clip", "clip_requirements.json"): manifest(CLIP, [768]),
    os.path.join("components", "vae_encoder", "requirements.json"): manifest(ENCODER, [128, 3, 3, 3]),
    os.path.join("components", "vae_decoder", "requirements.json"): manifest(DECODER, [3, 128, 3, 3]),
})


def header(**dtypes):
    tensors = {UNET: [320, 4, 3, 3], CLIP: [768], ENCODER: [128, 3, 3, 3], DECODER: [3, 128, 3, 3]}
    return {name: {"dtype": dtypes.get(name, "F16"), "shape": shape, "data_offsets": [0, 0]}
            for name, shape in tensors.items()}


class PcDtypeTest(unittest.TestCase):

    def test_f64_unet_clip_and_vae_tensors_pass(self):
        pc.validate(KIT, header(), MODEL, "clip")
        pc.validate(KIT, header(**{UNET: "F64", CLIP: "F64", ENCODER: "F64", DECODER: "F64"}), MODEL, "clip")

    def test_other_dtypes_are_still_refused(self):
        for name in (UNET, CLIP, ENCODER):
            with self.subTest(tensor=name):
                with self.assertRaisesRegex(pc.Failure, "unsupported dtype I32"):
                    pc.validate(KIT, header(**{name: "I32"}), MODEL, "clip")
        with self.assertRaisesRegex(pc.Failure, "expected F16, F32, BF16 or F64"):
            pc.validate(KIT, header(**{UNET: "F8_E4M3"}), MODEL, "clip")


if __name__ == "__main__":
    unittest.main()
