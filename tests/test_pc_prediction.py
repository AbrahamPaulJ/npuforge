"""PC kit (pc/npuforge_pc.py): which prediction type `--prediction auto` takes from a checkpoint.

Only `modelspec.prediction_type` was read. NoobAI-XL V-Pred 1.0 does not carry it: its header
(read from the public file on 2026-12-24) has `__metadata__` = {current_epoch, global_step} and,
among the weights, the empty tensors `v_pred` and `ztsnr`. That tensor is how ComfyUI marks a
v-prediction checkpoint when it saves one and how its SDXL loader recognises one; ComfyUI's
metadata field is `modelspec.predict_key`. Such a checkpoint converted as epsilon, which gives
broken images, unless `--prediction v` was given. The app reads the same three places in the same order
(CheckpointInfo.PredictionType.detect, PredictionTypeTest.kt).
Standard library only; runs on Windows too."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("npuforge_pc", ROOT / "pc/npuforge_pc.py")
PC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PC)

EMPTY = {"dtype": "F32", "shape": [0], "data_offsets": [334615452, 334615452]}
WEIGHT = {"dtype": "F16", "shape": [320, 4, 3, 3], "data_offsets": [0, 23040]}


def header(metadata=None, **tensors):
    head = {"model.diffusion_model.input_blocks.0.0.weight": WEIGHT}
    if metadata is not None:
        head["__metadata__"] = metadata
    head.update(tensors)
    return head


class DetectPredictionTest(unittest.TestCase):

    def test_the_noobai_v_pred_header_is_v_prediction(self):
        head = header({"current_epoch": "2", "global_step": "10855"}, v_pred=EMPTY, ztsnr=EMPTY)
        self.assertEqual(PC.detect_prediction(head), ("v", "the checkpoint's v_pred tensor"))

    def test_a_checkpoint_saved_by_comfyui_is_read_from_predict_key(self):
        self.assertEqual(PC.detect_prediction(header({"modelspec.predict_key": "v"}, v_pred=EMPTY)),
                         ("v", "checkpoint metadata"))
        self.assertEqual(PC.detect_prediction(header({"modelspec.predict_key": "epsilon"})),
                         ("eps", "checkpoint metadata"))

    def test_modelspec_prediction_type_is_read_as_before(self):
        for value, expected in (("v", "v"), ("epsilon", "eps"), ("v_prediction", "v"), ("V-Prediction", "v"),
                                (" Epsilon ", "eps")):
            with self.subTest(value=value):
                self.assertEqual(PC.detect_prediction(header({"modelspec.prediction_type": value})),
                                 (expected, "checkpoint metadata"))

    def test_a_recognised_field_comes_before_the_tensor(self):
        head = header({"modelspec.prediction_type": "epsilon", "modelspec.predict_key": "v"}, v_pred=EMPTY)
        self.assertEqual(PC.detect_prediction(head), ("eps", "checkpoint metadata"))

    def test_an_unrecognised_value_is_skipped(self):
        head = header({"modelspec.prediction_type": "sample", "modelspec.predict_key": "v"})
        self.assertEqual(PC.detect_prediction(head), ("v", "checkpoint metadata"))
        self.assertEqual(PC.detect_prediction(header({"modelspec.prediction_type": "sample"}, v_pred=EMPTY)),
                         ("v", "the checkpoint's v_pred tensor"))

    def test_a_checkpoint_that_says_nothing_is_not_guessed(self):
        for head in (header(), header({}), header({"modelspec.prediction_type": "sample"}),
                     header({"modelspec.architecture": "stable-diffusion-xl-v1-base"}),
                     # ztsnr alone says nothing about the prediction type, and a metadata value
                     # named v_pred is not the tensor.
                     header({"v_pred": "true"}, ztsnr=EMPTY)):
            with self.subTest(head=sorted(head)):
                self.assertEqual(PC.detect_prediction(head), (None, None))

    def test_metadata_values_that_are_not_text_do_not_crash(self):
        self.assertEqual(PC.detect_prediction(header({"modelspec.prediction_type": None, "modelspec.predict_key": 5})),
                         (None, None))
        self.assertEqual(PC.detect_prediction({"__metadata__": None, "v_pred": EMPTY}),
                         ("v", "the checkpoint's v_pred tensor"))


if __name__ == "__main__":
    unittest.main()
