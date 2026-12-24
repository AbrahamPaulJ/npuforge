"""PC kit (pc/npuforge_pc.py): a checkpoint whose download stopped is refused when its header is read.
It holds a whole header, so it passed every check and failed in tplconv, after the text encoders (and
for SDXL the VAE) were built. Same text as CheckpointInfo.truncationRefusal in the app.
Standard library only; runs on Windows too."""
import importlib.util
import os
from pathlib import Path
import json
import struct
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("npuforge_pc", ROOT / "pc" / "npuforge_pc.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)


class TruncatedTest(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="pc-cut-")
        self.addCleanup(self.directory.cleanup)
        self.path = os.path.join(self.directory.name, "model.safetensors")
        # The tensor that ends last is not the last one listed; v_pred is empty, as in NoobAI-XL V-Pred.
        self.header = {"__metadata__": {"format": "pt"},
                       "b": {"dtype": "F16", "shape": [500], "data_offsets": [1000, 2000]},
                       "a": {"dtype": "F16", "shape": [500], "data_offsets": [0, 1000]},
                       "v_pred": {"dtype": "F32", "shape": [0], "data_offsets": [0, 0]}}
        blob = json.dumps(self.header).encode()
        self.blob = struct.pack("<Q", len(blob)) + blob + bytes(2000)

    def read(self, size):
        with open(self.path, "wb") as f:
            f.write((self.blob + bytes(100))[:size])
        return pc.read_header(self.path)

    def test_a_whole_file_is_read(self):
        self.assertEqual(self.read(len(self.blob)), self.header)
        self.assertEqual(self.read(len(self.blob) + 100), self.header)

    def test_a_file_cut_in_its_data_or_its_header_is_refused(self):
        for size in (len(self.blob) - 1, len(self.blob) - 1500, len(self.blob) - 2000, 20):
            with self.subTest(size=size), self.assertRaises(pc.Failure) as refused:
                self.read(size)
            self.assertIn("is incomplete (0 of 1 MB): download or copy it again.", str(refused.exception))

    def test_a_file_too_short_for_a_header_length_is_not_a_checkpoint(self):
        for size in (0, 5):
            with self.subTest(size=size), self.assertRaises(pc.Failure) as refused:
                self.read(size)
            self.assertIn("does not look like a .safetensors file", str(refused.exception))

    def test_the_message_is_the_apps(self):
        self.assertEqual(pc.truncation_refusal(3120500000, 300000, 6937740674),
                         "This checkpoint file is incomplete (3120 of 6939 MB): download or copy it again.")


if __name__ == "__main__":
    unittest.main()
