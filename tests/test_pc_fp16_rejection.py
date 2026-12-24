"""PC kit (pc/npuforge_pc.py): a compile that QAIRT rejects for want of fp16 is recognised from
the generator's own log lines, as reported for an SDXL VAE on an SM8735 (npuforge 1.0.13).
Standard library only; no QAIRT, model or device is needed."""
import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("npuforge_pc", ROOT / "pc" / "npuforge_pc.py")
pc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pc)

# The lines a tester's qnn-context-binary-generator printed (8s Gen 4, SDXL, 2026-12-02).
REPORTED = (
    "[ ERROR ] QnnModel::addNode() validating node "
    "QNN_DATATYPE_FLOAT_32_converted_input_QNN_DATATYPE_FLOAT_16 failed.\n"
    "model.addNode(QNN_OPCONFIG_VERSION_1, \"QNN_DATATYPE_FLOAT_32_converted_input_QNN_DATATYPE_FLOAT_16\", "
    "\"qti.aisw\", \"Convert\", ...) expected MODEL_NO_ERROR, got MODEL_GRAPH_OP_VALIDATION_ERROR\n"
    "Failed in composeGraphs()\n"
    "ComposeGraphs Failed with error = 1\n"
    "Graph Compose failure\n"
)


class Fp16RejectionTest(unittest.TestCase):

    def test_the_reported_log_is_an_fp16_rejection(self):
        self.assertTrue(pc.fp16_rejected(REPORTED))

    def test_either_validation_line_alone_is_enough(self):
        lines = REPORTED.splitlines()
        self.assertTrue(pc.fp16_rejected(lines[0]))
        self.assertTrue(pc.fp16_rejected(lines[1]))

    def test_other_compile_failures_are_not(self):
        self.assertFalse(pc.fp16_rejected("Failed in composeGraphs()\nGraph Compose failure\n"))
        self.assertFalse(pc.fp16_rejected("[ ERROR ] Request feature arch with value 75 unsupported"))
        # A FLOAT_16 tensor name in an unrelated failure is not a validation error.
        self.assertFalse(pc.fp16_rejected("failed to allocate QNN_DATATYPE_FLOAT_16 buffer"))
        # FLOAT_16 and a validation word on different lines belong to different messages.
        self.assertFalse(pc.fp16_rejected(
            "[ INFO ] tensor out0 QNN_DATATYPE_FLOAT_16\n"
            "[ INFO ] validating graph\n"
            "[ ERROR ] Failed to allocate 9 MB of VTCM\n"))


if __name__ == "__main__":
    unittest.main()
