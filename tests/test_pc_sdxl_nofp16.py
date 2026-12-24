"""PC kit: SDXL for chips without fp16. graphrec_int_io.py turns a recording's float32 inputs and outputs into the 16-bit
integer tensors behind their edge Convert ops, and SDXL stays refused for those chips without --sdxl-int-vae.
The recording here is built by hand (native/graphrec/graphrec_format.hpp). Standard library only."""
import importlib.util
import os
from pathlib import Path
import struct
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "pc" / (name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


pc, io = load("npuforge_pc"), load("graphrec_int_io")
F32, U16, WRITE, READ, NATIVE = 0x0232, 0x0416, 0, 1, 3


class Rec:
    def __init__(self):
        self.b = bytearray(b"QGRREC01") + struct.pack("<II", 1, 0)
        self.nt = self.nn = 0

    def al(self):
        self.b += b"\0" * (-len(self.b) % 8)

    def u32(self, *v):
        for x in v:
            self.b += struct.pack("<I", x)

    def u64(self, *v):
        for x in v:
            self.b += struct.pack("<Q", x)

    def str(self, s):
        self.u32(len(s)); self.al(); self.b += s.encode() + b"\0"; self.al()

    def nodata(self):
        self.u64(0); self.u32(0); self.al()

    def tensor(self, i, name, kind, dtype):
        self.al(); self.u32(2, 0, 0, i); self.al(); self.u32(1); self.str(name); self.u32(kind, 0, dtype, 1); self.al()
        self.u32(4); self.al(); self.u32(1, 0); self.b += struct.pack("<fi", 0.5, -3); self.u32(0, 0); self.nodata(); self.nt += 1

    def node(self, op, ins, outs):
        self.al(); self.u32(3, 0, 0, 0); self.str("n%d" % self.nn); self.str("qti.aisw"); self.str(op); self.u32(0)
        for side in (ins, outs):
            self.u32(len(side))
            for i in side:
                self.u32(i, 0, 1); self.nodata()
        self.nn += 1

    def end(self):
        self.al(); self.u32(0); self.u64(self.nt, self.nn, 0); self.al()
        return bytes(self.b)


def recording(edges=True):
    r = Rec()
    r.u32(1); r.str("model"); r.u32(0)
    if edges:
        r.tensor(1, "sample", WRITE, F32); r.tensor(2, "sample_u16", NATIVE, U16); r.node("Convert", [1], [2])
    else:
        r.tensor(2, "sample", WRITE, U16)
    r.tensor(3, "out_u16", NATIVE if edges else READ, U16); r.node("Relu", [2], [3])
    if edges:
        r.tensor(4, "output", READ, F32); r.node("Convert", [3], [4])
    return r


class IntegerIoTest(unittest.TestCase):

    def run_io(self, data, copy=False):
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a"), os.path.join(d, "b")
            Path(a).write_bytes(data)
            names = io.integer_io(a, b, copy)
            return names, Path(b).read_bytes()

    def test_a_copy_is_byte_identical(self):
        data = recording().end()
        self.assertEqual(self.run_io(data, copy=True), ([], data))

    def test_float_edges_become_integers_with_the_same_names(self):
        names, out = self.run_io(recording().end())
        self.assertEqual(names, [("input", "sample"), ("output", "output")])
        tensors, nodes, _ = io.walk(out, None)
        self.assertEqual(tensors, {2: (b"sample", WRITE, U16), 3: (b"output", READ, U16)})
        self.assertEqual(nodes, [(b"Relu", [2], [3])])

    def test_integer_edges_are_left_alone(self):
        data = recording(edges=False).end()
        self.assertEqual(self.run_io(data), ([], data))

    def test_a_float_input_used_elsewhere_is_refused(self):
        r = recording(); r.node("Relu", [1], [3])
        with self.assertRaises(ValueError):
            self.run_io(r.end())

    def test_a_float_input_without_an_integer_behind_it_is_refused(self):
        r = recording(); r.tensor(9, "loose", WRITE, F32); r.node("Relu", [9], [3])
        with self.assertRaisesRegex(ValueError, "loose"):
            self.run_io(r.end())


class SdxlTargetsTest(unittest.TestCase):

    def test_without_the_option_a_chip_without_fp16_is_refused(self):
        with self.assertRaisesRegex(pc.Failure, "no fp16"):
            pc.check_sdxl_targets(pc.parse_targets("v79,v73_nofp16"), None)

    def test_with_both_recordings_it_is_accepted_and_v69_is_not(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "vae_decoder.qgr").write_bytes(b"x")
            with self.assertRaisesRegex(pc.Failure, "vae_encoder"):
                pc.check_sdxl_targets(pc.parse_targets("v73_nofp16"), d)
            Path(d, "vae_encoder.qgr").write_bytes(b"x")
            pc.check_sdxl_targets(pc.parse_targets("v73_nofp16,v79"), d)
            with self.assertRaisesRegex(pc.Failure, "v73-or-newer"):
                pc.check_sdxl_targets(pc.parse_targets("v69"), d)


if __name__ == "__main__":
    unittest.main()
