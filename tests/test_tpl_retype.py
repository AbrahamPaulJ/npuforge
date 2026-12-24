"""tools/tpl_retype.py (the `pcb` re-typing of a template's FullyConnected weights) on a
synthetic pack-loading model_tpl.cpp: the cpp and recipe rewrites, the refusal of the
16 dB per-tensor-bias trap, recipe.bin serialisation, the Python pack rule for the
i8_axis + i32_axis_bias pair and, with a C++ compiler, byte parity of native tplconv
with the Python reference. No template, checkpoint, Qualcomm runtime or device is
needed; the shipped recipe.bin round trip skips without template/recipe.bin."""
import contextlib
import io
import json
from pathlib import Path
import re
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
import tpl_apply  # noqa: E402
import tpl_recipe_bin  # noqa: E402
import tpl_retype  # noqa: E402

X_SCALE = "0.0001220703125000000000000000000000000000"   # graph input x
Y1_SCALE = "0.0002441406250000000000000000000000000000"  # fc1 output, fc2 input
Y2_SCALE = "0.0004882812500000000000000000000000000000"  # fc2 output, fc3 and groupnorm input


def tensor_fn(name, dtype, dims, qp, static=True):
    dims_txt = ", ".join(map(str, dims))
    if static:
        buf = '{.clientBuf= { .data=tpl::data("%s"),\n                                                .dataSize=tpl::len("%s")}}' % (name, name)
    else:
        buf = "{.clientBuf= { .data=nullptr,\n                                                .dataSize=0}}"
    return f"""static ModelError_t addTensor_{name}(QnnModel& model){{
  ModelError_t err = MODEL_NO_ERROR;
  uint32_t dimensions_{name}[] = {{{dims_txt}}};
  VALIDATE(model.addTensor("{name}", // Tensor Name
                           (Qnn_Tensor_t) {{
                               .version= QNN_TENSOR_VERSION_2,
                               {{.v2= {{
                                 .id=0,
                                 .name= "{name}",
                                 .type= {"QNN_TENSOR_TYPE_STATIC" if static else "QNN_TENSOR_TYPE_APP_WRITE"},
                                 .dataFormat= QNN_TENSOR_DATA_FORMAT_DENSE,
                                 .dataType= {dtype},
                                 .quantizeParams= {qp},
                                 .rank= {len(dims)},
                                 .dimensions=dimensions_{name},
                                 .memType= QNN_TENSORMEMTYPE_RAW,
                                 {buf},
                                 .isDynamicDimensions= nullptr,
                                 .sparseParams= {{ QNN_SPARSE_LAYOUT_UNDEFINED,
                                                  .hybridCoo= {{.numSpecifiedElements= 0, .numSparseDimensions= 0}}}},
                                 .isProduced= 0}}}}}}
  ), err);
  return err;
}}

"""


def qp_scalar(binvar):
    return ('{ QNN_DEFINITION_DEFINED,\n                                                    QNN_QUANTIZATION_ENCODING_SCALE_OFFSET,\n'
            '                                                    {.scaleOffsetEncoding= tpl::scalar("%s")}}' % binvar)


def qp_literal(scale, offset=-32768):
    return ('{ QNN_DEFINITION_DEFINED,\n                               QNN_QUANTIZATION_ENCODING_SCALE_OFFSET,\n'
            '                               {.scaleOffsetEncoding= {.scale= %sf, .offset= %d}}}' % (scale, offset))


def node_fn(name, op, inputs, out, out_dims, out_scale):
    ins = ",\n".join('    "%s"' % t for t in inputs)
    dims_txt = ", ".join(map(str, out_dims))
    return f"""static ModelError_t addNode_{name}(QnnModel& model){{
  ModelError_t err = MODEL_NO_ERROR;

  /* ADDING NODE FOR {name} */
  const char*  inputs_{name}[] = {{
{ins}
  }};
  uint32_t dimensions_{out}[] = {{{dims_txt}}};
  Qnn_Tensor_t outputs_{name}[] = {{
    (Qnn_Tensor_t) {{
          .version= QNN_TENSOR_VERSION_2,
          {{.v2= {{
            .id=0,
            .name= "{out}",
            .type= QNN_TENSOR_TYPE_NATIVE,
            .dataFormat= QNN_TENSOR_DATA_FORMAT_DENSE,
            .dataType= QNN_DATATYPE_UFIXED_POINT_16,
            .quantizeParams= {qp_literal(out_scale)},
            .rank= {len(out_dims)},
            .dimensions=dimensions_{out},
            .memType= QNN_TENSORMEMTYPE_RAW,
            {{.clientBuf= {{ .data=nullptr,
                           .dataSize=0}}}},
            .isDynamicDimensions= nullptr,
            .sparseParams= {{ QNN_SPARSE_LAYOUT_UNDEFINED,
                             .hybridCoo= {{.numSpecifiedElements= 0, .numSparseDimensions= 0}}}},
            .isProduced= 0}}}}}}
  }};
  VALIDATE(model.addNode(QNN_OPCONFIG_VERSION_1, // Op_Config_t Version
                         "{name}", // Node Name
                         "qti.aisw", // Package Name
                         "{op}", // Qnn Node Type
                         nullptr, // Node Params
                         0, // Num Node Params
                         inputs_{name}, // Input Tensor Names
                         {len(inputs)}, // Num Input Tensor Names
                         outputs_{name}, // Output Tensors
                         1// Num Output Tensors
  ), err);
  return err;
}}

"""


# fc1: x[1,3] -> y1[1,4] (bias); fc2: y1 -> y2[1,4] (bias); fc3: y2 -> y3[1,2] (no bias);
# gn: GroupNorm of y2 with a u8 gamma and an i32 beta.
SHAPES = {"fc1_weight": (4, 3), "fc2_weight": (4, 4), "fc3_weight": (2, 4)}


def synthetic_cpp():
    u8, i32 = "QNN_DATATYPE_UFIXED_POINT_8", "QNN_DATATYPE_SFIXED_POINT_32"
    parts = ['#include "QnnModel.hpp"\n\n',
             tensor_fn("x", "QNN_DATATYPE_UFIXED_POINT_16", [1, 3], qp_literal(X_SCALE), static=False)]
    for w, dims in SHAPES.items():
        parts.append(tensor_fn(w, u8, list(dims), qp_scalar(w)))
    for b, n in (("fc1_bias", 4), ("fc2_bias", 4)):
        parts.append(tensor_fn(b, i32, [n], qp_scalar(b)))
    parts.append(tensor_fn("gn_gamma", u8, [4], qp_scalar("gn_gamma")))
    parts.append(tensor_fn("gn_beta", i32, [4], qp_scalar("gn_beta")))
    parts.append(node_fn("fc1", "FullyConnected", ["x", "fc1_weight", "fc1_bias"], "y1", [1, 4], Y1_SCALE))
    parts.append(node_fn("fc2", "FullyConnected", ["y1", "fc2_weight", "fc2_bias"], "y2", [1, 4], Y2_SCALE))
    parts.append(node_fn("fc3", "FullyConnected", ["y2", "fc3_weight"], "y3", [1, 2], Y2_SCALE))
    parts.append(node_fn("gn", "GroupNorm", ["y2", "gn_gamma", "gn_beta"], "y4", [1, 4], Y2_SCALE))
    parts.append("ModelError_t QnnModel_composeGraphs() {}\n")
    return "".join(parts)


def synthetic_recipe():
    def entry(binvar, rule, dims, dtype, source):
        return {"binvar": binvar, "dtype": dtype, "dims": list(dims), "enc": "scalar", "source": source,
                "head": None, "perm": list(range(len(dims))), "rule": rule}
    u8, i32 = "QNN_DATATYPE_UFIXED_POINT_8", "QNN_DATATYPE_SFIXED_POINT_32"
    E = [entry(w, "u8_asym", d, u8, "m." + w) for w, d in SHAPES.items()]
    E += [entry(b, "i32_scalar", [4], i32, "m." + b) for b in ("fc1_bias", "fc2_bias")]
    E += [entry("gn_gamma", "u8_asym", [4], u8, "m.gn_gamma"), entry("gn_beta", "i32_scalar", [4], i32, "m.gn_beta")]
    return {"entries": E}


def checkpoint():
    rng = np.random.default_rng(3)
    sd = {"m." + w: (rng.standard_normal(d) * np.linspace(0.05, 2.0, d[0])[:, None]).astype(np.float32)
          for w, d in SHAPES.items()}
    for b in ("fc1_bias", "fc2_bias", "gn_beta"):
        sd["m." + b] = rng.standard_normal(4).astype(np.float32)
    sd["m.gn_gamma"] = (1 + 0.1 * rng.standard_normal(4)).astype(np.float32)
    # A weight value at exactly max/2 must round to 64 (63.5 away from zero), as tplconv does.
    sd["m.fc1_weight"][0, :] = [1.0, 0.5, -0.25]
    return sd


def tensor_body(cpp, name):
    m = re.search(r"static ModelError_t addTensor_%s\(QnnModel& model\)\{.*?\n\}\n" % name, cpp, re.S)
    return m.group(0)


class RetypeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix="tpl-retype-tests-")
        cls.addClassCleanup(cls.directory.cleanup)
        cls.work = Path(cls.directory.name)
        cls.cpp = synthetic_cpp()
        with contextlib.redirect_stdout(io.StringIO()):
            cls.out, cls.recipe, cls.stats = tpl_retype.retype(cls.cpp, synthetic_recipe())
        cls.byb = {e["binvar"]: e for e in cls.recipe["entries"]}

    def test_counts_every_fc_and_leaves_the_bias_free_one_without_a_bias(self):
        self.assertEqual(self.stats, {"fc_i8axis": 3, "fc_bias_axis": 2, "fc_no_bias": 1})
        self.assertEqual(self.byb["fc3_weight"]["rule"], "i8_axis")
        self.assertEqual(sum(1 for e in self.recipe["entries"] if e["rule"] == "i32_axis_bias"), 2)

    def test_fc_weights_become_per_output_channel_int8_in_the_cpp(self):
        for w, (out_ch, _) in SHAPES.items():
            with self.subTest(w):
                body = tensor_body(self.out, w)
                self.assertIn(".dataType= QNN_DATATYPE_SFIXED_POINT_8", body)
                self.assertNotIn("UFIXED_POINT_8", body)
                self.assertIn("QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET", body)
                self.assertIn('{.axisScaleOffsetEncoding= {.axis= 0, .numScaleOffsets= %d, '
                              '.scaleOffset=tpl::axis("%s", %d)}}' % (out_ch, w, out_ch), body)
                self.assertNotIn("tpl::scalar", body)

    def test_fc_biases_become_per_channel_int32_in_the_cpp(self):
        for b in ("fc1_bias", "fc2_bias"):
            with self.subTest(b):
                body = tensor_body(self.out, b)
                self.assertIn(".dataType= QNN_DATATYPE_SFIXED_POINT_32", body)
                self.assertIn('{.axisScaleOffsetEncoding= {.axis= 0, .numScaleOffsets= 4, '
                              '.scaleOffset=tpl::axis("%s", 4)}}' % b, body)

    def test_recipe_rules_carry_the_bias_input_scale_and_weight(self):
        for w in SHAPES:
            e = self.byb[w]
            self.assertEqual((e["rule"], e["axis"], e["dtype"], e["enc"]),
                             ("i8_axis", 0, "QNN_DATATYPE_SFIXED_POINT_8", "axis"))
        for b, w, scale in (("fc1_bias", "fc1_weight", X_SCALE), ("fc2_bias", "fc2_weight", Y1_SCALE)):
            e = self.byb[b]
            self.assertEqual((e["rule"], e["axis"], e["weight"]), ("i32_axis_bias", 0, w))
            self.assertEqual(e["in_scale"], float(scale))

    def test_norm_gamma_beta_activations_and_nodes_are_untouched(self):
        self.assertEqual(self.byb["gn_gamma"]["rule"], "u8_asym")
        self.assertEqual(self.byb["gn_beta"]["rule"], "i32_scalar")
        for name in ("gn_gamma", "gn_beta", "x"):
            self.assertEqual(tensor_body(self.out, name), tensor_body(self.cpp, name))
        node_part = self.cpp[self.cpp.index("static ModelError_t addNode_fc1"):]
        self.assertTrue(self.out.endswith(node_part), "node functions and compose must not change")

    def test_per_tensor_bias_is_refused_with_the_reason(self):
        args = ["a.cpp", "a.json", "b.cpp", "b.json", "--fc", "i8axis", "--fcbias", "keep"]
        with self.assertRaises(SystemExit) as caught:
            tpl_retype.main(args)
        self.assertIn("16 dB", str(caught.exception.code))
        result = subprocess.run([sys.executable, str(ROOT / "tools/tpl_retype.py"), *args],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("16 dB", result.stderr)

    def test_fc_input_without_a_literal_scale_is_a_clear_error(self):
        # A float FC input: QAIRT prints an undefined encoding with a literal zero scale.
        undefined = ("{ QNN_DEFINITION_UNDEFINED,\n                               QNN_QUANTIZATION_ENCODING_UNDEFINED,\n"
                     "                               {.scaleOffsetEncoding= {.scale= 0.0000000000000000000000000000000000000000f, .offset= 0}}}")
        cpp = self.cpp.replace(qp_literal(X_SCALE), undefined, 1)
        self.assertNotEqual(cpp, self.cpp)
        with self.assertRaises(tpl_retype.RetypeError) as caught:
            tpl_retype.retype(cpp, synthetic_recipe())
        self.assertIn("fc1", str(caught.exception))
        self.assertIn("literal per-tensor scale", str(caught.exception))

    def test_cli_writes_the_cpp_and_recipe(self):
        cpp, rec = self.work / "model_tpl.cpp", self.work / "recipe.json"
        cpp.write_text(self.cpp)
        rec.write_text(json.dumps(synthetic_recipe()))
        out_cpp, out_rec = self.work / "pcb.cpp", self.work / "pcb.json"
        result = subprocess.run([sys.executable, str(ROOT / "tools/tpl_retype.py"), str(cpp), str(rec),
                                 str(out_cpp), str(out_rec), "--fc", "i8axis"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(out_cpp.read_text(), self.out)
        self.assertEqual(json.loads(out_rec.read_text()), self.recipe)

    def test_recipe_bin_serialises_the_retyped_recipe(self):
        base_bin = tpl_recipe_bin.encode(synthetic_recipe()["entries"])
        self.assertEqual(tpl_recipe_bin.encode(tpl_recipe_bin.decode(base_bin)), base_bin)
        pcb_bin = tpl_recipe_bin.encode(self.recipe["entries"])
        decoded = {e["binvar"]: e for e in tpl_recipe_bin.decode(pcb_bin)}
        self.assertEqual(tpl_recipe_bin.encode(tpl_recipe_bin.decode(pcb_bin)), pcb_bin)
        self.assertEqual((decoded["fc1_weight"]["rule"], decoded["fc1_weight"]["axis"]), ("i8_axis", 0))
        e = decoded["fc2_bias"]
        self.assertEqual((e["rule"], e["axis"], e["weight"]), ("i32_axis_bias", 0, "fc2_weight"))
        self.assertEqual(e["in_scale"], float(np.float32(float(Y1_SCALE))))
        self.assertEqual(decoded["gn_gamma"]["rule"], "u8_asym")

    def test_shipped_recipe_bin_round_trips_and_has_the_fc_weights_to_retype(self):
        path = ROOT / "template/recipe.bin"
        if not path.is_file():
            self.skipTest("template/recipe.bin not present")
        blob = path.read_bytes()
        entries = tpl_recipe_bin.decode(blob)
        self.assertEqual(tpl_recipe_bin.encode(entries), blob)
        fc_u8 = sum(1 for e in entries if e["rule"] == "u8_asym" and len(e["dims"]) == 2)
        fc_i8 = sum(1 for e in entries if e["rule"] == "i8_axis" and len(e["dims"]) == 2)
        # Base template: 88 per-tensor uint8 FC weights. A pcb recipe: 0, and 88 per-channel.
        self.assertIn((fc_u8, fc_i8), ((88, 0), (0, 88)))

    def test_asset_recipe_bin_is_the_tracked_one(self):
        # The app ships app/src/main/assets/template/recipe.bin, copied from the tracked
        # template/recipe.bin (docs/BUILD.md). A pcb recipe committed without the copy, or a
        # copy without the commit, pairs the wrong recipe with the local lib.
        tracked = ROOT / "template/recipe.bin"
        asset = ROOT / "app/src/main/assets/template/recipe.bin"
        if not tracked.is_file() or not asset.is_file():
            self.skipTest("template/recipe.bin or the generated template assets not present")
        self.assertEqual(asset.read_bytes(), tracked.read_bytes(),
                         "assets/template/recipe.bin differs from the tracked template/recipe.bin")

    def python_pack(self, recipe, name):
        sd = checkpoint()
        ckpt = self.work / "ckpt.safetensors"
        save_file(sd, str(ckpt))
        rec = self.work / f"{name}.json"
        rec.write_text(json.dumps(recipe))
        template = self.work / "empty.pack"
        template.write_bytes(b"TPLPACK1" + struct.pack("<I", 0))
        out = self.work / f"{name}.py.pack"
        with contextlib.redirect_stdout(io.StringIO()):
            tpl_apply.apply(str(rec), str(template), str(ckpt), str(out))
        return sd, ckpt, rec, template, out

    def test_python_pack_rule_for_the_weight_and_bias_pair(self):
        sd, *_, out = self.python_pack(self.recipe, "pcb")
        pack = {n: (p, b) for n, p, b in tpl_apply.read_pack(out)}
        for w, b, in_scale in (("fc1_weight", "fc1_bias", X_SCALE), ("fc2_weight", "fc2_bias", Y1_SCALE)):
            with self.subTest(w):
                W = sd["m." + w].astype(np.float64)
                mx = np.abs(W).max(axis=1)
                s_w = (mx / 127.0).astype(np.float32)
                pw, bw = pack[w]
                self.assertEqual(pw, [(float(x), 0) for x in s_w])
                q = np.frombuffer(bw, np.int8).reshape(W.shape)
                self.assertEqual(int(np.abs(q).max(axis=1).min()), 127)
                pb, bb = pack[b]
                s_b = (np.float64(np.float32(float(in_scale))) * s_w.astype(np.float64)).astype(np.float32)
                self.assertEqual(pb, [(float(x), 0) for x in s_b])
                np.testing.assert_allclose(np.array(pb)[:, 0], float(in_scale) * mx / 127.0, rtol=1e-6)
                qb = np.frombuffer(bb, np.int32)
                B = sd["m." + b].astype(np.float64)
                expected = np.sign(B / s_b) * np.floor(np.abs(B / s_b.astype(np.float64)) + 0.5)
                self.assertEqual(qb.tolist(), expected.astype(np.int64).tolist())
        self.assertEqual(np.frombuffer(pack["fc1_weight"][1], np.int8)[:3].tolist(), [127, 64, -32])
        self.assertEqual(len(pack["gn_gamma"][0]), 1, "the gamma stays per-tensor")

    def test_native_tplconv_matches_the_python_pack(self):
        cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            self.skipTest("a C++ host compiler is required (runs on Linux and in CI)")
        native = self.work / "tplconv"
        subprocess.run([cxx, "-O2", "-std=c++17", "-ffp-contract=off", str(ROOT / "native/tplconv.cpp"),
                        "-o", str(native)], check=True, timeout=600)
        for name, recipe in (("base", synthetic_recipe()), ("pcb", self.recipe)):
            with self.subTest(name):
                _, ckpt, rec, template, py_out = self.python_pack(recipe, name)
                rbin = self.work / f"{name}.bin"
                rbin.write_bytes(tpl_recipe_bin.encode(recipe["entries"]))
                c_out = self.work / f"{name}.c.pack"
                result = subprocess.run([str(native), str(rbin), str(template), str(ckpt), str(c_out)],
                                        capture_output=True, text=True, timeout=120)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(c_out.read_bytes(), py_out.read_bytes())


if __name__ == "__main__":
    unittest.main()
