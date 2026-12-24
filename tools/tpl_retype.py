#!/usr/bin/env python
"""Re-type a pack-loading template's FullyConnected weights to per-channel int8 (`pcb`),
WITHOUT re-quantizing anything else.

    tpl_retype.py <model_tpl.cpp> <recipe.json> <out.cpp> <out_recipe.json> --fc i8axis

Input: the `tpl_patch.py` output (`model_tpl.cpp`) and the finalized `recipe.json` of the
same template (`tpl_apply.py finalize`). Output: a re-typed cpp for
`qnn-model-lib-generator` and a re-typed recipe for `tpl_recipe_bin.py`. The two ship
together: an old library with a new recipe aborts at compose ("pack has N axis
encodings, graph wants 1"), and a new library with an old recipe does the same.

--fc i8axis : every FullyConnected weight (per-tensor asymmetric uint8, rule u8_asym;
              88 in the SD1.5 template) becomes symmetric per-output-channel int8
              (SFIXED_POINT_8, AXIS_SCALE_OFFSET on axis 0 of the [out, in] weight;
              rule i8_axis, the conv weight rule). Its bias (per-tensor int32, rule
              i32_scalar) ALWAYS becomes per-channel int32 with scale
              in_scale * s_w[c] (AXIS_SCALE_OFFSET on axis 0; rule i32_axis_bias, the
              conv bias convention), in_scale being the literal encoding of the FC's
              input activation in the cpp. An FC with no bias input is counted and
              keeps no bias.

Why the bias is not optional: per-channel FC weights next to the shipped per-tensor
bias compile and run, and simulate at about 16 dB instead of 41.6 dB (DreamShaper 8,
v75 simulator, notes/2026-12-01-perchannel-template.md). `--fcbias keep` is refused.

Everything else stays byte-for-byte the template's: every activation tensor and its
encoding, the graph IO, the 3x3 convs, the norm gammas and betas. Every rewrite is
count-asserted. The int16 norm and 3x3 variants (pcbn, pcbw16n) need converter rules
8 and 9 that the app does not have yet; they are not in this tool
(docs/PIPELINE.md, "Re-typing the template's weights").

A pcb `libqnn_model.so` also invalidates the zstd patches of the template's graph
variants (assets/template/res/*.zst): re-type each variant's cpp the same way, build
its lib and re-diff it against the new base lib (docs/TEMPLATE-AUTHORING.md).
"""
import argparse
import json
import re
import sys

FN = re.compile(r"^static ModelError_t add(Tensor|Node)_(\w+)\(QnnModel& model\)\{$", re.M)
INPUTS = re.compile(r"const char\*\s+inputs_\w+\[\] = \{\s*([^}]*)\};")
NODE_TYPE = re.compile(r'"(\w+)", // Qnn Node Type')
# A non-static tensor's literal per-tensor scale; the tempered dot stops at the next tensor,
# so a tensor without one (float, or a tpl:: encoding) never borrows its neighbour's.
# An UNDEFINED encoding also prints a literal `.scale= 0.0...f`, so DEFINED SCALE_OFFSET is required.
ACT_SCALE = re.compile(r'\.name= "([^"]+)",\s*\.type= QNN_TENSOR_TYPE_(?:NATIVE|APP_WRITE|APP_READ),'
                       r'(?:(?!\.name= ).)*?\.quantizeParams= \{ QNN_DEFINITION_DEFINED,\s*'
                       r'QNN_QUANTIZATION_ENCODING_SCALE_OFFSET,\s*'
                       r'\{\.scaleOffsetEncoding= \{\.scale= ([-0-9.eE+]+)f', re.S)

FCBIAS_KEEP_REASON = (
    "--fcbias keep is refused: per-channel FC weights with the per-tensor int32 bias compile "
    "and run but simulate at about 16 dB (DreamShaper 8, v75 simulator; 41.6 dB with the "
    "per-channel bias). The FC biases are always re-typed to i32_axis_bias.")


class RetypeError(SystemExit):
    """A template this tool cannot re-type safely; the message says which tensor and why."""


def segments(src):
    st = [(m.start(), m.group(1), m.group(2)) for m in FN.finditer(src)]
    if not st:
        raise RetypeError("no addTensor_/addNode_ functions found: not a QNN model cpp")
    out = []
    for i, (pos, kind, name) in enumerate(st):
        end = st[i + 1][0] if i + 1 < len(st) else len(src)
        out.append([kind, name, src[pos:end]])
    return src[:st[0][0]], out


def sub1(pat, rep, text, what):
    new, k = re.subn(pat, rep, text, count=1)
    if k != 1:
        raise RetypeError(f"{what}: the expected encoding was not found in its addTensor function")
    return new


def to_axis(body, binvar, chans):
    """SCALE_OFFSET + tpl::scalar(binvar) -> AXIS_SCALE_OFFSET axis 0 + tpl::axis(binvar, chans)."""
    return sub1(r'QNN_QUANTIZATION_ENCODING_SCALE_OFFSET,(\s*)\{\.scaleOffsetEncoding= tpl::scalar\("%s"\)\}'
                % re.escape(binvar),
                lambda m: 'QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET,%s{.axisScaleOffsetEncoding= {.axis= 0, '
                          '.numScaleOffsets= %d, .scaleOffset=tpl::axis("%s", %d)}}' % (m.group(1), chans, binvar, chans),
                body, binvar)


def retype(src, recipe, fc="i8axis", fcbias="axis"):
    """Returns (cpp text, recipe dict, stats). Raises RetypeError on anything unexpected."""
    if fcbias != "axis":
        raise RetypeError(FCBIAS_KEEP_REASON)
    if fc != "i8axis":
        raise RetypeError(f"--fc {fc}: only i8axis is supported")
    E = recipe["entries"]
    head, segs = segments(src)
    tseg, tname = {}, {}  # binvar -> its addTensor segment, binvar -> its tensor name
    for i, (kind, name, body) in enumerate(segs):
        if kind == "Tensor":
            m = re.search(r'tpl::data\("(\w+)"\)', body)
            if m:
                tseg[m.group(1)] = i
                tname[m.group(1)] = re.search(r'\.name= "([^"]+)"', body).group(1)
    consumer = {}  # tensor name -> [(node segment, node name, op, input index, inputs)]
    for i, (kind, name, body) in enumerate(segs):
        if kind != "Node":
            continue
        m = INPUTS.search(body)
        ins = re.findall(r'"([^"]+)"', m.group(1)) if m else []
        op = NODE_TYPE.search(body)
        for k, t in enumerate(ins):
            consumer.setdefault(t, []).append((i, name, op.group(1) if op else None, k, ins))
    by_name = {}
    for e in E:
        if e["binvar"] in tname:
            by_name[tname[e["binvar"]]] = e
    act_scale = {}
    for m in ACT_SCALE.finditer(src):
        act_scale.setdefault(m.group(1), m.group(2))

    stats = {"fc_i8axis": 0, "fc_bias_axis": 0, "fc_no_bias": 0}
    for e in E:
        if e["rule"] != "u8_asym" or len(e["dims"]) != 2:
            continue
        w = e["binvar"]
        if w not in tseg:
            raise RetypeError(f"{w}: in the recipe but no addTensor function loads tpl::data(\"{w}\")")
        cs = consumer.get(tname[w], [])
        if len(cs) != 1 or cs[0][2] != "FullyConnected" or cs[0][3] != 1:
            raise RetypeError(f"{w}: a 2-D u8_asym weight that is not the weight input of exactly one "
                              f"FullyConnected (consumers: {[(c[1], c[2], c[3]) for c in cs]})")
        _, node, _, _, ins = cs[0]
        chans = e["dims"][0]
        i = tseg[w]
        body = sub1(r"\.dataType= QNN_DATATYPE_UFIXED_POINT_8", ".dataType= QNN_DATATYPE_SFIXED_POINT_8",
                    segs[i][2], w)
        segs[i][2] = to_axis(body, w, chans)
        e.update(dtype="QNN_DATATYPE_SFIXED_POINT_8", enc="axis", axis=0, rule="i8_axis")
        stats["fc_i8axis"] += 1
        if len(ins) < 3:
            stats["fc_no_bias"] += 1
            continue
        be = by_name.get(ins[2])
        if be is None:
            raise RetypeError(f"{node}: bias input '{ins[2]}' has no recipe entry")
        if be["rule"] != "i32_scalar" or list(be["dims"]) != [chans]:
            raise RetypeError(f"{node}: bias {be['binvar']} is {be['rule']} {be['dims']}, "
                              f"expected i32_scalar [{chans}]")
        if ins[0] not in act_scale or not float(act_scale[ins[0]]) > 0:
            raise RetypeError(f"{node}: its input '{ins[0]}' has no literal per-tensor scale in the cpp, "
                              "so the per-channel bias scale in_scale * s_w[c] cannot be set "
                              "(a float or pack-encoded FC input is not supported)")
        b = be["binvar"]
        segs[tseg[b]][2] = to_axis(segs[tseg[b]][2], b, chans)
        be.update(enc="axis", axis=0, rule="i32_axis_bias", in_scale=float(act_scale[ins[0]]), weight=w)
        stats["fc_bias_axis"] += 1
    if not stats["fc_i8axis"]:
        raise RetypeError("no FullyConnected u8_asym weights in the recipe: already re-typed, or not an "
                          "SD1.5-style W8A16 template")
    assert stats["fc_bias_axis"] + stats["fc_no_bias"] == stats["fc_i8axis"], stats
    out = head + "".join(s[2] for s in segs)
    assert out.count("tpl::axis(") == src.count("tpl::axis(") + stats["fc_i8axis"] + stats["fc_bias_axis"]
    return out, recipe, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cpp")
    ap.add_argument("recipe")
    ap.add_argument("out_cpp")
    ap.add_argument("out_recipe")
    ap.add_argument("--fc", choices=["i8axis"], required=True)
    ap.add_argument("--fcbias", choices=["axis", "keep"], default="axis",
                    help="axis (default and only accepted value); keep is refused, see above")
    a = ap.parse_args(argv)
    if a.fcbias == "keep":
        raise RetypeError(FCBIAS_KEEP_REASON)
    src = open(a.cpp, errors="replace").read()
    with open(a.recipe) as f:
        recipe = json.load(f)
    out, recipe, stats = retype(src, recipe, a.fc, a.fcbias)
    with open(a.out_cpp, "w") as f:
        f.write(out)
    with open(a.out_recipe, "w") as f:
        json.dump(recipe, f)
    rules = {}
    for e in recipe["entries"]:
        rules[e["rule"]] = rules.get(e["rule"], 0) + 1
    print("re-typed", stats, "rules", rules, "->", a.out_cpp, a.out_recipe)


if __name__ == "__main__":
    sys.exit(main())
