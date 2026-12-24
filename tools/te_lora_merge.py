#!/usr/bin/env python
"""Merge kohya text-encoder LoRA into a checkpoint's CLIP weights (reference for componentconv).

    te_lora_merge.py <base.safetensors> <out.safetensors> [--recipe clip_recipe.bin]
                     --lora <lora.safetensors>[:<strength>] [--lora ...]

The written checkpoint is the base file with every merged text-encoder tensor replaced
in place, in its own dtype (F16, F32, BF16 or F64); all other bytes are copied. Converting it
with `componentconv` and no LoRA must give the same bytes as converting the base with
`componentconv --lora ...`. That equality is the native test (tests/test_te_lora.py).

    W' = W + strength * (alpha / rank) * (up @ down)

in float32, rank terms accumulated in order into a zero buffer, scaled once, added, then
rounded to the tensor's dtype (round to nearest even). Stacked adapters apply in order.
F64 tensors are read as float32 (nearest, ties to even) like componentconv does, and a
merged F64 tensor is written back as those float32 values widened, which is exact.

Module names are built forwards from checkpoint keys (kohya's "." -> "_" is lossy):

| Checkpoint key                                                       | kohya module                        |
|----------------------------------------------------------------------|-------------------------------------|
| cond_stage_model.transformer.text_model.encoder.layers.N.M.weight    | lora_te_text_model_encoder_layers_N_M |
| conditioner.embedders.0.transformer.text_model.encoder.layers.N.M.weight | lora_te1_text_model_encoder_layers_N_M |
| conditioner.embedders.1.model.transformer.resblocks.N.attn.in_proj_weight, rows [0,d) [d,2d) [2d,3d) | lora_te2_text_model_encoder_layers_N_self_attn_{q,k,v}_proj |
| ...resblocks.N.attn.out_proj.weight / mlp.c_fc.weight / mlp.c_proj.weight | lora_te2_..._N_self_attn_out_proj / mlp_fc1 / mlp_fc2 |

M is self_attn.{q,k,v,out}_proj or mlp.fc{1,2}, written with "_". Only kohya
`lora_down` / `lora_up` / optional `alpha` (default rank) is merged; other text-encoder
tensors (PEFT `text_encoder.*`, DoRA, LoHa) are reported and skipped. With a recipe,
modules for checkpoint tensors the graph never reads (SDXL CLIP-L layer 11, SD1.5 layer
11 at clip skip 2) are reported as having no effect, not as unmatched.
"""
import json
import re
import struct
import sys

import numpy as np

TE_PREFIXES = ("lora_te", "text_encoder.", "text_encoder_2.")
MEMBERS = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
           "self_attn.out_proj", "mlp.fc1", "mlp.fc2")
HF_TOWERS = (("cond_stage_model.transformer.text_model.encoder.layers.", "lora_te_"),
             ("conditioner.embedders.0.transformer.text_model.encoder.layers.", "lora_te1_"))
OPENCLIP = "conditioner.embedders.1.model.transformer.resblocks."
OPENCLIP_MEMBERS = {"attn.out_proj.weight": "self_attn_out_proj",
                    "mlp.c_fc.weight": "mlp_fc1", "mlp.c_proj.weight": "mlp_fc2"}
WIDTH = {"F16": 2, "F32": 4, "BF16": 2, "F64": 8}


class SafeTensors:
    """Minimal reader keeping the raw file, so untouched bytes are copied exactly."""

    def __init__(self, path):
        with open(path, "rb") as handle:
            self.raw = handle.read()
        (length,) = struct.unpack("<Q", self.raw[:8])
        self.header = json.loads(self.raw[8:8 + length])
        self.base = 8 + length
        self.tensors = {k: v for k, v in self.header.items() if k != "__metadata__"}

    def array(self, name):
        info = self.tensors[name]
        dtype = info["dtype"]
        if dtype not in WIDTH:
            raise SystemExit(f"unsupported tensor dtype {dtype}: {name}")
        start, end = info["data_offsets"]
        count = int(np.prod(info["shape"], dtype=np.int64))
        if end - start != count * WIDTH[dtype] or self.base + end > len(self.raw):
            raise SystemExit(f"invalid tensor data range: {name}")
        data = self.raw[self.base + start:self.base + end]
        if dtype == "F16":
            values = np.frombuffer(data, "<f2").astype(np.float32)
        elif dtype == "BF16":
            values = (np.frombuffer(data, "<u2").astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F64":
            values = np.frombuffer(data, "<f8").astype(np.float32)
        else:
            values = np.frombuffer(data, "<f4").astype(np.float32)
        return values.reshape(info["shape"])


def text_targets(key, shape):
    """[(module, first_row, rows)] that write into checkpoint tensor `key`."""
    if len(shape) != 2 or shape[0] == 0:
        return []
    rows = shape[0]
    for prefix, kohya in HF_TOWERS:
        match = re.fullmatch(re.escape(prefix) + r"(\d+)\.(.+)\.weight", key)
        if match:
            layer, member = match.groups()
            if member not in MEMBERS:
                return []
            return [(f"{kohya}text_model_encoder_layers_{layer}_{member.replace('.', '_')}", 0, rows)]
    match = re.fullmatch(re.escape(OPENCLIP) + r"(\d+)\.(.+)", key)
    if not match:
        return []
    layer, member = match.groups()
    module = f"lora_te2_text_model_encoder_layers_{layer}_"
    if member == "attn.in_proj_weight":
        if rows % 3:
            return []
        third = rows // 3
        return [(module + f"self_attn_{part}_proj", third * i, third) for i, part in enumerate("qkv")]
    if member in OPENCLIP_MEMBERS:
        return [(module + OPENCLIP_MEMBERS[member], 0, rows)]
    return []


def recipe_sources(path):
    """Checkpoint keys read by a CLIPRCP1 recipe (docs/CLIP-COMPONENTS.md, binary format)."""
    with open(path, "rb") as handle:
        data = handle.read()
    position = 8
    assert data[:8] == b"CLIPRCP1", "unsupported CLIP recipe"

    def take(fmt):
        nonlocal position
        values = struct.unpack_from("<" + fmt, data, position)
        position += struct.calcsize("<" + fmt)
        return values

    def text():
        nonlocal position
        (length,) = take("H")
        position += length
        return data[position - length:position].decode()

    for _ in range(take("I")[0]):
        text()
        take("Q")
        for _ in range(take("I")[0]):
            _, size = take("QI")
            position += size
    sources = set()
    for _ in range(take("I")[0]):
        take("BBBBQQIIIIIf")
        sources.add(text())
    return sources


def parse_spec(spec):
    """'path[:strength]' exactly as componentconv/tplconv split it."""
    colon = spec.rfind(":")
    if colon > 1:
        try:
            return spec[:colon], np.float32(float(spec[colon + 1:]))
        except ValueError:
            pass
    return spec, np.float32(1.0)


def plan(base, loras, sources):
    """{checkpoint key: [(lora, module, first_row, rows, scale)]} and per-adapter reports."""
    mods, reports = {}, []
    for lora, strength in loras:
        if not np.isfinite(strength):
            raise SystemExit("LoRA strength must be finite")
        used, matched = set(), 0
        for key in sorted(sources):
            for module, first, rows in text_targets(key, base.tensors[key]["shape"]):
                down, up = module + ".lora_down.weight", module + ".lora_up.weight"
                if down not in lora.tensors or up not in lora.tensors:
                    continue
                ds, us = lora.tensors[down]["shape"], lora.tensors[up]["shape"]
                if (len(ds) != 2 or len(us) != 2 or ds[0] == 0 or ds[0] != us[1]
                        or us[0] != rows or ds[1] != base.tensors[key]["shape"][1]):
                    raise SystemExit(f"{module}: invalid text-encoder LoRA down/up shapes or rank")
                rank = np.float32(ds[0])
                alpha = rank
                if module + ".alpha" in lora.tensors:
                    values = lora.array(module + ".alpha").reshape(-1)
                    if values.size != 1 or not np.isfinite(values[0]):
                        raise SystemExit(f"{module}: LoRA alpha must be one finite value")
                    alpha = np.float32(values[0])
                    used.add(module + ".alpha")
                scale = np.float32(np.float32(strength * alpha) / rank)
                mods.setdefault(key, []).append((lora, module, first, rows, scale))
                used.update((down, up))
                matched += 1
        # Modules for checkpoint tensors the graph never reads (SDXL CLIP-L layer 11, SD1.5
        # layer 11 at clip skip 2) cannot change the output: noted, not counted as unmatched.
        unread = []
        for key in sorted(set(base.tensors) - set(sources)):
            for module, _, _ in text_targets(key, base.tensors[key]["shape"]):
                down, up = module + ".lora_down.weight", module + ".lora_up.weight"
                if down not in lora.tensors or up not in lora.tensors or down in used:
                    continue
                unread.append(module)
                used.update((down, up))
                if module + ".alpha" in lora.tensors:
                    used.add(module + ".alpha")
        text = [k for k in lora.tensors if k.startswith(TE_PREFIXES)]
        other = len(text) != len(lora.tensors)
        modules = sum(k.endswith((".lora_down.weight", ".lora_A.weight")) for k in text)
        unmatched = sorted(set(text) - used)
        reports.append((matched, modules, unmatched, sorted(unread)))
        if not matched and not other:
            raise SystemExit("LoRA matched no text-encoder tensors and has no UNet tensors")
    return mods, reports


def merged_tensor(base, key, entries):
    weight = base.array(key).copy()
    for lora, module, first, rows, scale in entries:
        down = lora.array(module + ".lora_down.weight")
        up = lora.array(module + ".lora_up.weight")
        if not (np.isfinite(down).all() and np.isfinite(up).all()):
            raise SystemExit(f"{module}: nonfinite text-encoder LoRA weight")
        delta = np.zeros((rows, weight.shape[1]), np.float32)
        for r in range(down.shape[0]):
            delta += up[:, r:r + 1] * down[r:r + 1, :]
        weight[first:first + rows] += scale * delta
    dtype = base.tensors[key]["dtype"]
    if dtype == "F16":
        return weight.astype("<f2")
    if dtype == "BF16":
        bits = weight.view(np.uint32).astype(np.uint64)
        return (((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF).astype("<u2")
    if dtype == "F64":
        return weight.astype("<f8")
    return weight.astype("<f4")


def merge(base_path, specs, out_path=None, recipe=None):
    """Returns {key: merged array in the stored dtype (BF16 as uint16 bits)}."""
    base = SafeTensors(base_path)
    sources = recipe_sources(recipe) if recipe else set(base.tensors)
    missing = sources - set(base.tensors)
    if missing:
        raise SystemExit(f"checkpoint has no CLIP tensor {sorted(missing)[0]}")
    loras = []
    for spec in specs:
        path, strength = parse_spec(spec)
        loras.append((SafeTensors(path), strength))
    mods, reports = plan(base, loras, sources)
    for spec, (matched, modules, unmatched, unread) in zip(specs, reports):
        print(f"text-encoder LoRA {spec}: {matched} of {modules} modules merged; "
              f"{len(unmatched)} unmatched text-encoder tensors")
        if unread:
            print(f"{len(unread)} modules for layers this graph does not read (no effect; first: '{unread[0]}')")
        if unmatched:
            print(f"warning: ignoring {len(unmatched)} unsupported or unmatched text-encoder adapter "
                  f"tensors (first: '{unmatched[0]}'); merging the matched CLIP layers")
    result = {key: merged_tensor(base, key, entries) for key, entries in sorted(mods.items())}
    if out_path:
        raw = bytearray(base.raw)
        for key, values in result.items():
            start, end = base.tensors[key]["data_offsets"]
            raw[base.base + start:base.base + end] = values.tobytes()
        with open(out_path, "wb") as handle:
            handle.write(raw)
        print(f"wrote {out_path}: {len(result)} merged tensors")
    return result


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    base, out, rest = argv[0], argv[1], argv[2:]
    recipe, specs = None, []
    while rest:
        flag = rest.pop(0)
        if flag == "--recipe" and rest:
            recipe = rest.pop(0)
        elif flag == "--lora" and rest:
            specs.append(rest.pop(0))
        else:
            raise SystemExit(__doc__)
    if not specs:
        raise SystemExit(__doc__)
    merge(base, specs, out, recipe)


if __name__ == "__main__":
    main(sys.argv[1:])
