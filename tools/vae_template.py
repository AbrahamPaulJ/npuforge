#!/usr/bin/env python3
"""Author checkpoint-replaceable QNN VAE templates, without exporting a UNet.

Run export with a local standard AutoencoderKL config and checkpoint, then run
qnn-onnx-converter with --float_bitwidth 16 --float_bias_bitwidth 16 --preserve_io
and a fixed --input_dim: SD1.5 uses encoder 1,3,512,512 / decoder 1,4,64,64;
SDXL uses encoder 1,3,1024,1024 / decoder 1,4,128,128.
An integer SD1.5 VAE (chips without FP16) instead converts with --act_bitwidth 16
--weights_bitwidth 8 --bias_bitwidth 32 --use_per_channel_quantization
--preserve_io layout and --quantization_overrides holding fixed activation
encodings (notes/2026-12-01-integer-vae.md); its pack gate allows the integer
bias tolerance in gate_quantized().
Run recipe against each emitted model.cpp/model.bin pair, then tpl_patch.py and
qnn-model-lib-generator as for the UNet. SDK-generated artifacts stay untracked.

The export traces 64px examples with dynamic spatial axes, avoiding a full-size
attention allocation during authoring. Runtime dimensions are fixed by QNN's
converter. No image/latent scaling is included: the generator owns that math.
"""
import argparse
import json
import math
from pathlib import Path


def export(args):
    import numpy as np
    import torch
    from accelerate import init_empty_weights
    from diffusers import AutoencoderKL
    from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
    from safetensors import safe_open

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    config = AutoencoderKL.load_config(args.config)
    with init_empty_weights():
        vae = AutoencoderKL.from_config(config)
    with safe_open(args.checkpoint, framework="pt", device="cpu") as source:
        state = {key: source.get_tensor(key) for key in source.keys()
                 if key.startswith("first_stage_model.")}
    mapped = convert_ldm_vae_checkpoint(state, config)
    vae.load_state_dict(mapped, strict=True, assign=True)
    vae = vae.float().eval()
    del state, mapped

    class Encoder(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.vae = model

        def forward(self, image):
            posterior = self.vae.encode(image).latent_dist
            return posterior.mean, posterior.std

    class Decoder(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.vae = model

        def forward(self, latent):
            return self.vae.decode(latent, return_dict=False)[0]

    for name, model, shape, outputs in (
        ("vae_encoder", Encoder(vae), (1, 3, 64, 64), ["mean", "std"]),
        ("vae_decoder", Decoder(vae), (1, 4, 8, 8), ["output"]),
    ):
        destination = Path(args.output) / name
        destination.mkdir(parents=True, exist_ok=True)
        sample = torch.randn(shape)
        with torch.no_grad():
            expected = model(sample)
            values = expected if isinstance(expected, tuple) else (expected,)
            np.savez(destination / "reference.npz", input=sample.numpy(),
                     **{key: value.numpy() for key, value in zip(outputs, values)})
            axes = {"input": {2: "input_height", 3: "input_width"}}
            axes.update({key: {2: "output_height", 3: "output_width"} for key in outputs})
            torch.onnx.export(model, sample, str(destination / "model.onnx"),
                              input_names=["input"], output_names=outputs,
                              dynamic_axes=axes, opset_version=17)
        print(f"Exported {name}; strict checkpoint load passed; reference {shape}", flush=True)


def recipe(args):
    from safetensors import safe_open
    from tpl_apply import finalize, apply as apply_recipe
    from tpl_pack import identity
    from tpl_pack_trim import main as trim
    from tpl_recipe import discover
    from tpl_recipe_bin import main as binary_recipe

    root = Path(args.model)
    destination = Path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    discover(str(root / "model.cpp"), str(root / "model.bin"), args.checkpoint,
             str(root / "recipe_raw.json"), source_prefix="first_stage_model.", reject_ambiguous=True)
    finalize(str(root / "model.cpp"), str(root / "recipe_raw.json"), str(root / "recipe.json"))
    data = json.loads((root / "recipe.json").read_text())
    entries = data["entries"]
    used = {entry["source"] for entry in entries if entry.get("source")}
    prefixes = ("first_stage_model.encoder.", "first_stage_model.quant_conv.") if args.component == "vae_encoder" else (
        "first_stage_model.decoder.", "first_stage_model.post_quant_conv.")
    with safe_open(args.checkpoint, framework="np") as source:
        expected = {key for key in source.keys() if key.startswith(prefixes)}
        if used != expected:
            raise ValueError(f"Incomplete VAE mapping: missing={sorted(expected-used)}, extra={sorted(used-expected)}")
        requirements = {"tensors": [{"name": key, "shape": list(source.get_slice(key).get_shape()),
                                      "dtypes": ["F16", "F32", "BF16"]} for key in sorted(used)]}
    # A template constant must never conceal an unmapped checkpoint-sized tensor.
    constants = [entry for entry in entries if entry["rule"] == "template"]
    if any(math.prod(entry["dims"]) > 4 for entry in constants):
        raise ValueError(f"Unexpected non-scalar VAE constants: {constants}")
    binary_recipe(str(root / "recipe.json"), str(destination / "recipe.bin"))
    identity(str(root / "model.cpp"), str(root / "model.bin"), str(root / "identity.pack"))
    trim(str(root / "recipe.json"), str(root / "identity.pack"), str(destination / "tpl_trim.pack"))
    apply_recipe(str(root / "recipe.json"), str(destination / "tpl_trim.pack"), args.checkpoint,
                 str(root / "reference.pack"))
    gate_quantized(root / "reference.pack", root / "identity.pack", entries)
    (destination / "sources.txt").write_text("\n".join(sorted(used)) + "\n")
    (destination / "requirements.json").write_text(json.dumps(requirements, indent=2) + "\n")
    print(f"Mapped {len(used)} checkpoint tensors and {len(constants)} graph constants; reference pack "
          "matches the converter's weights within the integer tolerance above")


# Integer (W8A16) VAE: the converter's int32 biases carry float rounding noise the checkpoint cannot
# reproduce. Measured on the SD1.5 decoder (2026-12-01): GroupNorm beta (i32_scalar) up to 128 units,
# 1 unit in single conv-bias elements (i32_axis_bias). Every other entry, and every scale, must match
# exactly. The same i32_scalar tolerance gates the UNet templates (tpl_apply.compare).
TOLERANCE = {"i32_scalar": 128, "i32_axis_bias": 1}


def gate_quantized(reconstructed, emitted, entries):
    import numpy as np
    from tpl_apply import read_pack
    types = {"QNN_DATATYPE_SFIXED_POINT_8": np.int8, "QNN_DATATYPE_UFIXED_POINT_8": np.uint8,
             "QNN_DATATYPE_SFIXED_POINT_32": np.int32, "QNN_DATATYPE_UFIXED_POINT_16": np.uint16,
             "QNN_DATATYPE_FLOAT_16": np.uint16, "QNN_DATATYPE_FLOAT_32": np.uint32}
    rule = {entry["binvar"]: entry for entry in entries}
    a, b = read_pack(str(reconstructed)), read_pack(str(emitted))
    if [x[0] for x in a] != [x[0] for x in b]:
        raise ValueError("pack entry order differs from the converter's")
    worst = {}
    for (name, pa, ba), (_, pb, bb) in zip(a, b):
        if pa != pb:
            raise ValueError(f"{name}: quantization scales differ from the converter's")
        if ba == bb:
            continue
        entry = rule[name]
        limit = TOLERANCE.get(entry["rule"], 0)
        t = types[entry["dtype"]]
        d = int(np.abs(np.frombuffer(ba, t).astype(np.int64) - np.frombuffer(bb, t).astype(np.int64)).max())
        if d > limit:
            raise ValueError(f"{name} ({entry['rule']}): differs by {d} units from the converter's weights")
        worst[entry["rule"]] = max(worst.get(entry["rule"], 0), d)
    print("pack gate passed; integer differences within tolerance:", worst or "none")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export_parser = commands.add_parser("export")
    export_parser.add_argument("--checkpoint", required=True)
    export_parser.add_argument("--config", required=True)
    export_parser.add_argument("--output", required=True)
    recipe_parser = commands.add_parser("recipe")
    recipe_parser.add_argument("--checkpoint", required=True)
    recipe_parser.add_argument("--model", required=True)
    recipe_parser.add_argument("--component", choices=["vae_encoder", "vae_decoder"], required=True)
    recipe_parser.add_argument("--output", required=True)
    args = parser.parse_args()
    {"export": export, "recipe": recipe}[args.command](args)


if __name__ == "__main__":
    main()
