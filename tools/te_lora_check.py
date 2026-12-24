#!/usr/bin/env python3
"""Text-encoder LoRA: compare the merged MNN CLIP with an independent LoRA loader.

componentconv merges kohya text-encoder LoRA into the checkpoint CLIPs, and
tests/test_te_lora.py checks it byte for byte against tools/te_lora_merge.py. Both were
written in this repository from the same reading of the kohya format, so a shared
misreading (module names, the CLIP-G q/k/v row order in the fused in_proj_weight, the
alpha / rank scale, the sign) would pass those tests. This tool measures the merge against
diffusers + PEFT instead: diffusers converts the kohya keys and splits the fused OpenCLIP
matrix itself, PEFT applies the adapter at run time, and the result is compared with the
componentconv CLIP run in MNN, on the same explicit token ids.

    te_lora_check.py --checkpoint base.safetensors --config CONFIG_DIR \
        --tokenizer tokenizer.json --lora lora.safetensors[:STRENGTH] \
        --family sdxl --base-out DIR --lora-out DIR [--report out.json]

CONFIG_DIR holds text_encoder/config.json (and text_encoder_2/config.json for SDXL), as
for tools/export_clip_components.py. --base-out and --lora-out are componentconv output
directories made from the same checkpoint without and with the LoRA. With --componentconv
BIN and --recipe-dir DIR (for example app/src/main/assets/components_sdxl) the tool makes
them itself under --work, giving componentconv --native-lora (default: --lora). Negative
controls give componentconv a different file, strength or sign there and run with
--expect mismatch; the tool then exits 0 only if it reports a mismatch.

For each CLIP output, over all prompts, with d = (output with LoRA) - (output without):
  effect cosine  cos(d_native, d_reference)
  effect gain    <d_native, d_reference> / <d_reference, d_reference>
  residual       |d_native - d_reference| / |d_reference|
  error ratio    relative RMSE native vs reference with LoRA, over the same without LoRA
A match needs the cosine and the gain inside their limits on every output. A CLIP the LoRA
does not train (no PEFT layer in the reference) must stay unchanged in the native output.
If the reference places no layer at all, or its effect is too small to judge, the run is
inconclusive whatever --expect says: a negative control cannot pass on an empty reference.
The same holds when the two sides differ too much without any LoRA (a wrong --clip-skip,
config or recipe). diffusers applies per-module alphas to the MLP layers only, so an adapter
whose text-encoder alphas differ (a resized one, for example) is refused as a reference.
The default limits are starting values, not measurements: set them from the first
run's positive and negative controls and record both in docs/LIMITS.md.

Requires torch, transformers, diffusers, peft, tokenizers, safetensors, accelerate and
MNN (a Linux host; not a CI test). tests/test_te_lora_check.py covers the numpy helpers,
tests/test_te_lora_diffusers.py the reference side on tiny synthetic CLIPs.
Exit status: 0 when the verdict is the expected one, 1 when it is not, 2 for an inconclusive
run or a setup error.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np

BOS, EOS = 49406, 49407
PROMPTS = (
    "a photo of a red fox sitting in a forest, detailed fur, soft daylight",
    "portrait of a woman with long dark hair, film grain, 85mm lens",
    "a watercolor painting of a lighthouse on a cliff at sunset",
    "an anime girl in a school uniform standing under cherry blossoms",
    "a futuristic city street at night, neon signs, rain, reflections",
    "",
)
LIMITS = {"min_effect": 1e-4, "min_cosine": 0.95, "min_gain": 0.9, "max_gain": 1.1,
          "max_base_error": 0.1}  # the last one is the limit of tools/export_clip_components.py


# ---------------------------------------------------------------- numpy helpers ----

def fixture_ids(body):
    """77 ids: BOS, the prompt's tokens, EOS, then EOS padding (Nightmare's CLIP input)."""
    body = list(body)
    if len(body) > 75:
        raise ValueError(f"prompt has {len(body)} tokens; at most 75 fit one CLIP window")
    return [BOS, *body, EOS] + [EOS] * (75 - len(body))


def encoders(family):
    """(MNN file, embedding suffix, width, outputs) per CLIP of a componentconv export."""
    if family == "sd15":
        return [("clip_v2.mnn", "", 768, ("last_hidden_state",))]
    if family == "sdxl":
        return [("clip.mnn", "", 768, ("last_hidden_state",)),
                ("clip_2.mnn", "_2", 1280, ("last_hidden_state", "pooled_output"))]
    raise ValueError(f"unknown family {family}")


def reference_layer(family, encoder, clip_skip):
    """(hidden_states index, final layer norm applied) of the graph's last_hidden_state.

    SD1.5 applies the final layer norm to hidden_states[-clip_skip]; SDXL takes the
    penultimate hidden state of both CLIPs without it (CLIP-L layer 11 is never read)."""
    if family == "sd15":
        if encoder != 1 or clip_skip not in (1, 2):
            raise ValueError("SD1.5 has one CLIP and clip skip 1 or 2")
        return -clip_skip, True
    if family == "sdxl" and encoder in (1, 2):
        return -2, False
    raise ValueError(f"no CLIP {encoder} for {family}")


def metrics(actual, expected):
    """Float64 comparison of two arrays of one shape."""
    a = np.asarray(actual, np.float64)
    b = np.asarray(expected, np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape {a.shape} against {b.shape}")
    difference = a - b
    norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
    return {
        "finite": bool(np.isfinite(a).all()),
        "max_abs_difference": float(np.abs(difference).max()) if a.size else 0.0,
        "relative_rmse": float(np.linalg.norm(difference) / norm_b) if norm_b else float("inf"),
        "cosine": float(np.sum(a * b) / (norm_a * norm_b)) if norm_a and norm_b else 0.0,
    }


def lora_effect(reference_base, reference_lora, native_base, native_lora):
    """How much of the reference LoRA effect the native CLIP carries (float64)."""
    rb, rl, nb, nl = (np.asarray(x, np.float64) for x in (reference_base, reference_lora, native_base, native_lora))
    d_ref, d_nat = rl - rb, nl - nb
    ref_energy = float(np.sum(d_ref * d_ref))
    ref_norm, nat_norm = np.sqrt(ref_energy), float(np.linalg.norm(d_nat))
    base_error = metrics(nb, rb)["relative_rmse"]
    lora_error = metrics(nl, rl)["relative_rmse"]
    return {
        "reference_effect": float(ref_norm / np.linalg.norm(rb)) if np.linalg.norm(rb) else 0.0,
        "native_effect": float(nat_norm / np.linalg.norm(nb)) if np.linalg.norm(nb) else 0.0,
        "effect_cosine": float(np.sum(d_nat * d_ref) / (nat_norm * ref_norm)) if nat_norm and ref_norm else 0.0,
        "effect_gain": float(np.sum(d_nat * d_ref) / ref_energy) if ref_energy else 0.0,
        "residual": float(np.linalg.norm(d_nat - d_ref) / ref_norm) if ref_norm else float("inf"),
        "base_relative_rmse": base_error,
        "lora_relative_rmse": lora_error,
        "error_ratio": float(lora_error / base_error) if base_error else float("inf"),
        "finite": bool(np.isfinite(nl).all() and np.isfinite(nb).all()),
    }


def judge(effect, limits=LIMITS):
    """Failure reasons for one output's effect; empty means the native merge matches."""
    reasons = []
    if not effect["finite"]:
        reasons.append("native output is not finite")
    # Written as "not >=" so a NaN metric fails too.
    if not effect["effect_cosine"] >= limits["min_cosine"]:
        reasons.append(f"effect cosine {effect['effect_cosine']:.4f} < {limits['min_cosine']}")
    if not limits["min_gain"] <= effect["effect_gain"] <= limits["max_gain"]:
        reasons.append(f"effect gain {effect['effect_gain']:.4f} outside [{limits['min_gain']}, {limits['max_gain']}]")
    return reasons


def verdict(outputs, limits=LIMITS):
    """(verdict, reasons) over {output: (PEFT layers in its CLIP, effect)}: "match", "mismatch",
    or "inconclusive" when the reference side gives nothing to compare with."""
    if not any(layers for layers, _ in outputs.values()):
        return "inconclusive", ["the reference placed no LoRA layer in any CLIP"]
    unusable, failures = [], []
    for name, (layers, effect) in outputs.items():
        if effect["base_relative_rmse"] > limits["max_base_error"]:
            unusable.append(f"{name}: the two sides differ by {effect['base_relative_rmse']:.3g} without any LoRA "
                            f"(limit {limits['max_base_error']:.3g}); check --clip-skip, --config and the recipe")
        elif not layers:  # this CLIP is not trained by the LoRA: the native one must not move
            if not effect["finite"] or not effect["native_effect"] < limits["min_effect"]:
                failures.append(f"{name}: native effect {effect['native_effect']:.3g}, but the reference "
                                "placed no LoRA layer in this CLIP")
        elif not effect["reference_effect"] >= limits["min_effect"]:
            unusable.append(f"{name}: reference effect {effect['reference_effect']:.3g} is below "
                            f"{limits['min_effect']:.3g}, too weak to judge")
        else:
            failures += [f"{name}: {reason}" for reason in judge(effect, limits)]
    if unusable:
        return "inconclusive", unusable + failures
    return ("mismatch" if failures else "match"), failures


def alpha_problem(ranks, alphas):
    """Why diffusers would scale this CLIP's modules wrongly, or None. `ranks` has one entry per
    module, `alphas` one per module that stores an alpha. diffusers matches per-module alphas to
    the MLP layers only (attention layers get the most common one), and one missing alpha gets
    the others' value, so the reference is right only for one alpha everywhere, or for none
    with a single rank."""
    if alphas and (len(alphas) != len(ranks) or len(set(alphas)) > 1):
        return (f"{len(alphas)} of {len(ranks)} modules store an alpha, with values "
                f"{sorted(set(alphas))[:4]}: diffusers does not scale such an adapter per module")
    if not alphas and len(set(ranks)) > 1:
        return f"no alpha and ranks {sorted(set(ranks))[:4]}: older diffusers scales these by one rank"
    return None


# ------------------------------------------------------- reference (diffusers) ----

def load_clip(checkpoint, config_dir, family, encoder):
    """The checkpoint's CLIP in float32, loaded as tools/export_clip_components.py does.

    CLIP-L is loaded into CLIPTextModelWithProjection too, with an unused zero projection:
    transformers 5.6 removed the `text_model` level from CLIPTextModel, but the checkpoint keys
    and diffusers' LoRA keys keep it, so neither would load there."""
    import gc
    import torch
    from accelerate import init_empty_weights
    from diffusers.loaders.single_file_utils import convert_ldm_clip_checkpoint, convert_open_clip_checkpoint
    from safetensors import safe_open
    from transformers import CLIPTextConfig, CLIPTextModelWithProjection

    config = CLIPTextConfig.from_pretrained(str(Path(config_dir) / ("text_encoder" if encoder == 1 else "text_encoder_2")),
                                            local_files_only=True)
    config._attn_implementation = "eager"
    with init_empty_weights():
        model = CLIPTextModelWithProjection(config)
    prefix = "cond_stage_model.transformer." if family == "sd15" else f"conditioner.embedders.{encoder - 1}."
    with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
        source = {key: handle.get_tensor(key) for key in handle.keys() if key.startswith(prefix)}
    mapped = convert_ldm_clip_checkpoint(source) if encoder == 1 else convert_open_clip_checkpoint(
        model, source, prefix="conditioner.embedders.1.model.")
    position_ids = "text_model.embeddings.position_ids"
    if position_ids in mapped and position_ids not in model.state_dict():
        del mapped[position_ids]
    if encoder == 1:
        mapped["text_projection.weight"] = torch.zeros(tuple(model.text_projection.weight.shape))
    model.load_state_dict(mapped, strict=True, assign=True)
    del mapped, source
    gc.collect()
    torch.set_num_threads(4)
    return model.float().eval()


def reference_outputs(model, family, encoder, clip_skip, ids):
    """{output: [prompts, 77, width] float32} with no attention mask, as the graph runs."""
    import torch
    index, final_norm = reference_layer(family, encoder, clip_skip)
    outputs = {"last_hidden_state": []}
    if encoder == 2:
        outputs["pooled_output"] = []
    with torch.no_grad():
        for row in ids:
            result = model(torch.tensor([row], dtype=torch.long), output_hidden_states=True)
            hidden = result.hidden_states[index]
            if final_norm:
                hidden = model.text_model.final_layer_norm(hidden)
            outputs["last_hidden_state"].append(hidden[0].numpy())
            if encoder == 2:
                normed = model.text_model.final_layer_norm(result.hidden_states[-1])
                outputs["pooled_output"].append(model.text_projection(normed)[0].numpy())
    return {name: np.stack(values) for name, values in outputs.items()}


def apply_reference_lora(model, family, encoder, lora_path, strength):
    """Loads the kohya file through diffusers' own converter into PEFT, at `strength`.
    Returns the number of PEFT LoRA layers placed in this CLIP."""
    try:
        from diffusers.loaders.lora_pipeline import StableDiffusionLoraLoaderMixin, StableDiffusionXLLoraLoaderMixin
    except ImportError:  # diffusers before 0.29
        from diffusers.loaders import LoraLoaderMixin as StableDiffusionLoraLoaderMixin
        from diffusers.loaders import StableDiffusionXLLoraLoaderMixin
    from peft.tuners.lora import LoraLayer
    mixin = StableDiffusionLoraLoaderMixin if family == "sd15" else StableDiffusionXLLoraLoaderMixin
    loaded = mixin.lora_state_dict(str(lora_path))
    state_dict, alphas = loaded[0], loaded[1]
    prefix = "text_encoder" if encoder == 1 else "text_encoder_2"
    if not any(key.startswith(prefix + ".") for key in state_dict):
        return 0
    problem = alpha_problem(
        [value.shape[0] for key, value in state_dict.items()
         if key.startswith(prefix + ".") and key.endswith((".down.weight", ".lora_A.weight"))],
        [float(value) for key, value in (alphas or {}).items() if key.startswith(prefix + ".")])
    if problem:
        raise SystemExit(f"{lora_path}: not usable as the reference adapter for CLIP-{encoder}: {problem}")
    mixin.load_lora_into_text_encoder(state_dict, network_alphas=alphas, text_encoder=model,
                                      prefix=prefix, lora_scale=1.0, adapter_name="te_check")
    layers = [module for module in model.modules() if isinstance(module, LoraLayer)]
    for layer in layers:  # diffusers' scale_lora_layers, written out
        layer.scale_layer(float(strength))
    return len(layers)


# -------------------------------------------------------------- native (MNN) ----

def native_outputs(out_dir, mnn_file, suffix, width, names, ids):
    """Runs a componentconv CLIP in MNN on token_emb[ids] + pos_emb, as Nightmare feeds it."""
    import MNN
    out_dir = Path(out_dir)
    interpreter = MNN.Interpreter(str(out_dir / mnn_file))
    session = interpreter.createSession({"backend": "CPU", "numThread": 4, "precision": "high"})
    tokens = np.memmap(out_dir / f"token_emb{suffix}.bin", dtype=np.float16, mode="r", shape=(49408, width))
    positions = np.fromfile(out_dir / f"pos_emb{suffix}.bin", dtype=np.float32).reshape(77, width)
    outputs = {name: [] for name in names}
    for row in ids:
        value = np.ascontiguousarray((tokens[np.asarray(row)].astype(np.float32) + positions)[None])
        target = interpreter.getSessionInput(session, "input_embedding")
        if tuple(target.getShape()) != value.shape:
            raise SystemExit(f"{mnn_file}: input shape {target.getShape()} is not {value.shape}")
        target.copyFrom(MNN.Tensor(value.shape, MNN.Halide_Type_Float, value, MNN.Tensor_DimensionType_Caffe))
        status = interpreter.runSession(session)
        if status not in (0, None):
            raise SystemExit(f"{mnn_file}: MNN run failed ({status})")
        available = interpreter.getSessionOutputAll(session)
        for name in names:
            if name not in available:
                raise SystemExit(f"{mnn_file}: no output {name}; outputs are {sorted(available)}")
            tensor = available[name]
            host = MNN.Tensor(tensor.getShape(), MNN.Halide_Type_Float, np.zeros(tensor.getShape(), np.float32),
                              MNN.Tensor_DimensionType_Caffe)
            tensor.copyToHostTensor(host)
            outputs[name].append(np.array(host.getNumpyData(), copy=True).reshape(77, -1))
    return {name: np.stack(values) for name, values in outputs.items()}


def run_componentconv(binary, recipe_dir, checkpoint, out_dir, spec):
    command = [str(binary), str(recipe_dir), str(checkpoint), str(out_dir)] + (["--lora", spec] if spec else [])
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"componentconv failed ({result.returncode}): {result.stderr.strip()}")
    return [line for line in result.stdout.splitlines() if "text-encoder" in line or "does not read" in line]


# ---------------------------------------------------------------------- main ----

def check(args):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from te_lora_merge import parse_spec
    from tokenizers import Tokenizer

    lora_path, strength = parse_spec(args.lora)
    report = {"checkpoint": str(args.checkpoint), "lora": str(lora_path), "strength": float(strength),
              "family": args.family, "clip_skip": args.clip_skip if args.family == "sd15" else None,
              "native_lora": args.native_lora or args.lora, "expect": args.expect, "limits": dict(LIMITS),
              "componentconv_log": [], "outputs": {}}
    for key in LIMITS:
        report["limits"][key] = getattr(args, key)
    base_out, lora_out = args.base_out, args.lora_out
    if args.componentconv:
        if not args.recipe_dir:
            raise SystemExit("--componentconv needs --recipe-dir")
        work = Path(args.work)
        work.mkdir(parents=True, exist_ok=True)
        base_out, lora_out = work / "base", work / "lora"
        run_componentconv(args.componentconv, args.recipe_dir, args.checkpoint, base_out, None)
        report["componentconv_log"] = run_componentconv(args.componentconv, args.recipe_dir, args.checkpoint,
                                                        lora_out, args.native_lora or args.lora)
        for line in report["componentconv_log"]:
            print("componentconv:", line, flush=True)
    elif not (base_out and lora_out):
        raise SystemExit("give --base-out and --lora-out, or --componentconv with --recipe-dir")

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    prompts = list(args.prompt) if args.prompt else list(PROMPTS)
    ids = [fixture_ids(tokenizer.encode(text, add_special_tokens=False).ids) for text in prompts]
    report["prompts"], report["ids"] = prompts, ids

    judged = {}
    for encoder, (mnn_file, suffix, width, names) in enumerate(encoders(args.family), start=1):
        model = load_clip(args.checkpoint, args.config, args.family, encoder)
        reference_base = reference_outputs(model, args.family, encoder, args.clip_skip, ids)
        layers = apply_reference_lora(model, args.family, encoder, lora_path, strength)
        reference_lora = reference_outputs(model, args.family, encoder, args.clip_skip, ids)
        del model
        native_base = native_outputs(base_out, mnn_file, suffix, width, names, ids)
        native_lora = native_outputs(lora_out, mnn_file, suffix, width, names, ids)
        print(f"CLIP-{encoder} ({mnn_file}): {layers} PEFT LoRA layers in the reference", flush=True)
        for name in names:
            key = f"clip{encoder}.{name}"
            effect = lora_effect(reference_base[name], reference_lora[name], native_base[name], native_lora[name])
            per_prompt = [lora_effect(reference_base[name][i], reference_lora[name][i],
                                      native_base[name][i], native_lora[name][i]) for i in range(len(ids))]
            if name == "pooled_output":  # the row the UNet reads: the first EOS
                rows = [row.index(EOS) for row in ids]
                pick = lambda x: np.stack([x[i, rows[i]] for i in range(len(ids))])
                effect["eos_row"] = lora_effect(pick(reference_base[name]), pick(reference_lora[name]),
                                                pick(native_base[name]), pick(native_lora[name]))
            judged[key] = (layers, effect)
            report["outputs"][key] = {"peft_layers": layers, "all_prompts": effect, "per_prompt": per_prompt}
            print(f"{key}: effect {effect['reference_effect']:.4g} (native {effect['native_effect']:.4g}), "
                  f"cosine {effect['effect_cosine']:.5f}, gain {effect['effect_gain']:.4f}, "
                  f"residual {effect['residual']:.4f}, error ratio {effect['error_ratio']:.3f}", flush=True)

    report["verdict"], report["reasons"] = verdict(judged, report["limits"])
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    for reason in report["reasons"]:
        print(f"  {reason}", flush=True)
    print(f"verdict: {report['verdict']} (expected {args.expect})", flush=True)
    if report["verdict"] == "inconclusive":
        return 2
    return 0 if report["verdict"] == args.expect else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path, help="holds text_encoder/ (and text_encoder_2/)")
    parser.add_argument("--tokenizer", required=True, type=Path, help="components_<family>/tokenizer.json")
    parser.add_argument("--lora", required=True, help="the reference adapter, path[:strength]")
    parser.add_argument("--family", required=True, choices=["sd15", "sdxl"])
    parser.add_argument("--clip-skip", type=int, choices=[1, 2], default=2,
                        help="SD1.5 graph: 2 for components_sd15 (the default), 1 for components_sd15/clip_skip1")
    parser.add_argument("--base-out", type=Path, help="componentconv output without LoRA")
    parser.add_argument("--lora-out", type=Path, help="componentconv output with the LoRA")
    parser.add_argument("--componentconv", type=Path, help="make both outputs with this binary")
    parser.add_argument("--recipe-dir", type=Path, help="directory holding clip_recipe.bin")
    parser.add_argument("--work", type=Path, default=Path("te_lora_check_work"))
    parser.add_argument("--native-lora", help="what componentconv merges instead of --lora (negative controls)")
    parser.add_argument("--expect", choices=["match", "mismatch"], default="match")
    parser.add_argument("--prompt", action="append", help="replaces the built-in prompts; repeatable")
    parser.add_argument("--report", type=Path)
    for key, value in LIMITS.items():
        parser.add_argument("--" + key.replace("_", "-"), type=float, default=value)
    args = parser.parse_args(argv)
    try:
        return check(args)
    except SystemExit as error:
        if isinstance(error.code, str):
            print(f"error: {error.code}", file=sys.stderr)
            return 2
        raise
    except Exception:  # a missing package, an API change, a bad file: never a verdict
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    sys.exit(main())
