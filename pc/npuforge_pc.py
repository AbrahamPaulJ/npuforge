#!/usr/bin/env python3
"""npuforge-pc: convert SD1.5 / SDXL checkpoints into Nightmare Mobile exports on a PC.

The same conversion the npuforge Android app runs on a phone (ConvertService.kt), on an
x86_64 Linux host (WSL works): the same template assets, the same weight writers (tplconv
and componentconv, built for x86 from the same source and flags), the same export zip and
manifest. The difference is the compile: the phone compiles for its own HTP; here QAIRT's
x86 compiler builds for any target in TARGETS, the way the app's "Build for" older-chip
path does (docs/LIMITS.md): the app's ARM template lib is recorded with the weight pack
(graphrec_record, run under qemu-aarch64 through aload) and the recording is compiled by
the x86 qnn-context-binary-generator for the target's dsp_arch, soc_model and VTCM.

Python 3.8+, standard library only. Everything else comes from the PC kit (pc/build_kit.sh,
docs/PC.md). Usage: npuforge_pc.py --help.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import graphrec_int_io  # noqa: E402

VERSION = "1.0"
PRODUCER = "npuforge-pc " + VERSION
QAIRT = "2.50.0.260828"

# --------------------------------------------------------------------------- targets


class Target:
    """An HTP compile target: QNN dsp_arch, soc_model (QnnTypes.h) and graph VTCM (MB).

    fp16=False: QAIRT rejects FP16 ops for that SoC, so SD1.5 takes the integer VAE and
    SDXL is refused (OldChip.Target.fp16, docs/LIMITS.md)."""

    def __init__(self, id, arch, soc, vtcm, fp16=True, chips="", note=""):
        self.id, self.arch, self.soc, self.vtcm, self.fp16 = id, arch, soc, vtcm, fp16
        self.chips, self.note = chips, note


# The app's own targets (OldChip.Target) plus the arches the app compiles for natively.
# Contexts run on their own arch or newer. Only v79 has been loaded on a phone from a PC
# build so far; see docs/PC.md for what each row has been measured on.
TARGETS = [
    # QAIRT 2.50 names SoC 103 SM8975. ⚠ The SoC number decides the HTP: arch 85 with SoC 87 compiled a v81 context.
    Target("v85", 85, 103, 8, chips="SM8975 (8 Elite Gen 6)",
           note="UNTESTED: compiles on a PC, no phone has loaded one; SD1.5 only so far"),
    Target("v81", 81, 87, 8, chips="SM8850 (8 Elite Gen 5)"),
    Target("v79", 79, 69, 8, chips="SM8750 (8 Elite)"),
    Target("v75", 75, 57, 8, chips="SM8650 (8 Gen 3)"),
    Target("v73", 73, 43, 8, chips="SM8550 (8 Gen 2)"),
    Target("v73_4mb", 73, 68, 4, fp16=False, chips="SM8635 (8s Gen 3)", note="integer SD1.5 VAE; no SDXL"),
    Target("v73_2mb", 73, 68, 2, fp16=False, chips="any v73 (2 MB floor)", note="integer SD1.5 VAE; no SDXL"),
    Target("v73_nofp16", 73, 85, 8, fp16=False, chips="SM8735 (8s Gen 4)",
           note="integer SD1.5 VAE; no SDXL; VTCM 8 MB measured (--device_info)"),
    Target("v69", 69, 36, 8, chips="SM8450 / SM8475 (8 Gen 1 / 8+ Gen 1)", note="SD1.5 only"),
    # v68 has no fp16 HTP ops: the fp16 VAE failed to prepare (QNN_Convert, GroupNorm), 2026-12-01.
    Target("v68", 68, 30, 8, fp16=False, chips="SM8350 (888)",
           note="experimental, integer SD1.5 VAE; the app does not support v68"),
]

# SoC models QAIRT 2.50's x86 compiler refuses FP16 for ("The SocModel doesn't support FP16"), as in
# OldChip.NO_FP16_SOCS: SM8635, SM8735 (2026-12-01), SM7675, SM7635, SM7750 (2026-12-24, no phone
# tried). The last three have no row above because their VTCM is unknown: name them with
# custom:...,vtcm=<MB>. Without vtcm= a custom target asks for 8 MB, the default for any SoC.
NO_FP16_SOCS = {68, 85, 70, 73, 86}


def find_target(spec):
    """A target id from TARGETS, or custom:arch=73,soc=43,vtcm=8[,fp16=0]. Without fp16=, a SoC in
    NO_FP16_SOCS gets fp16 off and any other gets it on."""
    for t in TARGETS:
        if t.id == spec:
            return t
    if spec.startswith("custom:"):
        kv = dict(p.split("=", 1) for p in spec[7:].split(",") if "=" in p)
        try:
            arch, soc, vtcm = int(kv["arch"]), int(kv["soc"]), int(kv.get("vtcm", "8"))
        except (KeyError, ValueError):
            raise Failure("a custom target needs arch=<int>,soc=<int>[,vtcm=<MB>][,fp16=0|1]")
        fp16 = kv.get("fp16", "0" if soc in NO_FP16_SOCS else "1") not in ("0", "false", "no")
        return Target("v%d_soc%d" % (arch, soc) + ("" if vtcm == 8 else "_%dmb" % vtcm), arch, soc, vtcm, fp16,
                      chips="custom", note="custom target")
    raise Failure("unknown target %r; run `targets` for the list, or use custom:arch=..,soc=..,vtcm=.." % spec)


def parse_targets(spec):
    """--target's comma list. A comma followed by key= stays inside a custom spec, so
    "custom:arch=73,soc=68,vtcm=4,v79" is two targets, not four broken ones."""
    ts = [find_target(t.strip()) for t in re.split(r",(?![a-z0-9_]+=)", spec or "") if t.strip()]
    if not ts:
        raise Failure("no target given")
    return ts


# --------------------------------------------------------------------------- models

SD15_COMPONENTS = ["clip_v2.mnn", "pos_emb.bin", "token_emb.bin", "tokenizer.json",
                   "vae_encoder.bin", "vae_decoder.bin"]
SDXL_COMPONENTS = ["clip.mnn", "clip_2.mnn", "clip_2.mnn.weight", "tokenizer.json",
                   "pos_emb.bin", "token_emb.bin", "pos_emb_2.bin", "token_emb_2.bin",
                   "vae_encoder.bin", "vae_decoder.bin"]


class Model:
    def __init__(self, name, template, components_dir, components):
        self.name, self.template, self.components_dir, self.components = name, template, components_dir, components

    @property
    def is_sdxl(self):
        return self.name in ("SDXL", "SDXL_SWAP")


MODELS = {
    "SD15": Model("SD15", "template", "components_sd15", SD15_COMPONENTS),
    "SD15_INPAINT": Model("SD15_INPAINT", "template_inpaint", "components_sd15", SD15_COMPONENTS),
    "SD15_SWAP": Model("SD15_SWAP", "template_swap", "components_sd15", SD15_COMPONENTS),
    "SDXL": Model("SDXL", "template_sdxl", "components_sdxl", SDXL_COMPONENTS),
    "SDXL_SWAP": Model("SDXL_SWAP", "template_sdxl_swap", "components_sdxl", SDXL_COMPONENTS),
}

# Converter.SWAP_FEATURES and Converter.UNOFFERED.
SWAP_FEATURES = ["lora", "cn", "ip", "inp", "conv", "freeu", "pag", "couple"]
UNOFFERED = {"SDXL_SWAP": {"inp", "conv", "freeu", "pag", "couple"}}
SWAP_MARKER, IP_MARKER, FEATURES_MARKER, V_PRED_MARKER = (
    "lora_targets.json", "ip_targets.json", "swap_features.json", "V_PRED")

# Downloads, pinned exactly as the app pins them (SdxlVae.kt, InpaintDiff.kt).
SDXL_VAE = dict(
    path="madebyollin/sdxl-vae-fp16-fix/resolve/207b116dae70ace3637169f1ddd2434b91b3a8cd/sdxl.vae.safetensors",
    name="sdxl.vae.fp16fix.safetensors", size=334_641_162,
    sha256="235745af8d86bf4a4c1b5b4f529868b37019a10f7c0b2e79ad0abca3a22bc6e1")
SDXL_VAE_RECIPE = "fp16fix-235745af;qairt-%s;tpl-1" % QAIRT
INPAINT_DIFF = {
    False: dict(path="AbrahamPJ/npuforge-sd15-inpaint-diff/resolve/main/sd15inp_diff_f16.safetensors",
                name="sd15inp_diff_f16.safetensors", size=1_719_165_856,
                sha256="9f08e2684fc2c6261e705e28ff437fd0fae569b1dcf62336afef5994beb6d487"),
    True: dict(path="AbrahamPJ/npuforge-sdxl-inpaint-diff/resolve/main/sdxl_inpaint_diff_f16.safetensors",
               name="sdxl_inpaint_diff_f16.safetensors", size=5_135_203_248,
               sha256="2cc2aee6a13b3b0b62217f9b2ed722860b09a2acb7d25746e64bd6c698e29c2b"),
}
HF_HOSTS = ["https://huggingface.co", "https://hf-mirror.com"]


class Failure(Exception):
    pass


def fp16_rejected(log):
    """Whether a compile log is QAIRT refusing an FP16 graph on a SoC without fp16. Its lines read
    "validating node QNN_DATATYPE_FLOAT_32_converted_input_QNN_DATATYPE_FLOAT_16 failed" and
    "got MODEL_GRAPH_OP_VALIDATION_ERROR" (an SM8735, npuforge 1.0.13); neither contains "validate",
    which this check looked for up to 2026-12-24, so it never matched. Both words must be on one
    line: the error replaces the generator's tail, so an info line naming a FLOAT_16 tensor beside
    an unrelated validation line must not turn another failure into this one."""
    return any("FLOAT_16" in line and ("VALIDATION_ERROR" in line or "validat" in line)
               for line in log.splitlines())


def log(msg):
    print("[npuforge-pc] " + msg, flush=True)


# --------------------------------------------------------------------------- kit


class Kit:
    """The PC kit (pc/build_kit.sh): tools, QAIRT x86 files and the app's assets."""

    def __init__(self, root):
        self.root = os.path.abspath(root)
        info = os.path.join(self.root, "kit.json")
        if not os.path.isfile(info):
            raise Failure("%s is not an npuforge PC kit (no kit.json); see docs/PC.md" % self.root)
        self.info = json.load(open(info))
        self.assets = os.path.join(self.root, "assets")
        self.bin = os.path.join(self.root, "bin")
        self.qlib = os.path.join(self.root, "qairt", "lib")
        self.qbin = os.path.join(self.root, "qairt", "bin")
        # bin/ and qairt/bin/ launchers run the x86/ programs with the kit's own glibc
        # (qairt/lib/ld-linux-x86-64.so.2), so the host's glibc version does not matter.
        for f in ["bin/tplconv", "bin/componentconv", "bin/qemu-aarch64", "arm/graphrec_record",
                  "qairt/bin/qnn-context-binary-generator", "qairt/bin/qnn-context-binary-utility",
                  "x86/tplconv", "x86/componentconv", "x86/qnn-context-binary-generator",
                  "x86/qnn-context-binary-utility", "qairt/lib/ld-linux-x86-64.so.2", "qairt/lib/libQnnHtp.so",
                  "qairt/lib/libQnnHtpNetRunExtensions.so", "qairt/lib/libgraphrec_replay_x86.so"]:
            p = os.path.join(self.root, f)
            if not os.path.isfile(p):
                raise Failure("the kit is missing %s" % f)
            if (f.startswith(("bin/", "arm/", "qairt/bin/", "x86/")) or f.endswith("ld-linux-x86-64.so.2")) \
                    and not os.access(p, os.X_OK):
                os.chmod(p, os.stat(p).st_mode | 0o111)

    @property
    def key(self):
        return "kit-%s-%s" % (self.info.get("kit_version"), self.info.get("assets_sha256", "")[:12])

    def asset(self, *parts):
        return os.path.join(self.assets, *parts)

    def read_asset(self, *parts):
        with open(self.asset(*parts), "rb") as f:
            return f.read()

    def qairt_env(self, extra=None):
        env = dict(os.environ)
        # No LD_LIBRARY_PATH: the launchers pass --library-path to the kit's loader, and the kit's
        # glibc in LD_LIBRARY_PATH would be loaded into the host's /bin/sh as well.
        env.pop("LD_LIBRARY_PATH", None)
        env.update(extra or {})
        return env


# --------------------------------------------------------------------------- tools


def run(cmd, env=None, cwd=None, logf=None, label=None):
    """Runs a tool, streaming its output to the console (condensed) and the log."""
    t0 = time.time()
    if logf:
        logf.write("$ %s\n" % " ".join(cmd))
        logf.flush()
    p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    tail = []
    last_pct = None
    for raw in p.stdout:
        line = raw.decode("utf-8", "replace").rstrip()
        if logf:
            logf.write(line + "\n")
        tail = (tail + [line])[-60:]
        m = re.findall(r"(\d{1,3})%", line)
        if m:
            if m[-1] != last_pct and int(m[-1]) % 10 == 0:
                last_pct = m[-1]
                print("    %s %s%%" % (label or "", m[-1]), flush=True)
            continue
        if "ERROR" in line or "FATAL" in line or "[graphrec] recorded" in line:
            print("    " + line[:200], flush=True)
    rc = p.wait()
    dt = time.time() - t0
    if logf:
        logf.write("rc=%d (%.1f s)\n" % (rc, dt))
        logf.flush()
    if rc != 0:
        raise Failure("%s failed (rc %d):\n%s" % (os.path.basename(cmd[0]), rc, "\n".join(tail[-25:])))
    return dt, "\n".join(tail)


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def download(spec, cache_dir):
    """Downloads a pinned Hugging Face file once (resuming, size + SHA-256 checked).

    ⚠ Only a file of the full size is checked and, when wrong, removed. A connection that closes
    early ends the read loop without an exception (http.client returns b"" there), and the
    partial file used to be taken for the download, fail the check and be deleted: a 5 GB file on
    a poor line never arrived. A partial file is now kept for the next host and the next run."""
    os.makedirs(cache_dir, exist_ok=True)
    dst = os.path.join(cache_dir, spec["name"])
    stamp = dst + ".sha256"
    if os.path.isfile(dst) and os.path.getsize(dst) == spec["size"]:
        if os.path.isfile(stamp) and open(stamp).read().strip() == spec["sha256"]:
            return dst
        if sha256_file(dst) == spec["sha256"]:
            open(stamp, "w").write(spec["sha256"])
            return dst
        os.remove(dst)
    part = dst + ".part"
    last_err = None
    for host in HF_HOSTS:
        have = os.path.getsize(part) if os.path.isfile(part) else 0
        if have > spec["size"]:  # not this file: start again
            os.remove(part)
            have = 0
        if have == spec["size"]:
            # All bytes are here: a run stopped before the check below. Asking for the bytes
            # after the last one gives HTTP 416 from every host, on every run.
            break
        try:
            req = urllib.request.Request("%s/%s" % (host, spec["path"]), headers={"User-Agent": "npuforge-pc"})
            if have:
                req.add_header("Range", "bytes=%d-" % have)
            log("downloading %s from %s (%d MB)" % (spec["name"], host, spec["size"] // 1_000_000))
            with urllib.request.urlopen(req, timeout=60) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
                done = have if r.status == 206 else 0
                shown = -1
                while True:
                    b = r.read(1 << 22)
                    if not b:
                        break
                    f.write(b)
                    done += len(b)
                    pct = done * 100 // spec["size"]
                    if pct // 10 != shown:
                        shown = pct // 10
                        print("    %d%%" % pct, flush=True)
            if done < spec["size"]:
                raise IOError("the connection closed after %d of %d bytes" % (done, spec["size"]))
            break
        except Exception as e:  # try the mirror, keeping the partial file
            last_err = e
            log("download from %s failed: %s" % (host, e))
    else:
        raise Failure("could not download %s: %s (rerun to resume)" % (spec["name"], last_err))
    if os.path.getsize(part) != spec["size"] or sha256_file(part) != spec["sha256"]:
        os.remove(part)
        raise Failure("%s failed verification; removed, please retry" % spec["name"])
    os.replace(part, dst)
    open(stamp, "w").write(spec["sha256"])
    return dst


# --------------------------------------------------------------------------- checkpoint


def truncation_refusal(size, header_size, data_end):
    """CheckpointInfo.truncationRefusal: why a file shorter than its header describes (a download
    that stopped) cannot convert, or None. Without it the text encoders, and for SDXL the VAE, were
    built before tplconv stopped on the first tensor that was not there."""
    need = 8 + header_size + data_end
    if size >= need:
        return None
    return ("This checkpoint file is incomplete (%d of %d MB): download or copy it again."
            % (size // 1000000, (need + 999999) // 1000000))


def read_header(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        raw = f.read(8)
        n = struct.unpack("<Q", raw)[0] if len(raw) == 8 else 0
        if n <= 0 or n > 100 * 1024 * 1024:
            raise Failure("%s does not look like a .safetensors file" % path)
        refusal = truncation_refusal(size, n, 0)
        if refusal:
            raise Failure(refusal)
        header = json.loads(f.read(n).decode("utf-8"))
    ends = [t["data_offsets"][1] for k, t in header.items() if k != "__metadata__" and "data_offsets" in t]
    refusal = truncation_refusal(size, n, max(ends, default=0))
    if refusal:
        raise Failure(refusal)
    return header


def detect_prediction(header):
    """What a checkpoint says about its prediction type: ("eps" or "v", where it says so), or
    (None, None) when it says nothing. Same order as the app (CheckpointInfo.PredictionType.detect):
    `modelspec.prediction_type` (ModelSpec; kohya's sd-scripts), `modelspec.predict_key` (what
    ComfyUI's checkpoint save writes instead), then a tensor named `v_pred`: the empty tensor
    ComfyUI writes for a v-prediction model and its SDXL loader reads as the only sign.

    ⚠ NoobAI-XL V-Pred 1.0 has the tensor and neither field, so with the first field alone it
    converted as epsilon unless --prediction v was given."""
    meta = header.get("__metadata__") or {}
    for field in ("modelspec.prediction_type", "modelspec.predict_key"):
        v = str(meta.get(field) or "").strip().lower().replace("-", "_")
        if v in ("epsilon", "epsilon_prediction"):
            return "eps", "checkpoint metadata"
        if v in ("v", "v_prediction"):
            return "v", "checkpoint metadata"
    if isinstance(header.get("v_pred"), dict):
        return "v", "the checkpoint's v_pred tensor"
    return None, None


def detect_family(header):
    """CheckpointInfo.inspectHeader's family decision: SDXL, SD15_INPAINT (9-channel) or SD15."""
    names = [k for k in header if k != "__metadata__"]
    if any(k.startswith("conditioner.embedders.") for k in names) or \
            "model.diffusion_model.label_emb.0.0.weight" in header:
        return "SDXL"
    conv_in = header.get("model.diffusion_model.input_blocks.0.0.weight") or {}
    shape = conv_in.get("shape") or []
    if len(shape) > 1 and shape[1] == 9:
        return "SD15_INPAINT"
    return "SD15"


def validate(kit, header, model, clip_dir):
    """CheckpointInfo.validate: the template's UNet tensors and the component requirements."""
    names = set(k for k in header if k != "__metadata__")
    unet_n = sum(1 for k in names if k.startswith("model.diffusion_model."))
    required = [l for l in kit.read_asset(model.template, "sources.txt").decode().splitlines() if l.strip()]
    invalid = None
    for name in required:
        t = header.get(name)
        if t and t.get("dtype") not in ("F16", "F32", "BF16", "F64") and invalid is None:
            invalid = "%s has unsupported dtype %s; expected F16, F32, BF16 or F64." % (name, t.get("dtype"))
    manifests = [os.path.join(clip_dir, "clip_requirements.json")]
    if not model.is_sdxl:
        manifests += [os.path.join(model.components_dir, c, "requirements.json") for c in ("vae_encoder", "vae_decoder")]
    req = list(required)
    for m in manifests:
        spec = json.loads(kit.read_asset(m).decode())["tensors"]
        for r in spec:
            req.append(r["name"])
            t = header.get(r["name"])
            if not t:
                continue
            if list(t.get("shape") or []) != list(r["shape"]) and invalid is None:
                invalid = "%s has shape %s; expected %s." % (r["name"], t.get("shape"), r["shape"])
            elif t.get("dtype") not in r["dtypes"] and t.get("dtype") != "F64" and invalid is None:
                invalid = "%s has unsupported dtype %s; expected %s." % (r["name"], t.get("dtype"), r["dtypes"])
    missing = [n for n in dict.fromkeys(req) if n not in names]
    if unet_n == 0 and any(k.startswith(("down_blocks.", "mid_block.")) for k in names):
        raise Failure("This is a diffusers-layout folder file, not a single-file checkpoint.")
    if unet_n == 0:
        raise Failure("No UNet found (no model.diffusion_model.* tensors).")
    if not any(n in names for n in required):
        raise Failure("This UNet does not match the SD1.5 or SDXL template.")
    if invalid:
        raise Failure(invalid)
    if missing:
        raise Failure("Required checkpoint tensors are missing: " + ", ".join(missing[:3]))


def prefix_keys(src, dst, prefix):
    """SdxlVae.prefixKeys: the fp16-fix VAE with checkpoint (ldm) tensor names."""
    with open(src, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n).decode("utf-8"))
        out = {}
        for k, v in header.items():
            out[k if k == "__metadata__" else prefix + k] = v
        blob = json.dumps(out, separators=(",", ":")).encode("utf-8")
        blob += b" " * ((8 - len(blob) % 8) % 8)
        with open(dst, "wb") as o:
            o.write(struct.pack("<Q", len(blob)))
            o.write(blob)
            shutil.copyfileobj(f, o, 1 << 22)


# --------------------------------------------------------------------------- stages


def target_config(template_cfg, target):
    """OldChip.targetConfig: the template's graph options with the target's arch, SoC and VTCM."""
    def swap(text, key, value, quoted):
        rx = r'("%s"\s*:\s*)' % key + (r'"[^"]*"' if quoted else r"[0-9.]+")
        if not re.search(rx, text):
            raise Failure("htp_config has no " + key)
        return re.sub(rx, lambda m: m.group(1) + ('"%s"' % value if quoted else value), text)
    out = swap(template_cfg, "dsp_arch", "v%d" % target.arch, True)
    out = swap(out, "soc_model", str(target.soc), False)
    return swap(out, "vtcm_mb", str(target.vtcm), False)


class Job:
    def __init__(self, kit, work, logf, keep_work):
        self.kit, self.work, self.logf, self.keep = kit, work, logf, keep_work
        self.times = []

    def timed(self, label, fn, *a, **kw):
        log(label)
        t0 = time.time()
        r = fn(*a, **kw)
        dt = time.time() - t0
        self.times.append((label, dt))
        log("  %s: %.1f s" % (label, dt))
        return r

    def clip(self, ckpt, clip_dir, model, out_dir, loras):
        os.makedirs(out_dir, exist_ok=True)
        rec = os.path.join(self.work, "clip")
        os.makedirs(rec, exist_ok=True)
        shutil.copyfile(self.kit.asset(clip_dir, "clip_recipe.bin"), os.path.join(rec, "clip_recipe.bin"))
        run([os.path.join(self.kit.bin, "componentconv"), rec, ckpt, out_dir] + lora_args(loras),
            logf=self.logf, label="clip")
        shutil.copyfile(self.kit.asset(model.components_dir, "tokenizer.json"), os.path.join(out_dir, "tokenizer.json"))
        shutil.rmtree(rec, ignore_errors=True)

    def pack(self, template_dir, ckpt, out_pack, extra=None):
        """Converter.stageWeights: checkpoint -> weight pack with the app's recipe."""
        run([os.path.join(self.kit.bin, "tplconv"), self.kit.asset(template_dir, "recipe.bin"),
             self.kit.asset(template_dir, "tpl_trim.pack"), ckpt, out_pack] + (extra or []),
            logf=self.logf, label="weights")
        if not os.path.isfile(out_pack) or os.path.getsize(out_pack) == 0:
            raise Failure("tplconv produced no pack")
        return out_pack

    def record(self, template_dir, pack, out_qgr, drop=""):
        """The app's ARM template lib composes its graph from the pack; graphrec records it."""
        env = dict(os.environ)
        env["QNN_TPL_PACK"] = pack
        env.pop("QNN_TPL_DROP", None)
        if drop:
            env["QNN_TPL_DROP"] = drop
        run([os.path.join(self.kit.bin, "qemu-aarch64"), os.path.join(self.kit.root, "arm", "graphrec_record"),
             self.kit.asset(template_dir, "libqnn_model.so"), out_qgr], env=env, logf=self.logf, label="record")
        if not os.path.isfile(out_qgr) or os.path.getsize(out_qgr) == 0:
            raise Failure("the recorder produced no recording")
        return out_qgr

    def compile(self, template_dir, recording, component, target, out_dir):
        """Converter.stageCompileForTarget's second half, natively on x86."""
        os.makedirs(out_dir, exist_ok=True)
        tcfg = self.kit.read_asset(template_dir, "htp_config.json").decode("utf-8")
        cfg = os.path.join(out_dir, "htp_config_%s_%s.json" % (component, target.id))
        open(cfg, "w").write(target_config(tcfg, target))
        backend = os.path.join(out_dir, "htp_backend_%s_%s.json" % (component, target.id))
        open(backend, "w").write(json.dumps({"backend_extensions": {
            "shared_library_path": os.path.join(self.kit.qlib, "libQnnHtpNetRunExtensions.so"),
            "config_file_path": cfg}}))
        if self.logf:
            self.logf.write("htp_config for %s %s: %s\n" % (component, target.id, open(cfg).read()))
        try:
            run([os.path.join(self.kit.qbin, "qnn-context-binary-generator"),
                 "--model", os.path.join(self.kit.qlib, "libgraphrec_replay_x86.so"),
                 "--backend", os.path.join(self.kit.qlib, "libQnnHtp.so"),
                 "--output_dir", out_dir, "--binary_file", component,
                 "--config_file", backend, "--log_level", "info"],
                env=self.kit.qairt_env({"GRAPHREC_FILE": recording}), logf=self.logf, label="compile")
        except Failure as e:
            if fp16_rejected(str(e)):
                raise Failure("QAIRT reports no fp16 support for %s (SoC model %d), which the %s graph needs."
                              % (target.id, target.soc, component))
            raise
        out = os.path.join(out_dir, component + ".bin")
        if not os.path.isfile(out) or os.path.getsize(out) == 0:
            raise Failure("the generator produced no %s.bin" % component)
        if not self.keep:
            os.remove(cfg)
            os.remove(backend)
        return out


def lora_args(loras):
    out = []
    for path, strength in loras:
        out += ["--lora", "%s:%s" % (os.path.abspath(path), strength)]
    return out


# --------------------------------------------------------------------------- manifest + zip


def swap_template(kit, model):
    """Converter.sdxlSwapTemplate / the manifest's template name and prompt length."""
    if model.name == "SDXL_SWAP":
        text = kit.read_asset(model.template, FEATURES_MARKER).decode()
        name = re.search(r'"template"\s*:\s*"(\w+)"', text)
        tokens = re.search(r'"text_tokens"\s*:\s*(\d+)', text)
        return (name.group(1) if name else "sdxl_swap_v1"), (int(tokens.group(1)) if tokens else 231)
    if model.name == "SD15_SWAP":
        return "swap_v3", 77
    if model.name == "SDXL":
        return model.template, 231
    return model.template, 77


def template_features(kit, model):
    """Converter.swapTemplateFeatures: what the template's gated lib can leave out."""
    try:
        text = kit.read_asset(model.template, FEATURES_MARKER).decode()
    except OSError:
        return []
    listed = set(re.findall(r'"(\w+)"', text.split("[", 1)[1] if "[" in text else ""))
    return [f for f in SWAP_FEATURES if f in listed]


def feature_detail(model, feature):
    xl = model.name == "SDXL_SWAP"
    return {
        "lora": '{"targets":"%s","rank":64}' % SWAP_MARKER,
        "cn": '{"residuals":10,"hint":1024}' if xl else '{"residuals":13,"hint":512}',
        "ip": '{"targets":"%s","layers":%d}' % (IP_MARKER, 70 if xl else 16),
        "inp": '{"mask":%d}' % (128 if xl else 64),
        "conv": '{"targets":"conv_targets.json","rank":32}',
    }.get(feature)


def jq(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def manifest_json(model, kept, template, text_tokens, prediction, producer, soc, target):
    """Converter.manifestJson, byte for byte (schema 2; `features` stays the LAST key)."""
    family = "sdxl" if model.is_sdxl else "sd15"
    kind = "swap" if model.name in ("SD15_SWAP", "SDXL_SWAP") else ("inpaint" if model.name == "SD15_INPAINT" else "plain")
    features = [f for f in SWAP_FEATURES if f in kept]
    detail = ['"%s":%s' % (f, feature_detail(model, f)) for f in features if feature_detail(model, f)]
    tgt = ""
    if target is not None:
        tgt = '"target":{"id":"%s","dsp_arch":"v%d","soc_model":%d,"vtcm_mb":%d},' % (
            target.id, target.arch, target.soc, target.vtcm)
    return ('{"schema":2,"producer":%s,"template":%s,' % (jq(producer), jq(template)) +
            '"family":"%s","kind":"%s",' % (family, kind) +
            '"prediction":"%s",' % ("v" if prediction == "v" else "eps") +
            '"text_tokens":%d,"size":%d,"soc":%s,' % (text_tokens, 1024 if family == "sdxl" else 512, jq(soc)) +
            tgt + '"detail":{%s},' % ",".join(detail) +
            '"features":[' + ",".join('"%s"' % f for f in features) + "]}")


def swap_features_json(kept, template="swap_v3"):
    return '{"template":"%s","features":[%s]}' % (template, ",".join('"%s"' % f for f in SWAP_FEATURES if f in kept))


def markers(kit, model, swap_kept, prediction, target, soc):
    """Converter.assemble's marker entries, in the app's order (a Kotlin LinkedHashMap)."""
    m = {}
    if model.name == "SDXL":
        m["SDXL"] = ""
        m["qnn_context.txt"] = "231_masked_v1"
    elif model.name == "SDXL_SWAP":
        name, tokens = swap_template(kit, model)
        kept = swap_kept or []
        m["SDXL"] = ""
        m["qnn_context.txt"] = "%d_masked_v1" % tokens
        for f in [SWAP_MARKER] + ([IP_MARKER] if "ip" in kept else []) + (["conv_targets.json"] if "conv" in kept else []):
            m[f] = kit.read_asset(model.template, f).decode("utf-8")
        m[FEATURES_MARKER] = swap_features_json(kept, name)
    elif model.name == "SD15_INPAINT":
        m["INPAINT"] = ""
    elif model.name == "SD15_SWAP":
        for f in [SWAP_MARKER] + ([IP_MARKER] if swap_kept is None or "ip" in swap_kept else []):
            try:
                m[f] = kit.read_asset(model.template, f).decode("utf-8")
            except OSError:
                pass
        if SWAP_MARKER not in m:
            raise Failure("template_swap has no " + SWAP_MARKER)
        if swap_kept is not None:
            m[FEATURES_MARKER] = swap_features_json(swap_kept)
    if not (model.name == "SD15_SWAP" and swap_kept is None):
        tpl, tokens = swap_template(kit, model)
        # Replaces a Swap export's v1 list in place, as Kotlin's map `+` does.
        m[FEATURES_MARKER] = manifest_json(model, swap_kept or [], tpl, tokens, prediction, PRODUCER, soc, target)
    if prediction == "v":
        m[V_PRED_MARKER] = ""
    return m


def assemble(zip_path, unet, components_dir, model, marker_map):
    """One zip, flat basenames, no compression (DEFLATED at level 0, as the app writes it)."""
    files = [(unet, "unet.bin")] + [(os.path.join(components_dir, c), c) for c in model.components]
    for src, name in files:
        if not os.path.isfile(src) or os.path.getsize(src) == 0:
            raise Failure("missing converted component: " + name)
    part = zip_path + ".part"
    with zipfile.ZipFile(part, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=0, allowZip64=True) as z:
        for name, text in marker_map.items():
            z.writestr(zipfile.ZipInfo(name, time.localtime()[:6]), text.encode("utf-8"),
                       compress_type=zipfile.ZIP_DEFLATED, compresslevel=0)
        for src, name in files:
            z.write(src, name)
    os.replace(part, zip_path)
    return zip_path


# --------------------------------------------------------------------------- convert


def plan(args, kit, header):
    """Decides the model, features and checks, as ConvertService.onStartCommand does."""
    family = detect_family(header)
    kind = args.kind
    inpaint_diff = False
    # CheckpointInfo.convInRefusal: every SDXL template maps a 4-channel conv_in. A 9-channel
    # inpainting UNet otherwise stops in tplconv with a size mismatch (TG-040), and under
    # --features inp --experimental it would get the inpaint difference added a second time.
    shape = (header.get("model.diffusion_model.input_blocks.0.0.weight") or {}).get("shape") or []
    if family == "SDXL" and len(shape) > 1 and shape[1] != 4:
        if shape[1] == 9:
            raise Failure("This is a 9-channel SDXL inpainting checkpoint. npuforge converts SDXL checkpoints "
                          "with a 4-channel UNet input only: convert the regular (non-inpainting) version of "
                          "this model, and inpaint with it in the generating app.")
        raise Failure("This SDXL UNet takes %d input channels; npuforge converts SDXL checkpoints with a "
                      "4-channel UNet input only." % shape[1])
    if family == "SDXL":
        if kind == "inpaint":
            raise Failure("SDXL inpaint is offered only as an SDXL Swap feature, and the app keeps it off "
                          "(--kind swap --features inp --experimental to build it anyway).")
        model = MODELS["SDXL_SWAP" if kind == "swap" else "SDXL"]
    elif family == "SD15_INPAINT":
        if kind == "swap":
            raise Failure("SD1.5 Swap takes a plain 4-channel checkpoint (its inpaint feature adds the difference).")
        model = MODELS["SD15_INPAINT"]
    else:
        if kind == "inpaint":
            model, inpaint_diff = MODELS["SD15_INPAINT"], True
        elif kind == "swap":
            model = MODELS["SD15_SWAP"]
        else:
            model = MODELS["SD15"]
    if not os.path.isdir(kit.asset(model.template)):
        raise Failure("this kit has no %s template (%s/)" % (model.name, model.template))
    swap_kept, swap_drop = None, ""
    if model.name in ("SD15_SWAP", "SDXL_SWAP"):
        have = template_features(kit, model)
        supported = [f for f in have if args.experimental or f not in UNOFFERED.get(model.name, set())]
        if supported:
            # Explicit, unlike the app's intent default (every feature): keeping `inp` downloads a
            # 1.7 / 5.1 GB difference, and every kept feature costs render time.
            if args.features is None:
                raise Failure("--kind swap needs --features: any of %s, or none" % ",".join(supported))
            asked = set(f.strip() for f in args.features.split(",") if f.strip() and f.strip() != "none")
            if asked is not None:
                unknown = asked - set(supported)
                if unknown:
                    raise Failure("features %s are not offered for %s (offered: %s)"
                                  % (",".join(sorted(unknown)), model.name, ",".join(supported) or "none"))
            swap_kept = [f for f in supported if asked is None or f in asked]
            swap_drop = ",".join(f for f in have if f not in swap_kept)
        if args.lora:
            raise Failure("%s does not bake LoRAs in; they are chosen per render in the generating app."
                          % ("SD1.5 Swap" if model.name == "SD15_SWAP" else "SDXL Swap"))
    elif args.features is not None:
        raise Failure("--features applies to --kind swap only")
    swap_inpaint = bool(swap_kept and "inp" in swap_kept)
    clip_skip = 2 if model.is_sdxl else args.clip_skip
    clip_dir = os.path.join(model.components_dir, "clip_skip1") if (not model.is_sdxl and clip_skip == 1) \
        else model.components_dir
    expected = "SD15" if (inpaint_diff or model.name == "SD15_SWAP") else ("SDXL" if model.name == "SDXL_SWAP" else model.name)
    if family != expected:
        raise Failure("The checkpoint is %s, not %s." % (family, expected))
    # Checked as the family it is (CheckpointInfo.validate with the expected model).
    validate(kit, header, MODELS[expected], clip_dir)
    detected, where = detect_prediction(header)
    prediction = args.prediction if args.prediction in ("eps", "v") else (detected or "eps")
    return dict(model=model, inpaint_diff=inpaint_diff, swap_kept=swap_kept, swap_drop=swap_drop,
                swap_inpaint=swap_inpaint, clip_skip=clip_skip, clip_dir=clip_dir, prediction=prediction,
                prediction_source="explicit" if args.prediction in ("eps", "v") else (where or "default"))


def sdxl_vae(job, kit, cache, target):
    """SdxlVae.ensure on a PC: the fp16-fix VAE compiled once per target and cached."""
    d = os.path.join(cache, "vae_sdxl_" + target.id)
    stamp = os.path.join(d, "built_for.txt")
    key = "%s;target-%s;%s" % (SDXL_VAE_RECIPE, target.id, kit.key)
    files = [os.path.join(d, n) for n in ("vae_encoder.bin", "vae_decoder.bin")]
    if all(os.path.isfile(f) and os.path.getsize(f) > 0 for f in files) and os.path.isfile(stamp) \
            and open(stamp).read().strip() == key:
        log("SDXL VAE for %s: cached (%s)" % (target.id, d))
        return files
    src = download(SDXL_VAE, os.path.join(cache, "downloads"))
    vwork = os.path.join(job.work, "sdxl_vae")
    os.makedirs(vwork, exist_ok=True)
    ckpt = os.path.join(vwork, "vae_ckpt.safetensors")
    prefix_keys(src, ckpt, "first_stage_model.")
    os.makedirs(d, exist_ok=True)
    built = []
    for comp in ("vae_encoder", "vae_decoder"):
        tdir = os.path.join("components_sdxl", comp)
        pack = job.timed("SDXL VAE %s weights" % comp, job.pack, tdir, ckpt, os.path.join(vwork, comp + ".pack"))
        qgr = job.timed("SDXL VAE %s record" % comp, job.record, tdir, pack, os.path.join(vwork, comp + ".qgr"))
        os.remove(pack)
        out = job.timed("SDXL VAE %s compile (%s)" % (comp, target.id), job.compile, tdir, qgr, comp, target,
                        os.path.join(vwork, "out"))
        os.remove(qgr)
        built.append(out)
    if os.path.isfile(stamp):
        os.remove(stamp)
    for f, dst in zip(built, files):
        shutil.move(f, dst)
    open(stamp, "w").write(key)
    shutil.rmtree(vwork, ignore_errors=True)
    return files


INT_VAE_FILES = ("vae_encoder.qgr", "vae_decoder.qgr")


def check_sdxl_targets(targets, int_vae):
    """SDXL needs v73 or newer. A chip without fp16 also needs --sdxl-int-vae: the fp16 VAE is refused there (#13)."""
    for t in targets:
        if t.arch < 73:
            raise Failure("SDXL needs a v73-or-newer target; %s cannot take SDXL models." % t.id)
        if t.fp16:
            continue
        if not int_vae:
            raise Failure("%s has no fp16 support, which the SDXL VAE needs; it cannot take SDXL models "
                          "(experimental: --sdxl-int-vae FOLDER with an integer VAE's recordings)." % t.id)
        for f in INT_VAE_FILES:
            if not os.path.isfile(os.path.join(int_vae, f)):
                raise Failure("--sdxl-int-vae: no %s in %s" % (f, int_vae))


def sdxl_int_vae(job, folder, target):
    """The fixed SDXL VAE as an integer graph (docs/LIMITS.md): recordings made once, compiled per target."""
    out = os.path.join(job.work, "sdxl_int_vae_" + target.id)
    return [job.timed("integer SDXL VAE %s compile (%s)" % (f[:-4], target.id), job.compile,
                      os.path.join("components_sdxl", f[:-4]), os.path.join(folder, f), f[:-4], target, out)
            for f in INT_VAE_FILES]


WORK_LOG = "conversion.log"  # the first file a run writes into its work directory
WORK_PREFIX = "npuforge-work-"  # a run's own folder inside --work


def inside(path, folder):
    """Whether [path] is [folder] or lies in it, links followed."""
    path, folder = os.path.realpath(path), os.path.realpath(folder)
    try:
        return os.path.normcase(os.path.commonpath([path, folder])) == os.path.normcase(folder)
    except ValueError:  # another drive on Windows
        return False


def prepare_work(given, out_dir, name, keep=()):
    """Makes this run's work directory. Returns (the directory, the --work folder if this run made it).

    ⚠ The work directory is deleted after the run, and that used to be the folder named with `--work`
    ([given]) itself: the checkpoints, an earlier export or the export just written went with it, with
    exit code 0. A run now makes a folder of its own inside [given] and deletes only that one, so
    nothing already in [given], or put there while it runs, is touched. A kept or killed run's folder
    stays until the user deletes it.

    Without --work it is the kit's own <out>/.npuforge-work-<name>, emptied before each run, and
    refused when it holds one of this run's own files ([keep])."""
    if given:
        if inside(given, out_dir) or inside(out_dir, given):
            raise Failure("--work %s and --out %s must be separate folders, neither inside the other" % (given, out_dir))
        parent = os.path.realpath(given)
        if os.path.lexists(parent) and not os.path.isdir(parent):
            raise Failure("--work %s is a file; name a folder" % given)
        made = not os.path.isdir(parent)
        os.makedirs(parent, exist_ok=True)
        old = [f for f in sorted(os.listdir(parent)) if f.startswith(WORK_PREFIX)]
        if old:
            log("%s holds %d folder(s) of earlier runs, which can be deleted: %s" % (parent, len(old), ", ".join(old[:3])))
        return tempfile.mkdtemp(prefix=WORK_PREFIX, dir=parent), parent if made else None
    work = os.path.join(out_dir, ".npuforge-work-" + name)
    for path in keep:
        if inside(path, work):
            raise Failure("%s is in %s, which is emptied before a conversion; move it out first" % (path, work))
    if os.path.lexists(work):
        shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    return work, None


def convert(args):
    kit = Kit(args.kit)
    targets = parse_targets(args.target)
    ckpt = os.path.abspath(args.checkpoint)
    header = read_header(ckpt)
    p = plan(args, kit, header)
    model = p["model"]
    if model.is_sdxl:
        check_sdxl_targets(targets, args.sdxl_int_vae)
    loras = []
    for spec in args.lora or []:
        path, _, strength = spec.rpartition(":") if re.search(r":-?[0-9.]+$", spec) else (spec, "", "1.0")
        if not os.path.isfile(path):
            raise Failure("LoRA file not found: " + path)
        loras.append((path, float(strength)))
    name = args.name or os.path.splitext(os.path.basename(ckpt))[0]
    out_dir = os.path.abspath(args.out)
    cache = os.path.abspath(os.path.expanduser(args.cache))
    keep = [ckpt, cache] + [path for path, _ in loras] + [p for p in (args.inpaint_diff_file, args.sdxl_int_vae) if p]
    work, made_parent = prepare_work(args.work, out_dir, name, keep)
    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(work, WORK_LOG), "w")
    job = Job(kit, work, logf, args.keep_work)
    t_start = time.time()
    feats = "" if p["swap_kept"] is None else " features=[%s] drop=[%s]" % (",".join(p["swap_kept"]), p["swap_drop"])
    log("%s: %s, targets %s, clip skip %d, prediction %s (%s), %d LoRA(s)%s" % (
        name, model.name + (" (add-difference)" if p["inpaint_diff"] else ""), ",".join(t.id for t in targets),
        p["clip_skip"], p["prediction"], p["prediction_source"], len(loras), feats))
    logf.write(json.dumps({"producer": PRODUCER, "checkpoint": os.path.basename(ckpt), "model": model.name,
                           "targets": [t.id for t in targets], "plan": {k: v for k, v in p.items() if k != "model"},
                           "loras": [(os.path.basename(a), s) for a, s in loras], "kit": kit.info}, default=str) + "\n")
    try:
        comps = os.path.join(work, "components")
        job.timed("text encoder(s)", job.clip, ckpt, p["clip_dir"], model, comps, loras)

        # Everything below the compile is target-independent: packs and recordings are made once.
        vae_recordings = {}
        if not model.is_sdxl:
            for integer in sorted(set(not t.fp16 for t in targets)):
                for comp in ("vae_encoder", "vae_decoder"):
                    tdir = os.path.join(model.components_dir, comp + ("_int" if integer else ""))
                    pack = job.timed("%s weights (%s)" % (comp, os.path.basename(tdir)), job.pack, tdir, ckpt,
                                     os.path.join(work, os.path.basename(tdir) + ".pack"))
                    qgr = job.timed("%s record" % comp, job.record, tdir, pack,
                                    os.path.join(work, os.path.basename(tdir) + ".qgr"))
                    if not args.keep_work:
                        os.remove(pack)
                    vae_recordings[(integer, comp)] = (tdir, qgr)

        unet_extra = []
        if p["inpaint_diff"] or p["swap_inpaint"]:
            diff = args.inpaint_diff_file or download(INPAINT_DIFF[model.is_sdxl], os.path.join(cache, "downloads"))
            unet_extra = ["--inpaint-diff", os.path.abspath(diff)] + (["--input-channel-prefix"] if p["swap_inpaint"] else [])
        pack = job.timed("UNet weights", job.pack, model.template, ckpt, os.path.join(work, "unet.pack"),
                         lora_args(loras) + unet_extra)
        qgr = job.timed("UNet record", job.record, model.template, pack, os.path.join(work, "unet.qgr"), p["swap_drop"])
        if not args.keep_work:
            os.remove(pack)

        # Plain SDXL has float32 inputs and outputs, whose Convert ops a chip without fp16 refuses; SDXL Swap has none.
        int_qgr = qgr
        if model.is_sdxl and any(not t.fp16 for t in targets):
            int_qgr = os.path.join(work, "unet_int.qgr")
            changed = job.timed("UNet inputs and outputs as 16-bit integers", graphrec_int_io.integer_io, qgr, int_qgr)
            logf.write("integer inputs and outputs: %s\n" % (changed or "already"))
            log("  WARNING: integer SDXL VAE. Not run on a phone; it needs a Nightmare Mobile version that reads the "
                "SDXL VAE's data type, and an older one must not import this zip.")

        results = []
        for t in targets:
            tout = os.path.join(work, "out_" + t.id)
            if model.is_sdxl:
                enc, dec = sdxl_vae(job, kit, cache, t) if t.fp16 else sdxl_int_vae(job, args.sdxl_int_vae, t)
                os.makedirs(tout, exist_ok=True)
                for f in (enc, dec):
                    shutil.copyfile(f, os.path.join(comps, os.path.basename(f)))
            else:
                for comp in ("vae_encoder", "vae_decoder"):
                    tdir, rec = vae_recordings[(not t.fp16, comp)]
                    out = job.timed("%s compile (%s)" % (comp, t.id), job.compile, tdir, rec, comp, t, tout)
                    shutil.move(out, os.path.join(comps, comp + ".bin"))
            unet = job.timed("UNet compile (%s)" % t.id, job.compile, model.template, qgr if t.fp16 else int_qgr,
                             "unet", t, tout)
            zip_name = name if name.endswith("_" + t.id) else "%s_%s" % (name, t.id)
            zip_path = os.path.join(out_dir, zip_name + ".zip")
            m = markers(kit, model, p["swap_kept"], p["prediction"], t, "pc-x86_64")
            # assemble() keeps the sources: the CLIP files serve every target.
            job.timed("assemble %s" % os.path.basename(zip_path), assemble, zip_path, unet, comps, model, m)
            os.remove(unet)
            results.append(zip_path)
            log("wrote %s (%.1f MB)" % (zip_path, os.path.getsize(zip_path) / 1e6))
        total = time.time() - t_start
        logf.write("stage times: %s\ntotal %.1f s\n" % (json.dumps(job.times), total))
        log("done in %.1f s" % total)
        return results
    finally:
        logf.close()
        if not args.keep_work:
            shutil.rmtree(work, ignore_errors=True)
            if made_parent:
                try:
                    os.rmdir(made_parent)  # only when empty
                except OSError:
                    pass
        else:
            log("work files kept in " + work)


# --------------------------------------------------------------------------- inspect


def inspect(args):
    """Reports dspArch / socModel / VTCM of every context in an export zip or a .bin."""
    kit = Kit(args.kit)
    util = os.path.join(kit.qbin, "qnn-context-binary-utility")
    tmp = tempfile.mkdtemp(prefix="npuforge-inspect-")
    try:
        bins = []
        if zipfile.is_zipfile(args.path):
            with zipfile.ZipFile(args.path) as z:
                names = z.namelist()
                if FEATURES_MARKER in names:
                    print("manifest: " + z.read(FEATURES_MARKER).decode("utf-8"))
                print("entries: " + ", ".join(names))
                for n in names:
                    if n in ("unet.bin", "vae_encoder.bin", "vae_decoder.bin"):
                        z.extract(n, tmp)
                        bins.append(os.path.join(tmp, n))
        else:
            bins = [args.path]
        ok = True
        for b in bins:
            js = os.path.join(tmp, os.path.basename(b) + ".json")
            r = subprocess.run([util, "--context_binary", b, "--json_file", js], env=kit.qairt_env(),
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if r.returncode != 0 or not os.path.isfile(js):
                print("%s: qnn-context-binary-utility failed\n%s" % (os.path.basename(b), r.stdout.decode()[-2000:]))
                ok = False
                continue
            text = open(js).read()
            arch = re.findall(r'"dspArch"\s*:\s*"?(\d+)', text)
            soc = re.findall(r'"socModel"\s*:\s*"?(\d+)', text)
            vtcm = re.findall(r'"vtcmSize(?:InMB)?"\s*:\s*"?(\d+)', text)
            print("%s: %d bytes, dspArch %s, socModel %s, vtcm %s" % (
                os.path.basename(b), os.path.getsize(b), ",".join(sorted(set(arch))) or "?",
                ",".join(sorted(set(soc))) or "?", ",".join(sorted(set(vtcm))) or "?"))
        return 0 if ok else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def list_targets(_args):
    print("%-12s %-5s %-4s %-5s %-5s %s" % ("id", "arch", "soc", "vtcm", "fp16", "chips / notes"))
    for t in TARGETS:
        print("%-12s v%-4d %-4d %-5d %-5s %s%s" % (t.id, t.arch, t.soc, t.vtcm, "yes" if t.fp16 else "no",
                                                   t.chips, ("; " + t.note) if t.note else ""))
    print("custom:arch=<n>,soc=<n>[,vtcm=<MB>][,fp16=0|1] builds for any SoC model QAIRT %s knows (QnnTypes.h)." % QAIRT)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="npuforge-pc", description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", action="version", version=PRODUCER)
    sub = ap.add_subparsers(dest="cmd", required=True)
    default_kit = os.environ.get("NPUFORGE_PC_KIT") or os.path.dirname(os.path.abspath(__file__))

    c = sub.add_parser("convert", help="convert a checkpoint into one export zip per target")
    c.add_argument("checkpoint", help="single-file SD1.5 or SDXL .safetensors")
    c.add_argument("--target", default="v79", help="comma-separated target ids (see `targets`); a custom:arch=<n>,soc=<n>[,vtcm=<MB>][,fp16=0|1] "
                        "spec may sit in the list (v79,custom:arch=73,soc=68,vtcm=4,fp16=0); default v79")
    c.add_argument("--kind", choices=["plain", "inpaint", "swap"], default="plain",
                   help="plain (default; a 9-channel SD1.5 checkpoint is converted as inpaint), inpaint "
                        "(SD1.5: a plain checkpoint gains inpainting by add-difference), swap (SD1.5 Swap v3 / SDXL Swap)")
    c.add_argument("--features", help="Swap only (required there): features to KEEP, comma-separated "
                                      "(SD1.5: lora,cn,ip,inp; SDXL: lora,cn,ip), or none")
    c.add_argument("--experimental", action="store_true",
                   help="also allow Swap features the app does not offer (SDXL Swap inp, conv, freeu, pag, couple)")
    c.add_argument("--lora", action="append", metavar="FILE[:STRENGTH]", help="bake a LoRA in (repeatable; not for Swap)")
    c.add_argument("--clip-skip", type=int, choices=[1, 2], default=2, help="SD1.5 text encoder clip skip (default 2)")
    c.add_argument("--prediction", choices=["auto", "eps", "v"], default="auto",
                   help="prediction type; auto reads the checkpoint (modelspec.prediction_type, "
                        "modelspec.predict_key, then a v_pred tensor), else epsilon")
    c.add_argument("--name", help="export name (default: the checkpoint's file name); the target id is appended")
    c.add_argument("--out", default=".", help="output directory for the zip(s)")
    c.add_argument("--kit", default=default_kit, help="PC kit directory (default: $NPUFORGE_PC_KIT or this script's directory)")
    c.add_argument("--cache", default=os.environ.get("NPUFORGE_PC_CACHE", "~/.cache/npuforge-pc"),
                   help="downloads and the SDXL VAE contexts (default ~/.cache/npuforge-pc)")
    c.add_argument("--sdxl-int-vae", metavar="FOLDER",
                   help="experimental: vae_encoder.qgr and vae_decoder.qgr of the integer SDXL VAE, for chips without fp16")
    c.add_argument("--inpaint-diff-file", help="a local copy of the inpainting difference instead of downloading it")
    c.add_argument("--work", help="folder for the work files, separate from --out: the run makes its own folder in it and "
                                  "deletes only that one (default: <out>/.npuforge-work-<name>)")
    c.add_argument("--keep-work", action="store_true", help="keep packs, recordings and logs")

    i = sub.add_parser("inspect", help="report the HTP arch / SoC / VTCM of an export zip or context binary")
    i.add_argument("path")
    i.add_argument("--kit", default=default_kit)

    sub.add_parser("targets", help="list the compile targets")
    args = ap.parse_args(argv)
    try:
        if args.cmd == "convert":
            convert(args)
            return 0
        if args.cmd == "inspect":
            return inspect(args)
        return list_targets(args)
    except Failure as e:
        print("npuforge-pc: error: %s" % e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
