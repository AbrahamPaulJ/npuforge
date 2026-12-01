#!/bin/bash
# Compare the PC kit's weight writers with the APK's own, on one SD1.5 or SDXL checkpoint.
#
#   pc/verify_packs.sh <kit-dir> <apk-native-dir> <checkpoint.safetensors> [work-dir] [lora.safetensors[:strength]]
#
# With a LoRA, every UNet pack and the CLIP output are written with it merged (the
# -ffp-contract=off case); VAE packs are written without it, as in the app.
# <apk-native-dir> holds the APK's libtplconv.so and libcomponentconv.so (aarch64; from
# app/build/generated/{tplconv,componentconv}/jniLibs/arm64-v8a/ or an unzipped APK's
# lib/arm64-v8a/). They run under the kit's qemu-aarch64 through aload_run, against the
# NDK's static bionic instead of a phone's libc.so/libm.so. Every pack and CLIP file the
# kit's x86 tools write is compared with cmp; any difference fails the script.
set -euo pipefail
KIT=$(cd "$1" && pwd); APK=$(cd "$2" && pwd); CKPT=$(readlink -f "$3")
W=${4:-$(mktemp -d)}; mkdir -p "$W"
LORA=()
if [ -n "${5:-}" ]; then
  lf=${5%:*}; ls=${5##*:}; [ "$lf" = "$5" ] && ls=1.0
  LORA=(--lora "$(readlink -f "$lf"):$ls")
fi
A=$KIT/assets
Q="$KIT/bin/qemu-aarch64 $KIT/arm/aload_run"
fam=$(python3 -I - "$CKPT" <<'PY'
import json, struct, sys
f = open(sys.argv[1], "rb"); h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
print("sdxl" if any(k.startswith("conditioner.embedders.") for k in h) else "sd15")
PY
)
if [ "$fam" = sdxl ]; then
  graphs="template_sdxl template_sdxl_swap"; clips="components_sdxl"
else
  graphs="template template_swap components_sd15/vae_encoder components_sd15/vae_decoder components_sd15/vae_encoder_int components_sd15/vae_decoder_int"
  clips="components_sd15 components_sd15/clip_skip1"
fi
fail=0
t() { local s=$(date +%s%N); "$@" > "$W/last.log" 2>&1 || { cat "$W/last.log"; return 1; }; awk -v a="$s" -v b="$(date +%s%N)" 'BEGIN{printf "%.1f s\n", (b-a)/1e9}'; }
for g in $graphs; do
  n=${g//\//_}
  L=(); case $g in template*) L=("${LORA[@]}");; esac
  echo "== $g${L:+ (LoRA ${L[1]##*/})}"
  printf '  x86 tplconv: '; t "$KIT/bin/tplconv" "$A/$g/recipe.bin" "$A/$g/tpl_trim.pack" "$CKPT" "$W/$n.x86.pack" "${L[@]}"
  printf '  APK tplconv (qemu): '; t $Q "$APK/libtplconv.so" "$A/$g/recipe.bin" "$A/$g/tpl_trim.pack" "$CKPT" "$W/$n.apk.pack" "${L[@]}"
  if cmp -s "$W/$n.x86.pack" "$W/$n.apk.pack"; then echo "  IDENTICAL $(stat -c %s "$W/$n.x86.pack") bytes md5 $(md5sum < "$W/$n.x86.pack" | cut -c1-32)"
  else echo "  DIFFERENT"; fail=1; fi
  rm -f "$W/$n.x86.pack" "$W/$n.apk.pack"
done
for c in $clips; do
  n=${c//\//_}
  echo "== CLIP $c${LORA:+ (LoRA ${LORA[1]##*/})}"
  mkdir -p "$W/$n.rec" "$W/$n.x86" "$W/$n.apk"; cp "$A/$c/clip_recipe.bin" "$W/$n.rec/"
  printf '  x86 componentconv: '; t "$KIT/bin/componentconv" "$W/$n.rec" "$CKPT" "$W/$n.x86" "${LORA[@]}"
  printf '  APK componentconv (qemu): '; t $Q "$APK/libcomponentconv.so" "$W/$n.rec" "$CKPT" "$W/$n.apk" "${LORA[@]}"
  for f in $(ls "$W/$n.x86"); do
    if cmp -s "$W/$n.x86/$f" "$W/$n.apk/$f"; then echo "  IDENTICAL $f $(stat -c %s "$W/$n.x86/$f") bytes md5 $(md5sum < "$W/$n.x86/$f" | cut -c1-32)"
    else echo "  DIFFERENT $f"; fail=1; fi
  done
  rm -rf "$W/$n.rec" "$W/$n.x86" "$W/$n.apk"
done
[ $fail = 0 ] && echo "ALL IDENTICAL" || { echo "DIFFERENCES FOUND"; exit 1; }
