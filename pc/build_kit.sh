#!/bin/bash
# Assemble the npuforge PC kit: everything npuforge_pc.py needs besides Python 3 and an
# x86_64 Linux (any distribution: the kit carries its own glibc; WSL included).
#
#   kit.json, manifest.json (every file with size and SHA-256), README.md, npuforge-pc
#   npuforge_pc.py           the CLI (graphrec_int_io.py beside it)
#   bin/                     tplconv, componentconv (launchers), qemu-aarch64 (static, Ubuntu)
#   arm/                     graphrec_record, aload_run (aarch64, static bionic; run by qemu)
#   x86/                     the x86_64 programs: tplconv, componentconv, QAIRT generator, utility
#   qairt/bin                launchers for the QAIRT programs
#   qairt/lib                QAIRT 2.50.0.260828 HTP backend, graphrec's x86 replay lib, and the
#                            glibc and C++ runtime every x86 program runs with
#   assets/                  the APK's template and component assets, byte for byte
#   licenses/                every third-party licence and copyright file
#
# Needs: QNN_SDK_ROOT (QAIRT 2.50.0.260828), the pc/build_native.sh output (BIN, default
# pc/build/bin), the app's assets (ASSETS, default app/src/main/assets, complete as in
# docs/BUILD.md; point it at a snapshot of a released APK's assets when the working tree
# holds unreleased asset work), curl, dpkg-deb, python3. Output: $OUT/npuforge-pc-kit-$VERSION.zip
# (deterministic for the same inputs) and the staged tree in $OUT/stage.
set -euo pipefail
VERSION=1
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
: "${QNN_SDK_ROOT:?set QNN_SDK_ROOT to the QAIRT 2.50.0.260828 root}"
BIN=${BIN:-$HERE/build/bin}
ASSETS=${ASSETS:-$REPO/app/src/main/assets}
OUT=${OUT:-$HERE/build/kit}
CACHE=${CACHE:-$OUT/cache}
STAGE=$OUT/stage
mkdir -p "$OUT" "$CACHE"
rm -rf "$STAGE"; mkdir -p "$STAGE"/{bin,arm,qairt/bin,qairt/lib,assets,licenses}

# qemu-user-static from Ubuntu noble (GPL-2.0; source offer in the kit README).
QEMU_DEB=qemu-user-static_8.2.2+ds-0ubuntu1.18_amd64.deb
QEMU_SHA=5bb397f66063efa349f6fd5cb3b68cd96f29edd0994e4ba5115cf0859a716bf0
QEMU_URLS="http://archive.ubuntu.com/ubuntu/pool/universe/q/qemu/$QEMU_DEB
https://launchpad.net/ubuntu/+archive/primary/+files/$QEMU_DEB"
if [ ! -f "$CACHE/$QEMU_DEB" ]; then
  for u in $QEMU_URLS; do curl -fsSL -o "$CACHE/$QEMU_DEB.part" "$u" && mv "$CACHE/$QEMU_DEB.part" "$CACHE/$QEMU_DEB" && break; done
fi
echo "$QEMU_SHA  $CACHE/$QEMU_DEB" | sha256sum -c --quiet
EX=$OUT/extract; rm -rf "$EX"; mkdir -p "$EX"
dpkg-deb -x "$CACHE/$QEMU_DEB" "$EX"
cp "$EX/usr/bin/qemu-aarch64-static" "$STAGE/bin/qemu-aarch64"
cp "$EX/usr/share/doc/qemu-user-static/copyright" "$STAGE/licenses/qemu.copyright"

# x86_64 programs live in x86/ and run through the kit's own glibc loader
# (qairt/lib/ld-linux-x86-64.so.2 --library-path qairt/lib), so the kit does not depend on the
# host's glibc or C++ runtime (Ubuntu 22.04's glibc 2.35 cannot run tools built on 24.04).
# bin/ and qairt/bin/ hold small sh launchers with the usual names.
mkdir -p "$STAGE/x86"
for f in tplconv componentconv; do cp "$BIN/$f" "$STAGE/x86/"; done
for f in graphrec_record aload_run; do cp "$BIN/$f" "$STAGE/arm/"; done
cp "$BIN/libgraphrec_replay_x86.so" "$STAGE/qairt/lib/"

Q=$QNN_SDK_ROOT
for f in qnn-context-binary-generator qnn-context-binary-utility; do cp -L "$Q/bin/x86_64-linux-clang/$f" "$STAGE/x86/"; done
for f in libQnnHtp.so libQnnHtpNetRunExtensions.so libQnnSystem.so; do cp -L "$Q/lib/x86_64-linux-clang/$f" "$STAGE/qairt/lib/"; done
cp "$Q/LICENSE.pdf" "$STAGE/licenses/QAIRT-LICENSE.pdf"
launcher() { # path, kit root relative to it, real program
  cat > "$1" <<EOF
#!/bin/sh
# npuforge PC kit: runs $3 with the kit's glibc and C++ runtime.
K=\$(cd "\$(dirname "\$0")/$2" && pwd)
exec "\$K/qairt/lib/ld-linux-x86-64.so.2" --library-path "\$K/qairt/lib" "\$K/x86/$3" "\$@"
EOF
}
launcher "$STAGE/bin/tplconv" .. tplconv
launcher "$STAGE/bin/componentconv" .. componentconv
launcher "$STAGE/qairt/bin/qnn-context-binary-generator" ../.. qnn-context-binary-generator
launcher "$STAGE/qairt/bin/qnn-context-binary-utility" ../.. qnn-context-binary-utility

# The runtime: every library the x86 programs and QAIRT libraries load, from the build host's
# packages (Ubuntu 24.04 when the published kit was built), with each package's copyright.
PKGS=$OUT/packages.txt
{
  echo "qemu-user-static $(dpkg-deb -f "$CACHE/$QEMU_DEB" Version) amd64 (Ubuntu noble) $QEMU_DEB sha256 $QEMU_SHA"
  echo "QAIRT $(basename "$Q") x86_64-linux-clang"
} > "$PKGS"
LIBS=$(for f in "$STAGE"/x86/* "$STAGE"/qairt/lib/*.so; do LD_LIBRARY_PATH="$STAGE/qairt/lib" ldd "$f"; done |
  awk '$2 == "=>" && $3 ~ /^\// {print $3} $1 ~ /^\/.*ld-linux/ {print $1}' | sort -u | grep -v "^$STAGE/")
declare -A SEEN=()
for l in $LIBS; do
  real=$(readlink -f "$l")
  cp -L "$l" "$STAGE/qairt/lib/$(basename "$l")"
  p=$(dpkg -S "$real" 2>/dev/null | head -1 | cut -d: -f1) || true
  [ -n "$p" ] || p=$(dpkg -S "$l" 2>/dev/null | head -1 | cut -d: -f1)
  [ -n "$p" ] || { echo "no package owns $l"; exit 1; }
  [ -n "${SEEN[$p]:-}" ] && continue; SEEN[$p]=1
  cp "/usr/share/doc/$p/copyright" "$STAGE/licenses/$p.copyright"
  echo "$p $(dpkg-query -W -f='${Version}' "$p:amd64" 2>/dev/null || dpkg-query -W -f='${Version}' "$p") amd64 (build host $(. /etc/os-release; echo "$ID $VERSION_ID"))" >> "$PKGS"
done
# Check: every x86 program resolves all its libraries inside the kit.
for f in "$STAGE"/x86/*; do
  if "$STAGE/qairt/lib/ld-linux-x86-64.so.2" --library-path "$STAGE/qairt/lib" --list "$f" | grep -E "not found|=> /(usr/)?lib"; then
    echo "$f resolves a library outside the kit"; exit 1
  fi
done

# The app's assets, unchanged (the template libs are the APK's aarch64 libs).
for d in template template_inpaint template_swap template_sdxl template_sdxl_swap components_sd15 components_sdxl; do
  [ -d "$ASSETS/$d" ] || { echo "missing $ASSETS/$d (docs/BUILD.md lists the assets)"; exit 1; }
  cp -r "$ASSETS/$d" "$STAGE/assets/"
done

cp "$HERE/npuforge_pc.py" "$HERE/graphrec_int_io.py" "$STAGE/"
cat > "$STAGE/npuforge-pc" <<'EOF'
#!/bin/sh
# npuforge PC kit launcher: runs the CLI with this kit.
HERE=$(cd "$(dirname "$0")" && pwd)
NPUFORGE_PC_KIT="$HERE" exec python3 "$HERE/npuforge_pc.py" "$@"
EOF
chmod 755 "$STAGE/npuforge-pc" "$STAGE"/bin/* "$STAGE"/arm/* "$STAGE"/qairt/bin/* "$STAGE"/x86/* "$STAGE"/qairt/lib/ld-linux-x86-64.so.2
cp "$REPO/LICENSE" "$STAGE/licenses/npuforge-MIT-LICENSE"
cp "$REPO/NOTICE" "$STAGE/licenses/npuforge-NOTICE"
cp "$REPO/template/README.md" "$STAGE/licenses/template-provenance.md"
cp "$HERE/KIT-README.md" "$STAGE/README.md"

python3 -I - "$STAGE" "$OUT" "$VERSION" "$PKGS" <<'PY'
import hashlib, json, os, sys, zipfile
stage, out, version, pkgs = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
def walk(root):
    for r, _, names in os.walk(root):
        for n in names:
            p = os.path.join(r, n)
            yield os.path.relpath(p, stage).replace(os.sep, "/"), p
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()
assets = sorted((rel, sha(p)) for rel, p in walk(os.path.join(stage, "assets")))
assets_sha = hashlib.sha256("".join("%s %s\n" % a for a in assets).encode()).hexdigest()
json.dump({"kit_version": version, "producer": "npuforge-pc", "qairt": "2.50.0.260828",
           "assets_sha256": assets_sha}, open(os.path.join(stage, "kit.json"), "w"), indent=1)
files = [{"path": rel, "size": os.path.getsize(p), "sha256": sha(p)} for rel, p in sorted(walk(stage))
         if rel != "manifest.json"]
json.dump({"kit_version": version, "assets_sha256": assets_sha,
           "packages": open(pkgs).read().splitlines(), "files": files},
          open(os.path.join(stage, "manifest.json"), "w"), indent=1)
zpath = os.path.join(out, "npuforge-pc-kit-%d.zip" % version)
with zipfile.ZipFile(zpath + ".part", "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for rel, p in sorted(walk(stage)):
        zi = zipfile.ZipInfo("npuforge-pc-kit-%d/%s" % (version, rel), (2026, 12, 1, 0, 0, 0))
        zi.compress_type = zipfile.ZIP_DEFLATED
        zi.external_attr = ((0o755 if os.access(p, os.X_OK) else 0o644) | 0o100000) << 16
        with open(p, "rb") as f:
            z.writestr(zi, f.read(), compresslevel=9)
os.replace(zpath + ".part", zpath)
print("%s %d bytes sha256 %s" % (zpath, os.path.getsize(zpath), sha(zpath)))
print("unpacked %d files, %d bytes" % (len(files), sum(f["size"] for f in files)))
PY
