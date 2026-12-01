#!/bin/bash
# Build the older-chip bundle that npuforge downloads on demand (OldChip.kt):
#   box64 (aarch64, glibc build) + the aarch64 glibc it runs on, QAIRT's x86_64
#   qnn-context-binary-generator and x86 HTP backend with their x86 runtime libraries,
#   and graphrec's x86 replay model lib. On the phone, libulexec.so (jniLibs) starts the
#   glibc loader, which starts box64, which runs the x86 generator; the generator compiles
#   a graphrec recording for the configured dsp_arch / soc_model (docs/LIMITS.md,
#   "Builds for older chips").
#
# Host: Ubuntu 24.04 x86_64 (WSL is fine). The x86 runtime libraries are copied from the
# host's own packages and their versions recorded in the manifest.
# Needs: QNN_SDK_ROOT (QAIRT 2.50.0.260828), GRAPHREC_OUT (native/graphrec/build.sh output
# with libgraphrec_replay_x86.so), curl, dpkg-deb, dpkg-query, python3.
# Output: $OUT/npuforge-oldchip-$VERSION.zip and $OUT/manifest.json; prints the size and
# SHA-256 to pin in OldChip.kt.
#
# Licences (NOTICE section 6): box64 MIT; glibc LGPL-2.1+ (source: the Ubuntu glibc source
# package of the recorded version); libstdc++/libgcc_s/libatomic GPL-3 with the GCC runtime
# library exception; libc++/libc++abi/libunwind Apache-2.0 with LLVM exception; the QAIRT
# files are Qualcomm's and their redistribution is NOT established (NOTICE section 1).
set -euo pipefail
VERSION=1
HERE=$(cd "$(dirname "$0")" && pwd)
: "${QNN_SDK_ROOT:?set QNN_SDK_ROOT to the QAIRT 2.50.0.260828 root}"
: "${GRAPHREC_OUT:?set GRAPHREC_OUT to the native/graphrec/build.sh output directory}"
OUT=${OUT:-$PWD/oldchip-bundle}
CACHE=${CACHE:-$OUT/cache}
STAGE=$OUT/stage
mkdir -p "$OUT" "$CACHE"
rm -rf "$STAGE"; mkdir -p "$STAGE"/{alib,xbin,xlib,licenses}

# Pinned packages. Debian removes superseded sid builds from the pool; if the URL is gone,
# fetch the same file from snapshot.debian.org (the SHA-256 is what matters).
BOX64_DEB=box64_0.4.3-3+dfsg-1_arm64.deb
BOX64_SHA=136cf47a54345d180cdcdb61ac320717d50047d6c0d13ca5e3f6335cd7e1bdbf
BOX64_URL=http://deb.debian.org/debian/pool/main/b/box64/$BOX64_DEB
LIBC6_DEB=libc6_2.39-0ubuntu8.12_arm64.deb
LIBC6_SHA=2578bc27d4e077f5e93c283d2502bc693c516d9590a20a27840b548a4d436820
LIBC6_URL=http://ports.ubuntu.com/ubuntu-ports/pool/main/g/glibc/$LIBC6_DEB

fetch() { # file sha url
  if [ ! -f "$CACHE/$1" ]; then curl -fsSL -o "$CACHE/$1.part" "$3"; mv "$CACHE/$1.part" "$CACHE/$1"; fi
  echo "$2  $CACHE/$1" | sha256sum -c --quiet
}
fetch $BOX64_DEB $BOX64_SHA $BOX64_URL
fetch $LIBC6_DEB $LIBC6_SHA $LIBC6_URL
EX=$OUT/extract; rm -rf "$EX"; mkdir -p "$EX/box64" "$EX/libc6"
dpkg-deb -x "$CACHE/$BOX64_DEB" "$EX/box64"
dpkg-deb -x "$CACHE/$LIBC6_DEB" "$EX/libc6"

cp "$EX/box64/usr/bin/box64" "$STAGE/box64"
cp "$EX/box64/usr/share/doc/box64/copyright" "$STAGE/licenses/box64.copyright"
for l in ld-linux-aarch64.so.1 libc.so.6 libm.so.6 libdl.so.2 libpthread.so.0 librt.so.1 libresolv.so.2 libutil.so.1; do
  cp -L "$EX/libc6/usr/lib/aarch64-linux-gnu/$l" "$STAGE/alib/$l"
done
cp "$EX/libc6/usr/share/doc/libc6/copyright" "$STAGE/licenses/glibc-arm64.copyright"
# Android's app seccomp filter kills glibc's new threads at set_robust_list: patch those
# syscall sites (and rseq) to return ENOSYS. See oldchip_glibc_patch.py.
python3 -I "$HERE/oldchip_glibc_patch.py" "$STAGE/alib/libc.so.6" "$STAGE/alib/ld-linux-aarch64.so.1"
cp "$HERE/oldchip_glibc_patch.py" "$STAGE/licenses/glibc-arm64-patch.py"

Q=$QNN_SDK_ROOT
cp -L "$Q/bin/x86_64-linux-clang/qnn-context-binary-generator" "$STAGE/xbin/"
for l in libQnnHtp.so libQnnHtpNetRunExtensions.so libQnnSystem.so; do
  cp -L "$Q/lib/x86_64-linux-clang/$l" "$STAGE/xlib/"
done
cp "$Q/LICENSE.pdf" "$STAGE/licenses/QAIRT-LICENSE.pdf"
cp -L "$GRAPHREC_OUT/libgraphrec_replay_x86.so" "$STAGE/xlib/"

# x86 runtime from the host: name -> package
declare -A XPKG=(
  [libc.so.6]=libc6 [libm.so.6]=libc6 [ld-linux-x86-64.so.2]=libc6 [libdl.so.2]=libc6
  [libpthread.so.0]=libc6 [librt.so.1]=libc6
  [libstdc++.so.6]=libstdc++6 [libgcc_s.so.1]=libgcc-s1 [libatomic.so.1]=libatomic1
  [libc++.so.1]=libc++1-18 [libc++abi.so.1]=libc++abi1-18 [libunwind.so.1]=libunwind-18
)
PKGS=$OUT/packages.txt
{
  echo "box64 $(dpkg-deb -f "$CACHE/$BOX64_DEB" Version) arm64 (Debian) $BOX64_DEB sha256 $BOX64_SHA"
  echo "libc6 $(dpkg-deb -f "$CACHE/$LIBC6_DEB" Version) arm64 (Ubuntu noble) $LIBC6_DEB sha256 $LIBC6_SHA"
  echo "QAIRT $(basename "$Q") x86_64-linux-clang"
} > "$PKGS"
for l in "${!XPKG[@]}"; do
  p=${XPKG[$l]}
  cp -L "/lib/x86_64-linux-gnu/$l" "$STAGE/xlib/$l" 2>/dev/null || cp -L "/usr/lib/x86_64-linux-gnu/$l" "$STAGE/xlib/$l"
  cp "/usr/share/doc/$p/copyright" "$STAGE/licenses/$p-amd64.copyright"
done
for p in $(printf '%s\n' "${XPKG[@]}" | sort -u); do
  echo "$p $(dpkg-query -W -f='${Version}' "$p:amd64" 2>/dev/null || dpkg-query -W -f='${Version}' "$p") amd64 (host)" >> "$PKGS"
done

cat > "$STAGE/README.txt" <<EOF
npuforge older-chip bundle $VERSION

Runs Qualcomm's x86_64 QNN context-binary generator on an arm64 Android phone through
box64, so a phone can compile HTP contexts for an older chip than its own.
Not a standalone product; npuforge downloads and unpacks it on demand.

Third-party components and their licences are listed in licenses/ and in manifest.json.
glibc (LGPL-2.1+): the corresponding source is the Ubuntu glibc source package of the
version in manifest.json (packages), available from Ubuntu's archive
(https://launchpad.net/ubuntu/+source/glibc). On request the npuforge maintainer will
provide that source for at least three years from distribution. The aarch64 libc.so.6
and ld-linux-aarch64.so.1 are modified: the set_robust_list and rseq system calls return
ENOSYS instead of being made (Android's app seccomp filter forbids them); the patch
program is licenses/glibc-arm64-patch.py.
box64 (MIT): https://github.com/ptitSeb/box64, Debian package version in manifest.json.
QAIRT files (Qualcomm): subject to Qualcomm's licence, licenses/QAIRT-LICENSE.pdf.
EOF

python3 -I - "$STAGE" "$OUT" "$VERSION" "$PKGS" <<'PY'
import hashlib, json, os, sys, zipfile
stage, out, version, pkgs = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
files = []
for root, _, names in os.walk(stage):
    for n in names:
        p = os.path.join(root, n)
        rel = os.path.relpath(p, stage).replace(os.sep, "/")
        data = open(p, "rb").read()
        files.append({"path": rel, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
files.sort(key=lambda f: f["path"])
manifest = {
    "bundle": "npuforge-oldchip", "version": version, "qairt": "2.50.0.260828",
    "launch": "libulexec.so alib/ld-linux-aarch64.so.1 --library-path alib box64 xbin/qnn-context-binary-generator",
    "packages": [l.strip() for l in open(pkgs) if l.strip()],
    "files": files,
}
text = json.dumps(manifest, indent=1)
open(os.path.join(out, "manifest.json"), "w").write(text + "\n")
zpath = os.path.join(out, f"npuforge-oldchip-{version}.zip")
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    def add(name, data):
        info = zipfile.ZipInfo(name, date_time=(2026, 12, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        z.writestr(info, data)
    add("manifest.json", text + "\n")
    for f in files:
        add(f["path"], open(os.path.join(stage, f["path"]), "rb").read())
data = open(zpath, "rb").read()
print(f"{zpath}\nsize {len(data)}\nsha256 {hashlib.sha256(data).hexdigest()}\nunpacked {sum(f['size'] for f in files)} bytes in {len(files)} files")
PY
