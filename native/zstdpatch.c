// zstdpatch: zstd "--patch-from" diffs for large files, as an executable (shipped as
// libzstdpatch.so like tplconv). The output is one ordinary zstd frame with the content size
// (and a checksum) in its header, which is what Local Dream / Nightmare's
// applyZstdPatchToBuffer needs: it decompresses with the base as a raw-content dictionary.
// Patches made by the zstd CLI (`zstd --patch-from=<base> --long=N`) apply here as well.
//
//   zstdpatch diff  <base> <new> <out.patch> [level=3]
//   zstdpatch apply <base> <patch> <out>
//
// Both inputs are mmapped and handled in ONE call (ZSTD_compress2 / ZSTD_decompressDCtx with a
// referenced prefix): streaming would make zstd allocate an input window as large as the base
// (about 1 GB for a UNet context). Level 3 is the default on purpose: for UNet contexts level 19
// made LARGER patches and took 40 to 80 times as long (notes/2026-12-01-sd15-512x768-231tok.md).
//
// Vendored library: native/zstd/ (zstd 1.5.7 single-file build, BSD-3-Clause; see NOTICE).
#define _GNU_SOURCE
#define ZSTD_STATIC_LINKING_ONLY
#include "zstd.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void die(const char* what, const char* detail) {
    fprintf(stderr, "zstdpatch: %s%s%s\n", what, detail ? ": " : "", detail ? detail : "");
    exit(1);
}

static const void* map_file(const char* path, size_t* size) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) die(strerror(errno), path);
    struct stat st;
    if (fstat(fd, &st) || st.st_size <= 0) die("empty or unreadable", path);
    void* p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) die("mmap", path);
    *size = (size_t)st.st_size;
    return p;
}

// Written next to the target and renamed, so a failed run never leaves a truncated output
// that a later step would take for a finished one.
static void write_file(const char* path, const void* data, size_t n) {
    size_t len = strlen(path);
    char* tmp = malloc(len + 6);
    if (!tmp) die("malloc", NULL);
    memcpy(tmp, path, len);
    memcpy(tmp + len, ".part", 6);
    FILE* f = fopen(tmp, "wb");
    if (!f) die(strerror(errno), tmp);
    if (fwrite(data, 1, n, f) != n || fclose(f)) die("write", tmp);
    if (rename(tmp, path)) die(strerror(errno), path);
    free(tmp);
}

// The smallest window that reaches back over a whole base of n bytes.
static int window_log(size_t n) {
    int w = ZSTD_WINDOWLOG_MIN;
    while (((size_t)1 << w) < n && w < ZSTD_WINDOWLOG_MAX_64) w++;
    return w;
}

#define CHECK(x) do { size_t r_ = (x); if (ZSTD_isError(r_)) die(#x, ZSTD_getErrorName(r_)); } while (0)

int main(int argc, char** argv) {
    if (argc < 5 || argc > 6) {
        die("usage: zstdpatch diff <base> <new> <out> [level] | apply <base> <patch> <out>", NULL);
    }
    size_t nb, nx;
    const void* base = map_file(argv[2], &nb);
    const void* x = map_file(argv[3], &nx);
    if (!strcmp(argv[1], "diff")) {
        int level = argc > 5 ? atoi(argv[5]) : 3;
        if (level < 1 || level > ZSTD_maxCLevel()) die("bad level", argv[5]);
        ZSTD_CCtx* c = ZSTD_createCCtx();
        if (!c) die("ZSTD_createCCtx", NULL);
        CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_compressionLevel, level));
        CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_enableLongDistanceMatching, 1));
        CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_windowLog, window_log(nb > nx ? nb : nx)));
        CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_contentSizeFlag, 1));
        CHECK(ZSTD_CCtx_setParameter(c, ZSTD_c_checksumFlag, 1));
        CHECK(ZSTD_CCtx_refPrefix(c, base, nb));
        size_t cap = ZSTD_compressBound(nx);
        void* out = malloc(cap);  // virtual: only the pages the patch fills become resident
        if (!out) die("malloc", NULL);
        size_t n = ZSTD_compress2(c, out, cap, x, nx);
        CHECK(n);
        write_file(argv[4], out, n);
        printf("patch %zu bytes (base %zu, new %zu, level %d)\n", n, nb, nx, level);
    } else if (!strcmp(argv[1], "apply")) {
        if (argc != 5) die("usage: zstdpatch apply <base> <patch> <out>", NULL);
        unsigned long long size = ZSTD_getFrameContentSize(x, nx);
        if (size == ZSTD_CONTENTSIZE_UNKNOWN || size == ZSTD_CONTENTSIZE_ERROR) {
            die("not a zstd frame with a content size", argv[3]);
        }
        ZSTD_DCtx* d = ZSTD_createDCtx();
        if (!d) die("ZSTD_createDCtx", NULL);
        CHECK(ZSTD_DCtx_setParameter(d, ZSTD_d_windowLogMax, ZSTD_WINDOWLOG_MAX_64));
        CHECK(ZSTD_DCtx_refPrefix(d, base, nb));
        void* out = malloc(size ? (size_t)size : 1);
        if (!out) die("malloc", NULL);
        // Verifies the frame checksum when the patch has one (zstd CLI patches and ours do).
        size_t n = ZSTD_decompressDCtx(d, out, (size_t)size, x, nx);
        CHECK(n);
        if (n != size) die("short output", NULL);
        write_file(argv[4], out, n);
        printf("applied %zu bytes\n", n);
    } else {
        die("unknown command", argv[1]);
    }
    return 0;
}
