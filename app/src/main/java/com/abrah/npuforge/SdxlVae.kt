package com.abrah.npuforge

import android.content.Context
import android.os.Build
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import java.io.File
import java.io.IOException
import java.io.InputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.util.zip.ZipInputStream

/**
 * The SDXL VAE encoder/decoder contexts, built ON THIS PHONE for its own HTP arch.
 *
 * Why built here: 1.0.12 and earlier copied Mr.J's precompiled contexts into every SDXL export.
 * Those are v75 contexts, so on a v73 phone (8 Gen 2, 8s Gen 3, 8s Gen 4) the UNet ran and the
 * decode failed: "Request feature arch with value 75 unsupported" (Nightmare #160). A context runs
 * on its own arch or newer, and the phone compiler always builds for the phone's own arch
 * (docs/LIMITS.md), so building here fits every phone that can compile at all.
 *
 * Why fp16-fix and not the checkpoint's VAE: HTP computes float graphs in FP16, and the stock SDXL
 * VAE overflows there (black images, the reason SDXL moved to downloaded contexts in September
 * 2026). `madebyollin/sdxl-vae-fp16-fix` (MIT) is the FP16-safe equivalent; its `sdxl.vae.safetensors`
 * uses checkpoint (ldm) names without the `first_stage_model.` prefix, which is added here so the
 * existing `components_sdxl/vae_*` templates read it like a checkpoint.
 *
 * Built once and cached in `filesDir/vae_sdxl` with a stamp naming what it was built from; a
 * missing or different stamp (for example Mr.J's downloaded contexts from an older version)
 * means rebuild. A VAE zip imported in the Utility tab is stamped [IMPORTED] and used as is.
 *
 * A build for an older chip ([OldChip.Target]) gets its own cache, `filesDir/vae_sdxl_<target>`,
 * compiled for that target through the x86 generator; its stamp names the target and the
 * older-chip bundle instead of this phone's SoC. Imports apply to the phone's own cache only.
 */
object SdxlVae {
    /** Pinned to a commit so the bytes cannot change under the SHA-256. */
    private const val PATH =
        "madebyollin/sdxl-vae-fp16-fix/resolve/207b116dae70ace3637169f1ddd2434b91b3a8cd/sdxl.vae.safetensors"
    private const val SIZE = 334_641_162L
    private const val SHA256 = "235745af8d86bf4a4c1b5b4f529868b37019a10f7c0b2e79ad0abca3a22bc6e1"
    private const val PREFIX = "first_stage_model."

    /** Bump when the VAE templates, QAIRT or the build recipe change. */
    private const val RECIPE = "fp16fix-235745af;qairt-2.50.0.260828;tpl-1"
    const val IMPORTED = "imported"

    val FILES = listOf("vae_encoder.bin", "vae_decoder.bin")

    fun dir(context: Context, target: OldChip.Target? = null) =
        File(context.filesDir, if (target == null) "vae_sdxl" else "vae_sdxl_${target.id}")
    private const val STAMP = "built_for.txt"
    private fun stamp(context: Context, target: OldChip.Target? = null) = File(dir(context, target), STAMP)

    /** What a cache must have been built from: this phone's SoC, or an older-chip target and bundle. */
    internal fun key(target: OldChip.Target?, soc: String = Build.SOC_MODEL) =
        if (target == null) "$RECIPE;soc-$soc" else "$RECIPE;target-${target.id};${OldChip.bundleKey}"

    fun isReady(context: Context, target: OldChip.Target? = null): Boolean {
        val d = dir(context, target)
        if (FILES.any { !File(d, it).isFile || File(d, it).length() == 0L }) return false
        val s = stamp(context, target).takeIf { it.isFile }?.readText()?.trim() ?: return false
        return s == key(target) || (target == null && s == IMPORTED)
    }

    /**
     * The Utility tab's import: replaces the contexts cached in [d] with the two [FILES] of a VAE
     * zip read from [input], and stamps them [IMPORTED] (used as they are, not rebuilt). False,
     * with the cache as it was, when the zip does not hold both or one is empty; an unreadable or
     * cut-off zip throws, with the cache as it was too.
     *
     * ⚠ Unpacked beside the cache and swapped in only when both files are whole. The first
     * version wrote each entry straight over the cached file: a zip with one of the two, or one
     * cut off by a failed download, left a mixed or truncated pair under a stamp that still said
     * ready, so every later SDXL export carried it and nothing rebuilt it.
     */
    internal fun importZip(d: File, input: InputStream): Boolean {
        d.mkdirs()
        val parts = FILES.associateWith { File(d, "$it.import") }
        try {
            val found = mutableSetOf<String>()
            ZipInputStream(input.buffered()).use { zip ->
                var entry = zip.nextEntry
                while (entry != null) {
                    parts[entry.name]?.let { part ->
                        part.outputStream().use { zip.copyTo(it) }
                        found += entry.name
                    }
                    entry = zip.nextEntry
                }
            }
            if (found.size != FILES.size || parts.values.any { it.length() == 0L }) return false
            // As in [ensure]: the stamp goes first, so a kill between the two renames leaves a
            // cache that is rebuilt, not a mixed pair taken for ready.
            File(d, STAMP).delete()
            for ((name, part) in parts) {
                val dest = File(d, name)
                dest.delete()
                if (!part.renameTo(dest)) throw IOException("could not replace $name")
            }
            File(d, STAMP).writeText(IMPORTED)
            return true
        } finally {
            parts.values.forEach { it.delete() }
        }
    }

    /**
     * For the prompt: download size, and the build time. Measured on an idle S25 Ultra (v79,
     * 2026-12-01): encoder 236 s at 3.2 GB peak RSS, decoder 658 s at 4.4 GB, plus the download.
     */
    const val SOURCE_MB = 335
    const val BUILD_MINUTES = 15

    /** Steps [ensure] reports through [Step] when it has to build. */
    const val BUILD_STEPS = 5

    enum class Step { DOWNLOAD, ENCODER_WEIGHTS, ENCODER_COMPILE, DECODER_WEIGHTS, DECODER_COMPILE }

    /**
     * Makes sure this phone's contexts (or [target]'s) exist, building them if needed.
     * [onStep] marks each build step, [onDetail] carries progress text.
     */
    suspend fun ensure(
        context: Context,
        work: File,
        report: ConversionReport,
        onStep: (Step) -> Unit,
        onDetail: (Step, String) -> Unit,
        target: OldChip.Target? = null,
    ) {
        if (isReady(context, target)) {
            report.record("SDXL VAE: cached contexts (${stamp(context, target).readText().trim()})")
            return
        }
        report.record("SDXL VAE: building for ${target?.id ?: Build.SOC_MODEL} (${key(target)})")
        val d = dir(context, target).apply { mkdirs() }
        val vaeWork = File(work, "sdxl_vae").apply { deleteRecursively(); mkdirs() }
        try {
            onStep(Step.DOWNLOAD)
            val source = download(context, d) { onDetail(Step.DOWNLOAD, it) }
            val ckpt = File(vaeWork, "vae_ckpt.safetensors")
            prefixKeys(source, ckpt, PREFIX)
            val built = mutableMapOf<String, File>()
            for ((component, weights, compile) in listOf(
                Triple("vae_encoder", Step.ENCODER_WEIGHTS, Step.ENCODER_COMPILE),
                Triple("vae_decoder", Step.DECODER_WEIGHTS, Step.DECODER_COMPILE),
            )) {
                val componentWork = File(vaeWork, component).apply { mkdirs() }
                onStep(weights)
                val pack = Converter.stageWeights(
                    context, ckpt, componentWork, CheckpointInfo.Model.SDXL, report,
                    templateDirectory = "components_sdxl/$component",
                ) { onDetail(weights, it) }
                onStep(compile)
                val bin = Converter.stageCompile(
                    context, pack, componentWork, CheckpointInfo.Model.SDXL, report, component, target = target,
                ) { onDetail(compile, it) }
                val kept = File(vaeWork, "$component.bin")
                if (!bin.renameTo(kept)) throw Converter.Failure("could not retain $component.bin")
                built[component] = kept
                componentWork.deleteRecursively()
            }
            // Old files (and any stale stamp) go only once both new contexts exist.
            stamp(context, target).delete()
            for ((component, f) in built) {
                val dest = File(d, "$component.bin")
                dest.delete()
                if (!f.renameTo(dest)) f.copyTo(dest, overwrite = true)
            }
            stamp(context, target).writeText(key(target))
            // The 335 MB source is only needed to build again; a later rebuild downloads it again.
            File(d, SOURCE_NAME).delete()
            report.record("SDXL VAE: built ${FILES.joinToString { "$it=${File(d, it).length()}" }}")
        } finally {
            vaeWork.deleteRecursively()
        }
    }

    private const val SOURCE_NAME = "sdxl.vae.fp16fix.safetensors"

    private suspend fun download(context: Context, d: File, onProgress: (String) -> Unit): File {
        val target = File(d, SOURCE_NAME)
        if (target.isFile && target.length() == SIZE && sha256(target) == SHA256) return target
        val part = File(d, "$SOURCE_NAME.part")
        if (d.usableSpace + part.length() < SIZE + 1024L * 1024 * 1024) {
            throw Converter.Failure(
                "Building the SDXL VAE needs about ${(SIZE + 1024L * 1024 * 1024) / 1_000_000} MB free; " +
                    "${d.usableSpace / 1_000_000} MB is available.",
            )
        }
        var lastPct = -1
        try {
            HfDownload.fetch(context, PATH, part, SIZE, onProgress = { done, total ->
                val pct = (done * 100 / total).toInt()
                if (pct != lastPct) {
                    lastPct = pct
                    onProgress("$pct% of ${SIZE / 1_000_000} MB")
                }
            }, onRetry = { onProgress("retrying ($it)") })
        } catch (e: java.io.IOException) {
            throw Converter.Failure(
                "SDXL VAE download failed: ${e.message}. Progress is kept; retry, or import a VAE zip " +
                    "from the Utility tab.",
            )
        }
        onProgress("verifying")
        val hex = sha256(part)
        if (part.length() != SIZE || hex != SHA256) {
            part.delete()
            throw Converter.Failure(
                "The SDXL VAE download failed verification (${hex.take(12)}…); it was removed, please retry.",
            )
        }
        if (!part.renameTo(target)) throw Converter.Failure("could not store the SDXL VAE source")
        return target
    }

    private suspend fun sha256(f: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        f.inputStream().use { input ->
            val buffer = ByteArray(1 shl 20)
            while (true) {
                currentCoroutineContext().ensureActive()
                val n = input.read(buffer)
                if (n < 0) break
                md.update(buffer, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    /**
     * Adds [prefix] to every top-level key of a safetensors JSON header except `__metadata__`,
     * leaving every other byte as it was. A small scanner rather than a JSON library: android.jar's
     * org.json is a stub in unit tests, and re-serialising would reorder and reformat the header.
     */
    internal fun prefixHeader(json: String, prefix: String): String {
        val out = StringBuilder(json.length + 64 * prefix.length)
        var depth = 0
        var i = 0
        var expectKey = false
        while (i < json.length) {
            val c = json[i]
            when {
                c == '"' -> {
                    // Copy the whole string literal, honouring escapes.
                    var j = i + 1
                    while (j < json.length && json[j] != '"') j += if (json[j] == '\\') 2 else 1
                    val literal = json.substring(i, minOf(j + 1, json.length))
                    if (depth == 1 && expectKey && literal != "\"__metadata__\"") {
                        out.append('"').append(prefix).append(literal, 1, literal.length)
                    } else {
                        out.append(literal)
                    }
                    expectKey = false
                    i = j + 1
                    continue
                }
                c == '{' || c == '[' -> { depth++; expectKey = c == '{' && depth == 1 }
                c == '}' || c == ']' -> depth--
                c == ',' -> if (depth == 1) expectKey = true
            }
            out.append(c)
            i++
        }
        require(depth == 0) { "unbalanced safetensors header" }
        return out.toString()
    }

    /**
     * Copies a safetensors file with [prefix] added to every tensor name. Only the JSON header
     * changes; tensor offsets are relative to the data section, so the data is copied verbatim.
     */
    internal fun prefixKeys(src: File, dst: File, prefix: String) {
        RandomAccessFile(src, "r").use { raf ->
            val lenBuf = ByteArray(8)
            raf.readFully(lenBuf)
            val headerLen = ByteBuffer.wrap(lenBuf).order(ByteOrder.LITTLE_ENDIAN).long
            require(headerLen in 2..(64L shl 20)) { "bad safetensors header length $headerLen" }
            val headerBytes = ByteArray(headerLen.toInt())
            raf.readFully(headerBytes)
            var blob = prefixHeader(String(headerBytes, Charsets.UTF_8).trimEnd(), prefix)
                .toByteArray(Charsets.UTF_8)
            val pad = (8 - blob.size % 8) % 8
            if (pad > 0) blob += ByteArray(pad) { ' '.code.toByte() }
            dst.outputStream().buffered(1 shl 20).use { os ->
                os.write(ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(blob.size.toLong()).array())
                os.write(blob)
                val buffer = ByteArray(1 shl 20)
                while (true) {
                    val n = raf.read(buffer)
                    if (n < 0) break
                    os.write(buffer, 0, n)
                }
            }
        }
    }
}
