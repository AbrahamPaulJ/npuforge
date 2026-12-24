package com.abrah.npuforge

import android.annotation.SuppressLint
import android.app.ActivityManager
import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.provider.OpenableColumns
import android.util.Log
import java.io.File
import java.io.OutputStream
import java.security.MessageDigest
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.delay
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.runInterruptible
import kotlinx.coroutines.withContext
import java.util.zip.Deflater
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.time.Duration.Companion.seconds

/**
 * The conversion pipeline: a `.safetensors` in, a model directory out.
 *
 * QNN graphs are populated by [stageWeights], then compiled by [stageCompile].
 * Both model families write checkpoint-owned MNN text encoders via [stageClip].
 *
 * ⚠ These native tools are EXECUTABLES shipped as `lib*.so` in `jniLibs`. Android
 * refuses to execute anything in the writable app data directory, and
 * `nativeLibraryDir` is the one place it allows -- which is why they are named
 * that way and why `useLegacyPackaging = true` is not optional (build.gradle.kts).
 *
 * ⚠ The generator needs its QNN runtime unpacked to a readable directory and
 * pointed at by LD_LIBRARY_PATH / ADSP_LIBRARY_PATH, and the `config_file_path`
 * inside the backend-extension JSON must be an ABSOLUTE on-device path. A
 * relative one is resolved against the process CWD and fails confusingly.
 */
object Converter {

    private const val TAG = "Converter"

    class Failure(message: String, val log: String = "") : Exception(message)

    /**
     * Where converted models land: **`Download/npuforge/<name>.zip`**.
     *
     * Not the app's own external files directory. That is private to this app,
     * so a model written there is invisible to every file manager and to the
     * generator that is supposed to load it -- the conversion succeeded and the
     * result was unreachable. Downloads is written through MediaStore, which
     * needs no storage permission on API 29+ and leaves the files where a
     * person can actually find them.
     */
    const val OUTPUT_SUBDIR = "npuforge"
    /** In `template_swap/` and in every SD1.5 Swap export ([CheckpointInfo.Model.SD15_SWAP]). */
    const val SWAP_MARKER = "lora_targets.json"
    /** Swap v2: the IP-Adapter layers, in the UNet's `ipk_i` / `ipv_i` input order. */
    const val IP_MARKER = "ip_targets.json"
    /**
     * Swap v3: in `template_swap/`, the features its feature-gated `libqnn_model.so` can leave out
     * (`{"features":["lora","cn","ip","inp"]}`); in an export, the ones its UNet actually has. A
     * template without it (Swap v2) builds every feature and ignores `QNN_TPL_DROP`.
     */
    const val SWAP_FEATURES_MARKER = "swap_features.json"
    /** LocalDream/Nightmare marker: launch the backend with `--use_v_pred`. */
    const val V_PRED_MARKER = "V_PRED"
    /** Per-model render defaults read by Nightmare and Local Dream ([SpeedLora.configJson]). */
    const val SPEED_CONFIG = "config.json"

    internal fun predictionMarkers(type: CheckpointInfo.PredictionType): Map<String, String> =
        if (type == CheckpointInfo.PredictionType.V_PREDICTION) mapOf(V_PRED_MARKER to "")
        else emptyMap()
    /**
     * Every Swap feature name, in `QNN_TPL_DROP` spelling: LoRA, ControlNet, IP-Adapter, inpaint, and
     * SDXL Swap v2's conv LoRA, FreeU, PAG and attention coupling (regional prompts).
     * ⚠ A template feature missing from this list is never dropped: it would stay in every graph.
     */
    val SWAP_FEATURES = listOf("lora", "cn", "ip", "inp", "conv", "freeu", "pag", "couple")

    /**
     * Features a template has but this build does not OFFER, so every compile leaves them out. SDXL
     * Swap v2's conv LoRA, FreeU, PAG and coupling: no app feeds them yet, a kept feature costs render
     * time even unused, and coupling with the other features does not fit one HTP process on an
     * S25 (4.02 GB; docs/SDXL-SWAP-TEMPLATE.md §7c).
     */
    // ⚠ SDXL Swap's Inpaint stays unoffered (the user's call, 2026-10-06): it renders blotchy,
    // photographic fills on Illustrious, unresolved -- the quantized context reproduces fp32 on
    // held-out rows, so the add-difference itself is the suspect (docs/SDXL-SWAP-TEMPLATE.md §7a).
    // ControlNet and IP-Adapter are offered again from 1.0.12 as a PREVIEW (the user, 2026-10-07):
    // the test conversion that Nightmare's SDXL ControlNet / IP support is built against.
    // SD1.5 Swap keeps every feature (walked on the phone in v3).
    private val UNOFFERED = mapOf(
        CheckpointInfo.Model.SDXL_SWAP to setOf("inp", "conv", "freeu", "pag", "couple"),
    )

    /** The SDXL Swap template's name and prompt length, from its `swap_features.json` (`sdxl_swap_v2`, 462). */
    fun sdxlSwapTemplate(context: Context): Pair<String, Int> = runCatching {
        val text = context.assets.open("${CheckpointInfo.Model.SDXL_SWAP.templateDirectory}/$SWAP_FEATURES_MARKER")
            .use { it.readBytes().toString(Charsets.UTF_8) }
        val name = Regex("\"template\"\\s*:\\s*\"(\\w+)\"").find(text)?.groupValues?.get(1) ?: "sdxl_swap_v1"
        val tokens = Regex("\"text_tokens\"\\s*:\\s*(\\d+)").find(text)?.groupValues?.get(1)?.toInt() ?: 231
        name to tokens
    }.getOrDefault("sdxl_swap_v1" to 231)

    /** The features a Swap template's gated lib can leave out; empty for one that cannot (Swap v2). */
    fun swapTemplateFeatures(context: Context, model: CheckpointInfo.Model): List<String> = runCatching {
        val text = context.assets.open("${model.templateDirectory}/$SWAP_FEATURES_MARKER")
            .use { it.readBytes().toString(Charsets.UTF_8) }
        val listed = Regex("\"(\\w+)\"").findAll(text.substringAfter("[")).map { it.groupValues[1] }.toSet()
        SWAP_FEATURES.filter { it in listed }
    }.getOrDefault(emptyList())

    /** The features the user may keep: the template's, minus any this build does not offer. */
    fun swapFeaturesSupported(
        context: Context,
        model: CheckpointInfo.Model = CheckpointInfo.Model.SD15_SWAP,
    ): List<String> = swapTemplateFeatures(context, model) - UNOFFERED[model].orEmpty()

    fun swapFeaturesJson(kept: Collection<String>, template: String = "swap_v3"): String =
        "{\"template\":\"$template\",\"features\":[" +
            SWAP_FEATURES.filter { it in kept }.joinToString(",") { "\"$it\"" } + "]}"

    /**
     * ⭐⭐ What a kept feature needs to be fed, per family -- the template's contract
     * (docs/SD15-LORA-CN-TEMPLATE.md, docs/SDXL-SWAP-TEMPLATE.md §1, §7c), so an importer
     * sizes its inputs from the export instead of from a guess. Scalars only (see [manifestJson]).
     */
    private fun featureDetail(model: CheckpointInfo.Model, feature: String): String? {
        val xl = model == CheckpointInfo.Model.SDXL_SWAP
        return when (feature) {
            "lora" -> "{\"targets\":\"$SWAP_MARKER\",\"rank\":64}"
            "cn" -> if (xl) "{\"residuals\":10,\"hint\":1024}" else "{\"residuals\":13,\"hint\":512}"
            "ip" -> "{\"targets\":\"$IP_MARKER\",\"layers\":${if (xl) 70 else 16}}"
            "inp" -> "{\"mask\":${if (xl) 128 else 64}}"
            "conv" -> "{\"targets\":\"conv_targets.json\",\"rank\":32}"
            else -> null
        }
    }

    /**
     * ⭐⭐⭐ `swap_features.json` -- what this conversion IS, in EVERY export since 1.0.12 (the name
     * is historical: it began as the Swap v3 feature list). Importers decide what to offer from
     * THIS, never from the folder or zip name, which the user may change.
     *
     * `schema` 2 adds, beside v1's `template` and `features`: `producer`, `family` (sd15 | sdxl),
     * `kind` (plain | inpaint | swap), `prediction` (eps | v), `text_tokens`, `size` (the square
     * render), `soc` (the chip the context was compiled on -- on-phone compiles target the device's
     * own arch), `target` (only in a build for an older chip, [OldChip]: the arch, QNN SoC model
     * and VTCM the contexts were compiled for) and `detail` (per kept feature, [featureDetail]).
     * A plain SD1.5 export may also have `sizes` (`["512x768","768x512"]`: each a `<W>x<H>.patch`
     * of unet.bin in the zip, [stageExtraSizes]) and `long_prompt` (`{"text_tokens":231,"chunk":77,
     * "patch":"231_masked.patch","mask":"encoder_attention_mask"}`, [stageLongPromptPatch]); each
     * key is absent when the export has no such patch, and `text_tokens` stays unet.bin's 77.
     * `baked_loras` (absent when none): each LoRA merged into the weights at conversion, as
     * `{"name","strength","sha256"}` (`sha256`: the file's first 10 hex digits, CivitAI's AutoV2)
     * plus `"speed"` (the [SpeedLora.Recipe] kind, e.g. `dmd2`) for a recognised speed LoRA, whose
     * settings the export's `config.json` then carries ([SpeedLora.configJson]).
     *
     * ⚠⚠ `features` is the LAST key and nothing after it may quote a feature name: Nightmare's
     * backend (patch 020) looks for `"inp"` ANYWHERE after `"features"`. `detail` therefore comes
     * BEFORE it. A schema-1 reader (Nightmare up to 1.6.099) still finds `template` and `features`.
     */
    fun manifestJson(
        model: CheckpointInfo.Model,
        kept: Collection<String>,
        template: String,
        textTokens: Int,
        prediction: CheckpointInfo.PredictionType,
        producer: String,
        soc: String,
        target: OldChip.Target? = null,
        /** Extra render sizes carried as `<W>x<H>.patch` ([stageExtraSizes]), e.g. `512x768`. */
        sizes: List<String> = emptyList(),
        /** A 77-token UNet that also carries the masked 231-token graph as a patch ([stageLongPromptPatch]). */
        longPromptPatch: String? = null,
        /** LoRAs merged into this export's weights ([SpeedLora.Baked]), in conversion order. */
        bakedLoras: List<SpeedLora.Baked> = emptyList(),
    ): String {
        val family = when (model) {
            CheckpointInfo.Model.SDXL, CheckpointInfo.Model.SDXL_SWAP -> "sdxl"
            else -> "sd15"
        }
        val kind = when (model) {
            CheckpointInfo.Model.SD15_SWAP, CheckpointInfo.Model.SDXL_SWAP -> "swap"
            CheckpointInfo.Model.SD15_INPAINT -> "inpaint"
            else -> "plain"
        }
        val features = SWAP_FEATURES.filter { it in kept }
        val detail = features.mapNotNull { f -> featureDetail(model, f)?.let { "\"$f\":$it" } }
        fun q(s: String) = "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"") + "\""
        return "{\"schema\":2,\"producer\":${q(producer)},\"template\":${q(template)}," +
            "\"family\":\"$family\",\"kind\":\"$kind\"," +
            "\"prediction\":\"${if (prediction == CheckpointInfo.PredictionType.V_PREDICTION) "v" else "eps"}\"," +
            "\"text_tokens\":$textTokens,\"size\":${if (family == "sdxl") 1024 else 512},\"soc\":${q(soc)}," +
            // Additive schema-2 keys, before `features` (see the warning above). `sizes`: the patch
            // files beside unet.bin, named as Nightmare looks them up (`512x768.patch`).
            (if (sizes.isNotEmpty()) "\"sizes\":[" + sizes.joinToString(",") { q(it) } + "]," else "") +
            (longPromptPatch?.let {
                "\"long_prompt\":{\"text_tokens\":$LONG_PROMPT_TOKENS,\"chunk\":77,\"patch\":${q(it)}," +
                    "\"mask\":\"encoder_attention_mask\"},"
            } ?: "") +
            (if (bakedLoras.isNotEmpty()) "\"baked_loras\":[" + bakedLoras.joinToString(",") { b ->
                "{\"name\":${q(b.name)},\"strength\":${b.strength},\"sha256\":${q(b.sha256)}" +
                    (b.recipe?.let { ",\"speed\":${q(it.kind)}" } ?: "") + "}"
            } + "]," else "") +
            (target?.let {
                "\"target\":{\"id\":\"${it.id}\",\"dsp_arch\":\"v${it.arch}\",\"soc_model\":${it.socModel}," +
                    "\"vtcm_mb\":${it.vtcmMb}},"
            } ?: "") +
            "\"detail\":{${detail.joinToString(",")}}," +
            "\"features\":[" + features.joinToString(",") { "\"$it\"" } + "]}"
    }

    /** A conversion's work folder under `noBackupFilesDir`, and the stand-alone VAE build's own. */
    const val WORK_DIR = "conversion-work"
    const val VAE_WORK_DIR = "vae-work"

    /**
     * What the Utility tab's "Clear Cache" deletes. ⚠ While a conversion or a VAE build runs
     * ([running]) the work folders stay. The button deleted `conversion-work` whenever it was
     * tapped, and the Utility tab is open during a conversion: that takes the copied checkpoint,
     * the weight pack and the compiler's files from under the running tools, so the next stage
     * finds no input (read from the code, 2026-12-24; not tried on a phone). With nothing
     * running, both work folders go: `vae-work` was not in the list, so what a VAE build killed
     * with its process left there stayed.
     */
    internal fun clearable(cacheDir: File, codeCacheDir: File, noBackupFilesDir: File, running: Boolean): List<File> =
        listOf(cacheDir, codeCacheDir) +
            if (running) emptyList()
            else listOf(File(noBackupFilesDir, WORK_DIR), File(noBackupFilesDir, VAE_WORK_DIR))

    /** The size the document provider gives for [uri], or null: it need not give one. */
    internal fun documentSize(context: Context, uri: Uri): Long? = runCatching {
        context.contentResolver.query(uri, arrayOf(OpenableColumns.SIZE), null, null, null)?.use { c ->
            if (c.moveToFirst() && !c.isNull(0)) c.getLong(0) else null
        }
    }.getOrNull()

    /** A copy that cannot fit: megabytes it needs (rounded up) and megabytes free (rounded down). */
    data class NoRoom(val neededMb: Long, val freeMb: Long)

    /**
     * Whether a file of [size] bytes can be copied where [free] bytes are free: null when it fits,
     * else the two numbers for the message. A [size] that is null or not positive means the
     * document provider did not give one (it need not): nothing is refused and the copy decides.
     * ⚠ No margin is added on purpose: this refuses only a copy that is certain to fail, so a
     * multi-GB copy does not run for minutes into a full disk. What the later stages need is
     * checked where it is known ([heapStorageNeed]).
     */
    internal fun importNoRoom(size: Long?, free: Long): NoRoom? {
        if (size == null || size <= 0 || free >= size) return null
        val mb = 1_000_000L
        return NoRoom((size + mb - 1) / mb, maxOf(free, 0) / mb)
    }

    /**
     * Copies checkpoint or LoRA data into this conversion's work directory; [digest], when given,
     * hashes the bytes on the way (a baked LoRA's SHA-256 for the manifest, at no extra read).
     */
    suspend fun importFile(
        context: Context, uri: Uri, dst: File, digest: MessageDigest? = null, onBytes: (Long) -> Unit,
    ): File {
        context.contentResolver.openInputStream(uri)!!.use { input ->
            dst.outputStream().use { out ->
                val buf = ByteArray(1 shl 20)
                var total = 0L
                while (true) {
                    currentCoroutineContext().ensureActive()
                    val n = input.read(buf)
                    if (n <= 0) break
                    out.write(buf, 0, n)
                    digest?.update(buf, 0, n)
                    total += n
                    onBytes(total)
                }
            }
        }
        return dst
    }

    /**
     * Runs a tool, reporting progress as it goes.
     *
     * Streamed rather than read at the end: the compile is ~95 s during which
     * the UI would otherwise say nothing at all, and the generator prints a
     * percentage we can surface. Only the last 200 lines are kept -- the
     * generator draws progress bars and the full log is megabytes of them.
     */
    private suspend fun run(
        cmd: List<String>,
        env: Map<String, String>,
        cwd: File,
        report: ConversionReport,
        onLine: (String) -> Unit,
    ): String = coroutineScope {
        val pb = ProcessBuilder(cmd).directory(cwd).redirectErrorStream(true)
        pb.environment().putAll(env)
        report.record("command=${cmd.joinToString(" ")}; cwd=$cwd; environment=$env")
        val ioBefore = ProcIo.read("self")
        val startedAt = System.nanoTime()
        val p = pb.start()
        // Android UNIXProcess exposes its PID in toString(), not Java 9 Process.pid().
        val pid = Regex("pid=(\\d+)").find(p.toString())?.groupValues?.get(1)?.toLongOrNull()
        report.record("Started pid=$pid")
        val monitor = launch(Dispatchers.IO) {
            while (true) {
                report.snapshot(pid)
                delay(5.seconds)
            }
        }
        val tail = ArrayDeque<String>()
        try {
            val output = launch(Dispatchers.IO) {
                p.inputStream.bufferedReader().useLines { lines ->
                    lines.forEach { line ->
                        if (tail.size >= 200) tail.removeFirst()
                        tail.addLast(line)
                        report.record(line)
                        Log.i(TAG, line)
                        onLine(line)
                    }
                }
            }
            val rc = runInterruptible(Dispatchers.IO) { p.waitFor() }
            output.join()
            monitor.cancelAndJoin()
            val ioAfter = ProcIo.read("self")
            val io = ProcIo.summary(
                cmd.first().substringAfterLast('/'), (System.nanoTime() - startedAt) / 1_000_000_000,
                if (ioBefore != null && ioAfter != null) ioAfter - ioBefore else null, report.takeChildIo(pid),
            )
            report.record(io)
            Log.i(TAG, io)
            report.snapshot()
            val signal = when (rc) {
                134 -> "SIGABRT (abort)"
                135 -> "SIGBUS (bus error)"
                137 -> "SIGKILL (killed; not proof of OOM)"
                139 -> "SIGSEGV (segmentation fault)"
                else -> ""
            }
            val outcome = "pid=$pid exit=$rc $signal"
            report.record(outcome)
            onLine(outcome)
            if (rc != 0 && pid != null) report.exitDetails(pid.toInt())
            val log = tail.joinToString(System.lineSeparator())
            Log.i(TAG, "rc=$rc for ${cmd.first().substringAfterLast('/')}")
            if (rc != 0) throw Failure("${cmd.first().substringAfterLast('/')} failed (rc $rc) $signal", log)
            log
        } finally {
            // A cancelled service must release the compiler and its native memory.
            p.destroyForcibly()
            withContext(NonCancellable + Dispatchers.IO) {
                p.waitFor()
                monitor.cancelAndJoin()
            }
        }
    }


    /**
     * Copies the hexagon skels where the DSP can read them.
     *
     * Every arch is copied rather than just this chip's: which skel FastRPC
     * wants is decided by the DEVICE, not by the graph being compiled, and
     * detecting that here would be a second thing to get wrong. ~145 MB of app
     * storage, written once.
     *
     * These are public libraries copied from the APK, never checkpoints or user
     * data. FastRPC runs outside the app UID and requires read/traverse access;
     * owner-only permissions break DSP loading (see docs/ANDROID.md, section 3).
     */
    @SuppressLint("SetWorldReadable")
    internal fun stageDspLibs(context: Context, from: File): File {
        val into = File(context.filesDir, "qnnlibs").apply { mkdirs() }
        val wanted = from.listFiles().orEmpty().filter {
            it.name.startsWith("libQnnHtpV") && !it.name.endsWith("Stub.so")
        }
        if (wanted.isEmpty()) throw Failure("no hexagon libraries in nativeLibraryDir")
        for (f in wanted) {
            val out = File(into, f.name)
            if (!out.exists() || out.length() != f.length()) f.copyTo(out, overwrite = true)
            // ⚠⚠ World-readable, every time. File.copyTo creates 0600 and the DSP
            // runs outside this UID, so a 0600 skel gives "Failed to load skel,
            // error: 4000" -- byte-identical to a working one and sitting in the
            // right directory. An `adb cp` preserved 0755 and worked, which is
            // what made the two cases look the same when they were not.
            out.setReadable(true, false)
        }
        into.setReadable(true, false)
        into.setExecutable(true, false)
        return into
    }

    /** Stage 1: checkpoint -> weight pack. */
    suspend fun stageWeights(
        context: Context,
        ckpt: File,
        work: File,
        model: CheckpointInfo.Model,
        report: ConversionReport,
        loras: List<Pair<File, Float>> = emptyList(),
        templateDirectory: String = model.templateDirectory,
        extraArgs: List<String> = emptyList(),
        onLine: (String) -> Unit = {},
    ): File {
        val tpl = File(work, "template").apply { mkdirs() }
        for (name in context.assets.list(templateDirectory).orEmpty()) {
            // `res/` (a directory: the template's graph variants) is copied one file at a time,
            // only for a variant this conversion builds ([variantLib]).
            if (name == VARIANT_DIR) continue
            context.assets.open("$templateDirectory/$name").use { input ->
                File(tpl, name).outputStream().use { input.copyTo(it) }
            }
        }
        val exe = File(context.applicationInfo.nativeLibraryDir, "libtplconv.so")
        val pack = File(work, "out.pack")
        // Merged into the weights before quantizing, not applied at runtime:
        // UPDATEABLE_STATIC costs 2.8x inference on this hardware. The result is
        // an ordinary model. Several adapters stack in one pass.
        run(
            listOf(
                exe.absolutePath,
                File(tpl, "recipe.bin").absolutePath,
                File(tpl, "tpl_trim.pack").absolutePath,
                ckpt.absolutePath,
                pack.absolutePath,
            ) + loraArgs(loras) + extraArgs,
            emptyMap(), work, report, onLine,
        )
        if (!pack.isFile || pack.length() == 0L) throw Failure("tplconv produced no pack")
        return pack
    }

    /**
     * Phones below this much RAM compile the SD1.5 UNet with the storage-backed
     * allocator that SDXL always uses.
     *
     * ⚠ An 8 GB SM8450 (7.5 GB reported) had the whole app killed at the UNet
     * compile's ~4.3 GB anonymous peak with 0.6 GB left; a run that happened to
     * survive the same peak had 0.66 GB left (September 2026 reports). On the
     * S25 Ultra the allocator took the compiler's anonymous peak from 2.89 GB to
     * 0.03 GB, cost 70 s -> 157 s and ~4.6 GB of temporary storage, and the
     * context binary matched a normal compile except for the 2 bytes that differ
     * between any two normal compiles. The VAE compiles are small and stay on
     * the normal allocator.
     */
    private const val LOW_RAM_BYTES = 10L * 1024 * 1024 * 1024

    fun isLowRam(context: Context): Boolean = totalMem(context) < LOW_RAM_BYTES

    /** RAM Android reports for this phone (MemTotal: 10.85 GiB on a 12 GB S25 Ultra). */
    fun totalMem(context: Context): Long {
        val memory = ActivityManager.MemoryInfo()
        context.getSystemService(ActivityManager::class.java).getMemoryInfo(memory)
        return memory.totalMem
    }

    /**
     * Which per-chip `htp_config_<tier>.json` a template may carry.
     *
     * ⚠ On the phone the context is built for the DEVICE's own arch: contexts
     * compiled on an SM8750 report dspArch 79 / socModel 69 whether the config
     * said v73 or v69 (September 2026). The config's graph options (VTCM, O,
     * finalize settings) still apply. What 8 Gen 1 needed was the V69 HTP
     * libraries; its `htp_config_8gen1.json` (v69, soc 36) is the tested
     * configuration and matches the device anyway.
     */
    fun socTier(): String = when (Build.SOC_MODEL) {
        "SM8750" -> "8elite"
        "SM8850" -> "8gen5"
        "SM8450", "SM8475" -> "8gen1"
        else -> Build.SOC_MODEL.lowercase()
    }

    // ---- Graph variants of the plain SD1.5 template: other render sizes, 231-token prompts ----
    // notes/2026-12-01-sd15-512x768-231tok.md. A variant is a different model lib for the SAME
    // recipe and weight pack (no weight shape depends on H, W or the token count), shipped as a
    // zstd patch of the template's libqnn_model.so and compiled on the phone from the pack the
    // main UNet used. The resulting context travels in the export as a patch of unet.bin.

    /** Where a template keeps its graph variants: `res/<variant>.zst`, zstd patches of `libqnn_model.so`. */
    const val VARIANT_DIR = "res"
    /** The extra SD1.5 render sizes an export can carry, W x H as Nightmare names their patches. */
    val EXTRA_SIZES = listOf("512x768", "768x512")
    /** The masked 231-token (3 x 77) SD1.5 UNet variant. */
    const val LONG_PROMPT_VARIANT = "t231"
    const val LONG_PROMPT_TOKENS = 231
    /** The 231-token graph beside a 77-token unet.bin, as a patch of it. */
    const val LONG_PROMPT_PATCH = "231_masked.patch"
    private val SIZE_PATCH = Regex("""\d+x\d+\.patch""")

    /** `512x768` -> `512x768.patch`, the name Nightmare's `Res.patchName` looks up. */
    fun sizePatchName(size: String) = "$size.patch"

    /** The variant names in a template's `res/` listing (`512x768.zst` -> `512x768`). */
    fun variantsIn(names: Array<String>?): Set<String> =
        names.orEmpty().filter { it.endsWith(".zst") && it.length > 4 }.map { it.removeSuffix(".zst") }.toSet()

    /**
     * The graph variants [model]'s template ships. Only the plain SD1.5 template has them, and only
     * plain SD1.5 is offered them: Nightmare applies resolution patches to plain SD1.5 (and 9-channel
     * inpaint) models, never to Swap (`ModelSpec.servesPatches`), and no inpaint variant exists.
     */
    fun templateVariants(context: Context, model: CheckpointInfo.Model): Set<String> =
        if (model != CheckpointInfo.Model.SD15) emptySet()
        else variantsIn(runCatching { context.assets.list("${model.templateDirectory}/$VARIANT_DIR") }.getOrNull())

    /** What one conversion builds beside its 512x512 77-token UNet. */
    data class Variants(val sizes: List<String> = emptyList(), val longPrompt: Boolean = false) {
        /** One more UNet compile each. */
        val count: Int get() = sizes.size + (if (longPrompt) 1 else 0)
    }

    /**
     * The one rule for which variants a conversion builds, shared by the UI and the service:
     * plain SD1.5 only; sizes the template does not ship are dropped; sizes come out in
     * [EXTRA_SIZES] order, once each. Sizes and the long prompt are NOT combined into one graph:
     * the size patches are 77-token graphs and the 231-token graph is 512x512 only (no
     * `512x768_t231` variant is shipped or measured), so asking for both gives separate patches.
     */
    fun chooseVariants(
        model: CheckpointInfo.Model,
        sizes: Collection<String>,
        longPrompt: Boolean,
        available: Set<String>,
    ): Variants =
        if (model != CheckpointInfo.Model.SD15) Variants()
        else Variants(
            EXTRA_SIZES.filter { it in sizes && it in available },
            longPrompt && LONG_PROMPT_VARIANT in available,
        )

    /** The `sizes` intent extra and saved UI state: `512x768,768x512`. */
    fun parseSizes(text: String?): List<String> =
        text?.split(',')?.map { it.trim() }?.filter { it.isNotEmpty() }.orEmpty()

    /** The manifest's `sizes` and long-prompt patch, read off the export's extra entry names. */
    fun variantEntries(entryNames: Collection<String>): Pair<List<String>, String?> =
        entryNames.filter { SIZE_PATCH.matches(it) }.map { it.removeSuffix(".patch") } to
            entryNames.firstOrNull { it == LONG_PROMPT_PATCH }

    /** `libzstdpatch.so diff|apply <base> <in> <out>` (native/zstdpatch.c). */
    private suspend fun zstdPatch(
        context: Context, op: String, base: File, input: File, out: File, work: File, report: ConversionReport,
        onLine: (String) -> Unit,
    ) {
        run(
            listOf(File(context.applicationInfo.nativeLibraryDir, "libzstdpatch.so").absolutePath, op,
                base.absolutePath, input.absolutePath, out.absolutePath),
            emptyMap(), work, report, onLine,
        )
        if (!out.isFile || out.length() == 0L) throw Failure("zstdpatch $op produced no ${out.name}")
    }

    /**
     * Rebuilds a variant's model lib from the template's own and its `res/<variant>.zst`; returns its
     * file name inside `template/`. `768x512` changes only tensor dimensions (14 KB patch). ⚠ `512x768`
     * is NOT the direct portrait graph, which the HTP compiler turns into a much less accurate program
     * (27 vs 41 dB on the x86 simulator, v73 and v79): it is the 768x512 graph run on the transposed
     * latent, with the 3x3 kernels transposed as the pack is read (`hw_swap.py`, 510 KB). `t231` adds
     * the `encoder_attention_mask` input and the 128 masked cross-attention softmaxes (613 KB).
     */
    suspend fun variantLib(
        context: Context, work: File, model: CheckpointInfo.Model, variant: String, report: ConversionReport,
        onLine: (String) -> Unit = {},
    ): String {
        val tpl = File(work, "template")
        val patch = File(tpl, "$VARIANT_DIR/$variant.zst").apply { parentFile?.mkdirs() }
        context.assets.open("${model.templateDirectory}/$VARIANT_DIR/$variant.zst").use { input ->
            patch.outputStream().use { input.copyTo(it) }
        }
        val name = "libqnn_model_$variant.so"
        zstdPatch(context, "apply", File(tpl, "libqnn_model.so"), patch, File(tpl, name), work, report, onLine)
        patch.delete()
        return name
    }

    /**
     * One variant UNet, kept as a patch of [unet]: its lib, the SAME weight pack compiled through it
     * (one more UNet compile, at least as long as the main one), then `zstdpatch diff` (level 3;
     * 3.3 to 7.3 MB). The variant context (about 885 MB) exists only until its patch is made.
     */
    private suspend fun stageVariant(
        context: Context, pack: File, work: File, unet: File, model: CheckpointInfo.Model,
        report: ConversionReport, variant: String, entryName: String, target: OldChip.Target?,
        onLine: (String) -> Unit,
    ): Pair<File, String> {
        val lib = variantLib(context, work, model, variant, report, onLine)
        val other = stageCompile(context, pack, work, model, report, component = "unet_$variant", target = target,
            modelLib = lib, keepPack = true, onLine = onLine)
        val patch = File(work, entryName)
        try {
            zstdPatch(context, "diff", unet, other, patch, work, report, onLine)
            report.record("Variant $variant: context ${other.length()} B, $entryName ${patch.length()} B")
        } finally {
            other.delete()
            File(File(work, "template"), lib).delete()
        }
        return patch to entryName
    }

    /**
     * Extra render sizes for a plain SD1.5 export, as Local Dream / Nightmare resolution patches
     * (`<W>x<H>.patch`, [sizePatchName]). Nightmare already lists every such file in a plain SD1.5
     * model folder as a size and launches its backend with `--patch`; it decodes non-512 sizes with
     * its tiled 512 VAE decoder.
     */
    suspend fun stageExtraSizes(
        context: Context,
        pack: File,
        work: File,
        unet: File,
        model: CheckpointInfo.Model,
        report: ConversionReport,
        sizes: List<String>,
        target: OldChip.Target? = null,
        onSize: (String) -> Unit = {},
        onLine: (String) -> Unit = {},
    ): List<Pair<File, String>> = sizes.map { size ->
        onSize(size)
        stageVariant(context, pack, work, unet, model, report, size, sizePatchName(size), target, onLine)
    }

    /**
     * Long prompts without breaking importers that know only 77 tokens: unet.bin stays the 77-token
     * graph and the masked 231-token graph is stored as [LONG_PROMPT_PATCH]. Its inputs:
     * `text_embedding` [1,231,768] (three 77-token CLIP chunks, unused chunks zero) and
     * `encoder_attention_mask` [1,231] (1.0 over every position of a used chunk, 0.0 otherwise:
     * Nightmare's SDXL `231_masked_v1` convention). 512x512 only. An importer applies the patch
     * like a resolution patch when a prompt needs more than one chunk.
     */
    suspend fun stageLongPromptPatch(
        context: Context,
        pack: File,
        work: File,
        unet: File,
        model: CheckpointInfo.Model,
        report: ConversionReport,
        target: OldChip.Target? = null,
        onLine: (String) -> Unit = {},
    ): Pair<File, String> =
        stageVariant(context, pack, work, unet, model, report, LONG_PROMPT_VARIANT, LONG_PROMPT_PATCH, target, onLine)

    /** Stage 2: weight pack -> context binary. */
    /**
     * Free storage a compile with the storage-backed heap (libcompiler_heap.so) needs in its work
     * directory. ⚠ Measured on the S25 Ultra, 2026-12-01 (notes/2026-12-01-phone-tests.md): the SDXL
     * UNet peaked at 12.3 GiB of heap files and the SDXL VAE decoder at 6.9 GiB; the old checks
     * asked only for ~1.3 GB, and the run passed because space had been freed first. Historical
     * SD1.5 low-RAM UNet: ~4.6 GB. The SDXL encoder is not measured (the decoder's figure is used).
     */
    internal fun heapStorageNeed(isSdxl: Boolean, component: String): Long {
        val gb = 1_000_000_000L
        return when {
            isSdxl && component.startsWith("unet") -> 14 * gb
            isSdxl -> 8 * gb
            else -> 5 * gb
        }
    }

    /**
     * How the storage-backed compiler heap splits one compile between RAM and files
     * (`QNN_COMPILER_HEAP_ANON_MIB`, `QNN_COMPILER_HEAP_SLAB_ANON_MIB`, native/compiler_heap.c).
     * [anonymousMib] of mapping capacity stays in anonymous memory (RAM and compressed swap); at
     * most [slabMib] of it goes to slabs (objects up to 1 MiB), the rest to larger blocks.
     * Beyond it the heap is file-backed as before.
     */
    data class HeapPlan(val anonymousMib: Long, val slabMib: Long)

    /**
     * ⚠ File-backed heap pages are written to flash within seconds (this phone class writes dirty
     * pages back past 25 MiB or after 2 s), and the SDXL UNet compiler churns its memory: 310 GB
     * written for one compile against a 12.6 GiB heap (notes/2026-12-01-heap-writes.md). Measured on the
     * S25 Ultra (10.85 GiB visible, owner's apps open), shell compiles: the plain allocator (all
     * anonymous) was stopped at 55 s with MemAvailable under 1.5 GB, so RAM alone does not hold the
     * compile there. Blocks over 1 MiB are scratch (143 of 152 GB allocated in 10 min was freed within
     * a second), so the RAM share goes to them first and slabs get at most [SLAB_SHARE_PERCENT] of it.
     * This plan (5,993 MiB, 4,015 for slabs) reached the compile's last phase in 10 min with 46.5 GB
     * written, where the all-files heap took 18 min and 279 GB. ⚠ UNPROVEN: no compile with a RAM
     * share has finished yet. Every one was stopped by the shell test's 1.5 GB MemAvailable guard when
     * the last phase takes about 2 GB outside the heap (seen in the all-files run too), so the output
     * has not been compared with the all-files heap's. A smaller share (4,000 MiB, 2,500 for slabs)
     * wrote more (95 GB by 460 s) and vanished at 460 s without an exit record, as one 6,000 MiB run
     * did: most likely adbd restarting, which kills every process started from adb shell (inferred;
     * a compile started by the app is not in that group). So [HEAP_RAM_SHARE] is OFF: every compile
     * keeps the whole heap on files, as before this change. The next measurement is an in-app compile
     * with a build made for it (`BuildConfig.HEAP_RAM_TEST`, docs/BUILD.md). Other phone sizes are
     * scaled from that one phone (the reserve left for Android and apps), not measured.
     * [disabled]: a compile with a RAM share died with the app before (see [stageCompile]); keep
     * every byte on files from then on.
     */
    internal fun heapPlan(
        totalMemBytes: Long, isSdxl: Boolean, component: String, disabled: Boolean,
        enabled: Boolean = HEAP_RAM_SHARE,
    ): HeapPlan {
        // The SDXL VAE compiles (built once per phone and cached) are not measured with a RAM share.
        if (!enabled || !isSdxl || !component.startsWith("unet") || disabled) return HeapPlan(0, 0)
        val anonymous = (totalMemBytes - HEAP_RAM_RESERVE_BYTES) / (1L shl 20)
        if (anonymous < MIN_ANONYMOUS_MIB) return HeapPlan(0, 0)
        return HeapPlan(anonymous, anonymous * SLAB_SHARE_PERCENT / 100)
    }

    /** Off until a compile with a RAM share finishes and its output matches (notes/2026-12-01-heap-writes.md). */
    internal const val HEAP_RAM_SHARE = false
    private const val HEAP_RAM_RESERVE_BYTES = 5_120L shl 20
    private const val SLAB_SHARE_PERCENT = 67L
    private const val MIN_ANONYMOUS_MIB = 512L

    /** Present while a compile with a RAM share runs; still there at the next start = it died with the app. */
    private fun heapAttemptMarker(context: Context) = File(context.filesDir, "compiler-heap-ram-attempt")
    /** Present once such a compile died: every later compile keeps the whole heap on files. */
    private fun heapRamDisabledMarker(context: Context) = File(context.filesDir, "compiler-heap-ram-disabled")

    /** A compile failure that a retry with the whole heap on files may avoid: killed, or out of memory. */
    internal fun memoryFailure(message: String, log: String): Boolean =
        "(rc 137)" in message ||
            ("(rc 134)" in message && ("bad_alloc" in log || "allocation failed" in log))

    /**
     * What the marker files mean for the next compile. [disabled]: the RAM share stays off.
     * [recordDeath]: the last compile with a share died with the app, so the disabled marker is
     * written and the attempt marker removed.
     */
    internal data class HeapMarkers(val disabled: Boolean, val recordDeath: Boolean)

    /** [testMode] (`BuildConfig.HEAP_RAM_TEST`) ignores both markers: an earlier failed test must not end the next one. */
    internal fun heapMarkers(testMode: Boolean, attemptLeft: Boolean, disabledBefore: Boolean): HeapMarkers =
        if (testMode) HeapMarkers(disabled = false, recordDeath = false)
        else HeapMarkers(disabled = disabledBefore || attemptLeft, recordDeath = attemptLeft)

    /**
     * The [heapPlan] that [stageCompile] uses: the RAM share is on with [HEAP_RAM_SHARE] or in
     * [testMode], unless [markers] keep it off.
     */
    internal fun compileHeapPlan(
        testMode: Boolean, totalMemBytes: Long, isSdxl: Boolean, component: String, markers: HeapMarkers,
    ): HeapPlan = heapPlan(totalMemBytes, isSdxl, component, markers.disabled, enabled = HEAP_RAM_SHARE || testMode)

    /**
     * Whether a failed compile runs once more with the whole heap on files. Never in [testMode]: the
     * failure is what the test is for, and the retry would write another 0.3 TB to flash.
     */
    internal fun retryOnFiles(testMode: Boolean, plan: HeapPlan?, message: String, log: String): Boolean =
        !testMode && plan != null && plan.anonymousMib > 0 && memoryFailure(message, log)

    suspend fun stageCompile(
        context: Context,
        pack: File,
        work: File,
        model: CheckpointInfo.Model,
        report: ConversionReport,
        component: String = "unet",
        tplDrop: String = "",
        target: OldChip.Target? = null,
        /** A variant lib inside `template/` ([variantLib]); the template's own by default. */
        modelLib: String = "libqnn_model.so",
        /** The older-chip path frees the pack after recording; an extra size still needs it. */
        keepPack: Boolean = false,
        onLine: (String) -> Unit = {},
    ): File {
        if (target != null) {
            return stageCompileForTarget(context, pack, work, report, component, tplDrop, target, modelLib, keepPack, onLine)
        }
        // ⚠⚠ THE DSP AND THE CPU NEED THE LIBRARIES IN DIFFERENT PLACES.
        //
        // Measured the hard way, one location at a time:
        //   /data/app/.../lib/arm64  exec YES, dlopen YES, DSP **NO**
        //   filesDir                 exec no,  dlopen yes, DSP **YES**
        //   cacheDir                 DSP no
        //   /sdcard/Android/data     noexec, and DSP no (FUSE)
        //
        // So: the executables run from nativeLibraryDir (the only exec-able
        // place), the CPU-side libraries load from there too, and the hexagon
        // skels are COPIED into filesDir because that is the only directory the
        // DSP will read. Getting this wrong gives "Failed to load skel,
        // error: 4000" then "Device Creation failure", which reads like a
        // broken device rather than a path problem.
        val libs = File(context.applicationInfo.nativeLibraryDir)
        val dspLibs = stageDspLibs(context, libs)
        val tpl = File(work, "template")
        val exe = File(libs, "libqnncontextgen.so")
        val outDir = File(work, "out").apply { mkdirs() }

        // ⚠ absolute on-device path, see the class comment
        val socConfig = File(tpl, "htp_config_${socTier()}.json")
        val picked = if (socConfig.isFile) socConfig else File(tpl, "htp_config.json")
        // Every template config asks 8 MB of VTCM; an SM8635 has 4 MB and refuses an 8 MB context
        // ("vtcm size 8388608 unsupported", OldChip.ownVtcmMb). Rewritten before each compile, which
        // is safe because compiles run one after another.
        val cfg = OldChip.ownVtcmMb(Build.SOC_MODEL)?.let { mb ->
            File(work, "htp_config_own.json").apply { writeText(OldChip.withVtcm(picked.readText(), mb)) }
        } ?: picked
        report.record("QNN graph configuration (${cfg.name}): ${cfg.readText()}")
        val backend = File(work, "htp_backend.json")
        backend.writeText(
            """{"backend_extensions":{"shared_library_path":""" +
                """"${File(libs, "libQnnHtpNetRunExtensions.so").absolutePath}",""" +
                """"config_file_path":"${cfg.absolutePath}"}}"""
        )

        val heap = model.isSdxl || (component.startsWith("unet") && isLowRam(context))
        val testMode = BuildConfig.HEAP_RAM_TEST
        val attempt = heapAttemptMarker(context)
        val disabled = heapRamDisabledMarker(context)
        val markers = heapMarkers(testMode, attempt.exists(), disabled.exists())
        if (markers.recordDeath) {
            disabled.writeText("a compile with part of the heap in RAM did not finish\n")
            attempt.delete()
        }
        var plan = if (heap) {
            compileHeapPlan(testMode, totalMem(context), model.isSdxl, component, markers)
        } else null
        if (plan != null) {
            report.record("Compiler heap plan for $component: $plan (RAM share disabled=${markers.disabled})" +
                if (testMode) "; HEAP_RAM_TEST build: markers ignored, no retry on files" else "")
        }
        if (heap) {
            val need = heapStorageNeed(model.isSdxl, component)
            if (work.usableSpace < need) {
                throw Failure(
                    "Compiling the $component needs about ${need / 1_000_000_000} GB of free storage for " +
                        "the compiler's temporary files; ${work.usableSpace / 1_000_000_000} GB is free. " +
                        "Free some space and convert again.",
                )
            }
        }
        try {
            try {
                if (!testMode && plan != null && plan.anonymousMib > 0) attempt.writeText(component)
                compileOnce(exe, tpl, modelLib, libs, outDir, component, backend, plan, work, dspLibs, pack, tplDrop,
                    report, onLine)
            } catch (e: Failure) {
                if (!retryOnFiles(testMode, plan, e.message.orEmpty(), e.log)) {
                    if (testMode && plan != null && plan.anonymousMib > 0) {
                        report.record("HEAP_RAM_TEST: compile with $plan failed (${e.message}); not retried")
                    }
                    throw e
                }
                // Killed or out of memory with part of the heap in RAM: once more with all of it on
                // files (the measured, slower path), and the same for every later compile.
                report.record("Compile with $plan failed (${e.message}); retrying with the whole heap on files")
                onLine("Retrying the compile with the compiler's memory on storage")
                disabled.writeText("${e.message}\n")
                plan = HeapPlan(0, 0)
                compileOnce(exe, tpl, modelLib, libs, outDir, component, backend, plan, work, dspLibs, pack, tplDrop,
                    report, onLine)
            } finally {
                if (!testMode) attempt.delete()
            }
        } catch (e: Failure) {
            // ⚠ SM8735 (8s Gen 4) is v73 without fp16 execution, and the FP16 VAE graphs
            // fail there: the device rejects their float32 -> float16 conversion node while
            // composing the graph (September 2026 reports). SD1.5 now takes the integer VAE on
            // such a phone ([OldChip.integerVae]), and SDXL is refused before any download or build on a
            // known one ([OldChip.phoneTakesSdxl]; its VAE graphs are FP16 too, SdxlVae). So this is
            // reached only by a fp16-less SoC that [OldChip.hasFp16] does not list.
            if ("FLOAT_16" in e.log && "VALIDATION_ERROR" in e.log) {
                val family = if (model.isSdxl) "SDXL" else "SD1.5"
                throw Failure(
                    "This phone's NPU (${Build.SOC_MODEL}) cannot run fp16 operations, which the " +
                        "$family $component graph needs. $family conversion is not supported on this chip yet.",
                    e.log,
                )
            }
            deviceCreationFailure(e.log, Build.SOC_MODEL, e.message.orEmpty())?.let { throw Failure(it, e.log) }
            throw e
        }
        val output = File(outDir, "$component.bin")
        if (!output.isFile || output.length() == 0L) throw Failure("the generator produced no $component.bin")
        return output
    }

    /** One generator run for [stageCompile]; [plan] null = no compiler heap (the ordinary allocator). */
    private suspend fun compileOnce(
        exe: File, tpl: File, modelLib: String, libs: File, outDir: File, component: String, backend: File,
        plan: HeapPlan?, work: File, dspLibs: File, pack: File, tplDrop: String,
        report: ConversionReport, onLine: (String) -> Unit,
    ) {
        run(
            listOf(
                exe.absolutePath,
                "--model", File(tpl, modelLib).absolutePath,
                "--backend", File(libs, "libQnnHtp.so").absolutePath,
                "--output_dir", outDir.absolutePath,
                "--binary_file", component,
                "--config_file", backend.absolutePath,
                "--log_level", "info",
            ),
            buildMap {
                // `unet_<variant>` too: the extra sizes peak higher than the main UNet (S25 Ultra,
                // 2026-12-01: 512x768 6.83 GiB, 768x512 6.20 GiB against 4.90 GiB at 512x512).
                if (plan != null) {
                    put("LD_PRELOAD", File(libs, "libcompiler_heap.so").absolutePath)
                    put("QNN_COMPILER_HEAP_DIR", work.absolutePath)
                    if (plan.anonymousMib > 0) {
                        put("QNN_COMPILER_HEAP_ANON_MIB", plan.anonymousMib.toString())
                        put("QNN_COMPILER_HEAP_SLAB_ANON_MIB", plan.slabMib.toString())
                    }
                }
                // ⚠⚠ /vendor/lib64 is NOT optional. libQnnHtpV<arch>Stub.so links
                // against the vendor FastRPC client libcdsprpc.so, which is not
                // in an app's default linker namespace -- dlopen fails, the
                // transport never comes up, and QNN reports the useless
                // "Device Creation failure". As shell it resolves, which is why
                // every /data/local/tmp run worked. The project's own
                // run_base.sh has had these paths all along.
                put("LD_LIBRARY_PATH", "${libs.absolutePath}:/system/lib64:/vendor/lib64:/vendor/lib64/egl")
                // ⚠ The app's own directory is deliberately NOT here. The DSP
                // reads this path from its own side and cannot open app-private
                // storage, so naming it produced "Device Creation failure" --
                // the /data/local/tmp runs worked only because that directory is
                // world-readable. The shipping inference server sets this
                // variable not at all; the vendor paths are what the DSP needs.
                // The DSP reads this path itself, so it names filesDir -- NOT
                // nativeLibraryDir, which it cannot open.
                put("ADSP_LIBRARY_PATH",
                    "${dspLibs.absolutePath};/vendor/dsp/cdsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp;/dsp")
                put("QNN_TPL_PACK", pack.absolutePath)
                // Swap v3: the features left out of this graph. The feature-gated lib skips
                // their ops at compose time, so they cost nothing per render.
                if (tplDrop.isNotEmpty()) put("QNN_TPL_DROP", tplDrop)
            },
            work, report, onLine,
        )
    }

    /**
     * A readable failure for the generator's "Device Creation failure", or null when [log] does not
     * contain it. QNN could not open the phone's HTP at all: an NPU older than this app supports
     * (an SM8350 / Snapdragon 888 failed this way, field report 2026-11-30), or the vendor DSP
     * libraries missing or unreadable for apps (docs/ANDROID.md lists four such causes). [raw] is
     * the original failure (`libqnncontextgen.so failed (rc 11)`), kept at the end; the caller keeps
     * the tool log beside it.
     */
    internal fun deviceCreationFailure(log: String, socModel: String, raw: String): String? {
        if ("Device Creation failure" !in log) return null
        val old = OldChip.unsupportedChip(socModel)
        val chip = old?.label ?: socModel.ifBlank { "unknown chip" }
        val cause = if (old != null) {
            "this chip's NPU is older than conversion supports (a Snapdragon 8 Gen 1 or newer NPU is needed)."
        } else {
            "likely an NPU this app does not support (conversion needs a Snapdragon 8 Gen 1 or newer NPU), " +
                "or vendor DSP libraries that are missing on this phone or not readable by apps."
        }
        return "The compiler could not open this phone's NPU ($chip): $cause " +
            "Tool output: \"Device Creation failure\"" + (if (raw.isNotBlank()) "; $raw." else ".")
    }

    /**
     * Stage 2 for an OLDER chip ([OldChip]): record the template lib with the pack, then compile
     * the recording with QAIRT's x86 generator under box64 for [target]'s arch, SoC model and
     * VTCM. Same graph options (O, finalize settings) as the template's own `htp_config.json`.
     * No DSP is involved, and the storage-backed allocator does not apply (it is a bionic preload).
     */
    private suspend fun stageCompileForTarget(
        context: Context,
        pack: File,
        work: File,
        report: ConversionReport,
        component: String,
        tplDrop: String,
        target: OldChip.Target,
        modelLib: String,
        keepPack: Boolean,
        onLine: (String) -> Unit,
    ): File {
        val libs = File(context.applicationInfo.nativeLibraryDir)
        val bundle = OldChip.dir(context)
        if (!OldChip.isReady(context)) throw Failure("the older-chip tools are not installed")
        // Repairs a bundle unpacked without execute bits (OldChip.EXECUTABLES).
        if (!OldChip.markExecutable(bundle)) throw Failure("could not mark the older-chip tools executable")
        val tpl = File(work, "template")
        val outDir = File(work, "out").apply { mkdirs() }
        val cfg = File(work, "htp_config_${target.id}.json")
        cfg.writeText(OldChip.targetConfig(File(tpl, "htp_config.json").readText(), target))
        report.record("QNN graph configuration for ${target.id} (${cfg.name}): ${cfg.readText()}")
        val backend = File(work, "htp_backend_${target.id}.json")
        backend.writeText(
            """{"backend_extensions":{"shared_library_path":""" +
                """"${File(bundle, "xlib/libQnnHtpNetRunExtensions.so").absolutePath}",""" +
                """"config_file_path":"${cfg.absolutePath}"}}"""
        )
        val recording = File(work, "$component.qgr")
        try {
            run(
                OldChip.recordCommand(libs, File(tpl, modelLib), recording),
                buildMap {
                    // The template lib's own dependencies resolve as under the ARM generator.
                    put("LD_LIBRARY_PATH", "${libs.absolutePath}:/system/lib64")
                    put("QNN_TPL_PACK", pack.absolutePath)
                    if (tplDrop.isNotEmpty()) put("QNN_TPL_DROP", tplDrop)
                },
                work, report, onLine,
            )
            if (!recording.isFile || recording.length() == 0L) throw Failure("the recorder produced no $component.qgr")
            // The recording holds the weights now; free the pack's storage before the compile
            // (unless an extra render size still has to be built from it).
            if (!keepPack) pack.delete()
            run(
                OldChip.generatorCommand(
                    libs, bundle,
                    listOf(
                        "--model", File(bundle, "xlib/libgraphrec_replay_x86.so").absolutePath,
                        "--backend", File(bundle, "xlib/libQnnHtp.so").absolutePath,
                        "--output_dir", outDir.absolutePath,
                        "--binary_file", component,
                        "--config_file", backend.absolutePath,
                        "--log_level", "info",
                    ),
                ),
                OldChip.generatorEnv(bundle, work, recording),
                work, report, onLine,
            )
        } catch (e: Failure) {
            // ⚠ The x86 compiler knows each SoC's FP16 support: for one without it (SM8635 = 68,
            // SM8735) the FP16 VAE graphs fail validation at their float32 -> float16 Convert node.
            if ("FLOAT_16" in e.log && "validate" in e.log) {
                throw Failure(
                    "QAIRT's compiler reports no fp16 support for ${target.id} (SoC model ${target.socModel}), " +
                        "which the $component graph needs; this target cannot take this model.",
                    e.log,
                )
            }
            throw e
        } finally {
            recording.delete()
        }
        val output = File(outDir, "$component.bin")
        if (!output.isFile || output.length() == 0L) throw Failure("the generator produced no $component.bin")
        return output
    }

    /**
     * `--lora <path>:<strength>` per adapter, in order, for both `tplconv` (UNet modules) and
     * `componentconv` (text-encoder modules). Each tool merges its own half of the same files.
     */
    internal fun loraArgs(loras: List<Pair<File, Float>>): List<String> =
        loras.flatMap { (f, s) -> listOf("--lora", "${f.absolutePath}:$s") }

    /**
     * Reconstructs the model family's text encoder(s) with row-sized weight buffers. Kohya
     * text-encoder LoRA modules (`lora_te_`, `lora_te1_`, `lora_te2_`) in [loras] are merged
     * into the checkpoint's CLIP weights first, in checkpoint space (docs/LIMITS.md, LoRA behavior).
     */
    suspend fun stageClip(
        context: Context,
        ckpt: File,
        work: File,
        output: File,
        model: CheckpointInfo.Model,
        report: ConversionReport,
        clipDirectory: String = model.componentDirectory,
        loras: List<Pair<File, Float>> = emptyList(),
        onLine: (String) -> Unit,
    ) {
        val assets = File(work, "clip").apply { mkdirs() }
        output.mkdirs()
        report.record("CLIP recipe: $clipDirectory/clip_recipe.bin")
        context.assets.open("$clipDirectory/clip_recipe.bin").use { input ->
            File(assets, "clip_recipe.bin").outputStream().use { input.copyTo(it) }
        }
        run(
            listOf(
                File(context.applicationInfo.nativeLibraryDir, "libcomponentconv.so").absolutePath,
                assets.absolutePath, ckpt.absolutePath, output.absolutePath,
            ) + loraArgs(loras),
            emptyMap(), work, report, onLine,
        )
        context.assets.open("${model.componentDirectory}/tokenizer.json").use { input ->
            File(output, "tokenizer.json").outputStream().use { input.copyTo(it) }
        }
        assets.deleteRecursively()
    }

    /**
     * How an export lands in `Download/npuforge` (the tester request of 2026-09-27/28: "an option
     * to not zip"). Both hold the same files and markers.
     *
     * - [ZIP], the default: `<name>.zip`, stored without compression. What Nightmare Mobile's and
     *   Local Dream's import buttons take (both pick ONE file; neither picks a folder).
     * - [FOLDER]: `<name>/` holding the files themselves. Nightmare reads such a folder once it is
     *   moved into its models folder (`Download/Nightmare/models/`, its Settings, Models folder:
     *   `CustomModels.scan` classifies it by `clip_v2.mnn` / the `SDXL` marker, as a zip import
     *   would after unpacking). A move within Downloads costs no space, where importing a zip
     *   needs room for the zip AND its unpacked copy. ⚠ Local Dream lists a folder in its models
     *   directory only with a marker: `SDXL` (written here) or `npucustom`, which an SD1.5 export
     *   does not carry (its zip import writes it), so SD1.5 folders are for Nightmare.
     */
    enum class ExportFormat(val id: String) {
        ZIP("zip"),
        FOLDER("folder");

        companion object {
            /** The intent extra and saved UI state; anything else is the default, [ZIP]. */
            fun fromId(id: String?): ExportFormat = entries.firstOrNull { it.id == id } ?: ZIP
        }
    }

    /**
     * The first of `name`, `name_2`, `name_3`... that [taken] says is free: a folder export never
     * writes into an existing folder, where MediaStore would rename every clashing file
     * (`unet (1).bin`) and the importer would not find them.
     */
    internal fun freeFolderName(name: String, taken: (String) -> Boolean): String =
        generateSequence(1) { it + 1 }.map { if (it == 1) name else "${name}_$it" }.first { !taken(it) }

    /** One export destination: a zip's entries or a folder's files, written one at a time. */
    internal interface ExportSink {
        /** Writes the entry [name] through [write]. ⚠ [write] must not close the stream it gets. */
        suspend fun entry(name: String, write: suspend (OutputStream) -> Unit)
    }

    /**
     * The export's content, the same for every [ExportFormat]: [markers] (small text entries) first,
     * then [files], each source deleted as soon as the export holds it. That keeps peak storage near
     * one copy of the model instead of two; a failure after a delete loses the conversion, which
     * the work-directory cleanup would have discarded anyway.
     */
    internal suspend fun writeExport(
        sink: ExportSink,
        markers: Map<String, String>,
        files: List<Pair<File, String>>,
        onFile: (String) -> Unit,
    ) {
        for ((entryName, text) in markers) {
            sink.entry(entryName) { it.write(text.toByteArray(Charsets.UTF_8)) }
        }
        for ((src, entryName) in files) {
            onFile(entryName)
            sink.entry(entryName) { out ->
                src.inputStream().use { input ->
                    val buffer = ByteArray(1 shl 20)
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        val count = input.read(buffer)
                        if (count < 0) break
                        out.write(buffer, 0, count)
                    }
                }
            }
            src.delete()
        }
    }

    private class ZipSink(private val zip: ZipOutputStream) : ExportSink {
        override suspend fun entry(name: String, write: suspend (OutputStream) -> Unit) {
            zip.putNextEntry(ZipEntry(name))
            write(zip)
            zip.closeEntry()
        }
    }

    /**
     * Files in `Download/npuforge/<folder>/`, through MediaStore as the zip is (no storage
     * permission). Each stays pending (hidden, and removed by the system if the app dies) until
     * [publish]; [discard] deletes them after a failure.
     */
    private class FolderSink(private val context: Context, private val relativePath: String) : ExportSink {
        private val written = mutableListOf<Uri>()

        override suspend fun entry(name: String, write: suspend (OutputStream) -> Unit) {
            val values = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, name)
                // ⚠ octet-stream for every file: MediaStore keeps the given name with it, where a
                // specific type can get an extension appended. Markers have none (`SDXL`, `V_PRED`).
                put(MediaStore.Downloads.MIME_TYPE, "application/octet-stream")
                put(MediaStore.Downloads.RELATIVE_PATH, relativePath)
                put(MediaStore.Downloads.IS_PENDING, 1)
            }
            val uri = context.contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                ?: throw Failure("could not create $name in $relativePath")
            written += uri
            val actual = context.contentResolver.query(
                uri, arrayOf(MediaStore.Downloads.DISPLAY_NAME), null, null, null,
            )?.use { if (it.moveToFirst()) it.getString(0) else null }
            if (actual != name) throw Failure("$relativePath already holds a file named $name; choose another name")
            context.contentResolver.openOutputStream(uri)?.use { raw ->
                val out = raw.buffered(1 shl 20)
                write(out)
                out.flush()
            } ?: throw Failure("could not open $name for writing")
        }

        fun publish() {
            val done = ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) }
            for (uri in written) context.contentResolver.update(uri, done, null, null)
        }

        fun discard() {
            for (uri in written) runCatching { context.contentResolver.delete(uri, null, null) }
        }
    }

    /**
     * The marker entries of an export: family markers, the manifest ([manifestJson]), `V_PRED`, and
     * `config.json` when a baked speed LoRA calls for its own sampler, steps and CFG
     * ([SpeedLora.exportRecipe]). Nightmare reads `config.json` at import and scan
     * (`CustomModels.Config.read`: `default_scheduler`, `default_steps`, `default_cfg`, Local
     * Dream's keys); without one it opens an export at DPM++ 2M, 20 steps, CFG 7.5.
     */
    private fun exportMarkers(
        context: Context,
        model: CheckpointInfo.Model,
        swapFeatures: Collection<String>?,
        predictionType: CheckpointInfo.PredictionType,
        target: OldChip.Target?,
        sizes: List<String>,
        longPromptPatch: String?,
        bakedLoras: List<SpeedLora.Baked>,
    ): Map<String, String> {
        // Family markers read by the importing app. `INPAINT` is not an
        // upstream Local Dream name: it tells Nightmare Mobile to launch
        // the 9-channel inpaint pipeline for this SD1.5 folder.
        // `lora_targets.json` is both the Swap marker and the data a
        // LoRA packer needs: the order of the UNet's 160 LoRA inputs.
        val familyMarkers = when (model) {
            CheckpointInfo.Model.SDXL -> mapOf("SDXL" to "", "qnn_context.txt" to "231_masked_v1")
            // SDXL Swap v2 reads a 462-token prompt (6 chunks) whatever is kept, so every
            // export carries `qnn_context.txt` = `462_masked_v1`, the Swap marker
            // (`lora_targets.json`, which also identifies a Swap folder) and the features
            // marker naming `sdxl_swap_v2`: only an importer with SDXL Swap v2 support
            // renders it. IP / conv target lists come with their features.
            CheckpointInfo.Model.SDXL_SWAP -> {
                val (tplName, tokens) = sdxlSwapTemplate(context)
                val kept = swapFeatures.orEmpty()
                mapOf("SDXL" to "", "qnn_context.txt" to "${tokens}_masked_v1") +
                    (listOf(SWAP_MARKER) + (if ("ip" in kept) listOf(IP_MARKER) else emptyList()) +
                        (if ("conv" in kept) listOf("conv_targets.json") else emptyList()))
                        .associateWith { m ->
                            context.assets.open("${model.templateDirectory}/$m")
                                .use { it.readBytes().toString(Charsets.UTF_8) }
                        } + mapOf(SWAP_FEATURES_MARKER to swapFeaturesJson(kept, tplName))
            }
            CheckpointInfo.Model.SD15_INPAINT -> mapOf("INPAINT" to "")
            // `ip_targets.json` (Swap v2): the template takes IP-Adapter K/V
            // inputs; Nightmare offers a reference picture only when it is here.
            // Swap v3: `swap_features.json` names what this UNet kept, and a
            // dropped IP-Adapter drops its marker too. `lora_targets.json` stays
            // either way -- it is what identifies a Swap model.
            CheckpointInfo.Model.SD15_SWAP -> (listOf(SWAP_MARKER) +
                (if (swapFeatures == null || "ip" in swapFeatures) listOf(IP_MARKER) else emptyList())
                ).mapNotNull { m ->
                runCatching {
                    context.assets.open("${model.templateDirectory}/$m")
                        .use { it.readBytes().toString(Charsets.UTF_8) }
                }.getOrNull()?.let { m to it }
            }.toMap().also { require(SWAP_MARKER in it) { "template_swap has no $SWAP_MARKER" } } +
                (swapFeatures?.let { mapOf(SWAP_FEATURES_MARKER to swapFeaturesJson(it)) } ?: emptyMap())
            CheckpointInfo.Model.SD15 -> emptyMap()
        }
        // ⭐ The manifest for EVERY export ([manifestJson]); a Swap export's v1 list is
        // replaced by it. ⚠ An SD1.5 Swap export from a template that cannot drop features
        // (v2, `swapFeatures` null) keeps writing none, as before: it would have to guess.
        val manifest = if (model == CheckpointInfo.Model.SD15_SWAP && swapFeatures == null) {
            emptyMap()
        } else {
            val swapTemplate = when (model) {
                CheckpointInfo.Model.SDXL_SWAP -> sdxlSwapTemplate(context)
                CheckpointInfo.Model.SD15_SWAP -> "swap_v3" to 77
                CheckpointInfo.Model.SDXL -> model.templateDirectory to 231
                else -> model.templateDirectory to 77
            }
            val producer = "npuforge " + runCatching {
                context.packageManager.getPackageInfo(context.packageName, 0).versionName
            }.getOrNull().orEmpty()
            mapOf(
                SWAP_FEATURES_MARKER to manifestJson(
                    model, swapFeatures.orEmpty(), swapTemplate.first, swapTemplate.second,
                    predictionType, producer, Build.SOC_MODEL, target, sizes, longPromptPatch, bakedLoras,
                ),
            )
        }
        val config = SpeedLora.exportRecipe(bakedLoras)?.let { mapOf(SPEED_CONFIG to SpeedLora.configJson(it)) }
        return familyMarkers + manifest + predictionMarkers(predictionType) + config.orEmpty()
    }

    /** Packages the selected component directory without substituting weights. */
    suspend fun assemble(
        context: Context,
        unet: File,
        name: String,
        model: CheckpointInfo.Model,
        components: File,
        swapFeatures: Collection<String>? = null,
        predictionType: CheckpointInfo.PredictionType = CheckpointInfo.PredictionType.EPSILON,
        target: OldChip.Target? = null,
        /** `<W>x<H>.patch` resolution patches and the long-prompt patch, entry name last. */
        extraFiles: List<Pair<File, String>> = emptyList(),
        format: ExportFormat = ExportFormat.ZIP,
        /** The LoRAs merged into the weights, for the manifest and a speed LoRA's `config.json`. */
        bakedLoras: List<SpeedLora.Baked> = emptyList(),
        onFile: (String) -> Unit,
    ): String {
        // One zip by default, not seven loose files: it is what a generator's
        // import expects, and seven 150-900 MB files strewn through Downloads is
        // nobody's idea of a result. Entry names are flat basenames because
        // that is what importers key on; a folder export uses the same names.
        val files = listOf(unet to "unet.bin") +
            model.components.map { File(components, it) to it } + extraFiles
        val (sizes, longPromptPatch) = variantEntries(extraFiles.map { it.second })
        for ((file, entryName) in files) {
            if (!file.isFile || file.length() == 0L) {
                throw Failure("missing converted component: $entryName")
            }
        }
        val markers = exportMarkers(context, model, swapFeatures, predictionType, target, sizes, longPromptPatch, bakedLoras)
        return when (format) {
            ExportFormat.ZIP -> assembleZip(context, name, markers, files, onFile)
            ExportFormat.FOLDER -> assembleFolder(context, name, markers, files, onFile)
        }
    }

    private suspend fun assembleZip(
        context: Context,
        name: String,
        markers: Map<String, String>,
        files: List<Pair<File, String>>,
        onFile: (String) -> Unit,
    ): String {
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, "$name.zip")
            put(MediaStore.Downloads.MIME_TYPE, "application/zip")
            put(MediaStore.Downloads.RELATIVE_PATH, "${Environment.DIRECTORY_DOWNLOADS}/$OUTPUT_SUBDIR")
            put(MediaStore.Downloads.IS_PENDING, 1)
        }
        // MediaStore assigns a distinct name on collisions, preserving existing exports.
        val uri = context.contentResolver
            .insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
            ?: throw Failure("could not create $name.zip in Downloads")

        return try {
            val displayName = context.contentResolver.query(
                uri, arrayOf(MediaStore.Downloads.DISPLAY_NAME), null, null, null,
            )!!.use { cursor ->
                cursor.moveToFirst()
                cursor.getString(0)
            }
            context.contentResolver.openOutputStream(uri)?.use { raw ->
                ZipOutputStream(raw.buffered(1 shl 20)).use { zip ->
                    // ⚠ No compression on purpose. These are quantized weights and
                    // context binaries -- deflate saves almost nothing and would
                    // add a minute of CPU to a 1.27 GB archive on a phone.
                    zip.setLevel(Deflater.NO_COMPRESSION)
                    writeExport(ZipSink(zip), markers, files, onFile)
                }
            } ?: throw Failure("could not open $name.zip for writing")
            currentCoroutineContext().ensureActive()
            context.contentResolver.update(
                uri, ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) }, null, null,
            )
            "Download/$OUTPUT_SUBDIR/$displayName"
        } catch (e: Exception) {
            context.contentResolver.delete(uri, null, null)
            throw e
        }
    }

    /** [ExportFormat.FOLDER]: the same entries as files in `Download/npuforge/<name>/`. */
    private suspend fun assembleFolder(
        context: Context,
        name: String,
        markers: Map<String, String>,
        files: List<Pair<File, String>>,
        onFile: (String) -> Unit,
    ): String {
        val parent = File(
            Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), OUTPUT_SUBDIR,
        )
        // Directories in shared storage are visible to every app, even where their files are not.
        val folder = freeFolderName(name) { File(parent, it).exists() }
        val sink = FolderSink(context, "${Environment.DIRECTORY_DOWNLOADS}/$OUTPUT_SUBDIR/$folder")
        try {
            writeExport(sink, markers, files, onFile)
            currentCoroutineContext().ensureActive()
            sink.publish()
        } catch (e: Exception) {
            sink.discard()
            // Empty by now; an rmdir the platform refuses leaves only an empty folder.
            runCatching { File(parent, folder).delete() }
            throw e
        }
        return "Download/$OUTPUT_SUBDIR/$folder/"
    }
}
