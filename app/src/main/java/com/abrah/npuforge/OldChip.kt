package com.abrah.npuforge

import android.content.Context
import android.net.Uri
import android.os.Build
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import java.io.File
import java.io.IOException
import java.security.MessageDigest
import java.util.zip.ZipInputStream

/**
 * Builds for OLDER chips: a phone compiles HTP contexts for an older arch than its own, so one
 * export serves that chip and every newer one (docs/LIMITS.md, "Builds for older chips").
 *
 * Why not the phone's own compiler: every ARM build of the HTP backend takes its platform info
 * from the live DSP and compiles for the phone's arch whatever the config says (measured
 * 2026-12-01, notes/2026-12-01-older-chip-builds.md). Only QAIRT's x86_64 backend prepares
 * offline from the configured `dsp_arch` / `soc_model`. So each compile step becomes:
 *
 *  1. `libgraphrec_record.so` (jniLibs) runs the ARM template lib with the weight pack against a
 *     fake QNN interface and writes the graph, weights included, to a recording (`.qgr`);
 *  2. the x86 `qnn-context-binary-generator` compiles the recording for the target, through
 *     `libgraphrec_replay_x86.so` as its `--model`, under box64 (x86_64 emulation).
 *
 * The x86 side is the [BUNDLE] download (box64, the aarch64 glibc it runs on, the x86 generator,
 * backend and runtime libraries, the replay lib), unpacked to `filesDir/oldchip`. Android forbids
 * an app to execve a file in its data directory, but not to map one executable, so
 * `libulexec.so` (jniLibs, native/ulexec) maps the bundle's glibc loader and jumps to it; the
 * loader maps box64, whose dynarec translates the x86 code. ulexec also answers the syscalls the
 * app seccomp filter forbids with ENOSYS, and the bundle's glibc is patched for the two that
 * glibc makes with signals blocked (tools/oldchip_glibc_patch.py).
 */
object OldChip {

    /**
     * A target chip family. [socModel] is QNN's SoC model number (QnnTypes.h), [vtcmMb] the
     * graph VTCM size. "v73, 4 MB" is the Snapdragon 8s Gen 3 (SM8635), whose HTP has 4 MB VTCM:
     * the DiT engine's HTP session on a tester's SM8635 reported 4 MB (2026-12-22), and Nightmare
     * lists the chip in SOC_HAS_4MB_VTCM (1.6.387). The 2 MB that npuforge gave this chip until
     * 2026-12-24 was Nightmare 1.6.272's FLOOR_VTCM_MB, which it applied because the SM8635 was in
     * none of its VTCM tables then: an assumed floor, not a measurement. [V73_2MB] stays as the
     * smallest v73 build: a context may ask for less VTCM than the chip has, but a 2 MB tiling
     * compiles about 3.5x slower and its contexts are bigger (docs/LIMITS.md).
     *
     * [fp16]: whether QAIRT's compiler accepts FP16 operations for that SoC. For SoC model 68
     * (SM8635) the x86 compiler rejects the FP16 VAE graphs' float32 to float16 Convert node
     * ("Failed to validate op ... error 0xc26", measured 2026-12-01 with VTCM 2 and 8 alike), as
     * the phone compiler does on SM8735 (docs/LIMITS.md). An SD1.5 export for such a target uses
     * the integer VAE templates ([integerVae]); the SD1.5 UNet template and both
     * integer VAE graphs compile for SoC 68 at 2 MB VTCM (host x86 generator, 2026-12-01,
     * notes/2026-12-01-integer-vae.md); 4 MB compiles too (2026-12-24), no phone has loaded
     * it. The app has no integer SDXL VAE, so [allowsSdxl] stays false.
     */
    enum class Target(val id: String, val arch: Int, val socModel: Int, val vtcmMb: Int, val fp16: Boolean = true) {
        V75("v75", 75, 57, 8),
        V73("v73", 73, 43, 8),
        V73_4MB("v73_4mb", 73, 68, 4, fp16 = false),
        V73_2MB("v73_2mb", 73, 68, 2, fp16 = false),
        V69("v69", 69, 36, 8);

        /** Its name in the UI and the conversion config line. */
        val labelRes: Int
            get() = when (this) {
                V75 -> R.string.build_for_v75
                V73 -> R.string.build_for_v73
                V73_4MB -> R.string.build_for_v73_4mb
                V73_2MB -> R.string.build_for_v73_2mb
                V69 -> R.string.build_for_v69
            }

        companion object {
            fun fromId(id: String?): Target? = entries.firstOrNull { it.id == id }
        }
    }

    /** The HTP arch of a phone, from `Build.SOC_MODEL`; null for a chip this build does not know. */
    fun archOf(socModel: String): Int? = when (socModel) {
        "SM8450", "SM8475" -> 69
        "SM8550", "SM8635", "SM8735" -> 73
        "SM8650" -> 75
        "SM8750" -> 79
        "SM8850" -> 81
        else -> null
    }

    /**
     * The oldest HTP arch a conversion runs on: v69 (8 Gen 1), the oldest [Target] and the oldest
     * arch [archOf] knows. Every template and the integer VAE were measured only at v69 and newer
     * (docs/LIMITS.md: "Snapdragon 888 (v68) stays unsupported").
     */
    const val MIN_ARCH = 69

    /** A phone chip known to be older than [MIN_ARCH]: its `Build.SOC_MODEL`, HTP arch and name. */
    data class TooOld(val socModel: String, val arch: Int, val name: String?) {
        /** `Snapdragon 888, SM8350, NPU v68`: for the refusal message. */
        val label: String get() = listOfNotNull(name, socModel).joinToString(", ") + ", NPU v$arch"
    }

    /**
     * Snapdragon phone chips with HTP v68 or v66, by `Build.SOC_MODEL`. Source: QAIRT 2.49's
     * `docs/QAIRT-Docs/QNN/general/overview.html`, the "Snapdragon Device/Chip | SOC Model |
     * Hexagon Arch" table (SoC ids as in `QnnTypes.h`); the names are that table's. SM4450 (4 Gen 2,
     * "N/A": no HTP) is left out, as is anything the table does not list.
     *
     * ⚠ The APK still packages QAIRT's V68 HTP libraries (jniLibs, the SDK runtime set in
     * docs/BUILD.md), but they are not support: an SM8350 with them failed late at the compile with
     * "libqnncontextgen.so failed (rc 11)" and "Device Creation failure" (field report 2026-11-30;
     * the same failure on an unidentified chip, 2026-10-08). v68 also has no FP16 HTP operations.
     */
    private val TOO_OLD: Map<String, Pair<Int, String?>> = mapOf(
        "SM8350" to (68 to "Snapdragon 888"),
        "SM8350P" to (68 to "Snapdragon 888+"),
        "SM8325" to (68 to null),
        "SM7325" to (68 to "Snapdragon 778G"),
        "SM7350" to (68 to "Snapdragon 780G"),
        "SM7315" to (68 to null),
        "SM8250" to (66 to "Snapdragon 865"),
        "SM7250" to (66 to "Snapdragon 765"),
        "SM7225" to (66 to "Snapdragon 750G"),
        "SM6350" to (66 to "Snapdragon 690"),
        "SM6225" to (66 to "Snapdragon 680"),
        "SM4350" to (66 to "Snapdragon 480"),
        "SM6375" to (66 to "Snapdragon 695"),
        "SM4250" to (66 to "Snapdragon 460"),
        "SM6115" to (66 to "Snapdragon 662"),
    )

    /** The `Build.SOC_MODEL` ids [unsupportedChip] refuses (for tests). */
    internal val tooOldIds: Set<String> get() = TOO_OLD.keys

    /**
     * Whether this phone must not start a conversion: the chip when it is KNOWN to be older than
     * [MIN_ARCH], else null. A chip this build does not know at all ([archOf] null and not in
     * [TOO_OLD], e.g. a 7-series v69 or a future part) stays allowed, as before: let it try and
     * let the compiler say what happened. Checked by the UI and again by [ConvertService].
     */
    fun unsupportedChip(socModel: String): TooOld? {
        val id = socModel.trim().uppercase()
        archOf(id)?.let { if (it >= MIN_ARCH) return null }
        val (arch, name) = TOO_OLD[id] ?: return null
        return TooOld(id, arch, name)
    }

    /**
     * Targets this phone can build for: every one older than its own arch. A target without FP16
     * ([Target.fp16] false) takes SD1.5 through the integer VAE; SDXL hides it ([allowsSdxl]).
     */
    fun targetsFor(phoneArch: Int?): List<Target> =
        if (phoneArch == null) emptyList() else Target.entries.filter { it.arch < phoneArch }

    /**
     * Phones whose HTP has no FP16 (QAIRT: "The SocModel doesn't support FP16"): SM8735 (8s Gen 4,
     * SoC model 85), SM8635 (8s Gen 3, 68), SM7635 (7s Gen 3, 73), SM7675 (7+ Gen 3, 70) and
     * SM7750 (7 Gen 4, 86). Measured offline with QAIRT 2.50's x86 compiler: the first two on
     * 2026-12-01, the 7-series on 2026-12-24 with the app's FP16 SD1.5 VAE, which the same run
     * compiled for SM8550. That is the compiler's chip table: no 7-series phone has been tried.
     * Their own SD1.5 exports use the integer VAE; SDXL is refused ([phoneTakesSdxl]).
     */
    private val NO_FP16_SOCS = setOf("SM8735", "SM8635", "SM7635", "SM7675", "SM7750")

    /**
     * Whether the HTP of the phone with this `Build.SOC_MODEL` executes FP16. Normalized like
     * [unsupportedChip], so an id with spaces or in lower case still takes the integer VAE.
     */
    fun hasFp16(socModel: String): Boolean = socModel.trim().uppercase() !in NO_FP16_SOCS

    /**
     * Whether an SDXL conversion for this phone itself (no [Target]) can run on the phone with this
     * `Build.SOC_MODEL`. Its VAE ([SdxlVae]) is an FP16 graph compiled on the phone, and QAIRT
     * rejects it on a HTP without FP16 at graph compose ("QNN_DATATYPE_FLOAT_32_converted_input_
     * QNN_DATATYPE_FLOAT_16 ... MODEL_GRAPH_OP_VALIDATION_ERROR", an SM8735 in 1.0.13), after the
     * checkpoint copy, the CLIPs and the 335 MB VAE download.
     *
     * ⚠ An SDXL VAE zip imported in the Utility tab does not lift this (it did in the first version,
     * 2026-12-24): an FP16 VAE context cannot run on such a chip, and the plain SDXL UNet is refused
     * there too, for its float32 inputs and outputs. Only SDXL Swap with an integer VAE could work,
     * and the import keeps two files without reading their tensor types, so the app cannot tell an
     * integer VAE from an FP16 one. Unknown SoCs stay allowed, as in [unsupportedChip]. The 8 Gen 1
     * refusal is a separate check ([sdxlNeedsNewerChip]).
     */
    fun phoneTakesSdxl(socModel: String): Boolean = hasFp16(socModel)

    /** The oldest HTP arch SDXL converts for, on the phone itself and as a [Target] ([allowsSdxl]). */
    const val SDXL_MIN_ARCH = 73

    /**
     * Whether the phone with this `Build.SOC_MODEL` is KNOWN to be too old for SDXL: an HTP arch
     * ([archOf]) below [SDXL_MIN_ARCH], which is the 8 Gen 1 family (SM8450, SM8475: v69; the SDXL
     * graphs and VAE contexts target v75). A chip this build does not know stays allowed, as in
     * [unsupportedChip]. Normalized like it.
     *
     * ⚠ Asked by the UI when the checkpoint is picked and by [ConvertService] before the copy.
     * Until 2026-12-24 only the service refused, after it had copied the whole checkpoint (6.5 GB)
     * and after the form had offered to prepare the SDXL VAE, and in English in every language.
     */
    fun sdxlNeedsNewerChip(socModel: String): Boolean =
        (archOf(socModel.trim().uppercase()) ?: return false) < SDXL_MIN_ARCH

    /**
     * Whether an SD1.5 export uses the integer VAE templates (`components_sd15/vae_encoder_int`,
     * `vae_decoder_int`: int8 weights, uint16 activations, uint16 graph I/O) instead of the FP16
     * ones: when its contexts are for a SoC without FP16, this phone's own ([hasFp16], from
     * `Build.SOC_MODEL`) or a [Target] without it. Same checkpoint tensors, recipe format and
     * native writer as the FP16 VAE; the activation encodings are fixed in the template
     * (calibrated on four checkpoints, notes/2026-12-01-integer-vae.md). The generating app
     * reads the uint16 scale and offset from the context (Nightmare does since 1.6.033).
     */
    fun integerVae(target: Target?, socModel: String): Boolean =
        if (target != null) !target.fp16 else !hasFp16(socModel)

    /** The SD1.5 VAE template asset directory for [component] (`vae_encoder` / `vae_decoder`). */
    fun vaeTemplateDirectory(componentDirectory: String, component: String, target: Target?, socModel: String): String =
        "$componentDirectory/$component" + if (integerVae(target, socModel)) "_int" else ""

    /**
     * SDXL needs v73 or newer, as on the phone itself (8 Gen 1 is refused). ⚠ Also gated on
     * [SDXL_MEASURED]: the storage-backed allocator that keeps native SDXL compiles within phone
     * RAM does not apply under box64, and the SDXL Swap UNet for v75 there was still compiling
     * after 27 min at 6.6 GB resident plus ~2.9 GB swap on a 12 GB S25 Ultra, which then hung
     * (2026-12-01, notes/2026-12-01-oldchip-e2e.md). Keep it false unless a phone finishes one.
     */
    fun allowsSdxl(target: Target): Boolean = SDXL_MEASURED && target.arch >= SDXL_MIN_ARCH && target.fp16
    private const val SDXL_MEASURED = false

    /**
     * The pinned bundle (tools/oldchip_bundle.sh, version 1), hosted at a fixed commit of a public
     * Hugging Face repo (2026-12-01; anonymous download verified against [BUNDLE_SHA256]).
     * Importing the same file in the Utility tab still works.
     */
    const val BUNDLE_PATH =
        "AbrahamPJ/npuforge-oldchip-tools/resolve/aec34ead926ed394d830f3dcd26401d045b72fef/npuforge-oldchip-1.zip"
    const val BUNDLE_NAME = "npuforge-oldchip-1.zip"
    const val BUNDLE_SIZE = 56_065_815L
    const val BUNDLE_SHA256 = "e22fa7ebbb405336dbfcd8c720de4f0159c237f5c9c96c3c9e29e4f80132600d"
    const val BUNDLE_MB = 56

    /** Names this bundle in stamps and SDXL VAE cache keys, so a new bundle rebuilds them. */
    val bundleKey: String get() = "oldchip-1-" + BUNDLE_SHA256.take(12)

    private const val RECORDER = "libgraphrec_record.so"
    private const val LAUNCHER = "libulexec.so"

    fun dir(context: Context) = File(context.filesDir, "oldchip")
    private fun stamp(context: Context) = File(dir(context), "bundle.txt")

    /** This APK carries the jniLibs half (recorder and launcher) and the phone is not low on RAM. */
    fun supported(context: Context): Boolean {
        val libs = File(context.applicationInfo.nativeLibraryDir)
        return File(libs, RECORDER).isFile && File(libs, LAUNCHER).isFile && !Converter.isLowRam(context)
    }

    /** What the "Build for" selector offers on this phone; empty hides it. */
    fun offered(context: Context): List<Target> =
        if (supported(context)) targetsFor(archOf(Build.SOC_MODEL)) else emptyList()

    fun isReady(context: Context): Boolean =
        stamp(context).takeIf { it.isFile }?.readText()?.trim() == BUNDLE_SHA256 &&
            REQUIRED.all { File(dir(context), it).isFile }

    /**
     * Files box64 must see as executable. ⚠ ZipInputStream keeps no permission bits, so an
     * unpacked generator is mode 600 and box64 refuses it ("is not an executable file"): every
     * "Build for" failed 4 s in on the first in-app run (2026-12-01, notes/2026-12-01-oldchip-e2e.md).
     */
    private val EXECUTABLES = listOf("box64", "xbin/qnn-context-binary-generator")

    /** Sets the owner execute bit on [EXECUTABLES] under [root]; false if any could not be set. */
    internal fun markExecutable(root: File): Boolean =
        EXECUTABLES.map { File(root, it) }.all { it.isFile && (it.canExecute() || it.setExecutable(true, true)) }

    private val REQUIRED = listOf(
        "alib/ld-linux-aarch64.so.1", "box64", "xbin/qnn-context-binary-generator",
        "xlib/libQnnHtp.so", "xlib/libQnnHtpNetRunExtensions.so", "xlib/libgraphrec_replay_x86.so",
    )

    /**
     * `htp_config.json` for [target]: the template's own graph options (O, finalize settings)
     * with the device's arch and SoC model and the graph's VTCM size replaced.
     */
    fun targetConfig(template: String, target: Target): String {
        var out = swap(template, "dsp_arch", "v${target.arch}", quoted = true)
        out = swap(out, "soc_model", target.socModel.toString(), quoted = false)
        out = swap(out, "vtcm_mb", target.vtcmMb.toString(), quoted = false)
        return out
    }

    /**
     * The graph VTCM, in MB, of a phone's OWN conversion where the template configs' 8 MB is too
     * much, by `Build.SOC_MODEL`; null keeps the config as it is. SM8635 (8s Gen 3): 4 MB, see
     * [Target]. It refuses an 8 MB context ("vtcm size 8388608 unsupported", err 0x138d, field
     * log). SM8735 (8s Gen 4) has 8 MB (Nightmare's DeviceProbe, measured with --device_info).
     *
     * ⚠ The VTCM of SM7635, SM7675 and SM7750 is unknown, so they are not listed and keep the
     * templates' 8 MB, the default for every chip. If one has less, its compile or its context is
     * refused as on the SM8635: add its size here once a phone has reported it. Their HTP arch is
     * not in [archOf] either, so they are offered no older-chip targets.
     */
    private val OWN_VTCM_MB = mapOf("SM8635" to 4)

    fun ownVtcmMb(socModel: String): Int? = OWN_VTCM_MB[socModel.trim().uppercase()]

    /** [config] (an `htp_config.json`) with its graph VTCM size set to [mb]. */
    fun withVtcm(config: String, mb: Int): String = swap(config, "vtcm_mb", mb.toString(), quoted = false)

    /** Recorder command: the ARM template lib in, the recording out. */
    fun recordCommand(libDir: File, modelLib: File, recording: File): List<String> =
        listOf(File(libDir, RECORDER).absolutePath, modelLib.absolutePath, recording.absolutePath)

    /** The x86 generator under box64, started through ulexec and the bundle's glibc loader. */
    fun generatorCommand(libDir: File, bundle: File, args: List<String>): List<String> =
        listOf(
            File(libDir, LAUNCHER).absolutePath,
            File(bundle, "alib/ld-linux-aarch64.so.1").absolutePath,
            "--library-path", File(bundle, "alib").absolutePath,
            File(bundle, "box64").absolutePath,
            File(bundle, "xbin/qnn-context-binary-generator").absolutePath,
        ) + args

    /**
     * Environment for [generatorCommand]. ⚠ HOME is required: an app UID has no passwd entry, and
     * box64 0.4.3 dereferences getpwuid(getuid()) when HOME is unset (SIGSEGV at startup, found
     * in-app 2026-12-01).
     */
    fun generatorEnv(bundle: File, work: File, recording: File): Map<String, String> = mapOf(
        "HOME" to work.absolutePath,
        "BOX64_LD_LIBRARY_PATH" to File(bundle, "xlib").absolutePath,
        "BOX64_LOG" to "0",
        "BOX64_NOBANNER" to "1",
        "GRAPHREC_FILE" to recording.absolutePath,
    )

    /** Makes sure the bundle is unpacked, downloading it if needed. */
    suspend fun ensure(context: Context, onProgress: (String) -> Unit) {
        if (isReady(context)) return
        val zip = File(context.filesDir, "$BUNDLE_NAME.part")
        if (BUNDLE_PATH.isEmpty()) {
            throw Converter.Failure(
                "The older-chip tools ($BUNDLE_NAME) are not available for download yet. Import the " +
                    "file in the Utility tab, then convert again.",
            )
        }
        if (context.filesDir.usableSpace + zip.length() < BUNDLE_SIZE * 4) {
            throw Converter.Failure(
                "The older-chip tools need about ${BUNDLE_SIZE * 4 / 1_000_000} MB free; " +
                    "${context.filesDir.usableSpace / 1_000_000} MB is available.",
            )
        }
        var lastPct = -1
        try {
            HfDownload.fetch(context, BUNDLE_PATH, zip, BUNDLE_SIZE, onProgress = { done, total ->
                val pct = (done * 100 / total).toInt()
                if (pct != lastPct) {
                    lastPct = pct
                    onProgress("$pct% of $BUNDLE_MB MB")
                }
            }, onRetry = { onProgress("retrying ($it)") })
        } catch (e: IOException) {
            throw Converter.Failure(
                "Downloading the older-chip tools failed: ${e.message}. Progress is kept; retry, or " +
                    "import $BUNDLE_NAME in the Utility tab.",
            )
        }
        install(context, zip, onProgress)
    }

    /** Imports a user-supplied copy of the bundle (Utility tab); it must be the pinned file. */
    suspend fun import(context: Context, uri: Uri) {
        val zip = File(context.filesDir, "$BUNDLE_NAME.part")
        zip.delete()
        context.contentResolver.openInputStream(uri)!!.use { input ->
            zip.outputStream().use { out ->
                val buffer = ByteArray(1 shl 20)
                var total = 0L
                while (true) {
                    currentCoroutineContext().ensureActive()
                    val n = input.read(buffer)
                    if (n < 0) break
                    total += n
                    if (total > BUNDLE_SIZE) {
                        zip.delete()
                        throw Converter.Failure("This is not $BUNDLE_NAME (larger than the pinned file).")
                    }
                    out.write(buffer, 0, n)
                }
            }
        }
        install(context, zip) {}
    }

    /** Verifies [zip] against the pin, unpacks it beside the old bundle and swaps it in. */
    private suspend fun install(context: Context, zip: File, onProgress: (String) -> Unit) {
        onProgress("verifying")
        val hex = sha256(zip)
        if (zip.length() != BUNDLE_SIZE || hex != BUNDLE_SHA256) {
            zip.delete()
            throw Converter.Failure(
                "The older-chip tools failed verification (${hex.take(12)}, expected " +
                    "${BUNDLE_SHA256.take(12)}); the file was removed.",
            )
        }
        onProgress("unpacking")
        val staging = File(context.filesDir, "oldchip.new").apply { deleteRecursively(); mkdirs() }
        val root = staging.canonicalFile
        try {
            ZipInputStream(zip.inputStream().buffered(1 shl 20)).use { z ->
                while (true) {
                    currentCoroutineContext().ensureActive()
                    val entry = z.nextEntry ?: break
                    val out = File(staging, entry.name).canonicalFile
                    // A pinned file cannot hold a path escape, but check anyway.
                    if (!out.path.startsWith(root.path + File.separator)) throw Converter.Failure("bad entry ${entry.name}")
                    if (entry.isDirectory) { out.mkdirs(); continue }
                    out.parentFile?.mkdirs()
                    out.outputStream().use { z.copyTo(it, 1 shl 20) }
                }
            }
            if (!markExecutable(staging)) throw Converter.Failure("could not mark the older-chip tools executable")
            File(staging, "bundle.txt").writeText(BUNDLE_SHA256)
            val target = dir(context)
            target.deleteRecursively()
            if (!staging.renameTo(target)) throw Converter.Failure("could not install the older-chip tools")
        } finally {
            staging.deleteRecursively()
            zip.delete()
        }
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
}

/** Replaces the value of [key] in an `htp_config.json` text; it must be there. */
private fun swap(text: String, key: String, value: String, quoted: Boolean): String {
    val re = Regex("(\"$key\"\\s*:\\s*)" + if (quoted) "\"[^\"]*\"" else "[0-9.]+")
    require(re.containsMatchIn(text)) { "htp_config has no $key" }
    return re.replace(text) { it.groupValues[1] + if (quoted) "\"$value\"" else value }
}
