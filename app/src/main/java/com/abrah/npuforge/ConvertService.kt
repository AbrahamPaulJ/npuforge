package com.abrah.npuforge

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.net.Uri
import android.os.IBinder
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import android.provider.OpenableColumns
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.content.IntentCompat
import androidx.core.net.toUri
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.security.MessageDigest
import kotlin.time.Duration.Companion.minutes

/**
 * Owns one conversion and its foreground notification until native work and cleanup finish.
 */
class ConvertService : Service() {

    sealed interface State {
        data object Idle : State
        data class Running(
            val stage: String,
            val detail: String = "",
            val step: Int = 0,
            val steps: Int = 0,
            val log: List<String> = emptyList(),
            val startedAt: Long = 0,
            /** What is being converted, one line: `name · SDXL Swap · LoRA · V-pred`. */
            val config: String = "",
        ) : State
        data class Done(val dir: String, val seconds: Long, val log: String = "", val config: String = "") : State
        data class Failed(val message: String, val log: String = "") : State
    }

    companion object {
        private const val TAG = "ConvertService"
        private const val CHANNEL = "convert"
        internal const val NOTE_ID = 1
        /** The finished/failed notice: its own id, so it outlives the foreground note. */
        private const val DONE_ID = 2
        /** Default importance, unlike [CHANNEL]: a finish after an hour must actually be seen. */
        private const val CHANNEL_DONE = "convert_done"
        private const val ACTION_STOP = "com.abrah.npuforge.STOP_CONVERSION"
        const val ACTION_DOWNLOAD_VAE = "com.abrah.npuforge.DOWNLOAD_VAE"
        private val WAKE_LOCK_LEASE = 10.minutes
        private val PERCENT = Regex("""(\d{1,3})%""")
        const val EXTRA_URI = "uri"
        const val EXTRA_NAME = "name"
        const val EXTRA_LORAS = "loras"
        const val EXTRA_MODEL = "model"
        /** Plain 4-channel SD1.5 checkpoint -> inpainting model by add-difference ([InpaintDiff]). */
        const val EXTRA_INPAINT_DIFF = "inpaint_diff"
        /** A user-downloaded copy of the inpainting difference, imported instead of downloading. */
        const val EXTRA_INPAINT_DIFF_URI = "inpaint_diff_uri"
        /** SD1.5 text-encoder clip skip, 1 or 2 ([CheckpointInfo.clipDirectory]). */
        const val EXTRA_CLIP_SKIP = "clip_skip"
        /** Explicit UI/automation override; absent means use trusted checkpoint metadata. */
        const val EXTRA_PREDICTION_TYPE = "prediction_type"
        /**
         * SD1.5 Swap v3: the features to KEEP, comma-separated ([Converter.SWAP_FEATURES]);
         * absent = every feature the template supports. "inp" makes an inpainting model by
         * add-difference. A plain string so `adb shell am --es` can drive it.
         */
        const val EXTRA_SWAP_FEATURES = "swap_features"
        /**
         * Build for an older chip ([OldChip.Target.id], e.g. `v73_4mb`); absent = this phone's own
         * arch. A plain string so `adb shell am --es` can drive it.
         */
        const val EXTRA_TARGET = "htp_target"
        /**
         * Plain SD1.5 only: extra render sizes to carry as resolution patches, comma-separated
         * (`512x768,768x512`, [Converter.EXTRA_SIZES]). A plain string for `adb shell am --es`.
         */
        const val EXTRA_SIZES = "sizes"
        /** Plain SD1.5 only: also carry the masked 231-token UNet ([Converter.LONG_PROMPT_PATCH]). */
        const val EXTRA_LONG_PROMPT = "long_prompt"
        /** `zip` (default) or `folder` ([Converter.ExportFormat.id]). A plain string for `adb shell am --es`. */
        const val EXTRA_EXPORT = "export"

        private val _state = MutableStateFlow<State>(State.Idle)
        val state: StateFlow<State> = _state.asStateFlow()

        fun downloadVae(context: Context) {
            val i = Intent(context, ConvertService::class.java).setAction(ACTION_DOWNLOAD_VAE)
            context.startForegroundService(i)
        }

        fun start(
            context: Context,
            uri: Uri,
            name: String,
            loras: List<Pair<Uri, Float>> = emptyList(),
            model: CheckpointInfo.Model = CheckpointInfo.Model.SD15,
            inpaintDiff: Boolean = false,
            inpaintDiffUri: Uri? = null,
            clipSkip: Int = 2,
            swapFeatures: Collection<String>? = null,
            predictionType: CheckpointInfo.PredictionType? = null,
            target: OldChip.Target? = null,
            sizes: List<String> = emptyList(),
            longPrompt: Boolean = false,
            exportFormat: Converter.ExportFormat = Converter.ExportFormat.ZIP,
        ) {
            val i = Intent(context, ConvertService::class.java)
                .putExtra(EXTRA_URI, uri)
                .putExtra(EXTRA_NAME, name)
                .putExtra(EXTRA_MODEL, model.name)
                .putExtra(EXTRA_INPAINT_DIFF, inpaintDiff)
                .putExtra(EXTRA_INPAINT_DIFF_URI, inpaintDiffUri)
                .putExtra(EXTRA_CLIP_SKIP, clipSkip)
                // "uri|strength" strings rather than a Uri ArrayList: the same
                // path is then drivable from `adb shell am --esa`, so the
                // end-to-end LoRA flow can be tested without tapping through
                // a file picker.
                .putExtra(EXTRA_LORAS, loras.map { "${it.first}|${it.second}" }.toTypedArray())
            if (swapFeatures != null) i.putExtra(EXTRA_SWAP_FEATURES, swapFeatures.joinToString(","))
            if (predictionType != null) i.putExtra(EXTRA_PREDICTION_TYPE, predictionType.name)
            if (target != null) i.putExtra(EXTRA_TARGET, target.id)
            if (sizes.isNotEmpty()) i.putExtra(EXTRA_SIZES, sizes.joinToString(","))
            if (longPrompt) i.putExtra(EXTRA_LONG_PROMPT, true)
            if (exportFormat != Converter.ExportFormat.ZIP) i.putExtra(EXTRA_EXPORT, exportFormat.id)
            // With the onStartCommand line below: a Convert tap that showed nothing (1 December 2026,
            // v75 target) reached the service or did not.
            Log.i(TAG, "start: model=$model target=${target?.id ?: "this phone"} loras=${loras.size} " +
                "inpaintDiff=$inpaintDiff sizes=$sizes longPrompt=$longPrompt export=${exportFormat.id}")
            context.startForegroundService(i)
        }

        fun reset() {
            if (_state.value !is State.Running) _state.value = State.Idle
        }
    }

    private val job: Job = SupervisorJob()
    private val scope = CoroutineScope(Dispatchers.Main.immediate + job)
    private var conversion: Job? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        val nm = getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL, getString(R.string.channel_convert),
                NotificationManager.IMPORTANCE_LOW)
        )
        nm.createNotificationChannel(
            NotificationChannel(CHANNEL_DONE, getString(R.string.channel_convert_done),
                NotificationManager.IMPORTANCE_DEFAULT)
        )
    }

    private fun note(text: String): Notification =
        NotificationCompat.Builder(this, CHANNEL)
            .setContentTitle(
                if (convertName.isEmpty()) getString(R.string.app_name)
                else getString(R.string.converting_title, convertName)
            )
            .setContentText(text)
            // ⭐ The config under the stage when the note is expanded (the user's ask, 2026-10-06).
            .setStyle(NotificationCompat.BigTextStyle().bigText(
                if (config.isEmpty()) text else "$text\n$config"))
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setCategory(NotificationCompat.CATEGORY_SERVICE)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .setContentIntent(PendingIntent.getActivity(
                this, 0, Intent(this, MainActivity::class.java)
                    .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP),
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
            ))
            .addAction(0, getString(R.string.stop_conversion), PendingIntent.getService(
                this, 1, Intent(this, ConvertService::class.java).setAction(ACTION_STOP),
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
            ))
            .setProgress(0, 0, true)
            .build()

    private var step = 0
    private var steps = 0
    private var startedAt = 0L
    /** This conversion's name and one-line config ([State.Running.config]); empty for a VAE download. */
    private var convertName = ""
    private var config = ""
    private val logLines = ArrayDeque<String>()
    private var report: ConversionReport? = null

    private fun post(stage: String, detail: String = "") {
        job.ensureActive()
        if ((_state.value as? State.Running)?.stage != stage) {
            report?.record("stage=$stage")
            logLines.addLast(stage)
        }
        while (logLines.size > 200) logLines.removeFirst()
        _state.value = State.Running(stage, detail, step, steps, logLines.toList(), startedAt, config)
        getSystemService(NotificationManager::class.java)
            .notify(NOTE_ID, note(if (steps > 0) "$step/$steps  $stage" else stage))
    }

    /** One line of tool output; keeps the last few for the UI. */
    private fun logLine(stage: String, line: String) {
        val t = line.trim()
        if (t.isEmpty()) return
        logLines.addLast(t)
        // The generator draws progress bars; show the percentage, not the bar.
        val pct = PERCENT.findAll(t).lastOrNull()?.groupValues?.get(1)
        if (pct != null) {
            post(stage, "$pct%")
            return
        }
        post(stage, t.take(80))
    }

    private fun vaeStageName(step: SdxlVae.Step): String = getString(
        when (step) {
            SdxlVae.Step.DOWNLOAD -> R.string.stage_vae_download
            SdxlVae.Step.ENCODER_WEIGHTS -> R.string.stage_vae_encoder_weights
            SdxlVae.Step.ENCODER_COMPILE -> R.string.stage_vae_encoder_compile
            SdxlVae.Step.DECODER_WEIGHTS -> R.string.stage_vae_decoder_weights
            SdxlVae.Step.DECODER_COMPILE -> R.string.stage_vae_decoder_compile
        },
    )

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        Log.i(TAG, "onStartCommand: action=${intent?.action} hasUri=${intent?.hasExtra(EXTRA_URI) == true} " +
            "running=${conversion?.isCompleted == false}")
        if (intent?.action == ACTION_STOP) {
            conversion?.cancel()
            if (conversion == null || conversion?.isCompleted == true) {
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
            }
            return START_NOT_STICKY
        }
        if (intent?.action == ACTION_DOWNLOAD_VAE) {
            // A running conversion owns the service (and builds the VAE itself if it needs one).
            if (conversion?.isCompleted == false) {
                Log.i(TAG, "Ignoring VAE build; a job is already running")
                return START_NOT_STICKY
            }
            // ⚠ Not a conversion: no name or config left over from the previous one.
            convertName = ""
            config = ""
            val stage = getString(R.string.stage_vae_download)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
                startForeground(NOTE_ID, note(stage),
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
            } else {
                startForeground(NOTE_ID, note(stage))
            }
            startedAt = SystemClock.elapsedRealtime()
            logLines.clear()
            step = 0
            steps = SdxlVae.BUILD_STEPS
            post(stage)
            conversion = scope.launch {
                val wakeLock = getSystemService(PowerManager::class.java)
                    .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "npuforge:vae_download")
                    .apply { setReferenceCounted(false) }
                var renewal: Job? = null
                try {
                    wakeLock.acquire(WAKE_LOCK_LEASE.inWholeMilliseconds)
                    // The build includes two compiles: renew the lease like a conversion does.
                    renewal = launch {
                        while (true) {
                            delay(WAKE_LOCK_LEASE / 2)
                            wakeLock.acquire(WAKE_LOCK_LEASE.inWholeMilliseconds)
                        }
                    }
                    withContext(Dispatchers.IO) {
                        // Its own workspace: a conversion's conversion-work is never shared.
                        val work = File(noBackupFilesDir, Converter.VAE_WORK_DIR).apply { deleteRecursively(); mkdirs() }
                        try {
                            // The VAE build compiles on this phone's NPU too ([chipRefusal]).
                            chipRefusal()?.let { throw Converter.Failure(it) }
                            // Its graphs are FP16: refused on a phone without FP16 before the
                            // download (OldChip.phoneTakesSdxl).
                            if (!OldChip.phoneTakesSdxl(Build.SOC_MODEL)) {
                                throw Converter.Failure(getString(R.string.sdxl_no_fp16, Build.SOC_MODEL))
                            }
                            // And no SDXL conversion would use it on an 8 Gen 1 (OldChip.sdxlNeedsNewerChip).
                            if (OldChip.sdxlNeedsNewerChip(Build.SOC_MODEL)) {
                                throw Converter.Failure(getString(R.string.sdxl_chip_too_old, Build.SOC_MODEL))
                            }
                            val diagnostic = ConversionReport(this@ConvertService, "SDXL VAE")
                            report = diagnostic
                            SdxlVae.ensure(
                                this@ConvertService, work, diagnostic,
                                onStep = { step++; post(vaeStageName(it)) },
                                onDetail = { s, line -> logLine(vaeStageName(s), line) },
                            )
                        } finally {
                            work.deleteRecursively()
                        }
                    }
                    _state.value = State.Idle
                } catch (e: CancellationException) {
                    _state.value = State.Idle
                    throw e
                } catch (e: Exception) {
                    _state.value = State.Failed(e.message ?: e.javaClass.simpleName, logLines.joinToString("\n"))
                } finally {
                    renewal?.cancel()
                    wakeLock.release()
                    stopForeground(STOP_FOREGROUND_REMOVE)
                    stopSelf()
                }
            }
            return START_NOT_STICKY
        }
        // onStartCommand is serialized on the main thread. Keep ownership through cancellation cleanup.
        if (conversion?.isCompleted == false) {
            Log.i(TAG, "Ignoring duplicate start; conversion is already running")
            return START_NOT_STICKY
        }
        val uri = intent?.let {
            IntentCompat.getParcelableExtra(it, EXTRA_URI, Uri::class.java)
        }
        val name = intent?.getStringExtra(EXTRA_NAME).orEmpty().ifBlank { "converted" }
        val model = CheckpointInfo.Model.valueOf(
            intent?.getStringExtra(EXTRA_MODEL) ?: CheckpointInfo.Model.SD15.name
        )
        // Add-difference makes an SD15_INPAINT export from a plain SD15 checkpoint:
        // the checkpoint validates as SD15, everything downstream is SD15_INPAINT.
        // SD15_SWAP is the same shape without the difference.
        val inpaintDiff = intent?.getBooleanExtra(EXTRA_INPAINT_DIFF, false) == true &&
            model == CheckpointInfo.Model.SD15_INPAINT
        val inpaintDiffUri = intent?.let {
            IntentCompat.getParcelableExtra(it, EXTRA_INPAINT_DIFF_URI, Uri::class.java)
        }
        // Swap v3: what this UNet keeps and what its compile leaves out. A template that cannot
        // drop features (Swap v2) keeps everything it has, and gets no features marker.
        val swapModel = model == CheckpointInfo.Model.SD15_SWAP || model == CheckpointInfo.Model.SDXL_SWAP
        val swapSupported = if (swapModel) Converter.swapFeaturesSupported(this, model) else emptyList()
        val swapKept: List<String>? = if (swapSupported.isEmpty()) null else {
            val asked = intent?.getStringExtra(EXTRA_SWAP_FEATURES)?.split(',')?.map { it.trim() }?.toSet()
            swapSupported.filter { asked == null || it in asked }
        }
        // Everything the template has but this conversion does not keep -- including a feature the
        // build does not offer (SDXL Swap's inpaint), which is therefore always left out.
        val swapDrop = swapKept?.let { kept ->
            Converter.swapTemplateFeatures(this, model).filterNot { it in kept }.joinToString(",")
        }.orEmpty()
        // A Swap model with the inpaint feature is add-differenced like an SD15_INPAINT export.
        val swapInpaint = swapKept?.contains("inp") == true
        val clipSkip = if (model.isSdxl) 2
            else intent?.getIntExtra(EXTRA_CLIP_SKIP, 2)?.takeIf { it == 1 } ?: 2
        val requestedPredictionType = intent?.getStringExtra(EXTRA_PREDICTION_TYPE)?.let { value ->
            runCatching { CheckpointInfo.PredictionType.valueOf(value) }.getOrNull()
        }
        val clipDirectory = CheckpointInfo.clipDirectory(model, clipSkip)
        // Build for an older chip (OldChip): validated in the conversion, where it can fail visibly.
        val targetId = intent?.getStringExtra(EXTRA_TARGET)?.takeIf { it.isNotBlank() }
        val target = OldChip.Target.fromId(targetId)
        val templateDir = model.templateDirectory
        // Graph variants (plain SD1.5 only): anything asked for that the template lacks is dropped.
        val variants = Converter.chooseVariants(
            model,
            Converter.parseSizes(intent?.getStringExtra(EXTRA_SIZES)),
            intent?.getBooleanExtra(EXTRA_LONG_PROMPT, false) == true,
            Converter.templateVariants(this, model),
        )
        val extraSizes = variants.sizes
        val longPrompt = variants.longPrompt
        val exportFormat = Converter.ExportFormat.fromId(intent?.getStringExtra(EXTRA_EXPORT))
        val loraSpecs: List<Pair<Uri, Float>> =
            (intent?.getStringArrayExtra(EXTRA_LORAS) ?: emptyArray()).mapNotNull { spec ->
                val bar = spec.lastIndexOf('|')
                if (bar <= 0) null
                else spec.substring(0, bar).toUri() to
                    (spec.substring(bar + 1).toFloatOrNull() ?: 1f)
            }
        if (uri == null) {
            Log.w(TAG, "Not starting: the start carried no checkpoint uri")
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
            return START_NOT_STICKY
        }
        convertName = name
        fun describe(vPrediction: Boolean) = listOfNotNull(
            name,
            when (model) {
                CheckpointInfo.Model.SD15 -> "SD 1.5"
                CheckpointInfo.Model.SD15_INPAINT ->
                    if (inpaintDiff) "SD 1.5 → " + getString(R.string.mode_inpaint)
                    else "SD 1.5 " + getString(R.string.mode_inpaint)
                CheckpointInfo.Model.SD15_SWAP -> getString(R.string.mode_swap)
                CheckpointInfo.Model.SDXL -> "SDXL"
                CheckpointInfo.Model.SDXL_SWAP -> getString(R.string.mode_sdxl_swap)
            },
            swapKept?.let { kept ->
                if (kept.isEmpty()) getString(R.string.config_no_features)
                else kept.joinToString(" + ") { featureLabel(it) }
            },
            loraSpecs.size.takeIf { it > 0 }?.let { getString(R.string.config_loras_baked, it) },
            if (model.isSdxl) null else getString(R.string.config_clip_skip, clipSkip),
            if (vPrediction) "V-pred" else null,
            target?.let { getString(R.string.config_target, targetLabel(it)) },
            if (exportFormat == Converter.ExportFormat.FOLDER) getString(R.string.config_export_folder) else null,
        ).joinToString(" · ")
        config = describe(requestedPredictionType == CheckpointInfo.PredictionType.V_PREDICTION)
        getSystemService(NotificationManager::class.java).cancel(DONE_ID)
        val firstStage = getString(R.string.stage_import)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            startForeground(NOTE_ID, note(firstStage),
                ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        } else {
            startForeground(NOTE_ID, note(firstStage))
        }

        startedAt = SystemClock.elapsedRealtime()
        logLines.clear()
        step = 0
        steps = 0
        post(firstStage)
        conversion = scope.launch {
            var result: State = State.Idle
            // Active inputs, compiler backing files and outputs must survive
            // cache reclamation. This directory is cleaned explicitly below.
            val work = File(noBackupFilesDir, Converter.WORK_DIR)
            val wakeLock = getSystemService(PowerManager::class.java)
                .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "npuforge:conversion")
                .apply { setReferenceCounted(false) }
            var wakeLockRenewal: Job? = null
            try {
                wakeLock.acquire(WAKE_LOCK_LEASE.inWholeMilliseconds)
                // Renew a bounded lease while this conversion owns the work. A
                // slow download/compile must not lose its lock at a fixed deadline.
                wakeLockRenewal = launch {
                    while (true) {
                        delay(WAKE_LOCK_LEASE / 2)
                        wakeLock.acquire(WAKE_LOCK_LEASE.inWholeMilliseconds)
                    }
                }
                withContext(Dispatchers.IO) {
                    val diagnostic = ConversionReport(this@ConvertService, "$name (${model.name})")
                    report = diagnostic
                    diagnostic.record("LoRA strengths=${loraSpecs.map { it.second }}")
                    diagnostic.record("Inpaint add-difference=$inpaintDiff")
                    diagnostic.record("Clip skip=$clipSkip")
                    if (swapModel) {
                        diagnostic.record("Swap features supported=$swapSupported kept=$swapKept drop=[$swapDrop]")
                    }
                    diagnostic.record("Build for=${target?.id ?: "this phone (${Build.SOC_MODEL})"}")
                    diagnostic.record("Export as=${exportFormat.id}")
                    // Before anything is copied: a chip known to be too old fails only at the first
                    // compile, after the import and weight stages (an SM8350, 2026-11-30).
                    chipRefusal()?.let { throw Converter.Failure(it) }
                    // The same for SDXL on a phone without FP16: its VAE would fail only after the
                    // checkpoint copy, the CLIPs and the VAE download (OldChip.phoneTakesSdxl).
                    // targetId, not target: an unknown target id keeps its own message below.
                    if (model.isSdxl && targetId == null && !OldChip.phoneTakesSdxl(Build.SOC_MODEL)) {
                        throw Converter.Failure(getString(R.string.sdxl_no_fp16, Build.SOC_MODEL))
                    }
                    // And for SDXL on an 8 Gen 1: its graphs and VAE contexts target v75, the chip is
                    // v69 (OldChip.sdxlNeedsNewerChip). This stood after the copy, in English.
                    if (model.isSdxl && OldChip.sdxlNeedsNewerChip(Build.SOC_MODEL)) {
                        throw Converter.Failure(getString(R.string.sdxl_chip_too_old, Build.SOC_MODEL))
                    }
                    work.deleteRecursively()
                    work.mkdirs()
                    diagnostic.record("Conversion workspace: ${work.absolutePath}")
                    steps = (if (model.isSdxl) 6 else 10) + loraSpecs.size +
                        (if (inpaintDiff || swapInpaint) 1 else 0) +
                        (if (target != null && !OldChip.isReady(this@ConvertService)) 1 else 0) +
                        variants.count
                    diagnostic.record("Extra sizes=${extraSizes.joinToString(",").ifEmpty { "none" }} longPrompt=$longPrompt")
                    step = 0

                    step++
                    post(getString(R.string.stage_import))
                    requireRoomFor(uri, work, diagnostic)
                    val ckpt = Converter.importFile(this@ConvertService, uri, File(work, "ckpt.safetensors")) { bytes ->
                        post(getString(R.string.stage_import), "${bytes / 1_000_000} MB")
                    }

                    step++
                    post(getString(R.string.stage_validate))
                    if (targetId != null) {
                        val offered = OldChip.offered(this@ConvertService)
                        when {
                            target == null -> throw Converter.Failure("Unknown chip target \"$targetId\".")
                            target !in offered -> throw Converter.Failure(
                                "This phone (${Build.SOC_MODEL}) cannot build for ${targetLabel(target)}: it builds " +
                                    "only for chips older than its own" +
                                    (if (offered.isEmpty()) ", and this build or phone does not support it." else "."),
                            )
                            model.isSdxl && !OldChip.allowsSdxl(target) -> throw Converter.Failure(
                                "Builds of SDXL models for older chips are not available yet; " +
                                    "${targetLabel(target)} can take SD1.5 models.",
                            )
                        }
                    }
                    if (model == CheckpointInfo.Model.SD15_SWAP && loraSpecs.isNotEmpty()) {
                        // Baking is the v1 route; Swap takes its LoRAs per render. Their text-encoder
                        // half is not baked into the CLIP either: it would act on every render, with
                        // or without that LoRA chosen (docs/LIMITS.md, LoRA behavior).
                        throw Converter.Failure(
                            "SD1.5 Swap does not bake LoRAs in; choose them per render in the generating app.",
                        )
                    }
                    if (model == CheckpointInfo.Model.SDXL_SWAP && loraSpecs.isNotEmpty()) {
                        throw Converter.Failure(
                            "SDXL Swap does not bake LoRAs in; they will be chosen per render in the generating app.",
                        )
                    }
                    val checkpointReport = CheckpointInfo.validate(
                        this@ConvertService, ckpt,
                        when {
                            inpaintDiff || model == CheckpointInfo.Model.SD15_SWAP -> CheckpointInfo.Model.SD15
                            model == CheckpointInfo.Model.SDXL_SWAP -> CheckpointInfo.Model.SDXL
                            else -> model
                        },
                        clipSkip,
                    )
                    val predictionType = requestedPredictionType ?: checkpointReport.predictionType
                        ?: CheckpointInfo.PredictionType.EPSILON
                    // Named also when the file said so, not only when the user picked it.
                    config = describe(predictionType == CheckpointInfo.PredictionType.V_PREDICTION)
                    diagnostic.record(
                        "Prediction type=$predictionType " +
                            if (requestedPredictionType != null) "(explicit)"
                            else when (checkpointReport.predictionSource) {
                                CheckpointInfo.PredictionSource.METADATA -> "(checkpoint metadata)"
                                CheckpointInfo.PredictionSource.V_PRED_KEY -> "(the checkpoint's v_pred tensor)"
                                null -> "(default; the checkpoint does not say)"
                            },
                    )

                    val bakedLoras = mutableListOf<SpeedLora.Baked>()
                    val loraFiles = loraSpecs.mapIndexed { idx, (u, strength) ->
                        step++
                        post(getString(R.string.stage_lora))
                        val sha = MessageDigest.getInstance("SHA-256")
                        requireRoomFor(u, work, diagnostic)
                        val file = Converter.importFile(
                            this@ConvertService, u, File(work, "lora_$idx.safetensors"), sha,
                        ) { bytes ->
                            post(getString(R.string.stage_lora), "${bytes / 1_000_000} MB")
                        }
                        // Recorded in the manifest; a speed LoRA (DMD2, LCM, Lightning, Hyper, Turbo)
                        // also gives the export a config.json with its sampler, steps and CFG.
                        val loraName = displayName(u)
                        bakedLoras += SpeedLora.Baked(
                            loraName, strength, SpeedLora.hashPrefix(sha.digest()),
                            SpeedLora.recipeFor(listOf(loraName) + CheckpointInfo.loraNames(file)),
                        ).also { diagnostic.record("Baked LoRA: $it") }
                        file to strength
                    }

                    val componentFiles = File(work, "components").apply { mkdirs() }

                    if (target != null && !OldChip.isReady(this@ConvertService)) {
                        step++
                        post(getString(R.string.stage_oldchip_download))
                        OldChip.ensure(this@ConvertService) {
                            post(getString(R.string.stage_oldchip_download), it)
                        }
                        diagnostic.record("Older-chip tools installed: ${OldChip.bundleKey}")
                    }

                    step++
                    post(getString(R.string.stage_clip))
                    // Text-encoder LoRA modules are merged here; UNet modules at the weight stage.
                    Converter.stageClip(
                        this@ConvertService, ckpt, work, componentFiles, model, diagnostic, clipDirectory,
                        loraFiles,
                    ) {
                        logLine(getString(R.string.stage_clip), it)
                    }
                    if (model.isSdxl) {
                        // Built once on this phone for its own arch (or once per older-chip target),
                        // then reused (SdxlVae).
                        if (!SdxlVae.isReady(this@ConvertService, target)) steps += SdxlVae.BUILD_STEPS
                        SdxlVae.ensure(
                            this@ConvertService, work, diagnostic,
                            onStep = { step++; post(vaeStageName(it)) },
                            onDetail = { s, line -> logLine(vaeStageName(s), line) },
                            target = target,
                        )
                        for (name in SdxlVae.FILES) {
                            File(SdxlVae.dir(this@ConvertService, target), name)
                                .copyTo(File(componentFiles, name), overwrite = true)
                        }
                    } else {
                        // Separate compiler processes and work directories keep the two VAE
                        // packs out of memory and release temporary disk before the UNet.
                        for ((component, weightsStage, compileStage) in listOf(
                            Triple("vae_encoder", R.string.stage_vae_encoder_weights, R.string.stage_vae_encoder_compile),
                            Triple("vae_decoder", R.string.stage_vae_decoder_weights, R.string.stage_vae_decoder_compile),
                        )) {
                            val componentWork = File(work, component).apply { mkdirs() }
                            step++
                            post(getString(weightsStage))
                            // Integer VAE for a SoC without FP16 (OldChip.integerVae).
                            val vaeDirectory = OldChip.vaeTemplateDirectory(
                                model.componentDirectory, component, target, Build.SOC_MODEL,
                            )
                            diagnostic.record("SD1.5 $component template: $vaeDirectory")
                            val componentPack = Converter.stageWeights(
                                this@ConvertService, ckpt, componentWork, model, diagnostic,
                                templateDirectory = vaeDirectory,
                            ) { logLine(getString(weightsStage), it) }
                            step++
                            post(getString(compileStage))
                            val output = Converter.stageCompile(
                                this@ConvertService, componentPack, componentWork, model, diagnostic, component,
                                target = target,
                            ) { logLine(getString(compileStage), it) }
                            if (!output.renameTo(File(componentFiles, "$component.bin"))) {
                                throw Converter.Failure("could not retain $component.bin")
                            }
                            componentWork.deleteRecursively()
                        }
                    }

                    val unetArgs = if (inpaintDiff || swapInpaint) {
                        step++
                        // SD1.5's or SDXL's difference, by the family being converted.
                        val diffFile = InpaintDiff.forModel(model)
                        val diff = if (inpaintDiffUri != null && !diffFile.isReady(this@ConvertService)) {
                            post(getString(R.string.stage_inpaint_diff_import))
                            diffFile.import(this@ConvertService, inpaintDiffUri) {
                                post(getString(R.string.stage_inpaint_diff_import), it)
                            }
                        } else {
                            post(getString(R.string.stage_inpaint_diff_download))
                            diffFile.ensure(this@ConvertService) {
                                post(getString(R.string.stage_inpaint_diff_download), it)
                            }
                        }
                        diagnostic.record("Inpaint difference: ${diff.name} ${diff.length()} bytes")
                        // Swap v3 splits conv_in: its sample-side conv reads the first 4 of the
                        // 9 add-differenced input channels; the other 5 are a template constant.
                        listOf("--inpaint-diff", diff.absolutePath) +
                            (if (swapInpaint) listOf("--input-channel-prefix") else emptyList())
                    } else emptyList()

                    step++
                    post(getString(R.string.stage_weights))
                    val pack = Converter.stageWeights(
                        this@ConvertService, ckpt, work, model, diagnostic, loraFiles,
                        templateDirectory = templateDir,
                        extraArgs = unetArgs,
                    ) {
                        logLine(getString(R.string.stage_weights), it)
                    }
                    // Nothing reads the checkpoint or adapters after the weight pack. Free
                    // them before the compile, whose storage-backed allocator (SDXL, and
                    // SD1.5 on low-RAM phones) needs several GB of temporary files.
                    ckpt.delete()
                    loraFiles.forEach { (file, _) -> file.delete() }
                    diagnostic.snapshot()

                    step++
                    val compileStage = if (target == null) getString(R.string.stage_compile)
                    else getString(R.string.stage_compile_target, targetLabel(target))
                    post(compileStage)
                    val unet = Converter.stageCompile(
                        this@ConvertService, pack, work, model, diagnostic, tplDrop = swapDrop, target = target,
                        keepPack = variants.count > 0,
                    ) {
                        logLine(compileStage, it)
                    }
                    // Extra sizes and long prompts: the same pack through each variant lib, kept as
                    // patches of unet.bin (3.3 to 7.3 MB each). Each is one more UNet compile.
                    val extraFiles = mutableListOf<Pair<File, String>>()
                    for (size in extraSizes) {
                        step++
                        val stage = getString(R.string.stage_compile_size, size.replace("x", " x "))
                        post(stage)
                        extraFiles += Converter.stageExtraSizes(
                            this@ConvertService, pack, work, unet, model, diagnostic, listOf(size), target = target,
                        ) { logLine(stage, it) }
                        diagnostic.snapshot()
                    }
                    if (longPrompt) {
                        step++
                        val stage = getString(R.string.stage_compile_long_prompt)
                        post(stage)
                        extraFiles += Converter.stageLongPromptPatch(
                            this@ConvertService, pack, work, unet, model, diagnostic, target,
                        ) { logLine(stage, it) }
                        diagnostic.snapshot()
                    }
                    pack.delete()

                    step++
                    post(getString(R.string.stage_assemble))
                    // A build for an older chip says so in its name too (`_v73`), not only in the manifest.
                    val exportName = target?.let { t -> if (name.endsWith("_${t.id}")) name else "${name}_${t.id}" } ?: name
                    val where = Converter.assemble(
                        this@ConvertService, unet, exportName, model, componentFiles, swapFeatures = swapKept,
                        predictionType = predictionType, target = target, extraFiles = extraFiles,
                        format = exportFormat, bakedLoras = bakedLoras,
                    ) { f ->
                        post(getString(R.string.stage_assemble), f)
                    }

                    result = State.Done(
                        where, (SystemClock.elapsedRealtime() - startedAt) / 1000,
                        logLines.joinToString("\n"),
                    )
                }
            } catch (e: CancellationException) {
                // Cancel, or anything else that cancels the scope: the form then comes back with
                // no message (result stays Idle), so the log is the only record of why.
                Log.w(TAG, "conversion cancelled", e)
                report?.record("Conversion cancelled")
                throw e
            } catch (e: Converter.Failure) {
                report?.record(e.stackTraceToString())
                Log.e(TAG, "conversion failed: ${e.message}\n${e.log}")
                result = State.Failed(e.message ?: "failed", e.log)
            } catch (e: Exception) {
                report?.record(e.stackTraceToString())
                Log.e(TAG, "conversion failed", e)
                result = State.Failed(e.message ?: e.javaClass.simpleName, logLines.joinToString("\n"))
            } finally {
                try {
                    withContext(NonCancellable + Dispatchers.IO) {
                        if (!work.deleteRecursively()) Log.w(TAG, "Could not remove conversion work files")
                        report?.record("Conversion finished: ${result.javaClass.simpleName}")
                        report?.close()
                        report = null
                    }
                } finally {
                    // Renewal and cleanup both run on Main: cancellation here
                    // prevents a later reacquire after release.
                    wakeLockRenewal?.cancel()
                    if (wakeLock.isHeld) wakeLock.release()
                    stopForeground(STOP_FOREGROUND_REMOVE)
                    stopSelf()
                    _state.value = (result as? State.Done)?.copy(config = config) ?: result
                    notifyFinished(result)
                }
            }
        }
        return START_NOT_STICKY
    }

    private fun targetLabel(t: OldChip.Target): String = getString(t.labelRes)

    /** A picked file's name (`OpenableColumns.DISPLAY_NAME`), else its URI's last segment. */
    private fun displayName(uri: Uri): String = runCatching {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        }
    }.getOrNull() ?: uri.lastPathSegment.orEmpty()

    /**
     * Stops before a copy into [work] that cannot fit ([Converter.importNoRoom]), with the size the
     * document provider gives for [uri] (`OpenableColumns.SIZE`; none given: the copy decides).
     */
    private fun requireRoomFor(uri: Uri, work: File, report: ConversionReport) {
        val size = Converter.documentSize(this, uri)
        val free = work.usableSpace
        report.record("Copy of ${displayName(uri)}: size=${size ?: "not given"} free=$free")
        Converter.importNoRoom(size, free)?.let {
            throw Converter.Failure(getString(R.string.import_no_room, it.neededMb, it.freeMb))
        }
    }

    /**
     * The refusal for a phone whose NPU is known to be older than conversion supports
     * ([OldChip.unsupportedChip]), or null. The UI refuses first; this covers `adb shell am` starts.
     */
    private fun chipRefusal(): String? =
        OldChip.unsupportedChip(Build.SOC_MODEL)?.let { getString(R.string.chip_unsupported, it.label) }

    private fun featureLabel(id: String): String = when (id) {
        "lora" -> getString(R.string.swap_feature_lora)
        "cn" -> getString(R.string.swap_feature_cn)
        "ip" -> getString(R.string.swap_feature_ip)
        "inp" -> getString(R.string.swap_feature_inp)
        else -> id
    }

    /**
     * ⭐ "Conversion complete" / "Conversion failed" in the notification bar (the user's ask,
     * 2026-10-06): a conversion runs an hour or more, and the foreground note simply vanished
     * when it ended. A stop by the user (a cancellation, [State.Idle]) posts nothing.
     */
    private fun notifyFinished(result: State) {
        val (title, text) = when (result) {
            is State.Done -> getString(R.string.notify_done_title) to
                getString(R.string.done_title, result.seconds / 60, result.seconds % 60)
            is State.Failed -> getString(R.string.notify_failed_title) to result.message
            else -> return
        }
        val body = listOf(text, config).filter { it.isNotEmpty() }.joinToString("\n")
        val n = NotificationCompat.Builder(this, CHANNEL_DONE)
            .setContentTitle(title)
            .setContentText(convertName.ifEmpty { text })
            .setStyle(NotificationCompat.BigTextStyle().bigText(body))
            .setSmallIcon(
                if (result is State.Done) android.R.drawable.stat_sys_download_done
                else android.R.drawable.stat_notify_error
            )
            .setAutoCancel(true)
            .setCategory(NotificationCompat.CATEGORY_STATUS)
            .setContentIntent(PendingIntent.getActivity(
                this, 2, Intent(this, MainActivity::class.java)
                    .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP),
                PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
            ))
            .build()
        runCatching { getSystemService(NotificationManager::class.java).notify(DONE_ID, n) }
    }

    override fun onDestroy() {
        scope.cancel()
        stopForeground(STOP_FOREGROUND_REMOVE)
        super.onDestroy()
    }
}
