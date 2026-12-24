package com.abrah.npuforge

import android.Manifest
import android.annotation.SuppressLint
import android.app.ActivityManager
import android.app.LocaleManager
import android.app.NotificationManager
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.LocaleList
import android.os.PowerManager
import android.os.SystemClock
import android.provider.OpenableColumns
import android.provider.Settings
import android.util.Log
import android.view.WindowManager
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CenterAlignedTopAppBar
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.PrimaryTabRow
import androidx.compose.material3.Slider
import androidx.compose.material3.SuggestionChip
import androidx.compose.material3.SuggestionChipDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.listSaver
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshots.SnapshotStateList
import androidx.compose.runtime.toMutableStateList
import androidx.compose.ui.Alignment
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.res.pluralStringResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.core.net.toUri
import com.abrah.npuforge.ui.InfoScreen
import com.abrah.npuforge.ui.theme.NpuForgeTheme
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.zip.Deflater
import java.util.zip.ZipEntry
import java.util.zip.ZipInputStream
import java.util.zip.ZipOutputStream
import kotlin.math.roundToInt
import kotlin.time.Duration.Companion.milliseconds

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // A killed process cannot run service cleanup; clear its retained Android service record on reopen.
        if (ConvertService.state.value == ConvertService.State.Idle) {
            stopService(Intent(this, ConvertService::class.java))
            getSystemService(NotificationManager::class.java).cancel(ConvertService.NOTE_ID)
        }
        enableEdgeToEdge()
        setContent {
            val conversion by ConvertService.state.collectAsState()
            DisposableEffect(conversion is ConvertService.State.Running) {
                if (conversion is ConvertService.State.Running) {
                    window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
                }
                onDispose { window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON) }
            }
            NpuForgeTheme {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = MaterialTheme.colorScheme.background,
                ) {
                    AppScreen()
                }
            }
        }
    }
}

/**
 * Three tabs: the job, the truth about the job, and the shared backups.
 */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun AppScreen() {
    var tab by rememberSaveable { mutableIntStateOf(0) }
    val savedTabs = rememberSaveableStateHolder()
    val focus = LocalFocusManager.current

    BackHandler(enabled = tab != 0) { tab = 0 }
    Column(Modifier.fillMaxSize().safeDrawingPadding()) {
        CenterAlignedTopAppBar(
            title = {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        stringResource(R.string.app_name),
                        style = MaterialTheme.typography.titleLarge,
                        fontWeight = FontWeight.ExtraBold,
                    )
                    Spacer(Modifier.width(8.dp))
                    SuggestionChip(
                        onClick = {},
                        label = { Text("NPU: ${Build.SOC_MODEL}", style = MaterialTheme.typography.labelSmall, fontWeight = FontWeight.Bold) },
                        colors = SuggestionChipDefaults.suggestionChipColors(
                            containerColor = MaterialTheme.colorScheme.primaryContainer,
                            labelColor = MaterialTheme.colorScheme.onPrimaryContainer,
                        ),
                        border = null,
                    )
                }
            },
            colors = TopAppBarDefaults.topAppBarColors(
                containerColor = MaterialTheme.colorScheme.background,
            ),
        )

        PrimaryTabRow(
            selectedTabIndex = tab,
            containerColor = MaterialTheme.colorScheme.background,
        ) {
            Tab(
                selected = tab == 0,
                onClick = { focus.clearFocus(); tab = 0 },
                text = { Text(stringResource(R.string.tab_convert), fontWeight = if (tab == 0) FontWeight.Bold else FontWeight.Normal) },
            )
            Tab(
                selected = tab == 1,
                onClick = { focus.clearFocus(); tab = 1 },
                text = { Text(stringResource(R.string.tab_info), fontWeight = if (tab == 1) FontWeight.Bold else FontWeight.Normal) },
            )
            Tab(
                selected = tab == 2,
                onClick = { focus.clearFocus(); tab = 2 },
                text = { Text(stringResource(R.string.tab_utility), fontWeight = if (tab == 2) FontWeight.Bold else FontWeight.Normal) },
            )
        }

        savedTabs.SaveableStateProvider(tab) {
            when (tab) {
                0 -> ConvertScreen()
                1 -> InfoScreen()
                else -> UtilityScreen()
            }
        }
    }
}

private fun setAppLocale(context: Context, languageTag: String?) {
    val localeManager = context.getSystemService(LocaleManager::class.java)
    if (languageTag == null) {
        localeManager.applicationLocales = LocaleList.getEmptyLocaleList()
    } else {
        localeManager.applicationLocales = LocaleList.forLanguageTags(languageTag)
    }
}

private const val TAG = "ConvertScreen"

/**
 * Why the Convert button is disabled, for the log, or null when it is enabled: the same test as
 * its `enabled`. On 1 December 2026 a Convert tap did nothing once with a v75 target selected;
 * this and the tap's own log line tell a disabled button from a start that went nowhere.
 */
internal fun convertDisabledReason(
    nameError: Int?,
    convertible: Boolean?,
    chipRefused: Boolean,
    sdxlRefused: Boolean,
    sdxlChipTooOld: Boolean = false,
): String? = when {
    nameError != null -> "model name"
    convertible == null -> "checkpoint not inspected yet"
    !convertible -> "checkpoint not convertible"
    chipRefused -> "chip refused"
    sdxlRefused -> "SDXL refused: no fp16"
    sdxlChipTooOld -> "SDXL refused: chip older than v${OldChip.SDXL_MIN_ARCH}"
    else -> null
}

@SuppressLint("BatteryLife")
@Composable
private fun ConvertScreen() {
    val context = LocalContext.current
    val state by ConvertService.state.collectAsState()
    val exportScope = rememberCoroutineScope()
    var exportSource by rememberSaveable { mutableStateOf("") }
    var exportError by remember { mutableStateOf<String?>(null) }
    val latestReport = remember(state) {
        File(context.filesDir, "conversion-reports").listFiles()?.maxByOrNull { it.lastModified() }
    }
    val exportReport = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("text/plain")) { uri ->
        if (uri != null) exportScope.launch {
            try {
                withContext(Dispatchers.IO) {
                    File(exportSource).inputStream().use { input ->
                        context.contentResolver.openOutputStream(uri)!!.use { output -> input.copyTo(output) }
                    }
                }
                exportError = null
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                exportError = e.message ?: e.javaClass.simpleName
            }
        }
    }
    val activityManager = remember(context) { context.getSystemService(ActivityManager::class.java) }
    var memory by remember(activityManager) {
        mutableStateOf(ActivityManager.MemoryInfo().also(activityManager::getMemoryInfo))
    }
    LaunchedEffect(activityManager) {
        while (true) {
            delay(1000.milliseconds)
            memory = ActivityManager.MemoryInfo().also(activityManager::getMemoryInfo)
        }
    }
    val power = remember(context) { context.getSystemService(PowerManager::class.java) }
    var unrestricted by remember { mutableStateOf(power.isIgnoringBatteryOptimizations(context.packageName)) }
    val batteryAccess = rememberLauncherForActivityResult(ActivityResultContracts.StartActivityForResult()) {
        unrestricted = power.isIgnoringBatteryOptimizations(context.packageName)
    }
    var picked by rememberSaveable { mutableStateOf<Uri?>(null) }
    var pickedName by rememberSaveable { mutableStateOf("") }
    var editedName by rememberSaveable { mutableStateOf<String?>(null) }
    var report by remember { mutableStateOf<CheckpointInfo.Report?>(null) }
    // Metadata selects the initial value; the chips remain an explicit override.
    var predictionType by rememberSaveable { mutableStateOf(CheckpointInfo.PredictionType.EPSILON) }
    var predictionTypeOverridden by rememberSaveable { mutableStateOf(false) }
    // Plain SD1.5 only: convert into an inpainting model by add-difference.
    var asInpaint by rememberSaveable { mutableStateOf(false) }
    // Plain SD1.5 only: "SD1.5 Swap", LoRA + ControlNet chosen per render (never with asInpaint).
    var asSwap by rememberSaveable { mutableStateOf(false) }
    // Swap v3: the features this conversion keeps; the rest are left out of the UNet and cost
    // nothing per render. Kept across checkpoints. Inpaint is off by default: it makes an
    // inpainting model, so text-to-image wants a second conversion without it.
    val swapSupported = remember { Converter.swapFeaturesSupported(context) }
    var swapKeptText by rememberSaveable { mutableStateOf("lora,cn,ip") }
    val swapKept = swapKeptText.split(',').filter { it in swapSupported }
    val swapInpaint = asSwap && "inp" in swapKept
    // SDXL Swap: offered only when this build carries its template (the 300 MB lib).
    val sdxlSwapAvailable = remember {
        runCatching { "recipe.bin" in context.assets.list(CheckpointInfo.Model.SDXL_SWAP.templateDirectory).orEmpty() }
            .getOrDefault(false)
    }
    // Its own selection, NONE by default: with no feature kept the export is a plain SDXL model that
    // importers render today; a kept feature needs the generating app's SDXL Swap support.
    val sdxlSwapSupported = remember { Converter.swapFeaturesSupported(context, CheckpointInfo.Model.SDXL_SWAP) }
    var sdxlSwapKeptText by rememberSaveable { mutableStateOf("") }
    val sdxlSwapKept = sdxlSwapKeptText.split(',').filter { it in sdxlSwapSupported }
    // SDXL Swap with Inpaint kept: add-differenced with the SDXL inpainting difference (5.1 GB).
    val sdxlSwapInpaint = asSwap && report?.model == CheckpointInfo.Model.SDXL && sdxlSwapAvailable &&
        "inp" in sdxlSwapKept
    // SD1.5 only; kept across checkpoints. 2 is the long-standing default.
    var clipSkip by rememberSaveable { mutableStateOf(2) }
    // Plain SD1.5 only, when the template ships the variants: extra render sizes and the 231-token
    // long-prompt graph, each one more UNet compile ([Converter.chooseVariants]). Kept across checkpoints.
    val templateVariants = remember { Converter.templateVariants(context, CheckpointInfo.Model.SD15) }
    var extraSizesText by rememberSaveable { mutableStateOf("") }
    var longPrompt by rememberSaveable { mutableStateOf(false) }
    val chosenVariants = Converter.chooseVariants(
        CheckpointInfo.Model.SD15, Converter.parseSizes(extraSizesText), longPrompt, templateVariants,
    )
    val extraSizes = chosenVariants.sizes
    // Build for an older chip (OldChip): offered only when this phone is newer than a target and
    // the APK carries the recorder and launcher. Kept across checkpoints; SDXL hides v69.
    val buildTargets = remember { OldChip.offered(context) }
    val phoneArch = remember { OldChip.archOf(Build.SOC_MODEL) }
    var buildTargetId by rememberSaveable { mutableStateOf("") }
    val buildChoices = buildTargets.filter { report?.model?.isSdxl != true || OldChip.allowsSdxl(it) }
    val buildTarget = OldChip.Target.fromId(buildTargetId)?.takeIf { it in buildChoices }
    // A chip known to be older than conversion supports (OldChip.unsupportedChip): said up front,
    // and Convert stays disabled. The service refuses again for starts that skip this screen.
    val chipRefusal = remember { OldChip.unsupportedChip(Build.SOC_MODEL) }
    // SDXL for this phone itself on a chip without FP16 (OldChip.phoneTakesSdxl): said up front, and
    // Convert stays disabled, so the VAE download prompt is never reached.
    val sdxlRefusal = report?.model?.isSdxl == true && buildTarget == null &&
        !OldChip.phoneTakesSdxl(Build.SOC_MODEL)
    // SDXL on a chip older than it converts for (the 8 Gen 1 family, OldChip.sdxlNeedsNewerChip):
    // said up front too, so neither the VAE prompt nor the checkpoint copy is reached.
    val sdxlChipTooOld = report?.model?.isSdxl == true && OldChip.sdxlNeedsNewerChip(Build.SOC_MODEL)
    // Export as a zip (default) or as a folder of the same files (Converter.ExportFormat). Kept
    // across checkpoints.
    var exportFormatId by rememberSaveable { mutableStateOf(Converter.ExportFormat.ZIP.id) }
    val exportFormat = Converter.ExportFormat.fromId(exportFormatId)
    val loras = rememberSaveable(
        saver = listSaver<SnapshotStateList<Triple<Uri, String, Float>>, Any>(
            save = { items -> items.flatMap { listOf(it.first.toString(), it.second, it.third) } },
            restore = { values -> values.chunked(3).map {
                Triple((it[0] as String).toUri(), it[1] as String, it[2] as Float)
            }.toMutableStateList() },
        ),
    ) { mutableStateListOf() }

    val names = (listOf(pickedName) + loras.map { it.second }).map {
        it.substringBeforeLast(".").take(28).replace(Regex("[^A-Za-z0-9_.-]"), "_").trim('_')
    }
    // Swap bakes no LoRAs (they are chosen per render), so none go in its name.
    val bakedLoras = if (asSwap) emptyList() else loras
    val modelName = editedName ?: (names.first() + bakedLoras.mapIndexed { i, lora ->
        "+${names[i + 1]}@${lora.third}"
    }.joinToString("")).take(60).let { base ->
        // Clip skip 1 and inpainting exports of one checkpoint can then sit side by side.
        val suffix = (if (clipSkip == 1 && report?.model != CheckpointInfo.Model.SDXL) "_cs1" else "") +
            (if (asInpaint) "_inpaint" else "") +
            (if (asSwap) "_npuforge_swap" else "") +
            (if (swapInpaint || sdxlSwapInpaint) "_inpaint" else "") +
            (buildTarget?.let { "_${it.id}" } ?: "")
        if (suffix.isEmpty()) base else base.take(60 - suffix.length) + suffix
    }

    val nameError: Int? = when {
        modelName.isBlank() -> R.string.name_blank
        modelName.length > 80 -> R.string.name_long
        modelName.any { it in ("/:*?<>|" + Char(34) + Char(92)) } -> R.string.name_chars
        modelName.startsWith(".") -> R.string.name_dot
        modelName != modelName.trim() -> R.string.name_space
        else -> null
    }

    var inspectError by remember { mutableStateOf<String?>(null) }
    // Asked only when an SDXL conversion starts without the VAE; SD1.5 users never see it.
    var showVaeDownloadDialog by rememberSaveable { mutableStateOf(false) }
    var pendingConversionModel by remember { mutableStateOf<CheckpointInfo.Model?>(null) }

    var showInpaintDiffDialog by rememberSaveable { mutableStateOf(false) }

    LaunchedEffect(picked) {
        report = null
        asInpaint = false
        asSwap = false
        predictionType = CheckpointInfo.PredictionType.EPSILON
        predictionTypeOverridden = false
        inspectError = null
        val uri = picked ?: return@LaunchedEffect
        try {
            val inspected = withContext(Dispatchers.IO) { CheckpointInfo.inspect(context, uri) }
            report = inspected
            predictionType = inspected.predictionType ?: CheckpointInfo.PredictionType.EPSILON
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            inspectError = e.message ?: e.javaClass.simpleName
        }
    }

    val picker = rememberLauncherForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri ->
        if (uri != null) {
            context.keepReadAccess(uri)
            picked = uri
            pickedName = displayName(context, uri)
            editedName = null
            loras.clear()
        }
    }

    val loraPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri ->
        if (uri != null) {
            context.keepReadAccess(uri)
            loras.add(Triple(uri, displayName(context, uri), SpeedLora.DEFAULT_STRENGTH))
        }
    }
    val notifications = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {}
    // A copy of the inpainting difference downloaded outside the app, for when
    // huggingface.co and its mirror are both unreachable from the phone.
    val inpaintDiffPicker = rememberLauncherForActivityResult(
        ActivityResultContracts.GetContent()
    ) { uri ->
        val checkpoint = picked
        if (uri != null && checkpoint != null) {
            notifications.launch(Manifest.permission.POST_NOTIFICATIONS)
            if (sdxlSwapInpaint) {
                ConvertService.start(
                    context, checkpoint, modelName, model = CheckpointInfo.Model.SDXL_SWAP,
                    inpaintDiffUri = uri, swapFeatures = sdxlSwapKept,
                    predictionType = predictionType.takeIf { predictionTypeOverridden }, target = buildTarget,
                    exportFormat = exportFormat,
                )
            } else if (swapInpaint) {
                ConvertService.start(
                    context, checkpoint, modelName, model = CheckpointInfo.Model.SD15_SWAP,
                    inpaintDiffUri = uri, clipSkip = clipSkip, swapFeatures = swapKept,
                    predictionType = predictionType.takeIf { predictionTypeOverridden }, target = buildTarget,
                    exportFormat = exportFormat,
                )
            } else {
                ConvertService.start(
                    context, checkpoint, modelName, loras.map { it.first to it.third },
                    model = CheckpointInfo.Model.SD15_INPAINT, inpaintDiff = true, inpaintDiffUri = uri,
                    clipSkip = clipSkip, predictionType = predictionType.takeIf { predictionTypeOverridden }, target = buildTarget,
                    exportFormat = exportFormat,
                )
            }
        }
    }

    Column(
        Modifier
            .padding(horizontal = 16.dp, vertical = 12.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(16.dp),
    ) {
        Text(
            stringResource(R.string.blurb),
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )

        // RAM status card
        val used = memory.totalMem - memory.availMem
        val fraction = (used.toFloat() / memory.totalMem).coerceIn(0f, 1f)
        val ramStatusText = when {
            fraction < 0.70f -> stringResource(R.string.ram_status_optimal)
            fraction < 0.85f -> stringResource(R.string.ram_status_moderate)
            else -> stringResource(R.string.ram_status_high)
        }
        val ramChipColor = when {
            fraction < 0.70f -> MaterialTheme.colorScheme.tertiary
            fraction < 0.85f -> MaterialTheme.colorScheme.primary
            else -> MaterialTheme.colorScheme.error
        }

        Card(
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(16.dp),
            colors = CardDefaults.cardColors(
                containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.45f),
            ),
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.2f)),
        ) {
            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                FlowRow(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    Text(
                        stringResource(R.string.phone_ram_used, (fraction * 100).roundToInt()),
                        modifier = Modifier.align(Alignment.CenterVertically),
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                    )
                    SuggestionChip(
                        onClick = {},
                        label = { Text(ramStatusText, style = MaterialTheme.typography.labelSmall) },
                        colors = SuggestionChipDefaults.suggestionChipColors(
                            containerColor = ramChipColor.copy(alpha = 0.15f),
                            labelColor = ramChipColor,
                        ),
                        border = null,
                    )
                }
                LinearProgressIndicator(
                    progress = { fraction },
                    modifier = Modifier.fillMaxWidth().height(6.dp),
                )
                Text(
                    stringResource(
                        R.string.phone_ram_details,
                        used / 1073741824.0, memory.totalMem / 1073741824.0, memory.availMem / 1073741824.0,
                    ),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }

        if (latestReport != null) {
            OutlinedButton(
                onClick = {
                    exportSource = latestReport.path
                    exportReport.launch(latestReport.name)
                },
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(12.dp),
            ) {
                Text(stringResource(R.string.export_conversion_report))
            }
        }
        exportError?.let { Text(it, color = MaterialTheme.colorScheme.error) }

        when (val s = state) {
            is ConvertService.State.Running -> {
                var elapsed by remember(s.startedAt) {
                    mutableLongStateOf((SystemClock.elapsedRealtime() - s.startedAt) / 1000)
                }
                LaunchedEffect(s.startedAt) {
                    while (true) {
                        delay(1000.milliseconds)
                        elapsed = (SystemClock.elapsedRealtime() - s.startedAt) / 1000
                    }
                }
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(16.dp),
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.2f),
                    ),
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.primary.copy(alpha = 0.35f)),
                ) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        // Give both labels the card width; long stages must not
                        // squeeze the status into a column one character wide.
                        Text(
                            if (s.steps > 0) "${s.step}/${s.steps} · ${s.stage}" else s.stage,
                            modifier = Modifier.fillMaxWidth(),
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold,
                            color = MaterialTheme.colorScheme.primary,
                        )
                        // ⭐ What is being converted (the user's ask, 2026-10-06).
                        if (s.config.isNotEmpty()) {
                            Text(s.config, style = MaterialTheme.typography.bodyMedium)
                        }
                        Surface(
                            shape = RoundedCornerShape(8.dp),
                            color = MaterialTheme.colorScheme.primary.copy(alpha = 0.15f),
                            contentColor = MaterialTheme.colorScheme.primary,
                        ) {
                            Text(
                                stringResource(R.string.active_process),
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                                style = MaterialTheme.typography.labelSmall,
                            )
                        }
                        Text(
                            stringResource(R.string.elapsed, elapsed / 60, elapsed % 60),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                        val pct = s.detail.removeSuffix("%").toFloatOrNull()
                            ?.takeIf { s.detail.endsWith("%") }
                        if (pct != null) {
                            LinearProgressIndicator(
                                progress = { (pct / 100f).coerceIn(0f, 1f) },
                                modifier = Modifier.fillMaxWidth().height(8.dp),
                            )
                        } else {
                            LinearProgressIndicator(
                                modifier = Modifier.fillMaxWidth().height(8.dp),
                            )
                        }
                        if (s.detail.isNotBlank()) {
                            Text(s.detail, style = MaterialTheme.typography.bodyMedium)
                        }
                        Text(
                            stringResource(R.string.keep_open),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
            }

            is ConvertService.State.Done -> {
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(16.dp),
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.tertiary.copy(alpha = 0.12f),
                    ),
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.tertiary.copy(alpha = 0.4f)),
                ) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Text(
                            stringResource(R.string.done_title, s.seconds / 60, s.seconds % 60),
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold,
                            color = MaterialTheme.colorScheme.tertiary,
                        )
                        if (s.config.isNotEmpty()) {
                            Text(s.config, style = MaterialTheme.typography.bodyMedium)
                        }
                        Text(
                            stringResource(R.string.done_where, s.dir),
                            style = MaterialTheme.typography.bodySmall,
                            maxLines = 3,
                            overflow = TextOverflow.Ellipsis,
                        )
                        FilledTonalButton(
                            onClick = { ConvertService.reset() },
                            shape = RoundedCornerShape(12.dp),
                        ) {
                            Text(stringResource(R.string.again))
                        }
                    }
                }
            }

            is ConvertService.State.Failed -> {
                Card(
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(16.dp),
                    colors = CardDefaults.cardColors(
                        containerColor = MaterialTheme.colorScheme.errorContainer.copy(alpha = 0.25f),
                    ),
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.error.copy(alpha = 0.4f)),
                ) {
                    Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                        Text(
                            stringResource(R.string.failed_title),
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold,
                            color = MaterialTheme.colorScheme.error,
                        )
                        Text(s.message, style = MaterialTheme.typography.bodyMedium)
                        FilledTonalButton(
                            onClick = { ConvertService.reset() },
                            shape = RoundedCornerShape(12.dp),
                        ) {
                            Text(stringResource(R.string.again))
                        }
                    }
                }
            }

            ConvertService.State.Idle -> {
                if (!unrestricted) {
                    OutlinedButton(
                        onClick = {
                            batteryAccess.launch(Intent(
                                Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS,
                                "package:${context.packageName}".toUri(),
                            ))
                        },
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(12.dp),
                    ) {
                        Text(stringResource(R.string.unrestricted_background))
                    }
                }

                chipRefusal?.let {
                    Text(
                        stringResource(R.string.chip_unsupported, it.label),
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.error,
                    )
                }
                if (sdxlRefusal) {
                    Text(
                        stringResource(R.string.sdxl_no_fp16, Build.SOC_MODEL),
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.error,
                    )
                }
                if (sdxlChipTooOld) {
                    Text(
                        stringResource(R.string.sdxl_chip_too_old, Build.SOC_MODEL),
                        style = MaterialTheme.typography.bodyMedium,
                        color = MaterialTheme.colorScheme.error,
                    )
                }

                Button(
                    onClick = { picker.launch("*/*") },
                    modifier = Modifier.fillMaxWidth(),
                    shape = RoundedCornerShape(14.dp),
                ) {
                    Text(
                        stringResource(R.string.pick),
                        style = MaterialTheme.typography.titleMedium,
                        modifier = Modifier.padding(vertical = 4.dp),
                    )
                }

                if (picked != null) {
                    Text(
                        pickedName,
                        style = MaterialTheme.typography.bodySmall,
                        color = MaterialTheme.colorScheme.primary,
                    )
                    inspectError?.let {
                        Text(
                            it,
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.error,
                        )
                    }
                    report?.let { CheckpointCard(it) }
                    if (report?.convertible == true) {
                        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                            Text(stringResource(R.string.prediction_type_label), style = MaterialTheme.typography.labelMedium)
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                FilterChip(
                                    selected = predictionType == CheckpointInfo.PredictionType.EPSILON,
                                    onClick = {
                                        predictionType = CheckpointInfo.PredictionType.EPSILON
                                        predictionTypeOverridden = true
                                    },
                                    label = { Text(stringResource(R.string.prediction_epsilon)) },
                                )
                                FilterChip(
                                    selected = predictionType == CheckpointInfo.PredictionType.V_PREDICTION,
                                    onClick = {
                                        predictionType = CheckpointInfo.PredictionType.V_PREDICTION
                                        predictionTypeOverridden = true
                                    },
                                    label = { Text(stringResource(R.string.prediction_v)) },
                                )
                            }
                            Text(
                                stringResource(
                                    when (report?.predictionSource) {
                                        CheckpointInfo.PredictionSource.METADATA -> R.string.prediction_detected_note
                                        CheckpointInfo.PredictionSource.V_PRED_KEY -> R.string.prediction_marker_note
                                        null -> R.string.prediction_unknown_note
                                    },
                                ),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                    if (report?.model == CheckpointInfo.Model.SD15 && report?.convertible == true) {
                        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                            Text(stringResource(R.string.mode_label), style = MaterialTheme.typography.labelMedium)
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                FilterChip(
                                    selected = !asInpaint && !asSwap,
                                    onClick = { asInpaint = false; asSwap = false },
                                    label = { Text(stringResource(R.string.mode_txt2img)) },
                                )
                                FilterChip(
                                    selected = asInpaint, onClick = { asInpaint = true; asSwap = false },
                                    label = { Text(stringResource(R.string.mode_inpaint)) },
                                )
                                FilterChip(
                                    selected = asSwap, onClick = { asSwap = true; asInpaint = false },
                                    label = { Text(stringResource(R.string.mode_swap)) },
                                )
                            }
                            if (asSwap) {
                                Text(
                                    stringResource(
                                        if (swapSupported.isEmpty()) R.string.mode_swap_note else R.string.mode_swap_note_v3,
                                    ),
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                            if (asSwap && swapSupported.isNotEmpty()) {
                                Text(stringResource(R.string.swap_features_label), style = MaterialTheme.typography.labelMedium)
                                FlowRow(
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                ) {
                                    for (feature in swapSupported) {
                                        FilterChip(
                                            selected = feature in swapKept,
                                            onClick = {
                                                swapKeptText = (if (feature in swapKept) swapKept - feature
                                                    else swapKept + feature).joinToString(",")
                                            },
                                            label = {
                                                Text(stringResource(when (feature) {
                                                    "lora" -> R.string.swap_feature_lora
                                                    "cn" -> R.string.swap_feature_cn
                                                    "ip" -> R.string.swap_feature_ip
                                                    else -> R.string.swap_feature_inp
                                                }))
                                            },
                                        )
                                    }
                                }
                                if (swapInpaint) {
                                    Text(
                                        stringResource(
                                            if (InpaintDiff.isReady(context)) R.string.swap_inpaint_note_ready
                                            else R.string.swap_inpaint_note_download,
                                        ),
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                }
                            }
                            if (asInpaint) {
                                Text(
                                    stringResource(
                                        if (InpaintDiff.isReady(context)) R.string.mode_inpaint_note_ready
                                        else R.string.mode_inpaint_note_download,
                                    ),
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                        }
                    }
                    if (report?.model == CheckpointInfo.Model.SDXL && report?.convertible == true && sdxlSwapAvailable) {
                        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                            Text(stringResource(R.string.mode_label), style = MaterialTheme.typography.labelMedium)
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                FilterChip(
                                    selected = !asSwap, onClick = { asSwap = false },
                                    label = { Text(stringResource(R.string.mode_txt2img)) },
                                )
                                FilterChip(
                                    selected = asSwap, onClick = { asSwap = true; asInpaint = false },
                                    label = { Text(stringResource(R.string.mode_sdxl_swap)) },
                                )
                            }
                            if (asSwap) {
                                Text(
                                    stringResource(R.string.mode_sdxl_swap_note),
                                    style = MaterialTheme.typography.bodySmall,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                                )
                            }
                            if (asSwap && sdxlSwapSupported.isNotEmpty()) {
                                Text(stringResource(R.string.swap_features_label), style = MaterialTheme.typography.labelMedium)
                                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                    for (feature in sdxlSwapSupported) {
                                        FilterChip(
                                            selected = feature in sdxlSwapKept,
                                            onClick = {
                                                sdxlSwapKeptText = (if (feature in sdxlSwapKept) sdxlSwapKept - feature
                                                    else sdxlSwapKept + feature).joinToString(",")
                                            },
                                            label = {
                                                Text(stringResource(when (feature) {
                                                    "lora" -> R.string.swap_feature_lora
                                                    "cn" -> R.string.swap_feature_cn
                                                    "ip" -> R.string.swap_feature_ip
                                                    else -> R.string.swap_feature_inp
                                                }))
                                            },
                                        )
                                    }
                                }
                                // The inpaint trade-off, shown when Inpaint is ticked (as SD1.5 Swap's note).
                                if (sdxlSwapInpaint) {
                                    Text(
                                        stringResource(
                                            if (SdxlInpaintDiff.isReady(context)) R.string.sdxl_swap_inpaint_note_ready
                                            else R.string.sdxl_swap_inpaint_note_download,
                                        ),
                                        style = MaterialTheme.typography.bodySmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                                    )
                                }
                            }
                        }
                    }
                    if (report?.model != CheckpointInfo.Model.SDXL && report?.convertible == true) {
                        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                            Text(stringResource(R.string.clip_skip_label), style = MaterialTheme.typography.labelMedium)
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                for (skip in listOf(1, 2)) {
                                    FilterChip(
                                        selected = clipSkip == skip, onClick = { clipSkip = skip },
                                        label = { Text(skip.toString()) },
                                    )
                                }
                            }
                            Text(
                                stringResource(R.string.clip_skip_note),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }

                    val plainSd15 = report?.model == CheckpointInfo.Model.SD15 && !asInpaint && !asSwap
                    if (plainSd15 && report?.convertible == true && templateVariants.isNotEmpty()) {
                        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                            Text(stringResource(R.string.extra_sizes_label), style = MaterialTheme.typography.labelMedium)
                            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                for (size in Converter.EXTRA_SIZES.filter { it in templateVariants }) {
                                    FilterChip(
                                        selected = size in extraSizes,
                                        onClick = {
                                            extraSizesText = (if (size in extraSizes) extraSizes - size else extraSizes + size)
                                                .joinToString(",")
                                        },
                                        label = { Text(size.replace("x", " x ")) },
                                    )
                                }
                                if (Converter.LONG_PROMPT_VARIANT in templateVariants) {
                                    FilterChip(
                                        selected = chosenVariants.longPrompt, onClick = { longPrompt = !longPrompt },
                                        label = { Text(stringResource(R.string.long_prompt_chip)) },
                                    )
                                }
                            }
                            Text(
                                stringResource(R.string.extra_sizes_note),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                            // What the choice costs: each is one more UNet compile (host evidence only so far).
                            if (chosenVariants.count > 0) Text(
                                pluralStringResource(R.plurals.extra_sizes_cost, chosenVariants.count, chosenVariants.count),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }

                    if (report?.convertible == true && buildChoices.isNotEmpty()) {
                        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                            Text(stringResource(R.string.build_for_label), style = MaterialTheme.typography.labelMedium)
                            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                FilterChip(
                                    selected = buildTarget == null, onClick = { buildTargetId = "" },
                                    label = { Text(stringResource(R.string.build_for_this_phone, phoneArch ?: 0)) },
                                )
                                for (t in buildChoices) {
                                    FilterChip(
                                        selected = buildTarget == t, onClick = { buildTargetId = t.id },
                                        label = { Text(stringResource(t.labelRes)) },
                                    )
                                }
                            }
                            Text(
                                if (buildTarget == null) stringResource(R.string.build_for_note_phone)
                                else stringResource(R.string.build_for_note_target) +
                                    if (OldChip.isReady(context)) "" else
                                        " " + stringResource(R.string.build_for_note_download, OldChip.BUNDLE_MB),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }

                    if (report?.convertible == true) {
                        Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                            Text(stringResource(R.string.export_as_label), style = MaterialTheme.typography.labelMedium)
                            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                                FilterChip(
                                    selected = exportFormat == Converter.ExportFormat.ZIP,
                                    onClick = { exportFormatId = Converter.ExportFormat.ZIP.id },
                                    label = { Text(stringResource(R.string.export_as_zip)) },
                                )
                                FilterChip(
                                    selected = exportFormat == Converter.ExportFormat.FOLDER,
                                    onClick = { exportFormatId = Converter.ExportFormat.FOLDER.id },
                                    label = { Text(stringResource(R.string.export_as_folder)) },
                                )
                            }
                            Text(
                                stringResource(
                                    if (exportFormat == Converter.ExportFormat.FOLDER) R.string.export_as_folder_note
                                    else R.string.export_as_zip_note,
                                ),
                                style = MaterialTheme.typography.bodySmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }

                    OutlinedTextField(
                        value = modelName,
                        onValueChange = { editedName = it },
                        label = { Text(stringResource(R.string.model_name)) },
                        singleLine = true,
                        shape = RoundedCornerShape(12.dp),
                        isError = nameError != null,
                        supportingText = nameError?.let { { Text(stringResource(it)) } },
                        modifier = Modifier.fillMaxWidth(),
                    )

                    // Baking LoRAs in is the v1 route; Swap chooses them per render.
                    if (!asSwap) LoraList(loras) { loraPicker.launch("*/*") }

                    val inpaintByDiff = asInpaint && report?.model == CheckpointInfo.Model.SD15
                    val swap = asSwap && report?.model == CheckpointInfo.Model.SD15
                    val sdxlSwap = asSwap && report?.model == CheckpointInfo.Model.SDXL && sdxlSwapAvailable
                    val startConversion = {
                        val model = when {
                            inpaintByDiff -> CheckpointInfo.Model.SD15_INPAINT
                            swap -> CheckpointInfo.Model.SD15_SWAP
                            sdxlSwap -> CheckpointInfo.Model.SDXL_SWAP
                            else -> report!!.model
                        }
                        notifications.launch(Manifest.permission.POST_NOTIFICATIONS)
                        ConvertService.start(
                            context, picked!!, modelName, bakedLoras.map { it.first to it.third },
                            model = model, inpaintDiff = inpaintByDiff, clipSkip = clipSkip,
                            swapFeatures = when {
                                sdxlSwap -> sdxlSwapKept
                                swap && swapSupported.isNotEmpty() -> swapKept
                                else -> null
                            },
                            predictionType = predictionType.takeIf { predictionTypeOverridden }, target = buildTarget,
                            exportFormat = exportFormat,
                            // The service applies the same rule again (adb can start it directly).
                            sizes = if (model == CheckpointInfo.Model.SD15) chosenVariants.sizes else emptyList(),
                            longPrompt = model == CheckpointInfo.Model.SD15 && chosenVariants.longPrompt,
                        )
                    }

                    val disabledReason = convertDisabledReason(
                        nameError, report?.convertible, chipRefusal != null, sdxlRefusal, sdxlChipTooOld,
                    )
                    LaunchedEffect(disabledReason) {
                        Log.i(TAG, disabledReason?.let { "Convert disabled: $it" } ?: "Convert enabled")
                    }
                    val canConvert = report?.convertible == true && chipRefusal == null && !sdxlRefusal &&
                        !sdxlChipTooOld
                    if (CheckpointInfo.suggestsPcKit(report?.model, canConvert)) {
                        Text(
                            stringResource(R.string.sdxl_pc_kit_hint),
                            style = MaterialTheme.typography.bodySmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }

                    Button(
                        onClick = {
                            val tap = "model=${report?.model} target=${buildTarget?.id ?: "this phone"} " +
                                "inpaintByDiff=$inpaintByDiff swap=$swap sdxlSwap=$sdxlSwap " +
                                "sizes=${chosenVariants.sizes} longPrompt=${chosenVariants.longPrompt}"
                            // Not yet built on this phone (or only an older build's downloaded contexts).
                            val missing = !SdxlVae.isReady(context, buildTarget)
                            if (sdxlSwapInpaint && !SdxlInpaintDiff.isReady(context)) {
                                // Asked first: the 5.1 GB difference is the big download (the conversion
                                // fetches the VAE too if it is missing).
                                Log.i(TAG, "Convert tap: SDXL inpaint difference dialog ($tap)")
                                showInpaintDiffDialog = true
                            } else if (report?.model == CheckpointInfo.Model.SDXL && missing) {
                                Log.i(TAG, "Convert tap: SDXL VAE dialog ($tap)")
                                pendingConversionModel =
                                    if (sdxlSwap) CheckpointInfo.Model.SDXL_SWAP else CheckpointInfo.Model.SDXL
                                showVaeDownloadDialog = true
                            } else if ((inpaintByDiff || (swap && swapInpaint)) && !InpaintDiff.isReady(context)) {
                                Log.i(TAG, "Convert tap: SD1.5 inpaint difference dialog ($tap)")
                                showInpaintDiffDialog = true
                            } else {
                                Log.i(TAG, "Convert tap: start ($tap)")
                                startConversion()
                            }
                        },
                        enabled = nameError == null && canConvert,
                        modifier = Modifier.fillMaxWidth(),
                        shape = RoundedCornerShape(14.dp),
                    ) {
                        Text(
                            stringResource(R.string.convert),
                            style = MaterialTheme.typography.titleMedium,
                            fontWeight = FontWeight.Bold,
                            modifier = Modifier.padding(vertical = 4.dp),
                        )
                    }
                }

                if (showInpaintDiffDialog) {
                    AlertDialog(
                        onDismissRequest = { showInpaintDiffDialog = false },
                        title = { Text(stringResource(R.string.inpaint_diff_dialog_title)) },
                        text = {
                            Text(stringResource(
                                if (sdxlSwapInpaint) R.string.sdxl_inpaint_diff_dialog_message
                                else R.string.inpaint_diff_dialog_message,
                            ))
                        },
                        confirmButton = {
                            TextButton(onClick = {
                                showInpaintDiffDialog = false
                                notifications.launch(Manifest.permission.POST_NOTIFICATIONS)
                                if (sdxlSwapInpaint) {
                                    ConvertService.start(
                                        context, picked!!, modelName, model = CheckpointInfo.Model.SDXL_SWAP,
                                        swapFeatures = sdxlSwapKept,
                                        predictionType = predictionType.takeIf { predictionTypeOverridden }, target = buildTarget,
                                        exportFormat = exportFormat,
                                    )
                                } else if (swapInpaint) {
                                    ConvertService.start(
                                        context, picked!!, modelName, model = CheckpointInfo.Model.SD15_SWAP,
                                        clipSkip = clipSkip, swapFeatures = swapKept,
                                        predictionType = predictionType.takeIf { predictionTypeOverridden }, target = buildTarget,
                                        exportFormat = exportFormat,
                                    )
                                } else {
                                    ConvertService.start(
                                        context, picked!!, modelName, loras.map { it.first to it.third },
                                        model = CheckpointInfo.Model.SD15_INPAINT, inpaintDiff = true,
                                        clipSkip = clipSkip,
                                        predictionType = predictionType.takeIf { predictionTypeOverridden }, target = buildTarget,
                                        exportFormat = exportFormat,
                                    )
                                }
                            }) { Text(stringResource(R.string.inpaint_diff_dialog_confirm)) }
                        },
                        dismissButton = {
                            Row {
                                TextButton(onClick = {
                                    showInpaintDiffDialog = false
                                    inpaintDiffPicker.launch("*/*")
                                }) { Text(stringResource(R.string.inpaint_diff_dialog_import)) }
                                TextButton(onClick = { showInpaintDiffDialog = false }) {
                                    Text(stringResource(R.string.vae_download_dialog_cancel))
                                }
                            }
                        },
                    )
                }

                if (showVaeDownloadDialog) {
                    AlertDialog(
                        onDismissRequest = {
                            showVaeDownloadDialog = false
                            pendingConversionModel = null
                        },
                        title = { Text(stringResource(R.string.vae_download_dialog_title)) },
                        text = {
                            Text(stringResource(
                                R.string.vae_download_dialog_message,
                                "${SdxlVae.SOURCE_MB} MB", "${SdxlVae.BUILD_MINUTES} min",
                            ))
                        },
                        confirmButton = {
                            TextButton(onClick = {
                                showVaeDownloadDialog = false
                                notifications.launch(Manifest.permission.POST_NOTIFICATIONS)
                                val pending = pendingConversionModel
                                pendingConversionModel = null
                                if (pending != null) {
                                    // The pending model, not the report's: an SDXL Swap choice must
                                    // survive the VAE download prompt.
                                    ConvertService.start(
                                        context, picked!!, modelName,
                                        if (pending == CheckpointInfo.Model.SDXL_SWAP) emptyList()
                                        else loras.map { it.first to it.third },
                                        model = pending,
                                        swapFeatures = if (pending == CheckpointInfo.Model.SDXL_SWAP) sdxlSwapKept else null,
                                        predictionType = predictionType.takeIf { predictionTypeOverridden }, target = buildTarget,
                                        exportFormat = exportFormat,
                                    )
                                } else {
                                    ConvertService.downloadVae(context)
                                }
                            }) {
                                Text(stringResource(R.string.vae_download_dialog_confirm))
                            }
                        },
                        dismissButton = {
                            TextButton(onClick = {
                                showVaeDownloadDialog = false
                                pendingConversionModel = null
                            }) {
                                Text(stringResource(R.string.vae_download_dialog_cancel))
                            }
                        },
                    )
                }
            }
        }

        val log = when (val s = state) {
            is ConvertService.State.Running -> s.log.joinToString("\n")
            is ConvertService.State.Done -> s.log
            is ConvertService.State.Failed -> s.log
            ConvertService.State.Idle -> null
        }
        if (log != null) {
            val logScroll = rememberScrollState()
            var followLog by remember { mutableStateOf(true) }
            LaunchedEffect(logScroll.maxValue, followLog) {
                if (followLog) logScroll.scrollTo(logScroll.maxValue)
            }
            Card(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(16.dp),
                colors = CardDefaults.cardColors(
                    containerColor = Color(0xFF0F172A),
                ),
                border = BorderStroke(1.dp, Color(0xFF334155)),
            ) {
                Column(Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    Text(
                        stringResource(R.string.conversion_log),
                        modifier = Modifier.fillMaxWidth(),
                        style = MaterialTheme.typography.titleSmall,
                        fontWeight = FontWeight.SemiBold,
                        color = Color(0xFFE2E8F0),
                    )
                    FlowRow(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(8.dp, Alignment.End),
                        verticalArrangement = Arrangement.spacedBy(4.dp),
                    ) {
                        TextButton(onClick = {
                            val clipboard = context.getSystemService(ClipboardManager::class.java)
                            clipboard?.setPrimaryClip(ClipData.newPlainText("npuforge log", log))
                            Toast.makeText(context, R.string.log_copied, Toast.LENGTH_SHORT).show()
                        }) {
                            Text(
                                stringResource(R.string.copy_log),
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.primary,
                            )
                        }
                        TextButton(onClick = { followLog = !followLog }) {
                            Text(
                                stringResource(if (followLog) R.string.pause_scroll else R.string.follow_log),
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.primary,
                            )
                        }
                    }
                    SelectionContainer {
                        Text(
                            log.ifEmpty { stringResource(R.string.waiting_output) },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(220.dp)
                                .background(Color(0xFF020617), RoundedCornerShape(8.dp))
                                .padding(10.dp)
                                .verticalScroll(logScroll),
                            style = MaterialTheme.typography.bodySmall.copy(
                                fontFamily = FontFamily.Monospace,
                                color = Color(0xFF94A3B8),
                            ),
                        )
                    }
                }
            }
        }
    }
}

/** What the picked checkpoint contains, and what conversion will keep. */
@Composable
private fun CheckpointCard(r: CheckpointInfo.Report) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        shape = RoundedCornerShape(16.dp),
        colors = CardDefaults.cardColors(
            containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.5f),
        ),
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outline.copy(alpha = 0.25f)),
    ) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            FlowRow(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                Text(
                    pluralStringResource(R.plurals.inside_title, r.totalTensors, r.architecture, r.totalTensors),
                    modifier = Modifier.align(Alignment.CenterVertically),
                    style = MaterialTheme.typography.titleSmall,
                    fontWeight = FontWeight.SemiBold,
                )
                SuggestionChip(
                    onClick = {},
                    label = { Text(r.architecture, style = MaterialTheme.typography.labelSmall) },
                    colors = SuggestionChipDefaults.suggestionChipColors(
                        containerColor = MaterialTheme.colorScheme.primary.copy(alpha = 0.15f),
                        labelColor = MaterialTheme.colorScheme.primary,
                    ),
                    border = null,
                )
            }

            if (r.model == CheckpointInfo.Model.SD15_INPAINT && r.fatal == null) {
                Text(
                    stringResource(R.string.inpaint_note),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.primary,
                )
            }
            PartRow(stringResource(R.string.part_unet), r.unet)
            PartRow(stringResource(R.string.part_vae), r.vae)
            PartRow(stringResource(R.string.part_clip), r.clip)
            if (r.ema.present) {
                Text(
                    stringResource(R.string.part_ema, r.ema.tensors),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            if (r.dtypes.isNotEmpty()) {
                Text(
                    r.dtypes.entries.joinToString(", ") { "${it.value} x ${it.key}" },
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            r.fatal?.let {
                Text(
                    it,
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.error,
                )
            }
            if (r.fatal == null && r.missing.isNotEmpty()) {
                Text(
                    pluralStringResource(R.plurals.missing_title, r.missing.size, r.missing.size),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.error,
                )
                Text(
                    r.missing.take(3).joinToString(", "),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
}

@Composable
private fun PartRow(label: String, p: CheckpointInfo.Part) {
    val size = if (p.bytes > 0) " · ${p.bytes / 1_000_000} MB" else ""

    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(
            text = "$label$size",
            style = MaterialTheme.typography.bodyMedium,
            modifier = Modifier.weight(1f),
        )
        if (!p.present) {
            Text(
                text = stringResource(R.string.part_status_absent),
                style = MaterialTheme.typography.bodySmall,
                fontWeight = FontWeight.SemiBold,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

/**
 * Optional LoRAs, merged into the weights at conversion time.
 */
@Composable
private fun LoraList(
    loras: SnapshotStateList<Triple<Uri, String, Float>>,
    onAdd: () -> Unit,
) {
    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        if (loras.isNotEmpty()) {
            Text(
                stringResource(R.string.lora_adapters),
                style = MaterialTheme.typography.titleSmall,
                fontWeight = FontWeight.SemiBold,
            )
        }
        loras.forEachIndexed { i, (uri, name, strength) ->
            Card(
                modifier = Modifier.fillMaxWidth(),
                shape = RoundedCornerShape(12.dp),
                colors = CardDefaults.cardColors(
                    containerColor = MaterialTheme.colorScheme.surfaceVariant.copy(alpha = 0.35f),
                ),
            ) {
                Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        Text(
                            name,
                            style = MaterialTheme.typography.bodyMedium,
                            fontWeight = FontWeight.Medium,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.weight(1f),
                        )
                        SuggestionChip(
                            onClick = {},
                            label = { Text(stringResource(R.string.lora_weight, strength), style = MaterialTheme.typography.labelSmall) },
                            colors = SuggestionChipDefaults.suggestionChipColors(
                                containerColor = MaterialTheme.colorScheme.secondaryContainer,
                                labelColor = MaterialTheme.colorScheme.onSecondaryContainer,
                            ),
                            border = null,
                        )
                        TextButton(onClick = { loras.removeAt(i) }) {
                            Text(stringResource(R.string.remove), color = MaterialTheme.colorScheme.error)
                        }
                    }
                    Slider(
                        value = strength,
                        onValueChange = { loras[i] = Triple(uri, name, (it * 10).roundToInt() / 10f) },
                        valueRange = -1f..2f,
                        steps = 29,
                        modifier = Modifier.fillMaxWidth(),
                    )
                }
            }
        }
        OutlinedButton(
            onClick = onAdd,
            modifier = Modifier.fillMaxWidth(),
            shape = RoundedCornerShape(12.dp),
        ) {
            Text(stringResource(R.string.add_lora))
        }
        if (loras.isNotEmpty()) {
            Text(
                stringResource(R.string.lora_note),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

private fun displayName(context: Context, uri: Uri): String {
    context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
        val i = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
        if (i >= 0 && c.moveToFirst()) return c.getString(i)
    }
    return uri.lastPathSegment ?: "checkpoint"
}

@Composable
fun UtilityScreen() {
    val context = LocalContext.current
    var showLanguageMenu by remember { mutableStateOf(false) }
    val vaeNotFoundStr = stringResource(R.string.vae_not_found)
    val vaeExportedStr = stringResource(R.string.vae_exported)
    val importFailedStr = stringResource(R.string.import_failed)
    val vaeImportedStr = stringResource(R.string.vae_imported)
    val cacheClearedStr = stringResource(R.string.cache_cleared)
    val oldChipImportedStr = stringResource(R.string.oldchip_imported)
    val oldChipScope = rememberCoroutineScope()
    val oldChipSupported = remember { OldChip.supported(context) }
    var oldChipReady by remember { mutableStateOf(OldChip.isReady(context)) }
    var oldChipBusy by remember { mutableStateOf(false) }
    // The older-chip tools from a file, when their download (OldChip.BUNDLE_PATH) is
    // unreachable. Only the pinned file is accepted.
    val oldChipImport = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) oldChipScope.launch {
            oldChipBusy = true
            val error = try {
                withContext(Dispatchers.IO) { OldChip.import(context, uri) }
                null
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                e.message ?: e.javaClass.simpleName
            }
            oldChipBusy = false
            oldChipReady = OldChip.isReady(context)
            Toast.makeText(context, error ?: oldChipImportedStr, Toast.LENGTH_LONG).show()
        }
    }

    val exportLauncher = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { uri ->
        if (uri != null) {
            val vaeDir = File(context.filesDir, "vae_sdxl")
            val encoder = File(vaeDir, "vae_encoder.bin")
            val decoder = File(vaeDir, "vae_decoder.bin")
            if (!encoder.exists() || !decoder.exists()) {
                Toast.makeText(context, vaeNotFoundStr, Toast.LENGTH_SHORT).show()
                return@rememberLauncherForActivityResult
            }
            try {
                context.contentResolver.openOutputStream(uri)?.use { os ->
                    ZipOutputStream(os.buffered()).use { zip ->
                        zip.setLevel(Deflater.NO_COMPRESSION)
                        zip.putNextEntry(ZipEntry("vae_encoder.bin"))
                        encoder.inputStream().use { it.copyTo(zip) }
                        zip.closeEntry()
                        
                        zip.putNextEntry(ZipEntry("vae_decoder.bin"))
                        decoder.inputStream().use { it.copyTo(zip) }
                        zip.closeEntry()
                    }
                }
                Toast.makeText(context, vaeExportedStr, Toast.LENGTH_SHORT).show()
            } catch (_: Exception) {
                Toast.makeText(context, importFailedStr, Toast.LENGTH_SHORT).show()
            }
        }
    }

    val importLauncher = rememberLauncherForActivityResult(ActivityResultContracts.GetContent()) { uri ->
        if (uri != null) {
            try {
                val vaeDir = File(context.filesDir, "vae_sdxl").apply { mkdirs() }
                val imported = mutableSetOf<String>()
                context.contentResolver.openInputStream(uri)?.use { input ->
                    ZipInputStream(input.buffered()).use { zip ->
                        var entry = zip.nextEntry
                        while (entry != null) {
                            if (entry.name == "vae_encoder.bin" || entry.name == "vae_decoder.bin") {
                                val out = File(vaeDir, entry.name)
                                out.outputStream().use { zip.copyTo(it) }
                                imported += entry.name
                            }
                            entry = zip.nextEntry
                        }
                    }
                }
                // The user's own contexts: used as they are, not rebuilt.
                if (imported.size == 2) SdxlVae.markImported(context)
                // The picker accepts any file type, so a zip without the VAE is not a success.
                Toast.makeText(
                    context, if (imported.size == 2) vaeImportedStr else importFailedStr, Toast.LENGTH_SHORT,
                ).show()
            } catch (_: Exception) {
                Toast.makeText(context, importFailedStr, Toast.LENGTH_SHORT).show()
            }
        }
    }

    Column(
        modifier = Modifier
            .fillMaxWidth()
            .verticalScroll(rememberScrollState())
            .padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(32.dp),
    ) {
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
                stringResource(R.string.language),
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.SemiBold,
            )
            Text(
                "Change the application language",
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            
            Box {
                OutlinedButton(
                    onClick = { showLanguageMenu = true },
                    modifier = Modifier.padding(top = 8.dp)
                ) {
                    Text(stringResource(R.string.language))
                }
                DropdownMenu(
                    expanded = showLanguageMenu,
                    onDismissRequest = { showLanguageMenu = false },
                ) {
                    DropdownMenuItem(
                        text = { Text(stringResource(R.string.language_system)) },
                        onClick = {
                            showLanguageMenu = false
                            setAppLocale(context, null)
                        },
                    )
                    DropdownMenuItem(
                        text = { Text(stringResource(R.string.language_en)) },
                        onClick = {
                            showLanguageMenu = false
                            setAppLocale(context, "en")
                        },
                    )
                    DropdownMenuItem(
                        text = { Text(stringResource(R.string.language_ru)) },
                        onClick = {
                            showLanguageMenu = false
                            setAppLocale(context, "ru")
                        },
                    )
                    DropdownMenuItem(
                        text = { Text(stringResource(R.string.language_zh)) },
                        onClick = {
                            showLanguageMenu = false
                            setAppLocale(context, "zh-CN")
                        },
                    )
                }
            }
        }

        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            var source by remember { mutableStateOf(HfDownload.source(context)) }
            Text(
                stringResource(R.string.download_source_title),
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.SemiBold,
            )
            Text(
                stringResource(R.string.download_source_note),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            for ((option, label) in listOf(
                HfDownload.Source.HUGGING_FACE to R.string.source_huggingface,
                HfDownload.Source.MIRROR to R.string.source_mirror,
            )) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier
                        .fillMaxWidth()
                        .selectable(
                            selected = source == option,
                            role = Role.RadioButton,
                            onClick = {
                                source = option
                                HfDownload.setSource(context, option)
                            },
                        ),
                ) {
                    RadioButton(selected = source == option, onClick = null)
                    Text(stringResource(label), modifier = Modifier.padding(start = 8.dp))
                }
            }
        }

        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
                stringResource(R.string.utility_storage_title),
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.SemiBold,
            )
            Text(
                stringResource(R.string.utility_storage_desc),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            
            OutlinedButton(
                onClick = {
                    context.cacheDir.deleteRecursively()
                    context.codeCacheDir.deleteRecursively()
                    File(context.noBackupFilesDir, "conversion-work").deleteRecursively()
                    Toast.makeText(context, cacheClearedStr, Toast.LENGTH_SHORT).show()
                },
                modifier = Modifier.padding(top = 8.dp)
            ) {
                Text(stringResource(R.string.clear_cache))
            }
        }

        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
                stringResource(R.string.utility_vae_title),
                style = MaterialTheme.typography.titleLarge,
                fontWeight = FontWeight.SemiBold,
            )
            Text(
                stringResource(R.string.utility_vae_desc),
                style = MaterialTheme.typography.bodyMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )

            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.padding(top = 8.dp)
            ) {
                FilledTonalButton(
                    onClick = {
                        exportLauncher.launch("vae_sdxl.zip")
                    }
                ) {
                    Text(stringResource(R.string.export_vae))
                }
                FilledTonalButton(
                    onClick = {
                        importLauncher.launch("*/*")
                    }
                ) {
                    Text(stringResource(R.string.import_vae))
                }
            }
        }

        if (oldChipSupported) {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    stringResource(R.string.utility_oldchip_title),
                    style = MaterialTheme.typography.titleLarge,
                    fontWeight = FontWeight.SemiBold,
                )
                Text(
                    stringResource(R.string.utility_oldchip_desc, OldChip.BUNDLE_NAME, OldChip.BUNDLE_MB),
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Text(
                    stringResource(if (oldChipReady) R.string.oldchip_installed else R.string.oldchip_not_installed),
                    style = MaterialTheme.typography.bodySmall,
                    color = MaterialTheme.colorScheme.primary,
                )
                FilledTonalButton(
                    onClick = { oldChipImport.launch("*/*") },
                    enabled = !oldChipBusy,
                    modifier = Modifier.padding(top = 8.dp),
                ) {
                    Text(stringResource(if (oldChipBusy) R.string.oldchip_importing else R.string.import_oldchip))
                }
            }
        }
    }
}

/**
 * Pickers use GET_CONTENT rather than OPEN_DOCUMENT so the system picker also
 * lists file-manager apps (MiXplorer, Material Files, My Files). Their URIs are
 * usually not persistable, which is fine: a conversion copies its inputs as it
 * starts. A persistable grant is still taken when the provider offers one.
 */
private fun Context.keepReadAccess(uri: Uri) {
    try {
        contentResolver.takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION)
    } catch (_: SecurityException) {
    }
}
