package com.abrah.npuforge

import android.content.Context
import android.net.Uri
import org.json.JSONObject
import java.io.DataInputStream
import java.io.File
import java.io.InputStream

/**
 * What is actually inside a `.safetensors`, read before converting anything.
 *
 * A safetensors file begins with a little-endian u64 header length followed by a
 * JSON object naming every tensor, its dtype and shape. That header is a few
 * hundred KB at the front of the file, so this costs a short read over SAF — no
 * 2 GB copy, no native call, no waiting.
 *
 * Two jobs:
 *
 *  1. **Say what will and will not carry over.** A single-file SD1.5 checkpoint
 *     holds three models: the UNet (`model.diffusion_model.*`), the VAE
 *     (`first_stage_model.*`) and the text encoder (`cond_stage_model.*`).
 *     Both families convert all three components; SDXL has two text encoders.
 *  2. **Refuse what cannot work, early.** Each recipe names its exact tensors. If
 *     any is absent the conversion fails partway through; checking the header
 *     turns that into an instant, specific answer — and catches SD2 and
 *     diffusers-layout files, which otherwise look plausible right up until they
 *     do not.
 */
private val SD15_COMPONENTS = setOf(
    "clip_v2.mnn", "pos_emb.bin", "token_emb.bin", "tokenizer.json",
    "vae_encoder.bin", "vae_decoder.bin",
)

private val SDXL_COMPONENTS = setOf(
    "clip.mnn", "clip_2.mnn", "clip_2.mnn.weight", "tokenizer.json",
    "pos_emb.bin", "token_emb.bin", "pos_emb_2.bin", "token_emb_2.bin",
    "vae_encoder.bin", "vae_decoder.bin",
)

object CheckpointInfo {

    /**
     * How the diffusion UNet output must be interpreted by the runtime.
     *
     * This changes scheduler-side math, not QNN graph conversion. ModelSpec 1.0
     * writes `v` or `epsilon` in `modelspec.prediction_type`; a few exporters
     * instead copy diffusers' `v_prediction` spelling into the same field.
     */
    enum class PredictionType {
        EPSILON,
        V_PREDICTION;

        companion object {
            fun fromMetadata(value: String?): PredictionType? = when (
                value?.trim()?.lowercase()?.replace('-', '_')
            ) {
                "epsilon", "epsilon_prediction" -> EPSILON
                "v", "v_prediction" -> V_PREDICTION
                else -> null
            }

            /**
             * What a checkpoint says about its own prediction type and where, or null when it
             * says nothing (the caller then takes epsilon). In this order:
             * 1. [predictionType], the `modelspec.prediction_type` field (ModelSpec; kohya's
             *    sd-scripts write it);
             * 2. [predictKey], the `modelspec.predict_key` field that ComfyUI's checkpoint save
             *    writes instead;
             * 3. [vPredKey]: a tensor named `v_pred` among the weights. ComfyUI writes this empty
             *    tensor for a v-prediction model, and its SDXL loader reads it as the only sign.
             *
             * ⚠ NoobAI-XL V-Pred 1.0 has the tensor and neither field (its header, 2026-12-24),
             * so with the first field alone it converted as epsilon unless the user knew to
             * change the choice: an hour's SDXL conversion for an export with broken images.
             * A field with an unrecognised value is skipped, as before.
             */
            fun detect(
                predictionType: String?, predictKey: String?, vPredKey: Boolean,
            ): Pair<PredictionType, PredictionSource>? =
                (fromMetadata(predictionType) ?: fromMetadata(predictKey))?.let { it to PredictionSource.METADATA }
                    ?: if (vPredKey) V_PREDICTION to PredictionSource.V_PRED_KEY else null
        }
    }

    /** Where a checkpoint states its prediction type ([PredictionType.detect]). */
    enum class PredictionSource { METADATA, V_PRED_KEY }

    enum class Model(
        val templateDirectory: String,
        val componentDirectory: String,
        val components: Set<String>,
    ) {
        SD15("template", "components_sd15", SD15_COMPONENTS),
        /**
         * A 9-channel SD1.5 inpainting UNet (`conv_in` takes latent, mask and
         * masked-image latent). Only the UNet graph differs; CLIP and both VAE
         * components are the SD1.5 ones.
         */
        SD15_INPAINT("template_inpaint", "components_sd15", SD15_COMPONENTS),
        /**
         * "SD1.5 Swap": a plain SD1.5 checkpoint converted into the template whose
         * LoRA (rank <= 64) and ControlNet residuals are graph INPUTS, so the
         * importing app swaps them per render (docs/SD15-LORA-CN-TEMPLATE.md).
         * Never detected from a header: the checkpoint validates as [SD15].
         */
        SD15_SWAP("template_swap", "components_sd15", SD15_COMPONENTS),
        SDXL("template_sdxl", "components_sdxl", SDXL_COMPONENTS),
        /**
         * "SDXL Swap": a plain SDXL checkpoint converted into the SDXL Swap v2 template
         * (docs/SDXL-SWAP-TEMPLATE.md §7c): a 462-token (6-chunk) SDXL UNet whose chosen features
         * (LoRA, ControlNet, IP-Adapter, inpaint) are graph inputs; every other feature is left out
         * of the compile. Rendering it needs the generating app's SDXL Swap v2 support. Same tensors
         * and components as [SDXL]. Never detected from a header: the checkpoint validates as [SDXL].
         */
        SDXL_SWAP("template_sdxl_swap", "components_sdxl", SDXL_COMPONENTS);

        /** Both SDXL families: two text encoders, the downloaded VAE contexts, no clip skip. */
        val isSdxl: Boolean get() = this == SDXL || this == SDXL_SWAP
    }

    /**
     * Whether the convert screen points to the PC kit (docs/PC.md): for an SDXL checkpoint this phone
     * can convert ([canConvert]), because that writes about 0.3 TB to its storage (docs/LIMITS.md).
     * A hint only; it never holds the conversion back.
     */
    fun suggestsPcKit(model: Model?, canConvert: Boolean): Boolean = canConvert && model?.isSdxl == true

    private const val UNET = "model.diffusion_model."
    private const val VAE = "first_stage_model."
    private const val CLIP = "cond_stage_model."
    private const val SDXL_CLIP = "conditioner.embedders."
    private const val EMA = "model_ema."

    data class Part(val present: Boolean, val tensors: Int, val bytes: Long)

    data class Report(
        val unet: Part,
        val vae: Part,
        val clip: Part,
        val ema: Part,
        val totalTensors: Int,
        val dtypes: Map<String, Int>,
        /** Empty when every tensor the recipe needs is present. */
        val missing: List<String>,
        val architecture: String,
        val model: Model,
        /** Null when the checkpoint does not state its prediction type ([PredictionType.detect]). */
        val predictionType: PredictionType?,
        val fatal: String? = null,
        /** Where [predictionType] was read; null with it. */
        val predictionSource: PredictionSource? = null,
    ) {
        val convertible: Boolean get() = fatal == null && missing.isEmpty()
    }

    /**
     * Why an SDXL UNet cannot convert because of its conv_in width, or null when it can.
     * Every SDXL template (plain and Swap) maps a 4-channel conv_in; a 9-channel inpainting
     * UNet otherwise reached tplconv and stopped on "unet_conv_in_a_weight: source size or
     * permutation rank mismatch" (TG-040). [convInChannels] is -1 when the shape is unknown,
     * which the template's own checks then report. pc/npuforge_pc.py plan() uses the same text.
     */
    internal fun convInRefusal(isSdxl: Boolean, convInChannels: Long): String? =
        if (!isSdxl || convInChannels == 4L || convInChannels < 0) null
        else if (convInChannels == 9L) "This is a 9-channel SDXL inpainting checkpoint. npuforge converts " +
            "SDXL checkpoints with a 4-channel UNet input only: convert the regular (non-inpainting) " +
            "version of this model, and inpaint with it in the generating app."
        else "This SDXL UNet takes $convInChannels input channels; npuforge converts SDXL checkpoints " +
            "with a 4-channel UNet input only."

    /**
     * Why a file shorter than its header describes (a download that stopped) cannot convert, or
     * null. Without it the text encoders, and for SDXL the VAE, were built before tplconv stopped
     * on the first tensor that was not there. A null or zero [fileBytes] is a size the document
     * provider did not give. pc/npuforge_pc.py truncation_refusal() uses the same text.
     */
    internal fun truncationRefusal(fileBytes: Long?, headerBytes: Long, dataEnd: Long): String? {
        val need = 8 + headerBytes + dataEnd
        if (fileBytes == null || fileBytes <= 0 || fileBytes >= need) return null
        return "This checkpoint file is incomplete (${fileBytes / 1_000_000} of " +
            "${(need + 999_999) / 1_000_000} MB): download or copy it again."
    }

    /**
     * Reads the header only: an 8-byte length then that many bytes of JSON. With [fileBytes], the
     * size of the whole file, one that is cut off is refused ([truncationRefusal]).
     */
    private fun readHeader(input: InputStream, fileBytes: Long? = null): JSONObject {
        val d = DataInputStream(input.buffered(1 shl 16))
        val raw = ByteArray(8).also { d.readFully(it) }
        var len = 0L
        for (i in 7 downTo 0) len = (len shl 8) or (raw[i].toLong() and 0xff)
        if (len <= 0 || len > 100L * 1024 * 1024) {
            throw Converter.Failure("this does not look like a .safetensors file")
        }
        truncationRefusal(fileBytes, len, 0)?.let { throw Converter.Failure(it) }
        val json = ByteArray(len.toInt()).also { d.readFully(it) }
        val header = JSONObject(String(json, Charsets.UTF_8))
        if (fileBytes != null) {
            var dataEnd = 0L
            for (key in header.keys()) {
                val offsets = header.optJSONObject(key)?.optJSONArray("data_offsets") ?: continue
                dataEnd = maxOf(dataEnd, offsets.optLong(1))
            }
            truncationRefusal(fileBytes, len, dataEnd)?.let { throw Converter.Failure(it) }
        }
        return header
    }

    /**
     * The names a LoRA's header gives it (`ss_output_name`, `modelspec.title`), for
     * [SpeedLora.recipeFor]; empty when it has none or is not readable.
     */
    fun loraNames(file: File): List<String> = runCatching {
        val meta = file.inputStream().use { readHeader(it) }.optJSONObject("__metadata__")
            ?: return emptyList()
        listOf("ss_output_name", "modelspec.title").mapNotNull { key -> meta.optString(key).takeIf { it.isNotBlank() } }
    }.getOrDefault(emptyList())

    /**
     * Where the SD1.5 text-encoder recipe comes from. Clip skip 2 (11 layers,
     * then the final LayerNorm) is the long-standing default; clip skip 1 is a
     * separate 12-layer recipe in `clip_skip1/` (docs/CLIP-COMPONENTS.md).
     * SDXL has no choice.
     */
    fun clipDirectory(model: Model, clipSkip: Int): String =
        if (!model.isSdxl && clipSkip == 1) "${model.componentDirectory}/clip_skip1"
        else model.componentDirectory

    fun inspect(context: Context, uri: Uri): Report {
        val size = Converter.documentSize(context, uri)
        val header = context.contentResolver.openInputStream(uri)?.use { readHeader(it, size) }
            ?: throw Converter.Failure("cannot open the selected file")
        return inspectHeader(context, header)
    }

    /** Rechecks the imported file, including conversions started outside the UI. */
    fun validate(context: Context, file: File, expectedModel: Model, clipSkip: Int = 2): Report {
        val report = file.inputStream().use {
            inspectHeader(context, readHeader(it, file.length()), clipDirectory(expectedModel, clipSkip))
        }
        if (report.model != expectedModel) {
            throw Converter.Failure("The checkpoint is ${report.model.name}, not ${expectedModel.name}.")
        }
        report.fatal?.let { throw Converter.Failure(it) }
        if (report.missing.isNotEmpty()) {
            throw Converter.Failure(
                "Required checkpoint tensors are missing: ${report.missing.take(3).joinToString()}",
            )
        }
        return report
    }

    private fun inspectHeader(context: Context, header: JSONObject, clipDirectory: String? = null): Report {
        val metadata = header.optJSONObject("__metadata__")
        val prediction = PredictionType.detect(
            metadata?.optString("modelspec.prediction_type"),
            metadata?.optString("modelspec.predict_key"),
            header.optJSONObject("v_pred") != null,
        )
        var unetN = 0; var unetB = 0L
        var vaeN = 0; var vaeB = 0L
        var clipN = 0; var clipB = 0L
        var emaN = 0; var emaB = 0L
        var sdxlClip = false
        val dtypes = mutableMapOf<String, Int>()
        val names = HashSet<String>(header.length() * 2)

        for (key in header.keys()) {
            if (key == "__metadata__") continue
            val o = header.optJSONObject(key) ?: continue
            names.add(key)
            val offs = o.optJSONArray("data_offsets")
            val size = if (offs != null && offs.length() == 2) {
                offs.getLong(1) - offs.getLong(0)
            } else 0L
            val dt = o.optString("dtype", "?")
            dtypes[dt] = (dtypes[dt] ?: 0) + 1
            when {
                key.startsWith(EMA) -> { emaN++; emaB += size }
                key.startsWith(UNET) -> { unetN++; unetB += size }
                key.startsWith(VAE) -> { vaeN++; vaeB += size }
                key.startsWith(CLIP) -> { clipN++; clipB += size }
                key.startsWith(SDXL_CLIP) -> { sdxlClip = true; clipN++; clipB += size }
            }
        }

        // An inpainting UNet widens conv_in from 4 to 9 input channels
        // (latent | mask | masked-image latent); nothing else in the key set moves.
        val convInChannels = header.optJSONObject("${UNET}input_blocks.0.0.weight")
            ?.optJSONArray("shape")?.optLong(1, -1) ?: -1L
        val model = when {
            sdxlClip || "${UNET}label_emb.0.0.weight" in names -> Model.SDXL
            convInChannels == 9L -> Model.SD15_INPAINT
            else -> Model.SD15
        }
        val unetRequired = try {
            context.assets.open("${model.templateDirectory}/sources.txt").use {
                it.bufferedReader().readLines().filter(String::isNotBlank)
            }
        } catch (e: java.io.IOException) {
            throw Converter.Failure(
                "This app build has no ${model.name} UNet template (${model.templateDirectory}/). " +
                    "Rebuild with the template assets described in docs/BUILD.md.",
            )
        }
        val required = unetRequired.toMutableSet()
        var invalid: String? = null
        for (name in unetRequired) {
            val tensor = header.optJSONObject(name) ?: continue
            // F64 is read as float32 by tplconv and componentconv (docs/LIMITS.md, supported inputs).
            if (tensor.optString("dtype") !in setOf("F16", "F32", "BF16", "F64") && invalid == null) {
                invalid = "$name has unsupported dtype ${tensor.optString("dtype")}; expected F16, F32, BF16 or F64."
            }
        }
        val clipManifest = "${clipDirectory ?: model.componentDirectory}/clip_requirements.json"
        val manifests = if (model.isSdxl) {
            listOf(clipManifest)
        } else {
            listOf(
                clipManifest,
                "${model.componentDirectory}/vae_encoder/requirements.json",
                "${model.componentDirectory}/vae_decoder/requirements.json",
            )
        }
        for (manifest in manifests) {
            val specification = try {
                context.assets.open(manifest).use {
                    JSONObject(it.bufferedReader().readText()).getJSONArray("tensors")
                }
            } catch (e: Exception) {
                throw Converter.Failure(
                    "This app build is missing valid ${model.name} conversion assets ($manifest). " +
                        "Rebuild with the complete component assets. ${e.message.orEmpty()}",
                )
            }
            if (specification.length() == 0) {
                throw Converter.Failure("This app build has an empty ${model.name} component manifest: $manifest")
            }
            for (index in 0 until specification.length()) {
                val requirement = specification.getJSONObject(index)
                val name = requirement.getString("name")
                required.add(name)
                val tensor = header.optJSONObject(name) ?: continue
                val shape = requirement.getJSONArray("shape")
                val actual = tensor.optJSONArray("shape")
                val matches = actual != null && actual.length() == shape.length() &&
                    (0 until shape.length()).all { actual.optLong(it, -1) == shape.getLong(it) }
                val dtypes = requirement.getJSONArray("dtypes")
                val dtype = tensor.optString("dtype")
                if (!matches && invalid == null) {
                    invalid = "$name has shape $actual; expected $shape."
                } else if ((0 until dtypes.length()).none { dtypes.getString(it) == dtype } && dtype != "F64" &&
                    invalid == null
                ) {
                    invalid = "$name has unsupported dtype $dtype; expected $dtypes."
                }
            }
        }
        val missing = required.filterNot { it in names }

        // Report the specific architecture problem before missing tensor names.
        val fatal = when {
            unetN == 0 && names.any { it.startsWith("down_blocks.") || it.startsWith("mid_block.") } ->
                "This is a diffusers-layout folder file, not a single-file checkpoint."
            unetRequired.none { it in names } && unetN > 0 ->
                "This UNet does not match the SD1.5 or SDXL template."
            unetN == 0 ->
                "No UNet found (no model.diffusion_model.* tensors)."
            else -> convInRefusal(model.isSdxl, convInChannels) ?: invalid
        }

        val arch = when {
            model == Model.SDXL && convInChannels == 9L -> "SDXL inpainting"
            model == Model.SDXL -> "SDXL"
            fatal != null -> "unrecognised"
            model == Model.SD15_INPAINT -> if (missing.isEmpty()) "SD 1.5 inpainting" else "SD 1.5 inpainting variant"
            missing.isEmpty() -> "SD 1.5"
            else -> "SD 1.5 variant"
        }

        return Report(
            unet = Part(unetN > 0, unetN, unetB),
            vae = Part(vaeN > 0, vaeN, vaeB),
            clip = Part(clipN > 0, clipN, clipB),
            ema = Part(emaN > 0, emaN, emaB),
            totalTensors = names.size,
            dtypes = dtypes,
            missing = missing,
            architecture = arch,
            model = model,
            predictionType = prediction?.first,
            fatal = fatal,
            predictionSource = prediction?.second,
        )
    }
}
