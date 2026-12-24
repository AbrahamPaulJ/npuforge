package com.abrah.npuforge

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class PredictionTypeTest {
    @Test
    fun modelSpecValuesAreRecognised() {
        assertEquals(
            CheckpointInfo.PredictionType.V_PREDICTION,
            CheckpointInfo.PredictionType.fromMetadata("v"),
        )
        assertEquals(
            CheckpointInfo.PredictionType.EPSILON,
            CheckpointInfo.PredictionType.fromMetadata("epsilon"),
        )
    }

    @Test
    fun commonVPredictionSpellingIsRecognised() {
        assertEquals(
            CheckpointInfo.PredictionType.V_PREDICTION,
            CheckpointInfo.PredictionType.fromMetadata("v_prediction"),
        )
        assertEquals(
            CheckpointInfo.PredictionType.V_PREDICTION,
            CheckpointInfo.PredictionType.fromMetadata("V-Prediction"),
        )
    }

    @Test
    fun absentOrUnknownMetadataDoesNotGuess() {
        assertNull(CheckpointInfo.PredictionType.fromMetadata(null))
        assertNull(CheckpointInfo.PredictionType.fromMetadata("sample"))
    }

    private val v = CheckpointInfo.PredictionType.V_PREDICTION
    private val eps = CheckpointInfo.PredictionType.EPSILON
    private val metadata = CheckpointInfo.PredictionSource.METADATA
    private val key = CheckpointInfo.PredictionSource.V_PRED_KEY

    @Test
    fun theVPredTensorAloneMeansVPrediction() {
        // NoobAI-XL V-Pred 1.0 (header read 2026-12-24): __metadata__ holds only current_epoch and
        // global_step, and the weights hold the empty tensors v_pred and ztsnr. ComfyUI's SDXL
        // loader takes v-prediction from that tensor; this app took epsilon.
        assertEquals(v to key, CheckpointInfo.PredictionType.detect("", "", vPredKey = true))
        assertEquals(v to key, CheckpointInfo.PredictionType.detect(null, null, vPredKey = true))
    }

    @Test
    fun comfyUisPredictKeyIsRead() {
        // ComfyUI's checkpoint save writes modelspec.predict_key, not modelspec.prediction_type.
        assertEquals(v to metadata, CheckpointInfo.PredictionType.detect("", "v", vPredKey = true))
        assertEquals(eps to metadata, CheckpointInfo.PredictionType.detect("", "epsilon", vPredKey = false))
    }

    @Test
    fun aRecognisedFieldComesBeforeTheTensor() {
        // What was detected before stays as it was: the fields first, in their old order.
        assertEquals(eps to metadata, CheckpointInfo.PredictionType.detect("epsilon", "v", vPredKey = true))
        assertEquals(v to metadata, CheckpointInfo.PredictionType.detect("v_prediction", "epsilon", vPredKey = false))
        // An unrecognised value is skipped, not trusted.
        assertEquals(v to metadata, CheckpointInfo.PredictionType.detect("sample", "v", vPredKey = false))
        assertEquals(v to key, CheckpointInfo.PredictionType.detect("sample", "x0", vPredKey = true))
    }

    @Test
    fun aCheckpointThatSaysNothingIsNotGuessed() {
        assertNull(CheckpointInfo.PredictionType.detect(null, null, vPredKey = false))
        assertNull(CheckpointInfo.PredictionType.detect("", "", vPredKey = false))
        assertNull(CheckpointInfo.PredictionType.detect("sample", "x0", vPredKey = false))
    }

    @Test
    fun theHeaderReaderPassesBothFieldsAndTheTensor() {
        // inspectHeader needs Android's JSON classes, so its three lines are pinned by reading them.
        val source = java.io.File("src/main/java/com/abrah/npuforge/CheckpointInfo.kt").readText()
        val call = Regex("PredictionType\\.detect\\((.*?)\\n        \\)", RegexOption.DOT_MATCHES_ALL)
            .find(source)!!.groupValues[1]
        assertTrue(call, call.contains("optString(\"modelspec.prediction_type\")"))
        assertTrue(call, call.contains("optString(\"modelspec.predict_key\")"))
        assertTrue(call, call.contains("header.optJSONObject(\"v_pred\") != null"))
    }

    @Test
    fun onlyVPredictionExportsTheCompatibilityMarker() {
        assertTrue(
            Converter.V_PRED_MARKER in
                Converter.predictionMarkers(CheckpointInfo.PredictionType.V_PREDICTION),
        )
        assertFalse(
            Converter.V_PRED_MARKER in
                Converter.predictionMarkers(CheckpointInfo.PredictionType.EPSILON),
        )
    }
}
