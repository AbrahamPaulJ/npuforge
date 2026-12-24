package com.abrah.npuforge

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * [CheckpointInfo.truncationRefusal]: a checkpoint whose download stopped is refused when it is
 * picked, not after its text encoders were built. Same text as pc/npuforge_pc.py
 * truncation_refusal() (tests/test_pc_truncated.py).
 */
class CheckpointInfoTruncatedTest {

    @Test
    fun aCutOffFileIsRefusedWithBothSizes() {
        assertEquals(
            "This checkpoint file is incomplete (3120 of 6939 MB): download or copy it again.",
            CheckpointInfo.truncationRefusal(3_120_500_000L, 300_000L, 6_937_740_674L),
        )
        // One byte short.
        assertTrue(CheckpointInfo.truncationRefusal(1107L, 100L, 1000L) != null)
    }

    @Test
    fun aWholeFileAndAnUnknownSizeAreNot() {
        assertNull(CheckpointInfo.truncationRefusal(1108L, 100L, 1000L))
        assertNull(CheckpointInfo.truncationRefusal(5000L, 100L, 1000L))
        assertNull(CheckpointInfo.truncationRefusal(null, 100L, 1000L))
        assertNull(CheckpointInfo.truncationRefusal(0L, 100L, 1000L))
    }

    @Test
    fun bothReadersPassTheSize() {
        // inspect and validate need a Context, so their calls are pinned by reading them.
        val source = java.io.File("src/main/java/com/abrah/npuforge/CheckpointInfo.kt").readText()
        assertTrue(source.contains("readHeader(it, size)"))
        assertTrue(source.contains("readHeader(it, file.length())"))
    }

    @Test
    fun theSummaryNamesAVPredictionReadFromTheFile() {
        val source = java.io.File("src/main/java/com/abrah/npuforge/ConvertService.kt").readText()
        val detected = source.indexOf("val predictionType = requestedPredictionType ?: checkpointReport.predictionType")
        val named = source.indexOf("config = describe(predictionType == CheckpointInfo.PredictionType.V_PREDICTION)")
        assertTrue(detected in 0 until named)
    }
}
