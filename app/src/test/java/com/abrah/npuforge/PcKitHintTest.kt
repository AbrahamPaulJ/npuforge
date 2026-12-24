package com.abrah.npuforge

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** [CheckpointInfo.suggestsPcKit]: which checkpoints get the PC kit hint above Convert. */
class PcKitHintTest {
    @Test
    fun onlySdxlThatThisPhoneCanConvertGetsTheHint() {
        for (model in CheckpointInfo.Model.entries) {
            val sdxl = model == CheckpointInfo.Model.SDXL || model == CheckpointInfo.Model.SDXL_SWAP
            assertTrue(model.name, CheckpointInfo.suggestsPcKit(model, canConvert = true) == sdxl)
            // Convert is off (unsupported chip, missing tensors): the refusal says why, no hint.
            assertFalse(model.name, CheckpointInfo.suggestsPcKit(model, canConvert = false))
        }
        // No checkpoint picked yet.
        assertFalse(CheckpointInfo.suggestsPcKit(null, canConvert = true))
    }
}
