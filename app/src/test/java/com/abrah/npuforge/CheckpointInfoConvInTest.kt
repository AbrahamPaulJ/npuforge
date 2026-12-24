package com.abrah.npuforge

import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * [CheckpointInfo.convInRefusal]: an SDXL UNet whose conv_in is not 4 channels wide is refused
 * at inspection (TG-040), instead of failing in tplconv with a size mismatch. Same text as
 * pc/npuforge_pc.py plan() (tests/test_pc_plan.py).
 */
class CheckpointInfoConvInTest {

    @Test
    fun aNineChannelSdxlCheckpointGetsTheInpaintingMessage() {
        val message = CheckpointInfo.convInRefusal(isSdxl = true, convInChannels = 9L)
        assertTrue(message.orEmpty(), message.orEmpty().contains("9-channel SDXL inpainting checkpoint"))
    }

    @Test
    fun anotherSdxlWidthNamesItsChannelCount() {
        val message = CheckpointInfo.convInRefusal(isSdxl = true, convInChannels = 8L)
        assertTrue(message.orEmpty(), message.orEmpty().contains("takes 8 input channels"))
    }

    @Test
    fun fourChannelsUnknownShapesAndSd15AreNotRefusedHere() {
        assertNull(CheckpointInfo.convInRefusal(isSdxl = true, convInChannels = 4L))
        assertNull(CheckpointInfo.convInRefusal(isSdxl = true, convInChannels = -1L))
        assertNull(CheckpointInfo.convInRefusal(isSdxl = false, convInChannels = 9L))
        assertNull(CheckpointInfo.convInRefusal(isSdxl = false, convInChannels = 4L))
    }
}
