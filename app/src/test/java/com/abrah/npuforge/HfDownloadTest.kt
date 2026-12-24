package com.abrah.npuforge

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * [HfDownload.have]: what a download does with the `.part` file it finds. A complete one (the
 * app stopped, or Cancel tapped, during the SHA-256 check that follows the last byte) was resumed
 * with a Range past the end, which is HTTP 416 from every host: six attempts, a failure that said
 * "Progress is kept; retry", and the same again on every retry.
 */
class HfDownloadTest {
    private val size = 334_641_162L // the SDXL VAE source

    @Test
    fun aCompletePartIsNotRequestedAgain() {
        assertEquals(HfDownload.Have.COMPLETE, HfDownload.have(size, size))
    }

    @Test
    fun aPartialOrMissingPartIsResumed() {
        assertEquals(HfDownload.Have.RESUME, HfDownload.have(0, size))
        assertEquals(HfDownload.Have.RESUME, HfDownload.have(size - 1, size))
    }

    @Test
    fun aPartLongerThanTheFileStartsAgain() {
        // Its Range is past the end too, so it could never be told apart from a complete one by
        // the server's answer.
        assertEquals(HfDownload.Have.RESTART, HfDownload.have(size + 1, size))
    }

    @Test
    fun withoutAnExpectedSizeTheServerDecides() {
        // fetchOnce deletes the part on HTTP 416 itself when the size is unknown.
        assertEquals(HfDownload.Have.RESUME, HfDownload.have(0, null))
        assertEquals(HfDownload.Have.RESUME, HfDownload.have(size, null))
    }

    @Test
    fun fetchAsksBeforeEveryRequest() {
        // fetch needs a Context (the chosen source), so its use of the rule is pinned by reading it:
        // inside the retry loop, before the host of the attempt is taken.
        val source = File("src/main/java/com/abrah/npuforge/HfDownload.kt").readText()
        val loop = source.substringAfter("suspend fun fetch(").substringAfter("while (true) {")
        val rule = loop.indexOf("when (have(part.length(), expectedSize))")
        assertTrue(rule >= 0)
        assertTrue(rule < loop.indexOf("hosts[attempt++ % hosts.size]"))
        assertTrue(loop.substring(rule).contains("Have.COMPLETE -> return part"))
        assertTrue(loop.substring(rule).contains("Have.RESTART -> part.delete()"))
    }

    @Test
    fun everyCallerThatPinsASizePassesIt() {
        // The rule only works for callers that give the size: all three do.
        val sources = File("src/main/java/com/abrah/npuforge")
        for ((name, call) in listOf(
            "SdxlVae.kt" to "HfDownload.fetch(context, PATH, part, SIZE,",
            "OldChip.kt" to "HfDownload.fetch(context, BUNDLE_PATH, zip, BUNDLE_SIZE,",
            "InpaintDiff.kt" to "HfDownload.fetch(context, PATH, tmp, SIZE,",
        )) {
            assertTrue(name, File(sources, name).readText().contains(call))
        }
    }
}
