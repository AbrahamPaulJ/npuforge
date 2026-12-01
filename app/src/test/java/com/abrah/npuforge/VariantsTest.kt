package com.abrah.npuforge

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * SD1.5 graph variants (notes/2026-12-01-sd15-512x768-231tok.md): which ones a conversion builds
 * ([Converter.chooseVariants]), what the export names them, and how `swap_features.json`
 * announces them ([Converter.manifestJson]).
 */
class VariantsTest {

    private val shipped = setOf("512x768", "768x512", "t231")

    private fun choose(
        sizes: List<String>,
        longPrompt: Boolean = false,
        model: CheckpointInfo.Model = CheckpointInfo.Model.SD15,
        available: Set<String> = shipped,
    ) = Converter.chooseVariants(model, sizes, longPrompt, available)

    @Test
    fun plainSd15GetsWhatItAsksForInCanonicalOrder() {
        val v = choose(listOf("768x512", "512x768", "512x768"), longPrompt = true)
        assertEquals(listOf("512x768", "768x512"), v.sizes)
        assertTrue(v.longPrompt)
        assertEquals(3, v.count)
    }

    @Test
    fun onlyPlainSd15GetsVariants() {
        for (model in CheckpointInfo.Model.entries.filter { it != CheckpointInfo.Model.SD15 }) {
            val v = choose(listOf("512x768", "768x512"), longPrompt = true, model = model)
            assertEquals("$model", Converter.Variants(), v)
            assertEquals(0, v.count)
        }
    }

    @Test
    fun sizesTheTemplateDoesNotShipAreDropped() {
        val v = choose(listOf("512x768", "768x512", "1024x1024", "768"), longPrompt = true, available = setOf("768x512"))
        assertEquals(listOf("768x512"), v.sizes)
        assertFalse("no t231.zst in this template", v.longPrompt)
        assertEquals(Converter.Variants(), choose(listOf("512x768"), longPrompt = true, available = emptySet()))
    }

    @Test
    fun aVariantNameIsNotASize() {
        // `t231` is the long-prompt lib, never a render size, even when asked for as one.
        assertEquals(emptyList<String>(), choose(listOf("t231")).sizes)
    }

    @Test
    fun sizesAndTheLongPromptAreSeparatePatchesNotOneGraph() {
        val v = choose(listOf("512x768"), longPrompt = true)
        assertEquals(listOf("512x768"), v.sizes)
        assertTrue(v.longPrompt)
        // No combined variant is ever chosen, even if a template shipped one.
        val withCombined = choose(listOf("512x768", "512x768_t231"), longPrompt = true, available = shipped + "512x768_t231")
        assertEquals(listOf("512x768"), withCombined.sizes)
    }

    @Test
    fun parseSizesReadsTheIntentExtra() {
        assertEquals(listOf("512x768", "768x512"), Converter.parseSizes(" 512x768, 768x512 ,"))
        assertEquals(emptyList<String>(), Converter.parseSizes(null))
        assertEquals(emptyList<String>(), Converter.parseSizes(""))
    }

    @Test
    fun variantsInReadsTheAssetListing() {
        assertEquals(shipped, Converter.variantsIn(arrayOf("512x768.zst", "768x512.zst", "t231.zst", "README", ".zst")))
        assertEquals(emptySet<String>(), Converter.variantsIn(null))
    }

    @Test
    fun patchNamesAreWhatNightmareLooksUp() {
        // Nightmare `Res.patchName`: "${width}x$height.patch" for a rectangle.
        assertEquals("512x768.patch", Converter.sizePatchName("512x768"))
        assertEquals("768x512.patch", Converter.sizePatchName("768x512"))
        assertEquals("231_masked.patch", Converter.LONG_PROMPT_PATCH)
        // Nightmare's RECT_PATCH / SQUARE_PATCH must not read the long-prompt patch as a size.
        assertFalse(Regex("""^(\d+)x(\d+)\.patch$""").matches(Converter.LONG_PROMPT_PATCH))
        assertFalse(Regex("""^(\d+)\.patch$""").matches(Converter.LONG_PROMPT_PATCH))
    }

    @Test
    fun variantEntriesSplitSizesFromTheLongPromptPatch() {
        val (sizes, long) = Converter.variantEntries(listOf("512x768.patch", "231_masked.patch", "768x512.patch"))
        assertEquals(listOf("512x768", "768x512"), sizes)
        assertEquals("231_masked.patch", long)
        val (none, noLong) = Converter.variantEntries(emptyList())
        assertEquals(emptyList<String>(), none)
        assertNull(noLong)
    }

    private fun plain(sizes: List<String> = emptyList(), longPrompt: String? = null) = Converter.manifestJson(
        CheckpointInfo.Model.SD15, emptyList(), "template", 77,
        CheckpointInfo.PredictionType.EPSILON, "npuforge x", "SM8750", sizes = sizes, longPromptPatch = longPrompt,
    )

    @Test
    fun manifestAnnouncesSizesAndTheLongPromptBeforeFeatures() {
        val m = plain(listOf("512x768", "768x512"), Converter.LONG_PROMPT_PATCH)
        val expected = "\"sizes\":[\"512x768\",\"768x512\"]," +
            "\"long_prompt\":{\"text_tokens\":231,\"chunk\":77,\"patch\":\"231_masked.patch\"," +
            "\"mask\":\"encoder_attention_mask\"},"
        assertTrue(m, m.contains("\"soc\":\"SM8750\",$expected\"detail\":{},\"features\":[]}"))
        // unet.bin itself stays the 77-token 512x512 graph.
        assertTrue(m.contains("\"text_tokens\":77,\"size\":512,"))
        assertTrue(m.indexOf("\"sizes\"") < m.indexOf("\"features\""))
        assertTrue(m.indexOf("\"long_prompt\"") < m.indexOf("\"features\""))
        assertTrue(m.endsWith("\"features\":[]}"))
    }

    @Test
    fun manifestWithoutVariantsIsUnchanged() {
        val m = plain()
        assertFalse(m.contains("\"sizes\""))
        assertFalse(m.contains("\"long_prompt\""))
        assertEquals(
            Converter.manifestJson(
                CheckpointInfo.Model.SD15, emptyList(), "template", 77,
                CheckpointInfo.PredictionType.EPSILON, "npuforge x", "SM8750",
            ),
            m,
        )
    }

    @Test
    fun eachKeyIsIndependent() {
        val sizesOnly = plain(listOf("768x512"))
        assertTrue(sizesOnly.contains("\"sizes\":[\"768x512\"],\"detail\""))
        assertFalse(sizesOnly.contains("long_prompt"))
        val longOnly = plain(longPrompt = Converter.LONG_PROMPT_PATCH)
        assertFalse(longOnly.contains("\"sizes\""))
        assertTrue(longOnly.contains("\"mask\":\"encoder_attention_mask\"},\"detail\""))
    }

    @Test
    fun manifestComesOutOfTheExportEntryNames() {
        // What `assemble` does: the entry names decide the manifest, so it can only name files the zip has.
        val (sizes, long) = Converter.variantEntries(listOf("768x512.patch", "231_masked.patch"))
        val m = plain(sizes, long)
        assertTrue(m.contains("\"sizes\":[\"768x512\"]"))
        assertTrue(m.contains("\"patch\":\"231_masked.patch\""))
    }
}
