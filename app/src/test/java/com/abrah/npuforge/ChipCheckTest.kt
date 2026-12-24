package com.abrah.npuforge

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * [OldChip.unsupportedChip]: which phones are refused before a conversion starts, and
 * [Converter.deviceCreationFailure]: the readable message for a compile that could not open the NPU.
 */
class ChipCheckTest {

    @Test
    fun theSnapdragon888IsRefusedByName() {
        // The field report of 2026-11-30: SM8350, HTP v68, failed late at the compile.
        val chip = OldChip.unsupportedChip("SM8350")
        assertNotNull(chip)
        assertEquals(68, chip!!.arch)
        assertEquals("Snapdragon 888, SM8350, NPU v68", chip.label)
    }

    @Test
    fun everyKnownV68AndV66ChipIsRefused() {
        for (id in listOf("SM8350", "SM8350P", "SM8325", "SM7325", "SM7350", "SM7315")) {
            assertEquals(id, 68, OldChip.unsupportedChip(id)?.arch)
        }
        for (id in listOf("SM8250", "SM7250", "SM7225", "SM6350", "SM6225", "SM4350", "SM6375", "SM4250", "SM6115")) {
            assertEquals(id, 66, OldChip.unsupportedChip(id)?.arch)
        }
        // A chip the source table names only by its id has no marketing name in the label.
        assertEquals("SM8325, NPU v68", OldChip.unsupportedChip("SM8325")!!.label)
    }

    @Test
    fun supportedChipsAreAllowed() {
        for (id in listOf("SM8450", "SM8475", "SM8550", "SM8635", "SM8735", "SM8650", "SM8750", "SM8850")) {
            assertNull(id, OldChip.unsupportedChip(id))
        }
    }

    @Test
    fun chipsThisBuildDoesNotKnowStayAllowed() {
        // 7 Gen 1 / 7+ Gen 2 (v69 per QAIRT, not in archOf), 7 Gen 3, three chips without
        // FP16 (SD1.5 through the integer VAE, OldChipTest), non-Qualcomm ids, blank.
        for (id in listOf("SM7450", "SM7475", "SM7550", "SM7635", "SM7675", "SM7750", "SM4450", "MT6989", "Tensor G4", "", "unknown")) {
            assertNull(id, OldChip.unsupportedChip(id))
        }
    }

    @Test
    fun theSocModelIsNormalised() {
        assertEquals("SM8350", OldChip.unsupportedChip(" sm8350 ")?.socModel)
    }

    @Test
    fun theKnownOldListAndTheSupportedArchsDoNotOverlap() {
        // The oldest supported arch is the oldest build target and the oldest arch archOf knows.
        assertEquals(OldChip.Target.entries.minOf { it.arch }, OldChip.MIN_ARCH)
        for (id in listOf("SM8450", "SM8475", "SM8550", "SM8635", "SM8735", "SM8650", "SM8750", "SM8850")) {
            assertTrue(id, OldChip.archOf(id)!! >= OldChip.MIN_ARCH)
        }
        for (id in OldChip.tooOldIds) {
            assertNull(id, OldChip.archOf(id))
            assertTrue(id, OldChip.unsupportedChip(id)!!.arch < OldChip.MIN_ARCH)
        }
    }

    private val log = "QnnDsp <E> Failed to load skel, error: 4000\nQnnDsp <E> Device Creation failure\n"

    @Test
    fun deviceCreationFailureNamesAKnownOldChip() {
        val message = Converter.deviceCreationFailure(log, "SM8350", "libqnncontextgen.so failed (rc 11) ")
        assertNotNull(message)
        assertTrue(message!!, "Snapdragon 888, SM8350, NPU v68" in message)
        assertTrue(message, "older than conversion supports" in message)
        assertTrue(message, "Snapdragon 8 Gen 1" in message)
        // The original failure stays visible.
        assertTrue(message, "libqnncontextgen.so failed (rc 11)" in message)
        assertTrue(message, "Device Creation failure" in message)
    }

    @Test
    fun deviceCreationFailureOnAnotherChipGivesBothLikelyCauses() {
        val message = Converter.deviceCreationFailure(log, "SM7450", "libqnncontextgen.so failed (rc 11) ")!!
        assertTrue(message, "(SM7450)" in message)
        assertTrue(message, "does not support" in message)
        assertTrue(message, "vendor DSP libraries" in message)
        assertTrue(Converter.deviceCreationFailure(log, "", "")!!.contains("(unknown chip)"))
    }

    @Test
    fun otherCompileFailuresAreLeftAlone() {
        assertNull(Converter.deviceCreationFailure("Graph finalize failed\n", "SM8350", "rc 1"))
        assertNull(Converter.deviceCreationFailure("", "SM8650", ""))
    }

    @Test
    fun noMessageUsesAnEmDash() {
        val texts = listOfNotNull(
            Converter.deviceCreationFailure(log, "SM8350", "x"),
            Converter.deviceCreationFailure(log, "SM7450", "x"),
        ) + OldChip.tooOldIds.map { OldChip.unsupportedChip(it)!!.label }
        for (t in texts) assertFalse(t, '\u2014' in t)
    }
}
