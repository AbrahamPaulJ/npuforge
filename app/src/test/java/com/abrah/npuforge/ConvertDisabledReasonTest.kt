package com.abrah.npuforge

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/**
 * [convertDisabledReason]: the reason the log gives for a disabled Convert button, the same test
 * as the button's `enabled` (a name error, no inspected checkpoint, a checkpoint that cannot be
 * converted, a refused chip, SDXL on a chip without fp16), checked in that order.
 */
class ConvertDisabledReasonTest {

    private companion object {
        // Any string resource id; the reason does not depend on which name error it is.
        const val NAME_ERROR = 0x7f120001
    }

    @Test
    fun aConvertibleCheckpointWithAGoodNameOnASupportedChipIsEnabled() {
        assertNull(convertDisabledReason(nameError = null, convertible = true, chipRefused = false, sdxlRefused = false))
    }

    @Test
    fun eachDisabledCaseIsNamed() {
        assertEquals("model name", convertDisabledReason(NAME_ERROR, true, false, false))
        // After the Activity is recreated the form is restored but the report is not, until the
        // inspect finishes: the suspected cause of the Convert tap that did nothing.
        assertEquals("checkpoint not inspected yet", convertDisabledReason(null, null, false, false))
        assertEquals("checkpoint not convertible", convertDisabledReason(null, false, false, false))
        assertEquals("chip refused", convertDisabledReason(null, true, true, false))
        assertEquals("SDXL refused: no fp16", convertDisabledReason(null, true, false, true))
    }

    @Test
    fun theFirstReasonWins() {
        assertEquals("model name", convertDisabledReason(NAME_ERROR, null, true, true))
        assertEquals("checkpoint not inspected yet", convertDisabledReason(null, null, true, true))
        assertEquals("chip refused", convertDisabledReason(null, true, true, true))
    }
}
