package com.abrah.npuforge

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

/**
 * [Converter.importNoRoom]: the free-storage check before a checkpoint or LoRA is copied into the
 * work directory. Without it a 6.5 GB copy ran for minutes before the disk filled.
 */
class ImportRoomTest {

    @Test
    fun aCopyThatFitsIsNotRefused() {
        assertNull(Converter.importNoRoom(6_938_040_682L, 20_000_000_000L))
        // Exactly enough: this check refuses only a copy that is certain to fail.
        assertNull(Converter.importNoRoom(2_132_625_612L, 2_132_625_612L))
    }

    @Test
    fun aCopyLargerThanTheFreeSpaceIsRefusedWithBothNumbers() {
        // An SDXL checkpoint of 6.94 GB with 5.2 GB free.
        assertEquals(Converter.NoRoom(6939, 5200), Converter.importNoRoom(6_938_040_682L, 5_200_500_000L))
    }

    @Test
    fun theMessageNeverShowsTheSameNumberTwice() {
        // One byte short: needed is rounded up and free rounded down, so "needs 5000 MB; 5000 MB
        // is free" cannot be shown.
        assertEquals(Converter.NoRoom(5000, 4999), Converter.importNoRoom(5_000_000_000L, 4_999_999_999L))
        assertEquals(Converter.NoRoom(5001, 5000), Converter.importNoRoom(5_000_000_001L, 5_000_000_000L))
    }

    @Test
    fun anUnknownSizeLeavesTheDecisionToTheCopy() {
        // A document provider need not give a size (OpenableColumns.SIZE may be absent or null).
        assertNull(Converter.importNoRoom(null, 0L))
        assertNull(Converter.importNoRoom(0L, 0L))
        assertNull(Converter.importNoRoom(-1L, 0L))
    }

    @Test
    fun aDiskWithNothingFreeIsRefused() {
        assertEquals(Converter.NoRoom(1, 0), Converter.importNoRoom(1L, 0L))
        assertEquals(Converter.NoRoom(150, 0), Converter.importNoRoom(150_000_000L, -5L))
    }
}
