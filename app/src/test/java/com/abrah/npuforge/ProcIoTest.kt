package com.abrah.npuforge

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/** [ProcIo]: the per-tool storage-write line of the conversion report. */
class ProcIoTest {

    // The September-allocator shell compile's sample at 9.3 min (notes/2026-12-01-phone-tests-3.md).
    private val sample = """
        rchar: 12843791
        wchar: 40213126
        syscr: 53
        syscw: 530273
        read_bytes: 4519059456
        write_bytes: 191993974784
        cancelled_write_bytes: 126104453120
    """.trimIndent()

    @Test
    fun parsesTheKernelFormat() {
        val io = ProcIo.parse(sample)!!
        assertEquals(4_519_059_456L, io.readBytes)
        assertEquals(191_993_974_784L, io.writeBytes)
        assertEquals(126_104_453_120L, io.cancelledWriteBytes)
        // What reached flash: 65.9 GB, as the partition counter showed within 1 %.
        assertEquals(65_889_521_664L, io.writtenBytes)
    }

    @Test
    fun missingFieldsGiveNull() {
        assertNull(ProcIo.parse("rchar: 1\nwchar: 2\n"))
        assertNull(ProcIo.parse(""))
    }

    @Test
    fun deltaAndSummary() {
        val before = ProcIo(1_000, 2_000, 500)
        val after = ProcIo(24_200_001_000, 435_000_002_000, 125_300_000_500)
        val delta = after - before
        assertEquals(ProcIo(24_200_000_000, 435_000_000_000, 125_300_000_000), delta)
        val line = ProcIo.summary("libqnncontextgen.so", 2194, delta, null)
        assertTrue(line, line.startsWith("Storage I/O of libqnncontextgen.so (2194 s): wrote 309.70 GB to storage"))
        assertTrue(line, "read 24.20 GB" in line)
        val both = ProcIo.summary("libtplconv.so", 192, null, ProcIo(13_000_000_000, 3_800_000_000, 0))
        assertTrue(both, "app counters unavailable; child's last sample: wrote 3.80 GB" in both)
    }
}
