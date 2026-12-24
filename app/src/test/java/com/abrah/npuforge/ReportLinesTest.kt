package com.abrah.npuforge

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.io.OutputStream
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * [ReportLines]: the conversion report on a full disk. The report is written from the service's
 * catch and finally blocks; a write error thrown there replaced the conversion's own failure and
 * closed the app with no message (the copy of a checkpoint into a full disk).
 */
class ReportLinesTest {

    /** A file on a disk that is full while [full] is set. */
    private class Disk : OutputStream() {
        var full = false
        val written = ByteArrayOutputStream()
        override fun write(b: Int) = write(byteArrayOf(b.toByte()), 0, 1)
        override fun write(b: ByteArray, off: Int, len: Int) {
            if (full) throw IOException("write failed: ENOSPC (No space left on device)")
            written.write(b, off, len)
        }
        override fun close() {
            if (full) throw IOException("close failed: ENOSPC (No space left on device)")
        }
    }

    @Test
    fun linesAreWrittenOneByOne() {
        val disk = Disk()
        val lines = ReportLines(disk)
        lines.add("stage=Copying your model…")
        // Nothing is held back in a buffer: a process kill loses no line already recorded.
        assertEquals("stage=Copying your model…\n", disk.written.toString("UTF-8"))
        lines.add("second")
        assertEquals("stage=Copying your model…\nsecond\n", disk.written.toString("UTF-8"))
        assertEquals(0, lines.lost)
    }

    @Test
    fun aFullDiskDropsTheLineAndNeverThrows() {
        val disk = Disk()
        val lines = ReportLines(disk)
        lines.add("before")
        disk.full = true
        // The stack trace the service records in its catch block, and the lines of its finally block.
        lines.add(IOException("write failed: ENOSPC (No space left on device)").stackTraceToString())
        lines.add("Conversion finished: Failed")
        assertEquals(2, lines.lost)
        assertEquals("before\n", disk.written.toString("UTF-8"))
        lines.close()
    }

    @Test
    fun theReportSaysHowManyLinesItLostOnceWritesWorkAgain() {
        val disk = Disk()
        val lines = ReportLines(disk)
        disk.full = true
        lines.add("lost 1")
        lines.add("lost 2")
        // The work directory is deleted in the service's finally block: there is room again.
        disk.full = false
        lines.add("Conversion finished: Failed")
        lines.add("after")
        assertEquals(
            "(2 earlier lines could not be written: write failed: ENOSPC (No space left on device))\n" +
                "Conversion finished: Failed\nafter\n",
            disk.written.toString("UTF-8"),
        )
        assertEquals(2, lines.lost)
    }

    @Test
    fun theServiceRecordsFailuresThroughTheReportOnly() {
        // The service's catch blocks call report?.record(...) before they set the failure the user
        // sees. That is safe only while record cannot throw: it must stay a plain ReportLines.add.
        val source = File("src/main/java/com/abrah/npuforge/ConversionReport.kt").readText()
        val record = Regex("fun record\\(line: String\\) \\{(.*?)\\n    \\}", RegexOption.DOT_MATCHES_ALL)
            .find(source)!!.groupValues[1]
        assertTrue(record, record.trim().startsWith("lines.add("))
        assertFalse(source, source.contains("bufferedWriter"))
    }
}
