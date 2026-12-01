package com.abrah.npuforge

import java.io.File
import java.io.IOException
import java.util.Locale

/**
 * Bytes a process sent to storage, from `/proc/<pid>/io`.
 *
 * ⚠ `write_bytes` counts page-cache data the process dirtied that was queued for storage, and
 * `cancelled_write_bytes` the part dropped again before it was written (a file truncated or an
 * unlinked file closed while still dirty). Their difference is what reached flash. For the
 * storage-backed compiler heap that difference was 24.5 times the heap's size on an S25 Ultra
 * (310 GB for one SDXL UNet compile, notes/2026-12-01-phone-tests-3.md), which is why every tool
 * run's figure goes into the conversion report.
 *
 * A reaped child's counters are added to its parent's, so the app's own `/proc/self/io` delta
 * across a tool run covers the whole child, including the seconds after the last 5 s sample.
 */
data class ProcIo(val readBytes: Long, val writeBytes: Long, val cancelledWriteBytes: Long) {

    /** Bytes that reached storage: queued writes minus those cancelled before writeback. */
    val writtenBytes: Long get() = writeBytes - cancelledWriteBytes

    operator fun minus(earlier: ProcIo) = ProcIo(
        readBytes - earlier.readBytes,
        writeBytes - earlier.writeBytes,
        cancelledWriteBytes - earlier.cancelledWriteBytes,
    )

    companion object {
        /** Parses the `name: value` lines of `/proc/<pid>/io`; null when a needed field is missing. */
        fun parse(text: String): ProcIo? {
            val fields = text.lineSequence().mapNotNull { line ->
                val colon = line.indexOf(':')
                if (colon <= 0) null
                else line.substring(colon + 1).trim().toLongOrNull()?.let { line.substring(0, colon).trim() to it }
            }.toMap()
            return ProcIo(
                fields["read_bytes"] ?: return null,
                fields["write_bytes"] ?: return null,
                fields["cancelled_write_bytes"] ?: return null,
            )
        }

        /** `/proc/<pid>/io` ("self" for this process), or null when unreadable. */
        fun read(pid: String): ProcIo? = try {
            parse(File("/proc/$pid/io").readText())
        } catch (e: IOException) {
            null
        }

        private fun gb(bytes: Long) = String.format(Locale.ROOT, "%.2f GB", bytes / 1e9)

        /**
         * The report line for one tool run: [delta] is the app's own counters across the run (which
         * include the reaped child), [lastChild] the child's last sample before it exited.
         */
        fun summary(tool: String, seconds: Long, delta: ProcIo?, lastChild: ProcIo?): String = buildString {
            append("Storage I/O of $tool ($seconds s): ")
            if (delta == null) append("app counters unavailable")
            else append("wrote ${gb(delta.writtenBytes)} to storage (write_bytes ${delta.writeBytes}, ")
                .append("cancelled_write_bytes ${delta.cancelledWriteBytes}), read ${gb(delta.readBytes)}")
            if (lastChild != null) {
                append("; child's last sample: wrote ${gb(lastChild.writtenBytes)} (write_bytes ${lastChild.writeBytes}, ")
                    .append("cancelled_write_bytes ${lastChild.cancelledWriteBytes}), read ${gb(lastChild.readBytes)}")
            }
        }
    }
}
