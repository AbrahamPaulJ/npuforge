package com.abrah.npuforge

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import android.os.StatFs
import android.os.SystemClock
import java.io.File
import java.io.IOException
import java.io.OutputStream
import java.time.Instant
import java.util.UUID

/** Owns the durable diagnostic record, independent of conversion cache cleanup. */
class ConversionReport(private val context: Context, model: String) : AutoCloseable {
    val file = File(File(context.filesDir, "conversion-reports").apply { mkdirs() },
        "conversion-${System.currentTimeMillis()}-${UUID.randomUUID()}.txt")
    private val lines = ReportLines(file.outputStream())
    private val started = SystemClock.elapsedRealtime()
    /** This process's storage counters at the start, for the whole-conversion total at [close]. */
    private val startIo = ProcIo.read("self")
    /** The last `/proc/<pid>/io` sample of each tool process, by pid. */
    private val childIo = java.util.concurrent.ConcurrentHashMap<Long, ProcIo>()

    init {
        val app = context.packageManager.getPackageInfo(context.packageName, PackageManager.PackageInfoFlags.of(0))
        record("npuforge ${app.versionName} (${app.longVersionCode}); model=$model")
        record("device=${Build.MANUFACTURER} ${Build.MODEL}; product=${Build.PRODUCT}; SoC=${Build.SOC_MANUFACTURER} ${Build.SOC_MODEL}")
        record("Android=${Build.VERSION.RELEASE}; SDK=${Build.VERSION.SDK_INT}; ABI=${Build.SUPPORTED_ABIS.joinToString()}; fingerprint=${Build.FINGERPRINT}")
        try {
            record("vm.max_map_count=${File("/proc/sys/vm/max_map_count").readText().trim()}")
        } catch (e: IOException) {
            record("vm.max_map_count unavailable: ${e.message}")
        }
        snapshot()
    }

    /** Adds one line. Never throws: a line the storage refuses is dropped ([ReportLines]). */
    @Synchronized
    fun record(line: String) {
        lines.add("${Instant.now()} +${SystemClock.elapsedRealtime() - started}ms $line")
    }

    fun snapshot(pid: Long? = null) {
        val memory = ActivityManager.MemoryInfo()
        context.getSystemService(ActivityManager::class.java).getMemoryInfo(memory)
        val storage = StatFs(context.filesDir.path)
        record("resources RAM_available=${memory.availMem} RAM_total=${memory.totalMem} lowMemory=${memory.lowMemory} storage_available=${storage.availableBytes} storage_total=${storage.totalBytes}")
        if (pid == null) return
        try {
            var mappings = 0
            var scudo = 0
            var backed = 0
            File("/proc/$pid/maps").forEachLine { line ->
                mappings++
                if ("[anon:scudo:secondary]" in line) scudo++
                if (".compiler-heap-" in line) backed++
            }
            record("pid=$pid memory_mappings=$mappings scudo_secondary=$scudo storage_backed=$backed")
        } catch (e: IOException) {
            record("pid=$pid memory_mappings unavailable: ${e.message}")
        }
        ProcIo.read(pid.toString())?.let { io ->
            childIo[pid] = io
            record("pid=$pid io: read_bytes=${io.readBytes} write_bytes=${io.writeBytes} cancelled_write_bytes=${io.cancelledWriteBytes}")
        }
        for (name in listOf("status", "oom_score", "oom_score_adj")) {
            try {
                val contents = File("/proc/$pid/$name").readText()
                val summary = if (name == "status") contents.lineSequence().filter {
                    it.startsWith("Vm") || it.startsWith("Rss") || it.startsWith("Threads:") ||
                        it.startsWith("State:") || it.startsWith("Cpus_allowed_list:")
                }.joinToString("; ") else contents.trim()
                record("pid=$pid $name: $summary")
            } catch (e: IOException) {
                record("pid=$pid $name unavailable: ${e.message}")
            }
        }
    }

    /** The last io sample of tool process [pid], removed so the map does not grow. */
    fun takeChildIo(pid: Long?): ProcIo? = pid?.let { childIo.remove(it) }

    fun exitDetails(pid: Int) {
        try {
            val exits = context.getSystemService(ActivityManager::class.java)
                .getHistoricalProcessExitReasons(context.packageName, pid, 1)
            if (exits.isEmpty()) record("Android has no exit record available yet for pid=$pid")
            for (exit in exits) {
                record("Android exit pid=${exit.pid} time=${exit.timestamp} reason=${exit.reason} status=${exit.status} importance=${exit.importance} pssKiB=${exit.pss} rssKiB=${exit.rss} description=${exit.description}")
                if (exit.reason == ApplicationExitInfo.REASON_CRASH_NATIVE) {
                    // API 31+ exposes a protobuf tombstone. It may already have
                    // expired from Android's global crash buffer, or be unavailable.
                    val summary = exit.traceInputStream?.use { NativeTombstone.summarize(it, pid) }
                    if (summary == null) record("Android native tombstone unavailable for pid=$pid")
                    else summary.forEach(::record)
                }
            }
        } catch (e: Exception) {
            // Diagnostic access or decoding must never replace the tool's failure.
            runCatching { record("Android exit diagnostics unavailable for pid=$pid: ${e.message}") }
        }
    }

    @Synchronized
    override fun close() {
        val end = ProcIo.read("self")
        if (startIo != null && end != null) {
            val total = end - startIo
            record(ProcIo.summary("the whole conversion (app and its tools)",
                (SystemClock.elapsedRealtime() - started) / 1000, total, null))
        }
        lines.close()
    }
}

/**
 * The report file, one write per line. ⚠ A line that cannot be written is dropped, never thrown.
 * The report is written from the conversion's catch and finally blocks, and on a full disk (most
 * often while the checkpoint is copied in) its own IOException replaced the conversion's failure
 * there: the service's coroutine has no handler for it, so the app closed with no message. Once
 * writes work again, the next line is preceded by a count of the lines lost.
 */
internal class ReportLines(private val out: OutputStream) {
    /** Lines lost to write errors since the report was opened. */
    var lost = 0
        private set
    private var unreported = 0
    private var lastError: String? = null

    @Synchronized
    fun add(line: String) {
        try {
            if (unreported > 0) {
                out.write("($unreported earlier lines could not be written: $lastError)\n".toByteArray(Charsets.UTF_8))
                unreported = 0
            }
            out.write((line + "\n").toByteArray(Charsets.UTF_8))
        } catch (e: IOException) {
            lost++
            unreported++
            lastError = e.message ?: e.javaClass.simpleName
        }
    }

    @Synchronized
    fun close() {
        try {
            out.close()
        } catch (e: IOException) {
            // Nothing left to tell: the file is as complete as the storage allowed.
        }
    }
}
