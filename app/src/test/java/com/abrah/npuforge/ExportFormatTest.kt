package com.abrah.npuforge

import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.io.OutputStream

/** [Converter.ExportFormat], the folder name a folder export takes, and the shared [Converter.writeExport]. */
class ExportFormatTest {

    @get:Rule
    val tmp = TemporaryFolder()

    /** An in-memory sink that records entries in order; it can fail on one entry name. */
    private class RecordingSink(val failOn: String? = null) : Converter.ExportSink {
        val entries = linkedMapOf<String, ByteArray>()
        override suspend fun entry(name: String, write: suspend (OutputStream) -> Unit) {
            val out = ByteArrayOutputStream()
            if (name == failOn) throw IOException("no space left for $name")
            write(out)
            entries[name] = out.toByteArray()
        }
    }

    @Test
    fun theFormatDefaultsToZip() {
        assertEquals(Converter.ExportFormat.FOLDER, Converter.ExportFormat.fromId("folder"))
        assertEquals(Converter.ExportFormat.ZIP, Converter.ExportFormat.fromId("zip"))
        assertEquals(Converter.ExportFormat.ZIP, Converter.ExportFormat.fromId(null))
        assertEquals(Converter.ExportFormat.ZIP, Converter.ExportFormat.fromId("Folder"))
        assertEquals(Converter.ExportFormat.ZIP, Converter.ExportFormat.fromId(""))
    }

    @Test
    fun aFolderExportNeverReusesAFolder() {
        assertEquals("dreamshaper", Converter.freeFolderName("dreamshaper") { false })
        val taken = setOf("dreamshaper", "dreamshaper_2")
        assertEquals("dreamshaper_3", Converter.freeFolderName("dreamshaper") { it in taken })
    }

    @Test
    fun markersComeFirstThenEveryFileWhichIsDeletedOnceWritten() = runBlocking {
        val unet = tmp.newFile("unet.bin").apply { writeBytes(ByteArray(3 shl 20) { (it % 251).toByte() }) }
        val clip = tmp.newFile("clip_v2.mnn").apply { writeText("clip") }
        val markers = linkedMapOf("SDXL" to "", "qnn_context.txt" to "231_masked_v1", "V_PRED" to "")
        val sink = RecordingSink()
        val seen = mutableListOf<String>()
        val unetBytes = unet.readBytes()

        Converter.writeExport(sink, markers, listOf(unet to "unet.bin", clip to "clip_v2.mnn")) { seen += it }

        assertEquals(listOf("SDXL", "qnn_context.txt", "V_PRED", "unet.bin", "clip_v2.mnn"), sink.entries.keys.toList())
        assertEquals(0, sink.entries.getValue("SDXL").size)
        assertEquals("231_masked_v1", sink.entries.getValue("qnn_context.txt").toString(Charsets.UTF_8))
        assertTrue(unetBytes.contentEquals(sink.entries.getValue("unet.bin")))
        assertEquals("clip", sink.entries.getValue("clip_v2.mnn").toString(Charsets.UTF_8))
        assertEquals(listOf("unet.bin", "clip_v2.mnn"), seen)
        // Peak storage: each work file is gone once the export holds it.
        assertFalse(unet.exists())
        assertFalse(clip.exists())
    }

    @Test
    fun aFileTheExportFailedToTakeIsNotDeleted() = runBlocking {
        val unet = tmp.newFile("unet.bin").apply { writeText("u") }
        val vae = tmp.newFile("vae_decoder.bin").apply { writeText("v") }
        val sink = RecordingSink(failOn = "vae_decoder.bin")
        try {
            Converter.writeExport(sink, emptyMap(), listOf(unet to "unet.bin", vae to "vae_decoder.bin")) {}
            fail("the sink's failure must reach the caller")
        } catch (e: IOException) {
            // expected
        }
        assertFalse(unet.exists())
        assertTrue(vae.exists())
        assertEquals(listOf("unet.bin"), sink.entries.keys.toList())
    }

    @Test
    fun entryNamesAreTheSameFlatBasenamesForBothFormats() = runBlocking {
        // Both formats go through writeExport with the same lists: a folder holds exactly a zip's entries.
        val dir = tmp.newFolder("work")
        val files = listOf("unet.bin", "vae_encoder.bin", "512x768.patch").map { n ->
            File(dir, "x_$n").apply { writeText(n) } to n
        }
        val sink = RecordingSink()
        Converter.writeExport(sink, mapOf("INPAINT" to ""), files) {}
        assertEquals(listOf("INPAINT", "unet.bin", "vae_encoder.bin", "512x768.patch"), sink.entries.keys.toList())
        assertTrue(sink.entries.keys.none { '/' in it })
    }
}
