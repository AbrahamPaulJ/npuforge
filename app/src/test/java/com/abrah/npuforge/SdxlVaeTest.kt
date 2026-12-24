package com.abrah.npuforge

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.Deflater
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

/**
 * [SdxlVae.prefixHeader] / [SdxlVae.prefixKeys]: fp16-fix VAE names -> checkpoint names.
 * [SdxlVae.importZip]: the Utility tab's VAE import replaces the cached pair only by a whole one.
 */
class SdxlVaeTest {

    @Test
    fun prefixesTopLevelKeysOnly() {
        val h = "{\"__metadata__\":{\"format\":\"pt\"},\"decoder.conv_in.bias\":{\"dtype\":\"F32\",\"shape\":[512]," +
            "\"data_offsets\":[0,2048]},\"encoder.x\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[2048,2052]}}"
        assertEquals(
            "{\"__metadata__\":{\"format\":\"pt\"},\"first_stage_model.decoder.conv_in.bias\":{\"dtype\":\"F32\"," +
                "\"shape\":[512],\"data_offsets\":[0,2048]},\"first_stage_model.encoder.x\":{\"dtype\":\"F32\"," +
                "\"shape\":[1],\"data_offsets\":[2048,2052]}}",
            SdxlVae.prefixHeader(h, "first_stage_model."),
        )
    }

    @Test
    fun keepsEscapedQuotesAndWhitespace() {
        val h = "{ \"a\\\"b\" : {\"dtype\":\"F16\",\"shape\":[],\"data_offsets\":[0,2]} }"
        assertEquals(
            "{ \"p.a\\\"b\" : {\"dtype\":\"F16\",\"shape\":[],\"data_offsets\":[0,2]} }",
            SdxlVae.prefixHeader(h, "p."),
        )
    }

    @Test
    fun rewritesHeaderAndCopiesDataVerbatim() {
        val dir = kotlin.io.path.createTempDirectory("sdxlvae").toFile()
        try {
            val header = "{\"decoder.w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}"
            val data = byteArrayOf(1, 2, 3, 4, 5, 6, 7, 8)
            val src = File(dir, "src.safetensors")
            src.outputStream().use {
                it.write(le(header.length.toLong())); it.write(header.toByteArray()); it.write(data)
            }
            val dst = File(dir, "dst.safetensors")
            SdxlVae.prefixKeys(src, dst, "first_stage_model.")
            val bytes = dst.readBytes()
            val n = ByteBuffer.wrap(bytes, 0, 8).order(ByteOrder.LITTLE_ENDIAN).long.toInt()
            assertEquals(0, n % 8)
            assertEquals(
                "{\"first_stage_model.decoder.w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}",
                String(bytes, 8, n).trimEnd(),
            )
            assertArrayEquals(data, bytes.copyOfRange(8 + n, bytes.size))
        } finally {
            dir.deleteRecursively()
        }
    }

    private fun le(v: Long) = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).putLong(v).array()

    /** A zip as the Utility tab's export writes it (stored, not compressed). */
    private fun zip(vararg entries: Pair<String, ByteArray>): ByteArray {
        val bytes = ByteArrayOutputStream()
        ZipOutputStream(bytes).use { zip ->
            zip.setLevel(Deflater.NO_COMPRESSION)
            for ((name, data) in entries) {
                zip.putNextEntry(ZipEntry(name))
                zip.write(data)
                zip.closeEntry()
            }
        }
        return bytes.toByteArray()
    }

    private fun context(seed: Int, size: Int = 40_000) = ByteArray(size) { (it * 31 + seed).toByte() }

    /** A cache as a finished build leaves it: both contexts and the stamp of what built them. */
    private fun cache(block: (File) -> Unit) {
        val dir = kotlin.io.path.createTempDirectory("sdxlvae-import").toFile()
        try {
            File(dir, "vae_encoder.bin").writeBytes(context(1))
            File(dir, "vae_decoder.bin").writeBytes(context(2))
            File(dir, "built_for.txt").writeText(SdxlVae.key(null, "SM8750"))
            block(dir)
        } finally {
            dir.deleteRecursively()
        }
    }

    private fun assertUntouched(dir: File) {
        assertArrayEquals(context(1), File(dir, "vae_encoder.bin").readBytes())
        assertArrayEquals(context(2), File(dir, "vae_decoder.bin").readBytes())
        assertEquals(SdxlVae.key(null, "SM8750"), File(dir, "built_for.txt").readText())
        assertEquals(listOf("built_for.txt", "vae_decoder.bin", "vae_encoder.bin"), dir.list()!!.sorted())
    }

    @Test
    fun aWholeZipReplacesBothContextsAndIsStampedImported() = cache { dir ->
        val imported = SdxlVae.importZip(
            dir,
            // An SDXL export holds more than the VAE; only the two contexts are taken.
            zip("unet.bin" to context(9), "vae_decoder.bin" to context(4), "vae_encoder.bin" to context(3))
                .inputStream(),
        )
        assertTrue(imported)
        assertArrayEquals(context(3), File(dir, "vae_encoder.bin").readBytes())
        assertArrayEquals(context(4), File(dir, "vae_decoder.bin").readBytes())
        assertEquals(SdxlVae.IMPORTED, File(dir, "built_for.txt").readText())
        assertEquals(listOf("built_for.txt", "vae_decoder.bin", "vae_encoder.bin"), dir.list()!!.sorted())
    }

    @Test
    fun aZipWithOneOfTheTwoLeavesTheCacheAsItWas() = cache { dir ->
        // It overwrote the cached encoder and reported a failure, under a stamp that still said
        // ready: later SDXL exports carried another chip's encoder beside this phone's decoder.
        assertFalse(SdxlVae.importZip(dir, zip("vae_encoder.bin" to context(3)).inputStream()))
        assertUntouched(dir)
    }

    @Test
    fun aCutOffZipLeavesTheCacheAsItWas() = cache { dir ->
        // A download that stopped inside the second file: half of it replaced the cached decoder.
        val whole = zip("vae_encoder.bin" to context(3), "vae_decoder.bin" to context(4))
        val cut = whole.copyOf(whole.size * 3 / 4)
        assertFalse(runCatching { SdxlVae.importZip(dir, cut.inputStream()) }.getOrDefault(false))
        assertUntouched(dir)
    }

    @Test
    fun anEmptyContextOrAFileThatIsNotAZipIsNotAnImport() = cache { dir ->
        assertFalse(
            SdxlVae.importZip(dir, zip("vae_encoder.bin" to context(3), "vae_decoder.bin" to ByteArray(0)).inputStream()),
        )
        assertUntouched(dir)
        // The picker accepts any file type.
        assertFalse(runCatching { SdxlVae.importZip(dir, context(5).inputStream()) }.getOrDefault(false))
        assertUntouched(dir)
    }

    @Test
    fun anImportIntoAnEmptyCacheWorks() {
        val dir = File(kotlin.io.path.createTempDirectory("sdxlvae-import").toFile(), "vae_sdxl")
        try {
            assertTrue(
                SdxlVae.importZip(dir, zip("vae_encoder.bin" to context(3), "vae_decoder.bin" to context(4)).inputStream()),
            )
            assertEquals(listOf("built_for.txt", "vae_decoder.bin", "vae_encoder.bin"), dir.list()!!.sorted())
        } finally {
            dir.parentFile!!.deleteRecursively()
        }
    }

    @Test
    fun theFormImportsThroughThisFunctionOnly() {
        // No second copy of the unpacking in the screen code, where it wrote over the cache.
        val form = File("src/main/java/com/abrah/npuforge/MainActivity.kt").readText()
        assertTrue(form.contains("SdxlVae.importZip(SdxlVae.dir(context), it)"))
        assertFalse(form.contains("ZipInputStream"))
    }
}
