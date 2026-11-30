package com.abrah.npuforge

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** [SdxlVae.prefixHeader] / [SdxlVae.prefixKeys]: fp16-fix VAE names -> checkpoint names. */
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
}
