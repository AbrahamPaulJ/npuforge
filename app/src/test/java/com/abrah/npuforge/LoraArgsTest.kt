package com.abrah.npuforge

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * [Converter.loraArgs] feeds the same adapters, in the same order, to `tplconv` (UNet
 * modules) and `componentconv` (text-encoder modules). Both split `path:strength` at the
 * last colon and parse the strength with `std::stof`.
 */
class LoraArgsTest {

    @Test
    fun everyAdapterKeepsItsOrderAndStrength() {
        val first = File("/work/lora_0.safetensors")
        val second = File("/work/lora_1.safetensors")
        assertEquals(
            listOf("--lora", "${first.absolutePath}:0.8", "--lora", "${second.absolutePath}:-0.5"),
            Converter.loraArgs(listOf(first to 0.8f, second to -0.5f)),
        )
    }

    @Test
    fun noAdaptersAddNoArguments() {
        assertEquals(emptyList<String>(), Converter.loraArgs(emptyList()))
    }
}
