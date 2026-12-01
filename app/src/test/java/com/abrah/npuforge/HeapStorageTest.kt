package com.abrah.npuforge

import org.junit.Assert.assertTrue
import org.junit.Test

/** [Converter.heapStorageNeed]: the free-storage gate before a storage-backed compile. */
class HeapStorageTest {

    private val gib = 1L shl 30

    @Test
    fun coversTheMeasuredSdxlPeaks() {
        // S25 Ultra, 2026-12-01: SDXL UNet 12.3 GiB of heap files, SDXL VAE decoder 6.9 GiB.
        assertTrue(Converter.heapStorageNeed(isSdxl = true, component = "unet") > (12.3 * gib).toLong())
        assertTrue(Converter.heapStorageNeed(isSdxl = true, component = "vae_decoder") > (6.9 * gib).toLong())
        assertTrue(Converter.heapStorageNeed(isSdxl = true, component = "vae_encoder") > (6.9 * gib).toLong())
    }

    @Test
    fun sd15LowRamAndVariantsAreGated() {
        // Historical SD1.5 low-RAM UNet: about 4.6 GB; extra sizes compile as unet_<variant>.
        assertTrue(Converter.heapStorageNeed(isSdxl = false, component = "unet") >= 4_600_000_000L)
        assertTrue(Converter.heapStorageNeed(isSdxl = false, component = "unet_512x768") >= 4_600_000_000L)
    }
}
