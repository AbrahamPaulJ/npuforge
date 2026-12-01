package com.abrah.npuforge

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** [Converter.heapPlan] and [Converter.memoryFailure]: how much of the compiler heap stays in RAM. */
class HeapPlanTest {

    private val none = Converter.HeapPlan(0, 0)

    @Test
    fun s25UltraGetsTheMeasuredShare() {
        // MemTotal 11,379,704 kB on the measured S25 Ultra (12 GB class).
        val plan = Converter.heapPlan(11_379_704L * 1024, isSdxl = true, component = "unet", disabled = false, enabled = true)
        assertTrue(plan.toString(), plan.anonymousMib in 5_900L..6_100L)
        assertTrue(plan.toString(), plan.slabMib in 3_900L..4_100L)
    }

    @Test
    fun largerPhonesKeepMoreInRamSmallerOnesLess() {
        val gib = 1L shl 30
        val sixteen = Converter.heapPlan(15 * gib, isSdxl = true, component = "unet", disabled = false, enabled = true)
        val eight = Converter.heapPlan(7 * gib + gib / 2, isSdxl = true, component = "unet", disabled = false, enabled = true)
        assertTrue(sixteen.anonymousMib > 10_000)
        assertTrue(eight.anonymousMib in 1..2_560)
        assertTrue(eight.slabMib < eight.anonymousMib)
        // A 6 GB phone keeps everything on files, as before.
        assertEquals(none, Converter.heapPlan(5 * gib + gib / 4, isSdxl = true, component = "unet", disabled = false, enabled = true))
    }

    @Test
    fun sd15SdxlVaeAndDisabledKeepEverythingOnFiles() {
        assertEquals(none, Converter.heapPlan(15L shl 30, isSdxl = true, component = "vae_decoder", disabled = false, enabled = true))
        assertEquals(none, Converter.heapPlan(11_379_704L * 1024, isSdxl = false, component = "unet", disabled = false, enabled = true))
        assertEquals(none, Converter.heapPlan(15L shl 30, isSdxl = true, component = "unet", disabled = true, enabled = true))
    }

    @Test
    fun ramShareIsOffByDefault() {
        assertFalse(Converter.HEAP_RAM_SHARE)
        assertEquals(none, Converter.heapPlan(11_379_704L * 1024, isSdxl = true, component = "unet", disabled = false))
    }

    @Test
    fun onlyKillsAndAllocationFailuresAreRetried() {
        assertTrue(Converter.memoryFailure("libqnncontextgen.so failed (rc 137) SIGKILL (killed; not proof of OOM)", ""))
        assertTrue(Converter.memoryFailure("libqnncontextgen.so failed (rc 134) SIGABRT (abort)", "terminate: std::bad_alloc"))
        assertTrue(Converter.memoryFailure("libqnncontextgen.so failed (rc 134) SIGABRT (abort)",
            "[compiler heap] backing allocation failed: operation=anonymous mmap"))
        assertFalse(Converter.memoryFailure("libqnncontextgen.so failed (rc 134) SIGABRT (abort)", "graph validation"))
        assertFalse(Converter.memoryFailure("libqnncontextgen.so failed (rc 1)", "Device Creation failure"))
    }
}
