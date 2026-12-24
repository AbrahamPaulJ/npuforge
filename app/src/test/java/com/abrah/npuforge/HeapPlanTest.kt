package com.abrah.npuforge

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * How much of the compiler heap stays in RAM ([Converter.heapPlan]) and what happens after such a
 * compile dies ([Converter.memoryFailure], [Converter.heapMarkers], [Converter.retryOnFiles]).
 */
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
    fun theDefaultBuildIsNotTheRamShareTest() {
        // Only `assemblePreview -PheapRamTest=true` sets it (app/build.gradle.kts).
        assertFalse(BuildConfig.HEAP_RAM_TEST)
    }

    @Test
    fun testModeTurnsTheShareOnForTheSdxlUnetOnly() {
        val s25 = 11_379_704L * 1024
        fun plan(testMode: Boolean, isSdxl: Boolean, component: String) = Converter.compileHeapPlan(
            testMode, s25, isSdxl, component,
            // Both marker files left by an earlier failed run.
            Converter.heapMarkers(testMode, attemptLeft = true, disabledBefore = true),
        )
        assertEquals(Converter.HeapPlan(5_992, 4_014), plan(testMode = true, isSdxl = true, component = "unet"))
        assertEquals(none, plan(testMode = true, isSdxl = true, component = "vae_decoder"))
        assertEquals(none, plan(testMode = true, isSdxl = false, component = "unet"))
        // Without the switch nothing changes, with or without markers.
        assertEquals(none, plan(testMode = false, isSdxl = true, component = "unet"))
        assertEquals(none, Converter.compileHeapPlan(testMode = false, s25, isSdxl = true, component = "unet",
            Converter.HeapMarkers(disabled = false, recordDeath = false)))
    }

    @Test
    fun testModeIgnoresTheMarkers() {
        val ignored = Converter.HeapMarkers(disabled = false, recordDeath = false)
        for (attemptLeft in listOf(false, true)) for (disabledBefore in listOf(false, true)) {
            assertEquals(ignored, Converter.heapMarkers(testMode = true, attemptLeft, disabledBefore))
        }
    }

    @Test
    fun normalModeKeepsTheShareOffAfterACompileDiedWithTheApp() {
        assertEquals(Converter.HeapMarkers(disabled = false, recordDeath = false),
            Converter.heapMarkers(testMode = false, attemptLeft = false, disabledBefore = false))
        assertEquals(Converter.HeapMarkers(disabled = true, recordDeath = true),
            Converter.heapMarkers(testMode = false, attemptLeft = true, disabledBefore = false))
        assertEquals(Converter.HeapMarkers(disabled = true, recordDeath = false),
            Converter.heapMarkers(testMode = false, attemptLeft = false, disabledBefore = true))
    }

    @Test
    fun aKilledCompileIsRetriedOnFilesExceptInTestMode() {
        val share = Converter.HeapPlan(5_993, 4_015)
        val killed = "libqnncontextgen.so failed (rc 137) SIGKILL (killed; not proof of OOM)"
        assertTrue(Converter.retryOnFiles(testMode = false, share, killed, ""))
        assertFalse(Converter.retryOnFiles(testMode = true, share, killed, ""))
        assertFalse(Converter.retryOnFiles(testMode = true, share,
            "libqnncontextgen.so failed (rc 134) SIGABRT (abort)", "terminate: std::bad_alloc"))
        // Nothing to move to files, or not a memory failure.
        assertFalse(Converter.retryOnFiles(testMode = false, none, killed, ""))
        assertFalse(Converter.retryOnFiles(testMode = false, null, killed, ""))
        assertFalse(Converter.retryOnFiles(testMode = false, share, "libqnncontextgen.so failed (rc 1)", ""))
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
