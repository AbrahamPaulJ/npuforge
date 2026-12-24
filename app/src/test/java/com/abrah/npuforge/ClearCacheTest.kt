package com.abrah.npuforge

import java.io.File
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * [Converter.clearable]: what the Utility tab's "Clear Cache" deletes. The tab is open during a
 * conversion, and the button deleted the running conversion's work folder with the rest.
 */
class ClearCacheTest {
    private val cache = File("/data/user/0/app/cache")
    private val codeCache = File("/data/user/0/app/code_cache")
    private val noBackup = File("/data/user/0/app/no_backup")

    @Test
    fun aRunningConversionKeepsItsWorkFolders() {
        val folders = Converter.clearable(cache, codeCache, noBackup, running = true)
        assertEquals(listOf(cache, codeCache), folders)
        assertFalse(folders.any { it.startsWith(noBackup) })
    }

    @Test
    fun withNothingRunningBothWorkFoldersGo() {
        assertEquals(
            listOf(cache, codeCache, File(noBackup, "conversion-work"), File(noBackup, "vae-work")),
            Converter.clearable(cache, codeCache, noBackup, running = false),
        )
    }

    @Test
    fun exportsReportsAndTheVaeCacheAreNeverInTheList() {
        // "This will not delete your exported models": nothing under filesDir, and nothing but the
        // two work folders under noBackupFilesDir.
        val files = File("/data/user/0/app/files")
        for (running in listOf(true, false)) {
            val folders = Converter.clearable(cache, codeCache, noBackup, running)
            assertFalse(folders.any { it.startsWith(files) })
            assertFalse(noBackup in folders)
        }
    }

    @Test
    fun theServiceWorksInTheFoldersTheButtonKnows() {
        val service = File("src/main/java/com/abrah/npuforge/ConvertService.kt").readText()
        assertTrue(service.contains("File(noBackupFilesDir, Converter.WORK_DIR)"))
        assertTrue(service.contains("File(noBackupFilesDir, Converter.VAE_WORK_DIR)"))
        assertFalse(service.contains("\"conversion-work\""))
        // The button asks the service's state and deletes only what the rule gives.
        val form = File("src/main/java/com/abrah/npuforge/MainActivity.kt").readText()
        val button = form.substringBefore("Text(stringResource(R.string.clear_cache))").substringAfterLast("OutlinedButton(")
        assertTrue(button, button.contains("ConvertService.state.value is ConvertService.State.Running"))
        assertTrue(button, button.contains("Converter.clearable("))
        assertFalse(button, button.contains("noBackupFilesDir, \""))
    }
}
