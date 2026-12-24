package com.abrah.npuforge

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** [OldChip]: which targets a phone offers, the per-target graph config and the export marker. */
class OldChipTest {

    private val sd15 = "{\n  \"graphs\": [{\"vtcm_mb\": 8, \"graph_names\": [\"model\"], \"O\": 3.0}],\n" +
        "  \"devices\": [{\"dsp_arch\": \"v73\", \"soc_model\": 43, \"cores\": [{\"perf_profile\": \"burst\"," +
        " \"rpc_control_latency\": 100}]}]\n}\n"
    private val sdxl = "{\"graphs\":[{\"vtcm_mb\":8,\"graph_names\":[\"model\"],\"O\":3.0,\"finalize_config\":" +
        "{\"source_destructive_ops\":0,\"source_destructive_custom_ops\":0}}],\"devices\":[{\"dsp_arch\":\"v75\"," +
        "\"soc_model\":57,\"cores\":[{\"perf_profile\":\"burst\",\"rpc_control_latency\":100}]}]}"

    @Test
    fun aPhoneOffersOnlyOlderArchs() {
        val all = listOf(
            OldChip.Target.V75, OldChip.Target.V73, OldChip.Target.V73_4MB, OldChip.Target.V73_2MB, OldChip.Target.V69,
        )
        assertEquals(all, OldChip.targetsFor(OldChip.archOf("SM8750")))
        assertEquals(all, OldChip.targetsFor(OldChip.archOf("SM8850")))
        assertEquals(
            listOf(OldChip.Target.V73, OldChip.Target.V73_4MB, OldChip.Target.V73_2MB, OldChip.Target.V69),
            OldChip.targetsFor(OldChip.archOf("SM8650")),
        )
        assertEquals(listOf(OldChip.Target.V69), OldChip.targetsFor(OldChip.archOf("SM8550")))
        assertEquals(listOf(OldChip.Target.V69), OldChip.targetsFor(OldChip.archOf("SM8635")))
        // The oldest supported arch and unknown chips get no selector at all.
        assertTrue(OldChip.targetsFor(OldChip.archOf("SM8450")).isEmpty())
        for (soc in listOf("SM7550", "SM7635", "SM7675", "SM7750")) {
            assertTrue(soc, OldChip.targetsFor(OldChip.archOf(soc)).isEmpty())
        }
    }

    @Test
    fun aTargetWithoutFp16TakesTheIntegerVaeAndNoSdxl() {
        // QAIRT 2.50's x86 compiler rejects the FP16 VAE graphs for SoC model 68 (SM8635) and 85
        // (SM8735); the integer VAE and the SD1.5 UNet compile for both (2026-12-01).
        for (t in listOf(OldChip.Target.V73_4MB, OldChip.Target.V73_2MB)) {
            assertFalse(t.id, t.fp16)
            assertTrue(t.id, OldChip.integerVae(t, socModel = "SM8750"))
            assertFalse(t.id, OldChip.allowsSdxl(t))
            assertEquals(
                "components_sd15/vae_decoder_int",
                OldChip.vaeTemplateDirectory("components_sd15", "vae_decoder", t, "SM8750"),
            )
        }
        assertFalse(OldChip.integerVae(OldChip.Target.V73, socModel = "SM8735"))
        // The 7-series ids: the same refusal from the same compiler (SoC models 73, 70 and 86,
        // 2026-12-24); no phone tried.
        for (soc in listOf("SM8735", "SM8635", "SM7635", "SM7675", "SM7750", " sm7635 ")) {
            assertFalse(soc, OldChip.hasFp16(soc))
            assertTrue(soc, OldChip.integerVae(null, socModel = soc))
            for (component in listOf("vae_encoder", "vae_decoder")) {
                assertEquals(
                    "components_sd15/${component}_int",
                    OldChip.vaeTemplateDirectory("components_sd15", component, null, soc),
                )
            }
        }
        assertFalse(OldChip.integerVae(null, socModel = "SM8750"))
        assertFalse(OldChip.integerVae(null, socModel = "SM8550"))
        // The id is normalized as in unsupportedChip: spaces or lower case still mean no FP16.
        assertTrue(OldChip.integerVae(null, socModel = " sm8735 "))
        assertFalse(OldChip.hasFp16("sm8635"))
        assertTrue(OldChip.hasFp16("SM8750"))
        assertEquals(
            "components_sd15/vae_encoder_int",
            OldChip.vaeTemplateDirectory("components_sd15", "vae_encoder", null, "SM8735"),
        )
        assertEquals(
            "components_sd15/vae_decoder_int",
            OldChip.vaeTemplateDirectory("components_sd15", "vae_decoder", OldChip.Target.V73_2MB, "SM8750"),
        )
        assertEquals(
            "components_sd15/vae_encoder",
            OldChip.vaeTemplateDirectory("components_sd15", "vae_encoder", null, "SM8650"),
        )
        assertFalse(OldChip.allowsSdxl(OldChip.Target.V73_2MB))
    }

    @Test
    fun sdxlIsRefusedOnPhonesWithoutFp16() {
        // The SDXL VAE is an FP16 graph built on the phone; QAIRT rejects it at graph compose on
        // SM8735 (8s Gen 4, an SDXL report on 1.0.13), SM8635 (8s Gen 3) and three 7-series chips.
        for (soc in listOf("SM8735", "SM8635", "SM7635", "SM7675", "SM7750")) {
            assertFalse(soc, OldChip.phoneTakesSdxl(soc))
        }
        // Phones with FP16, and unknown SoCs (allowed, as in unsupportedChip).
        for (soc in listOf("SM8550", "SM8650", "SM8750", "SM8850", "SM9999")) {
            assertTrue(soc, OldChip.phoneTakesSdxl(soc))
        }
    }

    @Test
    fun sdxlIsRefusedOnThe8Gen1Family() {
        // v69: the SDXL graphs and VAE contexts target v75. Normalized like the other chip checks.
        for (soc in listOf("SM8450", "SM8475", " sm8450 ")) {
            assertTrue(soc, OldChip.sdxlNeedsNewerChip(soc))
        }
        // v73 and newer, whatever their FP16 (phoneTakesSdxl refuses SM8635 and SM8735 itself); a
        // chip too old to convert at all (unsupportedChip refuses it first); unknown chips.
        for (soc in listOf("SM8550", "SM8635", "SM8735", "SM8650", "SM8750", "SM8850", "SM8350", "SM9999", "")) {
            assertFalse(soc, OldChip.sdxlNeedsNewerChip(soc))
        }
        // One bound for the phone itself and for a target.
        assertEquals(73, OldChip.SDXL_MIN_ARCH)
        for (target in OldChip.Target.entries) {
            if (target.arch < OldChip.SDXL_MIN_ARCH) assertFalse(target.id, OldChip.allowsSdxl(target))
        }
    }

    @Test
    fun the8Gen1SdxlRefusalComesBeforeTheCopyAndInTheUsersLanguage() {
        // It stood after Converter.importFile (a 6.5 GB copy) as a hard-coded English sentence.
        val service = File("src/main/java/com/abrah/npuforge/ConvertService.kt").readText()
        val conversion = service.substringAfter("conversion = scope.launch")
        val refusal = conversion.indexOf("OldChip.sdxlNeedsNewerChip(Build.SOC_MODEL)")
        assertTrue(refusal >= 0)
        assertTrue(refusal < conversion.indexOf("Converter.importFile("))
        assertTrue(refusal < conversion.indexOf("work.deleteRecursively()"))
        assertFalse(service.contains("SDXL needs Snapdragon"))
        assertFalse(service.contains("socTier() == \"8gen1\""))
        // The VAE build alone is refused too, and the form disables Convert with the same text.
        assertEquals(2, Regex("R\\.string\\.sdxl_chip_too_old").findAll(service).count())
        val form = File("src/main/java/com/abrah/npuforge/MainActivity.kt").readText()
        assertTrue(form.contains("stringResource(R.string.sdxl_chip_too_old, Build.SOC_MODEL)"))
        assertTrue(Regex("val canConvert = [^\\n]*\\n?[^\\n]*!sdxlChipTooOld").containsMatchIn(form))
    }

    @Test
    fun anImportedVaeDoesNotLiftTheSdxlRefusal() {
        // An FP16 VAE zip cannot run on these chips, the plain SDXL UNet is refused there too, and
        // an import is not checked for its tensor types. So no caller may weigh the VAE cache in
        // the refusal: the check takes the chip alone, and both callers use it that way.
        val sources = File("src/main/java/com/abrah/npuforge")
        for ((name, calls) in listOf("ConvertService.kt" to 2, "MainActivity.kt" to 1)) {
            val text = File(sources, name).readText()
            assertEquals(name, calls, Regex("!OldChip\\.phoneTakesSdxl\\(Build\\.SOC_MODEL\\)").findAll(text).count())
            assertFalse(name, Regex("phoneTakesSdxl\\([^)]*\\)\\s*(&&|\\|\\|)\\s*!?SdxlVae").containsMatchIn(text))
        }
    }

    @Test
    fun sdxlIsNotOfferedUntilMeasured() {
        // No target takes SDXL until the SDXL UNet under box64 is measured (OldChip.SDXL_MEASURED);
        // after that, still never v69.
        assertTrue(OldChip.Target.entries.none(OldChip::allowsSdxl))
    }

    @Test
    fun targetIdsRoundTrip() {
        for (t in OldChip.Target.entries) assertEquals(t, OldChip.Target.fromId(t.id))
        assertNull(OldChip.Target.fromId("v79"))
        assertNull(OldChip.Target.fromId(null))
    }

    @Test
    fun configReplacesArchSocAndVtcmOnly() {
        val v73small = OldChip.targetConfig(sd15, OldChip.Target.V73_2MB)
        assertEquals(
            sd15.replace("\"vtcm_mb\": 8", "\"vtcm_mb\": 2").replace("\"soc_model\": 43", "\"soc_model\": 68"),
            v73small,
        )
        // The 8s Gen 3 (SM8635): SoC 68 with 4 MB.
        val v73s = OldChip.targetConfig(sd15, OldChip.Target.V73_4MB)
        assertEquals(
            sd15.replace("\"vtcm_mb\": 8", "\"vtcm_mb\": 4").replace("\"soc_model\": 43", "\"soc_model\": 68"),
            v73s,
        )
        assertTrue(v73s.contains("\"dsp_arch\": \"v73\""))
        val v69 = OldChip.targetConfig(sd15, OldChip.Target.V69)
        assertEquals(sd15.replace("\"v73\"", "\"v69\"").replace("\"soc_model\": 43", "\"soc_model\": 36"), v69)
    }

    @Test
    fun configKeepsTheSdxlFinalizeOptions() {
        val v73 = OldChip.targetConfig(sdxl, OldChip.Target.V73)
        assertEquals(sdxl.replace("\"v75\"", "\"v73\"").replace("\"soc_model\":57", "\"soc_model\":43"), v73)
        assertTrue(v73.contains("\"O\":3.0,\"finalize_config\":{\"source_destructive_ops\":0,\"source_destructive_custom_ops\":0}"))
    }

    @Test
    fun everyShippedTemplateConfigConverts() {
        val assets = File("src/main/assets")
        val configs = assets.walk().filter { it.name == "htp_config.json" }.toList()
        assertTrue("found ${configs.size} template configs", configs.size >= 8)
        for (f in configs) for (t in OldChip.Target.entries) {
            val out = OldChip.targetConfig(f.readText(), t)
            assertTrue(f.path, out.contains(Regex("\"dsp_arch\"\\s*:\\s*\"v${t.arch}\"")))
            assertTrue(f.path, out.contains(Regex("\"soc_model\"\\s*:\\s*${t.socModel}\\b")))
            assertTrue(f.path, out.contains(Regex("\"vtcm_mb\"\\s*:\\s*${t.vtcmMb}\\b")))
            assertTrue(f.path, out.contains(Regex("\"O\"\\s*:\\s*3\\.0")))
        }
    }

    @Test
    fun ownVtcmIsFourOnlyOnThe8sGen3() {
        // An SM8635 has 4 MB VTCM and refuses an 8 MB context ("vtcm size 8388608 unsupported");
        // the SM8735 (8s Gen 4) has 8 MB, measured, and keeps the template config.
        assertEquals(4, OldChip.ownVtcmMb("SM8635"))
        assertEquals(4, OldChip.ownVtcmMb(" sm8635 "))
        for (soc in listOf("SM8735", "SM8550", "SM8650", "SM8750")) assertNull(soc, OldChip.ownVtcmMb(soc))
        // Unknown VTCM: no size is guessed, the template config stays.
        for (soc in listOf("SM7635", "SM7675", "SM7750")) assertNull(soc, OldChip.ownVtcmMb(soc))
        assertEquals(sd15.replace("\"vtcm_mb\": 8", "\"vtcm_mb\": 4"), OldChip.withVtcm(sd15, 4))
        assertEquals(sdxl.replace("\"vtcm_mb\":8", "\"vtcm_mb\":4"), OldChip.withVtcm(sdxl, 4))
    }

    @Test(expected = IllegalArgumentException::class)
    fun aConfigWithoutTheDeviceFailsLoudly() {
        OldChip.targetConfig("{\"graphs\":[{\"vtcm_mb\":8}]}", OldChip.Target.V73)
    }

    @Test
    fun theManifestNamesTheTargetBeforeDetailAndFeatures() {
        val m = Converter.manifestJson(
            CheckpointInfo.Model.SD15_SWAP, listOf("cn", "inp"), "swap_v3", 77,
            CheckpointInfo.PredictionType.EPSILON, "npuforge x", "SM8750", OldChip.Target.V73_2MB,
        )
        assertTrue(m.contains("\"soc\":\"SM8750\",\"target\":{\"id\":\"v73_2mb\",\"dsp_arch\":\"v73\",\"soc_model\":68," +
            "\"vtcm_mb\":2},\"detail\":{"))
        assertTrue(m.endsWith("\"features\":[\"cn\",\"inp\"]}"))
        val small = Converter.manifestJson(
            CheckpointInfo.Model.SD15_SWAP, listOf("cn", "inp"), "swap_v3", 77,
            CheckpointInfo.PredictionType.EPSILON, "npuforge x", "SM8750", OldChip.Target.V73_4MB,
        )
        assertTrue(small.contains("\"target\":{\"id\":\"v73_4mb\",\"dsp_arch\":\"v73\",\"soc_model\":68," +
            "\"vtcm_mb\":4},\"detail\":{"))
        val own = Converter.manifestJson(
            CheckpointInfo.Model.SD15_SWAP, listOf("cn"), "swap_v3", 77,
            CheckpointInfo.PredictionType.EPSILON, "npuforge x", "SM8750",
        )
        assertFalse(own.contains("\"target\""))
    }

    @Test
    fun sdxlVaeCachesAreKeyedByTarget() {
        val phone = SdxlVae.key(null, "SM8750")
        assertTrue(phone.endsWith(";soc-SM8750"))
        val keys = OldChip.Target.entries.map { SdxlVae.key(it, "SM8750") }
        assertEquals(keys.size, keys.toSet().size)
        assertTrue(keys.all { it.contains(OldChip.bundleKey) && it != phone })
    }

    @Test
    fun unpackedToolsAreMadeExecutable() {
        // ZipInputStream drops mode bits; box64 then refuses the generator (2026-12-01 phone run).
        val root = kotlin.io.path.createTempDirectory("oldchip").toFile()
        try {
            assertFalse("a bundle without the generator is not usable", OldChip.markExecutable(root))
            val files = listOf(File(root, "box64"), File(root, "xbin/qnn-context-binary-generator"))
            files.forEach { it.parentFile!!.mkdirs(); it.writeText("x"); it.setExecutable(false, false) }
            // The execute bit is only observable on a POSIX file system (not a Windows host).
            org.junit.Assume.assumeTrue(files.none { it.canExecute() })
            assertTrue(OldChip.markExecutable(root))
            assertTrue(files.all { it.canExecute() })
        } finally {
            root.deleteRecursively()
        }
    }

    @Test
    fun generatorRunsThroughUlexecAndTheBundlesLoader() {
        val cmd = OldChip.generatorCommand(File("/lib"), File("/b"), listOf("--model", "m"))
        assertEquals(
            listOf(
                File("/lib/libulexec.so").absolutePath, File("/b/alib/ld-linux-aarch64.so.1").absolutePath,
                "--library-path", File("/b/alib").absolutePath, File("/b/box64").absolutePath,
                File("/b/xbin/qnn-context-binary-generator").absolutePath, "--model", "m",
            ),
            cmd,
        )
        val env = OldChip.generatorEnv(File("/b"), File("/w"), File("/w/unet.qgr"))
        assertEquals(File("/w").absolutePath, env["HOME"])
        assertEquals(File("/w/unet.qgr").absolutePath, env["GRAPHREC_FILE"])
        assertEquals(File("/b/xlib").absolutePath, env["BOX64_LD_LIBRARY_PATH"])
    }
}
