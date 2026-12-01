package com.abrah.npuforge

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.security.MessageDigest

/** [SpeedLora]: the picker's default strength, speed-LoRA recognition, `config.json` and the manifest record. */
class SpeedLoraTest {

    private fun recipe(vararg names: String?) = SpeedLora.recipeFor(names.toList())

    @Test
    fun aNewLoraStartsAtFullStrength() {
        assertEquals(1.0f, SpeedLora.DEFAULT_STRENGTH)
    }

    @Test
    fun theSpeedLorasOfTheNotesAreRecognisedByFileName() {
        // The seven files of notes/2026-12-01-speed-loras.md section 2, by their published names.
        assertEquals(SpeedLora.Recipe("dmd2", "lcm_trailing", 8, 1.0), recipe("dmd2_sdxl_4step_lora.safetensors"))
        assertEquals("dmd2", recipe("dmd2_sdxl_4step_lora_fp16.safetensors")?.kind)
        assertEquals(SpeedLora.Recipe("lightning", "dpm", 4, 1.0), recipe("sdxl_lightning_4step_lora.safetensors"))
        assertEquals(SpeedLora.Recipe("lightning", "dpm", 8, 1.0), recipe("sdxl_lightning_8step_lora.safetensors"))
        assertEquals(SpeedLora.Recipe("lcm", "lcm", 8, 1.0), recipe("lcm-lora-sdxl.safetensors"))
        assertEquals(SpeedLora.Recipe("hyper", "dpm", 8, 1.0), recipe("Hyper-SDXL-8steps-lora.safetensors"))
        assertEquals(SpeedLora.Recipe("hyper_cfg", "dpm", 12, 5.0), recipe("Hyper-SDXL-12steps-CFG-lora.safetensors"))
        assertEquals(SpeedLora.Recipe("turbo", "dpm", 8, 1.0), recipe("sdxl_turbo_lora.safetensors"))
    }

    @Test
    fun civitaiCamelCaseNamesAreRecognised() {
        // The DMD2 phone report's adapter label (docs/SDXL-INVESTIGATION.md).
        assertEquals("dmd2", recipe("dmd2Sdxl4stepLora.LhSd.safetensors")?.kind)
        assertEquals(SpeedLora.Recipe("lightning", "dpm", 4, 1.0), recipe("sdxlLightning4stepLora.safetensors"))
        assertEquals(SpeedLora.Recipe("hyper", "dpm", 8, 1.0), recipe("hyperSdxl8stepLora.safetensors"))
        assertEquals("lcm", recipe("LCM_LoRA_SDXL.safetensors")?.kind)
        assertEquals("lcm", recipe("sdxlLcmLora.safetensors")?.kind)
    }

    @Test
    fun headerMetadataNamesAreUsedWhenTheFileNameSaysNothing() {
        // The LCM-LoRA's Hugging Face file is pytorch_lora_weights.safetensors.
        assertNull(recipe("pytorch_lora_weights.safetensors"))
        assertEquals("lcm", recipe("pytorch_lora_weights.safetensors", null, "lcm-lora-sdxl")?.kind)
        // The first name that matches decides.
        assertEquals("dmd2", recipe("dmd2_sdxl_4step_lora.safetensors", "sdxl_lightning_8step")?.kind)
    }

    @Test
    fun styleLorasAreNotSpeedLoras() {
        for (n in listOf(
            "add-detail-xl.safetensors", "pixel-art-xl.safetensors", "lightning_bolts_concept.safetensors",
            "Lightning Style XL.safetensors", "ClcmStyle.safetensors", "hypercolor_v2.safetensors",
            "admdx.safetensors", "sd_xl_offset_example-lora_1.0.safetensors", "",
        )) assertNull(n, recipe(n))
    }

    @Test
    fun theStepCountComesFromTheName() {
        assertEquals(4, SpeedLora.stepsIn("sdxl_lightning_4step_lora"))
        assertEquals(12, SpeedLora.stepsIn("hyper-sdxl-12steps-cfg-lora"))
        assertEquals(2, SpeedLora.stepsIn("sdxl_lightning_2-step_lora"))
        assertNull(SpeedLora.stepsIn("sdxl_lightning_lora"))
        assertNull(SpeedLora.stepsIn("sdxl_lightning_99steps"))
    }

    @Test
    fun configJsonUsesNightmaresKeysAndSamplerIds() {
        // CustomModels.Config.read: default_scheduler (one of ModelCatalog.SCHEDULERS), default_steps, default_cfg.
        assertEquals(
            "{\"default_scheduler\":\"lcm_trailing\",\"default_steps\":8,\"default_cfg\":1.0}",
            SpeedLora.configJson(SpeedLora.Recipe("dmd2", "lcm_trailing", 8, 1.0)),
        )
        // Nightmare 1.6.360's SAMPLERS; `lcm_trailing` ("LCM Trailing (DMD2)") is new there.
        val nightmareSamplers = setOf(
            "dpm", "dpm_sde", "dpm3", "dpm3_sde", "dpmpp_sde", "euler_a", "euler", "lcm", "lcm_trailing",
        )
        for (n in listOf("dmd2.safetensors", "lcm-lora.safetensors", "sdxl_lightning_4step.safetensors",
            "hyper-sdxl-8steps.safetensors", "hyper-sdxl-12steps-cfg.safetensors", "turbo_lora.safetensors")) {
            val r = recipe(n)!!
            assertTrue(n, r.scheduler in nightmareSamplers)
            assertTrue(n, r.steps in 1..50)
            assertTrue(n, r.cfg in 1.0..20.0)
        }
    }

    @Test
    fun theFirstPositiveSpeedLoraDecidesTheExportsSettings() {
        val style = SpeedLora.Baked("add-detail-xl.safetensors", 1.0f, "0123456789", null)
        val dmd = SpeedLora.Baked("dmd2.safetensors", 1.0f, "abcdef0123", SpeedLora.Recipe("dmd2", "lcm_trailing", 8, 1.0))
        val lightning = SpeedLora.Baked("l.safetensors", 1.0f, "ffffffffff", SpeedLora.Recipe("lightning", "dpm", 4, 1.0))
        assertNull(SpeedLora.exportRecipe(emptyList()))
        assertNull(SpeedLora.exportRecipe(listOf(style)))
        assertEquals("dmd2", SpeedLora.exportRecipe(listOf(style, dmd, lightning))?.kind)
        assertEquals("lightning", SpeedLora.exportRecipe(listOf(dmd.copy(strength = 0f), lightning))?.kind)
    }

    @Test
    fun dmd2SamplesOnLcmTrailingAndTheOtherRecipesAreUnchanged() {
        // DMD2 is right only on LCM-type sampling (notes/2026-12-01-speed-loras.md 9a); LCM Trailing
        // runs its distilled timesteps (999/749/499/249 at 4 steps). Steps and CFG stay 8 and 1.0.
        assertEquals("lcm_trailing", recipe("dmd2_sdxl_4step_lora.safetensors")?.scheduler)
        assertEquals("lcm", recipe("lcm-lora-sdxl.safetensors")?.scheduler)
        assertEquals("dpm", recipe("sdxl_lightning_4step_lora.safetensors")?.scheduler)
    }

    @Test
    fun theHashPrefixIsCivitaisAutoV2Length() {
        val digest = MessageDigest.getInstance("SHA-256").digest("abc".toByteArray())
        assertEquals("ba7816bf8f", SpeedLora.hashPrefix(digest))
    }

    @Test
    fun theManifestRecordsBakedLorasBeforeFeatures() {
        val baked = listOf(
            SpeedLora.Baked("dmd2_sdxl_4step_lora.safetensors", 1.0f, "abcdef0123", SpeedLora.Recipe("dmd2", "lcm_trailing", 8, 1.0)),
            SpeedLora.Baked("my \"style\".safetensors", 0.8f, "0123456789", null),
        )
        val m = Converter.manifestJson(
            CheckpointInfo.Model.SDXL, emptyList(), "template_sdxl", 231,
            CheckpointInfo.PredictionType.EPSILON, "npuforge x", "SM8750", bakedLoras = baked,
        )
        assertTrue(m, m.contains(
            "\"baked_loras\":[{\"name\":\"dmd2_sdxl_4step_lora.safetensors\",\"strength\":1.0," +
                "\"sha256\":\"abcdef0123\",\"speed\":\"dmd2\"},{\"name\":\"my \\\"style\\\".safetensors\"," +
                "\"strength\":0.8,\"sha256\":\"0123456789\"}],",
        ))
        assertTrue(m.indexOf("\"baked_loras\"") < m.indexOf("\"features\""))
        assertTrue(m.endsWith("\"features\":[]}"))
        // No baked LoRA, no key: the manifest of a plain export is unchanged.
        val plain = Converter.manifestJson(
            CheckpointInfo.Model.SDXL, emptyList(), "template_sdxl", 231,
            CheckpointInfo.PredictionType.EPSILON, "npuforge x", "SM8750",
        )
        assertFalse(plain.contains("baked_loras"))
    }
}
