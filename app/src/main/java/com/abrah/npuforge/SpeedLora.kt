package com.abrah.npuforge

import java.util.Locale

/**
 * Baked LoRAs: the picker's default strength, speed (step-distillation) LoRA recognition, and the
 * render settings an export carries for one (notes/2026-12-01-speed-loras.md, sections 3 and 7).
 *
 * Why it matters: each UNet call costs the same with or without a speed LoRA baked in, so the
 * speed-up is only the call count. Nightmare opens an import without `config.json` at DPM++ 2M,
 * 20 steps, CFG 7.5 (40 UNet calls), so a baked DMD2 gave no speed-up until three settings were
 * changed by hand. CFG exactly 1.0 skips the unconditional pass.
 */
object SpeedLora {

    /**
     * The strength a newly added LoRA starts at. Speed LoRAs are made for 1.0, and style LoRAs are
     * commonly published at 1.0 too (it was 0.8 up to 1.0.12; Nightmare's picker also starts at 1.0).
     */
    const val DEFAULT_STRENGTH = 1.0f

    /**
     * The settings an export with this LoRA baked in should open with, in Nightmare's (and Local
     * Dream's) `config.json` terms: `default_scheduler` must be one of Nightmare's
     * `ModelCatalog.SCHEDULERS` (an unknown one is dropped there, so Nightmare before 1.6.360,
     * which lacks `lcm_trailing`, opens a DMD2 export at its own default sampler),
     * `default_steps` 1..50, `default_cfg` 1..20.
     */
    data class Recipe(val kind: String, val scheduler: String, val steps: Int, val cfg: Double)

    private const val SEP = "[^a-z0-9]"
    /**
     * `4step`, `4-step`, `_8steps`, and CivitAI's camel case lowercased (`sdxllightning4steplora`):
     * the distilled step count a name gives.
     */
    private val STEP_COUNT = Regex("(?:^|$SEP|[a-z])(\\d{1,2})$SEP?steps?")
    /** Each starts at a word start: `dmd2_sdxl_4step_lora`, `dmd2sdxl4steplora`, `lcm-lora-sdxl`. */
    private val DMD = Regex("(?:^|$SEP)dmd")
    private val LCM = Regex("(?:^|$SEP)lcm|lcm$SEP?lora")
    private val TURBO = Regex("(?:^|$SEP)turbo")
    private val HYPER = Regex("(?:^|$SEP)hyper$SEP?sd(?:xl)?")
    private val HYPER_CFG = Regex("steps?$SEP?cfg")

    internal fun stepsIn(name: String): Int? =
        STEP_COUNT.find(name)?.groupValues?.get(1)?.toIntOrNull()?.takeIf { it in 1..50 }

    /**
     * The recipe for a LoRA known by these names (its file name, then header metadata such as
     * `ss_output_name` and `modelspec.title`), or null when none names a speed LoRA. Small on
     * purpose; the first name that matches decides. Samplers per the speed-LoRA notes, section 7:
     *
     * | LoRA | sampler | steps | CFG |
     * |---|---|---|---|
     * | DMD2 | `lcm_trailing` (Nightmare 1.6.360+) | 8 (as Nightmare's own DMD2 models) | 1 |
     * | LCM-LoRA | `lcm` | 8 | 1 |
     * | SDXL-Lightning N-step (the step count must be in the name) | `dpm` | N | 1 |
     * | Hyper-SD N-step | `dpm` | N (8 if unnamed) | 1 |
     * | Hyper-SD N-step **CFG** (trained with guidance) | `dpm` | N (12 if unnamed) | 5 |
     * | Turbo | `dpm` | 8 | 1 |
     *
     * `dpm`, not Euler, for Lightning, Hyper and Turbo: Nightmare's Euler trailing timesteps skip
     * the highest-noise step at 4 to 8 steps (notes, section 3); DPM++ 2M's list is right.
     * `lcm_trailing` for DMD2: LCM on the trailing timesteps DMD2 was distilled on (999/749/499/249
     * at 4 steps; plain `lcm` gives 999/759/499/259). DMD2 is right only on LCM-type sampling and
     * turns textured or washed out on any Euler list (notes, section 9a).
     */
    fun recipeFor(names: List<String?>): Recipe? {
        for (raw in names) {
            val name = raw?.lowercase(Locale.ROOT)?.substringAfterLast('/')?.trim().orEmpty()
            if (name.isEmpty()) continue
            val steps = stepsIn(name)
            val recipe = when {
                DMD.containsMatchIn(name) -> Recipe("dmd2", "lcm_trailing", 8, 1.0)
                LCM.containsMatchIn(name) -> Recipe("lcm", "lcm", 8, 1.0)
                // ⚠ With its step count only: "lightning" alone is as likely a concept LoRA.
                name.contains("lightning") && steps != null -> Recipe("lightning", "dpm", steps, 1.0)
                HYPER.containsMatchIn(name) ->
                    if (HYPER_CFG.containsMatchIn(name)) Recipe("hyper_cfg", "dpm", steps ?: 12, 5.0)
                    else Recipe("hyper", "dpm", steps ?: 8, 1.0)
                TURBO.containsMatchIn(name) -> Recipe("turbo", "dpm", 8, 1.0)
                else -> null
            }
            if (recipe != null) return recipe
        }
        return null
    }

    /**
     * A LoRA baked into an export, for the manifest's `baked_loras`: its file name, strength, the
     * first [HASH_PREFIX] hex digits of its SHA-256 and, for a speed LoRA, its [Recipe].
     */
    data class Baked(val name: String, val strength: Float, val sha256: String, val recipe: Recipe?)

    /** CivitAI's AutoV2 hash length: the first 10 hex digits of the file's SHA-256. */
    const val HASH_PREFIX = 10

    /** The first [HASH_PREFIX] lowercase hex digits of a SHA-256 digest. */
    fun hashPrefix(digest: ByteArray): String =
        digest.joinToString("") { "%02x".format(it.toInt() and 0xff) }.take(HASH_PREFIX)

    /**
     * The `config.json` for an export whose first baked speed LoRA ([recipeFor]) is [recipe]:
     * Nightmare's `CustomModels.Config.read` keys, which are Local Dream's.
     */
    fun configJson(recipe: Recipe): String =
        "{\"default_scheduler\":\"${recipe.scheduler}\",\"default_steps\":${recipe.steps}," +
            "\"default_cfg\":${recipe.cfg}}"

    /** The recipe of the first baked speed LoRA with a positive strength, or null. */
    fun exportRecipe(baked: List<Baked>): Recipe? = baked.firstOrNull { it.strength > 0f && it.recipe != null }?.recipe
}
