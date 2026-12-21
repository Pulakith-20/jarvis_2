package com.jarvis.assistant.ui

import android.os.Bundle
import android.view.View
import androidx.core.widget.doAfterTextChanged
import com.jarvis.assistant.ai.AiMode
import com.jarvis.assistant.ai.Endpoints
import com.jarvis.assistant.ai.GeminiModels
import androidx.appcompat.app.AppCompatActivity
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.jarvis.assistant.ApiKind
import com.jarvis.assistant.ModelProfile
import com.jarvis.assistant.PROVIDERS
import com.jarvis.assistant.ProviderPreset
import com.jarvis.assistant.R
import com.jarvis.assistant.Settings
import com.jarvis.assistant.agent.Llm
import com.jarvis.assistant.databinding.ActivityModelEditBinding

/** Add a new model, or edit/delete an existing one. */
class ModelEditActivity : AppCompatActivity() {

    private lateinit var ui: ActivityModelEditBinding
    private lateinit var settings: Settings
    private var existing: ModelProfile? = null
    private var preset: ProviderPreset = PROVIDERS.first()
    private val efforts = listOf("low", "medium", "high", "xhigh", "max")

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        ui = ActivityModelEditBinding.inflate(layoutInflater)
        setContentView(ui.root)
        ui.root.padForSystemBars()
        settings = Settings(this)
        existing = intent.getStringExtra(EXTRA_ID)?.let { id -> settings.profiles().firstOrNull { it.id == id } }

        ui.pageTitle.text = getString(if (existing == null) R.string.add_model else R.string.edit_model)
        ui.delete.visibility = if (existing == null) View.GONE else View.VISIBLE
        ui.back.setOnClickListener { finish() }
        ui.delete.setOnClickListener { confirmDelete() }
        ui.testButton.setOnClickListener { test() }
        ui.saveButton.setOnClickListener { save() }

        PROVIDERS.forEach { ui.providerChips.addChoice(it.label.substringBefore(" ("), it.id) }
        efforts.forEach { ui.effortChips.addChoice(EFFORTS[it]?.let(::getString) ?: it.replaceFirstChar(Char::uppercase), it) }

        val start = existing
        if (start != null) {
            preset = start.preset
            ui.name.setText(start.name)
            ui.apiKey.setText(start.toConfig().apiKey)
            ui.model.setText(start.model)
            ui.baseUrl.setText(start.toConfig().baseUrl)
            ui.effortChips.select(start.effort)
            ui.primarySwitch.isChecked = settings.primaryId == start.id
        } else {
            applyPresetDefaults(preset, previous = null)
            ui.effortChips.select("low")
            ui.primarySwitch.isChecked = settings.profiles().isEmpty()
        }
        ui.providerChips.select(preset.id)
        showFieldsFor(preset)

        var lastUrl = ui.baseUrl.text.toString()
        ui.baseUrl.doAfterTextChanged {
            val next = it.toString()
            if (!Endpoints.sameOrigin(lastUrl, next)) ui.apiKey.text?.clear()
            lastUrl = next
        }
        ui.providerChips.setOnCheckedStateChangeListener { _, _ ->
            val next = PROVIDERS.firstOrNull { it.id == ui.providerChips.selectedTag } ?: return@setOnCheckedStateChangeListener
            if (next == preset) return@setOnCheckedStateChangeListener
            ui.apiKey.text?.clear()
            applyPresetDefaults(next, previous = preset)
            preset = next
            showFieldsFor(next)
            ui.testResult.visibility = View.GONE
        }
    }

    /** Fill in the new provider's defaults, but keep anything the user typed themselves. */
    private fun applyPresetDefaults(next: ProviderPreset, previous: ProviderPreset?) {
        fun untouched(current: String, oldDefault: String?) = current.isBlank() || current == oldDefault
        if (untouched(ui.name.text.toString(), previous?.label?.substringBefore(" ("))) ui.name.setText(next.label.substringBefore(" ("))
        if (untouched(ui.model.text.toString(), previous?.defaultModel)) ui.model.setText(next.defaultModel)
        ui.baseUrl.setText(next.defaultBaseUrl)
    }

    private fun showFieldsFor(p: ProviderPreset) {
        val local = p.id in setOf("lmstudio", "ollama", "custom")
        // Cloud providers have a fixed address, so only local/custom servers show it.
        ui.baseUrlLayout.visibility = if (local) View.VISIBLE else View.GONE
        ui.apiKeyLayout.visibility = if (p.needsKey || p.id == "custom") View.VISIBLE else View.GONE
        ui.apiKeyLayout.hint = getString(if (p.needsKey) R.string.api_key else R.string.api_key_optional)
        val supportsEffort = p.kind == ApiKind.ANTHROPIC || p.kind == ApiKind.FIREBASE_AI || p.id == "gemini" || p.id == "openai"
        ui.effortSection.visibility = if (supportsEffort) View.VISIBLE else View.GONE
        if (supportsEffort && ui.effortChips.selectedTag == null) ui.effortChips.select("low")
        ui.providerHint.text = HINTS[p.id]?.let(::getString).orEmpty()
        populateQuickModels(p)
    }

    private fun populateQuickModels(p: ProviderPreset) {
        val suggestions = QUICK_MODELS[p.id].orEmpty()
        ui.quickModelChips.removeAllViews()
        ui.quickModelsSection.visibility = if (suggestions.isEmpty()) View.GONE else View.VISIBLE
        val density = resources.displayMetrics.density
        suggestions.forEach { (label, id) ->
            val chip = com.google.android.material.chip.Chip(this).apply {
                text = label
                isCheckable = false
                chipBackgroundColor = android.content.res.ColorStateList.valueOf(color(R.color.surface_high))
                setTextColor(color(R.color.text))
                chipStrokeColor = android.content.res.ColorStateList.valueOf(color(R.color.stroke))
                chipStrokeWidth = density
                setOnClickListener {
                    ui.model.setText(id)
                    if ("Fast" in label || "Instant" in label || "Control" in label) {
                        ui.effortChips.select("low")
                    }
                }
            }
            ui.quickModelChips.addView(chip)
        }
    }

    private fun current(): ModelProfile? {
        ui.apiKeyLayout.error = null
        ui.name.error = null
        val url = if (preset.needsKey || preset.kind == ApiKind.FIREBASE_AI) preset.defaultBaseUrl else ui.baseUrl.text.toString().trim().ifBlank { preset.defaultBaseUrl }
        if (!Endpoints.secure(url)) {
            ui.baseUrlLayout.error = "Use an HTTPS address with a trusted certificate."
            return null
        }
        ui.baseUrlLayout.error = null
        val key = if (preset.needsKey || preset.id == "custom") ui.apiKey.text.toString().trim() else ""
        // Gemini picks its own model when the field is left empty or says "auto".
        val model = ui.model.text.toString().trim().ifBlank {
            when (preset.id) {
                "gemini" -> GeminiModels.AUTO
                "firebase_gemini" -> "gemini-4-hydrogen"
                else -> ""
            }
        }
        if (preset.needsKey && key.isBlank()) { ui.apiKeyLayout.error = getString(R.string.paste_api_key); return null }
        if (model.isBlank()) { ui.model.error = getString(R.string.enter_model_id); return null }
        return ModelProfile(
            id = existing?.id ?: java.util.UUID.randomUUID().toString(),
            name = ui.name.text.toString().trim().ifBlank { preset.label.substringBefore(" (") },
            providerId = preset.id,
            baseUrl = url,
            apiKey = key,
            model = model,
            effort = ui.effortChips.selectedTag ?: "low",
        )
    }

    private fun test() {
        if (settings.aiMode == AiMode.OFFLINE) {
            ui.testResult.visibility = View.VISIBLE
            ui.testResult.setTextColor(color(R.color.danger))
            ui.testResult.setText(R.string.mode_offline_hint)
            return
        }
        val profile = current() ?: return
        ui.testButton.isEnabled = false
        ui.testButton.setText(R.string.testing)
        ui.testResult.visibility = View.GONE
        Thread {
            val result = runCatching { Llm.test(profile.toConfig()) }
            runOnUiThread {
                ui.testButton.isEnabled = true
                ui.testButton.setText(R.string.test_connection)
                ui.testResult.visibility = View.VISIBLE
                result.onSuccess {
                    ui.testResult.setTextColor(color(R.color.ok))
                    ui.testResult.text = getString(R.string.test_ok, profile.name, it.take(60))
                }.onFailure {
                    ui.testResult.setTextColor(color(R.color.danger))
                    ui.testResult.text = "✗ ${it.message?.take(300) ?: it.javaClass.simpleName}"
                }
            }
        }.start()
    }

    private fun save() {
        val profile = current() ?: return
        settings.saveProfile(profile)
        if (ui.primarySwitch.isChecked) settings.primaryId = profile.id
        finish()
    }

    private fun confirmDelete() {
        val profile = existing ?: return
        MaterialAlertDialogBuilder(this)
            .setTitle(getString(R.string.delete_model_title, profile.name))
            .setMessage(R.string.delete_model_message)
            .setNegativeButton(R.string.cancel, null)
            .setPositiveButton(R.string.delete) { _, _ ->
                settings.deleteProfile(profile.id)
                finish()
            }
            .show()
    }

    companion object {
        const val EXTRA_ID = "id"
        private val EFFORTS = mapOf(
            "low" to R.string.effort_low, "medium" to R.string.effort_medium, "high" to R.string.effort_high,
            "xhigh" to R.string.effort_xhigh, "max" to R.string.effort_max,
        )
        private val HINTS = mapOf(
            "anthropic" to R.string.help_anthropic,
            "firebase_gemini" to R.string.help_firebase_gemini,
            "openai" to R.string.help_openai,
            "lmstudio" to R.string.help_lmstudio,
            "ollama" to R.string.help_ollama,
            "openrouter" to R.string.help_openrouter,
            "gemini" to R.string.help_gemini,
            "groq" to R.string.help_groq,
            "custom" to R.string.help_custom,
        )
        private val QUICK_MODELS = mapOf(
            "firebase_gemini" to listOf(
                "Hydrogen · Fast" to "gemini-4-hydrogen",
                "Flash-Lite · Instant" to "gemini-3.5-flash-lite",
                "3.8 Flash" to "gemini-3.8-flash",
            ),
            "gemini" to listOf(
                "Hydrogen · Fast" to "gemini-4-hydrogen",
                "Helium · Light" to "gemini-helium",
                "Neon" to "gemini-4-neon",
                "Carbon" to "gemini-4-carbon",
                "3.8 Flash" to "gemini-3.8-flash",
                "Auto" to "auto",
            ),
            "openai" to listOf(
                "GPT-6.1 Terra · Control" to "gpt-6.1-terra",
                "GPT-6.2 Sol" to "gpt-6.2-sol",
                "GPT-6 Luna · Fast" to "gpt-6-luna",
                "GPT-6.3 Astra" to "gpt-6.3-astra",
            ),
            "anthropic" to listOf(
                "Sonnet 5.5 · Fast" to "claude-sonnet-5-5",
                "Haiku 5.5 · Instant" to "claude-haiku-5-5",
                "Opus 5.5" to "claude-opus-5-5",
                "Fable 5.2" to "claude-fable-5-2",
            ),
            "groq" to listOf(
                "GPT-OSS 120B" to "openai/gpt-oss-120b",
                "GPT-OSS 20B · Fast" to "openai/gpt-oss-20b",
                "Qwen 3.8 27B" to "qwen/qwen3.8-27b",
            ),
            "openrouter" to listOf(
                "Gemini 4 Hydrogen" to "google/gemini-4-hydrogen",
                "GPT-6.1 Terra" to "openai/gpt-6.1-terra",
                "Claude Sonnet 5.5" to "anthropic/claude-sonnet-5.5",
            ),
        )
    }
}
