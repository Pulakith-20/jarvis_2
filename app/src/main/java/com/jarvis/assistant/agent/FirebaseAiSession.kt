package com.jarvis.assistant.agent

import android.util.Log
import com.google.firebase.Firebase
import com.google.firebase.ai.GenerativeModel
import com.google.firebase.ai.ai
import com.google.firebase.ai.type.Content
import com.google.firebase.ai.type.FunctionCallPart
import com.google.firebase.ai.type.FunctionDeclaration
import com.google.firebase.ai.type.FunctionResponsePart
import com.google.firebase.ai.type.InlineDataPart
import com.google.firebase.ai.type.Part
import com.google.firebase.ai.type.QuotaExceededException
import com.google.firebase.ai.type.RequestTimeoutException
import com.google.firebase.ai.type.Schema
import com.google.firebase.ai.type.ServerException
import com.google.firebase.ai.type.TextPart
import com.google.firebase.ai.type.ThinkingLevel
import com.google.firebase.ai.type.Tool
import com.google.firebase.ai.type.content
import com.google.firebase.ai.type.generationConfig
import com.google.firebase.ai.type.thinkingConfig
import com.jarvis.assistant.ProviderConfig
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.async
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonNull
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.util.UUID

/**
 * Keyless Gemini session powered by Firebase AI Logic (`Firebase.ai`) and App Check.
 * Streams responses for low latency, supports multimodal screenshots and tool calling,
 * and pairs the primary model (default `gemini-4-hydrogen`, `ThinkingLevel.LOW`) with
 * automatic transient failover to `gemini-3.5-flash-lite` (`ThinkingLevel.MINIMAL`).
 */
class FirebaseAiSession(
    private val config: ProviderConfig,
    private val system: String,
    private val tools: List<ToolSpec>,
) : ChatSession {

    private var statusListener: ((String) -> Unit)? = null
    private val history = mutableListOf<Content>()
    private val callIdToName = mutableMapOf<String, String>()
    @Volatile private var activeJob: Job? = null
    @Volatile private var cancelled = false

    private val primaryModelName: String =
        config.model.trim().takeIf { it.isNotEmpty() && !it.equals("auto", ignoreCase = true) }
            ?: DEFAULT_PRIMARY_MODEL

    private val primaryLevel: ThinkingLevel = resolveThinkingLevel(primaryModelName, config.effort)
    private val fallbackLevel: ThinkingLevel = resolveThinkingLevel(FALLBACK_MODEL, "minimal")

    private val firebaseTools: List<Tool>? = tools.takeIf { it.isNotEmpty() }?.let { list ->
        listOf(Tool.functionDeclarations(list.map(::toFunctionDeclaration)))
    }

    private fun buildModel(modelName: String, level: ThinkingLevel): GenerativeModel =
        Firebase.ai.generativeModel(
            modelName = modelName,
            generationConfig = generationConfig {
                thinkingConfig = thinkingConfig {
                    thinkingLevel = level
                }
            },
            systemInstruction = system.takeIf { it.isNotBlank() }?.let { content { text(it) } },
            tools = firebaseTools,
        )

    private val primaryModel: GenerativeModel by lazy {
        buildModel(primaryModelName, primaryLevel)
    }

    private val fallbackModel: GenerativeModel by lazy {
        buildModel(FALLBACK_MODEL, fallbackLevel)
    }

    override fun onStatus(listener: (String) -> Unit) {
        statusListener = listener
    }

    override fun cancel() {
        cancelled = true
        activeJob?.cancel()
    }

    override fun seedHistory(exchanges: List<Pair<String, String>>) {
        for ((user, assistant) in exchanges) {
            if (user.isNotBlank()) history += content("user") { text(user) }
            if (assistant.isNotBlank()) history += content("model") { text(assistant) }
        }
    }

    override fun send(userText: String?, toolOutputs: List<ToolOutput>): AssistantTurn =
        send(userText, toolOutputs) {}

    override fun send(
        userText: String?,
        toolOutputs: List<ToolOutput>,
        onText: (String) -> Unit,
    ): AssistantTurn {
        if (cancelled) throw IOException("Cancelled.")

        val userParts = mutableListOf<Part>()
        if (toolOutputs.isNotEmpty()) {
            for (out in toolOutputs) {
                val fnName = callIdToName[out.callId] ?: out.callId
                val payload = JsonObject(
                    mapOf(
                        "result" to JsonPrimitive(out.text),
                        "is_error" to JsonPrimitive(out.isError),
                    )
                )
                userParts += FunctionResponsePart(
                    name = fnName,
                    response = payload,
                    id = out.callId,
                )
                out.imageJpeg?.let { jpeg ->
                    userParts += InlineDataPart(jpeg, "image/jpeg")
                }
            }
        }
        if (!userText.isNullOrBlank()) {
            userParts += TextPart(userText)
        }
        require(userParts.isNotEmpty()) { "Empty turn sent to Gemini." }

        val userContent = Content(role = "user", parts = userParts)
        val contents = history.toList() + userContent

        return runBlocking {
            val deferred = async { runWithFallback(contents, onText) }
            activeJob = deferred
            try {
                val result = deferred.await()
                history += userContent
                if (result.rawModelParts.isNotEmpty()) {
                    history += Content(role = "model", parts = result.rawModelParts)
                }
                result.turn
            } catch (e: TimeoutCancellationException) {
                Log.e(TAG, "Gemini request timed out after fallback attempt", e)
                throw IOException("Gemini timed out. Please try again.", e)
            } catch (e: CancellationException) {
                throw IOException("Cancelled.", e)
            } catch (e: QuotaExceededException) {
                Log.e(TAG, "Gemini quota exceeded", e)
                throw RateLimited("Gemini is temporarily rate limited. Please try again in a moment.")
            } catch (e: Exception) {
                Log.e(TAG, "Firebase AI request failed (${e.javaClass.simpleName}): ${e.message}", e)
                val msg = e.localizedMessage?.takeIf { it.isNotBlank() } ?: e.javaClass.simpleName
                throw IOException("Gemini error: $msg", e)
            } finally {
                if (activeJob === deferred) activeJob = null
            }
        }
    }

    private data class StreamResult(
        val turn: AssistantTurn,
        val rawModelParts: List<Part>,
    )

    private suspend fun runWithFallback(
        contents: List<Content>,
        onText: (String) -> Unit,
    ): StreamResult {
        var emittedAnyText = false
        try {
            return withTimeout(PRIMARY_TIMEOUT_MS) {
                streamTurn(primaryModel, contents) { delta ->
                    emittedAnyText = true
                    onText(delta)
                }
            }
        } catch (e: TimeoutCancellationException) {
            currentCoroutineContext().ensureActive()
            if (primaryModelName == FALLBACK_MODEL || emittedAnyText) throw e
            Log.w(TAG, "Primary model $primaryModelName timed out after ${PRIMARY_TIMEOUT_MS}ms; failing over to $FALLBACK_MODEL", e)
            statusListener?.invoke("$primaryModelName timed out, switching to $FALLBACK_MODEL…")
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            if (primaryModelName == FALLBACK_MODEL || emittedAnyText || !isTransientAiFailure(e)) {
                throw e
            }
            Log.w(TAG, "Primary model $primaryModelName hit transient error; failing over to $FALLBACK_MODEL", e)
            statusListener?.invoke("$primaryModelName busy, switching to $FALLBACK_MODEL…")
        }

        return withTimeout(FALLBACK_TIMEOUT_MS) {
            streamTurn(fallbackModel, contents, onText)
        }
    }

    private suspend fun streamTurn(
        model: GenerativeModel,
        contents: List<Content>,
        onText: (String) -> Unit,
    ): StreamResult {
        val textBuf = StringBuilder()
        val calls = mutableListOf<ToolCall>()
        val rawParts = mutableListOf<Part>()
        var stopNote: String? = null

        model.generateContentStream(contents).collect { chunk ->
            if (cancelled) throw CancellationException("Cancelled by user.")
            val candidate = chunk.candidates.firstOrNull()
            val parts = candidate?.content?.parts.orEmpty()
            for (part in parts) {
                rawParts += part
                when (part) {
                    is TextPart -> {
                        val t = part.text
                        if (t.isNotEmpty()) {
                            textBuf.append(t)
                            onText(t)
                        }
                    }
                    is FunctionCallPart -> {
                        val callId = part.id?.takeIf { it.isNotBlank() } ?: UUID.randomUUID().toString()
                        callIdToName[callId] = part.name
                        calls += ToolCall(callId, part.name, jsonElementToOrgJson(part.args))
                    }
                    else -> Unit
                }
            }
            val finish = candidate?.finishReason?.name
            if (finish != null && finish != "STOP" && finish != "MAX_TOKENS") {
                stopNote = "Stopped: $finish"
            }
        }

        val coalescedParts = buildList {
            val pendingText = StringBuilder()
            for (part in rawParts) {
                if (part is TextPart) {
                    pendingText.append(part.text)
                } else {
                    if (pendingText.isNotEmpty()) {
                        add(TextPart(pendingText.toString()))
                        pendingText.clear()
                    }
                    add(part)
                }
            }
            if (pendingText.isNotEmpty()) add(TextPart(pendingText.toString()))
        }
        return StreamResult(
            turn = AssistantTurn(
                text = textBuf.toString().trim(),
                toolCalls = calls,
                stopNote = if (calls.isEmpty() && textBuf.isBlank()) stopNote else null,
            ),
            rawModelParts = coalescedParts,
        )
    }

    private fun isTransientAiFailure(e: Exception): Boolean {
        if (e is RequestTimeoutException || e is QuotaExceededException) return true
        if (e is ServerException) {
            val message = e.message.orEmpty().lowercase()
            if ("app check" in message || NON_TRANSIENT_HTTP_STATUS_REGEX.containsMatchIn(message)) {
                return false
            }
            return TRANSIENT_HTTP_STATUS_REGEX.containsMatchIn(message) ||
                TRANSIENT_SERVER_ERROR_PHRASES.any { phrase -> phrase in message }
        }
        return false
    }

    companion object {
        private const val TAG = "FirebaseAiSession"
        const val DEFAULT_PRIMARY_MODEL = "gemini-4-hydrogen"
        const val FALLBACK_MODEL = "gemini-3.5-flash-lite"
        private const val PRIMARY_TIMEOUT_MS = 25_000L
        private const val FALLBACK_TIMEOUT_MS = 35_000L

        private val TRANSIENT_HTTP_STATUS_REGEX = Regex("\\b(?:429|503|504)\\b")
        private val NON_TRANSIENT_HTTP_STATUS_REGEX = Regex("\\b(?:400|401|403)\\b")
        private val TRANSIENT_SERVER_ERROR_PHRASES = listOf(
            "unavailable",
            "overloaded",
            "high demand",
            "resource exhausted",
            "resource_exhausted",
            "quota",
            "rate limit",
            "too many requests",
            "deadline exceeded",
        )

        internal fun resolveThinkingLevel(modelName: String, effort: String): ThinkingLevel {
            val m = modelName.lowercase()
            val isFlashLite = "flash-lite" in m || "lite" in m
            return when (effort.lowercase().trim()) {
                "minimal" -> if (isFlashLite) ThinkingLevel.MINIMAL else ThinkingLevel.LOW
                "low" -> ThinkingLevel.LOW
                "medium" -> ThinkingLevel.MEDIUM
                "high", "xhigh", "max" -> ThinkingLevel.HIGH
                else -> if (isFlashLite) ThinkingLevel.MINIMAL else ThinkingLevel.LOW
            }
        }

        private fun toFunctionDeclaration(spec: ToolSpec): FunctionDeclaration {
            val paramsObj = spec.parameters.optJSONObject("properties") ?: JSONObject()
            val requiredList = mutableListOf<String>()
            val reqArr = spec.parameters.optJSONArray("required")
            if (reqArr != null) {
                for (i in 0 until reqArr.length()) requiredList += reqArr.optString(i)
            }
            val props = mutableMapOf<String, Schema>()
            val optional = mutableListOf<String>()
            val keys = paramsObj.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                props[k] = toSchema(paramsObj.getJSONObject(k))
                if (k !in requiredList) optional += k
            }
            return FunctionDeclaration(
                name = spec.name,
                description = spec.description,
                parameters = props,
                optionalParameters = optional,
            )
        }

        private fun toSchema(obj: JSONObject): Schema {
            val description = obj.optString("description").ifBlank { null }
            val enumArr = obj.optJSONArray("enum")
            if (enumArr != null && enumArr.length() > 0) {
                val values = (0 until enumArr.length()).map { enumArr.optString(it) }
                return Schema.enumeration(values, description = description)
            }
            return when (obj.optString("type")) {
                "integer" -> Schema.integer(description = description)
                "number" -> Schema.double(description = description)
                "boolean" -> Schema.boolean(description = description)
                "array" -> {
                    val itemObj = obj.optJSONObject("items") ?: JSONObject().put("type", "string")
                    Schema.array(toSchema(itemObj), description = description)
                }
                "object" -> {
                    val subProps = obj.optJSONObject("properties") ?: JSONObject()
                    val subReq = obj.optJSONArray("required")?.let { arr ->
                        (0 until arr.length()).map { arr.optString(it) }.toSet()
                    } ?: emptySet()
                    val map = mutableMapOf<String, Schema>()
                    val opt = mutableListOf<String>()
                    val it = subProps.keys()
                    while (it.hasNext()) {
                        val k = it.next()
                        map[k] = toSchema(subProps.getJSONObject(k))
                        if (k !in subReq) opt += k
                    }
                    Schema.obj(map, optionalProperties = opt, description = description)
                }
                else -> Schema.string(description = description)
            }
        }

        private fun jsonElementToOrgJson(args: Map<String, JsonElement>): JSONObject {
            val out = JSONObject()
            for ((k, v) in args) out.put(k, toOrgValue(v))
            return out
        }

        private fun toOrgValue(el: JsonElement): Any = when (el) {
            is JsonNull -> JSONObject.NULL
            is JsonPrimitive -> when {
                el.isString -> el.content
                el.content == "true" -> true
                el.content == "false" -> false
                el.content.toLongOrNull() != null -> el.content.toLong()
                el.content.toDoubleOrNull() != null -> el.content.toDouble()
                else -> el.content
            }
            is JsonObject -> JSONObject().apply { el.forEach { (k, v) -> put(k, toOrgValue(v)) } }
            is JsonArray -> JSONArray().apply { el.forEach { put(toOrgValue(it)) } }
        }
    }
}
