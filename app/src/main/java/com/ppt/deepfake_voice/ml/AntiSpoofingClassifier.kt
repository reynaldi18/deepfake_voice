package com.ppt.deepfake_voice.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.nio.FloatBuffer

/**
 * Hasil inferensi model.
 * @param label       0 = bonafide (asli), 1 = spoof (palsu)
 * @param probability Probabilitas spoof [0.0 – 1.0]
 * @param isSpoofed   true jika audio terdeteksi sebagai deepfake
 */
data class SpoofResult(
    val label: Int,
    val probability: Float,
    val isSpoofed: Boolean,
)

class AntiSpoofingClassifier(private val context: Context) {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val scalerSession: OrtSession
    private val xgbSession: OrtSession

    private val nFeatures = 26
    private val threshold = 0.5f

    init {
        val opts = OrtSession.SessionOptions()
        scalerSession = env.createSession(loadAsset("scaler.onnx"), opts)
        xgbSession    = env.createSession(loadAsset("xgboost.onnx"), opts)
    }

    /**
     * Klasifikasi dari vektor fitur mentah (belum di-scale).
     * Pipeline: rawFeatures → scaler.onnx → xgboost.onnx → SpoofResult
     */
    fun classify(rawFeatures: FloatArray): SpoofResult {
        require(rawFeatures.size == nFeatures) {
            "Butuh $nFeatures fitur, diterima ${rawFeatures.size}"
        }

        // Step 1: StandardScaler
        val inputShape = longArrayOf(1L, nFeatures.toLong())
        val inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(rawFeatures), inputShape)
        val scalerInput = mapOf(scalerSession.inputNames.first() to inputTensor)
        val scalerOutput = scalerSession.run(scalerInput)
        val scaledArray = (scalerOutput[0].value as Array<FloatArray>)[0]
        inputTensor.close()
        scalerOutput.close()

        // Step 2: XGBoost
        val scaledTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(scaledArray), inputShape)
        val xgbInput = mapOf(xgbSession.inputNames.first() to scaledTensor)
        val xgbOutput = xgbSession.run(xgbInput)
        val label = ((xgbOutput[0].value as LongArray)[0]).toInt()
        val probMatrix = xgbOutput[1].value as Array<FloatArray>
        val probSpoof = probMatrix[0][1]
        scaledTensor.close()
        xgbOutput.close()

        return SpoofResult(
            label       = label,
            probability = probSpoof,
            isSpoofed   = probSpoof >= threshold,
        )
    }

    suspend fun classifyAsync(rawFeatures: FloatArray): SpoofResult =
        withContext(Dispatchers.Default) { classify(rawFeatures) }

    fun close() {
        scalerSession.close()
        xgbSession.close()
    }

    private fun loadAsset(name: String): ByteArray =
        context.assets.open(name).use { it.readBytes() }
}
