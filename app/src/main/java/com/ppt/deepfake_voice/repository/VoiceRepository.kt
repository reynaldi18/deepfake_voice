package com.ppt.deepfake_voice.repository

import android.content.Context
import com.ppt.deepfake_voice.ml.AntiSpoofingClassifier
import com.ppt.deepfake_voice.ml.FeatureExtractor
import com.ppt.deepfake_voice.ml.SpoofResult

class VoiceRepository(context: Context) {

    private val classifier = AntiSpoofingClassifier(context)

    /**
     * Analisis audio PCM mono 16 kHz dan kembalikan hasil deteksi deepfake.
     * Pipeline: PCM → FeatureExtractor (26 fitur) → scaler.onnx → xgboost.onnx → SpoofResult
     */
    suspend fun analyzeAudio(pcm: FloatArray): SpoofResult {
        val features = FeatureExtractor.extract(pcm)
        return classifier.classifyAsync(features)
    }

    fun close() = classifier.close()
}
