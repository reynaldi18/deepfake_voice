package com.ppt.deepfake_voice.viewmodel

import android.app.Application
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.ppt.deepfake_voice.repository.VoiceRepository
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlin.math.sqrt

data class MainUiState(
    val isRecording: Boolean = false,
    val elapsedSeconds: Int = 0,
    val waveformBars: List<Float> = List(20) { 0.08f },
    val deepfakeProbability: Float = 0f,
    val hasResult: Boolean = false
)

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val repository = VoiceRepository(application)

    private val _uiState = MutableStateFlow(MainUiState())
    val uiState: StateFlow<MainUiState> = _uiState.asStateFlow()

    // Audio recording
    private var audioRecord: AudioRecord? = null
    private val pcmBuffer = ArrayDeque<Float>()
    private val maxBufferSamples = SAMPLE_RATE * 5 // 5-second rolling window

    // Coroutine jobs
    private var timerJob: Job? = null
    private var recordingJob: Job? = null
    private var waveformJob: Job? = null
    private var analysisJob: Job? = null

    fun startRecording() {
        if (_uiState.value.isRecording) return

        val bufferSizeBytes = maxOf(
            AudioRecord.getMinBufferSize(SAMPLE_RATE, CHANNEL_CONFIG, AUDIO_FORMAT),
            SAMPLE_RATE * 4 * 2  // at least 2 seconds
        )

        audioRecord = AudioRecord(
            MediaRecorder.AudioSource.MIC,
            SAMPLE_RATE,
            CHANNEL_CONFIG,
            AUDIO_FORMAT,
            bufferSizeBytes
        )

        pcmBuffer.clear()
        _uiState.value = MainUiState(isRecording = true, hasResult = true)

        audioRecord?.startRecording()

        // Read PCM from microphone
        recordingJob = viewModelScope.launch(Dispatchers.IO) {
            val chunkSamples = SAMPLE_RATE / 10 // 100 ms chunks
            val chunk = FloatArray(chunkSamples)
            while (true) {
                val read = audioRecord?.read(chunk, 0, chunkSamples, AudioRecord.READ_BLOCKING) ?: 0
                if (read > 0) {
                    synchronized(pcmBuffer) {
                        for (i in 0 until read) pcmBuffer.addLast(chunk[i])
                        while (pcmBuffer.size > maxBufferSamples) pcmBuffer.removeFirst()
                    }
                }
            }
        }

        // Timer
        timerJob = viewModelScope.launch {
            while (true) {
                delay(1000)
                _uiState.update { it.copy(elapsedSeconds = it.elapsedSeconds + 1) }
            }
        }

        // Waveform from real amplitude
        waveformJob = viewModelScope.launch {
            while (true) {
                delay(100)
                val snapshot = synchronized(pcmBuffer) { pcmBuffer.toFloatArray() }
                _uiState.update { it.copy(waveformBars = computeWaveformBars(snapshot)) }
            }
        }

        // Live analysis every 2 seconds (needs >= 1 second of audio)
        analysisJob = viewModelScope.launch {
            delay(2000)
            while (true) {
                val snapshot = synchronized(pcmBuffer) { pcmBuffer.toFloatArray() }
                if (snapshot.size >= SAMPLE_RATE) {
                    try {
                        val result = repository.analyzeAudio(snapshot)
                        _uiState.update { it.copy(deepfakeProbability = result.probability) }
                    } catch (_: Exception) { /* keep last known value */ }
                }
                delay(2000)
            }
        }
    }

    fun stopRecording() {
        timerJob?.cancel()
        waveformJob?.cancel()
        analysisJob?.cancel()
        recordingJob?.cancel()

        audioRecord?.stop()
        audioRecord?.release()
        audioRecord = null

        _uiState.update { it.copy(isRecording = false) }
    }

    fun reset() {
        stopRecording()
        pcmBuffer.clear()
        _uiState.value = MainUiState()
    }

    override fun onCleared() {
        super.onCleared()
        stopRecording()
        repository.close()
    }

    // Compute 20 amplitude bars from the most recent ~250 ms of audio
    private fun computeWaveformBars(samples: FloatArray): List<Float> {
        val barCount = 20
        val windowSize = SAMPLE_RATE / 4  // 250 ms
        if (samples.size < barCount) return List(barCount) { 0.08f }
        val offset = maxOf(0, samples.size - windowSize)
        val chunkSize = minOf(windowSize, samples.size) / barCount
        return List(barCount) { i ->
            val start = offset + i * chunkSize
            val end = minOf(start + chunkSize, samples.size)
            var sumSq = 0f
            for (j in start until end) sumSq += samples[j] * samples[j]
            val rms = sqrt(sumSq / (end - start))
            (rms * 6f).coerceIn(0.08f, 1f)
        }
    }

    companion object {
        private const val SAMPLE_RATE   = 16000
        private const val CHANNEL_CONFIG = AudioFormat.CHANNEL_IN_MONO
        private const val AUDIO_FORMAT   = AudioFormat.ENCODING_PCM_FLOAT
    }
}
