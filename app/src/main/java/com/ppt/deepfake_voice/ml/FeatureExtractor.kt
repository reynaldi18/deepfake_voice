package com.ppt.deepfake_voice.ml

import kotlin.math.*

object FeatureExtractor {

    private const val SAMPLE_RATE    = 16000
    private const val N_FFT          = 2048
    private const val HOP_LENGTH     = 512
    private const val N_MFCC         = 20
    private const val N_MELS         = 128
    private const val ROLLOFF_THRESH = 0.85f

    /**
     * Ekstrak 26 fitur dari audio PCM.
     *
     * @param pcm FloatArray dari audio mono 16 kHz, range [-1.0, 1.0]
     * @return FloatArray ukuran 26
     */
    fun extract(pcm: FloatArray, sampleRate: Int = SAMPLE_RATE): FloatArray {
        val features = FloatArray(26)
        val frames = computeFrames(pcm, N_FFT, HOP_LENGTH)

        features[1] = computeRMS(frames)
        features[5] = computeZCR(pcm)

        val magnitudes = frames.map { frame -> computeFFTMagnitude(applyHannWindow(frame)) }

        features[0] = computeChromaMean(magnitudes, sampleRate)
        features[2] = computeCentroid(magnitudes, sampleRate)
        features[3] = computeBandwidth(magnitudes, sampleRate, features[2])
        features[4] = computeRolloff(magnitudes, sampleRate)

        val mfccs = computeMFCC(magnitudes, sampleRate, N_MFCC, N_MELS)
        for (i in 0 until N_MFCC) features[6 + i] = mfccs[i]

        return features
    }

    private fun computeFrames(pcm: FloatArray, frameLen: Int, hop: Int): List<FloatArray> {
        val frames = mutableListOf<FloatArray>()
        var start = 0
        while (start + frameLen <= pcm.size) {
            frames.add(pcm.copyOfRange(start, start + frameLen))
            start += hop
        }
        return frames
    }

    private fun applyHannWindow(frame: FloatArray): FloatArray {
        val n = frame.size
        return FloatArray(n) { i ->
            frame[i] * (0.5f * (1f - cos(2.0 * PI * i / (n - 1)))).toFloat()
        }
    }

    private fun computeFFTMagnitude(frame: FloatArray): FloatArray {
        val n = frame.size
        val re = DoubleArray(n) { frame[it].toDouble() }
        val im = DoubleArray(n)
        fft(re, im)
        val half = n / 2 + 1
        return FloatArray(half) { i -> sqrt(re[i] * re[i] + im[i] * im[i]).toFloat() }
    }

    private fun computeRMS(frames: List<FloatArray>): Float {
        val rmsPerFrame = frames.map { frame ->
            sqrt(frame.map { it * it }.average()).toFloat()
        }
        return rmsPerFrame.average().toFloat()
    }

    private fun computeZCR(pcm: FloatArray): Float {
        var crossings = 0
        for (i in 1 until pcm.size) {
            if ((pcm[i] >= 0) != (pcm[i - 1] >= 0)) crossings++
        }
        return crossings.toFloat() / pcm.size
    }

    private fun computeCentroid(magnitudes: List<FloatArray>, sr: Int): Float {
        val half = magnitudes[0].size
        val freqs = FloatArray(half) { i -> i.toFloat() * sr / N_FFT }
        val centroids = magnitudes.map { mag ->
            val weightedSum = mag.indices.sumOf { (mag[it] * freqs[it]).toDouble() }
            val totalMag = mag.sumOf { it.toDouble() }
            if (totalMag > 0) (weightedSum / totalMag).toFloat() else 0f
        }
        return centroids.average().toFloat()
    }

    private fun computeBandwidth(magnitudes: List<FloatArray>, sr: Int, centroid: Float): Float {
        val half = magnitudes[0].size
        val freqs = FloatArray(half) { i -> i.toFloat() * sr / N_FFT }
        val bws = magnitudes.map { mag ->
            val diff = mag.indices.sumOf { i ->
                val d = freqs[i] - centroid
                (mag[i] * d * d).toDouble()
            }
            val totalMag = mag.sumOf { it.toDouble() }
            if (totalMag > 0) sqrt(diff / totalMag).toFloat() else 0f
        }
        return bws.average().toFloat()
    }

    private fun computeRolloff(magnitudes: List<FloatArray>, sr: Int): Float {
        val half = magnitudes[0].size
        val freqs = FloatArray(half) { i -> i.toFloat() * sr / N_FFT }
        val rolloffs = magnitudes.map { mag ->
            val total = mag.sumOf { it.toDouble() }
            val thresh = total * ROLLOFF_THRESH
            var cumSum = 0.0
            var rolloff = freqs.last()
            for (i in mag.indices) {
                cumSum += mag[i]
                if (cumSum >= thresh) { rolloff = freqs[i]; break }
            }
            rolloff
        }
        return rolloffs.average().toFloat()
    }

    private fun computeChromaMean(magnitudes: List<FloatArray>, sr: Int): Float {
        val half = magnitudes[0].size
        val chromaEnergies = DoubleArray(12)
        var totalEnergy = 0.0
        magnitudes.forEach { mag ->
            for (i in 1 until half) {
                val freq = i.toDouble() * sr / N_FFT
                if (freq > 0) {
                    val midi = 12.0 * log2(freq / 440.0) + 69.0
                    val chroma = ((midi.toInt() % 12) + 12) % 12
                    chromaEnergies[chroma] += mag[i]
                    totalEnergy += mag[i]
                }
            }
        }
        return if (totalEnergy > 0)
            (chromaEnergies.sum() / (12.0 * magnitudes.size)).toFloat()
        else 0f
    }

    private fun computeMFCC(
        magnitudes: List<FloatArray>,
        sr: Int,
        nMfcc: Int,
        nMels: Int,
    ): FloatArray {
        val filters = buildMelFilterbank(nMels, magnitudes[0].size, sr, 0.0, sr / 2.0)
        val melMean = DoubleArray(nMels)
        magnitudes.forEach { mag ->
            for (m in 0 until nMels) {
                var energy = 0.0
                for (k in mag.indices) energy += filters[m][k] * mag[k]
                melMean[m] += ln(maxOf(energy, 1e-10))
            }
        }
        for (m in 0 until nMels) melMean[m] /= magnitudes.size

        val mfcc = FloatArray(nMfcc)
        for (i in 0 until nMfcc) {
            var sum = 0.0
            for (m in 0 until nMels) {
                sum += melMean[m] * cos(PI * i * (2 * m + 1) / (2.0 * nMels))
            }
            mfcc[i] = sum.toFloat()
        }
        return mfcc
    }

    private fun buildMelFilterbank(
        nMels: Int,
        nFft: Int,
        sr: Int,
        fMin: Double,
        fMax: Double,
    ): Array<DoubleArray> {
        fun hzToMel(hz: Double) = 2595.0 * log10(1.0 + hz / 700.0)
        fun melToHz(mel: Double) = 700.0 * (10.0.pow(mel / 2595.0) - 1.0)

        val melMin = hzToMel(fMin)
        val melMax = hzToMel(fMax)
        val melPts = DoubleArray(nMels + 2) { i -> melMin + i * (melMax - melMin) / (nMels + 1) }
        val hzPts = DoubleArray(nMels + 2) { i -> melToHz(melPts[i]) }
        val binPts = DoubleArray(nMels + 2) { i -> floor(hzPts[i] / sr * nFft * 2).toInt().toDouble() }

        return Array(nMels) { m ->
            DoubleArray(nFft) { k ->
                val kD = k.toDouble()
                when {
                    kD >= binPts[m] && kD < binPts[m + 1] ->
                        (kD - binPts[m]) / (binPts[m + 1] - binPts[m])
                    kD >= binPts[m + 1] && kD < binPts[m + 2] ->
                        (binPts[m + 2] - kD) / (binPts[m + 2] - binPts[m + 1])
                    else -> 0.0
                }
            }
        }
    }

    private fun fft(re: DoubleArray, im: DoubleArray) {
        val n = re.size
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while (j and bit != 0) { j = j xor bit; bit = bit shr 1 }
            j = j xor bit
            if (i < j) {
                re[i] = re[j].also { re[j] = re[i] }
                im[i] = im[j].also { im[j] = im[i] }
            }
        }
        var len = 2
        while (len <= n) {
            val ang = 2 * PI / len
            val wRe = cos(ang)
            val wIm = sin(ang)
            var i = 0
            while (i < n) {
                var curRe = 1.0
                var curIm = 0.0
                for (k in 0 until len / 2) {
                    val uRe = re[i + k]; val uIm = im[i + k]
                    val vRe = re[i + k + len / 2] * curRe - im[i + k + len / 2] * curIm
                    val vIm = re[i + k + len / 2] * curIm + im[i + k + len / 2] * curRe
                    re[i + k] = uRe + vRe; im[i + k] = uIm + vIm
                    re[i + k + len / 2] = uRe - vRe; im[i + k + len / 2] = uIm - vIm
                    val tmp = curRe * wRe - curIm * wIm
                    curIm = curRe * wIm + curIm * wRe; curRe = tmp
                }
                i += len
            }
            len = len shl 1
        }
    }
}
