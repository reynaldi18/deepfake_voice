package com.ppt.deepfake_voice.ui.screen

import android.Manifest
import android.content.pm.PackageManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Mic
import androidx.compose.material.icons.rounded.Stop
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.FloatingActionButton
import androidx.compose.material3.FloatingActionButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Snackbar
import androidx.compose.material3.SnackbarDuration
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.lifecycle.viewmodel.compose.viewModel
import com.ppt.deepfake_voice.viewmodel.MainViewModel
import kotlinx.coroutines.launch

private val BackgroundColor = Color(0xFFF0F2F5)
private val TitleColor = Color(0xFF1A1F36)
private val SubtitleColor = Color(0xFF8A94A6)
private val WaveformColor = Color(0xFF4B6BFB)
private val ButtonColor = Color(0xFFE55353)
private val AuthenticColor = Color(0xFF4CAF50)
private val DeepfakeColor = Color(0xFFE55353)

@Composable
fun MainScreen(
    modifier: Modifier = Modifier,
    viewModel: MainViewModel = viewModel()
) {
    val uiState by viewModel.uiState.collectAsState()
    val context = LocalContext.current
    val snackbarHostState = remember { SnackbarHostState() }
    var lastIsDeepfake by remember { mutableStateOf<Boolean?>(null) }
    var snackbarIsDeepfake by remember { mutableStateOf(false) }

    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted -> if (granted) viewModel.startRecording() }

    // Show snackbar when classification changes during recording
    LaunchedEffect(uiState.deepfakeProbability, uiState.hasResult) {
        if (!uiState.hasResult) return@LaunchedEffect
        val currentIsDeepfake = uiState.deepfakeProbability >= 0.5f
        if (lastIsDeepfake != currentIsDeepfake) {
            lastIsDeepfake = currentIsDeepfake
            snackbarIsDeepfake = currentIsDeepfake
            val message = if (currentIsDeepfake)
                "Peringatan: Suara Deepfake Terdeteksi! (${(uiState.deepfakeProbability * 100).toInt()}%)"
            else
                "Suara Asli Terdeteksi (${(uiState.deepfakeProbability * 100).toInt()}%)"
            snackbarHostState.showSnackbar(
                message = message,
                duration = SnackbarDuration.Short
            )
        }
    }

    fun onRecordButtonClick() {
        if (uiState.isRecording) {
            viewModel.stopRecording()
        } else {
            lastIsDeepfake = null
            val hasPermission = ContextCompat.checkSelfPermission(
                context, Manifest.permission.RECORD_AUDIO
            ) == PackageManager.PERMISSION_GRANTED
            if (hasPermission) viewModel.startRecording()
            else permissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
        }
    }

    Scaffold(
        modifier = modifier,
        containerColor = BackgroundColor,
        snackbarHost = {
            SnackbarHost(hostState = snackbarHostState) { data ->
                val bgColor = if (snackbarIsDeepfake) DeepfakeColor else AuthenticColor
                Snackbar(
                    snackbarData = data,
                    containerColor = bgColor,
                    contentColor = Color.White
                )
            }
        }
    ) { innerPadding ->
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(BackgroundColor)
            .padding(innerPadding)
    ) {
        // Header
        Column(
            modifier = Modifier
                .padding(horizontal = 24.dp)
                .padding(top = 36.dp, bottom = 8.dp)
        ) {
            Text(
                text = "Uji Suara Langsung",
                style = MaterialTheme.typography.headlineMedium,
                fontWeight = FontWeight.Bold,
                color = TitleColor
            )
            Spacer(modifier = Modifier.height(4.dp))
            Text(
                text = "Gunakan ini untuk verifikasi manual suara di sekitar Anda.",
                style = MaterialTheme.typography.bodyMedium,
                color = SubtitleColor
            )
        }

        Spacer(modifier = Modifier.height(48.dp))

        // Timer
        Text(
            text = formatTime(uiState.elapsedSeconds),
            modifier = Modifier.fillMaxWidth(),
            textAlign = TextAlign.Center,
            fontSize = 56.sp,
            fontWeight = FontWeight.Bold,
            letterSpacing = 4.sp,
            color = TitleColor
        )

        Spacer(modifier = Modifier.height(40.dp))

        // Waveform
        WaveformVisualizer(
            bars = uiState.waveformBars,
            modifier = Modifier
                .fillMaxWidth()
                .height(130.dp)
                .padding(horizontal = 32.dp)
        )

        Spacer(modifier = Modifier.height(32.dp))

        // Analysis Card
        if (uiState.isRecording || uiState.hasResult) {
            AnalysisCard(
                deepfakeProbability = uiState.deepfakeProbability,
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 24.dp)
            )
        }

        Spacer(modifier = Modifier.weight(1f))

        // Control Button
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .padding(bottom = 56.dp),
            contentAlignment = Alignment.Center
        ) {
            FloatingActionButton(
                onClick = { onRecordButtonClick() },
                modifier = Modifier.size(72.dp),
                shape = CircleShape,
                containerColor = ButtonColor,
                contentColor = Color.White,
                elevation = FloatingActionButtonDefaults.elevation(defaultElevation = 8.dp)
            ) {
                Icon(
                    imageVector = if (uiState.isRecording) Icons.Rounded.Stop else Icons.Rounded.Mic,
                    contentDescription = if (uiState.isRecording) "Stop recording" else "Start recording",
                    modifier = Modifier.size(30.dp)
                )
            }
        }
    }
    } // end Scaffold
}

@Composable
fun WaveformVisualizer(
    bars: List<Float>,
    modifier: Modifier = Modifier
) {
    val animatables = remember { List(20) { Animatable(0.08f) } }

    LaunchedEffect(bars) {
        animatables.forEachIndexed { i, animatable ->
            launch {
                animatable.animateTo(
                    targetValue = if (i < bars.size) bars[i] else 0.08f,
                    animationSpec = tween(durationMillis = 80)
                )
            }
        }
    }

    androidx.compose.foundation.Canvas(modifier = modifier) {
        drawWaveform(animatables.map { it.value })
    }
}

private fun DrawScope.drawWaveform(values: List<Float>) {
    val n = values.size
    val totalBarFraction = 0.72f
    val barWidth = size.width * totalBarFraction / n
    val gap = if (n > 1) size.width * (1f - totalBarFraction) / (n - 1) else 0f
    val centerY = size.height / 2f
    val maxHalf = size.height * 0.44f

    values.forEachIndexed { i, value ->
        val halfH = (value * maxHalf).coerceAtLeast(6f)
        val x = i * (barWidth + gap)
        drawRoundRect(
            color = WaveformColor,
            topLeft = Offset(x, centerY - halfH),
            size = Size(barWidth, halfH * 2f),
            cornerRadius = CornerRadius(barWidth / 2f)
        )
    }
}

@Composable
fun AnalysisCard(
    deepfakeProbability: Float,
    modifier: Modifier = Modifier
) {
    val isDeepfake = deepfakeProbability >= 0.5f
    val label = if (isDeepfake) "Deepfake" else "Bona-fide (Asli)"
    val accentColor = if (isDeepfake) DeepfakeColor else AuthenticColor

    val animatedProgress by animateFloatAsState(
        targetValue = deepfakeProbability,
        animationSpec = tween(durationMillis = 600),
        label = "deepfake_progress"
    )

    Card(
        modifier = modifier,
        shape = RoundedCornerShape(16.dp),
        colors = CardDefaults.cardColors(containerColor = Color.White),
        elevation = CardDefaults.cardElevation(defaultElevation = 4.dp)
    ) {
        Column(modifier = Modifier.padding(horizontal = 16.dp, vertical = 14.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "Skor Analisis",
                    style = MaterialTheme.typography.bodyLarge,
                    fontWeight = FontWeight.Bold,
                    color = TitleColor
                )
                Text(
                    text = label,
                    style = MaterialTheme.typography.bodyLarge,
                    fontWeight = FontWeight.Bold,
                    color = accentColor
                )
            }

            Spacer(modifier = Modifier.height(12.dp))

            LinearProgressIndicator(
                progress = { animatedProgress },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(10.dp)
                    .clip(RoundedCornerShape(5.dp)),
                color = accentColor,
                trackColor = Color(0xFFE8E8E8)
            )

            Spacer(modifier = Modifier.height(8.dp))

            Text(
                text = "Probabilitas Deepfake: ${(deepfakeProbability * 100).toInt()}%",
                style = MaterialTheme.typography.bodySmall,
                color = SubtitleColor,
                modifier = Modifier.fillMaxWidth(),
                textAlign = TextAlign.Center
            )
        }
    }
}

private fun formatTime(seconds: Int): String {
    val mins = seconds / 60
    val secs = seconds % 60
    return "%02d:%02d".format(mins, secs)
}
