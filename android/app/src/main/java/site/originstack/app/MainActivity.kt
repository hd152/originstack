package site.originstack.app

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.Composable
import androidx.compose.ui.platform.LocalContext
import androidx.core.content.FileProvider
import androidx.lifecycle.viewmodel.compose.viewModel
import java.io.File

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // the app is dark whatever the system's theme: light icons on both bars
        val bars = SystemBarStyle.dark(Color.TRANSPARENT)
        enableEdgeToEdge(bars, bars)
        setContent { OriginTheme { App() } }
        Ads.start(this)
    }
}

@Composable
private fun App(vm: MainViewModel = viewModel()) {
    val context = LocalContext.current
    val pickLights = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) {
        if (it != null) vm.importLights(it)
    }
    val pickCalibration = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) {
        if (it != null) vm.importCalibration(it)
    }
    // Refused, the run still works; only its notification is missing.
    val askNotifications = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {}

    BackHandler(enabled = vm.screen !is Screen.Home && vm.screen !is Screen.Running) { vm.home() }

    Frame(vm) {
        when (val s = vm.screen) {
            Screen.Home -> HomeScreen(vm, onChoose = { pickLights.launch(null) }, onAdPrivacy = {
                (context as? Activity)?.let(Ads::showPrivacyOptions)
            })
            is Screen.Copying -> WaitScreen(R.string.copying, s.done, s.total, onCancel = vm::home)
            Screen.Reading -> WaitScreen(R.string.reading, 0, 0, onCancel = null)
            is Screen.Session -> SessionScreen(
                vm, s.about,
                onCalibration = { pickCalibration.launch(null) },
                onStart = {
                    if (Build.VERSION.SDK_INT >= 33) {
                        askNotifications.launch(Manifest.permission.POST_NOTIFICATIONS)
                    }
                    vm.start(s.about)
                },
            )
            is Screen.Running -> RunScreen(vm)
            is Screen.Finished -> ResultScreen(vm, s.result, onShare = { file ->
                context.startActivity(Intent.createChooser(shareIntent(context, file), null))
            })
        }
    }
}

private fun shareIntent(context: android.content.Context, file: File): Intent {
    val uri = FileProvider.getUriForFile(context, "${context.packageName}.files", file)
    return Intent(Intent.ACTION_SEND).setType("image/jpeg").putExtra(Intent.EXTRA_STREAM, uri)
        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        .apply { clipData = android.content.ClipData.newRawUri(null, uri) }
}
