package site.originstack.app

import android.graphics.BitmapFactory
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/** The desktop app's dark colours (src/qt_app/theme.py): a night-sky picture wants no white around it. */
@Composable
fun OriginTheme(content: @Composable () -> Unit) = MaterialTheme(
    colorScheme = darkColorScheme(
        primary = Color(0xFFFF6A3D), onPrimary = Color(0xFF1A0A04),
        secondary = Color(0xFF3DD6E0), onSecondary = Color(0xFF04161A),
        secondaryContainer = Color(0xFF2B1710), onSecondaryContainer = Color(0xFFFF6A3D),
        background = Color(0xFF0A0C10), onBackground = Color(0xFFECEBE6),
        surface = Color(0xFF0A0C10), onSurface = Color(0xFFECEBE6),
        surfaceVariant = Color(0xFF191D25), onSurfaceVariant = Color(0xFFA3A9B8),
        surfaceContainerHigh = Color(0xFF191D25), outline = Color(0xFF858B9D),
        outlineVariant = Color(0xFF2A2F3A), error = Color(0xFFFF5C69),
    ),
    content = content,
)

@Composable
fun Frame(vm: MainViewModel, content: @Composable () -> Unit) {
    val snackbar = remember { SnackbarHostState() }
    val context = LocalContext.current
    LaunchedEffect(vm.message) {
        vm.message?.let {
            snackbar.showSnackbar(context.getString(it.text, *it.args))
            vm.message = null
        }
    }
    Scaffold(snackbarHost = { SnackbarHost(snackbar) }, bottomBar = { AdBanner() }) { inner ->
        Box(Modifier.padding(inner).fillMaxSize()) { content() }
    }
}

@Composable
private fun Header(title: String, onBack: (() -> Unit)? = null) = Row(
    Modifier.fillMaxWidth().padding(bottom = 8.dp),
    verticalAlignment = Alignment.CenterVertically,
) {
    Text(
        title, Modifier.weight(1f), style = MaterialTheme.typography.headlineSmall,
        maxLines = 1, overflow = TextOverflow.Ellipsis,
    )
    if (onBack != null) TextButton(onBack) { Text(stringResource(R.string.back)) }
}

@Composable
private fun Fact(label: Int, value: String?) {
    if (value == null) return
    Row(Modifier.fillMaxWidth().padding(vertical = 6.dp)) {
        Text(
            stringResource(label), Modifier.width(132.dp),
            color = MaterialTheme.colorScheme.onSurfaceVariant,
        )
        Text(value, Modifier.weight(1f))
    }
}

private fun duration(seconds: Double): String {
    val s = seconds.toLong()
    return when {
        s >= 3600 -> "${s / 3600} h ${s % 3600 / 60} min"
        s >= 60 -> "${s / 60} min ${s % 60} s"
        else -> "$s s"
    }
}

/** The picture in ``file``, decoded off the main thread at about ``maxSide`` pixels. */
@Composable
private fun rememberPicture(file: File?, version: Int, maxSide: Int): ImageBitmap? {
    val state = produceState<ImageBitmap?>(null, file, version, maxSide) {
        value = withContext(Dispatchers.IO) {
            if (file == null || !file.exists()) return@withContext null
            val size = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            BitmapFactory.decodeFile(file.path, size)
            val options = BitmapFactory.Options()
            while (maxOf(size.outWidth, size.outHeight) / (options.inSampleSize.coerceAtLeast(1) * 2) >= maxSide) {
                options.inSampleSize = options.inSampleSize.coerceAtLeast(1) * 2
            }
            BitmapFactory.decodeFile(file.path, options)?.asImageBitmap()
        } ?: value.takeIf { file != null }
    }
    return state.value
}

// ── home ────────────────────────────────────────────────────────────────────────────────

@Composable
fun HomeScreen(vm: MainViewModel, onChoose: () -> Unit, onAdPrivacy: () -> Unit) = LazyColumn(
    Modifier.fillMaxSize().padding(horizontal = 16.dp),
    verticalArrangement = Arrangement.spacedBy(10.dp),
) {
    item {
        Spacer(Modifier.height(16.dp))
        Header(stringResource(R.string.app_name))
        Text(stringResource(R.string.home_empty), color = MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.height(16.dp))
        Button(onChoose, Modifier.fillMaxWidth().heightIn(min = 52.dp)) {
            Text(stringResource(R.string.choose_folder))
        }
        if (vm.hasSession) OutlinedButton(vm::continueSession, Modifier.fillMaxWidth().padding(top = 8.dp)) {
            Text(stringResource(R.string.continue_session))
        }
    }
    if (vm.results.isNotEmpty()) item {
        Text(
            stringResource(R.string.pictures), Modifier.padding(top = 16.dp),
            style = MaterialTheme.typography.titleMedium,
        )
    }
    items(vm.results, key = { it.dir.name }) { r ->
        Row(
            Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)).clickable { vm.open(r) }
                .background(MaterialTheme.colorScheme.surfaceVariant),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            val picture = rememberPicture(r.picture, vm.pictureVersion, 200)
            Box(Modifier.size(84.dp).background(Color.Black)) {
                if (picture != null) Image(picture, null, Modifier.fillMaxSize(), contentScale = ContentScale.Crop)
            }
            Column(Modifier.padding(horizontal = 14.dp)) {
                Text(r.name, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text(
                    when (r.status) {
                        "ok" -> stringResource(R.string.frames_time, r.lights, duration(r.seconds))
                        "running" -> stringResource(R.string.stacking)
                        "cancelled" -> stringResource(R.string.run_cancelled)
                        else -> stringResource(R.string.run_failed)
                    },
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    style = MaterialTheme.typography.bodyMedium,
                )
                Text(
                    r.date, color = MaterialTheme.colorScheme.onSurfaceVariant,
                    style = MaterialTheme.typography.bodySmall,
                )
            }
        }
    }
    item {
        // Google Play wants the privacy policy reachable inside the app too, not only in the listing
        val uri = LocalUriHandler.current
        val policy = stringResource(R.string.privacy_policy_url)
        Row {
            TextButton({ uri.openUri(policy) }) { Text(stringResource(R.string.privacy_policy)) }
            if (Ads.hasPrivacyOptions) TextButton(onAdPrivacy) { Text(stringResource(R.string.ad_privacy)) }
        }
    }
    item { Spacer(Modifier.height(16.dp)) }
}

@Composable
fun WaitScreen(title: Int, done: Int, total: Int, onCancel: (() -> Unit)?) = Column(
    Modifier.fillMaxSize().padding(32.dp),
    verticalArrangement = Arrangement.Center, horizontalAlignment = Alignment.CenterHorizontally,
) {
    if (total > 0) {
        LinearProgressIndicator({ done / total.toFloat() }, Modifier.fillMaxWidth())
    } else {
        CircularProgressIndicator()
    }
    Text(stringResource(title), Modifier.padding(top = 20.dp), style = MaterialTheme.typography.titleMedium)
    if (total > 0) Text(
        stringResource(R.string.copy_count, done, total),
        color = MaterialTheme.colorScheme.onSurfaceVariant,
    )
    if (onCancel != null) TextButton(onCancel, Modifier.padding(top = 12.dp)) {
        Text(stringResource(R.string.cancel))
    }
}

// ── the session ─────────────────────────────────────────────────────────────────────────

private val TYPES = listOf(
    "auto" to R.string.type_auto, "galaxy" to R.string.type_galaxy,
    "emission_nebula" to R.string.type_emission_nebula,
    "reflection_nebula" to R.string.type_reflection_nebula,
    "planetary_nebula" to R.string.type_planetary_nebula,
    "globular_cluster" to R.string.type_globular_cluster,
    "star_field" to R.string.type_star_field, "wide_field" to R.string.type_wide_field,
)

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun SessionScreen(vm: MainViewModel, s: SessionInfo, onCalibration: () -> Unit, onStart: () -> Unit) = Column(
    Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
) {
    @Composable
    fun calibration(c: Counts) = if (c.calibration == 0) stringResource(R.string.calibration_none) else
        stringResource(R.string.calibration_counts, c.bias, c.dark, c.flat)

    Header(s.target ?: stringResource(R.string.session), onBack = vm::home)
    Fact(R.string.lights, "${s.counts.light}")
    Fact(R.string.camera, s.camera)
    if (s.exposure != null) Fact(
        R.string.exposure,
        stringResource(R.string.exposure_value, "%.4g".format(s.exposure), duration(s.totalExposure ?: 0.0)),
    )
    if (s.width > 0) Fact(R.string.frame_size, "${s.width} × ${s.height}")
    Fact(R.string.calibration, calibration(s.library ?: s.counts))
    if (s.tempMb > 0) Fact(
        R.string.temp_space,
        stringResource(R.string.temp_space_value, s.tempMb / 1000, s.freeMb / 1000),
    )
    if (s.library == null) OutlinedButton(onCalibration) {
        Text(stringResource(R.string.add_calibration))
    } else TextButton(vm::removeCalibration) {
        Text(stringResource(R.string.remove_calibration))
    }
    HorizontalDivider(Modifier.padding(vertical = 12.dp))

    Text(stringResource(R.string.target_type), style = MaterialTheme.typography.titleMedium)
    FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        for ((id, label) in TYPES) FilterChip(
            selected = vm.options.type == id,
            onClick = { vm.options = vm.options.copy(type = id) },
            label = { Text(stringResource(label)) },
        )
    }
    Toggle(R.string.quick, R.string.quick_note, vm.options.quick) { vm.options = vm.options.copy(quick = it) }
    Toggle(R.string.online, R.string.online_note, vm.options.online) { vm.options = vm.options.copy(online = it) }

    val problem = when {
        s.counts.light == 0 -> R.string.no_lights
        !s.fits -> R.string.not_enough_space
        else -> null
    }
    if (problem != null) Text(
        stringResource(problem), Modifier.padding(top = 12.dp), color = MaterialTheme.colorScheme.error,
    )
    Button(
        onStart, Modifier.fillMaxWidth().padding(top = 16.dp).heightIn(min = 52.dp),
        enabled = problem == null,
    ) { Text(stringResource(R.string.start)) }
}

@Composable
private fun Toggle(title: Int, note: Int, on: Boolean, change: (Boolean) -> Unit) = Row(
    Modifier.fillMaxWidth().toggleable(on, role = Role.Switch, onValueChange = change).padding(vertical = 10.dp),
    verticalAlignment = Alignment.CenterVertically,
) {
    Column(Modifier.weight(1f).padding(end = 12.dp)) {
        Text(stringResource(title))
        Text(
            stringResource(note), color = MaterialTheme.colorScheme.onSurfaceVariant,
            style = MaterialTheme.typography.bodySmall,
        )
    }
    Switch(on, onCheckedChange = null)
}

// ── a run ───────────────────────────────────────────────────────────────────────────────

@Composable
fun RunScreen(vm: MainViewModel) = Column(Modifier.fillMaxSize().padding(16.dp)) {
    val r = vm.run
    var showLog by remember { mutableStateOf(false) }
    Header(r?.title?.ifEmpty { null } ?: stringResource(R.string.starting))
    if (r != null && r.total > 0) {
        LinearProgressIndicator({ r.done / r.total.toFloat() }, Modifier.fillMaxWidth())
    } else {
        LinearProgressIndicator(Modifier.fillMaxWidth())
    }
    val detail = when {
        r == null -> ""
        r.cancelling -> stringResource(R.string.cancelling)
        r.total > 0 -> "${r.label}  ${r.done}/${r.total}"
        // most finishing steps have no count: the log's last line names the one being done
        else -> r.label.ifBlank { r.log.lastOrNull(String::isNotBlank)?.trim().orEmpty() }
    }
    Text(detail, Modifier.padding(top = 8.dp), color = MaterialTheme.colorScheme.onSurfaceVariant)
    Text(
        if (r?.eta != null && !r.cancelling) stringResource(R.string.time_left, duration(r.eta)) else "",
        color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall,
    )
    Box(Modifier.weight(1f).fillMaxWidth().padding(vertical = 12.dp)) {
        if (showLog) {
            val scroll = rememberScrollState()
            LaunchedEffect(r?.log) { scroll.scrollTo(scroll.maxValue) }
            Text(
                r?.log.orEmpty().joinToString("\n"),
                Modifier.fillMaxSize().verticalScroll(scroll).horizontalScroll(rememberScrollState()),
                fontFamily = FontFamily.Monospace, fontSize = 11.sp, softWrap = false,
            )
        } else {
            rememberPicture(r?.preview, r?.previewVersion ?: 0, 1024)?.let {
                Image(it, r?.caption, Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
            }
        }
    }
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        OutlinedButton({ showLog = !showLog }, Modifier.weight(1f)) {
            Text(stringResource(if (showLog) R.string.hide_log else R.string.show_log))
        }
        OutlinedButton(vm::cancelRun, Modifier.weight(1f), enabled = r?.cancelling != true) {
            Text(stringResource(R.string.cancel))
        }
    }
}

// ── the finished picture ────────────────────────────────────────────────────────────────

@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ResultScreen(vm: MainViewModel, r: Result, onShare: (File) -> Unit) {
    var asking by remember { mutableStateOf(false) }
    val saveFits = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("application/octet-stream"),
    ) { uri -> r.stack?.let { file -> if (uri != null) vm.saveTo(file, uri) } }

    Column(Modifier.fillMaxSize().padding(16.dp)) {
        Header(r.name, onBack = vm::home)
        if (r.status != "ok") {
            Text(
                if (r.status == "cancelled") stringResource(R.string.run_cancelled) else
                    r.error ?: stringResource(R.string.run_failed),
                Modifier.weight(1f).padding(top = 12.dp),
            )
        } else {
            val picture = rememberPicture(vm.live ?: r.picture, vm.pictureVersion, 3000)
            Box(Modifier.weight(1f).fillMaxWidth()) { if (picture != null) ZoomPicture(picture, r.name) }
            vm.stretch?.let { StretchPanel(vm, it) } ?: Text(
                stringResource(R.string.adjust_later), Modifier.padding(vertical = 8.dp),
                color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall,
            )
        }
        FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            if (r.status == "ok") {
                Button({ vm.share(r, onShare) }) { Text(stringResource(R.string.share)) }
                if (MainViewModel.canSavePictures) OutlinedButton({ vm.savePicture(r) }) {
                    Text(stringResource(R.string.save_picture))
                }
                OutlinedButton({ r.stack?.let { saveFits.launch(it.name) } }) {
                    Text(stringResource(R.string.save_fits))
                }
            }
            TextButton({ asking = true }) {
                Text(stringResource(R.string.delete), color = MaterialTheme.colorScheme.error)
            }
        }
    }
    if (asking) AlertDialog(
        onDismissRequest = { asking = false },
        title = { Text(stringResource(R.string.delete_title)) },
        text = { Text(stringResource(R.string.delete_text)) },
        confirmButton = {
            TextButton({ asking = false; vm.delete(r) }) { Text(stringResource(R.string.delete)) }
        },
        dismissButton = { TextButton({ asking = false }) { Text(stringResource(R.string.cancel)) } },
    )
}

/** Pinch to zoom, drag to move, double tap to go back. */
@Composable
private fun ZoomPicture(picture: ImageBitmap, description: String) {
    var scale by remember { mutableFloatStateOf(1f) }
    var offset by remember { mutableStateOf(Offset.Zero) }
    Image(
        picture, description,
        Modifier.fillMaxSize().clipToBounds()
            .pointerInput(Unit) { detectTapGestures(onDoubleTap = { scale = 1f; offset = Offset.Zero }) }
            .pointerInput(Unit) {
                detectTransformGestures { centre, pan, zoom, _ ->
                    val next = (scale * zoom).coerceIn(1f, 12f)
                    val from = centre - Offset(size.width / 2f, size.height / 2f)
                    // the point under the fingers stays under them
                    val moved = from - (from - offset) * (next / scale) + pan
                    val limitX = size.width * (next - 1) / 2
                    val limitY = size.height * (next - 1) / 2
                    offset = Offset(moved.x.coerceIn(-limitX, limitX), moved.y.coerceIn(-limitY, limitY))
                    scale = next
                }
            }
            .graphicsLayer {
                scaleX = scale; scaleY = scale
                translationX = offset.x; translationY = offset.y
            },
        contentScale = ContentScale.Fit,
    )
}

/** The desktop editor's three main settings, over the useful part of their ranges. */
@Composable
private fun StretchPanel(vm: MainViewModel, s: Stretch) = Column(Modifier.padding(top = 8.dp)) {
    @Composable
    fun setting(label: Int, value: Float, range: ClosedFloatingPointRange<Float>, text: String, change: (Float) -> Unit) =
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(stringResource(label), Modifier.width(92.dp), style = MaterialTheme.typography.bodyMedium)
            Slider(value.coerceIn(range), change, Modifier.weight(1f).height(36.dp), valueRange = range)
            Text(text, Modifier.width(60.dp).padding(start = 8.dp), style = MaterialTheme.typography.bodySmall)
        }
    setting(R.string.strength, s.strength, 0f..25f, "%.1f".format(s.strength)) { vm.adjust(s.copy(strength = it)) }
    setting(R.string.black_point, s.black, -60f..10f, "%.1f σ".format(s.black)) { vm.adjust(s.copy(black = it)) }
    setting(R.string.white_point, s.white, 95f..99.99f, "%.2f%%".format(s.white)) { vm.adjust(s.copy(white = it)) }
    Row {
        TextButton({ vm.resetStretch() }) { Text(stringResource(R.string.reset)) }
        TextButton({ vm.applyStretch() }, enabled = vm.live != null && !vm.applying) {
            Text(stringResource(if (vm.applying) R.string.applying else R.string.apply))
        }
    }
}
