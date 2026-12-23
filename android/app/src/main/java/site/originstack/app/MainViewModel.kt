package site.originstack.app

import android.app.ActivityManager
import android.app.Application
import android.app.ApplicationExitInfo
import android.content.ContentValues
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import androidx.annotation.StringRes
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File

sealed interface Screen {
    data object Home : Screen
    data class Copying(val done: Int, val total: Int) : Screen
    data object Reading : Screen
    data class Session(val about: SessionInfo) : Screen
    data class Running(val dir: File) : Screen
    data class Finished(val result: Result) : Screen
}

data class Counts(val light: Int, val bias: Int, val dark: Int, val flat: Int) {
    val calibration get() = bias + dark + flat
}

data class SessionInfo(
    val counts: Counts, val camera: String?, val target: String?, val exposure: Double?,
    val totalExposure: Double?, val width: Int, val height: Int, val tempMb: Double,
    val freeMb: Double, val library: Counts?,
) {
    val fits get() = tempMb + 1000 < freeMb
}

data class RunState(
    val phase: Int, val title: String, val label: String, val done: Int, val total: Int,
    val eta: Double?, val log: List<String>, val preview: File?, val previewVersion: Int,
    val caption: String, val cancelling: Boolean,
)

data class Stretch(val strength: Float, val black: Float, val white: Float) {
    fun json() = JSONObject()
        .put("ghs_b", strength.toDouble()).put("black_sigma", black.toDouble())
        .put("white_pct", white.toDouble()).toString()
}

data class Options(val type: String = "auto", val quick: Boolean = false, val online: Boolean = true)

/** A message for the user: a string resource and its arguments. */
class Message(@param:StringRes val text: Int, vararg val args: Any)

class MainViewModel(private val app: Application) : AndroidViewModel(app) {
    private val engine = EngineClient(app).also { it.bind() }
    private var work: Job? = null

    var screen by mutableStateOf<Screen>(Screen.Home); private set
    var results by mutableStateOf<List<Result>>(emptyList()); private set
    var run by mutableStateOf<RunState?>(null); private set
    var options by mutableStateOf(Options())
    var message by mutableStateOf<Message?>(null)
    var hasSession by mutableStateOf(false); private set

    /** The sliders of the finished picture, while the engine still holds it. */
    var stretch by mutableStateOf<Stretch?>(null); private set
    var live by mutableStateOf<File?>(null); private set
    var pictureVersion by mutableStateOf(0); private set
    var applying by mutableStateOf(false); private set
    private var editable: File? = null
    private var pending: Stretch? = null

    init {
        refresh()
        // a run that went on while the window was closed, or that ended with its process
        results.firstOrNull { it.status == "running" }?.let { follow(it.dir) }
    }

    override fun onCleared() {
        engine.unbind()
    }

    private fun refresh() {
        results = Results.list(app)
        hasSession = Storage.session(app).list()?.isNotEmpty() == true
    }

    fun home() {
        if (screen is Screen.Copying) work?.cancel()
        refresh()
        live = null
        screen = Screen.Home
    }

    fun open(result: Result) {
        if (result.status == "running") return follow(result.dir)
        screen = Screen.Finished(result)
        live = null
        stretch = null
        if (editable == result.dir) viewModelScope.launch { loadStretch() }
    }

    // ── choosing frames ─────────────────────────────────────────────────────────────

    fun importLights(tree: Uri) = import(tree, Storage.session(app))
    fun importCalibration(tree: Uri) = import(tree, Storage.calibration(app))

    private fun import(tree: Uri, into: File) {
        work?.cancel()
        work = viewModelScope.launch {
            screen = Screen.Copying(0, 0)
            guarded(::home) {
                Importer(app).copy(tree, into) { done, total ->
                    viewModelScope.launch {
                        if (screen is Screen.Copying) screen = Screen.Copying(done, total)
                    }
                }
                readSession()
            }
        }
    }

    fun continueSession() {
        work?.cancel()
        work = viewModelScope.launch { guarded(::home) { readSession() } }
    }

    fun removeCalibration() {
        Storage.calibration(app).deleteRecursively()
        continueSession()
    }

    private suspend fun readSession() {
        screen = Screen.Reading
        val s = JSONObject(engine.call("summarize", Storage.session(app).path)!!)
        val library = Storage.calibration(app).takeIf { it.list()?.isNotEmpty() == true }
            ?.let { counts(JSONObject(engine.call("summarize", it.path)!!)) }
        fun text(key: String) = if (s.isNull(key)) null else s.getString(key)
        fun number(key: String) = if (s.isNull(key)) null else s.getDouble(key)
        screen = Screen.Session(
            SessionInfo(
                counts(s), text("camera"), text("target"), number("exposure_s"),
                number("total_exposure_s"), s.optInt("width"), s.optInt("height"),
                number("scratch_mb") ?: 0.0, app.noBackupFilesDir.usableSpace / 1e6, library,
            ),
        )
    }

    private fun counts(summary: JSONObject) = summary.getJSONObject("counts").let {
        Counts(it.optInt("light"), it.optInt("bias"), it.optInt("dark"), it.optInt("flat"))
    }

    // ── a run ───────────────────────────────────────────────────────────────────────

    fun start(about: SessionInfo) {
        val name = about.target ?: "stack"
        val json = JSONObject().put("name", name).put("target_type", options.type)
            .put("quick", options.quick).put("offline", !options.online)
        if (about.library != null) json.put("cal_dir", Storage.calibration(app).path)
        val dir = Results.begin(app, name, about.counts.light)
        EngineService.run(app, json, Storage.session(app), dir)
        follow(dir)
    }

    fun cancelRun() {
        viewModelScope.launch { runCatching { engine.call("cancel") } }
    }

    private fun follow(dir: File) {
        work?.cancel()
        run = null
        live = null
        stretch = null
        editable = null
        screen = Screen.Running(dir)
        work = viewModelScope.launch {
            val deaths = engine.deaths.value
            var idle = 0
            while (true) {
                val result = withContext(Dispatchers.IO) { Results.load(dir) } ?: return@launch home()
                if (result.status != "running") return@launch finished(result)
                try {
                    val s = JSONObject(engine.call("snapshot")!!)
                    // idle for long: the run this folder belongs to ended with an earlier process
                    idle = if (s.getString("status") == "running") 0 else idle + 1
                    if (s.getString("status") == "running") run = state(s)
                } catch (e: CancellationException) {
                    throw e
                } catch (_: Exception) {
                    idle++
                }
                if (engine.deaths.value != deaths || idle > MAX_IDLE) {
                    withContext(Dispatchers.IO) {
                        // it may have finished in the same moment
                        if (Results.load(dir)?.status == "running") Results.finish(
                            dir,
                            JSONObject().put("status", "error").put("error", app.getString(whyEnded())),
                        )
                        Storage.work(app).resolve("tmp").deleteRecursively()
                        Storage.work(app).resolve("tmp").mkdirs()
                    }
                    return@launch finished(Results.load(dir) ?: return@launch home())
                }
                delay(POLL_MS)
            }
        }
    }

    /** What the system says about the end of the engine's process (Android 11+). */
    private fun whyEnded(): Int {
        if (Build.VERSION.SDK_INT < 30) return R.string.run_killed
        val exit = app.getSystemService(ActivityManager::class.java)
            .getHistoricalProcessExitReasons(app.packageName, 0, 8)
            .firstOrNull { it.processName.endsWith(":engine") }
        return when (exit?.reason) {
            ApplicationExitInfo.REASON_CRASH, ApplicationExitInfo.REASON_CRASH_NATIVE,
            ApplicationExitInfo.REASON_ANR, ApplicationExitInfo.REASON_INITIALIZATION_FAILURE,
            -> R.string.run_crashed
            ApplicationExitInfo.REASON_USER_REQUESTED, ApplicationExitInfo.REASON_USER_STOPPED,
            -> R.string.run_stopped
            else -> R.string.run_killed
        }
    }

    private suspend fun finished(result: Result) {
        refresh()
        if (screen !is Screen.Running) return
        screen = Screen.Finished(result)
        if (result.status == "ok") {
            editable = result.dir
            loadStretch()
        }
    }

    private fun state(s: JSONObject): RunState {
        val log = s.getJSONArray("log")
        return RunState(
            s.optInt("phase"), s.optString("phase_title"), s.optString("label"), s.optInt("done"),
            s.optInt("total"), if (s.isNull("eta")) null else s.getDouble("eta"),
            List(log.length()) { log.getString(it) },
            if (s.isNull("preview")) null else File(s.getString("preview")),
            s.optInt("preview_version"), s.optString("preview_caption"), s.optBoolean("cancelling"),
        )
    }

    // ── the finished picture ────────────────────────────────────────────────────────

    private suspend fun loadStretch() {
        stretch = runCatching { engine.call("stretch_state") }.getOrNull()?.let(::parseStretch)
        if (stretch == null) editable = null
    }

    private fun parseStretch(json: String): Stretch? {
        if (json == "null") return null
        val o = JSONObject(json)
        return Stretch(
            o.optDouble("ghs_b", 8.0).toFloat(), o.optDouble("black_sigma", 0.0).toFloat(),
            o.optDouble("white_pct", 99.5).toFloat(),
        )
    }

    /** Render with these settings. While one render runs, only the newest request waits. */
    fun adjust(to: Stretch) {
        stretch = to
        val idle = pending == null
        pending = to
        if (idle) viewModelScope.launch {
            guarded({}) {
                while (true) {
                    val now = pending ?: break
                    live = File(engine.call("live_stretch", now.json())!!)
                    pictureVersion++
                    if (pending == now) break
                }
            }
            pending = null
        }
    }

    fun resetStretch() = viewModelScope.launch {
        guarded({}) { engine.call("reset_stretch")?.let(::parseStretch)?.let(::adjust) }
    }

    /** Renders the full-size picture, which takes a phone some seconds. */
    fun applyStretch() = viewModelScope.launch {
        if (applying) return@launch
        applying = true
        guarded({}) {
            engine.call("save_stretch", (stretch ?: return@guarded).json())
            live = null
            pictureVersion++
            message = Message(R.string.saved)
        }
        applying = false
    }

    /** The picture to share: with its caption strip while the engine can still make one. */
    fun share(result: Result, send: (File) -> Unit) = viewModelScope.launch {
        val card = if (editable == result.dir) runCatching { engine.call("share_card") }.getOrNull() else null
        (card?.let(::File) ?: result.picture)?.let(send)
    }

    fun savePicture(result: Result) = viewModelScope.launch {
        guarded({}) {
            withContext(Dispatchers.IO) {
                val file = result.picture ?: return@withContext
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, file.name)
                    put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
                    put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/OriginStack")
                }
                val uri = app.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)!!
                copy(file, uri)
            }
            message = Message(R.string.saved)
        }
    }

    fun saveTo(file: File, uri: Uri) = viewModelScope.launch {
        guarded({}) {
            withContext(Dispatchers.IO) { copy(file, uri) }
            message = Message(R.string.saved)
        }
    }

    private fun copy(file: File, uri: Uri) {
        app.contentResolver.openOutputStream(uri, "wt")!!.use { out -> file.inputStream().use { it.copyTo(out) } }
    }

    fun delete(result: Result) {
        result.dir.deleteRecursively()
        home()
    }

    private suspend fun guarded(onError: () -> Unit, block: suspend () -> Unit) {
        try {
            block()
        } catch (e: CancellationException) {
            throw e
        } catch (e: Importer.NoFrames) {
            message = Message(R.string.err_no_frames)
            onError()
        } catch (e: Importer.NoSpace) {
            message = Message(R.string.err_no_space, e.needed / 1e9, e.free / 1e9)
            onError()
        } catch (e: Exception) {
            message = Message(R.string.err_generic, e.message ?: e.toString())
            onError()
        }
    }

    companion object {
        private const val POLL_MS = 700L
        private const val MAX_IDLE = 40

        /** Saving into the shared Pictures folder without a permission needs Android 10. */
        val canSavePictures = Build.VERSION.SDK_INT >= 29
    }
}
