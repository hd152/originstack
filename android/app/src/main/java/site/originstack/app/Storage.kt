package site.originstack.app

import android.content.Context
import org.json.JSONObject
import java.io.File
import java.text.DateFormat
import java.util.Date

/** Where the app keeps things, all in its private storage. */
object Storage {
    /** The frames of the session being worked on (copied in, replaced by the next import). */
    fun session(c: Context) = File(c.noBackupFilesDir, "session")
    fun calibration(c: Context) = File(c.noBackupFilesDir, "calibration")
    fun work(c: Context) = File(c.noBackupFilesDir, "work")
    fun data(c: Context) = File(c.noBackupFilesDir, "data")
    fun results(c: Context) = File(c.filesDir, "results")
}

/** One run's folder under results/, described by its result.json. */
data class Result(
    val dir: File, val name: String, val status: String, val error: String?,
    val seconds: Double, val lights: Int,
) {
    val picture: File? get() = file { it.endsWith(".jpg") && !it.endsWith("_share.jpg") }
    val stack: File? get() = file { it.endsWith(".fits") && !it.contains("_coverage") }
    val date: String get() = DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT)
        .format(Date(dir.name.toLongOrNull() ?: dir.lastModified()))

    private fun file(match: (String) -> Boolean) =
        dir.listFiles()?.sorted()?.firstOrNull { match(it.name) }
}

object Results {
    private const val FILE = "result.json"

    /** A new run's folder. Until [finish], its status is "running". */
    fun begin(context: Context, name: String, lights: Int): File {
        val dir = File(Storage.results(context), System.currentTimeMillis().toString())
        dir.mkdirs()
        write(dir, JSONObject().put("name", name).put("lights", lights).put("status", "running"))
        return dir
    }

    fun finish(dir: File, result: JSONObject) {
        val all = read(dir) ?: JSONObject()
        for (key in listOf("status", "error", "seconds")) {
            if (!result.isNull(key)) all.put(key, result.get(key))
        }
        write(dir, all)
    }

    fun load(dir: File): Result? {
        val o = read(dir) ?: return null
        return Result(
            dir, o.optString("name", "stack"), o.optString("status"),
            if (o.isNull("error")) null else o.optString("error"),
            o.optDouble("seconds", 0.0), o.optInt("lights"),
        )
    }

    fun list(context: Context): List<Result> =
        Storage.results(context).listFiles().orEmpty().sortedByDescending { it.name }.mapNotNull(::load)

    private fun read(dir: File) =
        runCatching { JSONObject(File(dir, FILE).readText()) }.getOrNull()

    private fun write(dir: File, o: JSONObject) {
        val part = File(dir, "$FILE.part")
        part.writeText(o.toString())
        part.renameTo(File(dir, FILE))
    }
}
