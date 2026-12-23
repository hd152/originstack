package site.originstack.app

import android.content.Context
import android.net.Uri
import android.provider.DocumentsContract
import android.provider.DocumentsContract.Document
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File
import java.io.IOException

/**
 * Copies the frames of a folder the user picked into the app's storage: the picker hands out
 * content URIs, and the stacker needs files it can memory-map.
 */
class Importer(private val context: Context) {

    class NoSpace(val needed: Long, val free: Long) : IOException()
    class NoFrames : IOException()

    private class Source(val uri: Uri, val path: String, val size: Long)

    suspend fun copy(tree: Uri, into: File, onProgress: (done: Int, total: Int) -> Unit) =
        withContext(Dispatchers.IO) {
            val sources = ArrayList<Source>()
            collect(tree, DocumentsContract.getTreeDocumentId(tree), "", 0, sources)
            if (sources.none { it.path.substringAfterLast('.').lowercase() !in SIDE_FILES }) throw NoFrames()
            into.deleteRecursively()
            into.mkdirs()
            val needed = sources.sumOf { it.size }
            if (needed + SPARE > into.usableSpace) throw NoSpace(needed + SPARE, into.usableSpace)
            try {
                sources.forEachIndexed { i, s ->
                    currentCoroutineContext().ensureActive()
                    onProgress(i, sources.size)
                    val target = File(into, s.path)
                    target.parentFile!!.mkdirs()
                    val stream = context.contentResolver.openInputStream(s.uri)
                        ?: throw IOException("cannot open ${s.path}")
                    stream.use { from -> target.outputStream().use { from.copyTo(it, 1 shl 20) } }
                }
            } catch (e: Throwable) {
                into.deleteRecursively()
                throw e
            }
            onProgress(sources.size, sources.size)
        }

    private fun collect(tree: Uri, id: String, prefix: String, depth: Int, out: MutableList<Source>) {
        val children = DocumentsContract.buildChildDocumentsUriUsingTree(tree, id)
        val columns = arrayOf(
            Document.COLUMN_DOCUMENT_ID, Document.COLUMN_DISPLAY_NAME,
            Document.COLUMN_MIME_TYPE, Document.COLUMN_SIZE,
        )
        context.contentResolver.query(children, columns, null, null, null)?.use { c ->
            while (c.moveToNext()) {
                // a provider can call a file anything: never let a name leave the folder
                val name = (c.getString(1) ?: continue).replace('/', '_').replace('\\', '_')
                if (name.startsWith(".")) continue
                if (c.getString(2) == Document.MIME_TYPE_DIR) {
                    if (depth < MAX_DEPTH) collect(tree, c.getString(0), "$prefix$name/", depth + 1, out)
                } else if (wanted(name)) {
                    val uri = DocumentsContract.buildDocumentUriUsingTree(tree, c.getString(0))
                    out += Source(uri, prefix + name, c.getLong(3))
                }
            }
        }
    }

    private fun wanted(name: String): Boolean {
        val low = name.lowercase()
        // the Origin's own finished stack is no frame, and large
        return low.substringAfterLast('.') in FRAMES + SIDE_FILES && !low.startsWith("finalstackedmaster")
    }

    companion object {
        private const val MAX_DEPTH = 3
        private const val SPARE = 500_000_000L
        private val FRAMES = setOf("fits", "fit", "fts", "fz", "gz", "xisf", "tif", "tiff", "ser", "avi")
        private val SIDE_FILES = setOf("json")
    }
}
