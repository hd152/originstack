package site.originstack.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import com.chaquo.python.PyException
import com.chaquo.python.PyObject
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import org.json.JSONObject
import java.io.File
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.concurrent.thread

/**
 * The stacker: src/android_run.py in a process of its own. Bound, it answers the window's calls;
 * started with [ACTION_RUN], it stacks as a foreground service, so a run goes on with the screen
 * off or the window closed.
 */
class EngineService : Service() {

    private val running = AtomicBoolean(false)
    private val engine: PyObject by lazy { startPython() }

    private val binder = object : IEngine.Stub() {
        override fun call(function: String, args: Array<String>): String? = try {
            engine.callAttr(function, *args)?.toString()
        } catch (e: PyException) {
            // one of the exception types a binder call can carry back
            throw IllegalStateException(e.message)
        }
    }

    @Synchronized
    private fun startPython(): PyObject {
        if (!Python.isStarted()) Python.start(AndroidPlatform(applicationContext))
        val module = Python.getInstance().getModule("src.android_run")
        val about = module.callAttr("setup", Storage.work(this).path, Storage.data(this).path)
        Log.i(TAG, "engine ready: $about")
        return module
    }

    override fun onBind(intent: Intent): IBinder = binder

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_CANCEL -> thread { engine.callAttr("cancel") }
            ACTION_RUN -> {
                foreground(progressNotification("Starting", 0, 0))
                if (running.compareAndSet(false, true)) startRun(intent)
            }
        }
        return START_NOT_STICKY
    }

    private fun startRun(intent: Intent) {
        val options = intent.getStringExtra(EXTRA_OPTIONS) ?: "{}"
        val input = intent.getStringExtra(EXTRA_INPUT)!!
        val output = File(intent.getStringExtra(EXTRA_OUTPUT)!!)
        val lock = getSystemService(PowerManager::class.java)
            .newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "originstack:run")
        lock.acquire(MAX_RUN_MS)
        thread(name = "stack") {
            val watcher = watchProgress()
            val result = try {
                JSONObject(engine.callAttr("run", options, input, output.path).toString())
            } catch (e: Throwable) {
                Log.e(TAG, "run failed", e)
                JSONObject().put("status", "error").put("error", e.message ?: e.toString())
            }
            // The window reads this file: it is there even when the window was closed meanwhile.
            Results.finish(output, result)
            running.set(false)
            watcher.interrupt()
            if (lock.isHeld) lock.release()
            ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
            notifyDone(result.optString("status"))
            stopSelf()
        }
    }

    private fun watchProgress() = thread(name = "progress") {
        val manager = getSystemService(NotificationManager::class.java)
        try {
            while (running.get()) {
                Thread.sleep(2000)
                // an exception that leaves this thread ends the process, and the run with it
                try {
                    val s = JSONObject(engine.callAttr("snapshot").toString())
                    if (running.get()) manager.notify(
                        NOTE_RUN,
                        progressNotification(s.optString("phase_title"), s.optInt("done"), s.optInt("total")),
                    )
                } catch (e: Exception) {
                    Log.w(TAG, "no progress for the notification", e)
                }
            }
        } catch (_: InterruptedException) {
        }
    }

    /** Android 15+ allows six hours a day for this kind of service, then ends the app. */
    override fun onTimeout(startId: Int, fgsType: Int) {
        Log.w(TAG, "the system's time limit for background work was reached")
        thread { engine.callAttr("cancel") }
        ServiceCompat.stopForeground(this, ServiceCompat.STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    private fun foreground(note: Notification) {
        // not ServiceCompat: it drops the media processing type, and the system then refuses
        when {
            Build.VERSION.SDK_INT >= 35 ->
                startForeground(NOTE_RUN, note, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROCESSING)
            Build.VERSION.SDK_INT >= 29 ->
                startForeground(NOTE_RUN, note, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
            else -> startForeground(NOTE_RUN, note)
        }
    }

    private fun channel(id: String, name: Int, importance: Int): String {
        getSystemService(NotificationManager::class.java)
            .createNotificationChannel(NotificationChannel(id, getString(name), importance))
        return id
    }

    private fun openApp() = PendingIntent.getActivity(
        this, 0, Intent(this, MainActivity::class.java), PendingIntent.FLAG_IMMUTABLE,
    )

    private fun progressNotification(title: String, done: Int, total: Int): Notification {
        val cancel = PendingIntent.getService(
            this, 1, Intent(this, EngineService::class.java).setAction(ACTION_CANCEL),
            PendingIntent.FLAG_IMMUTABLE,
        )
        return NotificationCompat.Builder(
            this, channel("run", R.string.channel_run, NotificationManager.IMPORTANCE_LOW),
        )
            .setSmallIcon(R.drawable.ic_stat)
            .setContentTitle(getString(R.string.note_stacking))
            .setContentText(title)
            .setProgress(total, done, total <= 0)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(openApp())
            .addAction(0, getString(R.string.cancel), cancel)
            .build()
    }

    private fun notifyDone(status: String) {
        val text = when (status) {
            "ok" -> R.string.note_done
            "cancelled" -> return
            else -> R.string.note_failed
        }
        getSystemService(NotificationManager::class.java).notify(
            NOTE_DONE,
            NotificationCompat.Builder(
                this, channel("done", R.string.channel_done, NotificationManager.IMPORTANCE_DEFAULT),
            )
                .setSmallIcon(R.drawable.ic_stat)
                .setContentTitle(getString(text))
                .setAutoCancel(true)
                .setContentIntent(openApp())
                .build(),
        )
    }

    companion object {
        private const val TAG = "OriginStack"
        private const val ACTION_RUN = "run"
        private const val ACTION_CANCEL = "cancel"
        private const val EXTRA_OPTIONS = "options"
        private const val EXTRA_INPUT = "input"
        private const val EXTRA_OUTPUT = "output"
        private const val NOTE_RUN = 1
        private const val NOTE_DONE = 2
        private const val MAX_RUN_MS = 6 * 3600 * 1000L

        fun run(context: Context, options: JSONObject, input: File, output: File) {
            context.startForegroundService(
                Intent(context, EngineService::class.java).setAction(ACTION_RUN)
                    .putExtra(EXTRA_OPTIONS, options.toString())
                    .putExtra(EXTRA_INPUT, input.path)
                    .putExtra(EXTRA_OUTPUT, output.path),
            )
        }
    }
}
