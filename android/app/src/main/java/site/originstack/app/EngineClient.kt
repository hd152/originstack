package site.originstack.app

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.ServiceConnection
import android.os.IBinder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.filterNotNull
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.withContext

/** The window's side of [EngineService]. */
class EngineClient(private val context: Context) : ServiceConnection {
    private val service = MutableStateFlow<IEngine?>(null)

    /** Counts the times the engine's process ended by itself (usually: out of memory). */
    val deaths = MutableStateFlow(0)

    fun bind() {
        context.bindService(Intent(context, EngineService::class.java), this, Context.BIND_AUTO_CREATE)
    }

    fun unbind() = runCatching { context.unbindService(this) }

    override fun onServiceConnected(name: ComponentName, binder: IBinder) {
        service.value = IEngine.Stub.asInterface(binder)
    }

    override fun onServiceDisconnected(name: ComponentName) {
        service.value = null
        deaths.value++
    }

    /** Call a function of android_run.py; throws when it raises or the process ends. */
    suspend fun call(function: String, vararg args: String): String? =
        withContext(Dispatchers.IO) { service.filterNotNull().first().call(function, args) }
}
