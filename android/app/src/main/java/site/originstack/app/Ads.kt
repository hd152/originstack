package site.originstack.app

import android.app.Activity
import android.util.Log
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.compose.LifecycleResumeEffect
import com.google.android.gms.ads.AdRequest
import com.google.android.gms.ads.AdSize
import com.google.android.gms.ads.AdView
import com.google.android.gms.ads.MobileAds
import com.google.android.ump.ConsentInformation.PrivacyOptionsRequirementStatus
import com.google.android.ump.ConsentRequestParameters
import com.google.android.ump.UserMessagingPlatform
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.concurrent.thread

/**
 * The banner at the bottom of the window (Google AdMob). Nothing is asked of Google while the build
 * has no ad unit (`admobBanner` in gradle.properties), and no ad before the consent that some
 * countries require. All of it stays in the window's process; the engine's knows nothing of ads.
 */
object Ads {
    private const val TAG = "OriginStackAds"
    private val started = AtomicBoolean(false)

    /** Ads may be requested, and the SDK is up. */
    var ready by mutableStateOf(false); private set

    /** The user has to be able to change their consent: the home screen shows a button for it. */
    var hasPrivacyOptions by mutableStateOf(false); private set

    /** At every start of the window: the consent form when one is due, then the SDK. */
    fun start(activity: Activity) {
        if (BuildConfig.ADMOB_BANNER.isEmpty()) return
        val consent = UserMessagingPlatform.getConsentInformation(activity)
        fun settle() {
            hasPrivacyOptions =
                consent.privacyOptionsRequirementStatus == PrivacyOptionsRequirementStatus.REQUIRED
            if (consent.canRequestAds() && started.compareAndSet(false, true)) {
                val app = activity.applicationContext
                thread(name = "ads") {
                    MobileAds.initialize(app) { activity.runOnUiThread { ready = true } }
                }
            }
        }
        consent.requestConsentInfoUpdate(
            activity, ConsentRequestParameters.Builder().build(),
            {
                UserMessagingPlatform.loadAndShowConsentFormIfRequired(activity) { error ->
                    if (error != null) Log.w(TAG, "consent form: ${error.message}")
                    settle()
                }
            },
            { error ->
                // offline, say: an answer given earlier still holds
                Log.w(TAG, "consent: ${error.message}")
                settle()
            },
        )
    }

    fun showPrivacyOptions(activity: Activity) =
        UserMessagingPlatform.showPrivacyOptionsForm(activity) { error ->
            if (error != null) Log.w(TAG, "privacy options: ${error.message}")
        }
}

/**
 * One banner for all screens. Its height is kept free before an ad arrives, so that no button moves
 * under a finger, and the line and the gap keep it apart from the buttons above it.
 */
@Composable
fun AdBanner() {
    if (!Ads.ready) return
    val context = LocalContext.current
    val width = LocalConfiguration.current.screenWidthDp
    key(width) {
        val size = remember {
            // Deprecated for the "large" banner, which takes up to a fifth of the screen: too much
            // beside a picture. This one is 50-90 dp high.
            @Suppress("DEPRECATION")
            AdSize.getCurrentOrientationAnchoredAdaptiveBannerAdSize(context, width)
        }
        val banner = remember {
            AdView(context).apply {
                adUnitId = BuildConfig.ADMOB_BANNER
                setAdSize(size)
                loadAd(AdRequest.Builder().build())
            }
        }
        DisposableEffect(banner) { onDispose { banner.destroy() } }
        // no refreshing ads, and no work for them, while a run goes on in the background
        LifecycleResumeEffect(banner) {
            banner.resume()
            onPauseOrDispose { banner.pause() }
        }
        Column(Modifier.background(MaterialTheme.colorScheme.background).navigationBarsPadding()) {
            HorizontalDivider(Modifier.padding(bottom = 8.dp))
            Box(Modifier.fillMaxWidth().height(size.height.dp), contentAlignment = Alignment.Center) {
                AndroidView({ banner })
            }
        }
    }
}
