import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("com.chaquo.python")
}

val repo: File = rootDir.parentFile
val appVersion = repo.resolve("VERSION").readText().trim()
val versionParts = appVersion.split(".").map { it.takeWhile(Char::isDigit).toIntOrNull() ?: 0 }
val local = Properties().apply {
    rootDir.resolve("local.properties").takeIf(File::exists)?.inputStream()?.use(::load)
}

// The engine as the Siril archive and the browser version ship it (tools/build_engine.py):
// src/ without the desktop window and its translations.
val engineDir = layout.buildDirectory.dir("engine")
val stageEngine = tasks.register<Sync>("stageEngine") {
    from(repo.resolve("VERSION"))
    from(repo.resolve("src")) {
        into("src")
        exclude("qt_app/**", "locales/**", "data/examples/**", "**/__pycache__/**", "desktop_app.py")
    }
    into(engineDir)
}

android {
    namespace = "site.originstack.app"
    compileSdk = 36

    defaultConfig {
        // the name on Google Play, which can never change; the code keeps its own package above
        applicationId = "site.originstack.originstack"
        minSdk = 26
        targetSdk = 36
        versionName = appVersion
        // Google Play takes each code once: androidBuild (gradle.properties) tells apart uploads of one VERSION
        val build = (findProperty("androidBuild") as String? ?: "0").trim().toInt()
        require(build in 0..9) { "androidBuild must be 0 to 9: $build" }
        versionCode = (versionParts[0] * 10000 + versionParts[1] * 100 + versionParts[2]) * 10 + build
        // -Pabis=x86_64 builds for one of them only
        ndk { abiFilters += (findProperty("abis") as String? ?: "arm64-v8a,x86_64").split(",") }
    }
    buildFeatures {
        compose = true
        buildConfig = true
        aidl = true
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildTypes {
        // Google's test banner: clicks on real ads from one's own phone can close the AdMob account
        debug { buildConfigField("String", "ADMOB_BANNER", "\"ca-app-pub-3940256099942544/9214589741\"") }
        release {
            isMinifyEnabled = false
            val unit = (findProperty("admobBanner") as String? ?: "").trim()
            require(unit.isEmpty() || Regex("ca-app-pub-\\d{16}/\\d{10}").matches(unit)) {
                "admobBanner is not an ad unit ID (ca-app-pub-.../...): $unit"
            }
            buildConfigField("String", "ADMOB_BANNER", "\"$unit\"")
        }
    }
}

kotlin { compilerOptions { jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17 } }

chaquopy {
    defaultConfig {
        version = "3.14"
        // A Python 3.14 on this computer, when it is not on the PATH: local.properties
        local.getProperty("buildPython")?.let { buildPython(it) }
        pip {
            options("--find-links", projectDir.resolve("wheels").path)
            install("numpy==2.6.0rc1")      // the first one with Android wheels on PyPI
            install("scipy==1.18.1")        // these two: tools/build_android_wheels.sh
            install("pillow==13.0.0")
            install("astro_native")         // tools/build_android_native.py
            install("tifffile==2026.12.12")
            install("certifi")
        }
        // Phase 4 reads the source of one of its functions (postprocess._early_args_read).
        pyc { src = false }
    }
    sourceSets.getByName("main") { setSrcDirs(listOf(engineDir.get().asFile, file("src/main/python"))) }
}

tasks.configureEach {
    if (name.matches(Regex("(merge|generate).*Python.*"))) dependsOn(stageEngine)
    // a rebuilt wheel keeps its name: without this Gradle goes on packaging the old one
    if (name.matches(Regex("install.*PythonRequirements"))) inputs.dir("wheels")
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2025.10.01"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.activity:activity-compose:1.11.0")
    implementation("androidx.core:core-ktx:1.17.0")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.9.4")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.4")
    implementation("com.google.android.gms:play-services-ads:25.5.0")       // 25.6 wants Kotlin 2.3
    implementation("com.google.android.ump:user-messaging-platform:4.0.0")  // consent for ads
}
