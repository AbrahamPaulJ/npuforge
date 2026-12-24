import org.jetbrains.kotlin.gradle.dsl.JvmTarget
import java.util.Properties
import javax.inject.Inject

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

val signingPropertiesPath = providers.environmentVariable("NPUFORGE_SIGNING_PROPERTIES").orNull
val signingPropertiesFile = signingPropertiesPath?.let { file(it) }
    ?: rootProject.file("Keys/signing.properties")
val releaseSigningProperties = if (signingPropertiesPath != null || signingPropertiesFile.isFile) {
    Properties().apply { signingPropertiesFile.inputStream().use { load(it) } }
} else null

android {
    namespace = "com.abrah.npuforge"
    compileSdk = 37
    ndkVersion = "30.0.16248370"

    defaultConfig {
        applicationId = "com.abrah.npuforge"
        // Android 13 is the app's minimum for its Snapdragon 8 Gen 2+ audience.
        minSdk = 33
        targetSdk = 37
        versionCode = 15
        versionName = "1.0.14"
        // Qualcomm's device compiler and HTP runtime are arm64-only.
        //noinspection ChromeOsAbiSupport
        ndk { abiFilters += "arm64-v8a" }
        // The SDXL compile with part of the compiler heap in RAM (Converter.stageCompile, ROADMAP.md
        // section 2). Only the preview build type can turn it on, and only when asked to.
        buildConfigField("boolean", "HEAP_RAM_TEST", "false")
    }

    releaseSigningProperties?.let { properties ->
        signingConfigs.create("npuforgeRelease") {
            storeFile = file(properties.getProperty("storeFile"))
            storeType = "PKCS12"
            storePassword = properties.getProperty("storePassword")
            keyAlias = properties.getProperty("keyAlias")
            keyPassword = properties.getProperty("keyPassword")
        }
    }

    buildTypes {
        debug {
            versionNameSuffix = "-inpaint-test2"
            // Unminified: this is a tool for one person so far, and a readable
            // stack trace is worth more than the megabytes. Revisit if it ships.
            isMinifyEnabled = false
        }
        release {
            if (releaseSigningProperties != null) {
                signingConfig = signingConfigs.getByName("npuforgeRelease")
            }
            isMinifyEnabled = false
        }
        // A shareable test build: the release variant (no debug-only probe,
        // backend or exported service), signed with the local debug key, under
        // its own application id so it installs beside the signed release.
        create("preview") {
            initWith(getByName("release"))
            signingConfig = signingConfigs.getByName("debug")
            applicationIdSuffix = ".preview"
            versionNameSuffix = "-preview"
            matchingFallbacks += "release"
            // ⚠ Our own test phone only, never an APK to share: `assemblePreview -PheapRamTest=true`.
            // Any value but true or false stops the build. After initWith, which copies release's fields.
            val heapRamTest = providers.gradleProperty("heapRamTest").getOrElse("false").toBooleanStrict()
            buildConfigField("boolean", "HEAP_RAM_TEST", heapRamTest.toString())
            // Same APK path and application id as a preview to share: the version is what tells them apart.
            if (heapRamTest) versionNameSuffix = "-preview-heaptest"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }

    packaging {
        jniLibs {
            // Snapdragon 888 (V68) is not supported. V69 stays: the HTP backend
            // loads the DEVICE's arch libraries and compiles for that arch, so
            // without them 8 Gen 1 cannot convert at all (v1.0.3-1.0.4).
            excludes += "**/libQnnHtpV68*.so"

            // ⚠ The whole design depends on this. Android blocks executing a
            // file from the writable app data dir; nativeLibraryDir is the one
            // allowed location, and useLegacyPackaging=true is what makes the
            // entries real files there instead of staying inside the APK.
            // tplconv and the QNN context-binary generator are both EXECUTABLES
            // shipped under lib*.so names for exactly this reason.
            useLegacyPackaging = true
            keepDebugSymbols += "**/libtplconv.so"
            keepDebugSymbols += "**/libcomponentconv.so"
            keepDebugSymbols += "**/libzstdpatch.so"
            keepDebugSymbols += "**/libqnncontextgen.so"
            // ⚠⚠ And every QNN library. AGP strips native libs by default, which
            // silently ALTERS them: the packaged libQnnHtpV79Skel.so came out
            // with a different md5 from the SDK file, and the DSP then refused
            // it -- "Failed to load skel, error: 4000" / "Device Creation
            // failure". The file SIZES were identical, which is why listing them
            // looked fine. Only md5 caught it.
            keepDebugSymbols += "**/libQnn*.so"
            keepDebugSymbols += "**/libstable_diffusion_core.so"
            keepDebugSymbols += "**/libqnnnetrun.so"
            // Builds for older chips (OldChip): the userland exec trampoline and the
            // graph recorder are executables too.
            keepDebugSymbols += "**/libulexec.so"
            keepDebugSymbols += "**/libgraphrec_record.so"
        }
        resources { excludes += "/META-INF/{AL2.0,LGPL2.1}" }
    }
}

// Owns compilation of the executable that Android runs from nativeLibraryDir.
abstract class CompileTplconv @Inject constructor(
    private val process: ExecOperations,
) : DefaultTask() {
    @get:InputFile abstract val source: RegularFileProperty
    @get:InputFile abstract val compiler: RegularFileProperty
    @get:InputFile abstract val ndkRevision: RegularFileProperty
    @get:Input abstract val executableName: Property<String>
    @get:OutputDirectory abstract val outputDirectory: DirectoryProperty

    @TaskAction
    fun compile() {
        val output = outputDirectory.get().file("arm64-v8a/${executableName.get()}").asFile
        output.parentFile.mkdirs()
        process.exec {
            commandLine(
                compiler.get().asFile,
                "-O2", "-std=c++17", "-ffp-contract=off", "-static-libstdc++",
                "-Wl,-z,max-page-size=16384", "-Wl,-z,common-page-size=16384",
                source.get().asFile, "-o", output,
            )
        }
    }
}

// zstd --patch-from for UNet graph variants (native/zstdpatch.c): C, with the vendored zstd 1.5.7
// single-file library (native/zstd/, BSD-3-Clause; see NOTICE and native/zstd/README.md), linked in.
// --gc-sections drops the parts zstdpatch does not call (dictionary builder, streaming API).
abstract class CompileZstdpatch @Inject constructor(
    private val process: ExecOperations,
) : DefaultTask() {
    @get:InputFile abstract val source: RegularFileProperty
    @get:InputDirectory abstract val zstdDir: DirectoryProperty
    @get:InputFile abstract val compiler: RegularFileProperty
    @get:InputFile abstract val ndkRevision: RegularFileProperty
    @get:OutputDirectory abstract val outputDirectory: DirectoryProperty

    @TaskAction
    fun compile() {
        val output = outputDirectory.get().file("arm64-v8a/libzstdpatch.so").asFile
        output.parentFile.mkdirs()
        process.exec {
            commandLine(
                compiler.get().asFile,
                "-O2", "-std=gnu11", "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections",
                "-I", zstdDir.get().asFile,
                "-Wl,-z,max-page-size=16384", "-Wl,-z,common-page-size=16384",
                source.get().asFile, zstdDir.get().file("zstd.c").asFile, "-o", output,
            )
        }
    }
}

val converterNdk = androidComponents.sdkComponents.ndkDirectory
// The NDK's per-API clang wrappers live under a host-specific prebuilt dir, and
// on Windows they are .cmd scripts. Linux resolves exactly as before.
val osName = System.getProperty("os.name").lowercase()
val ndkHost = when {
    osName.startsWith("windows") -> "windows-x86_64"
    osName.startsWith("mac") -> "darwin-x86_64"
    else -> "linux-x86_64"
}
val ndkWrapperSuffix = if (osName.startsWith("windows")) ".cmd" else ""
fun ndkClang(wrapper: String) = "toolchains/llvm/prebuilt/$ndkHost/bin/$wrapper$ndkWrapperSuffix"
val compileTplconv = tasks.register<CompileTplconv>("compileTplconv") {
    group = "build"
    description = "Build the on-device checkpoint weight converter."
    source.set(rootProject.layout.projectDirectory.file("native/tplconv.cpp"))
    executableName.set("libtplconv.so")
    ndkRevision.set(converterNdk.map { it.file("source.properties") })
    compiler.set(converterNdk.map {
        it.file(ndkClang("aarch64-linux-android31-clang++"))
    })
    outputDirectory.set(layout.buildDirectory.dir("generated/tplconv/jniLibs"))
}

val compileComponentconv = tasks.register<CompileTplconv>("compileComponentconv") {
    group = "build"
    description = "Build the on-device text encoder converter."
    source.set(rootProject.layout.projectDirectory.file("native/componentconv.cpp"))
    executableName.set("libcomponentconv.so")
    ndkRevision.set(converterNdk.map { it.file("source.properties") })
    compiler.set(converterNdk.map {
        it.file(ndkClang("aarch64-linux-android31-clang++"))
    })
    outputDirectory.set(layout.buildDirectory.dir("generated/componentconv/jniLibs"))
}

val compileZstdpatch = tasks.register<CompileZstdpatch>("compileZstdpatch") {
    group = "build"
    description = "Build the on-device zstd patch tool for UNet graph variants."
    source.set(rootProject.layout.projectDirectory.file("native/zstdpatch.c"))
    zstdDir.set(rootProject.layout.projectDirectory.dir("native/zstd"))
    ndkRevision.set(converterNdk.map { it.file("source.properties") })
    compiler.set(converterNdk.map {
        it.file(ndkClang("aarch64-linux-android31-clang"))
    })
    outputDirectory.set(layout.buildDirectory.dir("generated/zstdpatch/jniLibs"))
}

// Owns the allocator DSO preloaded only by the SDXL compiler subprocess.
abstract class CompileCompilerHeap @Inject constructor(
    private val process: ExecOperations,
) : DefaultTask() {
    @get:InputFile abstract val source: RegularFileProperty
    @get:InputFile abstract val cppSource: RegularFileProperty
    @get:InputFile abstract val symbols: RegularFileProperty
    @get:InputFile abstract val compiler: RegularFileProperty
    @get:InputFile abstract val ndkRevision: RegularFileProperty
    @get:OutputDirectory abstract val outputDirectory: DirectoryProperty

    @TaskAction
    fun compile() {
        val output = outputDirectory.get().file("arm64-v8a/libcompiler_heap.so").asFile
        output.parentFile.mkdirs()
        val cObject = temporaryDir.resolve("compiler_heap.o")
        process.exec {
            commandLine(
                compiler.get().asFile,
                "-O2", "-std=c11", "-fPIC", "-fno-builtin", "-Wall", "-Wextra",
                "-c", source.get().asFile, "-o", cObject,
            )
        }
        process.exec {
            commandLine(
                // clang -> clang++, keeping a Windows wrapper's .cmd extension last.
                compiler.get().asFile.absolutePath.let { c ->
                    if (c.endsWith(".cmd")) c.removeSuffix(".cmd") + "++.cmd" else "$c++"
                },
                "-O2", "-std=c++17", "-fPIC", "-shared", "-fno-builtin", "-Wall", "-Wextra",
                "-static-libstdc++", "-Wl,--exclude-libs,ALL",
                "-Wl,-z,max-page-size=16384", "-Wl,-z,common-page-size=16384",
                "-Wl,-z,defs", "-Wl,--version-script=${symbols.get().asFile}",
                cObject, cppSource.get().asFile, "-ldl", "-o", output,
            )
        }
    }
}

val compileCompilerHeap = tasks.register<CompileCompilerHeap>("compileCompilerHeap") {
    group = "build"
    description = "Build the storage-backed allocator for SDXL compilation."
    source.set(rootProject.layout.projectDirectory.file("native/compiler_heap.c"))
    cppSource.set(rootProject.layout.projectDirectory.file("native/compiler_new.cpp"))
    symbols.set(rootProject.layout.projectDirectory.file("native/compiler_heap.map"))
    ndkRevision.set(converterNdk.map { it.file("source.properties") })
    compiler.set(converterNdk.map {
        it.file(ndkClang("aarch64-linux-android33-clang"))
    })
    outputDirectory.set(layout.buildDirectory.dir("generated/compilerHeap/jniLibs"))
}
// Owns libulexec.so: maps the older-chip bundle's glibc loader from app storage and jumps to it,
// because an app may not execve a file there (OldChip.kt, native/ulexec/ulexec.c).
abstract class CompileUlexec @Inject constructor(
    private val process: ExecOperations,
) : DefaultTask() {
    @get:InputFile abstract val source: RegularFileProperty
    @get:InputFile abstract val compiler: RegularFileProperty
    @get:InputFile abstract val ndkRevision: RegularFileProperty
    @get:OutputDirectory abstract val outputDirectory: DirectoryProperty

    @TaskAction
    fun compile() {
        val output = outputDirectory.get().file("arm64-v8a/libulexec.so").asFile
        output.parentFile.mkdirs()
        process.exec {
            commandLine(
                compiler.get().asFile,
                "-O2", "-std=gnu11", "-Wall", "-Wextra",
                "-Wl,-z,max-page-size=16384", "-Wl,-z,common-page-size=16384",
                source.get().asFile, "-o", output,
            )
        }
    }
}

val compileUlexec = tasks.register<CompileUlexec>("compileUlexec") {
    group = "build"
    description = "Build the userland exec trampoline for builds for older chips."
    source.set(rootProject.layout.projectDirectory.file("native/ulexec/ulexec.c"))
    ndkRevision.set(converterNdk.map { it.file("source.properties") })
    compiler.set(converterNdk.map {
        it.file(ndkClang("aarch64-linux-android31-clang"))
    })
    outputDirectory.set(layout.buildDirectory.dir("generated/ulexec/jniLibs"))
}

androidComponents.onVariants { variant ->
    variant.sources.jniLibs?.addGeneratedSourceDirectory(compileUlexec, CompileUlexec::outputDirectory)
    variant.sources.jniLibs?.addGeneratedSourceDirectory(compileTplconv, CompileTplconv::outputDirectory)
    variant.sources.jniLibs?.addGeneratedSourceDirectory(compileComponentconv, CompileTplconv::outputDirectory)
    variant.sources.jniLibs?.addGeneratedSourceDirectory(compileZstdpatch, CompileZstdpatch::outputDirectory)
    variant.sources.jniLibs?.addGeneratedSourceDirectory(compileCompilerHeap, CompileCompilerHeap::outputDirectory)
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.lifecycle.runtime.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.material3)
    testImplementation("junit:junit:4.13.2")
}
