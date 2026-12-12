#!/bin/bash
# Builds the app without Gradle: the Rust library, then javac, d8, aapt2,
# zipalign and apksigner. Writes build/assistant.apk.
#
# ANDROID_HOME defaults to the SDK of Android Studio on Windows; the NDK's
# clang links the library (see CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER).
set -euo pipefail
cd "$(dirname "$0")"
SDK=${ANDROID_HOME:-$LOCALAPPDATA/Android/sdk}
TOOLS=$(ls -d "$SDK"/build-tools/* | sort -V | tail -1)
PLATFORM=$(ls -d "$SDK"/platforms/android-* | sort -V | tail -1)/android.jar
EXE=; BAT=
if [[ -f "$TOOLS/aapt2.exe" ]]; then EXE=.exe; BAT=.bat; fi

if [[ -z "${CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER:-}" ]]; then
    NDK=$(ls -d "$SDK"/ndk/* | sort -V | tail -1)
    HOST=$(ls "$NDK/toolchains/llvm/prebuilt")
    CLANG="$NDK/toolchains/llvm/prebuilt/$HOST/bin/aarch64-linux-android34-clang"
    [[ -n "$EXE" ]] && CLANG="$CLANG.cmd"
    export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CLANG"
fi
(cd .. && cargo build --release --target aarch64-linux-android --lib)

rm -rf build && mkdir -p build/classes build/apk/lib/arm64-v8a
cp ../target/aarch64-linux-android/release/libassistant.so build/apk/lib/arm64-v8a/
javac --release 11 -Xlint:-options -classpath "$PLATFORM" -d build/classes \
    java/dev/npu/assistant/*.java
"$TOOLS/d8$BAT" --release --min-api 29 --lib "$PLATFORM" --output build/apk \
    $(find build/classes -name '*.class')
"$TOOLS/aapt2$EXE" link -o build/base.apk --manifest AndroidManifest.xml -I "$PLATFORM" \
    --min-sdk-version 29 --target-sdk-version 34
(cd build/apk && "$TOOLS/aapt$EXE" add ../base.apk classes.dex lib/arm64-v8a/libassistant.so >/dev/null)
"$TOOLS/zipalign$EXE" -f -p 4 build/base.apk build/aligned.apk

KEYSTORE=${KEYSTORE:-$HOME/.android/debug.keystore}
# Windows tools take Windows paths.
if command -v cygpath >/dev/null; then KEYSTORE=$(cygpath -m "$KEYSTORE"); fi
if [[ ! -f "$KEYSTORE" ]]; then
    keytool -genkeypair -keystore "$KEYSTORE" -storepass android -keypass android \
        -alias androiddebugkey -dname "CN=Android Debug,O=Android,C=US" \
        -keyalg RSA -validity 10000
fi
"$TOOLS/apksigner$BAT" sign --ks "$KEYSTORE" --ks-pass pass:android \
    --out build/assistant.apk build/aligned.apk
echo "Built $(pwd)/build/assistant.apk"
