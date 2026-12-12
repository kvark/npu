#!/bin/bash
# Cargo runner for Android: runs a binary on the device that adb reaches,
# from /data/local/tmp/npu, whose linker namespace sees vendor libraries.
#
#   CARGO_TARGET_AARCH64_LINUX_ANDROID_RUNNER="bash tools/android-run.sh"
#
# The shell of `adb shell` may use the DSP through the vendor's DSP service
# on many phones; `run-as` usually may not.
set -e
export MSYS_NO_PATHCONV=1
bin="$1"
shift
# Arguments, each in single quotes for the device's shell.
args=""
for arg in "$@"; do
    args="$args '${arg//\'/\'\\\'\'}'"
done
name=$(basename "${bin//\\//}")
adb push "$bin" "/data/local/tmp/npu/$name" >/dev/null
adb shell "mkdir -p /data/local/tmp/npu && cd /data/local/tmp/npu && chmod 755 $name && TMPDIR=/data/local/tmp/npu $NPU_ENV ./$name$args"
