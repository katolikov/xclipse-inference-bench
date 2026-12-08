# Shared paths for the shell scripts. Source it: . "$(dirname "$0")/env.sh"
#   FRAMEWORKS_DIR  framework sources (default: <repo>/frameworks, the git submodules)
#   WORK            build trees, Python environments, exported models, staged binaries (default: <repo>/work)
#   FWCMP_DEVICE_DIR  directory used on the phone (default: /data/local/tmp/fwcmp)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FW="${FRAMEWORKS_DIR:-$ROOT/frameworks}"
WORK="${WORK:-$ROOT/work}"
DEV="${FWCMP_DEVICE_DIR:-/data/local/tmp/fwcmp}"
case "$WORK$FW" in *" "*) echo "error: paths with spaces break the native builds; clone to a path without spaces or set WORK" >&2; exit 2;; esac
if [ -z "${ANDROID_NDK_HOME:-}" ]; then
  for base in "${ANDROID_HOME:-}" "${ANDROID_SDK_ROOT:-}" "$HOME/Library/Android/sdk" "$HOME/Android/Sdk"; do
    [ -d "$base/ndk" ] && ANDROID_NDK_HOME="$(ls -d "$base"/ndk/* 2>/dev/null | sort -V | tail -1)" && break
  done
fi
NDK="${ANDROID_NDK_HOME:-}"
STRIP="$(ls "$NDK"/toolchains/llvm/prebuilt/*/bin/llvm-strip 2>/dev/null | head -1)"
MODELS="mobilenet_v2 mobilenet_v3_large resnet50 unet16_512 srx2_360p"
