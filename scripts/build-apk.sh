#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ANDROID_DIR="$ROOT_DIR/android"
WWW_DIR="$ANDROID_DIR/app/src/main/assets/www"
OUT_APK="${FP_OUT_APK:-$ROOT_DIR/FALSE_POSITIVE_v1.7.2.apk}"

export ANDROID_HOME="${ANDROID_HOME:-/opt/android-sdk}"
export ANDROID_SDK_ROOT="$ANDROID_HOME"

echo "[1/5] Building production web bundle (npm run typecheck && npm run build)..."
cd "$ROOT_DIR"
npm run typecheck
npm run build

echo "[2/5] Syncing dist/ -> android/app/src/main/assets/www/..."
rm -rf "$WWW_DIR"
mkdir -p "$WWW_DIR"
cp -a "$ROOT_DIR/dist/." "$WWW_DIR/"

DIST_COUNT="$(find "$ROOT_DIR/dist" -type f | wc -l)"
WWW_COUNT="$(find "$WWW_DIR" -type f | wc -l)"
echo "      Synced $WWW_COUNT files (dist had $DIST_COUNT)."
if [[ "$DIST_COUNT" -ne "$WWW_COUNT" ]]; then
  echo "ERROR: File count mismatch between dist and assets/www!" >&2
  exit 1
fi

echo "sdk.dir=$ANDROID_HOME" > "$ANDROID_DIR/local.properties"

# Create or reuse a local signing keystore if FP_KEYSTORE_PATH is not provided
KEYSTORE_PATH="${FP_KEYSTORE_PATH:-$HOME/.android/false-positive-release.jks}"
KEYSTORE_PASS="${FP_KEYSTORE_PASS:-falsepositive2026}"
KEY_ALIAS="${FP_KEY_ALIAS:-falsepositive}"
KEY_PASS="${FP_KEY_PASS:-falsepositive2026}"

mkdir -p "$(dirname "$KEYSTORE_PATH")"
if [[ ! -f "$KEYSTORE_PATH" ]]; then
  echo "[3/5] Generating RSA-2048 release keystore at $KEYSTORE_PATH..."
  keytool -genkeypair -v \
    -keystore "$KEYSTORE_PATH" \
    -storepass "$KEYSTORE_PASS" \
    -keypass "$KEY_PASS" \
    -alias "$KEY_ALIAS" \
    -keyalg RSA \
    -keysize 2048 \
    -validity 10000 \
    -dname "CN=FALSE POSITIVE, OU=Tactical Games, O=FalsePositive, L=Quarantine, S=Sector7, C=US" \
    >/dev/null 2>&1
else
  echo "[3/5] Using existing release keystore: $KEYSTORE_PATH"
fi

export FP_KEYSTORE_PATH="$KEYSTORE_PATH"
export FP_KEYSTORE_PASS="$KEYSTORE_PASS"
export FP_KEY_ALIAS="$KEY_ALIAS"
export FP_KEY_PASS="$KEY_PASS"

echo "[4/5] Compiling & signing Android Release APK via Gradle..."
cd "$ANDROID_DIR"
gradle assembleRelease --no-daemon

BUILT_APK="$ANDROID_DIR/app/build/outputs/apk/release/app-release.apk"
if [[ ! -f "$BUILT_APK" ]]; then
  echo "ERROR: Expected APK not found at $BUILT_APK" >&2
  exit 1
fi

mkdir -p "$(dirname "$OUT_APK")"
cp -f "$BUILT_APK" "$OUT_APK"

echo "[5/5] Verifying APK alignment, signature & manifest badging..."
BUILD_TOOLS="$(ls -d "$ANDROID_HOME"/build-tools/* | sort -V | tail -n 1)"
"$BUILD_TOOLS/zipalign" -c -v 4 "$OUT_APK" >/dev/null
"$BUILD_TOOLS/apksigner" verify --verbose "$OUT_APK"
BADGING="$("$BUILD_TOOLS/aapt2" dump badging "$OUT_APK")"
printf '%s\n' "$BADGING" | grep -E "^(package:|sdkVersion:|targetSdkVersion:|application-label:|launchable-activity:|uses-permission:)" || true

APK_SIZE="$(du -h "$OUT_APK" | awk '{print $1}')"
echo "SUCCESS: Built & verified signed APK -> $OUT_APK ($APK_SIZE)"
