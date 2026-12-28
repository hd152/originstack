#!/usr/bin/env bash
# Stack a small synthetic session with the Android app in an emulator:
#
#   python tools/create_synthetic.py
#   tools/android_smoke.sh SIGNED.apk synthetic_data OUT_DIR
#
# Takes the APK as it is, with no test code in it. The engine's service is not exported, so
# only root may start it from outside the app: a "google_apis" emulator image has `adb root`,
# a "google_play" one and a real phone do not. Leaves the stack, the picture and the log in
# OUT_DIR. Used by .github/workflows/android.yml.
set -euo pipefail

APK="$1"; FRAMES="$2"; OUT="$3"
PKG=site.originstack.originstack            # applicationId in android/app/build.gradle.kts
CODE=site.originstack.app                   # namespace: the package of its classes
WAIT="${WAIT:-300}"                         # seconds; the run itself takes well under a minute
mkdir -p "$OUT"
trap 'adb logcat -d > "$OUT/logcat.txt" 2>/dev/null || true' EXIT

# A freshly booted emulator can drop the connection ("unable to connect for root: closed"), and adbd
# restarts when it turns root: ask again until the shell is root, for about a minute at most.
uid=""
for ((try = 1; try <= 15; try++)); do
  said="$(adb root 2>&1)" || true
  case "$said" in *"cannot run as root"*) break ;; esac      # a "google_play" image or a phone
  timeout 60 adb wait-for-device || true
  uid="$(adb shell id -u 2>/dev/null | tr -d '\r')" || true
  [ "$uid" = 0 ] && break
  echo "adb root, try $try: ${said:-no answer}"
  sleep "${ROOT_PAUSE:-4}"
done
[ "$uid" = 0 ] || { echo "no adb root on this device: ${said:-no answer}"; exit 1; }
echo "Android $(adb shell getprop ro.build.version.release), page size $(adb shell getconf PAGE_SIZE)"
adb install -r "$APK"
adb logcat -c || true

# The window first: it has to open, and Android then allows the service to start.
adb shell am start -W -n "$PKG/$CODE.MainActivity"

adb shell rm -rf /data/local/tmp/session
adb push "$FRAMES" /data/local/tmp/session >/dev/null
cat > "$OUT/start.sh" <<EOS
set -e
D=/data/user/0/$PKG
mkdir -p \$D/no_backup/session \$D/files/results/1
cp /data/local/tmp/session/* \$D/no_backup/session/
for d in no_backup files; do
  chown -R \$(stat -c %u:%g \$D) \$D/\$d
  chcon -R \$(stat -c %C \$D) \$D/\$d
done
am start-foreground-service -n $PKG/$CODE.EngineService -a run \
  --es options '{"name":"smoke","offline":true,"quick":true}' \
  --es input \$D/no_backup/session --es output \$D/files/results/1
EOS
adb push "$OUT/start.sh" /data/local/tmp/start.sh >/dev/null
adb shell sh /data/local/tmp/start.sh

RESULT="/data/user/0/$PKG/files/results/1"
for ((t = 0; t < WAIT; t += 2)); do
  adb shell "[ -f $RESULT/result.json ]" && break
  sleep 2
done
adb pull "$RESULT" "$OUT/" >/dev/null
adb logcat -d > "$OUT/logcat.txt"
grep -E "OriginStack: engine ready" "$OUT/logcat.txt" || true
cat "$OUT/1/result.json" || { echo "no result after $WAIT s"; exit 1; }; echo
grep -q '"status":"ok"' "$OUT/1/result.json"
test -s "$OUT/1/smoke.fits"
test -s "$OUT/1/smoke.jpg"
grep -q "engine ready.*Native accel: astro_native" "$OUT/logcat.txt"
adb shell pidof "$PKG" >/dev/null || { echo "the window's process is gone"; exit 1; }
echo "ok after about $t s"
