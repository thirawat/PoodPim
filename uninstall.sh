#!/bin/sh
# Removes PoodPim from this Mac: the app, its start-at-login entry, settings, logs and
# permissions, and, if you say so, the downloaded model (141 MB).
#
#   curl -fsSL https://raw.githubusercontent.com/thirawat/PoodPim/main/uninstall.sh | sh
#
# Options: --yes (no questions), --model / --keep-model (delete or keep the model; with
# --yes the default is to keep it). POODPIM_APP: remove only this PoodPim.app (the app sets
# it to itself); without it, /Applications/PoodPim.app and ~/Applications/PoodPim.app.
# PoodPim.app runs this script for its menu item "Uninstall PoodPim…".
set -u

YES=0
MODEL=ask
for a in "$@"; do
  case $a in
    --yes) YES=1 ;;
    --model) MODEL=yes ;;
    --keep-model) MODEL=no ;;
    *) printf 'unknown option %s\n' "$a" >&2; exit 2 ;;
  esac
done

# Questions go to the terminal: under `curl | sh` standard input is the script itself.
ask() {
  [ "$YES" = 1 ] && return 1
  printf '%s [y/N] ' "$1" >/dev/tty
  read -r answer </dev/tty || return 1
  case $answer in y | Y | yes | YES) return 0 ;; *) return 1 ;; esac
}

DATA="$HOME/Library/Application Support/poodpim"
if [ -n "${POODPIM_APP:-}" ]; then
  set -- "$POODPIM_APP"
else
  set -- /Applications/PoodPim.app "$HOME/Applications/PoodPim.app"
fi
if [ "$YES" != 1 ]; then
  ask "ลบ PoodPim ออกจากเครื่องนี้ (แอป, การตั้งค่า, การเปิดตอนเปิดเครื่อง)?" || { echo "ยกเลิก"; exit 0; }
fi
if [ "$MODEL" = ask ]; then
  MODEL=no
  # Only OpenThai2.1 is asked about: OpenThai2.0's folder goes either way (below).
  if [ -d "$DATA/openthai2.1-asr-edge" ]; then
    SIZE=$(du -sh "$DATA/openthai2.1-asr-edge" 2>/dev/null | cut -f1)
    ask "ลบโมเดลถอดเสียง ($SIZE) ด้วยไหม? ถ้าเก็บไว้ ติดตั้งใหม่แล้วไม่ต้องดาวน์โหลดซ้ำ" && MODEL=yes
  fi
fi

# Quit the app (it may be the one that started this) and stop it starting at login.
for app in "$@"; do
  exe=$app/Contents/MacOS/poodpim
  i=0
  while pgrep -f "$exe" >/dev/null 2>&1 && [ "$i" -lt 20 ]; do
    i=$((i + 1))
    [ "$i" -eq 10 ] && pkill -f "$exe"
    sleep 0.5
  done
done
launchctl bootout "gui/$(id -u)/local.poodpim.app" 2>/dev/null
rm -f "$HOME/Library/LaunchAgents/local.poodpim.app.plist"

status=0
for app in "$@"; do
  if [ -d "$app" ]; then
    rm -rf "$app" && echo "ลบ $app แล้ว" || { echo "ลบ $app ไม่ได้ (ลองลากไปที่ถังขยะเอง)" >&2; status=1; }
  fi
done

MODEL_DIR=$DATA/openthai2.1-asr-edge
# What PoodPim makes in its data folder besides the model's folder (src/update.rs, DATA_NAMES).
NAMES="config.json vocabulary.txt vocabulary.txt.orig corrections.txt corrections.txt.orig app.lock openthai-asr .remove-2.0"
# A model folder that is a link (the model moved to another drive): only the link goes, and
# people are told where the model still is.
KEPT=
if [ "$MODEL" = yes ] && [ -L "$MODEL_DIR" ]; then
  KEPT=$( (cd -P "$MODEL_DIR" 2>/dev/null && pwd) || readlink "$MODEL_DIR")
fi
# OpenThai2.0's folder (openthai-asr) goes either way: no version uses it any more. If it is a
# link, rm removes only the link, and nothing is said about deleting a model.
OLD=0
[ -d "$DATA/openthai-asr" ] && [ ! -L "$DATA/openthai-asr" ] && OLD=1
if [ -d "$DATA" ]; then
  if [ -L "$DATA" ]; then
    # The data folder moved to another drive, a link left here: the folder it points to may
    # hold other files, so only what PoodPim made goes (through the link); the link and that
    # folder stay. rm -rf on a link inside removes the link, not what it points to.
    for name in $NAMES; do
      rm -rf "$DATA/$name"
    done
    [ "$MODEL" = yes ] && rm -rf "$MODEL_DIR"
  elif [ "$MODEL" = yes ]; then
    rm -rf "$DATA"
  else
    find "$DATA" -mindepth 1 -maxdepth 1 ! -name openthai2.1-asr-edge -exec rm -rf {} +
  fi
  if [ -n "$KEPT" ]; then
    echo "ลบการตั้งค่าแล้ว เก็บโมเดลไว้ที่ $KEPT (เป็นทางลัด จึงลบแค่ทางลัด)"
  elif [ "$MODEL" = yes ]; then
    echo "ลบการตั้งค่าและโมเดลแล้ว"
  elif [ -d "$MODEL_DIR" ]; then
    echo "ลบการตั้งค่าแล้ว (เก็บโมเดลไว้ที่ $MODEL_DIR)"
  else
    echo "ลบการตั้งค่าแล้ว"
  fi
  [ "$MODEL" != yes ] && [ "$OLD" = 1 ] && echo "ลบโมเดลรุ่นเดิม (OpenThai2.0) ด้วย เพราะ PoodPim รุ่นใหม่ใช้ไม่ได้แล้ว"
fi
rm -rf "$HOME/Library/Logs/PoodPim"
# Forget the microphone and Accessibility permissions (best effort).
tccutil reset Microphone local.poodpim.app >/dev/null 2>&1
tccutil reset Accessibility local.poodpim.app >/dev/null 2>&1

[ "$status" = 0 ] && echo "ถอนการติดตั้ง PoodPim เรียบร้อย"
exit "$status"
