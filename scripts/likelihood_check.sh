#!/usr/bin/env bash
# Does SWIFTLET_GEMV_BLOCKS=1 cost any likelihood? Scores the same texts with
# the flag off and on, over every token, and prints the paired difference.
# Needs the logits patch on this branch, and a python3 with numpy.
#
#   swift build -c release
#   scripts/likelihood_check.sh <model.qpack> <out-dir> [options]
#
#   --texts "prose code docs nonenglish long"   which texts to score
#   --cache-gb 2    expert cache budget in GiB
#   --python PATH   python with numpy (default python3)
#   --bin PATH      swiftlet binary (default .build/release/swiftlet)
#
# The texts are token ids (scripts/likelihood/*.ids) for the tokenizer that
# Qwen3.6-35B and Qwen4-35B share. Needs about 9 GB free in <out-dir>: every
# run writes its logits there, and they are deleted once compared. What stays
# is <text>.npz (per-token scores), log-*.txt (stderr) and report.txt.
set -euo pipefail

usage="usage: likelihood_check.sh <model.qpack> <out-dir> [options]"
MODEL=${1:?$usage}; OUT=${2:?$usage}; shift 2
HERE="$(cd "$(dirname "$0")" && pwd)"
BIN="$HERE/../.build/release/swiftlet"; PY=python3; CACHE_GB=2
TEXTS="prose code docs nonenglish long"
while [ $# -gt 0 ]; do
  case "$1" in
    --texts) TEXTS=$2; shift 2 ;;
    --cache-gb) CACHE_GB=$2; shift 2 ;;
    --python) PY=$2; shift 2 ;;
    --bin) BIN=$2; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

[ -x "$BIN" ] || { echo "no binary at $BIN (run: swift build -c release)" >&2; exit 1; }
[ -f "$MODEL/manifest.json" ] || { echo "$MODEL is not a .qpack container" >&2; exit 1; }
"$PY" -c 'import numpy' || { echo "$PY has no numpy; point --python at one that does" >&2; exit 1; }
for t in $TEXTS; do [ -f "$HERE/likelihood/$t.ids" ] || { echo "no text named $t" >&2; exit 2; }; done
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
# An earlier run's scores must not end up in this run's report.
rm -f "$OUT"/*.npz "$OUT/report.txt"
free=$(df -k "$OUT" | awk 'NR==2 {print int($4 / 1048576)}')
[ "$free" -ge 9 ] || { echo "only $free GiB free in $OUT, need 9" >&2; exit 1; }
trap 'rm -f "$OUT"/*.logits' EXIT

run() { # text off|on output-name
  local log="$OUT/log-$3.txt" blocks=(-u SWIFTLET_GEMV_BLOCKS)
  [ "$2" = off ] || blocks=(SWIFTLET_GEMV_BLOCKS=1)
  env "${blocks[@]}" SWIFTLET_DUMP_LOGITS="$OUT/$3.logits" \
      "$BIN" generate "$MODEL" --gpu --cache-gb "$CACHE_GB" --max-new 1 \
      --ids "$(cat "$HERE/likelihood/$1.ids")" > /dev/null 2> "$log" < /dev/null \
      || { echo "run $3 failed; see $log" >&2; exit 1; }
  # The patch compares its last row with the logits the model really uses.
  grep -q "^dump: last row equals the normal logits: true" "$log" \
      || { echo "run $3 did not dump the normal logits; see $log" >&2; exit 1; }
  echo "[$(date +%H:%M:%S)] $3: $(grep -oE 'prefill S3a: [0-9]+ tok wall=[0-9.]+s' "$log" || true)" >&2
}

first=1
for t in $TEXTS; do
  run "$t" off "$t-off"
  if [ $first = 1 ]; then
    first=0
    # Control: with the flag off, a second run has to give the same bytes.
    run "$t" off "$t-repeat"
    cmp "$OUT/$t-off.logits" "$OUT/$t-repeat.logits" \
        || { echo "two runs with the flag off differ, so differences below would mean nothing" >&2; exit 1; }
    echo "control: two runs with the flag off gave identical logits" >&2
    rm "$OUT/$t-repeat.logits"
  fi
  run "$t" on "$t-on"
  "$PY" "$HERE/likelihood_report.py" score "$HERE/likelihood/$t.ids" \
      "$OUT/$t-off.logits" "$OUT/$t-on.logits" "$OUT/$t.npz"
  rm "$OUT/$t-off.logits" "$OUT/$t-on.logits"
done

echo >&2
npz=(); for t in $TEXTS; do npz+=("$OUT/$t.npz"); done
"$PY" "$HERE/likelihood_report.py" report "${npz[@]}" > "$OUT/report.txt"
cat "$OUT/report.txt"
