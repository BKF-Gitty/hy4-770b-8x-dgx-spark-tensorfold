#!/usr/bin/env bash
# Runs ON one node: download that node's eighth of tencent/Hy4-FP8 into $HY4_FP8_DIR, checking every LFS file's
# sha256.   bash ~/$HY4_DIR/weights/pull-part.sh <part 0-7>
# Needs ~/$HY4_DIR/weights/part-<K>.sha256 (weights/make-part-lists.py; weights/push-tools.sh copies it there).
# SRC defaults to Hugging Face; point it at a local mirror (same paths) to avoid 8 internet downloads.
# HF_TOKEN (optional, for a gated repo) is passed to curl through a private header file, not on the command line.
# Safe to re-run: files whose checksum already matches are skipped.
set -uo pipefail
PART=${1:?part index required}
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=/dev/null
source "$HERE/cluster.env"
export SRC=${SRC:-https://huggingface.co/tencent/Hy4-FP8/resolve/main}
export DEST=$HY4_FP8_DIR
LIST=$HERE/part-$PART.sha256
LOG=$HERE/pull-$PART.log
[ -f "$LIST" ] || { echo "missing $LIST"; exit 1; }
mkdir -p "$DEST"
export HDR=/dev/null
if [ -n "${HF_TOKEN:-}" ]; then
  HDR=$(mktemp); chmod 600 "$HDR"; printf 'Authorization: Bearer %s\n' "$HF_TOKEN" > "$HDR"; trap 'rm -f "$HDR"' EXIT
fi
echo "$(date '+%F %T') start part $PART on $(hostname -s)" >> "$LOG"
xargs -P 2 -L 1 sh -c '
  sum=$1; f=$2; out="$DEST/$f"
  if [ -f "$out" ] && { [ "$sum" = - ] || [ "$(sha256sum "$out" | cut -d" " -f1)" = "$sum" ]; }; then echo "have $f"; exit 0; fi
  mkdir -p "$(dirname "$out")"
  if curl -sSfL -H @"$HDR" --retry 10 --retry-all-errors --retry-delay 5 -o "$out.part" "$SRC/$f" &&
     { [ "$sum" = - ] || [ "$(sha256sum "$out.part" | cut -d" " -f1)" = "$sum" ]; }; then
    mv "$out.part" "$out"; echo "ok $f"
  else
    echo "FAIL $f"
  fi
' sh < "$LIST" >> "$LOG" 2>&1
if (cd "$DEST" && grep -v '^-  ' "$LIST" | sha256sum --quiet -c -) >> "$LOG" 2>&1; then
  echo "$(date '+%F %T') part $PART ALL OK ($(wc -l < "$LIST") files)" | tee -a "$LOG"
else
  echo "$(date '+%F %T') part $PART CHECKSUM FAILURES (re-run to retry)" | tee -a "$LOG"; exit 1
fi
