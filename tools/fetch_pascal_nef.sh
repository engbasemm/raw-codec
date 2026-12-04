#!/usr/bin/env bash
# Overnight fetch of PASCAL RAW original NEF files (Stanford purl hq050zr7488, CC BY-NC-SA 3.0) for the paper-2 floor check.
# The deposit is one tar.gz split into 14 parts of 10 GB; NEFs come after ~47 GB of full-size JPEGs, so the parts are streamed in
# order into tar, which writes only *.NEF / *.nef (JPEGs are read and discarded, never stored).
# Stops by itself when MAX_NEF files are complete or free space on the SSD falls below MIN_FREE_GB. Low CPU and I/O priority.
#   nohup bash tools/fetch_pascal_nef.sh > fetch.log 2>&1 &
set -u
OUT=/media/PortableHDD/06_Datasets/PASCAL_RAW_NEF
MAX_NEF=${MAX_NEF:-400}
MIN_FREE_GB=${MIN_FREE_GB:-15}
BASE="https://stacks.stanford.edu/file/druid:hq050zr7488/PASCALRAW.tar.gz"
mkdir -p "$OUT"; cd "$OUT"
echo "$(date '+%F %T') start, MAX_NEF=$MAX_NEF MIN_FREE_GB=$MIN_FREE_GB"

stream() { for p in aa ab ac ad ae af ag ah ai aj ak al am an; do
             echo "$(date '+%F %T') part $p" >&2
             curl -sL --retry 5 --retry-delay 30 "$BASE$p" || { echo "$(date '+%F %T') curl failed on $p" >&2; return 1; }
           done; }

( stream | ionice -c3 nice -n 15 tar xzf - --wildcards --no-anchored '*.NEF' '*.nef' --exclude='._*' ) &
PIPE=$!

while kill -0 $PIPE 2>/dev/null; do
  sleep 60
  n=$(find "$OUT" -iname '*.nef' ! -name '._*' -size +1M 2>/dev/null | wc -l)
  free=$(df -BG --output=avail /media/PortableHDD | tail -1 | tr -dc '0-9')
  echo "$(date '+%F %T') nef $n, free ${free} GB"
  if [ "$n" -gt "$MAX_NEF" ] || [ "$free" -lt "$MIN_FREE_GB" ]; then
    echo "$(date '+%F %T') stop: nef $n, free ${free} GB"
    pkill -P $PIPE; pkill -f "curl -sL --retry 5 --retry-delay 30 $BASE" ; kill $PIPE 2>/dev/null
    break
  fi
done
# the file being written when the stream stopped is incomplete: remove the newest NEF
last=$(find "$OUT" -iname '*.nef' ! -name '._*' -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)
[ -n "$last" ] && echo "$(date '+%F %T') removing possibly incomplete $last" && rm -f -- "$last"
echo "$(date '+%F %T') done: $(find "$OUT" -iname '*.nef' ! -name '._*' | wc -l) NEF files" | tee "$OUT/DONE"
