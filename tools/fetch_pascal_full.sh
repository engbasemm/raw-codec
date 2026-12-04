#!/usr/bin/env bash
# PASCAL RAW original NEFs (Stanford purl hq050zr7488, CC BY-NC-SA 3.0), full set, continuous download (author, 4 Dec 2026).
# Replaces fetch_pascal_window.sh. That script streamed each part into tar while downloading; its feeder wrote its log lines into
# the same pipe as the archive data. On 4 Dec at 09:05 tar saw text instead of gzip and exited, and the feeder then deleted the
# verified part aa (10 GB), which had to be fetched again.
# This script never deletes a part before the whole archive has been extracted and checked:
#   1. download the 14 parts in order (curl -C - resumes); each complete part is checked against the purl md5. An overshoot is cut
#      to the published size; a bad part is moved aside and fetched again. A pass without progress waits 60 s.
#   2. when all 14 parts are verified: cat aa..an | tar xz, keeping only *.NEF. Logs go to files, never into the data stream.
#   3. only if tar exits 0 and the NEF count is at least MIN_NEF: write DONE, then delete the parts (KEEP_PARTS=1 keeps them).
#      Otherwise the parts stay and FAILED is written.
#   setsid nohup bash tools/fetch_pascal_full.sh > logs/fetch_pascal_full.log 2>&1 < /dev/null &
set -u
OUT=/media/PortableHDD/06_Datasets/PASCAL_RAW_NEF
PARTS=$OUT/_parts
MIN_NEF=${MIN_NEF:-4259}            # one NEF per annotated image (4,259 annotation files in the archive's PASCALRAW/annotations)
BASE="https://stacks.stanford.edu/file/druid:hq050zr7488/PASCALRAW.tar.gz"
LIST="aa ab ac ad ae af ag ah ai aj ak al am an"
FULL=10737418240
mkdir -p "$OUT" "$PARTS"
log() { echo "$(date '+%F %T') $*" >&2; }
md5_of() { curl -s https://purl.stanford.edu/hq050zr7488.xml | grep -A3 "PASCALRAW.tar.gz$1\"" | grep -o 'type="md5">[0-9a-f]*' | cut -d'>' -f2; }
want_of() { [ "$1" = an ] && echo 8507181589 || echo $FULL; }
nef_count() { find "$OUT" -iname '*.nef' ! -name '._*' ! -path "$PARTS/*" -size +1M 2>/dev/null | wc -l; }

rm -f "$PARTS"/*.ok                  # old markers; a part counts as done only as the verified file $PARTS/<p>
for p in $LIST; do
  want=$(want_of $p); prev=-1
  while [ ! -f "$PARTS/$p" ]; do
    [ -f "$OUT/STOP" ] && { log "STOP file: exit"; exit 0; }
    log "download $p (resume)"
    ionice -c3 curl -sL -C - --retry 5 --retry-delay 30 -o "$PARTS/$p.part" "$BASE$p"
    sz=$(stat -c %s "$PARTS/$p.part" 2>/dev/null || echo 0)
    if [ "$sz" -gt "$want" ]; then truncate -s "$want" "$PARTS/$p.part"; log "part $p overshoot $sz cut to $want"; sz=$want; fi
    if [ "$sz" -eq "$want" ]; then
      got=$(md5sum "$PARTS/$p.part" | cut -d' ' -f1); exp=$(md5_of $p)
      if [ -n "$exp" ] && [ "$got" = "$exp" ]; then mv "$PARTS/$p.part" "$PARTS/$p"; log "part $p complete, md5 ok"
      else log "part $p md5 $got != published $exp: moved aside"; mv "$PARTS/$p.part" "$PARTS/$p.bad.$(date +%s)"; fi
    else
      log "part $p at $sz of $want bytes"; [ "$sz" -eq "$prev" ] && sleep 60
    fi
    prev=$sz
  done
done

log "all 14 parts verified; extracting NEFs"
cd "$OUT"
files=(); for p in $LIST; do files+=("$PARTS/$p"); done
cat "${files[@]}" | ionice -c3 nice -n 15 tar xzf - --wildcards --no-anchored '*.NEF' '*.nef' --exclude='._*' 2> "$OUT/tar_err.log"
st=("${PIPESTATUS[@]}"); n=$(nef_count)
log "cat exit ${st[0]}, tar exit ${st[1]}, NEF files $n"
if [ "${st[0]}" -eq 0 ] && [ "${st[1]}" -eq 0 ] && [ "$n" -ge "$MIN_NEF" ]; then
  echo "$(date '+%F %T') $n NEF files, tar ok" > "$OUT/DONE"
  [ "${KEEP_PARTS:-0}" = 1 ] || { rm -f "${files[@]}"; log "parts deleted after a clean extraction"; }
else
  echo "$(date '+%F %T') extraction incomplete: tar ${st[1]}, $n NEF (want >= $MIN_NEF); parts kept" > "$OUT/FAILED"
  log "extraction incomplete; parts kept"
fi
