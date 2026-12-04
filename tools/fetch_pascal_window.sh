#!/usr/bin/env bash
# PASCAL RAW original NEFs (Stanford purl hq050zr7488, CC BY-NC-SA 3.0) in daily download windows (author, 3 Dec 2026):
# downloads only between WIN_START and WIN_END (default 03:00-09:00), every day until enough NEFs are in.
#   downloader: saves the 10 GB parts in order to $PARTS with curl -C - (resumes inside a part across windows);
#   feeder:     streams each COMPLETE part into tar in order (the pipe simply waits between windows), keeps only *.NEF,
#               and deletes each part once it has been read, so at most ~2 parts sit on the SSD.
# Stops when MAX_NEF NEFs are complete or free space < MIN_FREE_GB; then removes the last (possibly cut) NEF and writes DONE.
#   setsid nohup bash tools/fetch_pascal_window.sh > logs/fetch_pascal_window.log 2>&1 < /dev/null &
set -u
OUT=/media/PortableHDD/06_Datasets/PASCAL_RAW_NEF
PARTS=$OUT/_parts
MAX_NEF=${MAX_NEF:-100000}; MIN_FREE_GB=${MIN_FREE_GB:-15}   # 4 Dec: full NEF set (RAW-JointGAD design)
WIN_START=${WIN_START:-03:00}; WIN_END=${WIN_END:-09:00}
BASE="https://stacks.stanford.edu/file/druid:hq050zr7488/PASCALRAW.tar.gz"
LIST="aa ab ac ad ae af ag ah ai aj ak al am an"
FULL=10737418240
mkdir -p "$OUT" "$PARTS"; cd "$OUT"
log() { echo "$(date '+%F %T') $*"; }
in_window() { [ "$WIN_START" = "$WIN_END" ] && return 0      # equal start and end = continuous (author, 4 Dec)
  local now; now=$(date +%H:%M); [[ "$now" > "$WIN_START" || "$now" == "$WIN_START" ]] && [[ "$now" < "$WIN_END" ]]; }
complete() { [ -f "$PARTS/$1.ok" ]; }
md5_of() { curl -s https://purl.stanford.edu/hq050zr7488.xml | grep -A3 "PASCALRAW.tar.gz$1\"" | grep -o 'type="md5">[0-9a-f]*' | cut -d'>' -f2; }
nef_count() { find "$OUT" -maxdepth 4 -iname '*.nef' ! -name '._*' -size +1M 2>/dev/null | wc -l; }

downloader() {
  for p in $LIST; do
    while ! complete $p; do
      [ -f "$OUT/STOP" ] && return
      if ! in_window; then sleep 60; continue; fi
      if [ "$WIN_START" = "$WIN_END" ]; then left=86400; else
        end_s=$(date -d "today $WIN_END" +%s); left=$(( end_s - $(date +%s) )); [ $left -lt 60 ] && { sleep 60; continue; }; fi
      log "download $p (resume), window ends $WIN_END"
      timeout $left ionice -c3 curl -sL -C - --retry 5 --retry-delay 30 -o "$PARTS/$p.part" "$BASE$p"
      sz=$(stat -c %s "$PARTS/$p.part" 2>/dev/null || echo 0)
      want=$FULL; [ "$p" = an ] && want=8507181589          # sizes from the purl listing
      # 4 Dec: part aa overshot by 1.8 MB (junk tail after a resume) and the loop retried every second for 6 h.
      # Now: an overshoot is cut to the published size; every full part is checked against the purl md5;
      # a bad part is moved aside and downloaded again; a pass without progress waits 60 s.
      if [ "$sz" -gt $want ]; then truncate -s $want "$PARTS/$p.part"; log "part $p overshoot $sz cut to $want"; sz=$want; fi
      if [ "$sz" -eq $want ]; then
        got=$(md5sum "$PARTS/$p.part" | cut -d' ' -f1); exp=$(md5_of $p)
        if [ -n "$exp" ] && [ "$got" = "$exp" ]; then
          mv "$PARTS/$p.part" "$PARTS/$p" && touch "$PARTS/$p.ok" && log "part $p complete ($sz bytes, md5 ok)"
        else
          log "part $p md5 $got != published $exp: moved aside, downloading again"; mv "$PARTS/$p.part" "$PARTS/$p.bad"
        fi
      else
        log "part $p at $sz bytes"; [ "$sz" -eq "${prev:-}" ] && sleep 60
      fi
      prev=$sz
    done
  done
}

feeder() {
  for p in $LIST; do
    until complete $p || [ -f "$OUT/STOP" ]; do sleep 60; done
    [ -f "$OUT/STOP" ] && return
    log "feed $p"; cat "$PARTS/$p"; rm -f "$PARTS/$p"; log "fed and deleted $p"
  done
}

downloader > >(cat >&2) 2>&1 &
DL=$!
( feeder 2> >(cat >&2) | ionice -c3 nice -n 15 tar xzf - --wildcards --no-anchored '*.NEF' '*.nef' --exclude='._*' ) &
FD=$!
log "start: window $WIN_START-$WIN_END, MAX_NEF=$MAX_NEF, MIN_FREE_GB=$MIN_FREE_GB"
while kill -0 $FD 2>/dev/null || kill -0 $DL 2>/dev/null; do
  sleep 300
  n=$(nef_count); free=$(df -BG --output=avail /media/PortableHDD | tail -1 | tr -dc '0-9')
  log "nef $n, free ${free} GB, parts on disk: $(ls $PARTS | tr '\n' ' ')"
  if [ "$n" -gt "$MAX_NEF" ] || [ "$free" -lt "$MIN_FREE_GB" ]; then
    log "stop: nef $n, free ${free} GB"; touch "$OUT/STOP"
    pkill -f "curl -sL -C - --retry 5 --retry-delay 30 -o $PARTS"; pkill -P $FD; kill $FD $DL 2>/dev/null; break
  fi
done
last=$(find "$OUT" -iname '*.nef' ! -name '._*' -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)
[ -n "$last" ] && log "removing possibly incomplete $last" && rm -f -- "$last"
log "done: $(nef_count) NEF files; parts left: $(ls $PARTS | tr '\n' ' ')" | tee "$OUT/DONE"
