#!/usr/bin/env bash
# Second stream for the PASCAL RAW parts (author, 4 Dec 2026: "download another part now"). The archive is one tar.gz in 14
# parts, usable only when all are present, so this only shortens the time to completion: it fetches parts from the END
# (an, am, ...) while tools/fetch_pascal_full.sh goes forward. It writes <p>.rev, checks the published md5, then renames to <p>,
# which the forward script treats as done and skips. It stops at the first part the forward script has started (<p>.part).
set -u
PARTS=/media/PortableHDD/06_Datasets/PASCAL_RAW_NEF/_parts
BASE="https://stacks.stanford.edu/file/druid:hq050zr7488/PASCALRAW.tar.gz"
log() { echo "$(date '+%F %T') $*"; }
md5_of() { curl -s https://purl.stanford.edu/hq050zr7488.xml | grep -A3 "PASCALRAW.tar.gz$1\"" | grep -o 'type="md5">[0-9a-f]*' | cut -d'>' -f2; }
want_of() { [ "$1" = an ] && echo 8507181589 || echo 10737418240; }
for p in an am al ak aj ai ah ag af ae ad; do
  [ -f "$PARTS/$p" ] && continue
  [ -e "$PARTS/$p.part" ] && { log "forward stream has reached $p: stop"; exit 0; }
  want=$(want_of $p); prev=-1
  while [ ! -f "$PARTS/$p" ]; do
    log "download $p (resume)"
    ionice -c3 curl -sL -C - --retry 5 --retry-delay 30 -o "$PARTS/$p.rev" "$BASE$p"
    sz=$(stat -c %s "$PARTS/$p.rev" 2>/dev/null || echo 0)
    [ "$sz" -gt "$want" ] && { truncate -s "$want" "$PARTS/$p.rev"; sz=$want; }
    if [ "$sz" -eq "$want" ]; then
      got=$(md5sum "$PARTS/$p.rev" | cut -d' ' -f1); exp=$(md5_of $p)
      if [ -n "$exp" ] && [ "$got" = "$exp" ]; then mv "$PARTS/$p.rev" "$PARTS/$p"; log "part $p complete, md5 ok"
      else log "part $p md5 mismatch: moved aside"; mv "$PARTS/$p.rev" "$PARTS/$p.bad.rev.$(date +%s)"; fi
    else log "part $p at $sz of $want"; [ "$sz" -eq "$prev" ] && sleep 60; fi
    prev=$sz
  done
done
log "reverse stream finished"
