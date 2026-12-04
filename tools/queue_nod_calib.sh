#!/bin/bash
# NOD per-image box mapping, following the download (5 Dec 2026): reindex what is on disk, register the new NEFs, wait, repeat;
# one final pass after the download process exits. CPU only (2 workers, nice 19); pauses while the CPU is above 80 C.
cd "$(dirname "$0")/.." || exit 1
PY=~/miniconda3/envs/openmmlab/bin/python; ROOT=/media/PortableHDD/06_Datasets/NOD_Nikon_subset
IDX=evidence/nod/index_partial.json; OUT=evidence/nod/calib_perimage.json
cpu_hot() { sensors | awk '/Package id 0/ {gsub(/[+°C]/,"",$4); exit !($4 > 80)}'; }
pass() {
  while cpu_hot; do sleep 30; done
  nice -n 19 $PY tools/index_nod.py --root $ROOT --out $IDX --workers 2 2>&1 | tail -2
  nice -n 19 $PY tools/calib_nod_perimage.py --index $IDX --seed-calib evidence/nod/calib_val30.json --out $OUT --workers 2 2>&1 \
    | grep -v Warning | tail -3
}
echo "queue_nod_calib started $(date)"
while pgrep -f "remote_zip.py get 1xnfHM7sM_zHQsJcwpEKvlXCEIv2UcR6t" >/dev/null; do pass; date; sleep 1800; done
pass
echo "queue_nod_calib finished $(date)"
