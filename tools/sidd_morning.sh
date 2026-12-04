#!/usr/bin/env bash
# 5 Dec 2026, 08:00 (author approved 4 Dec): noise-model check on the SIDD-CC scenes downloaded by then (complete scenes only;
# the download keeps running). CPU only, 4 threads, low priority; no GPU job is touched.
set -u
cd "$(dirname "$0")/.."
sleep $(( $(date -d "2026-12-05 08:00" +%s) - $(date +%s) ))
D=/media/PortableHDD/06_Datasets/SIDD_CC_raw_subset
echo "$(date '+%F %T') start; complete scenes:"; ls $D/Raw/train/Data | cut -d_ -f3 | sort | uniq -c
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 nice -n 15 ~/venvs/paper2/bin/python -I tools/noise_sidd.py --data $D --out evidence/noise_sidd.json
echo "$(date '+%F %T') noise_sidd finished (exit $?)"
