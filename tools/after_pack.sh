#!/usr/bin/env bash
# 4 Dec 2026: resume packing (white-level fix in floor_check.load), then re-run the CFA survey and the floor check with the fix.
set -u
cd "$(dirname "$0")/.."
D=/media/PortableHDD/06_Datasets/rawpixls_cc0_sample; PK=/media/PortableHDD/06_Datasets/rawpixls_cc0_packed; PY=~/venvs/paper2/bin/python
OMP_NUM_THREADS=2 ionice -c3 nice -n 15 $PY -I tools/pack_raw.py --raw-dir $D --out $PK >> logs/pack_raw.log 2>&1
OMP_NUM_THREADS=4 nice -n 15 $PY -I tools/cfa_survey.py --raw-dir $D --manifest $D/MANIFEST.json --out evidence/cfa_survey_rawpixls > logs/cfa_survey_rawpixls.log 2>&1
OMP_NUM_THREADS=4 nice -n 15 $PY -I tools/floor_check.py --nef-dir $D --n 60 --out evidence/floor_check_rawpixls > logs/floor_check_rawpixls.log 2>&1
echo "$(date '+%F %T') after_pack finished" >> logs/after_pack.log
