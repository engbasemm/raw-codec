#!/usr/bin/env bash
# Runs after the raw.pixls.us sample is complete: CFA survey on every file, then the floor check on 60 files (seed 0). Low priority.
set -u
cd "$(dirname "$0")/.."
D=/media/PortableHDD/06_Datasets/rawpixls_cc0_sample
until grep -q "^done:" logs/fetch_rawpixls.log; do sleep 120; done
PY=~/venvs/paper2/bin/python
OMP_NUM_THREADS=4 nice -n 15 $PY tools/cfa_survey.py --raw-dir $D --manifest $D/MANIFEST.json --out evidence/cfa_survey_rawpixls > logs/cfa_survey_rawpixls.log 2>&1
OMP_NUM_THREADS=4 nice -n 15 $PY tools/floor_check.py --nef-dir $D --n 60 --out evidence/floor_check_rawpixls > logs/floor_check_rawpixls.log 2>&1
echo "$(date '+%F %T') after_rawpixls finished" >> logs/after_rawpixls.log
