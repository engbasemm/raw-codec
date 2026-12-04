#!/usr/bin/env bash
# After tools/fetch_pascal_full.sh writes PASCAL_RAW_NEF/DONE: build the index (NEF paths, offsets, noise fits, boxes, splits),
# then measure the 600x400 -> sensor box mapping on 30 training NEFs. CPU only (nice, 4 workers); no training.
set -u
cd "$(dirname "$0")/.."
D=/media/PortableHDD/06_Datasets; OUT=$D/PASCAL_RAW_NEF; PY=~/miniconda3/envs/openmmlab/bin/python
until [ -f "$OUT/DONE" ] || [ -f "$OUT/FAILED" ]; do sleep 300; done
[ -f "$OUT/DONE" ] || { echo "$(date '+%F %T') extraction FAILED; nothing done"; exit 0; }
ANN=$D/PASCAL_RAW_NEF_part_aa/PASCALRAW/annotations; JPG=$D/PASCAL_RAW_NEF_part_aa/PASCALRAW/jpg
SPLIT=$(readlink -f ../ECCV_RAW_Adapter/data/PASCAL_RAW)/trainval
OMP_NUM_THREADS=1 nice -n 15 $PY tools/index_pascal.py --nef-root "$OUT" --ann "$ANN" --split-dir "$SPLIT" --out "$OUT/index.json" --workers 4
OMP_NUM_THREADS=4 nice -n 15 $PY tools/calib_pascal_boxes.py --index "$OUT/index.json" --jpg "$JPG" --out "$OUT/calib.json" --n 30
echo "$(date '+%F %T') after_pascal_download finished"
