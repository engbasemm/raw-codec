#!/usr/bin/env bash
# Author-approved 4 Dec 2026: first L1 run (100k it, lambda 0.05, mu 0, seed 0), started once packing has finished.
set -u
cd "$(dirname "$0")/.."
until grep -q "^done:" logs/pack_raw.log; do sleep 60; done
PY=~/miniconda3/envs/openmmlab/bin/python
$PY tools/run_job.py --name l1_lin_l0.05_s0 -- $PY -m rawcodec.train --data /media/PortableHDD/06_Datasets/rawpixls_cc0_packed \
    --out runs/l1_lin_l0.05_s0 --iters 100000 --val-every 5000 --lmbda 0.05 --mu 0 --seed 0 --batch 8 >> logs/start_l1.log 2>&1
