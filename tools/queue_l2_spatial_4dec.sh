#!/usr/bin/env bash
# 4 Dec 2026 (author approved: "build the spatial context and queue both runs"). Two 20k-step L2 runs, one after the other
# through run_job (machine lock, thermal watchdog), each followed by the real-bitstream comparison on the VALIDATION files
# (one 256x256 packed crop per file, 46 files; bound asserted on every pixel). Test split untouched.
#   A  l2sp_on_l1_lin_l0.05_s0 : spatial L2 on the cheap L1 (msh, lambda 0.05, 0.087 bpp)
#   B  l2sp_nol1_s0            : same spatial L2, no L1 at all (control: what does L1 add?)
set -u
cd "$(dirname "$0")/.."
PY=~/miniconda3/envs/openmmlab/bin/python; PK=/media/PortableHDD/06_Datasets/rawpixls_cc0_packed; L1=l1_lin_l0.05_s0
log() { echo "$(date '+%F %T') $*"; }
for v in "l2sp_on_${L1}_s0:--l1 runs/$L1/last.pth" "l2sp_nol1_s0:--no-l1"; do
  n=${v%%:*}; a=${v#*:}
  $PY tools/run_job.py --name $n -- $PY -m rawcodec.train_l2 --arch spatial $a --data $PK --out runs/$n \
      --iters 20000 --val-every 5000 --seed 0
  [ -f runs/$n/DONE ] || { log "$n did not finish"; continue; }
  $PY tools/run_job.py --name eval_$n -- $PY -m rawcodec.eval_l2_learned --l2 runs/$n/last.pth --data $PK \
      --l1-eval runs/$L1/eval_val --floor runs/$L1/eval_val/l2_summary.json --out runs/$n/eval_val
  log "$n evaluated"
done
log "queue_l2_spatial_4dec finished"
