"""Checks rawcodec.bounds against floor_check.bins (same bins, same representatives) on the packed noise fits."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from floor_check import bins
from rawcodec.bounds import bins_starts, quantise
meta = json.load(open(sys.argv[1] + "/meta.json")); n = 0
for stem, m in list(meta.items())[:40]:
    for p in range(4):
        a, b = m["noise"][p]["a"], m["noise"][p]["b"]
        for k in (0.25, 0.5, 1.0):
            lut, reps = bins(k, a, b, m["black"], m["white"]); st, rp = bins_starts(k, a, b, m["black"], m["white"])
            x = np.arange(m["white"] + 1)
            assert np.array_equal(lut[x], quantise(x, st)) and np.array_equal(reps, rp), (stem, p, k); n += 1
print("bounds identical to floor_check.bins in", n, "cases")
