"""One-off (4 Dec 2026): meta.json entries packed before floor_check.load took white = max(declared, actual max) get the corrected
white level (the declared one is kept as white_declared). Noise fits are unchanged (they exclude clipped blocks either way)."""
import json, os, sys
import rawpy
D, R = sys.argv[1], sys.argv[2]
mp = os.path.join(D, "meta.json"); meta = json.load(open(mp)); n = 0
for stem, m in meta.items():
    if "white_declared" in m:
        continue
    with rawpy.imread(os.path.join(R, m["file"])) as r:
        mx = int(r.raw_image_visible.max())
    m["white_declared"] = m["white"]
    if mx > m["white"]:
        print(stem, m["white"], "->", mx); m["white"] = mx; n += 1
json.dump(meta, open(mp, "w"), indent=1); print("fixed", n, "of", len(meta))
