"""Causality of every context model in rawcodec/screen_entropy.py (CPU). With the side information z fixed, changing one symbol
may change only the likelihoods of symbols decoded AFTER it: ar - later raster positions; ckbd - nothing in its own channel group
except, for an anchor, the non-anchors; charm(_attn) - the same inside its group, and any symbol of later groups.
    CUDA_VISIBLE_DEVICES= ~/miniconda3/envs/openmmlab/bin/python tools/test_screen_entropy.py
"""
import os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rawcodec.ckbd import anchor_mask  # noqa: E402
from rawcodec.screen_entropy import GROUPS, VARIANTS, EntropyModel  # noqa: E402

torch.manual_seed(0); res = []; seen = 0
H = W = 16; am = anchor_mask(H, W, "cpu")[0, 0]
gid = torch.cat([torch.full((c,), g) for g, c in enumerate(GROUPS)])
for v in VARIANTS:
    em = EntropyModel(v).eval()
    for mod in em.modules():                                    # untrained nets: make outputs depend on inputs strongly
        if isinstance(mod, torch.nn.Conv2d):
            torch.nn.init.normal_(mod.weight, 0, 0.3)
    y = torch.round(torch.randn(1, 64, H, W) * 3)
    with torch.no_grad():
        base = em(y, zsrc=y)[0]
        bad = 0
        for (c, i, j) in [(0, 5, 5), (0, 5, 6), (9, 7, 8), (20, 8, 8), (63, 3, 4)]:
            y2 = y.clone(); y2[0, c, i, j] += 7
            ch = (em(y2, zsrc=y)[0] - base).abs()[0] > 1e-7         # (64, H, W) changed likelihoods
            ch[c, i, j] = False                                     # its own likelihood changes, of course
            C, I, J = torch.meshgrid(torch.arange(64), torch.arange(H), torch.arange(W), indexing="ij")
            if v == "hyper":
                allowed = torch.zeros_like(ch)
            elif v == "ar":
                allowed = (I > i) | ((I == i) & (J > j))
            else:
                anchor = bool(am[i, j]); same = (gid[C] == gid[c]) if v.startswith("charm") else torch.ones_like(ch)
                later = (gid[C] > gid[c]) if v.startswith("charm") else torch.zeros_like(ch)
                allowed = later | (same & (~am[I, J]) & anchor)
            bad += int((ch & ~allowed).sum()); seen += int((ch & allowed).sum())
    ok = bad == 0 and (v == "hyper" or seen > 0)
    res.append(ok); print(("PASS " if ok else "FAIL ") + f"{v}: {bad} likelihoods depend on symbols not yet decoded, {seen} allowed ones changed"); seen = 0
print("ALL PASS" if all(res) else "SOME FAILED")
