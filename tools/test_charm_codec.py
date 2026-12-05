"""CPU checks of the channel-group ('charm') context in rawcodec/jointgad.py LatentCodec (5 Dec 2026). openmmlab env:
    OMP_NUM_THREADS=4 nice -n 10 ~/miniconda3/envs/openmmlab/bin/python tools/test_charm_codec.py
1. Causality of the training likelihoods: the likelihood of a symbol never depends on a symbol decoded after it
   (later channel groups, and the non-anchors of its own group for an anchor).
2. Real bitstreams: decoding is deterministic, y_hat equals the training-time STE value round(y - mu) + mu (so path R at inference
   reads what the receiver decodes), and charm's bytes track its estimate as the checkerboard coder's do.
3. The 4 Dec checkerboard stage-1 checkpoint still loads through rawcodec.l1_any (unchanged layer names).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from rawcodec.jointgad import GROUPS, LatentCodec
from rawcodec.ckbd import anchor_mask

torch.manual_seed(0)
ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or c
res = []
cod = LatentCodec(M=64, context="charm").eval()
with torch.no_grad():                                   # make the context matter: non-trivial weights
    for p in list(cod.ch.parameters()) + list(cod.sp.parameters()):
        p.add_(torch.randn_like(p) * 0.05)
f0 = torch.randn(1, 64, 16, 24) * 0.5

# 1: perturb one symbol, see which likelihoods change; the side information z is held fixed (h_a reads a constant input)
step = torch.exp(cod.log_step)
def lik(y):
    with torch.no_grad():
        z_src = f0 / step                               # side information fixed
        hk = cod.h_a.register_forward_pre_hook(lambda mod, inp: (z_src,))
        out = cod(y * step, synth=False)["likelihoods"]["y"]
        hk.remove()
    return out
y0 = torch.round(f0 / step)                             # integer-ish values so the STE values are stable
L0 = lik(y0)
am = anchor_mask(16, 24, "cpu")[0, 0]
bounds = [0]
for c in GROUPS:
    bounds.append(bounds[-1] + c)
viol = 0; checked = 0
for g in range(len(GROUPS)):
    for anchor in (True, False):
        ch = bounds[g] + 1
        i, j = (6, 8) if anchor else (6, 9)
        y1 = y0.clone(); y1[0, ch, i, j] += 7
        d = (lik(y1) - L0).abs()[0] > 1e-7              # (64, 16, 24): which likelihoods changed
        d[ch, i, j] = False
        # allowed to change: later groups (all positions); same group, non-anchors (if the perturbed symbol is an anchor)
        allowed = torch.zeros_like(d)
        allowed[bounds[g + 1]:] = True
        if anchor:
            allowed[bounds[g]:bounds[g + 1]] = ~am
        viol += int((d & ~allowed).sum()); checked += 1
res.append(ok(viol == 0, f"causality: {checked} perturbations, {viol} likelihoods depend on a not-yet-decoded symbol"))

# 2
cod.gaussian_conditional.update_scale_table(torch.exp(torch.linspace(0, 1, 64) * (torch.log(torch.tensor(256.0)) - torch.log(torch.tensor(0.11))) + torch.log(torch.tensor(0.11))).tolist())
cod.entropy_bottleneck.update(force=True)
f0 = torch.randn(1, 64, 16, 24) * 0.05                  # small latents: with untrained weights and wide latents the estimate's
                                                        # 1e-9 likelihood floor overstates the escape-coded tails (same for ckbd)
with torch.no_grad():
    enc = cod.compress(f0); d1 = cod.decompress(enc["strings"], enc["shape"]); d2 = cod.decompress(enc["strings"], enc["shape"])
    fh = cod(f0, synth=False)
nb = sum(len(s) for part in enc["strings"] for s in part)
res.append(ok(len(enc["strings"]) == 2 * len(GROUPS) + 1, f"bitstream: {len(enc['strings'])} streams (2 per group + z)"))
res.append(ok(torch.equal(d1["y_hat"], d2["y_hat"]), f"bitstream: decoding deterministic ({nb} bytes)"))
err = float((fh["f0_hat"] - d1["y_hat"] * step).abs().max())
res.append(ok(err < 1e-4, f"bitstream: decoded y_hat * step equals the forward pass's F0_hat (max diff {err:.2e})"))
def ratio(c):
    """y-stream bytes / estimated y bytes. With untrained weights neither codec matches its estimate (the same ~13 % for both),
    so the check is that charm's coder matches its estimate exactly as well as the tested checkerboard coder does."""
    with torch.no_grad():
        e = c.compress(f0); o = c(f0, synth=False)
    return sum(len(s) for part in e["strings"][:-1] for s in part) / float(-torch.log2(o["likelihoods"]["y"].clamp_min(1e-9)).sum() / 8)
torch.manual_seed(1); ref = LatentCodec(M=64, context="ckbd").eval()
ref.gaussian_conditional.update_scale_table(cod.gaussian_conditional.scale_table.tolist()); ref.entropy_bottleneck.update(force=True)
rc, rr = ratio(cod), ratio(ref)
res.append(ok(abs(rc - rr) < 0.02, f"bitstream: bytes / estimate {rc:.3f} for charm vs {rr:.3f} for the checkerboard coder"))

# 3
ck = "runs/jgcodec_l0.05_s0/last.pth"
if os.path.exists(ck):
    from rawcodec.l1_any import load_l1
    net, _, a, kind = load_l1(ck, "cpu")
    res.append(ok(kind == "jg" and net.codec.context == "ckbd", "old checkerboard stage-1 checkpoint loads unchanged"))
print("ALL PASS" if all(res) else "SOME FAILED")
