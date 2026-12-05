"""One loader for every L1 kind, so eval_l1 / train_l2 / eval_l2_learned accept them all:
  msh, ckbd   rawcodec/train.py checkpoints (separate analysis transform, fixed compander)
  jg          rawcodec/train_jointgad_codec.py checkpoints: MuZone4 + ResNet-50 stem (F0 = latent) + LatentCodec, linear input
Every kind: net(x)["x_hat"] gives the L1 reconstruction (eval mode = what the decoder gets), and code_tile() gives real rANS
bytes and the decoded tile."""
import torch

from .ckbd import RawCkbd
from .model import Compander, RawMSH

KINDS = {"msh": RawMSH, "ckbd": RawCkbd}


def load_l1(path, dev, freeze=True):
    ck = torch.load(path, map_location="cpu"); a = ck["args"]
    if "stem_from" in a:                                   # JointGAD codec path
        from .train_jointgad_codec import CodecPath
        net, kind, comp = CodecPath(stem_from=None, codec=dict(context=a.get("context", "ckbd"))), "jg", Compander(0.0)
    else:
        kind = a.get("model", "msh"); net, comp = KINDS[kind](a["N"], a["M"]), Compander(a["mu"])
    if kind == "jg":                                       # coder tables (sized for the trained coder) are rebuilt by update()
        derived = ("_offset", "_quantized_cdf", "_cdf_length", "scale_table")
        missing, unexpected = net.load_state_dict({k: v for k, v in ck["state"].items() if not k.endswith(derived)}, strict=False)
        assert not unexpected and all(k.endswith(derived) for k in missing), (missing, unexpected)
        net.update()
    else:                                                  # the port's CompressionModel.load_state_dict handles its own tables
        net.load_state_dict(ck["state"]); net.update(force=True)
    net.to(dev).eval()
    if freeze:
        for p in net.parameters():
            p.requires_grad_(False)
    return net, comp, a, kind


@torch.no_grad()
def code_tile(net, kind, tp):
    """tp: (1, 4, h, w) companded input, h and w multiples of 32. Returns (bytes incl. 4 per tile, decoded x_hat)."""
    if kind == "jg":
        enc = net.codec.compress(net.f0(tp))
        dec = net.codec.decompress(enc["strings"], enc["shape"])["x_hat"]
    else:
        enc = net.compress(tp)
        dec = net.decompress(enc["strings"], enc["shape"])["x_hat"]
    return sum(len(s[0]) for s in enc["strings"]) + 4, dec
