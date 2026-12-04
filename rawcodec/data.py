"""Packed RGGB crops (tools/pack_raw.py) as a torch Dataset.

Each item: x (4, S, S) in [0, 1] = (DN - black) / (white - black), clipped; sigma (4, S, S) = the file's own noise std at x, in the
same normalised units (var = a (DN - black) + b per plane, DN units, from the pack metadata).
Flips are Bayer-correct: the crop (one packed pixel larger) is unpacked to the mosaic, mirrored, shifted by one sensor pixel to
restore the RGGB phase, and re-packed, so every plane still holds its own colour at its true position.
"""
import json, os

import numpy as np
import torch
from torch.utils.data import Dataset


def unpack(P):
    """(4, h, w) RGGB planes -> (2h, 2w) mosaic."""
    h, w = P.shape[1:]
    M = np.empty((2 * h, 2 * w), P.dtype)
    M[0::2, 0::2], M[0::2, 1::2], M[1::2, 0::2], M[1::2, 1::2] = P
    return M


def pack(M):
    """(2h, 2w) RGGB mosaic -> (4, h, w) planes (odd edges dropped)."""
    M = M[: M.shape[0] // 2 * 2, : M.shape[1] // 2 * 2]
    return np.stack([M[0::2, 0::2], M[0::2, 1::2], M[1::2, 0::2], M[1::2, 1::2]])


class PackedRaw(Dataset):
    def __init__(self, root, split, crop=256, augment=True, drop_quantised=False, return_dn=False):
        self.root, self.crop, self.augment, self.return_dn = root, crop, augment, return_dn
        self.stems = []
        meta = json.load(open(os.path.join(root, "meta.json")))
        self.items = []
        for stem, m in sorted(meta.items()):
            if m["split"] != split or (drop_quantised and m["density"] < 0.5):
                continue
            self.stems.append(stem)
            for c in m["crops"]:
                self.items.append((c, m, len(self.stems) - 1))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c, m, fid = self.items[i]
        P = np.load(os.path.join(self.root, c)).astype(np.float32)          # (4, H, W) DN
        H, W = P.shape[1:]
        S = self.crop or min(H, W) - 1
        y = np.random.randint(0, H - S); x = np.random.randint(0, W - S)        # one packed pixel of margin for the flip
        P = P[:, y:y + S + 1, x:x + S + 1]
        if self.augment:
            M = unpack(P)
            fh, fv = np.random.rand() < 0.5, np.random.rand() < 0.5
            if fh:
                M = M[:, ::-1][:, 1:-1]          # mirror; dropping one column on each side restores R G / G B
            if fv:
                M = M[::-1, :][1:-1, :]
            P = pack(M)
        P = P[:, :S, :S]
        black, rng = m["black"], m["white"] - m["black"]
        a = np.array([n["a"] for n in m["noise"]], np.float32)[:, None, None]
        b = np.array([n["b"] for n in m["noise"]], np.float32)[:, None, None]
        sig = np.sqrt(a * np.maximum(P - black, 0) + b) / rng
        x = np.clip((P - black) / rng, 0, 1)
        x, sig = torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(sig.astype(np.float32)))
        if self.return_dn:                     # integer codes (exact in float32 up to 2^24) and the file index, for the L2 layer
            return x, sig, torch.from_numpy(np.ascontiguousarray(P)), fid
        return x, sig
