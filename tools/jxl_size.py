"""Bits of the JPEG XL lossless bitstream of a uint16 image stored as .npy (effort 7, decoded and checked). Run in the paper2 venv
(imagecodecs), e.g. from rawcodec/eval_int.py:  ~/venvs/paper2/bin/python -I tools/jxl_size.py <img.npy>  -> prints the bit count."""
import sys

import imagecodecs as ic
import numpy as np

a = np.load(sys.argv[1]).astype(np.uint16)
s = ic.jpegxl_encode(a, lossless=True, effort=7, numthreads=4)
assert np.array_equal(np.asarray(ic.jpegxl_decode(s)).reshape(a.shape), a)
print(8 * len(s))
