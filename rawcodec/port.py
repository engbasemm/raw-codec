"""Loads the author's ported CompressAI (WoodScapeGit/omnidet/models/compressAI) read-only, without copying or installing it.

omnidet/models/AEs/utils.py imports IPython.display (notebook output only); a no-op stub is registered when IPython is absent.
Needs the openmmlab env (Python 3.8: the compiled rANS coder ans / _CXX is cpython-38). Override the path with RAWCODEC_OMNIDET.
"""
import os, sys, types

OMNIDET = os.environ.get("RAWCODEC_OMNIDET",
                         "/media/basem/Collection/Work/Academic/PHDWork/PHD_Topics/MTL/ValeoMTL/WoodScapeGit/omnidet")

try:
    import IPython.display  # noqa: F401
except ImportError:
    ip = types.ModuleType("IPython"); disp = types.ModuleType("IPython.display")
    disp.display = lambda *a, **k: None; disp.clear_output = lambda *a, **k: None
    ip.display = disp; sys.modules["IPython"] = ip; sys.modules["IPython.display"] = disp

if OMNIDET not in sys.path:
    sys.path.insert(0, OMNIDET)

from models.compressAI import entropy_models, layers, priors, waseda  # noqa: E402,F401
from models.compressAI.ans import BufferedRansEncoder, RansDecoder  # noqa: E402,F401
