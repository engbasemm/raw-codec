"""Stage-1 codec checkpoint (rawcodec/train_jointgad_codec.py: CodecPath) -> a load_from checkpoint for the joint detector
(rawdet/models.py: RawJointGADRetinaNet). Names: muzone.* / conv1.* / bn1.* / codec.* -> backbone.muzone.* / backbone.conv1.* /
backbone.bn1.* / backbone.codec.* (mmdet's ResNet names its stem norm 'bn1'). Stages 1-4, the neck and the head are not in the
file: with load_from they keep their initialisation (ImageNet stages, default neck and head).

    python tools/convert_stage1.py runs/jgcodec_l0.05_s0/last.pth runs/jgcodec_l0.05_s0/stage1_for_mmdet.pth
"""
import sys

import torch


def main(src, dst):
    ck = torch.load(src, map_location="cpu")
    derived = ("_offset", "_quantized_cdf", "_cdf_length", "scale_table")   # coder tables: rebuilt from the learned parameters by update()
    sd = {"backbone." + k: v for k, v in ck["state"].items() if not k.startswith("pool") and not k.endswith(derived)}
    torch.save(dict(state_dict=sd, meta=dict(source=src, it=ck.get("it"), args=ck.get("args"))), dst)
    print(f"{len(sd)} tensors -> {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
