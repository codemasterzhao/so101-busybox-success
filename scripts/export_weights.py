"""Training checkpoint -> release files: model.safetensors (the EMA weights) and config.json.

python scripts/export_weights.py <run dir>/final_ema.pt <out dir>
"""
import json
import os
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from busybox_success.model import CAMS, H, MEAN, MIL, STD, W

KEEP = ("epochs", "episodes_per_gpu", "stride", "tail", "topk", "frame_sup", "aux_weight", "aux_margin",
        "lr_backbone", "lr_head", "wd", "warmup", "smooth", "clip", "ema", "seed")  # no local paths


def main(src, out):
    ck = torch.load(src, map_location="cpu")
    sd, args = ck["ema"], ck["args"]
    MIL().load_state_dict(sd)  # strict: same layout as the release model
    os.makedirs(out, exist_ok=True)
    save_file({k: v.contiguous() for k, v in sd.items()}, f"{out}/model.safetensors")
    cfg = {"cams": list(CAMS), "height": H, "width": W, "hidden": 512, "mean": MEAN, "std": STD, "jpeg_quality": 90,
           "stride": args["stride"], "tail": args["tail"], "topk": args["topk"], "threshold": 0.0,
           "train_args": {k: args[k] for k in KEEP}}
    with open(f"{out}/config.json", "w") as f:
        json.dump(cfg, f, indent=1)
    print(f"wrote {out}/model.safetensors ({len(sd)} tensors) and {out}/config.json")


if __name__ == "__main__":
    main(*sys.argv[1:3])
