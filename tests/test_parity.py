"""The release package against the training code, on CPU with random weights (nothing is downloaded).

python tests/test_parity.py
"""
import importlib.util
import os
import sys
import types

import numpy as np
import torch
import torchvision

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from busybox_success import CAMS, MIL, SuccessDiscriminator, bag_index

CFG = {"stride": 2, "tail": 16, "topk": 1, "threshold": 0.0, "jpeg_quality": 90, "hidden": 512}


def training_module():
    spec = importlib.util.spec_from_file_location("train_mil", f"{ROOT}/training/train_mil.py")
    tm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tm)
    resnet50 = torchvision.models.resnet50
    tm.torchvision = types.SimpleNamespace(models=types.SimpleNamespace(  # same network without the ImageNet download
        resnet50=lambda weights, norm_layer: resnet50(weights=None, norm_layer=norm_layer),
        ResNet50_Weights=torchvision.models.ResNet50_Weights))
    return tm


def main():
    tm = training_module()
    torch.manual_seed(0)
    ref = tm.MIL().eval()
    sd = {k: (v.uniform_(0.5, 1.5) if k.endswith("running_var") else v + 0.05 * torch.randn_like(v)) for k, v in ref.state_dict().items()}
    ref.load_state_dict(sd)
    net = MIL()
    net.load_state_dict(ref.state_dict())  # strict: same names and shapes
    clf = SuccessDiscriminator(net, CFG, "cpu")

    for n in list(range(1, 70)) + [337, 1000]:
        assert bag_index(n, 2, 16) == tm.bag_index(n, 2, 16), n

    x = torch.randint(0, 256, (6, 3, 3, tm.H, tm.W), dtype=torch.uint8)
    with torch.no_grad():
        want = ref((x.float() - tm.MEAN) / tm.STD)
    got = clf.logits(x)
    d = (got - want).abs().max().item()
    assert d < 1e-4, d
    print(f"logits match the training model: max |diff| {d:.2e}")

    T = 41  # an episode already at 416 x 240, so no resize (and no PyAV) is needed
    rng = np.random.default_rng(0)
    frames = {c: rng.integers(0, 256, (T, tm.H, tm.W, 3), dtype=np.uint8) for c in CAMS}
    r = clf.predict(frames, jpeg=False)
    idx = tm.bag_index(T, 2, 16)
    xs = torch.stack([torch.from_numpy(frames[c][idx]).permute(0, 3, 1, 2) for c in CAMS], 1)
    with torch.no_grad():
        z = ref((xs.float() - tm.MEAN) / tm.STD).numpy()
    for thr in (0.0, float(np.median(z))):  # also a threshold that splits the steps, to exercise onset_frame
        clf.cfg["threshold"] = thr
        r = clf.predict(frames, jpeg=False)
        rec = tm.episode_record({}, idx, z - thr, 1)  # training's onset is "logit > 0"
        assert r["frames"] == idx and r["peak_frame"] == rec["argmax_frame"] and r["onset_frame"] == rec["onset_frame"], (r, rec)
        assert abs(r["logit"] - thr - rec["logit"]) < 1e-4 and r["success"] == (rec["logit"] > 0)
    clf.cfg["threshold"] = 0.0
    print(f"episode result matches the training eval: {len(idx)} scored frames, onset {r['onset_frame']}, peak {r['peak_frame']}")

    rj = clf.predict(frames)  # with the JPEG round trip
    assert len(rj["frame_logits"]) == len(idx)
    print("all checks passed")


if __name__ == "__main__":
    main()
