"""SuccessDiscriminator: an episode's three camera streams in, success probability and per-frame logits out."""
import json
import math
import os

import numpy as np
import torch

from .frames import lerobot_episode, to_input, video_frames
from .model import CAMS, MEAN, MIL, STD


def bag_index(length, stride=2, tail=16):
    """Frames that get scored: every `stride`-th frame counted back from the last one, plus each of the last `tail`."""
    return sorted(set(range(length - 1, -1, -stride)) | set(range(max(0, length - tail), length)))


class SuccessDiscriminator:
    def __init__(self, net, config, device=None):
        self.cfg = config
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net = net.to(self.device).eval()
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 1, 3, 1, 1) * 255
        self.std = torch.tensor(STD, device=self.device).view(1, 1, 3, 1, 1) * 255

    @classmethod
    def from_pretrained(cls, name, device=None, revision=None):
        """`name`: a local directory or a Hugging Face model id with config.json and model.safetensors."""
        from safetensors.torch import load_file
        if not os.path.isdir(name):
            from huggingface_hub import snapshot_download
            name = snapshot_download(name, revision=revision, allow_patterns=["config.json", "model.safetensors"])
        cfg = json.load(open(f"{name}/config.json"))
        net = MIL(cfg["hidden"])
        net.load_state_dict(load_file(f"{name}/model.safetensors"))
        return cls(net, cfg, device)

    @torch.no_grad()
    def logits(self, x, chunk=64):
        """uint8 [N, 3 views, 3, H, W] -> float [N] time-step logits (bf16 autocast on CUDA, as in training)."""
        out = []
        for i in range(0, len(x), chunk):
            xc = (x[i:i + chunk].to(self.device).float() - self.mean) / self.std
            with torch.autocast("cuda", torch.bfloat16, enabled=self.device.type == "cuda"):
                out.append(self.net(xc).float().cpu())
        return torch.cat(out)

    def predict(self, frames, all_frames=False, jpeg=True):
        """frames: {"front", "top", "wrist": uint8 [T, h, w, 3] RGB}, the whole episode at its recorded frame rate.

        Returns success (episode logit > threshold), prob (sigmoid of the episode logit), logit
        (mean of the top-k frame logits; k = 1 for the released weights), peak_frame (highest
        frame), onset_frame (first scored frame above the threshold, None if there is none), and
        the scored frames with their logits. By default only the frames the model was evaluated
        on are scored (bag_index); all_frames=True scores every frame.
        """
        lengths = {len(frames[c]) for c in CAMS}
        if len(lengths) != 1:
            raise ValueError(f"the three cameras have different frame counts: {sorted(lengths)}")
        T = lengths.pop()
        idx = list(range(T)) if all_frames else bag_index(T, self.cfg["stride"], self.cfg["tail"])
        z = self.logits(to_input(frames, idx, self.cfg["jpeg_quality"] if jpeg else None)).numpy()
        thr = self.cfg["threshold"]
        ep = float(np.sort(z)[-self.cfg["topk"]:].mean())
        above = np.flatnonzero(z > thr)
        return {"success": ep > thr, "prob": 0.5 * (1 + math.tanh(ep / 2)), "logit": ep,
                "peak_frame": idx[int(z.argmax())], "onset_frame": idx[int(above[0])] if len(above) else None,
                "frames": idx, "frame_logits": [round(float(v), 4) for v in z]}

    def predict_lerobot(self, root, episode, **kw):
        """One episode of a LeRobot v3.0 dataset (local directory or Hugging Face dataset id)."""
        return self.predict(lerobot_episode(root, episode), **kw)

    def predict_videos(self, front, top, wrist, **kw):
        """One episode given as three video files with the same frames."""
        return self.predict({c: video_frames(p) for c, p in zip(CAMS, (front, top, wrist))}, **kw)
