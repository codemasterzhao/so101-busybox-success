"""Frame loading and preprocessing: the same path the training frames took.

Training frames (training/convert_frames.py): PyAV decodes the AV1 video, one swscale call
converts each frame to rgb24 and resizes it to 416 x 240 with AREA interpolation, PIL encodes it
as JPEG quality 90, and torchvision's decode_jpeg reads it back. `video_frames` and
`lerobot_episode` repeat the decode-and-resize call exactly; `to_input` repeats the JPEG round
trip and resizes frames that come in at another size.
"""
import glob
import io
import json
import os

import numpy as np
import torch
from PIL import Image
from torchvision.io import decode_jpeg

from .model import CAMS, H, W


def _resize(frame):  # av.VideoFrame -> uint8 [H, W, 3]
    return frame.reformat(width=W, height=H, format="rgb24", interpolation="AREA").to_ndarray()


def video_frames(path, start=0.0, length=None, fps=None):
    """Frames of a video file, resized like training: all of them, or `length` frames from time `start` (s)."""
    import av
    out = []
    with av.open(path) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        if length is not None and start > 0:
            c.seek(int(max(0.0, start - 1.0) / s.time_base), stream=s)  # lands on a keyframe before the start
        for fr in c.decode(s):
            if length is None:
                out.append(_resize(fr))
                continue
            t = float(fr.pts * s.time_base)
            k = round((t - start) * fps)
            if k < 0:
                continue
            if k >= length:
                break
            if k != len(out):
                raise RuntimeError(f"{path}: the frame at t={t:.3f} s is frame {k}, expected {len(out)}")
            out.append(_resize(fr))
    if length is not None and len(out) != length:
        raise RuntimeError(f"{path}: got {len(out)} frames, expected {length}")
    return np.stack(out)


def lerobot_episode(root, episode):
    """{camera: uint8 [T, 240, 416, 3]} for one episode of a LeRobot v3.0 dataset.

    `root` is a local dataset directory or a Hugging Face dataset id; for an id, only the metadata
    and the three video files that hold this episode are downloaded.
    """
    import pyarrow.parquet as pq
    hub = not os.path.isdir(root)
    if hub:
        from huggingface_hub import snapshot_download
        get = lambda patterns: snapshot_download(root, repo_type="dataset", allow_patterns=patterns)
        d = get(["meta/info.json", "meta/episodes/*/*.parquet"])
    else:
        d = root
    info = json.load(open(f"{d}/meta/info.json"))
    keys = [f"observation.images.{c}" for c in CAMS]
    cols = ["episode_index", "length"] + [f"videos/{k}/{f}" for k in keys for f in ("chunk_index", "file_index", "from_timestamp")]
    rows = pq.read_table(sorted(glob.glob(f"{d}/meta/episodes/*/*.parquet")), columns=cols).to_pylist()
    rows = [r for r in rows if r["episode_index"] == episode]
    if len(rows) != 1:
        raise KeyError(f"episode {episode} is not in {root}")
    e = rows[0]
    paths = [info["video_path"].format(video_key=k, chunk_index=e[f"videos/{k}/chunk_index"], file_index=e[f"videos/{k}/file_index"]) for k in keys]
    if hub:
        d = get(paths)
    return {c: video_frames(f"{d}/{p}", e[f"videos/{k}/from_timestamp"], e["length"], info["fps"]) for c, k, p in zip(CAMS, keys, paths)}


def to_input(frames, idx, jpeg_quality=90):
    """{camera: uint8 [T, h, w, 3] RGB} -> uint8 [len(idx), 3 views, 3, H, W] for the time steps in idx.

    Frames that are not 416 x 240 are resized with swscale AREA. Each frame then goes through a
    JPEG round trip at `jpeg_quality`, as the training frames did; pass None for frames that are
    already decoded training frames.
    """
    views = []
    for cam in CAMS:
        steps = []
        for t in idx:
            rgb = np.ascontiguousarray(frames[cam][t], dtype=np.uint8)
            if rgb.shape[:2] != (H, W):
                import av
                rgb = _resize(av.VideoFrame.from_ndarray(rgb, format="rgb24"))
            if jpeg_quality:
                b = io.BytesIO()
                Image.fromarray(rgb).save(b, "JPEG", quality=jpeg_quality)
                steps.append(decode_jpeg(torch.frombuffer(bytearray(b.getvalue()), dtype=torch.uint8)))
            else:
                steps.append(torch.from_numpy(rgb).permute(2, 0, 1))
        views.append(torch.stack(steps))
    return torch.stack(views, 1)
