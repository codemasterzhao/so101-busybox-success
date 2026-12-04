"""Score episodes from the command line; prints one JSON line per episode.

python -m busybox_success --model MODEL --lerobot DATASET --episodes 0 1 2
python -m busybox_success --model MODEL --videos front.mp4 top.mp4 wrist.mp4
"""
import argparse
import json

from .predict import SuccessDiscriminator


def main():
    ap = argparse.ArgumentParser(prog="python -m busybox_success", description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Hugging Face model id or local directory")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--lerobot", help="LeRobot v3.0 dataset: local directory or Hugging Face dataset id")
    src.add_argument("--videos", nargs=3, metavar=("FRONT", "TOP", "WRIST"), help="three video files of one episode")
    ap.add_argument("--episodes", type=int, nargs="+", default=[0], help="episode indices (with --lerobot)")
    ap.add_argument("--all-frames", action="store_true", help="score every frame instead of the evaluated subset")
    ap.add_argument("--frame-logits", action="store_true", help="also print the scored frames and their logits")
    ap.add_argument("--device", help="cuda, cpu, ... (default: cuda if available)")
    a = ap.parse_args()
    clf = SuccessDiscriminator.from_pretrained(a.model, a.device)
    for e in a.episodes if a.lerobot else [None]:
        r = clf.predict_lerobot(a.lerobot, e, all_frames=a.all_frames) if a.lerobot else clf.predict_videos(*a.videos, all_frames=a.all_frames)
        if not a.frame_logits:
            del r["frames"], r["frame_logits"]
        print(json.dumps({"episode": e, **r}), flush=True)


if __name__ == "__main__":
    main()
