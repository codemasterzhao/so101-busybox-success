#!/usr/bin/env python3
"""Decode a LeRobot v3 dataset's AV1 videos into per-(episode, camera) JPEG packs at 416x240.

One work item = one source mp4 (one camera). Every frame is decoded in order, mapped to its
episode by timestamp (frame k of an episode sits at from_timestamp + k / fps), resized with
swscale AREA, JPEG-encoded and appended. A finished episode is written once to
  <dst>/frames/<cam>/ep<episode:06d>.bin   (b"JPGS", uint32 n, (n+1) uint64 offsets, JPEG bytes)
and each finished mp4 gets a marker <dst>/_done/<cam>/c<chunk>_f<file>.json with per-episode
frame counts, byte sizes and sha256. Items with a marker are skipped, so reruns resume.
Every episode must come out with exactly `length` frames, or the item fails.
"""
import argparse, glob, hashlib, io, json, os, struct, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

CAMS = ("front", "top", "wrist")
W, H = 416, 240


def work_items(src):
    ep = pq.read_table(sorted(glob.glob(f"{src}/meta/episodes/*/*.parquet"))).to_pydict()
    items = {}
    for i, e in enumerate(ep["episode_index"]):
        for cam in CAMS:
            k = f"videos/observation.images.{cam}"
            key = (cam, ep[f"{k}/chunk_index"][i], ep[f"{k}/file_index"][i])
            items.setdefault(key, []).append((e, ep[f"{k}/from_timestamp"][i], ep["length"][i]))
    return [(cam, c, f, sorted(eps, key=lambda x: x[1])) for (cam, c, f), eps in sorted(items.items())]


def pack(jpegs):
    offs = np.zeros(len(jpegs) + 1, np.uint64)
    offs[1:] = np.cumsum([len(j) for j in jpegs])
    return b"JPGS" + struct.pack("<I", len(jpegs)) + offs.tobytes() + b"".join(jpegs)


def convert(src, dst, cam, chunk, file, eps, fps, quality, threads):
    marker = f"{dst}/_done/{cam}/c{chunk:03d}_f{file:03d}.json"
    if os.path.exists(marker):
        return marker, 0
    starts = [s for _, s, _ in eps]
    cur, out, report = 0, [], {}
    with av.open(f"{src}/videos/observation.images.{cam}/chunk-{chunk:03d}/file-{file:03d}.mp4") as c:
        stream = c.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = threads
        for frame in c.decode(stream):
            t = float(frame.pts * stream.time_base)
            while cur + 1 < len(eps) and t >= starts[cur + 1] - 0.5 / fps:
                cur += 1
            e, start, length = eps[cur]
            k = round((t - start) * fps)
            if k != len(out):
                raise RuntimeError(f"{cam} c{chunk} f{file} ep{e}: frame at t={t:.4f} maps to {k}, expected {len(out)}")
            rgb = frame.reformat(width=W, height=H, format="rgb24", interpolation="AREA").to_ndarray()
            b = io.BytesIO()
            Image.fromarray(rgb).save(b, "JPEG", quality=quality)
            out.append(b.getvalue())
            if len(out) == length:
                data = pack(out)
                path = f"{dst}/frames/{cam}/ep{e:06d}.bin"
                with open(path, "wb") as f:
                    f.write(data)
                report[e] = {"frames": length, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                out = []
    missing = [e for e, _, _ in eps if e not in report]
    if missing or out:
        raise RuntimeError(f"{cam} c{chunk} f{file}: incomplete episodes {missing[:5]} (+{len(missing)}), {len(out)} stray frames")
    with open(marker, "w") as f:
        json.dump({"src": src, "cam": cam, "chunk": chunk, "file": file, "episodes": report}, f)
    return marker, sum(r["frames"] for r in report.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--threads", type=int, default=2, help="decoder threads per process")
    a = ap.parse_args()
    fps = json.load(open(f"{a.src}/meta/info.json"))["fps"]
    i, n = map(int, a.shard.split("/"))
    items = work_items(a.src)[i::n]
    for cam in CAMS:
        os.makedirs(f"{a.dst}/frames/{cam}", exist_ok=True)
        os.makedirs(f"{a.dst}/_done/{cam}", exist_ok=True)
    print(f"shard {a.shard}: {len(items)} mp4 files, {sum(len(x[3]) for x in items)} episode-camera packs, {a.procs} procs", flush=True)
    t0, frames, failed = time.time(), 0, 0
    with ProcessPoolExecutor(a.procs) as ex:
        futs = {ex.submit(convert, a.src, a.dst, cam, c, f, eps, fps, a.quality, a.threads): (cam, c, f) for cam, c, f, eps in items}
        for done, fut in enumerate(as_completed(futs), 1):
            try:
                frames += fut.result()[1]
            except Exception as e:  # report every bad file, fail at the end
                failed += 1
                print(f"FAILED {futs[fut]}: {e!r}", flush=True)
            if done % 10 == 0 or done == len(futs):
                dt = time.time() - t0
                print(f"{done}/{len(futs)} files, {frames} frames, {frames / dt:.0f} frames/s, {dt / 60:.1f} min", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
