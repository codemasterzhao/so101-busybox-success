#!/usr/bin/env python3
"""Contact sheets of episode endings for a visual check (rows front/top/wrist, columns = frames).

Usage: gallery.py <index.jsonl> <out dir>. Picks 6 board-state successes, 4 last-frame successes
and 4 timeouts from the non-train splits (OOD heldout first, ID val only if heldout runs short).
Board-state successes show frames first_green-6 .. first_green+7 (cut at the end), the others
the last 8 frames; a tile is marked G when first_green <= frame <= last_green.
"""
import io, json, os, struct, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CAMS = ("front", "top", "wrist")


def frames(path, idx):
    buf = open(path, "rb").read()
    assert buf[:4] == b"JPGS", path
    n = struct.unpack("<I", buf[4:8])[0]
    offs = np.frombuffer(buf, "<u8", n + 1, 8).astype(np.int64)
    base = 8 + 8 * (n + 1)
    return [Image.open(io.BytesIO(buf[base + offs[i]: base + offs[i + 1]])).convert("RGB") for i in idx]


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def sheet(r, out):
    L, fg, lg = r["length"], r.get("first_green"), r.get("last_green")
    ts = list(range(max(0, fg - 6), min(L, fg + 8))) if fg is not None else list(range(max(0, L - 8), L))
    tiles = [frames(f"{r['frames_root']}/frames/{c}/ep{r['episode']:06d}.bin", ts) for c in CAMS]
    w, h = tiles[0][0].size
    img = Image.new("RGB", (w * len(ts), 40 + 3 * h), "white")
    d, f = ImageDraw.Draw(img), font(24)
    d.text((8, 6), f"{r['set']} ep{r['episode']} {r['outcome']} {r['press_source']} len {L} green {fg}-{lg} {r['policy']}", fill="black", font=f)
    for j, t in enumerate(ts):
        g = fg is not None and fg <= t <= lg
        for v in range(3):
            x0, y0 = j * w, 40 + v * h
            img.paste(tiles[v][j], (x0, y0))
            d.rectangle([x0, y0, x0 + 84, y0 + 30], fill="green" if g else "black")
            d.text((x0 + 4, y0 + 2), f"{t}{' G' if g else ''}", fill="white", font=f)
    path = f"{out}/{r['set']}_ep{r['episode']:06d}_{r['press_source'] or 'timeout'}.jpg"
    img.save(path, quality=90)
    return path


def main(index, out):
    rows = [json.loads(l) for l in open(index)]
    os.makedirs(out, exist_ok=True)
    kinds = ((lambda r: r["success"] and r["press_source"] == "board_state", 6),
             (lambda r: r["success"] and r["press_source"] == "last_frame", 4),
             (lambda r: not r["success"], 4))
    for want, n in kinds:
        c = [r for r in rows if r["split"] == "heldout" and want(r)]
        if len(c) < n:
            c += [r for r in rows if r["split"] == "val" and want(r)]
        for r in (c if len(c) <= n else [c[j * len(c) // n] for j in range(n)]):  # evenly spaced
            print("gallery", sheet(r, out), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
