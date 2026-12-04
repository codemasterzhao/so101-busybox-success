#!/usr/bin/env python3
"""Build index.jsonl for the converted frames: one row per episode with labels, length and split.

Checks every episode has all three camera packs with exactly the source length (from the
conversion markers). Splits are stratified systematic samples with a fixed seed:
ID val (default 250) stratified by (run, success); OOD held-out (default 200) by
(cell, policy, light, success). Episodes whose outcome is in --drop (default: fail) are left out.
first_green / last_green (board-state press window, None when the board did not record a press)
are copied from press_frames.jsonl for frame supervision; they do not affect the split.
"""
import argparse, glob, json, random, collections
import pyarrow.parquet as pq

CAMS = ("front", "top", "wrist")


def load_set(tag, raw, frames, drop):
    labels = {r["episode_index"]: r for r in map(json.loads, open(f"{raw}/labels.jsonl"))}
    press = {r["episode_index"]: r for r in map(json.loads, open(f"{raw}/press_frames.jsonl"))}
    ep = pq.read_table(sorted(glob.glob(f"{raw}/meta/episodes/*/*.parquet")), columns=["episode_index", "length"]).to_pydict()
    length = dict(zip(ep["episode_index"], ep["length"]))
    got = {cam: {} for cam in CAMS}
    for cam in CAMS:
        for m in glob.glob(f"{frames}/_done/{cam}/*.json"):
            for e, r in json.load(open(m))["episodes"].items():
                got[cam][int(e)] = r["frames"]
    bad = [e for e in length if any(got[c].get(e) != length[e] for c in CAMS)]
    assert not bad, f"{tag}: {len(bad)} episodes missing a camera pack or with a wrong frame count, e.g. {bad[:5]}"
    assert set(labels) == set(length) == set(press), f"{tag}: labels / press_frames / episodes disagree"
    rows = []
    for e in sorted(length):
        lab, p = labels[e], press[e]
        if lab["outcome"] in drop:
            continue
        rows.append({"set": tag, "episode": e, "frames_root": frames, "length": length[e],
                     "success": bool(lab["success"]), "outcome": lab["outcome"], "policy": lab["policy"],
                     "cell": lab["cell"], "run": lab["run"], "kind": lab["kind"], "light": float(lab["light"]),
                     "rail": lab["rail"], "seed": lab.get("seed"), "checkpoint": lab.get("checkpoint_episodes"),
                     "press_frame": p.get("press_frame"), "press_source": p.get("press_source"),
                     "first_green": p.get("first_green"), "last_green": p.get("last_green"), "split": "train"})
    return rows


def hold_out(rows, n, key, name, seed):
    rng = random.Random(seed)
    ordered = sorted(rows, key=lambda r: (key(r), rng.random()))
    step = len(ordered) / n
    for i in range(n):
        ordered[int(i * step)]["split"] = name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", nargs=2, metavar=("RAW", "FRAMES"), required=True)
    ap.add_argument("--ood", nargs=2, metavar=("RAW", "FRAMES"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--id-val", type=int, default=250)
    ap.add_argument("--ood-heldout", type=int, default=200)
    ap.add_argument("--drop", nargs="*", default=["fail"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    id_rows, ood_rows = load_set("id", *a.id, a.drop), load_set("ood", *a.ood, a.drop)
    hold_out(id_rows, a.id_val, lambda r: (r["run"], r["success"]), "val", a.seed)
    hold_out(ood_rows, a.ood_heldout, lambda r: (r["cell"], r["policy"], r["light"], r["success"]), "heldout", a.seed)
    rows = id_rows + ood_rows
    with open(a.out, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    c = collections.Counter((r["set"], r["split"], r["success"]) for r in rows)
    for k in sorted(c):
        print(k, c[k])


if __name__ == "__main__":
    main()
