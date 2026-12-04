#!/usr/bin/env python3
"""Three-view ResNet-50 MIL success discriminator (torchrun, one process per GPU).

Bag = one episode: every --stride-th frame counted back from the last frame, plus every frame of
the last --tail frames (a success ends right after the press, so the press is visible only in its
last few frames). A time step = the front, top and wrist frames, each through one shared ResNet-50
(ImageNet V2 weights, frozen BN, stem + layer1 frozen); the three 2048-d features are concatenated
and scored by an MLP. Episode logit = mean of the top-k time-step logits. Each episode takes two
passes (Campanella et al. 2019): score every time step without gradients, then recompute only the
selected steps with gradients.
Frame supervision (--frame-sup 1, needs first_green/last_green in the index): for a success whose
board recorded the press, the top-k is taken from steps at or after first_green - margin, up to 2
steps inside [first_green, last_green] are extra positives, and the highest-scoring step before
first_green - margin (+1 random one) are extra negatives; for a success the board did not record,
the top-k is taken from the last --tail frames. Eval never uses labels: top-k over all steps.
Stability: bf16 autocast, AdamW (lower backbone LR), warmup + cosine, grad clip, label
smoothing, EMA weights for every eval, non-finite steps skipped. Resumes from <out>/epochNN.pt.
"""
import argparse, copy, glob, hashlib, json, math, os, random, shutil, struct, time
import numpy as np
import torch, torch.distributed as dist, torch.nn as nn, torch.nn.functional as F
import torchvision
from torchvision.io import decode_jpeg
from torchvision.ops.misc import FrozenBatchNorm2d

CAMS = ("front", "top", "wrist")
H, W = 240, 416


# ---------------- data ----------------
def bag_index(length, stride, tail):
    return sorted(set(range(length - 1, -1, -stride)) | set(range(max(0, length - tail), length)))


def read_frames(path, idx):
    with open(path, "rb") as f:
        buf = f.read()
    assert buf[:4] == b"JPGS", path
    n = struct.unpack("<I", buf[4:8])[0]
    offs = np.frombuffer(buf, np.uint64, n + 1, 8).astype(np.int64)
    base = 8 + 8 * (n + 1)
    mv = memoryview(buf)
    return torch.stack([decode_jpeg(torch.frombuffer(bytearray(mv[base + offs[i]: base + offs[i + 1]]), dtype=torch.uint8)) for i in idx])


class Episodes(torch.utils.data.Dataset):
    def __init__(self, rows, stride, tail):
        self.rows, self.stride, self.tail = rows, stride, tail

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        idx = bag_index(r["length"], self.stride, self.tail)
        x = torch.stack([read_frames(f"{r['frames_root']}/frames/{c}/ep{r['episode']:06d}.bin", idx) for c in CAMS], 1)
        assert x.shape[2:] == (3, H, W), (r["set"], r["episode"], x.shape)
        return x, float(r["success"]), i, idx  # x: uint8 [T, V, 3, H, W]


def as_list(batch):
    return batch


def select(r, idx, z, args, rng):
    """Bag positions to recompute with gradients: (top-k MIL positions, [(position, frame label)])."""
    t, z = np.asarray(idx), np.asarray(z, float)
    cand, aux, fg = np.arange(len(t)), [], r.get("first_green")
    if args.frame_sup and r["success"]:
        if fg is None:  # the board did not record the press: it is at the very end
            cand = np.flatnonzero(t >= min(r["length"] - args.tail, r["length"] - 1))
        else:  # candidates and negatives are disjoint, so no step is pushed both up and down
            cand = np.flatnonzero(t >= fg - args.aux_margin)
            pos = np.flatnonzero((t >= fg) & (t <= r["last_green"])).tolist()
            neg = np.flatnonzero(t < fg - args.aux_margin).tolist()
            aux = [(p, 1.0) for p in rng.sample(pos, min(2, len(pos)))]
            if neg:
                hard = max(neg, key=lambda p: z[p])
                rest = [p for p in neg if p != hard]
                aux += [(hard, 0.0)] + [(p, 0.0) for p in rng.sample(rest, min(1, len(rest)))]
    return cand[np.argsort(-z[cand], kind="stable")[:args.topk]].tolist(), aux


def mil_loss(zs, sizes, ntop, ys, aux_lab, smooth):
    """BCE on each episode's mean top-k logit, and BCE on the aux steps (None when there are none)."""
    parts = torch.split(zs.float(), sizes)
    sm = lambda v: torch.tensor(v, dtype=torch.float32, device=zs.device) * (1 - smooth) + smooth / 2
    ep = F.binary_cross_entropy_with_logits(torch.stack([p[:n].mean() for p, n in zip(parts, ntop)]), sm(ys))
    aux = F.binary_cross_entropy_with_logits(torch.cat([p[n:] for p, n in zip(parts, ntop)]), sm(aux_lab)) if aux_lab else None
    return ep, aux


# ---------------- model ----------------
class MIL(nn.Module):
    def __init__(self, hidden=512, dropout=0.1):
        super().__init__()
        bb = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2, norm_layer=FrozenBatchNorm2d)
        bb.fc = nn.Identity()
        for m in (bb.conv1, bb.layer1):
            m.requires_grad_(False)
        self.bb = bb
        self.head = nn.Sequential(nn.LayerNorm(3 * 2048), nn.Linear(3 * 2048, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):  # x: [N, V, 3, H, W] normalized -> [N] time-step logits
        n, v = x.shape[:2]
        f = self.bb(x.flatten(0, 1).contiguous(memory_format=torch.channels_last))
        return self.head(f.float().view(n, v * 2048)).squeeze(-1)


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1) * 255


def prepare(x, dev, rng=None):
    """uint8 [T,V,3,H,W] -> normalized bf16; with rng: per-view random crop + color jitter, same for all T."""
    x = x.to(dev, non_blocking=True).float()
    if rng is not None:
        views = []
        for v in range(x.shape[1]):
            s, ar = rng.uniform(0.80, 1.0), math.exp(rng.uniform(math.log(0.9), math.log(1.1)))
            h, w = min(H, round(H * math.sqrt(s / ar))), min(W, round(W * math.sqrt(s * ar)))
            y0, x0 = rng.randint(0, H - h), rng.randint(0, W - w)
            xv = F.interpolate(x[:, v, :, y0:y0 + h, x0:x0 + w], size=(H, W), mode="bilinear", align_corners=False)
            xv = xv * rng.uniform(0.75, 1.25)  # brightness
            m = xv.mean(dim=(1, 2, 3), keepdim=True)
            xv = (xv - m) * rng.uniform(0.75, 1.25) + m  # contrast
            g = 0.299 * xv[:, :1] + 0.587 * xv[:, 1:2] + 0.114 * xv[:, 2:3]
            xv = (xv - g) * rng.uniform(0.8, 1.2) + g  # saturation
            views.append(xv.clamp(0, 255))
        x = torch.stack(views, 1)
    return ((x - MEAN.to(dev)) / STD.to(dev)).to(torch.bfloat16)


@torch.no_grad()
def score_steps(net, x, chunk):
    """Time-step logits for a whole bag; fixed chunk shape (last chunk padded)."""
    out = []
    for i in range(0, x.shape[0], chunk):
        xc = x[i:i + chunk]
        n = xc.shape[0]
        if n < chunk:
            xc = torch.cat([xc, xc[-1:].expand(chunk - n, *xc.shape[1:])])
        with torch.autocast("cuda", torch.bfloat16):
            out.append(net(xc)[:n].float())
    return torch.cat(out)


# ---------------- metrics ----------------
def auroc(s, y):
    s, y = np.asarray(s, float), np.asarray(y, bool)
    npos, nneg = y.sum(), (~y).sum()
    if not npos or not nneg:
        return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def summarize(recs, thr=0.0):
    s, y = np.array([r["logit"] for r in recs]), np.array([r["success"] for r in recs], bool)
    pred = s > thr
    tpr = (pred & y).sum() / max(y.sum(), 1)
    tnr = (~pred & ~y).sum() / max((~y).sum(), 1)
    loc = [abs(r["argmax_frame"] - r["press_frame"]) for r in recs if r["success"] and r["press_source"] == "board_state"]
    ons = [r for r in recs if r["success"] and r.get("first_green") is not None]  # onset = first step with logit > thr
    err = np.array([abs(r["onset_frame"] - r["first_green"]) for r in ons if r["onset_frame"] is not None])
    m = {"n": len(recs), "pos": int(y.sum()), "auroc": auroc(s, y), "acc": float((pred == y).mean()),
         "bal_acc": float((tpr + tnr) / 2), "tpr": float(tpr), "tnr": float(tnr),
         "loc_median_frames": float(np.median(loc)) if loc else None, "loc_within_10": float(np.mean(np.array(loc) <= 10)) if loc else None,
         "onset_n": len(ons), "onset_median_frames": float(np.median(err)) if len(err) else None,
         "onset_within_5": float((err <= 5).sum() / len(ons)) if ons else None,
         "onset_within_10": float((err <= 10).sum() / len(ons)) if ons else None,
         "onset_none": float(1 - len(err) / len(ons)) if ons else None}
    for src in ("board_state", "last_frame"):
        p = [r["logit"] > thr for r in recs if r["success"] and r["press_source"] == src]
        m[f"tpr_{src}"] = float(np.mean(p)) if p else None
    return m


def episode_record(r, idx, z, topk, keep_steps=False):
    z = np.asarray(z, float)
    above = np.flatnonzero(z > 0)
    rec = {k: r.get(k) for k in ("set", "episode", "split", "success", "policy", "cell", "light", "press_frame", "press_source", "first_green", "last_green")}
    rec.update(logit=float(np.sort(z)[-topk:].mean()), argmax_frame=idx[int(z.argmax())], onset_frame=idx[int(above[0])] if len(above) else None)
    if keep_steps:
        rec["frames"], rec["step_logits"] = list(idx), [round(float(v), 4) for v in z]
    return rec


def evaluate(net, rows, args, dev, rank, world, keep_steps=False):
    net.eval()
    mine = rows[rank::world]
    dl = torch.utils.data.DataLoader(Episodes(mine, args.stride, args.tail), batch_size=1, num_workers=args.workers, collate_fn=as_list, prefetch_factor=2)
    recs = [episode_record(mine[i], idx, score_steps(net, prepare(x, dev), args.chunk).cpu().numpy(), args.topk, keep_steps) for [(x, y, i, idx)] in dl]
    out = [None] * world
    dist.all_gather_object(out, recs)
    return [r for part in out for r in part]


def report(recs):
    m = {}
    for split in sorted({r["split"] for r in recs}):
        rs = [r for r in recs if r["split"] == split]
        m[split] = summarize(rs)
        for key in ("policy", "cell", "light"):
            m[f"{split}/by_{key}"] = {str(v): summarize([r for r in rs if r[key] == v]) for v in sorted({r[key] for r in rs}, key=str)}
    return m


# ---------------- train ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--episodes-per-gpu", type=int, default=4)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--tail", type=int, default=16, help="also take every one of the last N frames")
    ap.add_argument("--topk", type=int, default=1)
    ap.add_argument("--frame-sup", type=int, default=1, help="1: board-state press frames (first/last_green) as frame labels; 0: pure MIL")
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--aux-margin", type=int, default=8, help="frames before first_green that are neither positive nor negative")
    ap.add_argument("--chunk", type=int, default=128, help="time steps per no-grad forward")
    ap.add_argument("--lr-backbone", type=float, default=5e-5)
    ap.add_argument("--lr-head", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--smooth", type=float, default=0.05)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after this many steps")
    ap.add_argument("--eval-limit", type=int, default=0, help="smoke test: eval on this many episodes per split")
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    random.seed(args.seed + rank)
    torch.manual_seed(args.seed)
    log = (lambda *a: print(time.strftime("%H:%M:%S", time.gmtime()), *a, flush=True)) if rank == 0 else (lambda *a: None)

    rows = [json.loads(l) for l in open(args.index)]
    assert not args.frame_sup or all("first_green" in r for r in rows), "--frame-sup 1 needs first_green/last_green in the index"
    train = [r for r in rows if r["split"] == "train"]
    evals = [r for r in rows if r["split"] != "train"]
    if args.eval_limit:
        evals = [r for s in sorted({r["split"] for r in evals}) for r in [x for x in evals if x["split"] == s][:args.eval_limit]]
    os.makedirs(args.out, exist_ok=True)
    if rank == 0:
        cfg = dict(vars(args), world=world, n_train=len(train), n_eval=len(evals),
                   index_sha256=hashlib.sha256(open(args.index, "rb").read()).hexdigest(), torch=torch.__version__)
        json.dump(cfg, open(f"{args.out}/config.json", "w"), indent=1)
        log("config", json.dumps(cfg))

    model = MIL().to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [
        {"params": [p for n, p in named if n.startswith("bb.") and p.ndim > 1], "lr": args.lr_backbone, "weight_decay": args.wd},
        {"params": [p for n, p in named if n.startswith("bb.") and p.ndim <= 1], "lr": args.lr_backbone, "weight_decay": 0.0},
        {"params": [p for n, p in named if n.startswith("head.") and p.ndim > 1], "lr": args.lr_head, "weight_decay": args.wd},
        {"params": [p for n, p in named if n.startswith("head.") and p.ndim <= 1], "lr": args.lr_head, "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    sampler = torch.utils.data.distributed.DistributedSampler(train, num_replicas=world, rank=rank, shuffle=True, seed=args.seed, drop_last=True)
    dl = torch.utils.data.DataLoader(Episodes(train, args.stride, args.tail), batch_size=args.episodes_per_gpu, sampler=sampler, num_workers=args.workers,
                                     collate_fn=as_list, pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=2)
    steps_per_epoch = len(dl)
    total = args.max_steps or steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))))

    start_epoch, step = 0, 0
    ckpts = sorted(glob.glob(f"{args.out}/epoch*.pt"))
    if ckpts:
        ck = torch.load(ckpts[-1], map_location="cpu")
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, step = ck["epoch"] + 1, ck["step"]
        log(f"resumed from {ckpts[-1]} (epoch {ck['epoch']}, step {step})")
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=[local])
    log(f"train {len(train)} episodes, {steps_per_epoch} steps/epoch x {args.epochs} epochs = {total} steps; eval {len(evals)} episodes; world {world}")

    for epoch in range(start_epoch, args.epochs):
        sampler.set_epoch(epoch)
        ddp.train()
        t0, tw, seen, imgs, skipped, run_loss, run_aux = time.time(), 0.0, 0, 0, 0, [], []
        it = iter(dl)
        for b in range(steps_per_epoch):
            tw0 = time.time()
            batch = next(it)
            tw += time.time() - tw0
            xs, ys, sizes, ntop, aux_lab = [], [], [], [], []
            for x, y, i, idx in batch:
                xg = prepare(x, dev, random)
                model.eval()
                z = score_steps(model, xg, args.chunk)  # no-grad pass over the whole bag
                top, aux = select(train[i], idx, z.cpu().numpy(), args, random)
                steps = top + [p for p, _ in aux]
                xs.append(xg[steps])
                sizes.append(len(steps)); ntop.append(len(top)); ys.append(y)
                aux_lab += [lab for _, lab in aux]
                imgs += xg.shape[0] * xg.shape[1]
            ddp.train()
            with torch.autocast("cuda", torch.bfloat16):
                zs = ddp(torch.cat(xs))
            ep_loss, aux_loss = mil_loss(zs, sizes, ntop, ys, aux_lab, args.smooth)
            loss = ep_loss if aux_loss is None else ep_loss + args.aux_weight * aux_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            ok = torch.isfinite(loss) & torch.isfinite(gn)
            dist.all_reduce(ok_t := ok.float(), op=dist.ReduceOp.MIN)
            if ok_t.item() < 1:
                skipped += 1
                opt.zero_grad(set_to_none=True)
                if skipped > 20:
                    raise RuntimeError("more than 20 non-finite steps in one epoch")
            else:
                opt.step()
                with torch.no_grad():
                    d = min(args.ema, (1 + step) / (10 + step))
                    for pe, p in zip(ema.parameters(), model.parameters()):
                        pe.lerp_(p.detach(), 1 - d)
                run_loss.append(ep_loss.item())
                if aux_loss is not None:
                    run_aux.append(aux_loss.item())
            sched.step()
            step += 1
            seen += len(batch)
            if rank == 0 and (b % 20 == 0 or b == steps_per_epoch - 1):
                dt = time.time() - t0
                log(f"epoch {epoch} step {b}/{steps_per_epoch} (global {step}) loss {np.mean(run_loss[-20:]) if run_loss else float('nan'):.4f} "
                    f"aux {np.mean(run_aux[-20:]) if run_aux else float('nan'):.4f} gnorm {gn.item():.3f} lr {sched.get_last_lr()[0]:.2e} | "
                    f"{seen * world / dt:.1f} episodes/s, {imgs * world / dt:.0f} img/s, data wait {tw / dt:.0%}, skipped {skipped}")
            if args.max_steps and step >= args.max_steps:
                break
        recs = evaluate(ema, evals, args, dev, rank, world)
        if rank == 0:
            m = report(recs)
            log(f"epoch {epoch} eval (EMA): " + json.dumps({s: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m[s].items()} for s in m if "/" not in s}))
            with open(f"{args.out}/metrics_epoch{epoch:02d}.json", "w") as f:
                json.dump(m, f, indent=1)
            tmp = f"/tmp/epoch{epoch:02d}.pt"  # torch.save straight to weka can hang: write locally, copy once
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": epoch, "step": step, "args": vars(args)}, tmp)
            shutil.copyfile(tmp, f"{args.out}/epoch{epoch:02d}.pt")
            os.remove(tmp)
            for old in sorted(glob.glob(f"{args.out}/epoch*.pt"))[:-2]:
                os.remove(old)
        dist.barrier()
        if args.max_steps and step >= args.max_steps:
            break

    recs = evaluate(ema, evals, args, dev, rank, world, keep_steps=True)
    if rank == 0:
        m = report(recs)
        json.dump(m, open(f"{args.out}/final_metrics.json", "w"), indent=1)
        with open(f"{args.out}/final_scores.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in recs)
        torch.save({"ema": ema.state_dict(), "args": vars(args)}, "/tmp/final_ema.pt")
        shutil.copyfile("/tmp/final_ema.pt", f"{args.out}/final_ema.pt")
        if os.path.isdir("/results"):
            for f in ("config.json", "final_metrics.json", "final_scores.jsonl"):
                shutil.copyfile(f"{args.out}/{f}", f"/results/{f}")
        log("final (EMA): " + json.dumps({s: m[s] for s in m if "/" not in s}))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
