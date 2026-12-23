"""Train chordrizzle from scratch.

Usage: python train.py --data DIR --out DIR [--heat-log thermal.csv] [--epochs 20]
       python train.py --data DIR --out DIR --overfit 32     (sanity check: learn a few phrases by heart)

With --heat-log, training saves and stops when the machine is hot or the log goes quiet
(exit code 75); start again with --resume.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chordrizzle.examples import KINDS, Phrases, fixed, kinds, read  # noqa: E402
from chordrizzle.heat import HeatGuard  # noqa: E402
from chordrizzle.net import Chordrizzle, Config  # noqa: E402

HOT = 75


def losses(model, x, y):
    with torch.autocast(x.device.type, torch.bfloat16, enabled=x.device.type == "cuda"):
        logits = model(x)
    return F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none").view_as(y)


@torch.no_grad()
def evaluate(model, phrases, questions, width, device, table, batch=128):
    """Mean loss per token on the bars to write: per task, and per kind of token."""
    model.eval()
    result = {}
    total, number = torch.zeros(len(KINDS), device=device), torch.zeros(len(KINDS), device=device)
    for name, picks in questions.items():
        s = n = 0.0
        for i in range(0, len(picks), batch):
            x, y, wanted = phrases.batch(picks[i : i + batch], width, device)
            loss = losses(model, x, y)
            keep = wanted & (y != -100)
            s, n = s + loss[keep].sum(), n + keep.sum()
            group = table[y[keep]]
            total.index_add_(0, group, loss[keep])
            number.index_add_(0, group, torch.ones_like(loss[keep]))
        result[name] = (s / n).item()
    model.train()
    result["kinds"] = {k: round(v, 4) for k, v in zip(KINDS, (total / number.clamp(min=1)).tolist())}
    result["all"] = 0.4 * result["whole"] + 0.4 * result["fill"] + 0.2 * result["continue"]
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--heat-log")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=150)
    ap.add_argument("--decay", type=float, default=0.1)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overfit", type=int, default=0, metavar="N")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out.mkdir(parents=True, exist_ok=True)
    guard = HeatGuard(a.heat_log) if a.heat_log else None
    if guard and (reason := guard.check(force=True) or (None if guard.read() else "the heat log cannot be read")):
        print("not started:", reason)
        return HOT
    train, val = Phrases(read(a.data / "train.jsonl")), Phrases(read(a.data / "val.jsonl"))
    if a.overfit:
        train = Phrases(train.rows[: a.overfit])
        a.dropout, a.decay = 0.0, 0.0
    questions = fixed(val)
    # 16 more than the longest phrase: the other tasks add up to three marks.
    longest = max(sum(map(len, bars)) for p in (train, val) for bars in p.bars) + 13
    width = -(-(longest + 3) // 16) * 16
    cfg = Config(dropout=a.dropout)
    model = Chordrizzle(cfg).to(device)
    size = sum(p.numel() for p in model.parameters())
    big = [p for p in model.parameters() if p.dim() == 2]
    small = [p for p in model.parameters() if p.dim() != 2]
    opt = torch.optim.AdamW([{"params": big, "weight_decay": a.decay}, {"params": small, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=device.type == "cuda")
    per_epoch = max(1, len(train) // a.batch) if not a.overfit else 1
    steps = a.epochs * per_epoch
    table = kinds(device)
    state = {"step": 0, "best": math.inf, "seconds": 0.0, "tokens": 0}
    log = (a.out / "log.jsonl").open("a" if a.resume else "w")

    def note(**row):
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)

    def save(name, **more):
        torch.save({"config": cfg.as_dict(), "model": model.state_dict(), "state": dict(state), **more}, a.out / f"{name}.part")
        (a.out / f"{name}.part").replace(a.out / f"{name}.pt")

    if a.resume:
        saved = torch.load(a.out / "last.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        state = saved["state"]
    note(parameters=size, phrases=len(train), width=width, longest=longest, steps=steps, per_epoch=per_epoch,
         log_of_vocabulary=round(math.log(cfg.vocab), 3), settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k not in ("data", "out", "heat_log")})
    if state["step"] == 0 and not a.overfit:
        note(step=0, val=evaluate(model, val, questions, width, device, table))
    began, before = time.monotonic(), state["seconds"]
    recent, stop = [], None
    step = state["step"]
    while step < steps:
        epoch, inside = divmod(step, per_epoch)
        if inside == 0 or step == state["step"]:
            rng = random.Random(f"{a.seed}-{epoch}")  # an epoch is the same whether or not it was interrupted
            order = list(range(len(train)))
            rng.shuffle(order)
            examples = [train.example(i, rng) for i in order]
        for g in opt.param_groups:
            at = step / max(1, steps - 1)
            g["lr"] = a.lr * min(1, (step + 1) / a.warmup) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * at)))
        x, y, _ = train.batch(examples[inside * a.batch : (inside + 1) * a.batch], width, device)
        loss = losses(model, x, y).sum() / (y != -100).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        recent.append(loss.detach())
        state["tokens"] += int((x != 0).sum())
        step += 1
        if step == 1 or step % 100 == 0 or step == steps:
            value = torch.stack(recent).mean().item()
            recent = []
            note(step=step, train=round(value, 4), norm=round(norm.item(), 3), lr=round(opt.param_groups[0]["lr"], 6), s=round(before + time.monotonic() - began, 1))
            if not math.isfinite(value):
                raise SystemExit("the loss is not finite")
        stop = guard.check() if guard else None
        if not a.overfit and (step % per_epoch == 0 or step == steps) and not stop:
            v = evaluate(model, val, questions, width, device, table)
            state.update(step=step, seconds=before + time.monotonic() - began)
            better = v["all"] < state["best"]
            state["best"] = min(v["all"], state["best"])
            note(step=step, epoch=step // per_epoch, val=v, best=better)
            if better:
                save("best", val=v)
        if stop or step % (5 * per_epoch) == 0 or step == steps:
            state.update(step=step, seconds=before + time.monotonic() - began)
            save("last", optimizer=opt.state_dict())
        if stop:
            break
    note(finished=not stop, stopped=stop, step=step, seconds=round(before + time.monotonic() - began, 1), tokens=state["tokens"],
         highest=guard.top if guard else None, gpu_memory_mib=torch.cuda.max_memory_allocated() // 2**20 if device.type == "cuda" else None)
    return HOT if stop else 0


if __name__ == "__main__":
    sys.exit(main())
