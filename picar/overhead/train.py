#!/usr/bin/env python3
"""Fit the car model to logged runs: nominal parameters first, then the network residual.

  train.py                      uses overhead/data/*.csv, writes overhead/model.pt
  train.py --data data --out model.pt --horizon 15

The last fifth of every run is held out (or, with --holdout runs, every fifth
run whole).  The residual is kept only if it predicts the held-out data better
than the fitted nominal model alone.
"""
import argparse
import copy
import math
from pathlib import Path

import numpy as np
import torch

from model import DT, CarModel, load_run, loss_fn, rollout_error, windows

HERE = Path(__file__).resolve().parent


def split(data, horizon, fraction=0.2):
    group = data["group"]
    train = np.zeros(len(group), dtype=bool)
    val = np.zeros(len(group), dtype=bool)
    for g in np.unique(group[:, 0]):
        rows = np.nonzero(group[:, 0] == g)[0]
        k = group[rows, 1]
        cut = k.min() + (1 - fraction) * (k.max() - k.min())
        val[rows[k >= cut]] = True
        train[rows[k < cut - horizon]] = True       # no window straddles the boundary
    pick = lambda mask: {key: (value[mask] if key != "group" else value[mask]) for key, value in data.items()}
    return pick(train), pick(val)


def split_runs(data, every=5):
    """Hold out whole runs (every fifth one): for many short runs, where a held-out tail
    plus the gap that keeps windows from straddling it would leave almost nothing to train on."""
    val = data["group"][:, 0] % every == every - 1
    pick = lambda mask: {key: value[mask] for key, value in data.items()}
    return pick(~val), pick(val)


def fit(model, parameters, train, val, steps, lr, weight_decay=0.0, batch=4096, seed=0):
    optimiser = torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    gen = torch.Generator().manual_seed(seed)
    n = len(train["v0"])
    best = (float("inf"), None)
    for step in range(steps):
        part = train
        if n > batch:
            idx = torch.randperm(n, generator=gen)[:batch]
            part = {key: value[idx] for key, value in train.items() if key != "group"}
        optimiser.zero_grad()
        loss = loss_fn(model, part)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimiser.step()
        schedule.step()
        if step % 20 == 0 or step == steps - 1:
            with torch.no_grad():
                score = loss_fn(model, val).item()
            if math.isfinite(score) and score < best[0]:
                best = (score, copy.deepcopy(model.state_dict()))
    if best[1] is not None:
        model.load_state_dict(best[1])
    return best[0]


def report(model, data, label):
    with torch.no_grad():
        pos, heading = rollout_error(model, data)
    out = []
    for seconds in (0.5, 1.0, 1.5):
        i = min(round(seconds / DT), pos.shape[1]) - 1
        out.append((seconds, pos[:, i].pow(2).mean().sqrt().item() * 100,
                    math.degrees(heading[:, i].pow(2).mean().sqrt().item())))
    print(f"  {label:22s} " + "   ".join(f"{s:.1f}s: {p:5.2f} cm {h:5.2f} deg" for s, p, h in out))
    return out


def train(paths, horizon=15, wheelbase=0.10, hidden=32, seed=0, quiet=False,
          delays=(0, 1, 2, 3), nominal_steps=400, residual_steps=800, holdout="tail"):
    torch.manual_seed(seed)
    runs = [r for r in (load_run(p) for p in paths) if r is not None]
    if not runs:
        raise SystemExit("no usable run logs")
    best = None
    for delay in delays:
        data = windows(runs, horizon, delay)
        tr, va = split_runs(data) if holdout == "runs" else split(data, horizon)
        if len(tr["v0"]) < 50 or len(va["v0"]) < 10:
            raise SystemExit(f"too little data: {len(tr['v0'])} training windows; collect more runs")
        model = CarModel(wheelbase=wheelbase, hidden=hidden, delay=delay)
        model.use_residual = False
        score = fit(model, model.nominal_parameters(), tr, va, steps=nominal_steps, lr=0.03)
        if not quiet:
            print(f"nominal fit, delay {delay} steps: validation loss {score:.2f}")
        if best is None or score < best[0]:
            best = (score, model, tr, va)
    nominal_score, nominal, tr, va = best
    minutes = sum(len(r["pose"]) for r in runs) * DT / 60
    print(f"\n{len(runs)} runs, {minutes:.1f} min, {len(tr['v0'])} training / {len(va['v0'])} validation windows")
    print("nominal model: " + nominal.describe())
    model = copy.deepcopy(nominal)
    model.use_residual = True
    groups = [dict(params=model.net.parameters(), lr=3e-3, weight_decay=1e-4),
              dict(params=model.nominal_parameters(), lr=1e-3)]
    residual_score = fit(model, groups, tr, va, steps=residual_steps, lr=3e-3)
    print("\nheld-out prediction error (RMS position of the cap, RMS heading):")
    report(nominal, va, "nominal only")
    report(model, va, "nominal + network")
    if residual_score < nominal_score:
        print(f"\nnetwork residual kept: validation loss {nominal_score:.2f} -> {residual_score:.2f}")
        return model, dict(nominal_loss=nominal_score, residual_loss=residual_score, minutes=minutes)
    print(f"\nnetwork residual did NOT help ({nominal_score:.2f} -> {residual_score:.2f}); saving the nominal model")
    return nominal, dict(nominal_loss=nominal_score, residual_loss=residual_score, minutes=minutes)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(HERE / "data"))
    parser.add_argument("--out", default=str(HERE / "model.pt"))
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--wheelbase", type=float, default=0.10)
    parser.add_argument("--holdout", choices=("tail", "runs"), default="tail",
                        help="tail: last fifth of every run; runs: every fifth run whole (for many short runs)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    paths = sorted(Path(args.data).glob("*.csv"))
    model, meta = train(paths, horizon=args.horizon, wheelbase=args.wheelbase, holdout=args.holdout, seed=args.seed)
    model.save(args.out, files=[p.name for p in paths], **meta)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
