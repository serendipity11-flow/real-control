#!/usr/bin/env python3
"""Export the training windows and the baseline's predictions for the NormFlowSDE comparison.

Runs in the PyTorch environment (.venv-overhead).  Uses exactly the runs the saved model.pt was
trained on and the same held-out runs (every fifth), so both models see the same data:

  nfsde_export.py            writes nfsde/windows.npz

The file holds the training and validation windows (start speed and steering, effective commands,
target poses in the start frame), the fitted single-track parameters, and the baseline's
validation predictions with and without its network.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from model import DT, CarModel, load_run, windows
from train import fit, split_runs

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=str(HERE / "model.pt"))
    parser.add_argument("--data", default=str(HERE / "data"))
    parser.add_argument("--out", default=str(HERE / "nfsde" / "windows.npz"))
    parser.add_argument("--horizon", type=int, default=15)
    args = parser.parse_args()
    model = CarModel.load(args.model)
    files = model.meta["files"]
    runs = [r for r in (load_run(Path(args.data) / name) for name in files) if r is not None]
    data = windows(runs, args.horizon, model.delay)
    train, val = split_runs(data)
    zero = torch.zeros(len(val["v0"]), 3)
    with torch.no_grad():
        full, _, _ = model.rollout(zero, val["v0"], val["d0"], val["cmd"])
    # The single-track model alone, fitted on the same training windows (stage one of train.py).
    torch.manual_seed(0)
    nominal = CarModel(wheelbase=model.wheelbase, hidden=model.net[0].out_features, delay=model.delay)
    nominal.use_residual = False
    fit(nominal, nominal.nominal_parameters(), train, val, steps=400, lr=0.03)
    with torch.no_grad():
        alone, _, _ = nominal.rollout(zero, val["v0"], val["d0"], val["cmd"])
    names = ("p_b0", "p_b1", "log_tau_v", "log_tau_s", "k_s", "d0", "p_a")
    raw = {name: float(getattr(nominal, name).detach()) for name in names}
    # The saved model's own single-track parameters and network, to use it as a fixed drift.
    tuned = np.array([float(getattr(model, name).detach()) for name in names])
    net = {f"net_{i}_{kind}": getattr(model.net[i], kind).detach().numpy() for i in (0, 2, 4) for kind in ("weight", "bias")}
    out = Path(args.out)
    out.parent.mkdir(exist_ok=True)
    arrays = {}
    for tag, part in (("train", train), ("val", val)):
        for key in ("v0", "d0", "cmd", "target"):
            arrays[f"{tag}_{key}"] = part[key].numpy()
        arrays[f"{tag}_group"] = part["group"]
    np.savez(out, **arrays, baseline_network=full.numpy(), baseline_nominal=alone.numpy(),
             nominal_names=np.array(list(raw)), nominal_values=np.array(list(raw.values())),
             baseline_nominal_values=tuned, baseline_out_scale=model.out_scale.numpy(), **net,
             wheelbase=model.wheelbase, delay=model.delay, dt=DT)
    print(f"{len(runs)} runs, {len(train['v0'])} training / {len(val['v0'])} validation windows of {args.horizon} steps -> {out}")
    print("single-track alone:", nominal.describe())


if __name__ == "__main__":
    main()
