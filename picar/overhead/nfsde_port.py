#!/usr/bin/env python3
"""Export a trained NormFlowSDE car model (single-track drift, flow noise) for the controller.

Runs in the JAX environment (.venv-nfsde):

  nfsde_port.py --seed 1         nfsde/flowcar-single_track-seed1.eqx -> flowcar.npz

The controller runs in PyTorch, so the trained weights are written as plain arrays, together
with reference inputs and outputs computed here in JAX.  model.FlowCarModel loads the file and
must reproduce the reference outputs (tests/test_overhead_pc.py checks that), so the model the
car drives with is the one that was trained and evaluated.
"""
import argparse
from pathlib import Path

import numpy as np

import nfsde_model

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=r"C:\Users\zhangyi\Documents\NormFlowSDE")
    parser.add_argument("--windows", default=str(HERE / "nfsde" / "windows.npz"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--out", default=str(HERE / "flowcar.npz"))
    args = parser.parse_args()
    lib = nfsde_model.build(Path(args.repo))
    eqx, jax, jnp, jr = lib["eqx"], lib["jax"], lib["jnp"], lib["jr"]
    blob = np.load(args.windows)
    skeleton = lib["FlowCar"](blob["nominal_values"], float(blob["wheelbase"]), jr.PRNGKey(0), args.hidden, args.layers,
                              "single_track")
    source = HERE / "nfsde" / f"flowcar-single_track-seed{args.seed}.eqx"
    model = eqx.tree_deserialise_leaves(str(source), skeleton)
    arrays = dict(nominal=np.asarray(model.nominal), wheelbase=model.wheelbase, delay=int(blob["delay"]), dt=nfsde_model.DT,
                  log_noise=np.asarray(model.log_noise), out_scale=np.asarray(nfsde_model.OUT_SCALE),
                  alpha=model.noise.alpha, layers=len(model.noise.layers), source=str(source.name))
    for i, layer in enumerate(model.noise.layers):
        arrays[f"layer{i}_flip"] = bool(layer.flip)
        arrays[f"layer{i}_time"] = np.asarray(layer.time_emb(jnp.zeros(())))     # the model is time-invariant
        for j, linear in enumerate(layer.net.layers):
            arrays[f"layer{i}_w{j}"] = np.asarray(linear.weight)
            arrays[f"layer{i}_b{j}"] = np.asarray(linear.bias)
    # Reference: residuals for random inputs, and one sampled rollout with its noise.
    rng = np.random.default_rng(0)
    n = 64
    v, d = rng.uniform(0, 0.3, n), rng.uniform(-25, 25, n)
    motor, steer = rng.uniform(0, 12, n), rng.uniform(-25, 25, n)
    eps = rng.normal(size=(n, 3))
    f = jnp.float32
    residual = jax.vmap(model.residual)(jnp.asarray(v, f), jnp.asarray(d, f), jnp.asarray(motor, f), jnp.asarray(steer, f), jnp.asarray(eps, f))
    cmds = np.stack([rng.uniform(8, 12, 15), rng.uniform(-25, 25, 15)], axis=1)
    noise = rng.normal(size=(15, 3))

    def body(carry, item):
        pose, speed, angle = carry
        pose, speed, angle = model.step(pose, speed, angle, item[0], item[1])
        return (pose, speed, angle), pose
    _, path = jax.lax.scan(body, (jnp.zeros(3), jnp.asarray(0.1, f), jnp.asarray(3.0, f)), (jnp.asarray(cmds, f), jnp.asarray(noise, f)))
    np.savez(args.out, **arrays, ref_inputs=np.stack([v, d, motor, steer], axis=1), ref_eps=eps, ref_residual=np.asarray(residual),
             ref_cmds=cmds, ref_noise=noise, ref_path=np.asarray(path))
    print(f"wrote {args.out} from {source.name}")


if __name__ == "__main__":
    main()
