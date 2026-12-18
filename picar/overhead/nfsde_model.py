#!/usr/bin/env python3
"""NormFlowSDE car model: the single-track model plus a stochastic residual, and its comparison
with the deterministic baseline on the same held-out runs.

Runs in the JAX environment (.venv-nfsde); needs the NormFlowSDE repository on the path
(--repo, default C:/Users/zhangyi/Documents/NormFlowSDE) and nfsde/windows.npz from nfsde_export.py.

  nfsde_model.py                 train three seeds, print the comparison, write nfsde/results.json

Model.  Same state and single-track step as model.py.  Where the baseline adds a deterministic
network output (dv, dw, dvy) to speed, yaw rate and sideways velocity, this model adds

    r = scale * f(v, d, motor, steer)  +  noise * (G(eps; v, d, steer, motor) - G(0; ...)),   eps ~ N(0, I)

with f the NormFlowSDE drift network (SDEDriftNet) and G its conditional RealNVP noise transform
(RealNVPDiffusionNet), both taken unchanged from the repository.  The noise is drawn afresh every
0.1 s step, so one rollout is one sample of where the car may go.

Training.  Each window is rolled out with several particles and scored with the energy score on
the poses at every step (position in units of 1 cm, heading in units of 2 degrees: the baseline's
weighting).  The energy score is proper: it is minimised by the true predictive distribution, so
it rewards a spread that matches the real scatter, not just a good mean.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DT, STEER_SCALE, MOTOR_SCALE, SPEED_SCALE = 0.1, 25.0, 12.0, 0.2
OUT_SCALE = (0.05, 0.5, 0.05)           # as the baseline: m/s, rad/s, m/s
SIGMA = (0.01, 0.01, math.radians(2.0))  # scoring units: x, y, heading


def build(repo):
    sys.path.insert(0, str(repo))
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import jax.random as jr
    import optax
    from bayesinf.applications.optimal_control.scoring import energy_score
    from bayesinf.applications.state_estimation.flow_sde import RealNVPDiffusionNet, SDEDriftNet

    class FlowCar(eqx.Module):
        nominal: jax.Array                  # p_b0, p_b1, log_tau_v, log_tau_s, k_s, d0, p_a (as model.py)
        drift: SDEDriftNet
        noise: RealNVPDiffusionNet
        log_noise: jax.Array                # log of the noise scale per residual component
        fixed: tuple                        # weights of the baseline's network, for drift="baseline"
        wheelbase: float = eqx.field(static=True)
        drift_kind: str = eqx.field(static=True)

        def __init__(self, nominal, wheelbase, key, hidden=32, layers=2, drift_kind="joint", fixed=()):
            """drift_kind: what gives the mean motion.
              joint         single-track + a drift network, all trained together with the noise
              single_track  the fitted single-track model, kept fixed; only the noise is trained
              baseline      the deterministic baseline (single-track + its network), kept fixed;
                            only the noise is trained"""
            self.drift_kind = drift_kind
            self.fixed = tuple(jnp.asarray(a, dtype=jnp.float32) for a in fixed)
            k1, k2 = jr.split(key)
            self.nominal = jnp.asarray(nominal, dtype=jnp.float32)
            drift = SDEDriftNet(2, 2, hidden, 2, 16, k1, output_dim=3, use_time=False)
            # start from the single-track model: the last layer of the drift network outputs zero
            last = drift.net.layers[-1]
            drift = eqx.tree_at(lambda d: (d.net.layers[-1].weight, d.net.layers[-1].bias), drift,
                                (jnp.zeros_like(last.weight), jnp.zeros_like(last.bias)))
            self.drift = drift
            self.noise = RealNVPDiffusionNet(3, 1, hidden, layers, 16, k2, alpha=1.5, use_time=False)
            self.log_noise = jnp.log(jnp.asarray([0.1, 0.1, 0.1]))
            self.wheelbase = float(wheelbase)

        def residual(self, v, d, motor, steer, eps):
            zero = jnp.zeros(())
            z = jnp.stack([v / SPEED_SCALE, d / STEER_SCALE])
            c = jnp.stack([motor / MOTOR_SCALE, steer / STEER_SCALE])
            if self.drift_kind == "joint":
                mean = self.drift(z, c, zero)
            elif self.drift_kind == "baseline":         # model.py's network: tanh MLP on (v, d, motor, steer)
                w0, b0, w1, b1, w2, b2 = self.fixed
                h = jnp.tanh(w0 @ jnp.concatenate([z, c]) + b0)
                mean = w2 @ jnp.tanh(w1 @ h + b1) + b2
            else:
                mean = jnp.zeros(3)
            state, ctx = jnp.stack([z[0], z[1], c[1]]), c[:1]
            spread = self.noise.apply(eps, state, ctx, zero) - self.noise.apply(jnp.zeros(3), state, ctx, zero)
            return jnp.asarray(OUT_SCALE) * (mean + jnp.exp(self.log_noise) * spread)

        def step(self, pose, v, d, cmd, eps):
            p_b0, p_b1, log_tau_v, log_tau_s, k_s, d0, p_a = self.nominal
            motor, steer = cmd[0], cmd[1]
            d_new = d + (1 - jnp.exp(-DT / jnp.exp(log_tau_s))) * (steer - d)
            v_ss = jnp.where(motor > 0.5, 0.1 * p_b0 + 0.01 * p_b1 * motor, 0.0)
            v_new = v + (1 - jnp.exp(-DT / jnp.exp(log_tau_v))) * (v_ss - v)
            r = self.residual(v, d, motor, steer, eps)
            v_new = jnp.maximum(v_new + r[0], 0.0)
            gate = jnp.tanh(v_new / 0.03)
            w = v_new * jnp.tan(jnp.deg2rad(k_s * (d_new + d0))) / self.wheelbase + gate * r[1]
            vy = 0.1 * p_a * w + gate * r[2]
            mid = pose[2] + 0.5 * w * DT
            x = pose[0] + (v_new * jnp.cos(mid) - vy * jnp.sin(mid)) * DT
            y = pose[1] + (v_new * jnp.sin(mid) + vy * jnp.cos(mid)) * DT
            return jnp.stack([x, y, pose[2] + w * DT]), v_new, d_new

        def rollout(self, v0, d0, cmds, key, particles, temperature=1.0):
            """Poses (particles, steps, 3) in the start frame."""
            def one(k):
                def body(carry, item):
                    pose, v, d = carry
                    cmd, eps = item
                    pose, v, d = self.step(pose, v, d, cmd, eps * temperature)
                    return (pose, v, d), pose
                eps = jr.normal(k, (cmds.shape[0], 3))
                _, path = jax.lax.scan(body, (jnp.zeros(3), v0, d0), (cmds, eps))
                return path
            return jax.vmap(one)(jr.split(key, particles))

    weights = 1.0 / jnp.asarray(SIGMA) ** 2

    def loss(model, data, key, particles):
        def window(v0, d0, cmds, target, k):
            paths = model.rollout(v0, d0, cmds, k, particles)
            return jnp.mean(energy_score(paths, target, weights=weights))
        keys = jr.split(key, data["v0"].shape[0])
        return jnp.mean(jax.vmap(window)(data["v0"], data["d0"], data["cmd"], data["target"], keys))

    return dict(eqx=eqx, jax=jax, jnp=jnp, jr=jr, optax=optax, FlowCar=FlowCar, loss=loss)


def train(lib, data, val, nominal, wheelbase, seed, steps=1500, particles=8, hidden=32, layers=2,
          drift_kind="joint", fixed=()):
    eqx, jax, jnp, jr, optax = (lib[k] for k in ("eqx", "jax", "jnp", "jr", "optax"))
    model = lib["FlowCar"](nominal, wheelbase, jr.PRNGKey(seed), hidden, layers, drift_kind, fixed)
    schedule = optax.cosine_decay_schedule(3e-3, steps, alpha=0.05)
    opt = optax.chain(optax.clip_by_global_norm(10.0), optax.adamw(schedule, weight_decay=1e-4))
    # What is trained: everything for "joint"; with a fixed drift only the noise transform and its scale.
    spec = jax.tree_util.tree_map(lambda leaf: eqx.is_inexact_array(leaf) and drift_kind == "joint", model)
    spec = eqx.tree_at(lambda m: m.fixed, spec, tuple(False for _ in model.fixed))
    spec = eqx.tree_at(lambda m: (m.noise, m.log_noise), spec,
                       (jax.tree_util.tree_map(eqx.is_inexact_array, model.noise), True))
    state = opt.init(eqx.filter(model, spec))

    @eqx.filter_jit
    def update(model, state, key):
        diff, static = eqx.partition(model, spec)
        value, grads = jax.value_and_grad(lambda d: lib["loss"](eqx.combine(d, static), data, key, particles))(diff)
        updates, state = opt.update(grads, state, diff)
        return eqx.combine(eqx.apply_updates(diff, updates), static), state, value

    score = eqx.filter_jit(lambda m, k: lib["loss"](m, val, k, 64))
    key = jr.PRNGKey(1000 + seed)
    best = (float("inf"), model, 0)
    for step in range(steps):
        key, sub = jr.split(key)
        model, state, value = update(model, state, sub)
        if step % 25 == 0 or step == steps - 1:
            v = float(score(model, jr.PRNGKey(7)))       # fixed noise: comparable between checks
            if math.isfinite(v) and v < best[0]:
                best = (v, model, step)
    return best


def evaluate(lib, model, val, particles=512, temperature=1.0):
    jax, jnp, jr = lib["jax"], lib["jnp"], lib["jr"]
    roll = jax.jit(jax.vmap(lambda v0, d0, cmds, k: model.rollout(v0, d0, cmds, k, particles, temperature)))
    keys = jr.split(jr.PRNGKey(99), val["v0"].shape[0])
    paths = np.asarray(roll(val["v0"], val["d0"], val["cmd"], keys))      # (N, P, T, 3)
    return paths


def summarise(paths, target):
    """Errors of the mean prediction, and how well the predicted spread matches the real scatter."""
    mean = paths.mean(axis=1)
    out = {}
    for seconds in (0.5, 1.0, 1.5):
        i = round(seconds / DT) - 1
        pos = np.linalg.norm(mean[:, i, :2] - target[:, i, :2], axis=1)
        head = mean[:, i, 2] - target[:, i, 2]
        row = dict(position_cm=float(np.sqrt((pos ** 2).mean()) * 100), heading_deg=float(np.degrees(np.sqrt((head ** 2).mean()))))
        # spread: predicted standard deviation against the error of the mean (1 = well matched)
        sd_pos = np.sqrt(paths[:, :, i, :2].var(axis=1).sum(axis=1).mean())
        sd_head = np.sqrt(paths[:, :, i, 2].var(axis=1).mean())
        row.update(spread_position_cm=float(sd_pos * 100), spread_heading_deg=float(np.degrees(sd_head)))
        # coverage of the central 50 % and 90 % intervals, per coordinate, pooled
        for level in (0.5, 0.9):
            lo, hi = np.quantile(paths[:, :, i, :], [(1 - level) / 2, (1 + level) / 2], axis=1)
            inside = (target[:, i, :] >= lo) & (target[:, i, :] <= hi)
            row[f"coverage_{int(level * 100)}"] = float(inside.mean())
            row[f"coverage_{int(level * 100)}_xyh"] = [float(v) for v in inside.mean(axis=0)]
        out[str(seconds)] = row
    return out


def deterministic(pred, target):
    out = {}
    for seconds in (0.5, 1.0, 1.5):
        i = round(seconds / DT) - 1
        pos = np.linalg.norm(pred[:, i, :2] - target[:, i, :2], axis=1)
        head = pred[:, i, 2] - target[:, i, 2]
        out[str(seconds)] = dict(position_cm=float(np.sqrt((pos ** 2).mean()) * 100),
                                 heading_deg=float(np.degrees(np.sqrt((head ** 2).mean()))))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default=r"C:\Users\zhangyi\Documents\NormFlowSDE")
    parser.add_argument("--windows", default=str(HERE / "nfsde" / "windows.npz"))
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--drift", choices=("joint", "single_track", "baseline"), default="joint",
                        help="joint: train a drift network with the noise; single_track / baseline: keep that "
                             "model fixed as the drift and train only the noise")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    args.out = args.out or str(HERE / "nfsde" / f"results-{args.drift}.json")
    lib = build(Path(args.repo))
    jnp = lib["jnp"]
    blob = np.load(args.windows)
    data = {k: jnp.asarray(blob[f"train_{k}"], dtype=jnp.float32) for k in ("v0", "d0", "cmd", "target")}
    val = {k: jnp.asarray(blob[f"val_{k}"], dtype=jnp.float32) for k in ("v0", "d0", "cmd", "target")}
    target = np.asarray(val["target"])
    results = dict(windows=dict(train=int(data["v0"].shape[0]), validation=int(val["v0"].shape[0])),
                   baseline_single_track=deterministic(blob["baseline_nominal"], target),
                   baseline_with_network=deterministic(blob["baseline_network"], target), normflowsde=[])
    for seed in range(args.seeds):
        base = args.drift == "baseline"
        fixed = [blob[f"net_{i}_{kind}"] for i in (0, 2, 4) for kind in ("weight", "bias")] if base else ()
        score, model, step = train(lib, data, val, blob["baseline_nominal_values" if base else "nominal_values"],
                                   float(blob["wheelbase"]), seed, steps=args.steps, hidden=args.hidden,
                                   layers=args.layers, drift_kind=args.drift, fixed=fixed)
        paths = evaluate(lib, model, val)
        row = dict(seed=seed, validation_energy_score=score, best_step=step, **summarise(paths, target))
        results["normflowsde"].append(row)
        lib["eqx"].tree_serialise_leaves(str(Path(args.out).with_name(f"flowcar-{args.drift}-seed{seed}.eqx")), model)
        print(f"seed {seed}: validation energy score {score:.3f} at step {step}", flush=True)
    Path(args.out).write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")

    def line(name, r):
        return f"  {name:28s} " + "   ".join(f"{s}s: {r[s]['position_cm']:5.2f} cm {r[s]['heading_deg']:5.2f} deg" for s in ("0.5", "1.0", "1.5"))
    print("\nheld-out error of the (mean) prediction, RMS position and heading:")
    print(line("single-track alone", results["baseline_single_track"]))
    print(line("single-track + network", results["baseline_with_network"]))
    for row in results["normflowsde"]:
        print(line(f"NormFlowSDE ({args.drift}), seed {row['seed']}", row))
    print("\nNormFlowSDE: predicted spread against the error of its mean, and interval coverage (x, y, heading pooled):")
    for row in results["normflowsde"]:
        for s in ("0.5", "1.0", "1.5"):
            r = row[s]
            print(f"  seed {row['seed']} {s}s: spread {r['spread_position_cm']:.2f} cm / error {r['position_cm']:.2f} cm,  "
                  f"{r['spread_heading_deg']:.2f} deg / {r['heading_deg']:.2f} deg;  50% interval holds {100 * r['coverage_50']:.0f}%, 90% holds {100 * r['coverage_90']:.0f}%")


if __name__ == "__main__":
    main()
