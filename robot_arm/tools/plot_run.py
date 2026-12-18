"""Quick-look plot of one recording (run with the bayesinf_local venv, which has matplotlib).

    C:\\Users\\zhangyi\\Projects\\bayesinf_local\\.venv\\Scripts\\python.exe tools\\plot_run.py data\\<run>
Writes <run>/overview.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

run = Path(sys.argv[1])
df = pd.read_csv(run / "joints.csv")
names = ["joint1", "joint2", "joint3", "joint4", "gripper"]
fig, ax = plt.subplots(4, len(names), figsize=(4 * len(names), 10), sharex=True)
t = df["t"] - df["t"].iloc[0]
for c, n in enumerate(names):
    ax[0, c].plot(t, df[f"{n}_q"], label="q")
    if df[f"{n}_q_cmd"].notna().any():
        ax[0, c].plot(t, df[f"{n}_q_cmd"], "--", label="q_cmd")
    ax[0, c].set_title(n)
    ax[1, c].plot(t, df[f"{n}_dq"])
    ax[2, c].plot(t, df[f"{n}_current"])
    ax[3, c].plot(t, df[f"{n}_pwm"])
ax[0, 0].legend()
for r, lab in enumerate(["q [rad]", "dq [rad/s]", "current [A]", "PWM duty"]):
    ax[r, 0].set_ylabel(lab)
for a in ax[-1]:
    a.set_xlabel("t [s]")
fig.tight_layout()
fig.savefig(run / "overview.png", dpi=110)
dt = df["t"].diff().dropna()
print(f"{len(df)} samples, dt mean {dt.mean()*1e3:.1f} ms, max {dt.max()*1e3:.1f} ms -> {run / 'overview.png'}")
