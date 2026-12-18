# Third-party notices

This repository contains or uses the third-party work listed below. Each keeps its own license.
The MIT License (code) and CC BY 4.0 (documents and data) of this repository cover only the
author's own work.

## Included in this repository

| Material | Location | Source | License |
| --- | --- | --- | --- |
| Franka FR3 MuJoCo model and meshes, modified | `manipulation/assets/franka_fr3/` | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `franka_fr3`, commit c78175e | Apache-2.0, full text in [`manipulation/assets/franka_fr3/LICENSE`](manipulation/assets/franka_fr3/LICENSE) |

The changes to the FR3 model are listed at the top of
[`fr3_torque_peg.xml`](manipulation/assets/franka_fr3/fr3_torque_peg.xml): torque actuators instead
of position actuators, an added tool mount, wrist force/torque sensor and peg, and the keyframe
removed. The meshes are unchanged.

## Referenced but not included

| Work | Used in | License | Note |
| --- | --- | --- | --- |
| ODE Policy (Jia et al., arXiv:2611.01729) | `case_studies/ode_policy/` | Apache-2.0 | The case study evaluates this policy. No ODE Policy code or weights are in this repository. Numbers quoted from the paper are marked as the authors' in the PDF. |
| LIBERO benchmark | `case_studies/ode_policy/` | MIT | Evaluation benchmark only; not included. |
| SunFounder `picarx`, `robot_hat`, `vilib` | `picar/python/hardware.py` | GPL-2.0 | Imported at runtime on the Raspberry Pi and installed separately from SunFounder. Not included or modified here. |
| ROBOTIS DynamixelSDK (`dynamixel-sdk`) | `robot_arm/omx/` | Apache-2.0 | Installed from PyPI (`robot_arm/requirements.txt`). |
| NormFlowSDE | `picar/overhead/nfsde_*`, `case_studies/mpc_robot_car/` | The author's own research code | Not included. The small trained car models in `picar/overhead/nfsde/` and `flowcar.npz` are the author's and fall under CC BY 4.0. |
| MuJoCo, NumPy, OpenCV, PyTorch, JAX/Equinox, Matplotlib and other Python packages | throughout | Their own open-source licenses | Installed from the package index (`requirements.txt` files). Not included. |

Product names (Franka, ROBOTIS, OpenManipulator, Dynamixel, SunFounder, PiCar-X, Raspberry Pi,
Logitech) are trademarks of their owners and are used only to describe the hardware.
