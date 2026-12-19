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

| Material | Location | Source | License |
| --- | --- | --- | --- |
| Layout of the `gcd` block, made with OpenROAD-flow-scripts; it contains the layouts of the SkyWater sky130 high-density standard cells (`sky130_fd_sc_hd`) | `chip_design/signoff/clk2.8_u60/6_final.gds`, `chip_design/signoff/clk12_u50_ss/6_final.gds`, and the images and renders of it in `chip_design/results/` | [SkyWater sky130 PDK](https://github.com/google/skywater-pdk) | Apache-2.0 |
| `gcd` design configuration and timing constraints, with the clock period and utilization changed | `config.mk` and `constraint.sdc` in `chip_design/signoff/clk2.8_u60/` and `chip_design/signoff/clk12_u50_ss/` | [OpenROAD-flow-scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts) `flow/designs/sky130hd/gcd/` | BSD-3-Clause |
| Delay files (SDF) and generated Verilog cell models, computed from the SkyWater `sky130_fd_sc_hd` Liberty timing files: the typical corner from the ORFS image, and `ss_n40C_1v40` and `ff_n40C_1v95` from the OpenROAD repository's test data at commit `fb946b29d312d89cda26473262a60b2d3154457a` (downloaded by `chip_design/scripts/get_corner_libs.sh`, not included) | `chip_design/results/sdfsim_*/` (`*.sdf`, `cells_timing.v`) | [SkyWater sky130 PDK](https://github.com/google/skywater-pdk) | Apache-2.0 |
| Reports, logs and images written by the OpenROAD, Yosys, KLayout and Kepler Formal tools | `chip_design/results/`, `chip_design/signoff/` | Tool output from the `openroad/orfs:26Q4-797-g307a24571` container | CC BY 4.0 (output of the author's runs) |

## Referenced but not included

| Work | Used in | License | Note |
| --- | --- | --- | --- |
| ODE Policy (Jia et al., arXiv:2611.01729) | `case_studies/ode_policy/` | Apache-2.0 | The case study evaluates this policy. No ODE Policy code or weights are in this repository. Numbers quoted from the paper are marked as the authors' in the PDF. |
| LIBERO benchmark | `case_studies/ode_policy/` | MIT | Evaluation benchmark only; not included. |
| SunFounder `picarx`, `robot_hat`, `vilib` | `picar/python/hardware.py` | GPL-2.0 | Imported at runtime on the Raspberry Pi and installed separately from SunFounder. Not included or modified here. |
| ROBOTIS DynamixelSDK (`dynamixel-sdk`) | `robot_arm/omx/` | Apache-2.0 | Installed from PyPI (`robot_arm/requirements.txt`). |
| NormFlowSDE | `picar/overhead/nfsde_*`, `case_studies/mpc_robot_car/` | The author's own research code | Not included. The small trained car models in `picar/overhead/nfsde/` and `flowcar.npz` are the author's and fall under CC BY 4.0. |
| OpenROAD-flow-scripts with OpenROAD, Yosys, KLayout and Kepler Formal | `chip_design/` | BSD-3-Clause, ISC, GPL-3.0 and others, per tool | Run from the public `openroad/orfs` Docker image; not included. |
| MuJoCo, NumPy, OpenCV, PyTorch, JAX/Equinox, Matplotlib and other Python packages | throughout | Their own open-source licenses | Installed from the package index (`requirements.txt` files). Not included. |

Product names (Franka, ROBOTIS, OpenManipulator, Dynamixel, SunFounder, PiCar-X, Raspberry Pi,
Logitech) are trademarks of their owners and are used only to describe the hardware.
