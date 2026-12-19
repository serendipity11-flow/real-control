# Chip design hands-on: OpenROAD sweep, PPA surrogate, design-space search

An open-source chip design flow, run end to end and then used as a data source for machine learning. A small digital block goes from Verilog to a routed layout. A sweep of tool settings gives a power-performance-area (PPA) dataset. A Gaussian-process surrogate and a constrained Bayesian-optimization search are then trained and tested on it. The best layout is checked with the open sign-off tools.

1. **Flow.** Run [OpenROAD-flow-scripts](https://github.com/The-OpenROAD-Project/OpenROAD-flow-scripts) (ORFS) from RTL to a routed GDS on the free SkyWater 130 nm PDK (`sky130hd`). The design is `gcd`, a greatest-common-divisor block of a few hundred cells.
2. **Sweep.** Run a 7 × 5 grid: clock period {1.1, 1.5, 2.0, 2.4, 2.8, 3.4, 4.0} ns × `CORE_UTILIZATION` {30, 40, 50, 60, 70} %. That makes 35 full runs. For each run, record worst slack, total negative slack, cell and die area, power, DRC count, and wall time per run and per stage. The stock gcd setting is 1.1 ns and 38 %.
3. **Surrogate.** Fit a Gaussian process on (log clock period, utilization) for WNS, area and power. Check it by leave-one-out: RMSE, and the coverage of the 90 % predictive interval, which tells you whether the uncertainty can be trusted. Add a learning curve over 5 to 20 training runs.
4. **Search.** Use constrained Bayesian optimization to minimize die area × clock period, subject to the flow finishing and WNS ≥ 0. It uses expected improvement times P(WNS ≥ 0) from a second GP. The search is replayed over the sweep and compared with random search by counting the tool runs needed to find the best feasible setting.

## Layout

| Path | What |
| --- | --- |
| `slurm/import_image.sbatch` | Imports the pinned Docker image `openroad/orfs:26Q4-797-g307a24571` (18 Dec 2026) to `~/containers/orfs-<tag>.sqsh` with enroot and prints the tool versions |
| `slurm/sweep.sbatch` | Runs the grid inside that image, 8 runs in parallel with 2 cores each, then collects the results. It resumes when resubmitted |
| `slurm/signoff.sbatch` | Reruns one setting with logic-equivalence checks on, then KLayout DRC (default deck and with transistor-level rules) and LVS. `sweep.sbatch` and `signoff.sbatch` take `LIB=` to run the flow with another Liberty corner, and `RUNS=`, `CSV=` for separate outputs |
| `sim/tb_gcd.v`, `sim/gl_model.ys` | Self-checking testbench, and the Yosys script that turns a sky130 gate netlist into plain Verilog using the cell functions in the Liberty file |
| `sim/write_sdf.tcl`, `sim/lib2verilog.py`, `sim/prep_sdf.py` | Write the SDF delay file with OpenSTA; generate cell models with timing paths from the Liberty file; adapt SDF and netlist to what Icarus Verilog 12 can annotate |
| `slurm/sdfsim.sbatch`, `analysis/plot_sdf_sweep.py` | Timing simulation with SDF delays at the sign-off clock and a sweep of faster clocks; plot of the sweep. `CORNER=` selects another Liberty corner, `STA_PERIODS=` adds STA at each listed period, `DELAY=min` simulates with the minimum delays (hold), `SIGNOFF=`, `OUT_ROOT=` pick another sign-off run |
| `scripts/get_corner_libs.sh`, `sim/sta_period.tcl`, `analysis/plot_corners.py` | Download the slow- and fast-corner Liberty files (pinned commit, into `libs/`, not committed); STA at one period and corner; plot of the sweeps at the typical and slow corners |
| `slurm/build_sim_image.sbatch`, `slurm/gatesim.sbatch` | Builds an Icarus Verilog image; runs the testbench on the RTL, the synthesized netlist and the final netlist of one sign-off run and compares them |
| `analysis/plot_layout.py` | Renders a GDS layout to PNG (whole die and a zoom) with a small built-in GDS reader |
| `scripts/run_one.sh` | Runs one ORFS run. It copies the stock gcd `config.mk` and `constraint.sdc` and changes only the clock period and the utilization. It sets a separate `WORK_HOME` for each run |
| `scripts/collect.py` | Turns the metrics JSON and logs from each run into `results/gcd_sweep.csv`, and saves all metrics to `results/gcd_sweep_all.json` |
| `analysis/analyze.py` | Runs locally. Writes the table, heatmaps, surrogate calibration and search comparison to `results/` |

## How to run

On a SLURM cluster with enroot, from this folder. The partition and account lines in `slurm/*.sbatch` are those of the cluster used here; change them for yours.

```bash
sbatch slurm/import_image.sbatch                    # once, about 1.8 GB download
CLOCKS="1.1" UTILS="38" sbatch slurm/sweep.sbatch   # smoke test: stock gcd settings
sbatch slurm/sweep.sbatch                           # full 35-run grid
CLK=2.8 UTIL=60 sbatch slurm/signoff.sbatch         # sign-off checks for one setting
sbatch slurm/build_sim_image.sbatch                 # once: Icarus Verilog image
CLK=2.8 UTIL=60 sbatch slurm/gatesim.sbatch         # gate-level simulation of that run
CLK=2.8 UTIL=60 sbatch slurm/sdfsim.sbatch          # timing simulation with SDF delays
bash scripts/get_corner_libs.sh ss_n40C_1v40 ff_n40C_1v95   # once: slow and fast Liberty files into libs/
STA=$(python3 -c "print(' '.join(f'{2.8+0.25*i:g}' for i in range(54)))")
CORNER=ss_n40C_1v40 SIM_CLK=auto STA_PERIODS="$STA" \
  PERIODS="16 15 14 13.5 13 12.75 12.5 12.25 12 11.5 11 10.5 10 9 8 2.8" sbatch slurm/sdfsim.sbatch
STA=$(python3 -c "print(' '.join(f'{0.8+0.1*i:.1f}' for i in range(21)))")" 4 8 12.8"
CORNER=ff_n40C_1v95 DELAY=min SIM_CLK=2.8 STA_PERIODS="$STA" PERIODS="2.8 2.0 1.7 1.6 1.5" sbatch slurm/sdfsim.sbatch
# the flow optimized at the slow corner, its sign-off, and the checks at all three corners
SS=libs/sky130_fd_sc_hd__ss_n40C_1v40.lib
LIB=$SS RUNS=runs/gcd_ss CSV=results/gcd_ss_sweep.csv CLOCKS="7 8 9 10 11 12 13" UTILS="50 60" sbatch slurm/sweep.sbatch
LIB=$SS RUNS=runs/signoff_ss CSV=results/signoff_ss.csv CLK=12 UTIL=50 sbatch slurm/signoff.sbatch
C="SIGNOFF=runs/signoff_ss OUT_ROOT=runs/sdfsim_ss CLK=12 UTIL=50 SIM_CLK=12"
env $C CORNER=ss_n40C_1v40 STA_PERIODS="10 10.5 11 11.5 11.8 11.9 12 12.5 13 14" PERIODS="14 13 12 11.5 11 10.5 10 9.5 9 8 7" sbatch slurm/sdfsim.sbatch
env $C CORNER=tt_025C_1v80 STA_PERIODS="2.5 2.8 3 3.2 3.4 3.6 4 5 12" PERIODS="12 4 3.5 3 2.8 2.6 2.4 2.2 2.0" sbatch slurm/sdfsim.sbatch
env $C CORNER=ff_n40C_1v95 DELAY=min STA_PERIODS="1.5 1.8 2.0 2.2 2.5 3 12" PERIODS="12 2.8 2.0 1.6" sbatch slurm/sdfsim.sbatch
```

The analysis needs numpy, scipy, pandas, matplotlib, scikit-learn and Pillow, and runs on a laptop:

```bash
python analysis/analyze.py results/gcd_sweep.csv
python analysis/plot_layout.py signoff/clk2.8_u60/6_final.gds results/layout_clk2.8_u60.png
```

To look at the layout interactively, open `signoff/clk2.8_u60/6_final.gds` in [KLayout](https://www.klayout.de/). The ORFS `gui_final` target needs a display, which the cluster does not provide.

## Results (18 Dec 2026)

Run on a university SLURM cluster: image import job 40424, smoke test job 40425, sweep job 40428 (node 093, 12 cores, 6 runs in parallel, 24 min in all). The tools in the image are OpenROAD 26Q4-3723-ge545fa7c8a and Yosys 0.68. The clock grid is 1.1, 1.5, 2.0, 2.4, 2.8, 3.4 and 4.0 ns rather than the first plan, because the smoke test showed that stock gcd misses its own 1.1 ns target by 1.2 ns. A grid that stops at 2.5 ns would have had almost no settings that meet timing.

Files: [table](results/gcd_sweep_table.md), [heatmaps](results/gcd_sweep_heatmaps.png), [surrogate](results/surrogate.md) with [plot](results/surrogate_loo.png), [search](results/search.md) with [plot](results/search.png), raw data in `results/gcd_sweep.csv` and `results/gcd_sweep_all.json`. [results/layout_clk2.4_u50.png](results/layout_clk2.4_u50.png) is a render of the 2.4 ns, 50 % layout made by `analysis/plot_layout.py`, which reads the GDS without extra packages. This setting misses timing by 0.11 ns. ORFS also writes its own images for each run (placement, routing, clock tree, congestion, IR drop, worst path) as `work/reports/sky130hd/gcd/base/final_*.webp`; those of the signed-off chip are below.

**What the flow did:**
- **Timing.** Slack improves steadily as the clock relaxes. Timing first closes at 2.8 ns (WNS +0.01 to +0.12 ns), so gcd in sky130hd reaches about 2.5 ns, which is about 400 MHz. The stock setting of 1.1 ns ends with WNS −1.2 ns and TNS −54 ns.
- **Area.** Die area is set by utilization: 8070 µm² at 30 % and 3540 µm² at 70 %. Cell area without filler grows from 3000 to 4370 µm² as the clock tightens, because timing repair adds buffers. That growth is also why 10 of the 35 runs fail. At 60–70 % utilization and clocks of 2.4 ns or faster, the repaired cells no longer fit the core: placement reports utilization above 100 % or cells it cannot legalize.
- **Run time.** A run takes 0.75–1.3 min on 2 cores, and failing runs stop after 10–40 s. Total power falls from 4.7 mW to 1.0 mW, roughly in proportion to clock frequency. The densest setting that completed (3.4 ns, 70 %) spent 20 min in detailed routing fixing routing violations and still missed timing by 0.03 ns. Run time is hard to predict from the settings: one setting took about 20 times longer than its neighbours.

**Surrogate.** A GP was fitted on the 25 completed runs and checked by leaving out one run at a time.

| Target | Error / spread of target | Coverage of 90 % interval |
| --- | --- | --- |
| WNS | 0.29 | 88 % |
| Cell area excl. fill | 0.11 | 76 % |
| Total power | 0.10 | 92 % |

WNS and power are well calibrated. The area model is too confident (76 % instead of 90 %), so its intervals need widening, or a better input such as the synthesized area, before anyone trusts it. The lesson: check calibration, not only accuracy. The learning curve shows that the error per spread falls from about 0.6 with 5 runs to about 0.2 with 20.

**Search.** The goal was the smallest die area × clock period with a completed flow and WNS ≥ 0. The best setting is 2.8 ns at 60 %, which sits right next to the failure region. Over 100 replays from 4 random starting runs:

| Strategy | Runs to find the best (median) | 90th percentile |
| --- | --- | --- |
| Random search | 20 | 32 |
| Constrained Bayesian optimization | 14 | 22 |

The gain is real but modest on a 35-point grid with two inputs. The optimum lies at the edge of the failure region, where the feasibility model is least sure. The acquisition settings were not tuned on this data, so the comparison is fair.

**Sign-off of the 2.8 ns, 60 % chip** (the search's best setting; job 40779 with the transistor-level DRC added in job 40780, `slurm/signoff.sbatch`). The flow was rerun from scratch with equivalence checking on (`LEC_CHECK=1`). It reproduced the sweep's numbers exactly: WNS +0.0506 ns, die area 4108 µm², power 1.51 mW, wirelength 5926 µm.

| Check | Tool | Result |
| --- | --- | --- |
| Logic equivalence: netlist after timing repair and final netlist vs. synthesis | Kepler Formal | Passed both |
| Setup and hold timing | OpenSTA | WNS +0.05 ns, 0 setup and 0 hold violations |
| Electrical: max slew, capacitance, fanout | OpenSTA | 0 violations |
| Routing DRC and antennas | OpenROAD detailed router | 0 violations |
| Design rules, metal stack (ORFS default deck, `FEOL = False`) | KLayout, sky130hd Python deck | 0 violations |
| Design rules including transistor level (same deck with `FEOL = True`) | KLayout | 0 violations, 103 s |
| Layout vs. schematic | KLayout LVS | "Netlists match" |
| Gate-level simulation: RTL, synthesized and final netlist, same testbench | Icarus Verilog 12 (job 41159) | All 2017 transactions correct, logs identical cycle by cycle |
| Timing simulation: final netlist with SDF delays at 2.8 ns | Icarus Verilog 12 (job 41166) | All 2017 transactions correct, log identical to the RTL; fails from 2.30 ns down |
| Setup timing at the slow corner (ss, −40 °C, 1.40 V) | OpenSTA (job 41252) | **Fails at 2.8 ns** by 8.79 ns; needs a clock of at least 12.78 ns. Hold passes (+0.705 ns) |
| Timing simulation at the slow corner | Icarus Verilog 12 (job 41252) | Hangs at 2.8 ns; at 12.8 ns all 2017 transactions correct, log identical to the RTL |
| Hold timing at the fast corner (ff, −40 °C, 1.95 V) | OpenSTA (job 41499) | Passes: +0.344 ns, the smallest hold slack of the three corners, at every clock period |
| Timing simulation at the fast corner with minimum delays | Icarus Verilog 12 (job 41499) | All 2017 transactions correct at 2.8 ns, log identical to the RTL |
| **Fix: the flow rerun at the slow corner, 12 ns, 50 %** | ORFS, OpenSTA, KLayout, Icarus (jobs 41570, 41693–41696) | LEC, DRC (also with transistor-level rules) and LVS clean; setup and hold pass at all three corners; SDF simulation correct at all three. See the section below |
| IR drop on the power grid | OpenROAD | at most 261 µV of 1.8 V |

The evidence is in [signoff/clk2.8_u60/](signoff/clk2.8_u60/): the layout `6_final.gds`, the job logs with the equivalence, DRC and LVS output, the DRC result databases (`*.lyrdb`, which open in KLayout's marker browser) and the final timing report `6_finish.rpt`. ORFS's own images of this chip (all layers, placement, routing, clock tree, congestion, IR drop, worst path) are in [results/orfs_images_clk2.8_u60/](results/orfs_images_clk2.8_u60/); the render made here is [results/layout_clk2.8_u60.png](results/layout_clk2.8_u60.png).

This is clean as far as the open flow can check. It is still not a tape-out claim:
- The flow closed timing at the typical corner only, the default of the sky130hd platform. Checked afterwards at a slow corner, the same layout needs a 4.6 times longer clock (see the slow-corner section below). Hold passes at the fast corner. Rerunning the flow with the slow corner as its target gives a layout that passes at all three corners, at a 12 ns clock (section below).
- The KLayout deck is ORFS's own, not the foundry's Magic or Calibre deck.
- Simulation used cell models made from the Liberty file. The timing simulation skips wire delays (at most 6.6 ps here) and setup and hold checks, which Icarus does not support. Coverage was not measured.
- The stock gcd config uses a timing-repair policy that the tool itself flags as "experimental, do not use for production".

## How to tell whether a chip design is good

Two separate questions: is it **correct**, meaning it will work as manufactured, and is it **good**, meaning it meets its targets and beats the alternatives? A layout can be correct and still a poor design.

**Correct.** Each check below must pass. The right column says where it stands for the signed-off gcd.

| Question | Check | Here |
| --- | --- | --- |
| Does the logic do what the spec says? | Simulation with a self-checking testbench, coverage, formal properties on the RTL | Simulated against a reference model: 2017 transactions, 0 errors. No coverage measurement or formal properties |
| Do the gates behave like the RTL? | Gate-level simulation of the netlists with the same testbench | Synthesized and final netlists match the RTL cycle by cycle |
| Did synthesis and layout keep that logic? | Logic-equivalence check (LEC) of each netlist against the previous one | Passed |
| Is it fast enough on every path? | Static timing analysis: setup and hold, at every process, voltage and temperature corner; timing simulation with SDF delays as a cross-check | 2.8 ns layout: setup **fails at the slow corner** unless the clock is slowed to 12.78 ns; hold passes at all three. The layout made for the slow corner passes setup and hold at all three corners at 12 ns |
| Are signals electrically sound? | Max slew, capacitance and fanout; IR drop; electromigration | First three and IR drop passed; electromigration not checked |
| Can the foundry build it? | DRC against the foundry's rule deck, antenna rules | Passed with ORFS's KLayout deck |
| Is the layout the circuit we meant? | LVS: the netlist extracted from the layout vs. the design netlist | Passed |

**Good.** These checks compare against targets and alternatives:
- **Targets met:** the clock frequency, area and power the spec asks for. For gcd at 2.8 ns, that is 357 MHz, a 4108 µm² die and 1.5 mW.
- **Margin:** how much slack is left for variation and ageing. +0.05 ns is 2 % of the clock period, which is thin. At the slow corner there is no margin at all: −8.79 ns. The layout made for the slow corner has +0.079 ns there at 12 ns, again thin.
- **Trade-off:** whether a better point exists. The sweep is the tool for this: 2.8 ns at 60 % has the smallest die area × period of all 13 feasible settings, and no feasible setting is both smaller and faster.
- **Robustness:** whether it still works at the edges, such as hot, cold, low voltage, or aged. This folder optimizes at one corner at a time (typical, or slow) and checks the others afterwards; it does not do multi-corner optimization in one run, or reliability analysis.

To check it yourself:
- Read the summary lines of `signoff/clk2.8_u60/6_finish.rpt`: `wns`, `tns`, the hold, slew, capacitance and fanout violation counts, and power.
- Grep the job logs for `passed lec test`, `Total violations` and `Netlists match`.
- Open the GDS in KLayout together with the `.lyrdb` files to see any DRC markers.
- Look at the congestion, IR-drop and worst-path images.

**Gate-level simulation** (job 41159, `slurm/gatesim.sbatch`). One self-checking testbench, [sim/tb_gcd.v](sim/tb_gcd.v), drives three versions of the design: the original RTL, the netlist after synthesis (561 cells) and the final routed netlist of the 2.8 ns chip (346 cells). It sends 2017 requests:
- 16 corner cases: zeros, equal operands, 65535 with 1, and both orders of each pair;
- 2000 random pairs of random bit width;
- a reset in the middle of a calculation.

The response side applies random backpressure, ready 3 cycles in 4. A reference model checks every result, and an X on the output counts as an error. Inputs change and outputs are sampled at the times the design's timing constraints assume: 0.29 ns clock latency plus an input or output delay of 20 % of the period.

| Version | Result | Simulation time |
| --- | --- | --- |
| RTL | PASS, 0 errors | 14 s |
| Synthesized netlist | PASS, 0 errors | 36 s |
| Final routed netlist | PASS, 0 errors | 46 s |

All three logs list each transaction's operands, result and latency in cycles: 2.1 million cycles in all, up to 65,539 for gcd(65535, 1). The three logs are identical (same MD5), so the gates match the RTL cycle by cycle, not only in their results. Logs are in [results/gatesim_clk2.8_u60/](results/gatesim_clk2.8_u60/).

The simulation is zero-delay. Gate behaviour comes from the cell functions in the sky130 Liberty file, which Yosys turns into plain Verilog (`sim/gl_model.ys`), not from the foundry's own Verilog models. Every cell of both netlists got a model: none was left over to delete. The next paragraph adds the delays.

**Timing simulation with SDF delays** (job 41166, `slurm/sdfsim.sbatch`). The zero-delay simulation above cannot catch a signal that arrives too late, because every gate switches instantly. Here each gate takes its real time:
- OpenSTA writes an SDF file with a delay for every cell arc (852 entries) and wire (801 entries). It is computed from the final layout, its extracted parasitics and the typical sky130 corner, the same inputs as the sign-off timing report.
- [sim/lib2verilog.py](sim/lib2verilog.py) generates a Verilog model for each of the 43 cell types used, with one timing path per Liberty timing arc (124 paths) for the delays to attach to.
- Icarus Verilog reads the SDF with `$sdf_annotate`.

| Clock period | Gates with SDF delays | Gates with zero delay |
| --- | --- | --- |
| 2.8 ns (sign-off) | PASS: all 2017 transactions, log identical to the RTL | PASS, identical |
| 2.7 to 2.35 ns | PASS (317 transactions each) | |
| 2.30 ns | FAIL, wrong results: gcd(1490, 8469) gives 9 instead of 1 | |
| 2.25 ns and faster | FAIL, the controller loses its state and hangs | |
| 1.6 ns | FAIL | PASS |

![SDF sweep](results/sdf_sweep.png)

Reading the sweep:
- **Delays were annotated.** The zero-delay gates pass even at 1.6 ns; the annotated gates fail.
- **Two failure modes.** At 2.30 ns the long carry chain of the subtractor stops settling in time, so a register stores a wrong value. At 2.25 ns and faster the controller fails too: the state machine ends up in a state it never leaves.
- **Simulation fails only at a faster clock than STA's limit**, which is the expected direction. STA allows 2.75 ns (2.8 ns minus 0.051 ns of slack), and simulation breaks between 2.35 and 2.30 ns. About 0.27 ns of the gap is the flip-flops' setup time, which STA charges and Icarus does not check (dashed line in the plot). The rest most likely comes from the data: STA assumes the worst-case path switches, while random operands rarely make the whole carry chain switch at once. That is why STA, not simulation, signs off timing. Simulation cross-checks it, and catches what STA cannot see, such as wrong constraints or reset problems.

Getting Icarus Verilog 12 to apply the delays took four fixes, each found with a one-cell test (all in `sim/prep_sdf.py`):
- OpenSTA by default writes `(min::max)` with the typical value empty. Icarus uses the typical value, so empty means no delay at all, silently. The fix is `write_sdf -include_typ`.
- That typical value is the midpoint of min and max where they differ by up to 0.057 ns. STA's setup check uses max, so every triplet is set to its max.
- Escaped instance names such as `\dpath.a_reg.out[0]$_DFFE_PP_` (the 35 flip-flops) are read as a hierarchy path and skipped. They are renamed in both the netlist and the SDF.
- Wire delays (`INTERCONNECT`) are not supported by Icarus 12. They are skipped; the largest is 6.6 ps.

After these fixes `-sdf-verbose` reports no warnings other than the 801 skipped wire delays. Files are in [results/sdfsim_clk2.8_u60/](results/sdfsim_clk2.8_u60/): the SDF as written and as simulated, the timing report with the critical path, the generated cell models, and the logs.

**Timing at the slow and fast corners** (slow: job 41252; fast: job 41499; check at the typical corner: job 41239). The flow above closed timing with the typical-corner Liberty file only: typical transistors, 25 °C, 1.80 V. A real chip must also work when its transistors come out slow, the supply sags and the temperature is at its limits. The ORFS image ships only the typical file, so `scripts/get_corner_libs.sh` downloads two more from the OpenROAD repository's test data, pinned to one commit: `ss_n40C_1v40` (slow-slow transistors, −40 °C, 1.40 V), where setup is checked, and `ff_n40C_1v95` (fast-fast, −40 °C, 1.95 V), where hold is checked. The same layout and parasitics then go through the same two steps as above with each file:
- **STA at many clock periods.** `sim/sta_period.tcl` takes the run's `constraint.sdc` with only the period changed, so input and output delays still scale with it as in the flow. It reports setup and hold slack. As a check, the same loop at the typical corner gives +0.0506 ns at 2.8 ns, the published sign-off value, and puts the limit between 2.74 ns (−0.009) and 2.75 ns (+0.001).
- **SDF timing simulation.** At the slow corner with the maximum delays, at the shortest period that passes STA and in a sweep around it. At the fast corner with the minimum delays, the ones hold depends on, at the sign-off clock of 2.8 ns.

| | Typical corner | Slow corner | Fast corner |
| --- | --- | --- | --- |
| Setup slack at 2.8 ns, register to register | +0.051 ns | −8.790 ns | +1.107 ns |
| Setup slack at 2.8 ns, to and from the pins | +0.118 ns | −7.982 ns | +1.047 ns |
| Shortest clock period STA allows | 2.75 ns (364 MHz) | 12.78 ns (78 MHz), set by the paths to the output pins | 1.69 ns (591 MHz) |
| Same, register to register only | 2.75 ns | 11.59 ns | 1.69 ns |
| Flip-flop setup time on the critical path | 0.27 ns | 1.32 ns | 0.16 ns |
| **Hold slack** at 2.8 ns | +0.558 ns | +0.705 ns | **+0.344 ns** |
| SDF simulation at 2.8 ns | PASS, log identical to the RTL | FAIL: hangs from the first transactions | PASS with minimum delays, log identical to the RTL |
| SDF simulation at the STA limit (full test, 2017 transactions) | | 12.8 ns: PASS, log identical to the RTL | |
| Shortest period the simulation sweep passes | 2.35 ns (fails at 2.30) | 10 ns (fails at 9) | 1.5 ns, the shortest the testbench allows (minimum delays, so not a setup check) |

![SDF sweep at two corners](results/sdf_corners.png)

Reading it:
- **The 2.8 ns chip does not meet timing at the slow corner.** At 2.8 ns it misses by 8.79 ns, so its clock must be 4.6 times longer: 78 MHz instead of 357 MHz. The SDF simulation agrees: at 2.8 ns the controller hangs at once, and at the STA limit of 12.8 ns the full test passes with a log identical to the RTL. A real flow closes timing at all corners together (multi-corner, multi-mode), or the spec limits the operating range. A chip signed off at the typical corner alone is the mistake this check exists to catch.
- **Hold passes at the fast corner, with less margin than elsewhere.** Hold is at risk when data races through a short path and overwrites a flip-flop before it has captured the old value, so it is worst when gates are fast: +0.344 ns at the fast corner, +0.558 ns typical, +0.705 ns slow. The worst hold path is the controller's state register feeding itself back through two gates: 0.33 ns from clock to the new value at the input, against a hold requirement of −0.02 ns. Launch and capture are the same flip-flop, so clock skew plays no part. For a path between two registers, hold slack does not depend on the clock period, because the hold check compares launch and capture at the same clock edge: at the fast corner it is +0.344 ns at every period from 0.8 to 12.8 ns (`sta_periods.txt`). Paths from input pins are different, since the SDC's input delay is 20 % of the period: at the slow corner the worst hold path starts at the `reset` pin, and its slack grows from +0.705 ns at 2.8 ns to +1.89 ns at longer clocks.
- **The simulation is a weaker check for hold than for setup.** With the minimum delays the 2.8 ns run matches the RTL cycle by cycle, which is what a hold violation would break. But Icarus does not run the flip-flops' hold checks, and with +0.34 ns of margin no failure was expected; the run confirms that the minimum-delay netlist behaves, nothing more. Shorter clocks barely stress hold here, since the worst hold path runs between registers, which is why the fast-corner sweep passes down to the testbench's limit of 1.45 ns (it samples outputs 0.29 + 0.8 × period after the edge, which must stay inside the cycle).
- **Setup is easy at the fast corner** (+1.05 ns at 2.8 ns, limit 1.69 ns). The same layout therefore spans 1.69 ns to 12.78 ns between its fastest and slowest chips, a factor of 7.5, from fast against slow transistors together with 1.95 V against 1.40 V. How much each contributes was not separated.
- **The gap between STA and simulation follows the same pattern at the typical and slow corners.** At the slow corner the limit is set by the output pins: the slack there grows 0.8 ns per ns of clock, because the output delay in the SDC is 20 % of the period. The simulation still passes below that limit, so the testbench never reads an output that is still changing; why was not traced further. Register to register, STA allows 11.59 ns, or 10.27 ns without the setup time that Icarus does not check. The simulation passes at 10 ns and fails at 9. At the typical corner, the same numbers are 2.75 ns, 2.48 ns, and a pass at 2.35 ns.
- **This corner is an extreme one.** 1.40 V is 22 % below the nominal 1.80 V. The sky130 library also has slow corners at 1.60 V, where the slow-down would be smaller; the right corner depends on the supply range in the spec. This one, and the fast `ff_n40C_1v95`, are used because they are the files in OpenROAD's test data. The parasitics are the flow's single extraction at nominal wire resistance and capacitance, not a worst-case wire corner. The SDF min/max spread is 0.057 ns at the typical corner, 0.66 ns at the slow one and 0.029 ns at the fast one; the slow and typical simulations use max, the fast one min.

Files: [results/sdfsim_clk2.8_u60_ss_n40C_1v40/](results/sdfsim_clk2.8_u60_ss_n40C_1v40/) and [results/sdfsim_clk2.8_u60_ff_n40C_1v95_min/](results/sdfsim_clk2.8_u60_ff_n40C_1v95_min/) (STA report at 2.8 ns with the worst setup and hold paths, slack at each period, SDF, logs) and `sta_periods.txt` and the job 41239 log in [results/sdfsim_clk2.8_u60/](results/sdfsim_clk2.8_u60/) for the typical-corner check.

**Fixing the slow corner** (sweep job 41570, sign-off job 41693, corner checks jobs 41694–41696). No layout of this design runs at 2.8 ns at the slow corner: its longest register-to-register path takes about 11.6 ns there. The fix is the one real projects use: optimize at the corner that limits timing, and rate the clock for it. The platform takes the Liberty file from `LIB_FILES`, so the whole flow (synthesis, placement, timing repair, clock tree, routing) was rerun with the slow-corner file in its place, over clock periods of 7 to 13 ns and 50 and 60 % utilization.

| Clock (ns) | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 50 % | placement fails | WNS −3.43 | placement fails | WNS −2.48 | WNS −0.60 | **WNS +0.079** | WNS −0.036 |
| 60 % | placement fails | placement fails | placement fails | placement fails | placement fails | placement fails | timed out in routing |

At 60 % the cells sized up for the slow corner no longer fit ("Utilization greater than 100 %" or cells left illegal). At 50 %, 12 ns is the only setting that closes; 13 ns misses by 0.036 ns, so near zero slack the result does not improve steadily with the clock; whether that is noise was not tested. What limits faster clocks is the output-pin path: at 11 ns, `b_reg` to `resp_msg[15]` misses by 0.60 ns and the register-to-register path only by 0.10 ns. The sign-off rerun of 12 ns at 50 % reproduced the sweep exactly (+0.079214 ns).

| Check | 12 ns layout, optimized at the slow corner |
| --- | --- |
| Logic equivalence (Kepler Formal) | Both checks the flow runs passed (`Repair timing output passed lec test`, `Global output passed lec test`) |
| DRC, default deck and with transistor-level rules | 0 violations each |
| LVS | Netlists match |
| Slew, capacitance, fanout | 0 violations |
| Setup slack at 12 ns: slow / typical / fast corner | +0.079 / +7.37 / +8.30 ns |
| Hold slack: slow / typical / fast corner | +1.90 / +0.565 / +0.347 ns |
| Shortest clock STA allows: slow / typical / fast corner | 11.90 / 2.78 / 1.72 ns (interpolated) |
| SDF simulation at 12 ns, 2017 transactions, at each corner | PASS at all three (max delays at slow and typical, min at fast), each log identical to the RTL |
| SDF sweep at the slow corner | passes down to 10 ns, fails from 9.5 ns |

Against the 2.8 ns layout:
- **What it gains:** a slow-corner limit of 11.90 ns instead of 12.78 ns, so 7 % faster at the worst corner, and a layout signed off where it is weakest. It still reaches 2.78 ns at the typical corner, almost the same as the 2.75 ns of the layout made for it.
- **What it costs:** 19 % more die area (4903 against 4108 µm²), 9 % more cell area (3420 against 3143 µm²) and 760 instead of 631 cells. The gates are sized up for slow transistors.
- **What it means for the spec:** the chip is rated at 12 ns (83 MHz) over the whole range, not at 2.8 ns. Re-optimizing gains only 7 % at the slow corner. The rest is the corner itself: slow transistors at 1.40 V. To run much faster at the worst case, the spec would need a narrower supply range (the 1.60 V slow corners), or the design would need a shorter critical path, for example a faster subtractor or one registered at the output.
- **The cheaper fix** is to keep the 2.8 ns layout and rate it at 12.8 ns, which the checks above already support. The re-optimized layout is 7 % faster at the worst case for 19 % more area.

`config.mk` in [signoff/clk12_u50_ss/](signoff/clk12_u50_ss/) does not show the slow-corner Liberty file, because it was given on the make command line (`LIB_FILES=`); the job log's first line and the flow log record it. The flow's own final report, `6_finish.rpt`, is at the slow corner. Files: the layout, reports and logs in [signoff/clk12_u50_ss/](signoff/clk12_u50_ss/), the sweep in [results/gcd_ss_sweep.csv](results/gcd_ss_sweep.csv), the corner checks in `results/sdfsim_ssflow_clk12_u50*/`, and a render in [results/layout_clk12_u50_ss.png](results/layout_clk12_u50_ss.png).

**Limits.** This is one tiny design, one PDK and two settings, and every number comes from a single run per setting. Only one setting was rerun (the sign-off run), and it matched exactly; run-to-run variation was not measured more widely. Transfer to other designs, which the Huang et al. survey names as the open problem, is not tested here.
