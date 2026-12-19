# Constrained design-space search over the 35-point sweep

Goal: smallest die area x clock period with a completed flow and WNS >= 0. Best point in the grid: clock 2.8 ns, utilisation 60 %, die area 4108 um2, WNS 0.0506 ns. 13 of 35 points are feasible.

Both strategies start from the same 4 random runs; 100 repeats. BO = GP on log(objective) x expected improvement, times P(WNS >= 0) from a second GP.

| strategy | median runs to find the best | 90th percentile | mean |
|---|---|---|---|
| random search | 20 | 32 | 19.0 |
| constrained BO | 14 | 22 | 14.1 |

With a mean of 1.4 min per run, the median saving is 9 min of tool time on this tiny design; on a real block one run takes hours.
