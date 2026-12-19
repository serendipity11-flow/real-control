# GP surrogate on 25 completed runs (inputs: log clock period, utilisation)

Leave-one-out: each run is predicted from all the others. Coverage = share of held-out runs inside the 90 % predictive interval (well calibrated: about 90 %).

| target | LOO RMSE | RMSE / std of target | 90 % coverage | mean interval half-width |
|---|---|---|---|---|
| WNS (ns) | 0.1655 | 0.29 | 88% | 0.2153 |
| cell area excl. fill (um2) | 58.25 | 0.11 | 76% | 65.66 |
| total power (mW) | 0.1043 | 0.10 | 92% | 0.1453 |

## Learning curve (random training subsets, test on the remaining runs, 30 repeats)

| training runs | WNS (ns) RMSE / std | cell area excl. fill (um2) RMSE / std | total power (mW) RMSE / std |
|---|---|---|---|
| 5 | 0.62 | 0.71 | 0.44 |
| 8 | 0.50 | 0.47 | 0.26 |
| 12 | 0.38 | 0.31 | 0.21 |
| 16 | 0.35 | 0.24 | 0.12 |
| 20 | 0.26 | 0.15 | 0.11 |
