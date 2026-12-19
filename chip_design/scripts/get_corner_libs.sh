#!/bin/bash
# Download the sky130_fd_sc_hd Liberty files of the slow and fast corners into libs/.
# The ORFS image has only the typical corner (tt_025C_1v80). These two come from the test data
# of the OpenROAD repository, pinned to one commit; they are SkyWater's files (Apache-2.0).
#   ss_n40C_1v40: slow-slow transistors, -40 C, 1.40 V (a slow corner for setup)
#   ff_n40C_1v95: fast-fast transistors, -40 C, 1.95 V (a fast corner for hold)
# Run from the chip_design folder: bash scripts/get_corner_libs.sh [corner ...]
set -euo pipefail
SHA=fb946b29d312d89cda26473262a60b2d3154457a
mkdir -p libs
for c in "${@:-ss_n40C_1v40}"; do
  f="libs/sky130_fd_sc_hd__$c.lib"
  [ -f "$f" ] && { echo "exists: $f"; continue; }
  curl -sfL -o "$f" "https://raw.githubusercontent.com/The-OpenROAD-Project/OpenROAD/$SHA/test/sky130hd/sky130_fd_sc_hd__$c.lib"
  grep -m1 "^library" "$f"
  sha256sum "$f"
done
