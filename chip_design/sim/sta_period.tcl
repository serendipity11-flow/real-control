# Setup and hold worst slack of the final layout at one clock period and one Liberty corner.
# The SDC is the design's constraint.sdc with only the clock period changed, so input and output
# delays scale with the period as in the flow. Environment: LIB, ODB, SDC, SPEF, PERIOD.
read_liberty $::env(LIB)
read_db $::env(ODB)
read_sdc $::env(SDC)
read_spef $::env(SPEF)
set_propagated_clock [get_clocks core_clock]
report_worst_slack -max -digits 4
report_worst_slack -min -digits 4
