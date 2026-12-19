# Write an SDF file for the final layout with OpenSTA (inside OpenROAD), from the same
# Liberty corner and extracted parasitics (SPEF) that ORFS used for its final timing report.
# Environment: LIB, ODB, SDC, SPEF, SDF (output), REPORT (output).
read_liberty $::env(LIB)
read_db $::env(ODB)
read_sdc $::env(SDC)
read_spef $::env(SPEF)
set_propagated_clock [all_clocks]
report_worst_slack -max -digits 3 > $::env(REPORT)
report_worst_slack -min -digits 3 >> $::env(REPORT)
report_checks -path_delay max -format full_clock_expanded -digits 3 >> $::env(REPORT)
report_checks -path_delay min -digits 3 >> $::env(REPORT)
write_sdf -include_typ -digits 4 $::env(SDF)
