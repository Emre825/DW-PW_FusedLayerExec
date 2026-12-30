# Out-of-context synthesis of the accelerator for the XC7Z020 (ROADMAP.md, Step 12).
#
# Run from the repository root in a Windows shell. The first argument is the folder for the reports,
# one per pass, named after the step the pass follows. The second one, optional, is the tile height
# (TILE_ROWS); without it, the accelerator's default is built:
#   mkdir syn\after_step07
#   C:\AMDDesignTools\2026.1\Vivado\bin\vivado.bat -mode batch -nojournal -log syn/after_step07/synth.log -source syn/synth.tcl -tclargs syn/after_step07
#
# Out of context: no I/O buffers, since the accelerator has more ports than the package has pins.
# The ports have no input or output delays, so only paths between registers are timed.

set out [lindex $argv 0]
set here [file dirname [info script]]

read_verilog -sv [glob [file join $here .. rtl *.sv]]
read_xdc -mode out_of_context [file join $here clock.xdc]
set generics [expr {[llength $argv] > 1 ? [list -generic TILE_ROWS=[lindex $argv 1]] : {}}]
synth_design -top accelerator -part xc7z020clg400-1 -mode out_of_context {*}$generics

report_utilization -file [file join $out utilization.rpt]
report_utilization -hierarchical -file [file join $out utilization_hier.rpt]
report_timing_summary -max_paths 10 -file [file join $out timing.rpt]
