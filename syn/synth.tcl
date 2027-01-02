# Out-of-context synthesis, and optionally place and route, of the accelerator for the XC7Z020 (ROADMAP.md, Step 12).
#
# Run from the repository root in a Windows shell. The first argument is the folder for the reports,
# one per pass, named after the step the pass follows. The others are optional: the tile height
# (TILE_ROWS) and the banks of the fusion buffer (FUSION_BANKS), without which the accelerator's
# defaults are built, and the word "route" to place and route the design too:
#   mkdir syn\after_step07
#   C:\AMDDesignTools\2026.1\Vivado\bin\vivado.bat -mode batch -nojournal -log syn/after_step07/synth.log -source syn/synth.tcl -tclargs syn/after_step07
# The runs of Step 12 are in syn/step12, for example with -tclargs syn/step12/two_banks_T7_synth_place_route 7 2 route
#
# Out of context: no I/O buffers, since the accelerator has more ports than the package has pins.
# The ports have no input or output delays, so only paths between registers are timed. For place and
# route, HD.CLK_SRC names the clock buffer that would drive the clock port, for the clock's skew.

set out [lindex $argv 0]
set here [file dirname [info script]]

read_verilog -sv [glob [file join $here .. rtl *.sv]]
read_xdc -mode out_of_context [file join $here clock.xdc]
set generics {}
if {[llength $argv] > 1} { lappend generics -generic TILE_ROWS=[lindex $argv 1] }
if {[llength $argv] > 2} { lappend generics -generic FUSION_BANKS=[lindex $argv 2] }
synth_design -top accelerator -part xc7z020clg400-1 -mode out_of_context {*}$generics

report_utilization -file [file join $out utilization.rpt]
report_utilization -hierarchical -file [file join $out utilization_hier.rpt]
report_timing_summary -max_paths 10 -file [file join $out timing.rpt]

if {[lindex $argv 3] eq "route"} {
    set_property HD.CLK_SRC BUFGCTRL_X0Y16 [get_ports clk]
    opt_design
    place_design
    phys_opt_design
    route_design

    report_utilization -file [file join $out routed_utilization.rpt]
    report_utilization -hierarchical -file [file join $out routed_utilization_hier.rpt]
    report_timing_summary -max_paths 10 -file [file join $out routed_timing.rpt]
    report_route_status -file [file join $out route_status.rpt]
}
