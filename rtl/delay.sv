// Shift register: `out` is `in` delayed by CYCLES clock cycles (CYCLES = 0 is a plain wire).
// Data lines tie rst to 0, which lets the synthesis tool use LUT shift registers for them.
module delay #(
    parameter int WIDTH = 1,
    parameter int CYCLES = 1
) (
    /* verilator lint_off UNUSEDSIGNAL */  // unused when CYCLES = 0
    input logic clk,
    input logic rst,
    /* verilator lint_on UNUSEDSIGNAL */
    input logic [WIDTH-1:0] in,
    output logic [WIDTH-1:0] out
);
    if (CYCLES == 0) begin : direct
        assign out = in;
    end else begin : stages
        logic [WIDTH-1:0] stage [CYCLES];

        always_ff @(posedge clk) begin
            stage[0] <= rst ? '0 : in;
            for (int i = 1; i < CYCLES; i++) stage[i] <= rst ? '0 : stage[i - 1];
        end
        assign out = stage[CYCLES - 1];
    end
endmodule
