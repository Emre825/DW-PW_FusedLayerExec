// Accumulators of the systolic array: eight int32 sums, one per output channel, for each pixel
// of a tile.
//
// A pixel's eight column sums arrive once per pass. The first pass of an output group starts the
// totals, later passes add to them, and the last pass sends them out instead of storing them.
// The memory is read combinationally, so a pixel is read, added and written back in one cycle.
// Additions wrap at 32 bits; the reference model guarantees that the totals fit.
module accumulators #(
    parameter int PIXELS = 56  // entries, one per pixel of a tile
) (
    input logic clk,
    input logic rst,
    input logic in_valid,
    input logic in_first,  // first pass of the output group: start from zero
    input logic in_last,   // last pass: send the totals out
    input logic [$clog2(PIXELS)-1:0] in_pixel,
    input logic [31:0] in_sums [8],
    output logic out_valid,
    output logic [7:0][31:0] out_sums   // output channel j in bits 32j+31..32j
);
    logic [31:0] mem [PIXELS][8];
    logic [31:0] total [8];

    always_comb
        for (int j = 0; j < 8; j++)
            total[j] = (in_first ? 32'd0 : mem[in_pixel][j]) + in_sums[j];

    always_ff @(posedge clk) begin
        if (in_valid && !in_last) mem[in_pixel] <= total;
        out_valid <= !rst && in_valid && in_last;
        for (int j = 0; j < 8; j++) out_sums[j] <= total[j];
    end
endmodule
