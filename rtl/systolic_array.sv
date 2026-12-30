// 8x8 weight-stationary systolic array for pointwise convolutions, with its accumulators.
//
// Row k of the array is input channel k of the current group of eight, column j is output
// channel j. Activations move right, partial sums move down.
//
// Input: a stream of 64-bit words, one in every cycle in which in_valid is high, in the formats
// of sw/fusion.py.
//   - A weight word (in_weight = 1, on in_tile) is one row of an 8x8 weight tile: byte j is the weight
//     of column j. A tile is eight weight words, rows 0 to 7 in order.
//   - A pixel word (in_weight = 0, on in_data) holds eight input channels of one pixel: byte k goes to
//     row k. in_pixel, in_first and in_last tell the accumulators what to do with its sums.
// The two kinds have a port each, so that the weights' multiplexer is not in the path of the pixels,
// which reach the first PE in the same cycle. Each port is ignored in the other's cycles.
// A pass is one tile followed by the pixels that use it, so a pass of n pixels takes n + 8
// cycles. The next pass may follow at once, and idle cycles may come anywhere.
//
// Output: the eight finished sums of a pixel, from its last pass, 16 cycles after the pixel
// word: output channel j as int32 in bits 32j+31..32j of out_sums.
//
// Timing. A pixel word that arrives in cycle t reaches row k in cycle t + k (skew) and column j
// of that row in cycle t + k + j. Column j's sum leaves row 7 at t + 8 + j; the de-skew delays it
// by 7 - j, so the accumulators add all eight sums in cycle t + 15.
// A weight word waits 7 cycles before it is written into its row. With the tile right after the
// previous pass, row k then changes in the cycle after that pass's last pixel has left it (the
// pixel reaches column 7 of row k in t_last + k + 7) and is ready when the next pass's first
// pixel arrives. So reloading the weights never needs the array to drain.
module systolic_array #(
    parameter int PIXELS = 56  // accumulator entries, one per pixel of a tile
) (
    input logic clk,
    input logic rst,
    input logic in_valid,
    input logic in_weight,
    input logic [63:0] in_tile,                 // weight words
    input logic [63:0] in_data,                 // pixel words
    input logic [$clog2(PIXELS)-1:0] in_pixel,  // pixel words: accumulator entry
    input logic in_first,                       // pixel words: first pass of the output group
    input logic in_last,                        // pixel words: last pass of the output group
    output logic out_valid,
    output logic [7:0][31:0] out_sums
);
    localparam int WEIGHT_WAIT = 7;   // cycles from a weight word to its write into the PEs
    localparam int SUM_DELAY = 15;    // cycles from a pixel word to its eight de-skewed sums
    localparam int PIXEL_BITS = $clog2(PIXELS);

    // Weight words: the row of each word in its tile, then the wait before the write.
    logic [2:0] row;
    logic load;       // write load_data into the PEs of row load_row
    logic [2:0] load_row;
    logic [63:0] load_data;
    logic [67:0] waited;

    always_ff @(posedge clk)
        if (rst) row <= '0;
        else if (in_valid && in_weight) row <= row + 3'd1;

    delay #(.WIDTH(68), .CYCLES(WEIGHT_WAIT)) weight_wait (
        .clk, .rst, .in({in_valid && in_weight, row, in_tile}), .out(waited));
    assign {load, load_row, load_data} = waited;

    // The PE grid. a[k][j] is the activation entering row k at column j, and p[k][j] the partial
    // sum entering column j at row k; p[8][j] leaves the bottom of the array.
    logic [7:0] a [8][9];
    logic [31:0] p [9][8];

    for (genvar k = 0; k < 8; k++) begin : rows
        delay #(.WIDTH(8), .CYCLES(k)) skew (.clk, .rst(1'b0), .in(in_data[8*k +: 8]), .out(a[k][0]));

        for (genvar j = 0; j < 8; j++) begin : columns
            pe pe (
                .clk,
                .w_load(load && load_row == 3'(k)),
                .w_in(load_data[8*j +: 8]),
                .a_in(a[k][j]),
                .psum_in(p[k][j]),
                .a_out(a[k][j + 1]),
                .psum_out(p[k + 1][j]));
        end
    end

    // De-skew: delay column j by 7 - j, so that all eight sums of a pixel come out together.
    logic [31:0] sums [8];

    for (genvar j = 0; j < 8; j++) begin : columns
        assign p[0][j] = '0;
        delay #(.WIDTH(32), .CYCLES(7 - j)) deskew (.clk, .rst(1'b0), .in(p[8][j]), .out(sums[j]));
    end

    // The pixel's accumulator controls travel alongside it.
    logic sum_valid, sum_first, sum_last;
    logic [PIXEL_BITS-1:0] sum_pixel;

    delay #(.WIDTH(3 + PIXEL_BITS), .CYCLES(SUM_DELAY)) controls (
        .clk, .rst,
        .in({in_valid && !in_weight, in_first, in_last, in_pixel}),
        .out({sum_valid, sum_first, sum_last, sum_pixel}));

    accumulators #(.PIXELS(PIXELS)) accumulators (
        .clk, .rst,
        .in_valid(sum_valid), .in_first(sum_first), .in_last(sum_last), .in_pixel(sum_pixel),
        .in_sums(sums),
        .out_valid, .out_sums);
endmodule
