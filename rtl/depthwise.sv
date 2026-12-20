// Depthwise engine: 3x3 depthwise convolution of a group of 8 channels, with the arithmetic of
// sw/reference.py (accumulate, kind "dw"). Lane k handles channel k of the group.
//
// Input: a stream of words, one in every cycle in which in_valid is high, in the formats of
// sw/fusion.py. A pass computes one output row of one channel group:
//   - first the group's 9 tap words (in_weight = 1), taps 0 to 8 in the row-major order of the
//     3x3 window: byte k of a word is that tap of channel k;
//   - then the window's columns from left to right (in_weight = 0): in_rows[i] is the word of the
//     window's row i (0 top, 1 middle, 2 bottom) at that column, byte k for channel k.
// The column left of the image is not sent: in_first marks a pass's first column, and the window
// then starts with a padding column. The other padding is marked by flags: in_pad_column for the
// column right of the image, in_pad_row[i] for a row above or below it. A padding word holds the
// input zero-point z_pad in every byte, as the reference model pads.
// in_emit marks a column that completes an output's window: every column after the first at
// stride 1, every second one at stride 2. The next pass may follow at once, and idle cycles may
// come anywhere.
//
// Output: the eight sums of an output pixel, LATENCY cycles after the column that completed its
// window: channel k as int32 in bits 32k+31..32k of out_sums, without bias (added in
// post-processing). |sum| <= 9 x 128 x 128 = 147,456.
//
// Pipeline: 1. the column enters the window; 2. the 72 products, in DSP slices; 3. three sums of
// three products per lane; 4. their total.
module depthwise (
    input logic clk,
    input logic rst,
    input logic in_valid,
    input logic in_weight,
    input logic [63:0] in_tap,
    input logic [2:0][63:0] in_rows,     // row i in bits 64i+63..64i
    input logic in_first,
    input logic in_pad_column,
    input logic [2:0] in_pad_row,
    input logic in_emit,
    input logic [7:0] z_pad,             // job constant
    output logic out_valid,
    output logic [7:0][31:0] out_sums    // channel k in bits 32k+31..32k
);
    localparam int LATENCY = 4;

    logic [8:0][63:0] taps;              // tap t = 3 * row + column
    logic [2:0][2:0][63:0] window;       // window[i][j]: row i, column j, 0 the oldest column
    logic [2:0][63:0] column;            // the incoming column, padding put in
    logic [63:0] pad;

    assign pad = {8{z_pad}};

    always_comb
        for (int i = 0; i < 3; i++) column[i] = in_pad_column || in_pad_row[i] ? pad : in_rows[i];

    always_ff @(posedge clk)
        if (in_valid)
            if (in_weight) taps <= {in_tap, taps[8:1]};
            else
                for (int i = 0; i < 3; i++)
                    window[i] <= {column[i], in_first ? pad : window[i][2], window[i][1]};

    delay #(.WIDTH(1), .CYCLES(LATENCY)) valid (
        .clk, .rst, .in(in_valid && !in_weight && in_emit), .out(out_valid));

    // The products and sums are computed in every cycle; only those of an emitted window are valid.
    for (genvar k = 0; k < 8; k++) begin : lanes
        (* use_dsp = "yes" *) logic signed [15:0] product [9];
        logic signed [17:0] partial [3];

        always_ff @(posedge clk) begin
            for (int t = 0; t < 9; t++)
                product[t] <= signed'(window[t / 3][t % 3][8*k +: 8]) * signed'(taps[t][8*k +: 8]);
            for (int i = 0; i < 3; i++)
                partial[i] <= 18'(product[3*i]) + 18'(product[3*i + 1]) + 18'(product[3*i + 2]);
            out_sums[k] <= 32'(partial[0]) + 32'(partial[1]) + 32'(partial[2]);
        end
    end
endmodule
