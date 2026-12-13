// Post-processing unit: the eight int32 sums of a pixel to one int8 activation word, with the
// arithmetic of sw/reference.py (postprocess). Lane j handles output channel j of the group:
//
//   y = requantize(sum + bias, mult, shift) + z_out
//   y += requantize(skip - z_skip, skip_mult, skip_shift)  (residual jobs only)
//   out = y saturated to [-128, 127]                       (which is also ReLU6)
//
// where requantize(v, m, s) = (v * m + 2^(s-1)) >> s with an arithmetic shift, so ties round up.
//
// Input: in every cycle in which in_valid is high, the sums of one pixel, the parameter words of
// their eight output channels and, in residual jobs, the skip tensor's word of the same pixel and
// channels, in the formats of sw/fusion.py. The unit stores no parameters, so the output group
// may change on any cycle. The job constants (residual to skip_shift) must not change from a
// job's first input to its last output.
//
// Output: the activation word, 4 cycles after the input.
//
// Pipeline: 1. sum + bias and skip - z_skip; 2. the products; 3. rounding and shift; 4. z_out and
// the skip term added, then the saturation. The widths cover the reference model's full ranges:
// |sum + bias| < 2^31, multipliers below 2^15, shifts from 1 to 47.
module postprocess (
    input logic clk,
    input logic rst,
    input logic in_valid,
    input logic [7:0][31:0] in_sums,     // output channel j in bits 32j+31..32j
    /* verilator lint_off UNUSEDSIGNAL */  // the multiplier and shift fields have unused high bits
    input logic [7:0][63:0] in_params,   // parameter word of output channel j in bits 64j+63..64j
    /* verilator lint_on UNUSEDSIGNAL */
    input logic [63:0] in_skip,          // skip tensor word: output channel j in byte j
    input logic residual,                // job constants
    input logic signed [7:0] z_out,
    input logic signed [7:0] z_skip,
    input logic [14:0] skip_mult,
    input logic [5:0] skip_shift,
    output logic out_valid,
    output logic [63:0] out_data         // activation word: output channel j in byte j
);
    localparam int LATENCY = 4;

    // (product + 2^(shift - 1)) >> shift. |product| < 2^46, so the sum fits in 48 bits.
    function automatic logic signed [47:0] round_shift(logic signed [47:0] product, logic [5:0] shift);
        logic signed [47:0] half;
        half = 48'(1) << (shift - 6'd1);
        return (product + half) >>> shift;
    endfunction

    delay #(.WIDTH(1), .CYCLES(LATENCY)) valid (.clk, .rst, .in(in_valid), .out(out_valid));

    for (genvar j = 0; j < 8; j++) begin : lanes
        logic signed [31:0] acc;           // stage 1: sum + bias
        logic signed [15:0] mult;          // the multiplier, as a positive signed number
        logic [5:0] shift_1;
        logic signed [8:0] skip;           // skip - z_skip
        logic signed [47:0] product;       // stage 2
        logic signed [23:0] skip_product;
        logic [5:0] shift_2;
        logic signed [47:0] scaled;        // stage 3
        logic signed [23:0] skip_scaled;
        logic signed [48:0] y;             // stage 4, before the saturation
        logic [7:0] result;

        always_ff @(posedge clk) begin
            acc <= in_sums[j] + in_params[j][31:0];
            mult <= {1'b0, in_params[j][46:32]};
            shift_1 <= in_params[j][53:48];
            skip <= 9'(signed'(in_skip[8*j +: 8])) - 9'(z_skip);

            product <= 48'(acc) * 48'(mult);
            skip_product <= 24'(skip) * 24'(signed'({1'b0, skip_mult}));
            shift_2 <= shift_1;

            scaled <= round_shift(product, shift_2);
            skip_scaled <= 24'(round_shift(48'(skip_product), skip_shift));
        end

        assign y = 49'(scaled) + 49'(z_out) + (residual ? 49'(skip_scaled) : 49'sd0);

        always_ff @(posedge clk)
            result <= y > 49'sd127 ? 8'h7f : y < -49'sd128 ? 8'h80 : y[7:0];

        assign out_data[8*j +: 8] = result;
    end
endmodule
