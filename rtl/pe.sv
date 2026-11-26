// One processing element of the weight-stationary systolic array.
//
// The PE holds one int8 weight. Every cycle it passes its activation to the right and adds
// activation x weight to the partial sum from above, passing the result down. Both outputs are
// registered, so the neighbours see them one cycle later.
module pe (
    input logic clk,
    input logic w_load,   // replace the weight with w_in at this clock edge
    input logic signed [7:0] w_in,
    input logic signed [7:0] a_in,       // activation from the left
    input logic signed [31:0] psum_in,   // partial sum from above
    output logic signed [7:0] a_out,     // activation to the right
    output logic signed [31:0] psum_out  // partial sum downward
);
    logic signed [7:0] w;
    logic signed [15:0] product;

    assign product = 16'(a_in) * 16'(w);

    always_ff @(posedge clk) begin
        if (w_load) w <= w_in;
        a_out <= a_in;
        psum_out <= psum_in + 32'(product);
    end
endmodule
