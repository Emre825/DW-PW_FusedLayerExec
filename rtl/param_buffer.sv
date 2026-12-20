// Parameter buffer of one engine: ROWS rows of 8 parameter words, in LUTRAM, a whole row read in
// the cycle of its address. Lane j of row g holds the record of output channel 8g + j. Records
// come in channel order, so a record's index in its transfer is its row (bits 3 and up) and its
// lane (bits 2..0).
module param_buffer #(
    parameter int ROWS = 120,
    localparam int ROW_BITS = $clog2(ROWS)
) (
    input logic clk,
    input logic we,
    input logic [ROW_BITS+2:0] index,
    input logic [63:0] wdata,
    input logic [ROW_BITS-1:0] raddr,
    output logic [7:0][63:0] rdata      // lane j in bits 64j+63..64j
);
    for (genvar j = 0; j < 8; j++) begin : lanes
        logic [63:0] mem [ROWS];

        always_ff @(posedge clk)
            if (we && index[2:0] == 3'(j)) mem[index[ROW_BITS+2:3]] <= wdata;
        assign rdata[j] = mem[raddr];
    end
endmodule
