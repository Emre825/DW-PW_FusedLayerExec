// Simple dual-port memory with one write port and one read port, in the template from which
// synthesis infers block RAM: the read is registered, so rdata holds the word at raddr one cycle
// after the address.
//
// Synthesis builds a memory as deep as the next power of two. A depth that is not a power of two is
// therefore split: the largest power of two below it, and a second memory for the words above, which
// is split again if need be. The top address bit tells the two apart. Up to 512 words there is nothing
// to save, as they take one block of 512 x 72 bits.
module ram #(
    parameter int WIDTH = 64,
    parameter int DEPTH = 1024
) (
    input logic clk,
    input logic we,
    input logic [$clog2(DEPTH)-1:0] waddr,
    input logic [WIDTH-1:0] wdata,
    input logic [$clog2(DEPTH)-1:0] raddr,
    output logic [WIDTH-1:0] rdata
);
    localparam int BITS = $clog2(DEPTH);

    if (DEPTH == 2 ** BITS || DEPTH <= 512) begin : whole
        logic [WIDTH-1:0] mem [DEPTH];

        always_ff @(posedge clk) begin
            if (we) mem[waddr] <= wdata;
            rdata <= mem[raddr];
        end
    end else begin : split
        localparam int LOW = 2 ** (BITS - 1);
        localparam int HIGH_BITS = $clog2(DEPTH - LOW);
        logic [WIDTH-1:0] low_rdata, high_rdata;
        logic read_high;                     // the part of a read, kept until its word comes out

        ram #(.WIDTH(WIDTH), .DEPTH(LOW)) low (
            .clk, .we(we && !waddr[BITS-1]), .waddr(waddr[BITS-2:0]), .wdata,
            .raddr(raddr[BITS-2:0]), .rdata(low_rdata));
        ram #(.WIDTH(WIDTH), .DEPTH(DEPTH - LOW)) high (
            .clk, .we(we && waddr[BITS-1]), .waddr(waddr[HIGH_BITS-1:0]), .wdata,
            .raddr(raddr[HIGH_BITS-1:0]), .rdata(high_rdata));

        always_ff @(posedge clk) read_high <= raddr[BITS-1];
        assign rdata = read_high ? high_rdata : low_rdata;
    end
endmodule
