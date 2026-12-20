// Simple dual-port memory with one write port and one read port, in the template from which
// synthesis infers block RAM: the read is registered, so rdata holds the word at raddr one cycle
// after the address.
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
    logic [WIDTH-1:0] mem [DEPTH];

    always_ff @(posedge clk) begin
        if (we) mem[waddr] <= wdata;
        rdata <= mem[raddr];
    end
endmodule
