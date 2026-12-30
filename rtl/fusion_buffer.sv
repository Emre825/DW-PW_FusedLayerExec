// Fusion buffer: BANKS banks of WORDS 64-bit words between the depthwise engine and the systolic
// array. A bank holds one tile of the depthwise output, in the order of the memory images (row,
// pixel, then channel group). The buffer knows nothing of rows, pixels
// or groups; the controller supplies the addresses.
//
// The banks go from the fill side to the drain side and back, one tile at a time, like the entries
// of a FIFO of BANKS tiles:
//   - fill side: while fill_ready is high, the fill bank is free, and the words of a tile may be
//     written into it at any address, in any order. fill_done, in the cycle of the tile's last
//     write or later, hands the bank to the drain side, and the fill side moves to the next bank.
//   - drain side: while drain_ready is high, the drain bank holds a complete tile, which may be read
//     at any address, any number of times: rdata holds the word at raddr one cycle after the
//     address. drain_done, in the cycle of the last read or later, frees the bank, and the drain
//     side moves to the next bank.
// With one bank the two sides take turns; with two, the fill side may be one tile ahead. A side
// does not stop in the middle of a tile: the engines have no backpressure, so the controller
// checks the flag before it starts one.
//
// Each bank is a memory of its own, so WORDS need not be a power of two. The reads are registered, as
// in block RAM, so a read in the cycle after fill_done already sees the tile's last word, and the
// bank of a read is kept for that cycle.
module fusion_buffer #(
    parameter int BANKS = 2,             // 1 or 2
    parameter int WORDS = 1024,          // per bank
    localparam int ADDR_BITS = $clog2(WORDS)
) (
    input logic clk,
    input logic rst,
    // Fill side
    output logic fill_ready,
    input logic we,
    input logic [ADDR_BITS-1:0] waddr,
    input logic [63:0] wdata,
    input logic fill_done,
    // Drain side
    output logic drain_ready,
    input logic [ADDR_BITS-1:0] raddr,
    output logic [63:0] rdata,
    input logic drain_done
);
    if (BANKS != 1 && BANKS != 2) begin : check
        $error("fusion_buffer: BANKS must be 1 or 2");
    end

    logic fill_bank, drain_bank;         // the bank of each side; always 0 with one bank
    logic [1:0] full;                    // banks holding a complete tile

    assign fill_ready = full != 2'(BANKS);
    assign drain_ready = full != 2'd0;

    always_ff @(posedge clk)
        if (rst) begin
            fill_bank <= 1'b0;
            drain_bank <= 1'b0;
            full <= '0;
        end else begin
            if (fill_done) fill_bank <= BANKS == 2 && !fill_bank;
            if (drain_done) drain_bank <= BANKS == 2 && !drain_bank;
            full <= full + 2'(fill_done) - 2'(drain_done);
        end

    logic [63:0] bank_rdata [2];
    logic read_bank;

    always_ff @(posedge clk) read_bank <= drain_bank;
    assign rdata = bank_rdata[read_bank];

    for (genvar b = 0; b < 2; b++) begin : banks
        if (b < BANKS) begin : used
            ram #(.WIDTH(64), .DEPTH(WORDS)) bank (
                .clk, .we(we && fill_bank == 1'(b)), .waddr, .wdata, .raddr, .rdata(bank_rdata[b]));
        end else begin : unused
            assign bank_rdata[b] = '0;
        end
    end

`ifndef SYNTHESIS
    // The controller must keep to the hand-off: a side uses a bank only while it holds it.
    always_ff @(posedge clk)
        if (!rst) begin
            if ((we || fill_done) && !fill_ready) $fatal(1, "fusion_buffer: a write while no bank is free");
            if (drain_done && !drain_ready) $fatal(1, "fusion_buffer: drain_done while no bank is full");
        end
`endif
endmodule
