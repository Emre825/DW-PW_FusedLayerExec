// Write engine: copies `count` words from a buffer, from buffer address 0 up, to the memory, from
// memory address `base` up, one word per cycle while the memory is ready.
//
// The buffer is block RAM, so a word comes out one cycle after its address. When the memory
// refuses a word (wr_ready low), the word read after it is already on its way and has nowhere to
// go, so the engine holds up to two words: the one on the write port and a spare (skid) slot. It
// reads a word only if there will be room for it.
//
// `active` must stay high, and `base` and `count` constant, from the first cycle of a transfer to
// the cycle of `done`, in which the memory accepts the last word. `count` must not be 0.
module dram_writer #(
    parameter int WORDS = 1024  // buffer size
) (
    input logic clk,
    input logic rst,
    input logic active,
    input logic [31:0] base,
    input logic [$clog2(WORDS+1)-1:0] count,
    output logic done,
    output logic [$clog2(WORDS)-1:0] raddr,  // the buffer's read port
    input logic [63:0] rdata,
    output logic wr_valid,                    // the memory's write port
    input logic wr_ready,
    output logic [31:0] wr_addr,
    output logic [63:0] wr_data
);
    localparam int ADDR_BITS = $clog2(WORDS);
    localparam int COUNT_BITS = $clog2(WORDS + 1);

    logic [COUNT_BITS-1:0] read_count, sent;  // words read from the buffer, words written
    logic pending;                            // a word was read in the previous cycle: it is on rdata
    logic [63:0] slot [2];                    // slot[0] is on the write port
    logic [1:0] held;                         // words in the slots
    logic pop, read, free;

    assign wr_valid = held != 2'd0;
    assign wr_data = slot[0];
    assign wr_addr = base + 32'(sent);
    assign pop = wr_valid && wr_ready;
    assign done = pop && sent == count - 1'b1;
    // Read if the word will find room: the words held and pending, less the one leaving now, are
    // at most one. So held + pending never exceeds two.
    assign read = active && read_count != count && 3'(held) + 3'(pending) - 3'(pop) <= 3'd1;
    assign raddr = read_count[ADDR_BITS-1:0];
    assign free = 1'(held - 2'(pop));         // the slot an arriving word goes to

    always_ff @(posedge clk) begin
        pending <= !rst && read;
        if (rst || done) begin
            read_count <= '0;
            sent <= '0;
        end else begin
            if (read) read_count <= read_count + 1'b1;
            if (pop) sent <= sent + 1'b1;
        end
        held <= rst ? 2'd0 : held + 2'(pending) - 2'(pop);
        // A word leaving moves the spare up; an arriving word goes to the first free slot.
        if (pop) slot[0] <= slot[1];
        if (pending) slot[free] <= rdata;
    end
endmodule
