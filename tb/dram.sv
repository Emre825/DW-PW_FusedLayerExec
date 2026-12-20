// DRAM model for simulation (not synthesized): WORDS words of 64 bits; a read port that answers
// each request LATENCY cycles after it, in order; a write port; both valid/ready. It counts the
// bytes it reads, by the stream named with each request, and the bytes it writes.
//
// Plusargs:
//   +dram=<file>  load the memory with $readmemh: the images of sw/fusion.py, each after its
//                 @address. Every other word holds POISON, so that a word read before it was
//                 written, or an output never written, stands out.
//   +dump=<file>  where a pulse on `dump` writes the whole memory, with $writememh.
//   +stall=<n>    in every cycle, each port refuses requests with probability n/256 (default 0),
//                 following a fixed pseudo-random sequence.
module dram #(
    parameter int WORDS = 1 << 18,  // 2 MiB
    parameter int LATENCY = 32      // cycles from a read request to its response
) (
    input logic clk,
    input logic rst,
    input logic rd_valid,
    output logic rd_ready,
    input logic [31:0] rd_addr,
    input logic [1:0] rd_stream,
    output logic rsp_valid,
    output logic [63:0] rsp_data,
    input logic wr_valid,
    output logic wr_ready,
    input logic [31:0] wr_addr,
    input logic [63:0] wr_data,
    input logic dump,
    output logic [3:0][63:0] read_bytes,  // by stream
    output logic [63:0] write_bytes
);
    localparam logic [63:0] POISON = 64'hdead_beef_dead_beef;
    localparam int ADDR_BITS = $clog2(WORDS);

    logic [63:0] mem [WORDS];
    string dump_file = "dram.hex";
    int stall = 0;
    logic [31:0] random;  // xorshift32

    function automatic logic [31:0] xorshift(logic [31:0] x);
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        return x;
    endfunction

    initial begin
        string file;
        for (int i = 0; i < WORDS; i++) mem[i] = POISON;
        if ($value$plusargs("dram=%s", file)) $readmemh(file, mem);
        void'($value$plusargs("dump=%s", dump_file));
        void'($value$plusargs("stall=%d", stall));
    end

    logic read, write;
    assign read = rd_valid && rd_ready;
    assign write = wr_valid && wr_ready;

    delay #(.WIDTH(65), .CYCLES(LATENCY)) responses (
        .clk, .rst, .in({read, mem[rd_addr[ADDR_BITS-1:0]]}), .out({rsp_valid, rsp_data}));

    always @(posedge clk) begin
        if (read && rd_addr >= WORDS) $fatal(1, "dram: read of word %0d", rd_addr);
        if (write && wr_addr >= WORDS) $fatal(1, "dram: write of word %0d", wr_addr);
        if (write) mem[wr_addr[ADDR_BITS-1:0]] <= wr_data;
        if (rst) begin
            read_bytes <= '0;
            write_bytes <= '0;
            random <= 32'h2545_f491;
        end else begin
            if (read) read_bytes[rd_stream] <= read_bytes[rd_stream] + 64'd8;
            if (write) write_bytes <= write_bytes + 64'd8;
            random <= xorshift(random);
        end
        rd_ready <= int'(random[7:0]) >= stall;
        wr_ready <= int'(random[15:8]) >= stall;
        if (dump) $writememh(dump_file, mem);
    end
endmodule
