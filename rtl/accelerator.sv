// The accelerator: controller, buffers, systolic array and post-processing unit. It runs the
// pointwise jobs of the fusion pass from memory to memory (see controller.sv).
//
// Ports, valid/ready: the job port, which takes a descriptor as five 64-bit words; memory read
// requests; memory writes. Read responses come back in the order of the requests and have no
// ready: the accelerator always takes them. rd_stream names what a read is for (0 weights,
// 1 parameters, 2 input, 3 skip), so that the memory model can count bytes by kind.
//
// Buffers, sized for the MobileNetV2 blocks run in RTL (ROADMAP.md, "RTL sizing"):
//   weights      WEIGHT_WORDS words, block RAM      the late block's project layer, 960 -> 320
//   parameters   PARAM_ROWS rows of 8 records,      the late block's expand layer, 960 outputs;
//                LUTRAM, read in the cycle of its address
//   input row    ROW_WORDS words, block RAM         the early block, 56 pixels x 144 channels
//   skip row     SKIP_WORDS words, LUTRAM,          the early block, 56 pixels x 24 channels
//                read in the cycle of its address
//   output row   ROW_WORDS words, block RAM         the early block, 56 pixels x 144 channels
module accelerator #(
    parameter int PIXELS = 56,
    parameter int WEIGHT_WORDS = 38400,  // 307,200 bytes
    parameter int ROW_WORDS = 1024,      // 8,192 bytes
    parameter int SKIP_WORDS = 168,      // 1,344 bytes
    parameter int PARAM_ROWS = 120
) (
    input logic clk,
    input logic rst,
    input logic job_valid,
    output logic job_ready,
    input logic [63:0] job_data,
    output logic busy,
    output logic rd_valid,
    input logic rd_ready,
    output logic [31:0] rd_addr,
    output logic [1:0] rd_stream,
    input logic rsp_valid,
    input logic [63:0] rsp_data,
    output logic wr_valid,
    input logic wr_ready,
    output logic [31:0] wr_addr,
    output logic [63:0] wr_data
);
    localparam int PIXEL_BITS = $clog2(PIXELS);
    localparam int WEIGHT_BITS = $clog2(WEIGHT_WORDS);
    localparam int ROW_BITS = $clog2(ROW_WORDS);
    localparam int SKIP_BITS = $clog2(SKIP_WORDS);
    localparam int GROUP_BITS = $clog2(PARAM_ROWS);

    // The controller's other ports, connected by name (.*)
    logic weight_we, param_we, input_we, skip_we;
    logic [15:0] load_index;
    logic feed_valid, feed_weight, feed_first, feed_last;
    logic [WEIGHT_BITS-1:0] weight_raddr;
    logic [ROW_BITS-1:0] input_raddr, output_waddr, output_raddr;
    logic [PIXEL_BITS-1:0] feed_pixel;
    logic sums_valid, post_valid;
    logic [GROUP_BITS-1:0] param_raddr;
    logic [SKIP_BITS-1:0] skip_raddr;
    logic [63:0] output_rdata;
    logic residual;
    logic [7:0] z_out, z_skip;
    logic [14:0] skip_mult;
    logic [5:0] skip_shift;

    controller #(
        .PIXELS(PIXELS), .WEIGHT_WORDS(WEIGHT_WORDS), .ROW_WORDS(ROW_WORDS), .SKIP_WORDS(SKIP_WORDS),
        .PARAM_ROWS(PARAM_ROWS)
    ) controller (.*);

    // Block RAM buffers. The read responses are written at their index in the transfer.
    logic [63:0] weight_rdata, input_rdata, post_data;

    // The weight buffer is banks of 4,096 words. As one memory of 38,400 words, synthesis builds
    // it 65,536 words deep, in 128 BRAM36 instead of 75. The bank of a read is kept for a cycle,
    // until its word comes out.
    localparam int BANK_BITS = 12;
    localparam int BANKS = (WEIGHT_WORDS + 2 ** BANK_BITS - 1) / 2 ** BANK_BITS;
    logic [63:0] bank_rdata [BANKS];
    logic [WEIGHT_BITS-BANK_BITS-1:0] read_bank;

    always_ff @(posedge clk) read_bank <= weight_raddr[WEIGHT_BITS-1:BANK_BITS];
    assign weight_rdata = bank_rdata[read_bank];

    for (genvar b = 0; b < BANKS; b++) begin : weights
        ram #(.WIDTH(64), .DEPTH(2 ** BANK_BITS)) bank (
            .clk, .we(weight_we && load_index[WEIGHT_BITS-1:BANK_BITS] == (WEIGHT_BITS-BANK_BITS)'(b)),
            .waddr(load_index[BANK_BITS-1:0]), .wdata(rsp_data),
            .raddr(weight_raddr[BANK_BITS-1:0]), .rdata(bank_rdata[b]));
    end

    ram #(.WIDTH(64), .DEPTH(ROW_WORDS)) inputs (
        .clk, .we(input_we), .waddr(load_index[ROW_BITS-1:0]), .wdata(rsp_data),
        .raddr(input_raddr), .rdata(input_rdata));
    ram #(.WIDTH(64), .DEPTH(ROW_WORDS)) outputs (
        .clk, .we(post_valid), .waddr(output_waddr), .wdata(post_data),
        .raddr(output_raddr), .rdata(output_rdata));

    // Parameter buffer: lane j of row g holds the record of output channel 8g + j. Records come
    // in channel order, so a record's index in its transfer is its row and lane.
    logic [7:0][63:0] params;

    for (genvar j = 0; j < 8; j++) begin : param_lanes
        logic [63:0] mem [PARAM_ROWS];

        always_ff @(posedge clk)
            if (param_we && load_index[2:0] == 3'(j)) mem[load_index[3 +: GROUP_BITS]] <= rsp_data;
        assign params[j] = mem[param_raddr];
    end

    // Skip row
    logic [63:0] skip_mem [SKIP_WORDS];
    logic [63:0] skip_word;

    always_ff @(posedge clk)
        if (skip_we) skip_mem[load_index[SKIP_BITS-1:0]] <= rsp_data;
    assign skip_word = skip_mem[skip_raddr];

    // Array input: the controls wait one cycle for the word read from the buffers.
    logic in_valid, in_weight, in_first, in_last;
    logic [PIXEL_BITS-1:0] in_pixel;
    logic [7:0][31:0] sums;

    delay #(.WIDTH(4 + PIXEL_BITS), .CYCLES(1)) feed (
        .clk, .rst,
        .in({feed_valid, feed_weight, feed_first, feed_last, feed_pixel}),
        .out({in_valid, in_weight, in_first, in_last, in_pixel}));

    systolic_array #(.PIXELS(PIXELS)) array (
        .clk, .rst,
        .in_valid, .in_weight, .in_data(in_weight ? weight_rdata : input_rdata), .in_pixel, .in_first, .in_last,
        .out_valid(sums_valid), .out_sums(sums));

    postprocess post (
        .clk, .rst,
        .in_valid(sums_valid), .in_sums(sums), .in_params(params), .in_skip(skip_word),
        .residual, .z_out, .z_skip, .skip_mult, .skip_shift,
        .out_valid(post_valid), .out_data(post_data));
endmodule
