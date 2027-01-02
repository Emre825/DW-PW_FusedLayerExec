// The accelerator: controller, buffers, systolic array, depthwise engine and a post-processing
// unit for each engine. It runs the pointwise, depthwise and fused jobs of the fusion pass from
// memory to memory (see controller.sv).
//
// Ports, valid/ready: the job port, which takes a descriptor as five 64-bit words; memory read
// requests; memory writes. Read responses come back in the order of the requests and have no
// ready: the accelerator always takes them. rd_stream names what a read is for (0 weights,
// 1 parameters, 2 input, 3 skip), so that the memory model can count bytes by kind.
//
// Buffers, sized for the MobileNetV2 blocks run in RTL (ROADMAP.md, "RTL sizing"). Rows are counted for
// the widest block; jobs run in tiles of TILE_ROWS output rows (T below):
//   weights        WEIGHT_WORDS words, block RAM      the late block's project layer, 960 -> 320
//   dw weights     DW_WEIGHT_WORDS words, block RAM   the late block's depthwise layer, 960 channels
//   parameters     PARAM_ROWS rows of 8 records       the late block's 960 expand and depthwise
//                  for each engine, LUTRAM, read in   channels
//                  the cycle of its address
//   line buffer    3 slots of SLOT_ROWS rows of       the early block, 56 pixels x 144 channels: the
//                  ROW_WORDS words, block RAM         T + 2 input rows of a depthwise tile, or the T
//                                                     of a pointwise one
//   skip tile      T rows of SKIP_WORDS words,        the early block, 56 pixels x 24 channels
//                  LUTRAM, read in the cycle of
//                  its address
//   output tile    T rows of ROW_WORDS words,         the early block, 56 pixels x 144 channels;
//                  block RAM                          written by the array's post-processing unit
//   fusion buffer  FUSION_BANKS banks of T rows of    the early block, 56 pixels x 144 channels;
//                  ROW_WORDS words, block RAM         written by the depthwise engine's unit, read
//                                                     by the array (fused) or the write engine
// With FUSION_BANKS = 0 there is no fusion buffer, and no fused mode: both engines' units write the output
// tile, as a job then runs only one of them.
module accelerator #(
    parameter int TILE_ROWS = 1,          // output rows of a tile
    parameter int PIXELS = 56,
    parameter int WEIGHT_WORDS = 38400,   // 307,200 bytes
    parameter int DW_WEIGHT_WORDS = 1080, // 8,640 bytes
    parameter int ROW_WORDS = 1024,       // 8,192 bytes
    parameter int SKIP_WORDS = 168,       // 1,344 bytes
    parameter int PARAM_ROWS = 120,
    parameter int FUSION_BANKS = 2        // 1 or 2, or 0 for an accelerator without the fused mode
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
    localparam int SLOT_ROWS = (TILE_ROWS + 4) / 3;  // (TILE_ROWS + 2) / 3, rounded up
    localparam int SLOT_WORDS = SLOT_ROWS * ROW_WORDS;
    localparam int TILE_WORDS = TILE_ROWS * ROW_WORDS;
    localparam int PIXEL_BITS = $clog2(TILE_ROWS * PIXELS);
    localparam int WEIGHT_BITS = $clog2(WEIGHT_WORDS);
    localparam int DW_WEIGHT_BITS = $clog2(DW_WEIGHT_WORDS);
    localparam int SLOT_BITS = $clog2(SLOT_WORDS);
    localparam int TILE_BITS = $clog2(TILE_WORDS);
    localparam int SKIP_BITS = $clog2(TILE_ROWS * SKIP_WORDS);
    localparam int GROUP_BITS = $clog2(PARAM_ROWS);

    // The controller's other ports, connected by name (.*)
    logic weight_we, dw_weight_we, param_we, dw_param_we, skip_we;
    logic [15:0] load_index;
    logic [2:0] line_we;
    logic [SLOT_BITS-1:0] line_waddr;
    logic [2:0][SLOT_BITS-1:0] line_raddr;
    logic [TILE_BITS-1:0] output_waddr, output_raddr, fusion_waddr, fusion_raddr;
    logic fused, fill_ready, fusion_fill_done, fusion_drain_done;
    logic feed_valid, feed_weight, feed_first, feed_last;
    logic [WEIGHT_BITS-1:0] weight_raddr;
    logic [PIXEL_BITS-1:0] feed_pixel;
    logic dw_feed_valid, dw_feed_weight, dw_feed_first, dw_feed_pad, dw_feed_emit;
    logic [DW_WEIGHT_BITS-1:0] dw_weight_raddr;
    logic [1:0] line_slot;
    logic [2:0] pad_rows;
    logic sums_valid, post_valid, dw_sums_valid, dw_post_valid;
    logic [GROUP_BITS-1:0] param_raddr, dw_param_raddr;
    logic [SKIP_BITS-1:0] skip_raddr;
    logic [63:0] output_rdata, fusion_rdata;
    logic residual;
    logic [7:0] z_out, z_skip, z_pad, z_dw;
    logic [14:0] skip_mult;
    logic [5:0] skip_shift;

    controller #(
        .TILE_ROWS(TILE_ROWS), .PIXELS(PIXELS), .WEIGHT_WORDS(WEIGHT_WORDS), .DW_WEIGHT_WORDS(DW_WEIGHT_WORDS),
        .ROW_WORDS(ROW_WORDS), .SKIP_WORDS(SKIP_WORDS), .PARAM_ROWS(PARAM_ROWS),
        .FUSION_BANKS(FUSION_BANKS)
    ) controller (.*);

    // Block RAM buffers. The read responses are written at their index in the transfer.
    logic [63:0] weight_rdata, dw_weight_rdata, post_data, dw_post_data;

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

    ram #(.WIDTH(64), .DEPTH(DW_WEIGHT_WORDS)) dw_weights (
        .clk, .we(dw_weight_we), .waddr(load_index[DW_WEIGHT_BITS-1:0]), .wdata(rsp_data),
        .raddr(dw_weight_raddr), .rdata(dw_weight_rdata));

    // Line buffer: three slots, which supply the three rows of a window in the same cycle. The slot of the
    // row being read waits a cycle for the words.
    logic [63:0] line_rdata [3];
    logic [1:0] line_slot_read;

    always_ff @(posedge clk) line_slot_read <= line_slot;

    for (genvar s = 0; s < 3; s++) begin : lines
        ram #(.WIDTH(64), .DEPTH(SLOT_WORDS)) slot (
            .clk, .we(line_we[s]), .waddr(line_waddr), .wdata(rsp_data),
            .raddr(line_raddr[s]), .rdata(line_rdata[s]));
    end

    // Output tile, of the array; without a fusion buffer, of the depthwise engine too
    logic output_we;
    logic [TILE_BITS-1:0] output_at;
    logic [63:0] output_wdata;

    ram #(.WIDTH(64), .DEPTH(TILE_WORDS)) outputs (
        .clk, .we(output_we), .waddr(output_at), .wdata(output_wdata),
        .raddr(output_raddr), .rdata(output_rdata));

    // Fusion buffer: the depthwise engine's output tiles, read by the array in a fused job and by the
    // write engine in a depthwise job. Only the depthwise engine waits for its flag: by the
    // controller's schedule, a tile is always complete when its reads start.
    logic drain_ready;

    if (FUSION_BANKS != 0) begin : fusion_path
        assign output_we = post_valid;
        assign output_at = output_waddr;
        assign output_wdata = post_data;

        fusion_buffer #(.BANKS(FUSION_BANKS), .WORDS(TILE_WORDS)) fusion (
            .clk, .rst,
            .fill_ready, .we(dw_post_valid), .waddr(fusion_waddr), .wdata(dw_post_data), .fill_done(fusion_fill_done),
            .drain_ready, .raddr(fusion_raddr), .rdata(fusion_rdata), .drain_done(fusion_drain_done));
    end else begin : no_fusion_path
        assign output_we = post_valid || dw_post_valid;
        assign output_at = dw_post_valid ? fusion_waddr : output_waddr;
        assign output_wdata = dw_post_valid ? dw_post_data : post_data;
        assign fusion_rdata = output_rdata;
        assign fill_ready = 1'b1;
        assign drain_ready = 1'b1;

        /* verilator lint_off UNUSEDSIGNAL */
        logic unused;
        assign unused = &{fusion_fill_done, fusion_drain_done, fusion_raddr};
        /* verilator lint_on UNUSEDSIGNAL */
    end

`ifndef SYNTHESIS
    always_ff @(posedge clk)
        if (!rst && fused && feed_valid && !drain_ready) $fatal(1, "accelerator: the array reads an empty bank");
`endif

    // Parameter buffers, one per engine
    logic [7:0][63:0] params, dw_params;

    param_buffer #(.ROWS(PARAM_ROWS)) pw_params (
        .clk, .we(param_we), .index(load_index[GROUP_BITS+2:0]), .wdata(rsp_data),
        .raddr(param_raddr), .rdata(params));
    param_buffer #(.ROWS(PARAM_ROWS)) dw_param_buffer (
        .clk, .we(dw_param_we), .index(load_index[GROUP_BITS+2:0]), .wdata(rsp_data),
        .raddr(dw_param_raddr), .rdata(dw_params));

    // Skip tile
    logic [63:0] skip_mem [TILE_ROWS * SKIP_WORDS];
    logic [63:0] skip_word;

    always_ff @(posedge clk)
        if (skip_we) skip_mem[load_index[SKIP_BITS-1:0]] <= rsp_data;
    assign skip_word = skip_mem[skip_raddr];

    // Array input: the controls wait one cycle for the word read from the buffers.
    logic in_valid, in_weight, in_first, in_last;
    logic [PIXEL_BITS-1:0] in_pixel;
    logic [63:0] in_data;
    logic [7:0][31:0] sums;

    delay #(.WIDTH(4 + PIXEL_BITS), .CYCLES(1)) feed (
        .clk, .rst,
        .in({feed_valid, feed_weight, feed_first, feed_last, feed_pixel}),
        .out({in_valid, in_weight, in_first, in_last, in_pixel}));
    assign in_data = fused ? fusion_rdata : line_rdata[line_slot_read];

    systolic_array #(.PIXELS(TILE_ROWS * PIXELS)) array (
        .clk, .rst,
        .in_valid, .in_weight, .in_tile(weight_rdata), .in_data, .in_pixel, .in_first, .in_last,
        .out_valid(sums_valid), .out_sums(sums));

    postprocess post (
        .clk, .rst,
        .in_valid(sums_valid), .in_sums(sums), .in_params(params), .in_skip(skip_word),
        .residual, .z_out, .z_skip, .skip_mult, .skip_shift,
        .out_valid(post_valid), .out_data(post_data));

    // Depthwise engine input: the controls wait one cycle for the words read from the buffers. The
    // slots hold the window's rows in turn: the top row is in slot line_slot, the next ones follow.
    logic dw_in_valid, dw_in_weight, dw_in_first, dw_in_pad, dw_in_emit;
    logic [2:0] dw_in_pad_rows;
    logic [2:0][63:0] window_rows;
    logic [7:0][31:0] dw_sums;

    delay #(.WIDTH(8), .CYCLES(1)) dw_feed (
        .clk, .rst,
        .in({dw_feed_valid, dw_feed_weight, dw_feed_first, dw_feed_pad, dw_feed_emit, pad_rows}),
        .out({dw_in_valid, dw_in_weight, dw_in_first, dw_in_pad, dw_in_emit, dw_in_pad_rows}));

    always_comb
        for (int i = 0; i < 3; i++) window_rows[i] = line_rdata[(32'(line_slot_read) + i) % 3];

    depthwise dw_engine (
        .clk, .rst,
        .in_valid(dw_in_valid), .in_weight(dw_in_weight), .in_tap(dw_weight_rdata), .in_rows(window_rows),
        .in_first(dw_in_first), .in_pad_column(dw_in_pad), .in_pad_row(dw_in_pad_rows), .in_emit(dw_in_emit),
        .z_pad, .out_valid(dw_sums_valid), .out_sums(dw_sums));

    // A depthwise layer has no residual: the skip inputs are tied off, and synthesis removes them.
    postprocess dw_post (
        .clk, .rst,
        .in_valid(dw_sums_valid), .in_sums(dw_sums), .in_params(dw_params), .in_skip('0),
        .residual(1'b0), .z_out(z_dw), .z_skip('0), .skip_mult('0), .skip_shift('0),
        .out_valid(dw_post_valid), .out_data(dw_post_data));
endmodule
