// Controller: runs the jobs of the fusion pass (sw/fusion.py). This version runs pointwise jobs
// (mode PW); depthwise and fused jobs come with Steps 8 and 10.
//
// Job port: a descriptor is five 64-bit words in the layout of sw/fusion.py (Job, WIDTHS),
// accepted while the accelerator is idle (job_ready). The job starts after the fifth word, and
// busy stays high until it has finished.
//
// A pointwise job on an H x W input, with G_in = cin / 8 input and G_out = cout / 8 output groups:
//   1. load the weights (G_in * G_out * 8 words) and the parameter records (cout words);
//   2. for each row: load the input row (W * G_in words) and, in a residual job, the skip row
//      (W * G_out words); compute; store the output row (W * G_out words).
// Each phase finishes before the next one starts, and every word is read from or written to the
// memory exactly once: the traffic that the analytical model counts.
//
// Compute feeds the systolic array one word per cycle, with no idle cycle: for each output group
// og and each input group ig, the 8 words of tile (og, ig), then the row's W pixel words of input
// group ig. The weight buffer is read in order, and pixel p of input group ig is word p * G_in + ig
// of the input buffer (the memory's order: pixel, then group).
//
// The array's outputs come out in the order of their last passes: output group by output group,
// pixel by pixel. Two counters follow this order. At the array's output, the group selects the
// parameter row and the skip word (p * G_out + og) that go with each set of sums; at the
// post-processing unit's output, the same address is the word's place in the output buffer.
//
// Cycles from the cycle after the fifth descriptor word to the last cycle of busy, if the memory
// never stalls and answers each read L cycles after it:
//   (G_in * G_out * 8 + L) + (cout + L)
//   + H * ((W * G_in + L) + residual * (W * G_out + L) + G_out * G_in * (W + 8) + 21 + (W * G_out + 2))
// Loading n words takes n + L cycles. The last pixel word of a row is written to the output buffer
// 21 cycles after its address (1 cycle in the input buffer, 16 in the array, 4 in post-processing).
// Storing n words takes n + 2 cycles.
module controller #(
    parameter int PIXELS = 56,           // the widest row: the array's accumulator entries
    parameter int WEIGHT_WORDS = 38400,  // buffer sizes in 64-bit words
    parameter int ROW_WORDS = 1024,      // input and output rows
    parameter int SKIP_WORDS = 168,
    parameter int PARAM_ROWS = 120,      // parameter buffer: one row of 8 records per output group
    localparam int PIXEL_BITS = $clog2(PIXELS),
    localparam int WEIGHT_BITS = $clog2(WEIGHT_WORDS),
    localparam int ROW_BITS = $clog2(ROW_WORDS),
    localparam int SKIP_BITS = $clog2(SKIP_WORDS),
    localparam int GROUP_BITS = $clog2(PARAM_ROWS)
) (
    input logic clk,
    input logic rst,
    // Job port
    input logic job_valid,
    output logic job_ready,
    input logic [63:0] job_data,
    output logic busy,
    // Memory reads: requests, and their responses in order
    output logic rd_valid,
    input logic rd_ready,
    output logic [31:0] rd_addr,
    output logic [1:0] rd_stream,          // what is read: 0 weights, 1 parameters, 2 input, 3 skip
    input logic rsp_valid,
    // Memory writes, from the output buffer
    output logic wr_valid,
    input logic wr_ready,
    output logic [31:0] wr_addr,
    output logic [63:0] wr_data,
    // Read responses into the buffers: one write enable per buffer, and the word's index in its
    // transfer (for the parameter buffer: row in bits 3 and up, lane in bits 2..0)
    output logic weight_we,
    output logic param_we,
    output logic input_we,
    output logic skip_we,
    output logic [15:0] load_index,
    // Array input: the read addresses of the next word, with its controls
    output logic feed_valid,
    output logic feed_weight,
    output logic [WEIGHT_BITS-1:0] weight_raddr,
    output logic [ROW_BITS-1:0] input_raddr,
    output logic [PIXEL_BITS-1:0] feed_pixel,
    output logic feed_first,
    output logic feed_last,
    // Array output: the parameter row and the skip word of the sums of this cycle
    input logic sums_valid,
    output logic [GROUP_BITS-1:0] param_raddr,
    output logic [SKIP_BITS-1:0] skip_raddr,
    // Post-processing output: its place in the output buffer; and the buffer's read port
    input logic post_valid,
    output logic [ROW_BITS-1:0] output_waddr,
    output logic [ROW_BITS-1:0] output_raddr,
    input logic [63:0] output_rdata,
    // Job constants of the post-processing unit
    output logic residual,
    output logic [7:0] z_out,
    output logic [7:0] z_skip,
    output logic [14:0] skip_mult,
    output logic [5:0] skip_shift
);
    localparam int PW = 0;  // Job.mode
    localparam int ROW_COUNT_BITS = $clog2(ROW_WORDS + 1);

    // The descriptor: the fields of sw.fusion.Job, the first in the lowest bits.
    typedef struct packed {
        logic [31:0] param_addr, weight_addr, skip_addr, out_addr, in_addr, skip_mult;
        logic [7:0] skip_shift, z_skip, z_pw, z_dw, z_pad, residual, stride, mode;
        logic [15:0] cout, cin, win, hin;
    } job_t;

    typedef enum logic [2:0] {IDLE, WEIGHTS, PARAMS, INPUT, SKIP, COMPUTE, STORE} state_t;

    /* verilator lint_off UNUSEDSIGNAL */  // the depthwise fields and the high bits of some others
    job_t job;
    /* verilator lint_on UNUSEDSIGNAL */
    state_t state;
    logic [2:0] words;                       // descriptor words received
    logic [7:0] g_in, g_out;                 // groups of 8 input and output channels
    logic [15:0] n_weights, n_in, n_out;     // words of the weights, of an input row, of an output row
    logic [15:0] row;
    logic [31:0] in_row, skip_row, out_row;  // memory addresses of the current row
    job_t next;                              // the job with the word at the port shifted in

    assign g_in = job.cin[10:3];
    assign g_out = job.cout[10:3];
    assign next = {job_data, job[$bits(job_t)-1:64]};

    assign job_ready = state == IDLE;
    assign busy = state != IDLE;
    assign residual = job.residual[0];
    assign z_out = job.z_pw;
    assign z_skip = job.z_skip;
    assign skip_mult = job.skip_mult[14:0];
    assign skip_shift = job.skip_shift[5:0];

    // The word counts are products of descriptor fields that stay constant during a job, so they
    // are registers: multiplying in every cycle put the multipliers in the read engine's path. They
    // take the fifth word's job, and are ready in the job's first cycle.
    always_ff @(posedge clk)
        if (job_valid && job_ready) begin
            job <= next;
            n_weights <= 16'(next.cin[10:3]) * 16'(next.cout[10:3]) * 16'd8;
            n_in <= next.win * 16'(next.cin[10:3]);
            n_out <= next.win * 16'(next.cout[10:3]);
        end

    // Read engine: the transfer of the current state, `count` words from address `base` up.
    logic [15:0] sent, got, count;           // words requested and received; words to transfer
    logic [31:0] base;
    logic last_response;

    always_comb
        unique case (state)
            WEIGHTS: {base, count, rd_stream} = {job.weight_addr, n_weights, 2'd0};
            PARAMS:  {base, count, rd_stream} = {job.param_addr, job.cout, 2'd1};
            INPUT:   {base, count, rd_stream} = {in_row, n_in, 2'd2};
            SKIP:    {base, count, rd_stream} = {skip_row, n_out, 2'd3};
            default: {base, count, rd_stream} = '0;
        endcase

    assign rd_valid = state inside {WEIGHTS, PARAMS, INPUT, SKIP} && sent != count;
    assign rd_addr = base + 32'(sent);
    assign last_response = rsp_valid && got == count - 16'd1;
    assign load_index = got;
    assign weight_we = rsp_valid && state == WEIGHTS;
    assign param_we = rsp_valid && state == PARAMS;
    assign input_we = rsp_valid && state == INPUT;
    assign skip_we = rsp_valid && state == SKIP;

    // Job state machine
    logic start_compute, row_done, stored;
    assign start_compute = last_response && (state == SKIP || (state == INPUT && !residual));

    always_ff @(posedge clk)
        if (rst) begin
            state <= IDLE;
            words <= '0;
            sent <= '0;
            got <= '0;
        end else begin
            if (rd_valid && rd_ready) sent <= sent + 16'd1;
            if (rsp_valid) got <= got + 16'd1;
            if (last_response) begin
                sent <= '0;
                got <= '0;
            end
            unique case (state)
                IDLE:
                    if (job_valid) begin
                        words <= words == 3'd4 ? 3'd0 : words + 3'd1;
                        if (words == 3'd4) state <= WEIGHTS;
                    end
                WEIGHTS:
                    if (last_response) state <= PARAMS;
                PARAMS:
                    if (last_response) begin
                        state <= INPUT;
                        row <= '0;
                        in_row <= job.in_addr;
                        skip_row <= job.skip_addr;
                        out_row <= job.out_addr;
                    end
                INPUT:
                    if (last_response) state <= residual ? SKIP : COMPUTE;
                SKIP:
                    if (last_response) state <= COMPUTE;
                COMPUTE:
                    if (row_done) state <= STORE;
                STORE:
                    if (stored) begin
                        if (row == job.hin - 16'd1) state <= IDLE;
                        else begin
                            state <= INPUT;
                            row <= row + 16'd1;
                            in_row <= in_row + 32'(n_in);
                            skip_row <= skip_row + 32'(n_out);
                            out_row <= out_row + 32'(n_out);
                        end
                    end
                default:
                    state <= IDLE;
            endcase
        end

    // Feeder: the array's input, one word per cycle during compute.
    logic feeding, tile;                     // tile: sending the 8 weight words of a pass
    logic [2:0] k;                           // weight word of the tile
    logic [7:0] og, ig;                      // output and input group of the pass
    logic [PIXEL_BITS-1:0] p;                // pixel
    logic [WEIGHT_BITS-1:0] weight_at;
    logic [ROW_BITS-1:0] input_at;

    assign feed_valid = feeding;
    assign feed_weight = tile;
    assign weight_raddr = weight_at;
    assign input_raddr = input_at;
    assign feed_pixel = p;
    assign feed_first = ig == 8'd0;
    assign feed_last = ig == g_in - 8'd1;

    always_ff @(posedge clk)
        if (rst) feeding <= 1'b0;
        else if (start_compute) begin
            feeding <= 1'b1;
            tile <= 1'b1;
            k <= '0;
            og <= '0;
            ig <= '0;
            weight_at <= '0;
        end else if (feeding) begin
            if (tile) begin
                weight_at <= weight_at + 1'b1;
                k <= k + 3'd1;
                if (k == 3'd7) begin
                    tile <= 1'b0;
                    p <= '0;
                    input_at <= ROW_BITS'(ig);
                end
            end else begin
                p <= p + 1'b1;
                input_at <= input_at + ROW_BITS'(g_in);
                if (16'(p) == job.win - 16'd1) begin
                    tile <= 1'b1;
                    if (ig == g_in - 8'd1) begin
                        ig <= '0;
                        og <= og + 8'd1;
                        if (og == g_out - 8'd1) feeding <= 1'b0;
                    end else ig <= ig + 8'd1;
                end
            end
        end

    // Output order: counter 0 steps with the array's outputs, counter 1 with post-processing's.
    // Each holds the pixel, the output group and the word's address p * G_out + og in a row.
    logic step [2];
    logic [PIXEL_BITS-1:0] out_p [2];
    logic [7:0] out_g [2];
    logic [ROW_BITS-1:0] out_at [2];

    assign step[0] = sums_valid;
    assign step[1] = post_valid;
    assign param_raddr = out_g[0][GROUP_BITS-1:0];
    assign skip_raddr = out_at[0][SKIP_BITS-1:0];
    assign output_waddr = out_at[1];
    assign row_done = post_valid && 16'(out_p[1]) == job.win - 16'd1 && out_g[1] == g_out - 8'd1;

    always_ff @(posedge clk)
        for (int i = 0; i < 2; i++)
            if (start_compute) begin
                out_p[i] <= '0;
                out_g[i] <= '0;
                out_at[i] <= '0;
            end else if (step[i]) begin
                if (16'(out_p[i]) == job.win - 16'd1) begin
                    out_p[i] <= '0;
                    out_g[i] <= out_g[i] + 8'd1;
                    out_at[i] <= ROW_BITS'(out_g[i] + 8'd1);
                end else begin
                    out_p[i] <= out_p[i] + 1'b1;
                    out_at[i] <= out_at[i] + ROW_BITS'(g_out);
                end
            end

    // Write engine: the output row to the memory.
    dram_writer #(.WORDS(ROW_WORDS)) writer (
        .clk, .rst,
        .active(state == STORE), .base(out_row), .count(ROW_COUNT_BITS'(n_out)), .done(stored),
        .raddr(output_raddr), .rdata(output_rdata),
        .wr_valid, .wr_ready, .wr_addr, .wr_data);

`ifndef SYNTHESIS
    // A job must fit the buffers; one that does not would run, but wrongly.
    logic fits;
    assign fits = job.mode == 8'(PW) && job.stride == 8'd1 && job.cin[2:0] == 3'd0 && job.cout[2:0] == 3'd0
                  && job.cin != 16'd0 && job.cout != 16'd0 && job.cin < 16'd2048 && job.cout < 16'd2048
                  && job.hin != 16'd0 && job.win != 16'd0 && job.win <= 16'(PIXELS)
                  && 32'(g_in) * 32'(g_out) * 8 <= WEIGHT_WORDS && 32'(g_out) <= PARAM_ROWS
                  && 32'(job.win) * 32'(g_in) <= ROW_WORDS && 32'(job.win) * 32'(g_out) <= ROW_WORDS
                  && (!residual || 32'(job.win) * 32'(g_out) <= SKIP_WORDS);

    always_ff @(posedge clk)
        if (!rst && busy && !fits) $fatal(1, "controller: the job does not fit the accelerator");
`endif
endmodule
