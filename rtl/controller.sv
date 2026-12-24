// Controller: runs the jobs of the fusion pass (sw/fusion.py): pointwise jobs (mode PW), depthwise
// jobs (mode DW), and depthwise->pointwise pairs run fused (mode FUSED).
//
// Job port: a descriptor is five 64-bit words in the layout of sw/fusion.py (Job, WIDTHS),
// accepted while the accelerator is idle (job_ready). The job starts after the fifth word, and
// busy stays high until it has finished.
//
// A pointwise job on an H x W input, with G_in = cin / 8 input and G_out = cout / 8 output groups:
//   1. load the weights (G_in * G_out * 8 words) and the parameter records (cout words);
//   2. for each row: load the input row (W * G_in words) and, in a residual job, the skip row
//      (W * G_out words); compute; store the output row (W * G_out words).
// A depthwise job (3x3, padding 1, stride s of 1 or 2) on an H x W input of G = cin / 8 groups,
// with an output of H_out x W_out pixels (H and W at stride 1, rounded up halves at stride 2):
//   1. load the weights (9 * G words) and the parameter records (cin words);
//   2. for each output row r: load the input rows of its window not loaded yet (the window covers
//      input rows s*r - 1 to s*r + 1, cut to the image; so at stride 1 two rows before the first
//      output row, then one, and none before the last; at stride 2 two, or one before a last row
//      that has the bottom padding); compute; store the output row (W_out * G words).
// A fused job runs a depthwise layer as above and, on its output, a pointwise layer with G input
// and G_out output groups. The depthwise output stays in the fusion buffer:
//   1. load the depthwise weights and parameter records, then the pointwise ones, which follow
//      them in the memory;
//   2. for each step k = 0 .. H_out: load the input rows of depthwise row k; in a residual job, load
//      the skip row of pointwise row k - 1 (W_out * G_out words); compute both rows at the same time,
//      the array reading the depthwise row of the previous step; store pointwise row k - 1. The first
//      step has no pointwise row, and the last one no depthwise row.
// Each phase finishes before the next one starts, and every word is read from or written to the
// memory exactly once: the traffic that the analytical model counts.
//
// The input rows go to the line buffer, three slots of a row each: input row i to slot i mod 3. A
// pointwise job uses slot 0 only. A word's place in its slot is its index in the row.
//
// Compute feeds an engine one word per cycle, with no idle cycle in a row:
//   - the systolic array: for each output group og and each input group ig, the 8 words of tile
//     (og, ig), then the row's W pixel words of input group ig (W_out in a fused job). The weight
//     buffer is read in order, and pixel p of input group ig is word p * G_in + ig of the row (the
//     memory's order: pixel, then group), in slot 0 of the line buffer or, in a fused job, in the
//     fusion buffer.
//   - the depthwise engine: for each group g, its 9 tap words, then the columns x = 0 .. W - 1 of
//     the window's three rows (word x * G + g of each slot), and a padding column x = W if the
//     last output needs it (always at stride 1, at stride 2 if W is odd). Column x completes an
//     output's window if x >= 1 at stride 1, if x is odd at stride 2.
//
// Each engine's outputs come out group by group, pixel by pixel, and each engine has two counters
// that follow this order. At the engine's output, the group selects the parameter row (and, for
// the array, the skip word p * G_out + og) that goes with each set of sums; at the output of the
// engine's post-processing unit, the same address is the word's place in the engine's buffer: the
// output buffer for the array, the fusion buffer for the depthwise engine.
//
// The fusion buffer takes the depthwise engine's output rows, one row per bank: the row's last
// word hands its bank to the drain side. In a depthwise job, the write engine reads the row from
// there and frees the bank when the row is stored; in a fused job, the array reads it, once per
// output group, and the last read frees the bank. The depthwise feeder waits for a free bank before
// a row. It only has to in a fused job with one bank, where the array holds the bank until its last
// read. The array never waits: a step ends when both engines have finished, so the row that the
// array reads was complete before its step started.
//
// Cycles from the cycle after the fifth descriptor word to the last cycle of busy, if the memory
// never stalls and answers each read L cycles after it:
//   pointwise  (G_in * G_out * 8 + L) + (cout + L)
//              + H * ((W * G_in + L) + residual * (W * G_out + L) + G_out * G_in * (W + 8) + 21
//                     + (W * G_out + 2))
//   depthwise  (9 * G + L) + (cin + L)
//              + sum over the output rows of (load + G * (9 + X) + 9 + (W_out * G + 2))
//              where load = k * W * G + L if the row loads k > 0 input rows, else 0; and X = W + 1
//              columns per pass with the padding column, W without.
//   fused      (9 * G + L) + (cin + L) + (G * G_out * 8 + L) + (cout + L)
//              + sum over the steps k = 0 .. H_out of (load + residual * (W_out * G_out + L)
//                                                      + compute + (W_out * G_out + 2))
//              where load is that of depthwise row k, and the first step has no skip row and no
//              store. With A = G_out * G * (W_out + 8) and D = G * (9 + X) + 9, compute is D in the
//              first step, A + 21 in the last one, and in the others max(A + 21, D) with two banks
//              in the fusion buffer and A + max(21, D) with one.
// Loading n words takes n + L cycles, and storing n words n + 2. The last word of a row is written
// to its buffer 21 cycles after its address in the array's case (1 cycle in the line buffer, 16 in
// the array, 4 in post-processing), 9 in the depthwise engine's (1, 4 and 4).
module controller #(
    parameter int PIXELS = 56,           // the widest row: the array's accumulator entries
    parameter int WEIGHT_WORDS = 38400,  // buffer sizes in 64-bit words
    parameter int DW_WEIGHT_WORDS = 1080,
    parameter int ROW_WORDS = 1024,      // a line buffer slot, the output row
    parameter int SKIP_WORDS = 168,
    parameter int PARAM_ROWS = 120,      // parameter buffers: one row of 8 records per output group
    localparam int PIXEL_BITS = $clog2(PIXELS),
    localparam int WEIGHT_BITS = $clog2(WEIGHT_WORDS),
    localparam int DW_WEIGHT_BITS = $clog2(DW_WEIGHT_WORDS),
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
    // transfer (for a parameter buffer: row in bits 3 and up, lane in bits 2..0); the line buffer
    // has a write enable per slot and is written at the word's index in its row
    output logic weight_we,
    output logic dw_weight_we,
    output logic param_we,
    output logic dw_param_we,
    output logic skip_we,
    output logic [15:0] load_index,
    output logic [2:0] line_we,
    output logic [ROW_BITS-1:0] line_waddr,
    output logic [ROW_BITS-1:0] line_raddr, // the same for the three slots
    // Array input: the read addresses of the next word, with its controls. In a fused job the pixel
    // words come from the fusion buffer, otherwise from slot 0 of the line buffer
    output logic fused,
    output logic feed_valid,
    output logic feed_weight,
    output logic [WEIGHT_BITS-1:0] weight_raddr,
    output logic [PIXEL_BITS-1:0] feed_pixel,
    output logic feed_first,
    output logic feed_last,
    // Depthwise engine input: the read address of the next tap word, the controls of the next
    // word, and for the whole row the slot of the window's top row and the rows that are padding
    output logic dw_feed_valid,
    output logic dw_feed_weight,
    output logic [DW_WEIGHT_BITS-1:0] dw_weight_raddr,
    output logic dw_feed_first,
    output logic dw_feed_pad,
    output logic dw_feed_emit,
    output logic [1:0] top_slot,
    output logic [2:0] pad_rows,
    // Engine outputs: the parameter row (and the skip word) of the sums of this cycle
    input logic sums_valid,
    output logic [GROUP_BITS-1:0] param_raddr,
    output logic [SKIP_BITS-1:0] skip_raddr,
    input logic dw_sums_valid,
    output logic [GROUP_BITS-1:0] dw_param_raddr,
    // Post-processing outputs: their place in the output buffer (the array's) or the fusion buffer
    // (the depthwise engine's); the hand-off of the fusion buffer's banks; and the read ports of the
    // two buffers. The write engine reads the output buffer or, in a depthwise job, the fusion
    // buffer, which the array reads in a fused job
    input logic post_valid,
    input logic dw_post_valid,
    output logic [ROW_BITS-1:0] output_waddr,
    output logic [ROW_BITS-1:0] fusion_waddr,
    input logic fill_ready,
    output logic fusion_fill_done,
    output logic fusion_drain_done,
    output logic [ROW_BITS-1:0] output_raddr,
    output logic [ROW_BITS-1:0] fusion_raddr,
    input logic [63:0] output_rdata,
    input logic [63:0] fusion_rdata,
    // Job constants of the engines and the post-processing units
    output logic residual,
    output logic [7:0] z_out,
    output logic [7:0] z_skip,
    output logic [14:0] skip_mult,
    output logic [5:0] skip_shift,
    output logic [7:0] z_pad,
    output logic [7:0] z_dw
);
    localparam int PW = 0, DW = 1, FUSED = 2;  // Job.mode
    localparam int ROW_COUNT_BITS = $clog2(ROW_WORDS + 1);

    // The descriptor: the fields of sw.fusion.Job, the first in the lowest bits.
    typedef struct packed {
        logic [31:0] param_addr, weight_addr, skip_addr, out_addr, in_addr, skip_mult;
        logic [7:0] skip_shift, z_skip, z_pw, z_dw, z_pad, residual, stride, mode;
        logic [15:0] cout, cin, win, hin;
    } job_t;

    typedef enum logic [3:0] {IDLE, DW_WEIGHTS, DW_PARAMS, WEIGHTS, PARAMS, INPUT, SKIP, COMPUTE, STORE} state_t;

    /* verilator lint_off UNUSEDSIGNAL */  // the high bits of some fields
    job_t job;
    /* verilator lint_on UNUSEDSIGNAL */
    state_t state;
    logic [2:0] words;                       // descriptor words received
    logic dw, pw;                            // the job has a depthwise layer, a pointwise layer
    logic [7:0] g_in, g_out;                 // groups of 8 input and output channels
    logic [15:0] n_dw_weights, n_weights;    // words of the depthwise and of the pointwise weights
    logic [31:0] pw_weight_addr, pw_param_addr;  // the pointwise layer's, after the depthwise layer's if fused
    logic [15:0] n_in, n_out;                // words of an input row, of an output row
    logic [15:0] w_out, h_out;               // output width and height
    logic [15:0] last_x;                     // depthwise: the last column of a pass
    job_t next;                              // the job with the word at the port shifted in
    logic next_dw, next_halved;
    logic [15:0] next_w_out;

    assign dw = job.mode != 8'(PW);
    assign pw = job.mode != 8'(DW);
    assign fused = dw && pw;
    assign g_in = job.cin[10:3];
    assign g_out = job.cout[10:3];
    assign next = {job_data, job[$bits(job_t)-1:64]};
    assign next_dw = next.mode != 8'(PW);
    assign next_halved = next_dw && next.stride == 8'd2;
    assign next_w_out = next_halved ? (next.win + 16'd1) >> 1 : next.win;

    assign job_ready = state == IDLE;
    assign busy = state != IDLE;
    assign residual = job.residual[0];
    assign z_out = job.z_pw;
    assign z_skip = job.z_skip;
    assign skip_mult = job.skip_mult[14:0];
    assign skip_shift = job.skip_shift[5:0];
    assign z_pad = job.z_pad;
    assign z_dw = job.z_dw;

    // The word counts and output sizes depend only on descriptor fields that stay constant during
    // a job, so they are registers: multiplying in every cycle put the multipliers in the read
    // engine's path. They take the fifth word's job, and are ready in the job's first cycle.
    always_ff @(posedge clk)
        if (job_valid && job_ready) begin
            job <= next;
            n_dw_weights <= 16'(next.cin[10:3]) * 16'd9;
            n_weights <= 16'(next.cin[10:3]) * 16'(next.cout[10:3]) * 16'd8;
            pw_weight_addr <= next.weight_addr + (next_dw ? 32'(next.cin[10:3]) * 32'd9 : 32'd0);
            pw_param_addr <= next.param_addr + (next_dw ? 32'(next.cin) : 32'd0);
            n_in <= next.win * 16'(next.cin[10:3]);
            n_out <= next_w_out * 16'(next.cout[10:3]);
            w_out <= next_w_out;
            h_out <= next_halved ? (next.hin + 16'd1) >> 1 : next.hin;
            last_x <= next.stride == 8'd1 || next.win[0] ? next.win : next.win - 16'd1;
            last_in <= next.hin - 16'd1;
            before_last <= next.hin - (next_halved ? 16'd3 : 16'd2);
        end

    // Rows. A job goes through its output rows; in a fused job, `row` is the depthwise row and the
    // array computes row - 1, so there is one step more. `dw_part` and `pw_part` tell which engines
    // the current step uses: in a fused job, not the array in the first step, and not the depthwise
    // engine in the last.
    // `mid` is the input row in the middle of the current output row's window (s * row; in a
    // pointwise job, the output row itself), and `in_row` the memory address of the next input row
    // to load. The next row is planned ahead in registers, from the current one: a row lasts at
    // least three cycles, so the plan is ready when the row starts.
    // A pointwise row loads one input row. A depthwise row loads two (the first row, and every row
    // at stride 2) or one (the others at stride 1), and one fewer if its window ends at the last
    // input row, with the padding row below: the rows up to the window's bottom are then loaded. The
    // last step of a fused job loads none.
    // This is decided by equality tests against per-job constants, not by arithmetic on the row
    // numbers, which put 20 logic levels in the first synthesis of Step 8.
    logic [15:0] row, mid;
    logic [15:0] in_count;                   // words of input rows to load for the current row
    logic [31:0] in_row, skip_row, out_row;
    logic [15:0] last_in;                    // the image's last input row
    logic [15:0] before_last;                // depthwise: the mid of the row before the one whose mid is last_in
    logic starting;                          // no row has started yet: plan the first one
    logic [15:0] plan_mid, plan_count;
    logic [1:0] plan_slot;
    logic two, ends;                         // the next row loads two rows; its window ends at last_in
    logic dw_part, pw_part, plan_dw;
    logic last_out;                          // `row` is the last output row

    assign starting = state inside {IDLE, DW_WEIGHTS, DW_PARAMS, WEIGHTS, PARAMS};
    assign last_out = row == h_out - 16'd1;
    assign two = dw && (starting || job.stride == 8'd2);
    assign ends = dw && (starting ? last_in == '0 : mid == before_last);

    always_ff @(posedge clk) begin
        plan_mid <= starting ? '0 : mid + (dw && job.stride == 8'd2 ? 16'd2 : 16'd1);
        plan_dw <= dw && !(pw && last_out);
        if (!starting && fused && last_out) plan_count <= '0;
        else plan_count <= two ? (ends ? n_in : n_in << 1) : (ends ? '0 : n_in);
        if (starting) plan_slot <= 2'd2;  // input row -1
        else if (dw && job.stride == 8'd2) plan_slot <= top_slot == 2'd0 ? 2'd2 : top_slot - 2'd1;
        else plan_slot <= top_slot == 2'd2 ? 2'd0 : top_slot + 2'd1;
    end

    assign pad_rows = {mid == last_in, 1'b0, mid == '0};

    // Read engine: the transfer of the current state, `count` words from address `base` up.
    logic [15:0] sent, got, count;           // words requested and received; words to transfer
    logic [31:0] base;
    logic last_response;

    always_comb
        unique case (state)
            DW_WEIGHTS: {base, count, rd_stream} = {job.weight_addr, n_dw_weights, 2'd0};
            DW_PARAMS:  {base, count, rd_stream} = {job.param_addr, job.cin, 2'd1};
            WEIGHTS:    {base, count, rd_stream} = {pw_weight_addr, n_weights, 2'd0};
            PARAMS:     {base, count, rd_stream} = {pw_param_addr, job.cout, 2'd1};
            INPUT:      {base, count, rd_stream} = {in_row, in_count, 2'd2};
            SKIP:       {base, count, rd_stream} = {skip_row, n_out, 2'd3};
            default:    {base, count, rd_stream} = '0;
        endcase

    assign rd_valid = state inside {DW_WEIGHTS, DW_PARAMS, WEIGHTS, PARAMS, INPUT, SKIP} && sent != count;
    assign rd_addr = base + 32'(sent);
    assign last_response = rsp_valid && got == count - 16'd1;
    assign load_index = got;
    assign weight_we = rsp_valid && state == WEIGHTS;
    assign dw_weight_we = rsp_valid && state == DW_WEIGHTS;
    assign param_we = rsp_valid && state == PARAMS;
    assign dw_param_we = rsp_valid && state == DW_PARAMS;
    assign skip_we = rsp_valid && state == SKIP;

    // Line buffer writes: the slot of the input row being loaded, and the word's index in the row.
    logic [1:0] load_slot;
    logic [ROW_BITS-1:0] load_at;

    assign line_we = rsp_valid && state == INPUT ? 3'(1) << load_slot : '0;
    assign line_waddr = load_at;

    always_ff @(posedge clk)
        if (starting) begin
            load_slot <= '0;
            load_at <= '0;
        end else if (rsp_valid && state == INPUT)
            if (16'(load_at) == n_in - 16'd1) begin
                load_at <= '0;
                if (dw) load_slot <= load_slot == 2'd2 ? 2'd0 : load_slot + 2'd1;
            end else load_at <= load_at + 1'b1;

    // Job state machine. A step without a pointwise row, the first of a fused job, stores nothing and
    // goes from COMPUTE to the next step. The next step always has a pointwise row if the job does.
    logic start_compute, row_done, stored, last_row, next_row;
    logic start_dw, start_pw;                // with start_compute: the engines that start
    assign last_row = fused ? !dw_part : last_out;
    assign next_row = (state == STORE && stored && !last_row) || (state == COMPUTE && row_done && fused && !pw_part);
    assign start_compute = (last_response && (state == SKIP || (state == INPUT && !(residual && pw_part))))
                           || (next_row && plan_count == '0 && !residual);
    assign start_dw = start_compute && (next_row ? plan_dw : dw_part);
    assign start_pw = start_compute && (next_row ? pw : pw_part);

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
            if (starting) begin
                row <= '0;
                mid <= plan_mid;
                top_slot <= plan_slot;
                in_count <= plan_count;
                dw_part <= dw;
                pw_part <= !dw;
                in_row <= job.in_addr;
                skip_row <= job.skip_addr;
                out_row <= job.out_addr;
            end
            unique case (state)
                IDLE:
                    if (job_valid) begin
                        words <= words == 3'd4 ? 3'd0 : words + 3'd1;
                        if (words == 3'd4) state <= next_dw ? DW_WEIGHTS : WEIGHTS;
                    end
                DW_WEIGHTS:
                    if (last_response) state <= DW_PARAMS;
                DW_PARAMS:
                    if (last_response) state <= pw ? WEIGHTS : INPUT;
                WEIGHTS:
                    if (last_response) state <= PARAMS;
                PARAMS:
                    if (last_response) state <= INPUT;  // the first row always loads
                INPUT:
                    if (last_response) begin
                        state <= residual && pw_part ? SKIP : COMPUTE;
                        in_row <= in_row + 32'(in_count);
                    end
                SKIP:
                    if (last_response) state <= COMPUTE;
                COMPUTE:
                    if (row_done && !next_row) state <= STORE;
                STORE:
                    if (stored) begin
                        if (last_row) state <= IDLE;
                        skip_row <= skip_row + 32'(n_out);
                        out_row <= out_row + 32'(n_out);
                    end
                default:
                    state <= IDLE;
            endcase
            if (next_row) begin  // from STORE, or from COMPUTE in the first step of a fused job
                state <= plan_count != '0 ? INPUT : residual ? SKIP : COMPUTE;
                row <= row + 16'd1;
                mid <= plan_mid;
                top_slot <= plan_slot;
                in_count <= plan_count;
                dw_part <= plan_dw;
                pw_part <= pw;
            end
        end

    // Array feeder: the array's input, one word per cycle during compute.
    logic feeding, tile;                     // tile: sending the 8 weight words of a pass
    logic [2:0] k;                           // weight word of the tile
    logic [7:0] og, ig;                      // output and input group of the pass
    logic [PIXEL_BITS-1:0] p;                // pixel
    logic [WEIGHT_BITS-1:0] weight_at;
    logic [ROW_BITS-1:0] input_at;
    logic last_pixel, last_pass, last_feed;  // last_feed: the last word of the row

    assign feed_valid = feeding;
    assign feed_weight = tile;
    assign weight_raddr = weight_at;
    assign feed_pixel = p;
    assign feed_first = ig == 8'd0;
    assign feed_last = ig == g_in - 8'd1;
    assign last_pixel = !tile && 16'(p) == w_out - 16'd1;
    assign last_pass = ig == g_in - 8'd1 && og == g_out - 8'd1;
    assign last_feed = feeding && last_pixel && last_pass;

    always_ff @(posedge clk)
        if (rst) feeding <= 1'b0;
        else if (start_pw) begin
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
                if (last_pixel) begin
                    tile <= 1'b1;
                    if (ig == g_in - 8'd1) begin
                        ig <= '0;
                        og <= og + 8'd1;
                        if (last_pass) feeding <= 1'b0;
                    end else ig <= ig + 8'd1;
                end
            end
        end

    // Depthwise feeder: the engine's input, one word per cycle during compute, from the cycle in which
    // the fusion buffer has a free bank. The bank then stays free until the row's fill_done.
    logic dw_feeding, taps;                  // taps: sending the 9 tap words of a pass
    logic [3:0] t;                           // tap word of the pass
    logic [7:0] g;                           // group of the pass
    logic [PIXEL_BITS:0] x;                  // column, up to W for the padding column
    logic [DW_WEIGHT_BITS-1:0] tap_at;
    logic [ROW_BITS-1:0] column_at;

    assign dw_feed_valid = dw_feeding && fill_ready;
    assign dw_feed_weight = taps;
    assign dw_weight_raddr = tap_at;
    assign dw_feed_first = x == '0;
    assign dw_feed_pad = 16'(x) == job.win;
    assign dw_feed_emit = job.stride == 8'd2 ? x[0] : x != '0;
    assign line_raddr = dw ? column_at : input_at;

    always_ff @(posedge clk)
        if (rst) dw_feeding <= 1'b0;
        else if (start_dw) begin
            dw_feeding <= 1'b1;
            taps <= 1'b1;
            t <= '0;
            g <= '0;
            tap_at <= '0;
        end else if (dw_feed_valid) begin
            if (taps) begin
                tap_at <= tap_at + 1'b1;
                t <= t + 4'd1;
                if (t == 4'd8) begin
                    taps <= 1'b0;
                    x <= '0;
                    column_at <= ROW_BITS'(g);
                end
            end else begin
                x <= x + 1'b1;
                column_at <= column_at + ROW_BITS'(g_in);
                if (16'(x) == last_x) begin
                    taps <= 1'b1;
                    t <= '0;
                    g <= g + 8'd1;
                    if (g == g_in - 8'd1) dw_feeding <= 1'b0;
                end
            end
        end

    // Output order: counters 0 and 1 step with the array's sums and its post-processing unit's
    // outputs, counters 2 and 3 with the depthwise engine's and its unit's. Each holds the pixel,
    // the group and the word's address p * G + g in a row, G being G_out for the array and G_in
    // for the depthwise engine.
    logic step [4];
    logic [PIXEL_BITS-1:0] out_p [4];
    logic [7:0] out_g [4];
    logic [ROW_BITS-1:0] out_at [4];
    logic [7:0] groups [4];
    logic last_word [4];                     // the counter is at the last word of the row

    assign step = '{sums_valid, post_valid, dw_sums_valid, dw_post_valid};
    assign groups = '{g_out, g_out, g_in, g_in};
    assign param_raddr = out_g[0][GROUP_BITS-1:0];
    assign skip_raddr = out_at[0][SKIP_BITS-1:0];
    assign dw_param_raddr = out_g[2][GROUP_BITS-1:0];
    assign output_waddr = out_at[1];
    assign fusion_waddr = out_at[3];

    // Compute ends when every engine that started has put out the last word of its row.
    logic pw_busy, dw_busy, pw_last, dw_last;
    assign pw_last = post_valid && last_word[1];
    assign dw_last = dw_post_valid && last_word[3];
    assign row_done = (!pw_busy || pw_last) && (!dw_busy || dw_last);
    assign fusion_fill_done = dw_last;

    always_ff @(posedge clk)
        if (start_compute) begin
            pw_busy <= start_pw;
            dw_busy <= start_dw;
        end else begin
            if (pw_last) pw_busy <= 1'b0;
            if (dw_last) dw_busy <= 1'b0;
        end

    for (genvar i = 0; i < 4; i++) begin : counters
        assign last_word[i] = 16'(out_p[i]) == w_out - 16'd1 && out_g[i] == groups[i] - 8'd1;

        always_ff @(posedge clk)
            if (start_compute) begin
                out_p[i] <= '0;
                out_g[i] <= '0;
                out_at[i] <= '0;
            end else if (step[i]) begin
                if (16'(out_p[i]) == w_out - 16'd1) begin
                    out_p[i] <= '0;
                    out_g[i] <= out_g[i] + 8'd1;
                    out_at[i] <= ROW_BITS'(out_g[i] + 8'd1);
                end else begin
                    out_p[i] <= out_p[i] + 1'b1;
                    out_at[i] <= out_at[i] + ROW_BITS'(groups[i]);
                end
            end
    end

    // Write engine: the output row to the memory, from the fusion buffer in a depthwise job.
    dram_writer #(.WORDS(ROW_WORDS)) writer (
        .clk, .rst,
        .active(state == STORE), .base(out_row), .count(ROW_COUNT_BITS'(n_out)), .done(stored),
        .raddr(output_raddr), .rdata(pw ? output_rdata : fusion_rdata),
        .wr_valid, .wr_ready, .wr_addr, .wr_data);

    // Drain side of the fusion buffer: the array in a fused job, the write engine in a depthwise job.
    assign fusion_raddr = fused ? input_at : output_raddr;
    assign fusion_drain_done = fused ? last_feed : dw && stored;

`ifndef SYNTHESIS
    // A job must fit the buffers; one that does not would run, but wrongly.
    logic fits, channels_fit, dw_fits, pw_fits;
    assign channels_fit = job.cin[2:0] == 3'd0 && job.cout[2:0] == 3'd0 && job.cin != 16'd0 && job.cout != 16'd0
                          && job.cin < 16'd2048 && job.cout < 16'd2048
                          && job.hin != 16'd0 && job.win != 16'd0 && job.win <= 16'(PIXELS)
                          && 32'(job.win) * 32'(g_in) <= ROW_WORDS && 32'(w_out) * 32'(g_out) <= ROW_WORDS;
    assign pw_fits = 32'(g_in) * 32'(g_out) * 8 <= WEIGHT_WORDS && 32'(g_out) <= PARAM_ROWS
                     && (!residual || 32'(w_out) * 32'(g_out) <= SKIP_WORDS);
    assign dw_fits = (job.stride == 8'd1 || job.stride == 8'd2)
                     && 32'(g_in) * 9 <= DW_WEIGHT_WORDS && 32'(g_in) <= PARAM_ROWS;
    always_comb
        unique case (job.mode)
            8'(PW): fits = channels_fit && pw_fits && job.stride == 8'd1;
            8'(DW): fits = channels_fit && dw_fits && job.cin == job.cout && !residual;
            8'(FUSED): fits = channels_fit && dw_fits && pw_fits;
            default: fits = 1'b0;
        endcase

    always_ff @(posedge clk)
        if (!rst && busy && !fits) $fatal(1, "controller: the job does not fit the accelerator");
`endif
endmodule
