// Controller: runs the jobs of the fusion pass (sw/fusion.py): pointwise jobs (mode PW), depthwise
// jobs (mode DW), and depthwise->pointwise pairs run fused (mode FUSED).
//
// Job port: a descriptor is five 64-bit words in the layout of sw/fusion.py (Job, WIDTHS),
// accepted while the accelerator is idle (job_ready). The job starts after the fifth word, and
// busy stays high until it has finished.
//
// A job goes through its output in tiles of T rows over the whole width, T being TILE_ROWS; the last
// tile takes the rows that are left. Below, t is the number of rows of a tile.
//
// A pointwise job on an H x W input, with G_in = cin / 8 input and G_out = cout / 8 output groups:
//   1. load the weights (G_in * G_out * 8 words) and the parameter records (cout words);
//   2. for each tile: load its input rows (t * W * G_in words) and, in a residual job, its skip rows
//      (t * W * G_out words); compute; store its output rows (t * W * G_out words).
// A depthwise job (3x3, padding 1, stride s of 1 or 2) on an H x W input of G = cin / 8 groups,
// with an output of H_out x W_out pixels (H and W at stride 1, rounded up halves at stride 2):
//   1. load the weights (9 * G words) and the parameter records (cin words);
//   2. for each tile: load the input rows of its windows not loaded yet (the window of output row r
//      covers input rows s*r - 1 to s*r + 1, cut to the image; so s * t rows, one more for the
//      first tile at stride 1, and never more than are left); compute; store the output rows
//      (t * W_out * G words).
// A fused job runs a depthwise layer as above and, on its output, a pointwise layer with G input
// and G_out output groups. The depthwise output stays in the fusion buffer:
//   1. load the depthwise weights and parameter records, then the pointwise ones, which follow
//      them in the memory;
//   2. for each step k = 0 .. N, N being the number of tiles: load the input rows of depthwise tile k;
//      in a residual job, load the skip rows of pointwise tile k - 1 (t * W_out * G_out words); compute
//      both tiles at the same time, the array reading the depthwise tile of the previous step; store
//      pointwise tile k - 1. The first step has no pointwise tile, and the last one no depthwise tile.
// Each phase finishes before the next one starts, and every word is read from or written to the
// memory exactly once: the traffic that the analytical model counts.
//
// The input rows go to the line buffer, three slots of SLOT_ROWS rows each, used as a ring: input
// row i goes to slot i mod 3, and each slot takes its rows in turn. So the three rows of a window are
// always in three different slots. A tile's windows cover T + 2 input rows at stride 1, which is what
// the buffer is sized for, and 2 T + 1 at stride 2, so stride-2 jobs run tiles of at most
// STRIDE_2_ROWS rows.
//
// Compute feeds an engine one word per cycle, with no idle cycle in a tile:
//   - the systolic array: for each output group og and each input group ig, the 8 words of weight
//     tile (og, ig), then the t * W pixel words of input group ig (W_out in a fused job). The weight
//     buffer is read in order. In a fused job, pixel p of input group ig is word p * G_in + ig of the
//     fusion buffer (the memory's order: row, pixel, then group); in a pointwise job, the pixels come
//     from the line buffer, row by row.
//   - the depthwise engine: for each group g, its 9 tap words, then for each row of the tile the
//     columns x = 0 .. W - 1 of the window's three rows (word x * G + g of each row), and a padding
//     column x = W if the last output needs it (always at stride 1, at stride 2 if W is odd). Column x
//     completes an output's window if x >= 1 at stride 1, if x is odd at stride 2.
//
// Each engine's outputs come out group by group, pixel by pixel over the tile, and each engine has
// two counters that follow this order. At the engine's output, the group selects the parameter row
// (and, for the array, the skip word p * G_out + og) that goes with each set of sums; at the output of
// the engine's post-processing unit, the same address is the word's place in the engine's buffer: the
// output buffer for the array, the fusion buffer for the depthwise engine.
//
// The fusion buffer takes the depthwise engine's output, one tile per bank: the tile's last word
// hands its bank to the drain side. In a depthwise job, the write engine reads the tile from there
// and frees the bank when the tile is stored; in a fused job, the array reads it, once per output
// group, and the last read frees the bank. The depthwise feeder waits for a free bank before a tile.
// It only has to in a fused job with one bank, where the array holds the bank until its last read.
// The array never waits: a step ends when both engines have finished, so the tile that the array
// reads was complete before its step started.
//
// With FUSION_BANKS = 0 there is no fusion buffer and there are no fused jobs: the depthwise engine's
// output goes to the output buffer, at the address fusion_waddr.
//
// Cycles from the cycle after the fifth descriptor word to the last cycle of busy, if the memory
// never stalls and answers each read L cycles after it:
//   pointwise  (G_in * G_out * 8 + L) + (cout + L)
//              + sum over the tiles of ((t * W * G_in + L) + residual * (t * W * G_out + L)
//                                       + G_out * G_in * (t * W + 8) + 21 + (t * W * G_out + 2))
//   depthwise  (9 * G + L) + (cin + L)
//              + sum over the tiles of (load + G * (9 + t * X) + 9 + (t * W_out * G + 2))
//              where load = n * W * G + L if the tile loads n > 0 input rows, else 0; and X = W + 1
//              columns per row with the padding column, W without.
//   fused      (9 * G + L) + (cin + L) + (G * G_out * 8 + L) + (cout + L)
//              + sum over the steps k = 0 .. N of (load + residual * (t' * W_out * G_out + L)
//                                                  + compute + (t' * W_out * G_out + 2))
//              where t' is the height of pointwise tile k - 1, load is that of depthwise tile k, and
//              the first step has no skip rows and no store. With A = G_out * G * (t' * W_out + 8) and
//              D = G * (9 + t * X) + 9, compute is D in the first step, A + 21 in the last one, and in
//              the others max(A + 21, D) with two banks in the fusion buffer and A + max(21, D) with one.
// Loading n words takes n + L cycles, and storing n words n + 2. The last word of a tile is written
// to its buffer 21 cycles after its address in the array's case (1 cycle in the line buffer, 16 in
// the array, 4 in post-processing), 9 in the depthwise engine's (1, 4 and 4).
module controller #(
    parameter int TILE_ROWS = 1,         // output rows of a tile
    parameter int PIXELS = 56,           // the widest row
    parameter int WEIGHT_WORDS = 38400,  // buffer sizes in 64-bit words
    parameter int DW_WEIGHT_WORDS = 1080,
    parameter int ROW_WORDS = 1024,      // the largest row of an input, intermediate or output tensor
    parameter int SKIP_WORDS = 168,      // the largest row of a skip tensor
    parameter int PARAM_ROWS = 120,      // parameter buffers: one row of 8 records per output group
    parameter int FUSION_BANKS = 2,      // 0 leaves out the fused mode
    localparam int SLOT_ROWS = (TILE_ROWS + 4) / 3,  // rows of a line buffer slot: (TILE_ROWS + 2) / 3, rounded up
    localparam int PIXEL_BITS = $clog2(TILE_ROWS * PIXELS),
    localparam int WEIGHT_BITS = $clog2(WEIGHT_WORDS),
    localparam int DW_WEIGHT_BITS = $clog2(DW_WEIGHT_WORDS),
    localparam int SLOT_BITS = $clog2(SLOT_ROWS * ROW_WORDS),
    localparam int TILE_BITS = $clog2(TILE_ROWS * ROW_WORDS),
    localparam int SKIP_BITS = $clog2(TILE_ROWS * SKIP_WORDS),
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
    // has a write enable per slot and an address of its own
    output logic weight_we,
    output logic dw_weight_we,
    output logic param_we,
    output logic dw_param_we,
    output logic skip_we,
    output logic [15:0] load_index,
    output logic [2:0] line_we,
    output logic [SLOT_BITS-1:0] line_waddr,
    output logic [2:0][SLOT_BITS-1:0] line_raddr,  // one per slot
    output logic [1:0] line_slot,          // the slot of the row being read; for a window, of its top row
    // Array input: the read addresses of the next word, with its controls. In a fused job the pixel
    // words come from the fusion buffer, otherwise from slot line_slot of the line buffer
    output logic fused,
    output logic feed_valid,
    output logic feed_weight,
    output logic [WEIGHT_BITS-1:0] weight_raddr,
    output logic [PIXEL_BITS-1:0] feed_pixel,
    output logic feed_first,
    output logic feed_last,
    // Depthwise engine input: the read address of the next tap word, the controls of the next
    // word, and the rows of its window that are padding
    output logic dw_feed_valid,
    output logic dw_feed_weight,
    output logic [DW_WEIGHT_BITS-1:0] dw_weight_raddr,
    output logic dw_feed_first,
    output logic dw_feed_pad,
    output logic dw_feed_emit,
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
    output logic [TILE_BITS-1:0] output_waddr,
    output logic [TILE_BITS-1:0] fusion_waddr,
    input logic fill_ready,
    output logic fusion_fill_done,
    output logic fusion_drain_done,
    output logic [TILE_BITS-1:0] output_raddr,
    output logic [TILE_BITS-1:0] fusion_raddr,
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
    localparam int COUNT_BITS = $clog2(TILE_ROWS * ROW_WORDS + 1);
    localparam int COLUMN_BITS = $clog2(PIXELS + 1);  // a column, up to W for the padding column
    // Rows of a tile at stride 2: its 2 t + 1 input rows must fit in the line buffer.
    localparam int STRIDE_2_ROWS = (3 * SLOT_ROWS - 1) / 2 < TILE_ROWS ? (3 * SLOT_ROWS - 1) / 2 : TILE_ROWS;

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
    logic halved;                            // its depthwise layer has stride 2
    logic [7:0] g_in, g_out;                 // groups of 8 input and output channels
    logic [15:0] n_dw_weights, n_weights;    // words of the depthwise and of the pointwise weights
    logic [31:0] pw_weight_addr, pw_param_addr;  // the pointwise layer's, after the depthwise layer's if fused
    logic [15:0] n_in, n_out;                // words of an input row, of an output row
    logic [15:0] w_out, h_out;               // output width and height
    logic [15:0] last_x;                     // the last column that is read of a row
    logic [15:0] last_in;                    // the image's last input row
    logic [7:0] full_rows;                   // output rows of a tile, unless fewer are left
    job_t next;                              // the job with the word at the port shifted in
    logic next_dw, next_halved;
    logic [15:0] next_w_out;

    assign dw = job.mode != 8'(PW);
    assign pw = FUSION_BANKS == 0 ? !dw : job.mode != 8'(DW);  // without fused jobs, never both
    assign fused = dw && pw;
    assign halved = dw && job.stride == 8'd2;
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
            last_x <= next_dw && (next.stride == 8'd1 || next.win[0]) ? next.win : next.win - 16'd1;
            last_in <= next.hin - 16'd1;
            full_rows <= next_halved ? 8'(STRIDE_2_ROWS) : 8'(TILE_ROWS);
        end

    // Tiles. A job goes through its output tiles; in a fused job, the current tile is the depthwise
    // engine's and the array computes the one before it, so there is one step more. `dw_part` and
    // `pw_part` tell which engines the current step uses: in a fused job, not the array in the first
    // step, and not the depthwise engine in the last.
    // The next tile is planned ahead in registers, one operation per stage, from the rows that the
    // current one leaves. The plan is ready 5 cycles after a tile starts, and a tile lasts longer.
    // The first tile is planned while the weights and parameters are loaded.
    logic starting;                          // no tile has started yet
    logic first;                             // the same, until the first tile's step has started
    logic [7:0] rows;                        // output rows of the current tile (0 in a fused job's last step)
    logic [15:0] rows_left, in_left;         // output rows after the current tile; input rows not loaded by it
    logic [15:0] in_words, out_words;        // words of input rows to load, of output rows to store
    logic [15:0] dw_pixels, pw_pixels;       // output pixels of the engines' tiles
    logic [31:0] in_next, skip_next, out_next; // memory addresses of the next input, skip and output rows
    logic dw_part, pw_part;
    logic [7:0] plan_rows, plan_want, plan_load;
    logic [7:0] plan_out_rows;               // of the tile that the next step stores
    logic [15:0] plan_in_words, plan_out_words, plan_dw_pixels, plan_pw_pixels;
    logic [15:0] plan_rows_left, plan_in_left;
    logic plan_dw;

    assign starting = state inside {IDLE, DW_WEIGHTS, DW_PARAMS, WEIGHTS, PARAMS};
    assign plan_dw = dw && plan_rows != '0;
    assign plan_out_rows = fused ? rows : plan_rows;

    always_ff @(posedge clk) begin
        plan_rows <= rows_left < 16'(full_rows) ? rows_left[7:0] : full_rows;
        // At stride 1, the window of a tile's last output row ends one input row further. The first tile
        // loads that row too, and every tile after it then loads as many rows as it computes.
        plan_want <= (halved ? plan_rows << 1 : plan_rows) + 8'(dw && !halved && first);
        plan_load <= in_left < 16'(plan_want) ? in_left[7:0] : plan_want;
        plan_in_words <= 16'(plan_load) * n_in;
        plan_rows_left <= rows_left - 16'(plan_rows);
        plan_in_left <= in_left - 16'(plan_load);
        plan_out_words <= 16'(plan_out_rows) * n_out;
        plan_dw_pixels <= 16'(plan_rows) * w_out;
        plan_pw_pixels <= 16'(plan_out_rows) * w_out;
    end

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
            INPUT:      {base, count, rd_stream} = {in_next, in_words, 2'd2};
            SKIP:       {base, count, rd_stream} = {skip_next, out_words, 2'd3};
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

    // The line buffer's ring: row i is in slot i mod 3, and a slot's rows follow one another, n_in words
    // each, up to the one at last_base. The next row is in the next slot, at the same base or, after
    // slot 2, at the next one.
    logic [SLOT_BITS-1:0] last_base;

    always_ff @(posedge clk) last_base <= SLOT_BITS'(n_in * 16'(SLOT_ROWS - 1));

    function automatic logic [SLOT_BITS-1:0] base_after(logic [SLOT_BITS-1:0] at);
        return at == last_base ? '0 : at + SLOT_BITS'(n_in);
    endfunction

    // Line buffer writes: the slot and base of the input row being loaded, and the word's index in it.
    logic [1:0] load_slot;
    logic [SLOT_BITS-1:0] load_base, load_at;
    logic [15:0] load_word;

    assign line_we = rsp_valid && state == INPUT ? 3'(1) << load_slot : '0;
    assign line_waddr = load_at;

    always_ff @(posedge clk)
        if (starting) begin
            load_slot <= '0;
            load_base <= '0;
            load_at <= '0;
            load_word <= '0;
        end else if (rsp_valid && state == INPUT)
            if (load_word == n_in - 16'd1) begin
                load_word <= '0;
                if (load_slot == 2'd2) begin
                    load_slot <= '0;
                    load_base <= base_after(load_base);
                    load_at <= base_after(load_base);
                end else begin
                    load_slot <= load_slot + 2'd1;
                    load_at <= load_base;
                end
            end else begin
                load_word <= load_word + 16'd1;
                load_at <= load_at + 1'b1;
            end

    // Job state machine. A step without a pointwise tile, the first of a fused job, stores nothing and
    // goes from COMPUTE to the next step. The next step always has a pointwise tile if the job does.
    logic start_compute, tile_done, stored, last_step, first_step, next_step;
    logic start_dw, start_pw;                // with start_compute: the engines that start
    assign last_step = fused ? !dw_part : rows_left == '0;
    assign first_step = last_response && (state == PARAMS || (state == DW_PARAMS && !pw));
    assign next_step = (state == STORE && stored && !last_step) || (state == COMPUTE && tile_done && fused && !pw_part);
    assign start_compute = (last_response && (state == SKIP || (state == INPUT && !(residual && pw_part))))
                           || (next_step && plan_in_words == '0 && !residual);
    assign start_dw = start_compute && (next_step ? plan_dw : dw_part);
    assign start_pw = start_compute && (next_step ? pw : pw_part);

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
                first <= 1'b1;
                rows_left <= h_out;
                in_left <= job.hin;
                in_next <= job.in_addr;
                skip_next <= job.skip_addr;
                out_next <= job.out_addr;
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
                    if (last_response) state <= pw ? WEIGHTS : INPUT;  // the first tile always loads
                WEIGHTS:
                    if (last_response) state <= PARAMS;
                PARAMS:
                    if (last_response) state <= INPUT;
                INPUT:
                    if (last_response) begin
                        state <= residual && pw_part ? SKIP : COMPUTE;
                        in_next <= in_next + 32'(in_words);
                    end
                SKIP:
                    if (last_response) state <= COMPUTE;
                COMPUTE:
                    if (tile_done && !next_step) state <= STORE;
                STORE:
                    if (stored) begin
                        if (last_step) state <= IDLE;
                        skip_next <= skip_next + 32'(out_words);
                        out_next <= out_next + 32'(out_words);
                    end
                default:
                    state <= IDLE;
            endcase
            if (next_step)  // from STORE, or from COMPUTE in the first step of a fused job
                state <= plan_in_words != '0 ? INPUT : residual ? SKIP : COMPUTE;
            if (first_step || next_step) begin
                first <= 1'b0;
                rows <= plan_rows;
                rows_left <= plan_rows_left;
                in_left <= plan_in_left;
                in_words <= plan_in_words;
                out_words <= plan_out_words;
                dw_pixels <= plan_dw_pixels;
                pw_pixels <= plan_pw_pixels;
                dw_part <= plan_dw;
                pw_part <= pw && !(first && dw);
            end
        end

    // Array feeder: the array's input, one word per cycle during compute.
    logic feeding, tile;                     // tile: sending the 8 weight words of a pass
    logic [2:0] k;                           // weight word of the tile
    logic [7:0] og, ig;                      // output and input group of the pass
    logic [PIXEL_BITS-1:0] p;                // pixel of the tile
    logic [WEIGHT_BITS-1:0] weight_at;
    logic [TILE_BITS-1:0] input_at;          // the pixel's word in the fusion buffer
    logic last_pixel, last_pass, last_feed;  // last_feed: the last word of the tile

    assign feed_valid = feeding;
    assign feed_weight = tile;
    assign weight_raddr = weight_at;
    assign feed_pixel = p;
    assign feed_first = ig == 8'd0;
    assign feed_last = ig == g_in - 8'd1;
    assign last_pixel = !tile && 16'(p) == pw_pixels - 16'd1;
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
                    input_at <= TILE_BITS'(ig);
                end
            end else begin
                p <= p + 1'b1;
                input_at <= input_at + TILE_BITS'(g_in);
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
    // the fusion buffer has a free bank. The bank then stays free until the tile's fill_done.
    logic dw_feeding, taps;                  // taps: sending the 9 tap words of a pass
    logic [3:0] t;                           // tap word of the pass
    logic [7:0] g;                           // group of the pass
    logic [DW_WEIGHT_BITS-1:0] tap_at;
    logic read_end;                          // from the line buffer reads: the last column of the pass

    assign dw_feed_valid = dw_feeding && fill_ready;
    assign dw_feed_weight = taps;
    assign dw_weight_raddr = tap_at;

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
                if (t == 4'd8) taps <= 1'b0;
            end else if (read_end) begin
                taps <= 1'b1;
                t <= '0;
                g <= g + 8'd1;
                if (g == g_in - 8'd1) dw_feeding <= 1'b0;
            end
        end

    // Line buffer reads, for the depthwise feeder or, in a pointwise job, for the array feeder: in each
    // pass, the columns of the tile's rows, one row after the other. `here` is the place in the ring of
    // the row being read (for a window, of its top row, and `mid` is its middle row in the image), and
    // `top` that of the tile's first row, where every pass starts. The last pass leaves `top` at the
    // next tile's first row.
    typedef struct packed {
        logic [1:0] slot;
        logic [SLOT_BITS-1:0] base, after;   // of the row, and of the next row of its slot
    } place_t;

    place_t here, below, top;                // below: the row to read after this one
    logic [15:0] mid, mid_below, top_mid;
    logic read_start, reading, read_last;    // read_last: this is the tile's last pass
    logic [7:0] read_group;
    logic [COLUMN_BITS-1:0] x;               // column
    logic [7:0] y;                           // row of the tile
    logic [SLOT_BITS-1:0] column_at, column_after;  // the column's word in the rows at `base` and `after`
    logic wraps, last_column;

    assign read_start = dw ? dw_feed_valid && taps && t == 4'd8 : feeding && tile && k == 3'd7;
    assign reading = dw ? dw_feed_valid && !taps : feeding && !tile;
    assign read_group = dw ? g : ig;
    assign read_last = dw ? g == g_in - 8'd1 : last_pass;
    assign last_column = 16'(x) == last_x;
    assign read_end = last_column && y == rows - 8'd1;

    assign wraps = halved ? here.slot != 2'd0 : here.slot == 2'd2;
    assign below.slot = halved ? (wraps ? here.slot - 2'd1 : 2'd2) : (wraps ? 2'd0 : here.slot + 2'd1);
    assign below.base = wraps ? here.after : here.base;
    assign below.after = wraps ? base_after(here.after) : here.after;
    assign mid_below = mid + (halved ? 16'd2 : 16'd1);

    assign line_slot = here.slot;
    for (genvar s = 0; s < 3; s++) begin : slots  // the rows of a window after slot 2 are one row further
        assign line_raddr[s] = 2'(s) >= here.slot ? column_at : column_after;
    end
    assign dw_feed_first = x == '0;
    assign dw_feed_pad = 16'(x) == job.win;
    assign dw_feed_emit = halved ? x[0] : x != '0;
    assign pad_rows = {mid == last_in, 1'b0, mid == '0};

    always_ff @(posedge clk)
        if (starting) begin  // the top row of the first window is input row -1
            top <= dw ? {2'd2, last_base, SLOT_BITS'(0)} : {2'd0, SLOT_BITS'(0), base_after('0)};
            top_mid <= '0;
        end else if (read_start) begin
            here <= top;
            mid <= top_mid;
            x <= '0;
            y <= '0;
            column_at <= top.base + SLOT_BITS'(read_group);
            column_after <= top.after + SLOT_BITS'(read_group);
        end else if (reading)
            if (last_column) begin
                here <= below;
                mid <= mid_below;
                x <= '0;
                y <= y + 8'd1;
                column_at <= below.base + SLOT_BITS'(read_group);
                column_after <= below.after + SLOT_BITS'(read_group);
                if (read_end && read_last) begin
                    top <= below;
                    top_mid <= mid_below;
                end
            end else begin
                x <= x + 1'b1;
                column_at <= column_at + SLOT_BITS'(g_in);
                column_after <= column_after + SLOT_BITS'(g_in);
            end

    // Output order: counters 0 and 1 step with the array's sums and its post-processing unit's
    // outputs, counters 2 and 3 with the depthwise engine's and its unit's. Each holds the pixel,
    // the group and the word's address p * G + g in the tile, G being G_out for the array and G_in
    // for the depthwise engine.
    logic step [4];
    logic [PIXEL_BITS-1:0] out_p [4];
    logic [7:0] out_g [4];
    logic [TILE_BITS-1:0] out_at [4];
    logic [15:0] pixels [4];                 // of the engine's tile
    logic [7:0] groups [4];
    logic last_word [4];                     // the counter is at the last word of the tile

    assign step = '{sums_valid, post_valid, dw_sums_valid, dw_post_valid};
    assign pixels = '{pw_pixels, pw_pixels, dw_pixels, dw_pixels};
    assign groups = '{g_out, g_out, g_in, g_in};
    assign param_raddr = out_g[0][GROUP_BITS-1:0];
    assign skip_raddr = out_at[0][SKIP_BITS-1:0];
    assign dw_param_raddr = out_g[2][GROUP_BITS-1:0];
    assign output_waddr = out_at[1];
    assign fusion_waddr = out_at[3];

    // Compute ends when every engine that started has put out the last word of its tile.
    logic pw_busy, dw_busy, pw_last, dw_last;
    assign pw_last = post_valid && last_word[1];
    assign dw_last = dw_post_valid && last_word[3];
    assign tile_done = (!pw_busy || pw_last) && (!dw_busy || dw_last);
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
        assign last_word[i] = 16'(out_p[i]) == pixels[i] - 16'd1 && out_g[i] == groups[i] - 8'd1;

        always_ff @(posedge clk)
            if (start_compute) begin
                out_p[i] <= '0;
                out_g[i] <= '0;
                out_at[i] <= '0;
            end else if (step[i]) begin
                if (16'(out_p[i]) == pixels[i] - 16'd1) begin
                    out_p[i] <= '0;
                    out_g[i] <= out_g[i] + 8'd1;
                    out_at[i] <= TILE_BITS'(out_g[i] + 8'd1);
                end else begin
                    out_p[i] <= out_p[i] + 1'b1;
                    out_at[i] <= out_at[i] + TILE_BITS'(groups[i]);
                end
            end
    end

    // Write engine: the output tile to the memory, from the fusion buffer in a depthwise job.
    dram_writer #(.WORDS(TILE_ROWS * ROW_WORDS)) writer (
        .clk, .rst,
        .active(state == STORE), .base(out_next), .count(COUNT_BITS'(out_words)), .done(stored),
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
            8'(FUSED): fits = channels_fit && dw_fits && pw_fits && FUSION_BANKS != 0;
            default: fits = 1'b0;
        endcase

    always_ff @(posedge clk)
        if (!rst && busy && !fits) $fatal(1, "controller: the job does not fit the accelerator");
`endif
endmodule
