// Testbench top of tb/test_accelerator.py: the accelerator connected to the DRAM model, and a
// count of the cycles in which the accelerator is busy.
module accelerator_tb #(
    parameter int LATENCY = 32,     // DRAM read latency
    parameter int TILE_ROWS = 1,    // output rows of a tile
    parameter int FUSION_BANKS = 2  // banks of the fusion buffer, 1 or 2, or 0 for none
) (
    input logic clk,
    input logic rst,
    input logic job_valid,
    output logic job_ready,
    input logic [63:0] job_data,
    output logic busy,
    input logic dump,                     // write the DRAM to the +dump file
    output logic [63:0] busy_cycles,
    output logic [3:0][63:0] read_bytes,  // DRAM reads by stream: weights, parameters, input, skip
    output logic [63:0] write_bytes
);
    logic rd_valid, rd_ready, rsp_valid, wr_valid, wr_ready;
    logic [31:0] rd_addr, wr_addr;
    logic [1:0] rd_stream;
    logic [63:0] rsp_data, wr_data;

    accelerator #(.TILE_ROWS(TILE_ROWS), .FUSION_BANKS(FUSION_BANKS)) accelerator (
        .clk, .rst, .job_valid, .job_ready, .job_data, .busy,
        .rd_valid, .rd_ready, .rd_addr, .rd_stream, .rsp_valid, .rsp_data,
        .wr_valid, .wr_ready, .wr_addr, .wr_data);

    dram #(.LATENCY(LATENCY)) dram (
        .clk, .rst,
        .rd_valid, .rd_ready, .rd_addr, .rd_stream, .rsp_valid, .rsp_data,
        .wr_valid, .wr_ready, .wr_addr, .wr_data,
        .dump, .read_bytes, .write_bytes);

    always_ff @(posedge clk)
        if (rst) busy_cycles <= '0;
        else if (busy) busy_cycles <= busy_cycles + 64'd1;
endmodule
