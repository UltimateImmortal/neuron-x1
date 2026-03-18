// ============================================================
// NEURON-X1 :: On-Chip SRAM Buffer
// Single-port SRAM tile. Multiple tiles banked together form
// the weight stationary buffer that keeps model weights local
// to the compute array — eliminating DRAM reads during matmul.
//
// WHY THIS MATTERS:
//   DRAM bandwidth is the #1 bottleneck in LLM inference.
//   A 7B parameter model needs ~14 GB of weights (FP16).
//   If weights live in SRAM, each weight is read ONCE and
//   reused across all tokens in a batch. This is called
//   "weight stationary" dataflow — the TPU uses it.
// ============================================================

`timescale 1ns / 1ps

module sram_buffer #(
    parameter DATA_WIDTH = 256,    // wide bus: 16x FP16 in one read
    parameter ADDR_WIDTH = 12,     // 4096 entries
    parameter DEPTH      = 4096    // = 2^ADDR_WIDTH
)(
    input  wire                  clk,
    input  wire                  rst_n,

    // Write port
    input  wire                  wr_en,
    input  wire [ADDR_WIDTH-1:0] wr_addr,
    input  wire [DATA_WIDTH-1:0] wr_data,

    // Read port
    input  wire                  rd_en,
    input  wire [ADDR_WIDTH-1:0] rd_addr,
    output reg  [DATA_WIDTH-1:0] rd_data,

    // Status
    output wire                  ready    // always 1 for SRAM (single cycle)
);

    // SRAM array — synthesizes to SRAM macros in real flow
    reg [DATA_WIDTH-1:0] mem [0:DEPTH-1];

    integer i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_data <= 0;
            // Note: real SRAM doesn't reset — this is simulation only
        end else begin
            // Write
            if (wr_en)
                mem[wr_addr] <= wr_data;

            // Read (1-cycle latency, like real SRAM)
            if (rd_en)
                rd_data <= mem[rd_addr];
        end
    end

    assign ready = 1'b1; // SRAM is always ready (no wait states)

endmodule


// ============================================================
// NEURON-X1 :: Weight Tile Manager
// Manages a set of SRAM tiles as a unified weight buffer.
// Pre-loads weights from HBM before inference starts,
// then serves them to the systolic array at full bandwidth.
// ============================================================
module weight_buffer #(
    parameter TILE_COUNT = 4,      // 4 SRAM tiles in parallel
    parameter DATA_WIDTH = 256,
    parameter ADDR_WIDTH = 12
)(
    input  wire                  clk,
    input  wire                  rst_n,

    // Load interface (from HBM DMA)
    input  wire                  load_en,
    input  wire [ADDR_WIDTH-1:0] load_addr,
    input  wire [DATA_WIDTH-1:0] load_data,
    input  wire [1:0]            load_tile_sel,

    // Read interface (to systolic array)
    input  wire                  rd_en,
    input  wire [ADDR_WIDTH-1:0] rd_addr,
    input  wire [1:0]            rd_tile_sel,
    output wire [DATA_WIDTH-1:0] rd_data,

    // Status
    output reg                   weights_loaded
);

    wire [DATA_WIDTH-1:0] tile_rd_data [0:TILE_COUNT-1];

    // Instantiate tiles
    genvar t;
    generate
        for (t = 0; t < TILE_COUNT; t = t + 1) begin : tiles
            sram_buffer #(
                .DATA_WIDTH(DATA_WIDTH),
                .ADDR_WIDTH(ADDR_WIDTH)
            ) u_sram (
                .clk     (clk),
                .rst_n   (rst_n),
                .wr_en   (load_en && (load_tile_sel == t)),
                .wr_addr (load_addr),
                .wr_data (load_data),
                .rd_en   (rd_en   && (rd_tile_sel   == t)),
                .rd_addr (rd_addr),
                .rd_data (tile_rd_data[t]),
                .ready   ()
            );
        end
    endgenerate

    // Mux read data from selected tile
    assign rd_data = tile_rd_data[rd_tile_sel];

    // Track loading state
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)          weights_loaded <= 0;
        else if (load_en)    weights_loaded <= 0; // loading in progress
        else                 weights_loaded <= 1; // ready for inference
    end

endmodule
