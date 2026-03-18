// ============================================================
// NEURON-X1 :: 8×8 Systolic Array
// Computes C = A × B where A is activations, B is weights.
// This is the "Tensor Core" equivalent — the hottest path
// in every transformer: Q×K, scores×V, FFN up/down projections.
//
// HOW IT WORKS:
//   - Activations enter from the LEFT, flow RIGHT
//   - Weights enter from the TOP, flow DOWN
//   - Each cell multiplies and accumulates its local partial sum
//   - After N cycles, each cell holds one output element of C
//
// THROUGHPUT: 8×8 = 64 MACs per cycle
//   At 1 GHz → 64 GOPS (INT16) or 128 GFLOPS (with FP16 upgrade)
// ============================================================

`timescale 1ns / 1ps

module systolic_array_8x8 #(
    parameter N          = 8,         // array dimension
    parameter DATA_WIDTH = 16,
    parameter ACC_WIDTH  = 32
)(
    input  wire                              clk,
    input  wire                              rst_n,
    input  wire                              enable,
    input  wire                              acc_clear,

    // Activation inputs — one per row, enters from left
    input  wire [N*DATA_WIDTH-1:0]           a_in,

    // Weight inputs — one per column, enters from top
    input  wire [N*DATA_WIDTH-1:0]           w_in,

    // Result outputs — one ACC per cell (N×N total)
    output wire [N*N*ACC_WIDTH-1:0]          result_out,

    // Done pulse: high when accumulation is complete
    output reg                               done
);

    // Internal wires between cells
    // a_wire[row][col] = activation wire from left to right
    // w_wire[row][col] = weight wire from top to bottom
    wire [DATA_WIDTH-1:0] a_wire [0:N][0:N]; // extra col for input
    wire [DATA_WIDTH-1:0] w_wire [0:N][0:N]; // extra row for input
    wire [ACC_WIDTH-1:0]  acc_wire [0:N-1][0:N-1];

    // Connect boundary inputs
    genvar r, c;
    generate
        for (r = 0; r < N; r = r + 1) begin : row_input
            assign a_wire[r][0] = a_in[(r+1)*DATA_WIDTH-1 : r*DATA_WIDTH];
        end
        for (c = 0; c < N; c = c + 1) begin : col_input
            assign w_wire[0][c] = w_in[(c+1)*DATA_WIDTH-1 : c*DATA_WIDTH];
        end
    endgenerate

    // Instantiate N×N MAC cells
    generate
        for (r = 0; r < N; r = r + 1) begin : row_gen
            for (c = 0; c < N; c = c + 1) begin : col_gen
                mac_cell #(
                    .DATA_WIDTH(DATA_WIDTH),
                    .ACC_WIDTH(ACC_WIDTH)
                ) u_mac (
                    .clk       (clk),
                    .rst_n     (rst_n),
                    .enable    (enable),
                    .a_in      (a_wire[r][c]),
                    .w_in      (w_wire[r][c]),
                    .a_out     (a_wire[r][c+1]),   // flows right
                    .w_out     (w_wire[r+1][c]),   // flows down
                    .acc_in    (32'b0),
                    .acc_out   (acc_wire[r][c]),
                    .acc_clear (acc_clear)
                );

                // Pack result into flat output bus
                assign result_out[(r*N+c+1)*ACC_WIDTH-1 : (r*N+c)*ACC_WIDTH]
                       = acc_wire[r][c];
            end
        end
    endgenerate

    // Done counter: signal done after N cycles of accumulation
    reg [3:0] cycle_count;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cycle_count <= 0;
            done        <= 0;
        end else if (enable) begin
            if (acc_clear)
                cycle_count <= 0;
            else if (cycle_count == N - 1) begin
                done        <= 1;
                cycle_count <= 0;
            end else begin
                cycle_count <= cycle_count + 1;
                done        <= 0;
            end
        end
    end

endmodule
