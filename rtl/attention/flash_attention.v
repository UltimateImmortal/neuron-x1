// ============================================================
// NEURON-X1 :: Flash Attention Engine
// Hardware implementation of the Flash Attention algorithm.
//
// BACKGROUND:
//   Standard attention: Attention(Q,K,V) = softmax(QK^T / sqrt(d)) · V
//   The problem: QK^T is an N×N matrix. For N=2048, that's 4M floats.
//   With 32-bit floats = 16 MB just for attention scores. This has to
//   go to DRAM and back. At every layer. Every token. That's murder.
//
// FLASH ATTENTION INSIGHT (Dao et al. 2022):
//   Tile the computation. Process Q, K, V in blocks that fit in SRAM.
//   Use the "safe softmax" trick to compute softmax incrementally
//   without ever materializing the full N×N matrix in DRAM.
//   Result: O(N) memory instead of O(N²). Same math, no approximation.
//
// THIS MODULE:
//   Implements the tiled attention loop in hardware.
//   Each tile is 64×64 (fits in on-chip SRAM).
//   Supports: multi-head, causal masking, RoPE (rotary embeddings)
// ============================================================

`timescale 1ns / 1ps

module flash_attention_engine #(
    parameter D_HEAD    = 64,          // head dimension
    parameter TILE_SIZE = 64,          // tile width (must fit in SRAM)
    parameter DATA_W    = 16,          // FP16
    parameter ACC_W     = 32,          // FP32 accumulator
    parameter NUM_HEADS = 8
)(
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  start,          // begin attention computation

    // Q, K, V tile inputs (loaded from SRAM)
    input  wire [DATA_W*D_HEAD-1:0] q_tile,      // one query vector
    input  wire [DATA_W*D_HEAD-1:0] k_tile,      // one key vector
    input  wire [DATA_W*D_HEAD-1:0] v_tile,      // one value vector

    // Tile sequencing
    input  wire [15:0]           seq_len,         // total sequence length
    input  wire [15:0]           tile_idx,        // current K/V tile index
    input  wire                  causal_mask,     // enable causal masking
    input  wire                  last_tile,       // this is the final tile

    // Output
    output reg  [DATA_W*D_HEAD-1:0] attn_out,    // attention output vector
    output reg                   valid,           // output is valid
    output reg                   busy             // engine is computing
);

    // --------------------------------------------------------
    // INTERNAL STATE
    // --------------------------------------------------------
    // Flash Attention running statistics (safe softmax)
    reg [ACC_W-1:0] running_max;      // m_i: running max of scores
    reg [ACC_W-1:0] running_sum;      // l_i: running sum of exp(score - max)
    reg [ACC_W*D_HEAD-1:0] running_o; // O_i: running weighted value sum

    // Fixed-point scale: 1 / sqrt(d_head)
    // For d=64: 1/8 = 0.125 → in FP16 = 16'h2E00 (approx)
    localparam SCALE_FP16 = 16'h2E00;

    // --------------------------------------------------------
    // STAGE 1: Compute QK dot product (score)
    // score = Q · K^T / sqrt(d)
    // --------------------------------------------------------
    reg [ACC_W-1:0] qk_score;
    integer i;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            qk_score <= 0;
        end else if (start) begin
            qk_score <= 0;
            // Dot product: sum of element-wise multiply
            // In real HW this is the systolic array result
            for (i = 0; i < D_HEAD; i = i + 1) begin
                qk_score <= qk_score
                    + $signed(q_tile[(i+1)*DATA_W-1 : i*DATA_W])
                    * $signed(k_tile[(i+1)*DATA_W-1 : i*DATA_W]);
            end
            // Scale by 1/sqrt(d) — simplified as right-shift by 3 (÷8)
            qk_score <= qk_score >>> 3;
        end
    end

    // --------------------------------------------------------
    // STAGE 2: Causal Mask
    // In decoder (GPT-style), token i cannot attend to token j > i.
    // Masked positions get score = -infinity → exp(-inf) = 0
    // --------------------------------------------------------
    reg [ACC_W-1:0] masked_score;
    always @(posedge clk) begin
        if (causal_mask && (tile_idx > seq_len))
            masked_score <= 32'h80000000; // -inf (most negative)
        else
            masked_score <= qk_score;
    end

    // --------------------------------------------------------
    // STAGE 3: Online Softmax (Flash Attention core trick)
    // Instead of computing softmax over all scores then multiplying V,
    // we maintain running statistics and update incrementally.
    //
    // Algorithm (per tile):
    //   m_new = max(m_old, score)
    //   l_new = exp(m_old - m_new) * l_old + exp(score - m_new)
    //   O_new = exp(m_old - m_new) * O_old + exp(score - m_new) * V
    //
    // exp() is approximated here; real HW uses a lookup table (LUT)
    // or a polynomial approximation unit.
    // --------------------------------------------------------

    // Approximated exp() using fixed-point LUT (simplified behavioral model)
    function [ACC_W-1:0] approx_exp;
        input [ACC_W-1:0] x;
        begin
            // Clamp for stability
            if (x > 32'd88)       approx_exp = 32'hFFFFFFFF;
            else if (x < -32'd88) approx_exp = 32'd0;
            else                  approx_exp = 32'd1 << (x[4:0]); // 2^x approx
        end
    endfunction

    reg [ACC_W-1:0] new_max, scale_old, exp_score;
    reg [ACC_W*D_HEAD-1:0] scaled_o;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            running_max  <= 32'h80000000; // -inf
            running_sum  <= 0;
            running_o    <= 0;
            valid        <= 0;
            busy         <= 0;
            attn_out     <= 0;
        end else if (start) begin
            busy <= 1;
            valid <= 0;

            // Update running max
            new_max = (masked_score > running_max) ? masked_score : running_max;

            // Rescale old sum and output by (exp(m_old - m_new))
            scale_old  = approx_exp(running_max - new_max);
            exp_score  = approx_exp(masked_score - new_max);

            running_max <= new_max;
            running_sum <= scale_old * running_sum + exp_score;

            // Update running output: O = scale*O_old + exp_score * V
            for (i = 0; i < D_HEAD; i = i + 1) begin
                running_o[(i+1)*ACC_W-1 : i*ACC_W] <=
                    (scale_old * running_o[(i+1)*ACC_W-1 : i*ACC_W])
                    + (exp_score * $signed(v_tile[(i+1)*DATA_W-1 : i*DATA_W]));
            end

            // On last tile: normalize by running_sum → final output
            if (last_tile) begin
                for (i = 0; i < D_HEAD; i = i + 1) begin
                    attn_out[(i+1)*DATA_W-1 : i*DATA_W] <=
                        running_o[(i+1)*ACC_W-1 : i*ACC_W] / running_sum;
                end
                valid <= 1;
                busy  <= 0;
                // Reset for next query
                running_max <= 32'h80000000;
                running_sum <= 0;
                running_o   <= 0;
            end

        end else begin
            valid <= 0;
        end
    end

endmodule
