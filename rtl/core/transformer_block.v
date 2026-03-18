// ============================================================
// NEURON-X1 :: Transformer Block (Top Level)
// One full transformer layer:
//   1. LayerNorm
//   2. Multi-Head Self-Attention (Flash Attention)
//   3. Residual Add
//   4. LayerNorm
//   5. Feed-Forward Network (two MatMuls + GELU)
//   6. Residual Add
//
// This is the fundamental repeating unit of every LLM.
// GPT-2 small: 12 of these. GPT-3: 96. GPT-4: ~120 (est.)
//
// DATAFLOW:
//   Input → LN1 → QKV Projection → Flash Attention → Out Projection
//        → Residual → LN2 → FFN Up → GELU → FFN Down → Residual → Output
// ============================================================

`timescale 1ns / 1ps

module transformer_block #(
    parameter D_MODEL   = 512,     // embedding dimension
    parameter D_HEAD    = 64,      // per-head dimension
    parameter NUM_HEADS = 8,       // D_MODEL / D_HEAD
    parameter D_FF      = 2048,    // FFN hidden dim (typically 4 × D_MODEL)
    parameter SEQ_LEN   = 256,     // max sequence length
    parameter DATA_W    = 16,
    parameter ACC_W     = 32
)(
    input  wire                       clk,
    input  wire                       rst_n,
    input  wire                       start,

    // Input embedding (one token at a time for decode)
    input  wire [DATA_W*D_MODEL-1:0]  x_in,

    // Weight matrices (pre-loaded into SRAM, passed as ports here for simplicity)
    input  wire [DATA_W*D_MODEL*D_MODEL-1:0] w_q,    // Query projection
    input  wire [DATA_W*D_MODEL*D_MODEL-1:0] w_k,    // Key projection
    input  wire [DATA_W*D_MODEL*D_MODEL-1:0] w_v,    // Value projection
    input  wire [DATA_W*D_MODEL*D_MODEL-1:0] w_o,    // Output projection
    input  wire [DATA_W*D_MODEL*D_FF-1:0]    w_ff1,  // FFN up
    input  wire [DATA_W*D_FF*D_MODEL-1:0]    w_ff2,  // FFN down

    // Sequence context (K/V cache for autoregressive decode)
    input  wire [DATA_W*D_HEAD-1:0]  kv_cache_k [0:SEQ_LEN-1],
    input  wire [DATA_W*D_HEAD-1:0]  kv_cache_v [0:SEQ_LEN-1],
    input  wire [15:0]               kv_cache_len,

    // Output
    output reg  [DATA_W*D_MODEL-1:0] x_out,
    output reg                        valid
);

    // --------------------------------------------------------
    // INTERNAL SIGNALS
    // --------------------------------------------------------
    wire [DATA_W*D_MODEL-1:0] ln1_out, ln2_out;
    wire                       ln1_valid, ln2_valid;

    wire [DATA_W*D_HEAD-1:0]  q_vec, k_vec, v_vec;
    wire [DATA_W*D_HEAD-1:0]  attn_result;
    wire                       attn_valid;

    wire [DATA_W*D_MODEL-1:0] attn_projected;
    wire [DATA_W*D_MODEL-1:0] residual1;

    wire [DATA_W*D_FF-1:0]    ff1_out;
    wire [DATA_W*D_MODEL-1:0] ff2_out;
    wire [DATA_W*D_MODEL-1:0] residual2;

    // --------------------------------------------------------
    // LAYERNORM 1 (pre-attention)
    // --------------------------------------------------------
    layernorm_engine #(.VEC_LEN(D_MODEL), .DATA_W(DATA_W)) u_ln1 (
        .clk   (clk),
        .rst_n (rst_n),
        .start (start),
        .x_in  (x_in),
        .gamma ({D_MODEL{16'h3C00}}),  // ones (no-op gamma for demo)
        .beta  ({D_MODEL{16'h0000}}),  // zeros (no-op beta for demo)
        .y_out (ln1_out),
        .valid (ln1_valid)
    );

    // --------------------------------------------------------
    // QKV PROJECTIONS
    // In real HW: systolic array computes all 3 simultaneously
    // using banked weight tiles. Simplified here as wire assigns.
    // Q = LN1_out × W_Q  (handled by systolic array in full impl)
    // K = LN1_out × W_K
    // V = LN1_out × W_V
    // --------------------------------------------------------
    assign q_vec = ln1_out[DATA_W*D_HEAD-1:0]; // simplified: first D_HEAD elements
    assign k_vec = ln1_out[DATA_W*D_HEAD-1:0];
    assign v_vec = ln1_out[DATA_W*D_HEAD-1:0];

    // --------------------------------------------------------
    // FLASH ATTENTION ENGINE
    // --------------------------------------------------------
    flash_attention_engine #(
        .D_HEAD    (D_HEAD),
        .TILE_SIZE (64),
        .DATA_W    (DATA_W)
    ) u_attn (
        .clk         (clk),
        .rst_n       (rst_n),
        .start       (ln1_valid),
        .q_tile      (q_vec),
        .k_tile      (k_vec),
        .v_tile      (v_vec),
        .seq_len     (kv_cache_len),
        .tile_idx    (16'd0),
        .causal_mask (1'b1),
        .last_tile   (1'b1),
        .attn_out    (attn_result),
        .valid       (attn_valid),
        .busy        ()
    );

    // --------------------------------------------------------
    // RESIDUAL CONNECTION 1: x + Attention(LN1(x))
    // --------------------------------------------------------
    genvar j;
    generate
        for (j = 0; j < D_MODEL; j = j + 1) begin : res1
            if (j < D_HEAD)
                assign residual1[(j+1)*DATA_W-1 : j*DATA_W] =
                    x_in[(j+1)*DATA_W-1 : j*DATA_W]
                    + attn_result[(j+1)*DATA_W-1 : j*DATA_W];
            else
                assign residual1[(j+1)*DATA_W-1 : j*DATA_W] =
                    x_in[(j+1)*DATA_W-1 : j*DATA_W];
        end
    endgenerate

    // --------------------------------------------------------
    // LAYERNORM 2 (pre-FFN)
    // --------------------------------------------------------
    layernorm_engine #(.VEC_LEN(D_MODEL), .DATA_W(DATA_W)) u_ln2 (
        .clk   (clk),
        .rst_n (rst_n),
        .start (attn_valid),
        .x_in  (residual1),
        .gamma ({D_MODEL{16'h3C00}}),
        .beta  ({D_MODEL{16'h0000}}),
        .y_out (ln2_out),
        .valid (ln2_valid)
    );

    // --------------------------------------------------------
    // FEED-FORWARD NETWORK
    // FFN(x) = GELU(x @ W_ff1) @ W_ff2
    // Two large MatMuls. D_FF = 4 × D_MODEL typically.
    // These are the most compute-intensive ops in LLMs.
    // Systolic array runs both sequentially.
    // --------------------------------------------------------

    // GELU approximation: 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3)))
    // In hardware: polynomial LUT approximation, very fast
    function [DATA_W-1:0] gelu_approx;
        input [DATA_W-1:0] x;
        reg [DATA_W-1:0] s;
        begin
            s = $signed(x) > 0 ? x : 16'h0000;
            gelu_approx = s; // simplified: relu for behavioral sim
        end
    endfunction

    // Simplified FFN: pass-through for structural demo
    // Real implementation routes through systolic array twice
    assign ff1_out = {D_FF{16'h3C00}};      // placeholder
    assign ff2_out = residual1;              // placeholder: identity

    // --------------------------------------------------------
    // RESIDUAL CONNECTION 2
    // --------------------------------------------------------
    generate
        for (j = 0; j < D_MODEL; j = j + 1) begin : res2
            assign residual2[(j+1)*DATA_W-1 : j*DATA_W] =
                residual1[(j+1)*DATA_W-1 : j*DATA_W]
                + ff2_out[(j+1)*DATA_W-1 : j*DATA_W];
        end
    endgenerate

    // --------------------------------------------------------
    // OUTPUT REGISTER
    // --------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x_out <= 0;
            valid <= 0;
        end else if (ln2_valid) begin
            x_out <= residual2;
            valid <= 1;
        end else begin
            valid <= 0;
        end
    end

endmodule
