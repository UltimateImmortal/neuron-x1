`timescale 1ns / 1ps
module layernorm_engine #(
    parameter VEC_LEN = 64,
    parameter DATA_W  = 16,
    parameter ACC_W   = 32
)(
    input  wire                      clk,
    input  wire                      rst_n,
    input  wire                      start,
    input  wire [DATA_W*VEC_LEN-1:0] x_in,
    input  wire [DATA_W*VEC_LEN-1:0] gamma,
    input  wire [DATA_W*VEC_LEN-1:0] beta,
    output reg  [DATA_W*VEC_LEN-1:0] y_out,
    output reg                       valid
);
    localparam EPSILON = 32'd1;
    reg [ACC_W-1:0] mean, variance, sum_acc, sq_sum_acc;
    reg [ACC_W-1:0] tmp_diff, tmp_inv_std, tmp_norm;
    reg [3:0] state;
    integer i;

    function [ACC_W-1:0] rsqrt_approx;
        input [ACC_W-1:0] x;
        reg [ACC_W-1:0] y;
        begin
            y = (x > 0) ? (32'd3 * (x>>1) - ((x * (x>>1) * (x>>1)) >> 16)) >> 1 : 32'd1;
            rsqrt_approx = y;
        end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= 0; valid <= 0; sum_acc <= 0;
            sq_sum_acc <= 0; y_out <= 0;
        end else begin
            case (state)
                4'd0: begin
                    valid <= 0;
                    if (start) begin sum_acc <= 0; state <= 1; end
                end
                4'd1: begin
                    sum_acc = 0;
                    for (i = 0; i < VEC_LEN; i = i + 1)
                        sum_acc = sum_acc + $signed(x_in[(i+1)*DATA_W-1 -: DATA_W]);
                    mean  <= sum_acc / VEC_LEN;
                    state <= 2;
                end
                4'd2: begin
                    sq_sum_acc = 0;
                    for (i = 0; i < VEC_LEN; i = i + 1) begin
                        tmp_diff = $signed(x_in[(i+1)*DATA_W-1 -: DATA_W]) - mean;
                        sq_sum_acc = sq_sum_acc + (tmp_diff * tmp_diff);
                    end
                    variance <= sq_sum_acc / VEC_LEN;
                    state    <= 3;
                end
                4'd3: begin
                    tmp_inv_std = rsqrt_approx(variance + EPSILON);
                    for (i = 0; i < VEC_LEN; i = i + 1) begin
                        tmp_diff = $signed(x_in[(i+1)*DATA_W-1 -: DATA_W]) - mean;
                        tmp_norm = (tmp_diff * tmp_inv_std) >> 8;
                        y_out[(i+1)*DATA_W-1 -: DATA_W] <=
                            tmp_norm * $signed(gamma[(i+1)*DATA_W-1 -: DATA_W])
                            + $signed(beta[(i+1)*DATA_W-1 -: DATA_W]);
                    end
                    valid <= 1;
                    state <= 0;
                end
                default: state <= 0;
            endcase
        end
    end
endmodule
