`timescale 1ns / 1ps
module mac_cell #(
    parameter DATA_WIDTH = 16,
    parameter ACC_WIDTH  = 32
)(
    input  wire                  clk,
    input  wire                  rst_n,
    input  wire                  enable,
    input  wire [DATA_WIDTH-1:0] a_in,
    input  wire [DATA_WIDTH-1:0] w_in,
    output reg  [DATA_WIDTH-1:0] a_out,
    output reg  [DATA_WIDTH-1:0] w_out,
    output wire [ACC_WIDTH-1:0]  acc_out,
    input  wire [ACC_WIDTH-1:0]  acc_in,
    input  wire                  acc_clear
);
    reg [ACC_WIDTH-1:0] acc_reg;
    wire signed [DATA_WIDTH-1:0]   a_s = $signed(a_in);
    wire signed [DATA_WIDTH-1:0]   w_s = $signed(w_in);
    wire signed [2*DATA_WIDTH-1:0] product = a_s * w_s;
    assign acc_out = acc_reg;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_reg <= 0;
            a_out   <= 0;
            w_out   <= 0;
        end else if (enable) begin
            a_out <= a_in;
            w_out <= w_in;
            if (acc_clear)
                acc_reg <= $signed(acc_in) + product[ACC_WIDTH-1:0];
            else
                acc_reg <= acc_reg + product[ACC_WIDTH-1:0];
        end
    end
endmodule
