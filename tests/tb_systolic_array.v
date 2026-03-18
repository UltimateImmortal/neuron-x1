`timescale 1ns / 1ps
module tb_systolic_array;
    reg clk, rst_n, enable, acc_clear;
    reg  [127:0] a_in, w_in;
    wire [2047:0] result_out;
    wire done;
    systolic_array_8x8 dut(.clk(clk),.rst_n(rst_n),.enable(enable),.acc_clear(acc_clear),.a_in(a_in),.w_in(w_in),.result_out(result_out),.done(done));
    always #5 clk=~clk;
    function [31:0] res; input integer r,c; res=result_out[(r*8+c+1)*32-1-:32]; endfunction
    integer pass,fail;
    task check; input [63:0] got,exp; input [255:0] nm;
        if($signed(got)===$signed(exp)) begin $display("  \033[92m✓\033[0m  %s = %0d",nm,$signed(got)); pass=pass+1; end
        else begin $display("  \033[91m✗\033[0m  %s: got %0d exp %0d",nm,$signed(got),$signed(exp)); fail=fail+1; end
    endtask
    initial begin
        $dumpfile("systolic_array.vcd"); $dumpvars(0,tb_systolic_array);
        clk=0;rst_n=0;enable=0;acc_clear=0;a_in=0;w_in=0;pass=0;fail=0;
        $display("\n\033[96m════════════════════════════════════\033[0m");
        $display("\033[1m\033[96m  SYSTOLIC ARRAY 8x8 TESTBENCH\033[0m");
        $display("\033[96m════════════════════════════════════\033[0m\n");
        @(posedge clk);#1;rst_n=1;enable=1;

        // ── Test 1 ───────────────────────────────────────────
        // A=[[1,2],[3,4]]  B=[[3,4],[0,0]]
        // C[0][0]=1*3+2*0=3... wait, B cols:
        // B[0][0]=3, B[1][0]=0 → C[0][0]=1*3+2*0=3? No.
        // Redefine: A=[[1,2],[3,4]], B=[[3,0],[4,0]]
        // C[0][0]=1*3+2*4=11, C[1][0]=3*3+4*4=25
        //
        // Systolic staggering rule:
        //   a_in[row r] at cycle t carries A[r][t-r]  (stagger by row index)
        //   w_in[col c] at cycle t carries B[t-c][c]  (stagger by col index)
        //
        // t=0: row0=A[0][0]=1  row1=A[1][-1]=0   col0=B[0][0]=3  col1=B[-1][1]=0
        // t=1: row0=A[0][1]=2  row1=A[1][0]=3    col0=B[1][0]=4  col1=B[0][1]=0
        // t=2: row0=A[0][2]=0  row1=A[1][1]=4    col0=B[2][0]=0  col1=B[1][1]=0
        $display("  \033[95m-- Test 1: 2x2 matmul (staggered)\033[0m");
        acc_clear=1;
        a_in={112'b0, 16'd0, 16'd1};   // row1=0, row0=1
        w_in={112'b0, 16'd0, 16'd3};   // col1=0, col0=3
        @(posedge clk);#1; acc_clear=0;
        a_in={112'b0, 16'd3, 16'd2};   // row1=3, row0=2
        w_in={112'b0, 16'd0, 16'd4};   // col1=0, col0=4
        @(posedge clk);#1;
        a_in={112'b0, 16'd4, 16'd0};   // row1=4, row0=0
        w_in=0;
        @(posedge clk);#1;
        a_in=0; w_in=0;
        repeat(12)@(posedge clk);#1;
        wait(done);@(posedge clk);#1;
        check(res(0,0),32'd11,"C[0][0]=1*3+2*4=11");
        check(res(1,0),32'd25,"C[1][0]=3*3+4*4=25");

        // ── Test 2: Zero matrix ──────────────────────────────
        $display("\n  \033[95m-- Test 2: Zero matrix\033[0m");
        acc_clear=1; a_in=0;
        w_in={112'b0,16'd9,16'd9};
        @(posedge clk);#1;acc_clear=0;a_in=0;w_in=0;
        repeat(12)@(posedge clk);#1;
        wait(done);@(posedge clk);#1;
        check(res(0,0),32'd0,"0*B=0");
        check(res(7,7),32'd0,"0*B C[7][7]=0");

        // ── Test 3: Accumulator clears ───────────────────────
        $display("\n  \033[95m-- Test 3: Accumulator clears\033[0m");
        acc_clear=1;a_in={112'b0,16'd0,16'd5};w_in={112'b0,16'd0,16'd5};
        @(posedge clk);#1;acc_clear=0;a_in=0;w_in=0;
        repeat(12)@(posedge clk);#1;wait(done);@(posedge clk);#1;
        acc_clear=1;a_in={112'b0,16'd0,16'd3};w_in={112'b0,16'd0,16'd3};
        @(posedge clk);#1;acc_clear=0;a_in=0;w_in=0;
        repeat(12)@(posedge clk);#1;wait(done);@(posedge clk);#1;
        check(res(0,0),32'd9,"after clear: 3*3=9 not 34");

        $display("\n\033[96m════════════════════════════════════\033[0m");
        if(fail==0) $display("  \033[1m\033[92mALL %0d TESTS PASSED ✓\033[0m",pass);
        else $display("  \033[92m%0d passed\033[0m \033[91m%0d FAILED\033[0m",pass,fail);
        $display("\033[96m════════════════════════════════════\033[0m\n");
        $finish;
    end
    initial begin #1000000;$display("TIMEOUT");$finish;end
endmodule
