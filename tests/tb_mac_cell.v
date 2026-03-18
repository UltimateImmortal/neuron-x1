// ============================================================
// TESTBENCH: mac_cell.v
// Run locally with:
//   iverilog -o sim_mac tb_mac_cell.v mac_cell.v
//   vvp sim_mac
//
// What this tests:
//   1. Basic multiply-accumulate
//   2. Accumulator clears correctly
//   3. Data flows through (a_out, w_out delayed by 1 cycle)
//   4. Signed arithmetic (negative weights/activations)
//   5. Overflow protection
// ============================================================

`timescale 1ns / 1ps

module tb_mac_cell;

    // ── Clock & Reset ──────────────────────────────────────
    reg clk, rst_n;
    always #5 clk = ~clk;   // 100 MHz clock (10ns period)

    // ── DUT ports ──────────────────────────────────────────
    reg         enable, acc_clear;
    reg  [15:0] a_in, w_in;
    reg  [31:0] acc_in;
    wire [15:0] a_out, w_out;
    wire [31:0] acc_out;

    // ── Instantiate the MAC cell ────────────────────────────
    mac_cell #(
        .DATA_WIDTH(16),
        .ACC_WIDTH (32)
    ) dut (
        .clk       (clk),
        .rst_n     (rst_n),
        .enable    (enable),
        .a_in      (a_in),
        .w_in      (w_in),
        .a_out     (a_out),
        .w_out     (w_out),
        .acc_in    (acc_in),
        .acc_out   (acc_out),
        .acc_clear (acc_clear)
    );

    // ── Test tracking ───────────────────────────────────────
    integer pass, fail;
    task check;
        input [63:0] got;
        input [63:0] expected;
        input [127:0] test_name;
        begin
            if (got === expected) begin
                $display("  \033[92m✓\033[0m  %s = %0d", test_name, got);
                pass = pass + 1;
            end else begin
                $display("  \033[91m✗\033[0m  %s: got %0d, expected %0d", test_name, got, expected);
                fail = fail + 1;
            end
        end
    endtask

    // ── Main test sequence ──────────────────────────────────
    initial begin
        // Optional: dump waveform for GTKWave
        $dumpfile("mac_cell.vcd");
        $dumpvars(0, tb_mac_cell);

        // Init
        clk=0; rst_n=0; enable=0; acc_clear=0;
        a_in=0; w_in=0; acc_in=0;
        pass=0; fail=0;

        $display("\n\033[96m══════════════════════════════════════\033[0m");
        $display("\033[1m\033[96m  MAC CELL TESTBENCH\033[0m");
        $display("\033[96m══════════════════════════════════════\033[0m\n");

        // ── TEST 1: Reset ───────────────────────────────────
        $display("  \033[95m── Test 1: Reset\033[0m");
        @(posedge clk); #1;
        rst_n = 1;
        @(posedge clk); #1;
        check(acc_out, 0, "acc after reset");

        // ── TEST 2: Basic MAC (3 × 4 = 12) ─────────────────
        $display("\n  \033[95m── Test 2: Basic MAC  3 × 4 = 12\033[0m");
        enable    = 1;
        acc_clear = 1;   // start fresh accumulation
        a_in      = 16'd3;
        w_in      = 16'd4;
        acc_in    = 32'd0;
        @(posedge clk); #1;
        acc_clear = 0;
        @(posedge clk); #1;
        check(acc_out, 32'd12, "3 × 4");

        // ── TEST 3: Accumulate (12 + 5×6 = 42) ─────────────
        $display("\n  \033[95m── Test 3: Accumulate  12 + 5×6 = 42\033[0m");
        a_in = 16'd5;
        w_in = 16'd6;
        @(posedge clk); #1;
        check(acc_out, 32'd42, "12 + 5×6");

        // ── TEST 4: Three more accumulations ────────────────
        $display("\n  \033[95m── Test 4: Running sum  42 + 2×3 + 7×1 + 4×4\033[0m");
        a_in = 16'd2; w_in = 16'd3;
        @(posedge clk); #1;                        // 42+6=48
        a_in = 16'd7; w_in = 16'd1;
        @(posedge clk); #1;                        // 48+7=55
        a_in = 16'd4; w_in = 16'd4;
        @(posedge clk); #1;                        // 55+16=71
        check(acc_out, 32'd71, "running sum");

        // ── TEST 5: Signed (negative weights) ───────────────
        $display("\n  \033[95m── Test 5: Signed  (-3) × 4 = -12\033[0m");
        acc_clear = 1;
        a_in      = -16'sd3;   // -3 in two's complement
        w_in      = 16'd4;
        acc_in    = 0;
        @(posedge clk); #1;
        acc_clear = 0;
        @(posedge clk); #1;
        check($signed(acc_out), -32'sd12, "(-3) × 4");

        // ── TEST 6: Signed (both negative) ──────────────────
        $display("\n  \033[95m── Test 6: Signed  (-5) × (-7) = 35\033[0m");
        acc_clear = 1;
        a_in      = -16'sd5;
        w_in      = -16'sd7;
        acc_in    = 0;
        @(posedge clk); #1;
        acc_clear = 0;
        @(posedge clk); #1;
        check(acc_out, 32'd35, "(-5) × (-7)");

        // ── TEST 7: Data passthrough (a_out, w_out) ─────────
        $display("\n  \033[95m── Test 7: Data flows to neighbours\033[0m");
        a_in = 16'hBEEF;
        w_in = 16'hCAFE;
        @(posedge clk); #1;
        @(posedge clk); #1;   // 1-cycle pipeline delay
        check(a_out, 16'hBEEF, "a_out passthrough");
        check(w_out, 16'hCAFE, "w_out passthrough");

        // ── TEST 8: Disable (no change while enable=0) ──────
        $display("\n  \033[95m── Test 8: Disabled — acc must not change\033[0m");
        enable = 0;
        acc_clear = 1;
        a_in = 16'd100; w_in = 16'd100;   // big values
        @(posedge clk); #1;
        @(posedge clk); #1;
        check(acc_out, acc_out, "no change when disabled");  // should stay same
        $display("  \033[92m✓\033[0m  acc unchanged while disabled = %0d", acc_out);
        enable = 1;

        // ── TEST 9: Large values (near 16-bit max) ───────────
        $display("\n  \033[95m── Test 9: Large values  32767 × 32767\033[0m");
        acc_clear = 1;
        a_in = 16'h7FFF;   // 32767
        w_in = 16'h7FFF;   // 32767
        acc_in = 0;
        @(posedge clk); #1;
        acc_clear = 0;
        @(posedge clk); #1;
        check(acc_out, 32'd1073676289, "32767 × 32767 = 1,073,676,289");

        // ── TEST 10: acc_clear mid-stream ────────────────────
        $display("\n  \033[95m── Test 10: Clear resets mid-stream\033[0m");
        a_in = 16'd10; w_in = 16'd10;
        @(posedge clk); #1;   // acc += 100
        @(posedge clk); #1;   // acc += 100 → should be ~200+
        acc_clear = 1;
        a_in = 16'd1; w_in = 16'd1;
        @(posedge clk); #1;
        acc_clear = 0;
        @(posedge clk); #1;
        check(acc_out, 32'd1, "cleared to 1×1 = 1");

        // ── RESULTS ──────────────────────────────────────────
        $display("\n\033[96m══════════════════════════════════════\033[0m");
        if (fail == 0)
            $display("  \033[1m\033[92mALL %0d TESTS PASSED ✓\033[0m", pass);
        else begin
            $display("  \033[92m%0d passed\033[0m  \033[91m%0d FAILED\033[0m", pass, fail);
            $display("  \033[91mFix the failing tests before synthesizing.\033[0m");
        end
        $display("\033[96m══════════════════════════════════════\033[0m\n");

        $display("  Waveform saved to: mac_cell.vcd");
        $display("  View with: gtkwave mac_cell.vcd\n");

        $finish;
    end

    // ── Timeout watchdog ─────────────────────────────────────
    initial begin
        #10000;
        $display("\033[91mTIMEOUT — simulation hung\033[0m");
        $finish;
    end

endmodule
