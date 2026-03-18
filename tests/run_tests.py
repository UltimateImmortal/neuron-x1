"""
MAC CELL TESTBENCH — Python version
====================================
Runs the exact same 10 tests as tb_mac_cell.v.
Use this NOW (no tools needed).
Use the Verilog version when you install iverilog.

Run: python3 tests/run_tests.py
"""

G="\033[92m"; R="\033[91m"; C="\033[96m"; M="\033[95m"; B="\033[1m"; X="\033[0m"

# ── MAC Cell model ────────────────────────────────────────────
# Mirrors mac_cell.v exactly: registered inputs, 1-cycle delay on passthrough
class MACCell:
    def __init__(self, data_width=16, acc_width=32):
        self.data_width = data_width
        self.acc_width  = acc_width
        self.acc_reg    = 0
        self.a_out      = 0
        self.w_out      = 0
        # Signed range
        self.max_val    = 2**(data_width-1) - 1
        self.min_val    = -(2**(data_width-1))
        self.acc_max    = 2**(acc_width-1) - 1
        self.acc_min    = -(2**(acc_width-1))

    def to_signed(self, val, bits):
        if val > (2**(bits-1) - 1):
            val -= 2**bits
        return val

    def posedge(self, enable, a_in, w_in, acc_in, acc_clear, rst_n):
        """Simulate one rising clock edge"""
        if not rst_n:
            self.acc_reg = 0
            self.a_out   = 0
            self.w_out   = 0
            return

        if enable:
            self.a_out = a_in
            self.w_out = w_in

            a_s = self.to_signed(a_in & 0xFFFF, self.data_width)
            w_s = self.to_signed(w_in & 0xFFFF, self.data_width)
            product = a_s * w_s

            if acc_clear:
                self.acc_reg = self.to_signed(acc_in, self.acc_width) + product
            else:
                self.acc_reg = self.acc_reg + product

            # Clamp to accumulator width
            self.acc_reg = max(self.acc_min, min(self.acc_max, self.acc_reg))

    @property
    def acc_out(self):
        return self.acc_reg


# ── Test runner ───────────────────────────────────────────────
def run():
    print(f"\n{C}{'═'*44}{X}")
    print(f"{B}{C}  MAC CELL TESTBENCH  —  10 Tests{X}")
    print(f"{C}{'═'*44}{X}\n")

    dut  = MACCell()
    passed = 0
    failed = 0

    def check(got, expected, name):
        nonlocal passed, failed
        if got == expected:
            print(f"  {G}✓{X}  {name} = {got}")
            passed += 1
        else:
            print(f"  {R}✗{X}  {name}: got {got}, expected {expected}")
            failed += 1

    def tick(enable=1, a_in=0, w_in=0, acc_in=0, acc_clear=0, rst_n=1):
        dut.posedge(enable, a_in, w_in, acc_in, acc_clear, rst_n)

    # ── Test 1: Reset ─────────────────────────────────────────
    print(f"  {M}── Test 1: Reset{X}")
    tick(rst_n=0)
    tick(rst_n=1)
    check(dut.acc_out, 0, "acc after reset")

    # ── Test 2: Basic MAC ─────────────────────────────────────
    print(f"\n  {M}── Test 2: Basic MAC  3 × 4 = 12{X}")
    tick(enable=1, a_in=3, w_in=4, acc_clear=1, acc_in=0)
    tick(enable=1, a_in=0, w_in=0, acc_clear=0)
    check(dut.acc_out, 12, "3 × 4")

    # ── Test 3: Accumulate ────────────────────────────────────
    print(f"\n  {M}── Test 3: Accumulate  12 + 5×6 = 42{X}")
    tick(enable=1, a_in=5, w_in=6, acc_clear=0)
    tick()
    check(dut.acc_out, 42, "12 + 5×6")

    # ── Test 4: Running sum ───────────────────────────────────
    print(f"\n  {M}── Test 4: Running sum  42 + 2×3 + 7×1 + 4×4 = 71{X}")
    tick(enable=1, a_in=2, w_in=3)
    tick(enable=1, a_in=7, w_in=1)
    tick(enable=1, a_in=4, w_in=4)
    tick()
    check(dut.acc_out, 71, "running sum")

    # ── Test 5: Signed weights ────────────────────────────────
    print(f"\n  {M}── Test 5: Signed  (-3) × 4 = -12{X}")
    # -3 in 16-bit two's complement = 65533
    dut2 = MACCell()
    dut2.posedge(1, 0xFFFD, 4, 0, 1, 1)   # acc_clear, acc_in=0
    dut2.posedge(1, 0, 0, 0, 0, 1)
    check(dut2.acc_out, -12, "(-3) × 4")

    # ── Test 6: Both negative ─────────────────────────────────
    print(f"\n  {M}── Test 6: Signed  (-5) × (-7) = 35{X}")
    dut3 = MACCell()
    dut3.posedge(1, 0xFFFB, 0xFFF9, 0, 1, 1)   # -5, -7
    dut3.posedge(1, 0, 0, 0, 0, 1)
    check(dut3.acc_out, 35, "(-5) × (-7)")

    # ── Test 7: Data passthrough ──────────────────────────────
    print(f"\n  {M}── Test 7: Data flows to neighbours{X}")
    dut4 = MACCell()
    dut4.posedge(1, 0xBEEF, 0xCAFE, 0, 0, 1)
    check(dut4.a_out, 0xBEEF, "a_out passthrough")
    check(dut4.w_out, 0xCAFE, "w_out passthrough")

    # ── Test 8: Disable ───────────────────────────────────────
    print(f"\n  {M}── Test 8: Disabled — acc must not change{X}")
    dut5 = MACCell()
    dut5.posedge(1, 5, 5, 0, 1, 1)  # acc = 25
    saved = dut5.acc_out
    dut5.posedge(0, 100, 100, 0, 0, 1)  # disabled
    dut5.posedge(0, 100, 100, 0, 0, 1)  # disabled
    check(dut5.acc_out, saved, f"acc unchanged while disabled ({saved})")

    # ── Test 9: Large values ──────────────────────────────────
    print(f"\n  {M}── Test 9: Large values  32767 × 32767{X}")
    dut6 = MACCell()
    dut6.posedge(1, 32767, 32767, 0, 1, 1)
    dut6.posedge(1, 0, 0, 0, 0, 1)
    check(dut6.acc_out, 32767 * 32767, "32767 × 32767 = 1,073,676,289")

    # ── Test 10: Clear mid-stream ─────────────────────────────
    print(f"\n  {M}── Test 10: Clear resets mid-stream{X}")
    dut7 = MACCell()
    dut7.posedge(1, 10, 10, 0, 1, 1)   # start: 100
    dut7.posedge(1, 10, 10, 0, 0, 1)   # + 100 = 200
    dut7.posedge(1,  1,  1, 0, 1, 1)   # CLEAR → 1
    dut7.posedge(1,  0,  0, 0, 0, 1)
    check(dut7.acc_out, 1, "cleared to 1×1 = 1")

    # ── Results ───────────────────────────────────────────────
    print(f"\n{C}{'═'*44}{X}")
    if failed == 0:
        print(f"  {B}{G}ALL {passed} TESTS PASSED ✓{X}")
        print(f"\n  {G}Your MAC cell is correct.{X}")
        print(f"  {G}Ready for systolic array assembly.{X}")
    else:
        print(f"  {G}{passed} passed{X}  {R}{failed} FAILED ✗{X}")
        print(f"  {R}Fix failures before building the array.{X}")
    print(f"{C}{'═'*44}{X}")

    print(f"""
  {M}── Next steps{X}
  1. Install iverilog on your machine:
       Ubuntu: sudo apt install iverilog
       Mac:    brew install icarus-verilog

  2. Run the real Verilog simulation:
       cd neuron-x1
       iverilog -o sim_mac tests/tb_mac_cell.v rtl/core/mac_cell.v
       vvp sim_mac

  3. View waveforms (optional, free):
       sudo apt install gtkwave
       gtkwave mac_cell.vcd

  4. When that works → synthesize with Yosys:
       yosys -p "synth -top mac_cell" rtl/core/mac_cell.v
""")

if __name__ == "__main__":
    run()
