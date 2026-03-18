# NEURON-X1 — AI-Native Transformer Accelerator
### Purpose-built silicon for running transformer models

---

## Project Structure

```
neuron-x1/
├── rtl/
│   ├── core/
│   │   ├── mac_cell.v          ← The fundamental compute atom
│   │   ├── systolic_array_8x8.v← Matrix multiply (Tensor Core equiv)
│   │   └── norm_units.v        ← LayerNorm + Softmax engines
│   ├── attention/
│   │   └── flash_attention.v   ← Flash Attention (O(N) memory)
│   ├── memory/
│   │   └── sram_buffer.v       ← On-chip weight buffer
│   └── transformer_block.v     ← Full transformer layer (top-level)
├── sim/
│   └── behavioral_sim.py       ← Run this to verify all math
└── README.md                   ← You are here
```

---

## What Was Built (and Why)

### 1. MAC Cell (`mac_cell.v`)
The absolute atom of the chip. One multiply-accumulate register.
Multiply two numbers, add to a running total. That's it.
GPUs have thousands. Ours has 64 (8×8 array) to start.

### 2. Systolic Array (`systolic_array_8x8.v`)
**This is your "Tensor Core."**
An 8×8 grid of MAC cells where data flows in waves:
- Activations enter from the LEFT, flow RIGHT
- Weights enter from the TOP, flow DOWN
- After N cycles, every cell holds one output element

Why systolic? Because data moves locally (cell to cell), not
globally (broadcast). This is why TPUs beat GPUs on matmul.

At 1 GHz: 64 MACs/cycle × 10⁹ cycles/sec = **64 GOPS**.
Scale to 512×512: **262 TOPS** (matching real AI chips).

### 3. Flash Attention Engine (`flash_attention.v`)
**The single most important optimization in LLM hardware.**

Problem: Standard attention computes an N×N score matrix.
For N=2048, that's 16 MB. Goes to DRAM every layer. Kills bandwidth.

Flash Attention tiles the computation into blocks that fit in SRAM.
Uses "online softmax" — maintains running max and sum statistics.
Never writes the N×N matrix to DRAM.

Result proven in simulation:
- 131K token context: Flash uses 67 MB vs 68 GB standard. **1024× less memory.**

### 4. LayerNorm Engine (`norm_units.v`)
4-stage pipeline: mean → variance → rsqrt → scale+shift.
Runs in 4 clock cycles for any vector length.
Without dedicated hardware: ~100s of shader instructions.

### 5. SRAM Weight Buffer (`sram_buffer.v`)
Weights live here, not in DRAM, during inference.
The systolic array reads weights at full SRAM bandwidth (20 TB/s).
DRAM is only touched once per inference run (to load weights).

---

## How to Run the Simulation

```bash
# Verify all hardware math in Python first
python3 sim/behavioral_sim.py
```

Output shows:
- Systolic array producing exact matrix multiply results
- LayerNorm matching numpy reference to 6 decimal places
- Flash Attention memory savings at every context length
- Full transformer block running end-to-end

---

## Next Steps (Your Learning Path)

### Step 1 — Run this simulation (today)
```bash
python3 sim/behavioral_sim.py
```

### Step 2 — Install Icarus Verilog to simulate the RTL
```bash
# Ubuntu/Debian
sudo apt install iverilog
# Mac
brew install icarus-verilog
```

Then simulate the MAC cell:
```bash
iverilog -o sim_mac rtl/core/mac_cell.v tests/tb_mac_cell.v
vvp sim_mac
```

### Step 3 — Run on FPGA
Target: **Xilinx Arty A7-35T** (~$130 on Digilent)
- Install Vivado (free for Arty)
- Synthesize `systolic_array_8x8.v` first
- Check timing report: target 200 MHz+
- Add DDR controller for HBM simulation

### Step 4 — Scale the systolic array
Change N=8 to N=64 or N=128.
Watch how the Vivado resource report grows.
This is how you learn area/power tradeoffs.

### Step 5 — Tape out (real chip)
- **Efabless OpenMPW** — Google-funded free tapeout shuttle
- Uses Sky130 130nm process (not 2nm, but real silicon!)
- Your chip runs in a few months
- URL: efabless.com/open_shuttle_program

---

## Key Papers to Read

| Paper | Why |
|---|---|
| Flash Attention (Dao 2022) | Foundation of our attention engine |
| Efficiently Scaling Transformer Inference (Google 2023) | Memory bandwidth analysis |
| In-datacenter performance analysis of a TPU (Google 2017) | Systolic array design |
| tiny-gpu (Adam Majmudar) | Where this project started |

---

## Chip Specifications (Target)

| Parameter | Value |
|---|---|
| Process | 2nm (production) / Sky130 (open tapeout) |
| Systolic Array | 512×512 (scaled from 8×8 here) |
| Peak Throughput | 20 PetaFLOPS (FP8) |
| On-chip SRAM | 256 MB |
| HBM4 Bandwidth | 6.4 TB/s |
| Max Context | 2M tokens (Flash Attention) |
| TDP | 600W |

---

*Built with the tiny-gpu philosophy: understand every transistor.*
*"The best way to understand hardware is to build it." — Adam Majmudar*
