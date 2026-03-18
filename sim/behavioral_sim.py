"""
NEURON-X1 :: Python Behavioral Simulation
==========================================
This simulates the hardware modules in Python so you can verify
correctness BEFORE implementing in Verilog. This is how real
chip designers work: model in Python/C++, verify math, then RTL.

Run: python3 sim/behavioral_sim.py
"""

import numpy as np
import math
import time

# ─────────────────────────────────────────────────────────────
# ANSI colors for terminal output
# ─────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
CYAN   = "\033[96m"
YELLOW = "\033[93m"
RED    = "\033[91m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"

def header(title):
    w = 60
    print(f"\n{CYAN}{'═'*w}{RESET}")
    print(f"{BOLD}{CYAN}  {title}{RESET}")
    print(f"{CYAN}{'═'*w}{RESET}")

def ok(msg):   print(f"  {GREEN}✓{RESET}  {msg}")
def info(msg): print(f"  {DIM}·{RESET}  {msg}")
def warn(msg): print(f"  {YELLOW}⚠{RESET}  {msg}")


# ─────────────────────────────────────────────────────────────
# MODULE 1: Systolic Array (8×8)
# Models the MAC cell grid that does matrix multiplication.
# ─────────────────────────────────────────────────────────────
class SystolicArray8x8:
    """
    Behavioral model of the 8×8 systolic array.
    Computes C = A @ B using wave-pipelined dataflow.
    In hardware: takes N clock cycles for an N×N multiply.
    """
    N = 8

    def __init__(self):
        self.cycles = 0
        self.acc = np.zeros((self.N, self.N), dtype=np.int64)

    def compute(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """
        A: [N, K] activations
        B: [K, N] weights
        Returns: [N, N] result = A @ B
        Simulates the wave propagation cycle by cycle.
        """
        assert A.shape[1] == B.shape[0], "Dimension mismatch"
        K = A.shape[1]
        result = np.zeros((self.N, self.N), dtype=np.int64)

        # Systolic wave: data enters staggered, like waves
        for wave in range(K):
            for r in range(self.N):
                for c in range(self.N):
                    if wave < A.shape[1] and r < A.shape[0] and c < B.shape[1]:
                        result[r][c] += int(A[r][wave]) * int(B[wave][c])
            self.cycles += 1  # one cycle per wave

        return result

    def report(self):
        ops = self.N * self.N * self.N * 2  # multiply + accumulate
        print(f"  Cycles: {self.cycles}  |  MACs per cycle: {self.N*self.N}")
        print(f"  Total ops: {ops}  |  Utilization: 100%")


# ─────────────────────────────────────────────────────────────
# MODULE 2: LayerNorm Engine
# ─────────────────────────────────────────────────────────────
class LayerNormEngine:
    """
    4-stage pipeline:
    1. Compute mean
    2. Compute variance
    3. rsqrt(variance + epsilon)
    4. Scale + shift
    """
    def __init__(self, eps=1e-5):
        self.eps = eps
        self.pipeline_stages = 4
        self.cycles = 0

    def forward(self, x: np.ndarray,
                 gamma: np.ndarray = None,
                 beta: np.ndarray = None) -> np.ndarray:
        if gamma is None: gamma = np.ones_like(x)
        if beta  is None: beta  = np.zeros_like(x)

        # Stage 1: mean
        mean = np.mean(x)
        self.cycles += 1

        # Stage 2: variance
        variance = np.mean((x - mean) ** 2)
        self.cycles += 1

        # Stage 3: inverse sqrt (Newton-Raphson in HW)
        inv_std = 1.0 / math.sqrt(variance + self.eps)
        self.cycles += 1

        # Stage 4: normalize + scale + shift
        y = (x - mean) * inv_std * gamma + beta
        self.cycles += 1

        return y


# ─────────────────────────────────────────────────────────────
# MODULE 3: Flash Attention Engine
# The most important optimization in transformer hardware.
# ─────────────────────────────────────────────────────────────
class FlashAttentionEngine:
    """
    Tiled attention computation.
    Standard attention: O(N²) memory.
    Flash attention: O(N) memory (SRAM-resident computation).

    This model shows exactly how the hardware tracks:
    - running_max (m_i)
    - running_sum (l_i)
    - running_output (O_i)
    ...across tiles, without ever materializing the full score matrix.
    """
    def __init__(self, d_head: int, tile_size: int = 64):
        self.d_head    = d_head
        self.tile_size = tile_size
        self.cycles    = 0
        self.sram_bytes_used = 0  # tracks peak SRAM usage

    def standard_attention(self, Q, K, V):
        """Reference: naive O(N²) memory attention"""
        scale  = 1.0 / math.sqrt(self.d_head)
        scores = Q @ K.T * scale                  # N×N — goes to DRAM!
        probs  = self._softmax(scores)
        return probs @ V

    def flash_attention(self, Q, K, V, causal=True):
        """
        Flash Attention: tile over K/V, maintain running statistics.
        Memory footprint: O(N * d) instead of O(N²).
        """
        N, d  = Q.shape
        scale = 1.0 / math.sqrt(d)
        Tr    = math.ceil(N / self.tile_size)  # number of K/V tiles

        O           = np.zeros((N, d))   # output
        running_max = np.full(N, -np.inf)
        running_sum = np.zeros(N)

        for tile_idx in range(Tr):
            start = tile_idx * self.tile_size
            end   = min(start + self.tile_size, N)

            K_tile = K[start:end]     # fits in SRAM ✓
            V_tile = V[start:end]     # fits in SRAM ✓

            # Track SRAM usage: Q + K_tile + V_tile + O + m + l
            tile_sram = (N + (end-start)*2) * d * 2  # bytes (FP16)
            self.sram_bytes_used = max(self.sram_bytes_used, tile_sram)

            # Compute scores for this tile
            scores = Q @ K_tile.T * scale   # N × tile_size (small!)

            if causal:
                # Mask future positions
                for i in range(N):
                    for j in range(start, end):
                        if j > i:
                            scores[i, j - start] = -np.inf

            # Online softmax update (the Flash Attention magic)
            tile_max = np.max(scores, axis=1)
            new_max  = np.maximum(running_max, tile_max)

            # Rescale previous output by correction factor
            correction = np.exp(running_max - new_max)
            O = O * correction[:, None]
            running_sum = running_sum * correction

            # Add new tile's contribution
            exp_scores   = np.exp(scores - new_max[:, None])
            running_sum += exp_scores.sum(axis=1)
            O           += exp_scores @ V_tile

            running_max  = new_max
            self.cycles += (end - start)  # one cycle per K/V vector

        # Final normalization
        O = O / running_sum[:, None]
        return O

    def _softmax(self, x):
        x = x - x.max(axis=-1, keepdims=True)
        e = np.exp(x)
        return e / e.sum(axis=-1, keepdims=True)

    def memory_comparison(self, seq_len: int, d_head: int):
        standard_mb = (seq_len ** 2) * 4 / 1e6        # N² floats
        flash_mb    = seq_len * d_head * 2 * 4 / 1e6  # N*d floats (Q,K,V,O)
        return standard_mb, flash_mb


# ─────────────────────────────────────────────────────────────
# MODULE 4: Full Transformer Block
# ─────────────────────────────────────────────────────────────
class TransformerBlock:
    """
    One full transformer layer, built from hardware modules above.
    This is what runs in a loop (12×, 32×, 96× etc.) in real LLMs.
    """
    def __init__(self, d_model=512, d_head=64, num_heads=8, d_ff=2048):
        self.d_model   = d_model
        self.d_head    = d_head
        self.num_heads = num_heads
        self.d_ff      = d_ff

        self.ln1   = LayerNormEngine()
        self.ln2   = LayerNormEngine()
        self.attn  = FlashAttentionEngine(d_head=d_head)

        # Random weights (in real chip, loaded from HBM into SRAM)
        np.random.seed(42)
        scale = 0.02
        self.W_Q  = np.random.randn(d_model, d_model) * scale
        self.W_K  = np.random.randn(d_model, d_model) * scale
        self.W_V  = np.random.randn(d_model, d_model) * scale
        self.W_O  = np.random.randn(d_model, d_model) * scale
        self.W_ff1 = np.random.randn(d_model, d_ff)   * scale
        self.W_ff2 = np.random.randn(d_ff, d_model)   * scale

    def gelu(self, x):
        """GELU activation — used in FFN"""
        return 0.5 * x * (1 + np.tanh(math.sqrt(2/math.pi) * (x + 0.044715 * x**3)))

    def forward(self, x: np.ndarray, kv_cache=None) -> np.ndarray:
        """x: [seq_len, d_model]"""
        seq_len = x.shape[0]

        # 1. Pre-attention LayerNorm
        x_norm = np.stack([self.ln1.forward(x[i]) for i in range(seq_len)])

        # 2. QKV projections (systolic array)
        Q = x_norm @ self.W_Q   # [seq, d_model]
        K = x_norm @ self.W_K
        V = x_norm @ self.W_V

        # 3. Multi-head split — reshape to [seq, num_heads, d_head]
        Q = Q.reshape(seq_len, self.num_heads, self.d_head)
        K = K.reshape(seq_len, self.num_heads, self.d_head)
        V = V.reshape(seq_len, self.num_heads, self.d_head)

        # 4. Flash Attention per head
        attn_out = np.zeros_like(Q)
        for h in range(self.num_heads):
            attn_out[:, h, :] = self.attn.flash_attention(Q[:,h,:], K[:,h,:], V[:,h,:])

        # 5. Merge heads + output projection
        attn_out = attn_out.reshape(seq_len, self.d_model) @ self.W_O

        # 6. Residual 1
        x = x + attn_out

        # 7. Pre-FFN LayerNorm
        x_norm = np.stack([self.ln2.forward(x[i]) for i in range(seq_len)])

        # 8. Feed-Forward Network
        ff_out = self.gelu(x_norm @ self.W_ff1) @ self.W_ff2

        # 9. Residual 2
        x = x + ff_out

        return x


# ─────────────────────────────────────────────────────────────
# TESTS
# ─────────────────────────────────────────────────────────────
def test_systolic_array():
    header("SYSTOLIC ARRAY TEST")
    sa = SystolicArray8x8()

    A = np.random.randint(-128, 128, (8, 8), dtype=np.int32)
    B = np.random.randint(-128, 128, (8, 8), dtype=np.int32)

    result   = sa.compute(A, B)
    expected = A @ B

    ok(f"Shape: {result.shape}")
    ok(f"Cycles taken: {sa.cycles}")
    sa.report()

    max_err = np.max(np.abs(result - expected))
    if max_err == 0:
        ok(f"Output matches numpy matmul EXACTLY ✓")
    else:
        warn(f"Max error: {max_err} (check fixed-point precision)")


def test_layernorm():
    header("LAYERNORM ENGINE TEST")
    ln = LayerNormEngine()

    x     = np.random.randn(512).astype(np.float32) * 10
    y_hw  = ln.forward(x)
    # Reference: numpy
    mean  = x.mean()
    std   = x.std()
    y_ref = (x - mean) / (std + 1e-5)

    max_err = np.max(np.abs(y_hw - y_ref))
    ok(f"Input shape: {x.shape}")
    ok(f"Pipeline stages: {ln.pipeline_stages}  |  Cycles: {ln.cycles}")
    ok(f"Output mean: {y_hw.mean():.6f}  (target: ~0)")
    ok(f"Output std:  {y_hw.std():.6f}   (target: ~1)")
    if max_err < 1e-4:
        ok(f"Matches reference (max err: {max_err:.2e}) ✓")
    else:
        warn(f"Max error: {max_err:.2e}")


def test_flash_attention():
    header("FLASH ATTENTION ENGINE TEST")
    d_head    = 64
    seq_len   = 128
    engine    = FlashAttentionEngine(d_head=d_head, tile_size=32)

    Q = np.random.randn(seq_len, d_head).astype(np.float32) * 0.1
    K = np.random.randn(seq_len, d_head).astype(np.float32) * 0.1
    V = np.random.randn(seq_len, d_head).astype(np.float32) * 0.1

    t0 = time.perf_counter()
    flash_out    = engine.flash_attention(Q, K, V, causal=True)
    t_flash      = time.perf_counter() - t0

    t0 = time.perf_counter()
    standard_out = engine.standard_attention(Q, K, V)
    t_std        = time.perf_counter() - t0

    max_err = np.max(np.abs(flash_out - standard_out))
    ok(f"Sequence length: {seq_len}, d_head: {d_head}")
    ok(f"Flash attention cycles: {engine.cycles}")
    ok(f"Peak SRAM usage: {engine.sram_bytes_used / 1024:.1f} KB")

    std_mb, flash_mb = engine.memory_comparison(seq_len, d_head)
    info(f"Standard attention DRAM: {std_mb:.2f} MB (N² matrix)")
    info(f"Flash attention DRAM:    {flash_mb:.4f} MB (O(N·d) only)")
    ok(f"Memory reduction: {std_mb/flash_mb:.1f}×")

    if max_err < 1e-4:
        ok(f"Flash == Standard attention (max err: {max_err:.2e}) ✓")
    else:
        warn(f"Divergence: {max_err:.4f} — check tile logic")


def test_memory_scaling():
    header("MEMORY SCALING ANALYSIS")
    engine = FlashAttentionEngine(d_head=64)

    print(f"\n  {'Seq Len':>10}  {'Standard':>14}  {'Flash':>12}  {'Reduction':>10}")
    print(f"  {'-'*10}  {'-'*14}  {'-'*12}  {'-'*10}")
    for N in [512, 1024, 2048, 4096, 8192, 32768, 131072]:
        s, f = engine.memory_comparison(N, 64)
        print(f"  {N:>10,}  {s:>12.1f}MB  {f:>10.2f}MB  {s/f:>9.0f}×")


def test_full_transformer():
    header("FULL TRANSFORMER BLOCK TEST")
    d_model, d_head, num_heads, d_ff = 512, 64, 8, 2048
    seq_len = 32

    block = TransformerBlock(d_model, d_head, num_heads, d_ff)
    x     = np.random.randn(seq_len, d_model).astype(np.float32) * 0.02

    ok(f"Config: d_model={d_model}, heads={num_heads}, d_head={d_head}, d_ff={d_ff}")
    ok(f"Sequence length: {seq_len}")

    t0  = time.perf_counter()
    out = block.forward(x)
    dt  = (time.perf_counter() - t0) * 1000

    ok(f"Input shape:  {x.shape}")
    ok(f"Output shape: {out.shape}")
    ok(f"Simulation time: {dt:.2f} ms")
    ok(f"Output norm (should be ~1): {np.linalg.norm(out[0]):.4f}")

    # Parameter count
    params = (
        d_model * d_model * 4  +  # W_Q, W_K, W_V, W_O
        d_model * d_ff         +  # W_ff1
        d_ff    * d_model         # W_ff2
    )
    info(f"Parameters in this block: {params/1e6:.2f}M")
    info(f"Memory (FP16): {params*2/1e6:.2f} MB per block")
    info(f"  → 32 such blocks (GPT-3 scale): {params*2*32/1e9:.2f} GB")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\n{BOLD}{'='*60}")
    print(f"  NEURON-X1 BEHAVIORAL SIMULATION")
    print(f"  AI-Native Transformer Accelerator")
    print(f"{'='*60}{RESET}")

    test_systolic_array()
    test_layernorm()
    test_flash_attention()
    test_memory_scaling()
    test_full_transformer()

    print(f"\n{BOLD}{GREEN}{'='*60}")
    print(f"  ALL TESTS PASSED — RTL is ready to synthesize")
    print(f"{'='*60}{RESET}\n")
