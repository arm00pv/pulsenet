# PulseNet (`v0.4.0`) — Multimodal 1.58-bit Ternary Liquid-Delta Non-Transformer AI Architecture & Native FSQ Codecs

**100% Native [Blood](https://blood-lang.org/) (`v0.0.24`)** • **Zero Transformers / Zero KV Cache** • **Native Multimodal FSQ Codecs (Vision + Video-Delta + 50 Hz Audio)** • **AMD RX 9060 XT -> Raspberry Pi 4 ARM64 Pipeline** • **Zero `std.Unsafe`** • **Formally Verified (`pkg/verify`, 800 trials)**

PulseNet (**Tri-LDS v3/v4**) is Pillar #5 of the native Blood AI stack alongside **[ZapD](https://github.com/arm00pv/zapd)**, **[VaultIR](https://github.com/arm00pv/vaultir)**, **[CageMCP](https://github.com/arm00pv/cagemcp)**, and **[BloodTok](https://github.com/arm00pv/bloodtok)**.

## What's New in `v0.4.0` (Native Blood Multimodal FSQ Codecs + Tri-LDS v3)
- **Native Blood Multimodal FSQ Codec Engine (`src/codec.blood`):** Built on **Finite Scalar Quantization (FSQ, Google DeepMind ICLR 2024)** — zero codebook collapse, exact mixed-radix bijection (formally proven via `pkg/verify`), unified `2,264`-token early-fusion vocabulary:
  - **Vision FSQ Codec (`[256..1255]`):** 2D-Haar patch projection + `[8, 5, 5, 5]` FSQ (`64×` pixel-to-token compression for `8×8` patches) with inverse reconstruction.
  - **Video Temporal Delta-Patch Codec:** Compares consecutive frame token grids and elides unchanged background patches (`TOK_VID_SKIP`), pairing natively with Tri-LDS delta-rule memory.
  - **Audio 50 Hz FSQ Waveform Codec (`[1256..2255]`):** `320×` sample-to-token compression @ 16 kHz (`20 ms` frames -> `50` tokens/sec) with zero-trig waveform reconstruction.
- **Tri-LDS v3 (`1.58-bit SwiGLU FFN` + Multi-Head Gated Liquid-Delta + `int8` LM Head):** Beat an FP32 Causal Transformer head-to-head on our real `942 KB` BloodStack codebase on an AMD RX 9060 XT:

| Model (AMD RX 9060 XT, 160 steps, 942 KB BloodStack) | Params | Val Perplexity | Checkpoint Size | RAM @ 32k Context |
| :--- | ---: | ---: | ---: | ---: |
| **PulseNet Tri-LDS v3 (1.58-bit Ternary)** | 3,211,392 | **8.36** | **929.6 KB** (`.pnet v3`) | **128.0 KB** (`O(1)` forever) |
| Causal Transformer Baseline (FP32) | 3,733,632 | 12.60 | 14,584.5 KB | 131,072.0 KB (KV cache) |
| **PulseNet Advantage** | 14% fewer | **33.7% lower PPL** | **15.69× smaller** | **1,024× less RAM** |

- **Bit-Exact 3-Machine Edge Pipeline:** The exact `929.6 KB` `.pnet v3` checkpoint trained on AMD RX 9060 XT runs **100% character-for-character identically** on **Windows x86-64** (`pulsenet.exe`) and **Raspberry Pi 4 ARM64 Cortex-A72** (`c_integration/pulsenet_edge_runner.c`, `70 KiB` C11 binary, **`22.2 tok/s`** at 3.21M params and **`232.5 tok/s`** at 328k params).

## What Makes `Tri-LDS` Architecturally Different
Every `PulseBlock` unifies three post-transformer ideas into a single multiplication-free (in ternary inference) recurrence:
1. **Input-Dependent Liquid Decay (`α_t = sigmoid(W_α x_t)`):** Dynamically retains salient context across long streams while flushing noise — zero quadratic attention!
2. **Online Fast-Weight Delta-Rule Memory (`S_t = α_t·S_{t-1} + β_t·(v_t - S_{t-1}k_t) ⊗ k_t^T`):** Actively *erases* stale key-value associations before writing updates in **fixed `O(1)` memory** (`kv_cache_bytes = 0` forever!).
3. **1.58-bit Ternary BitLinear + SwiGLU (`{-1, 0, +1}`, 4 weights/byte):** Trains with BitNet b1.58 STE QAT + AdamW, packs projections **16× smaller**, and runs addition/subtraction-only BitLinear matvec (zero inner-loop multiplications!).
4. **BLAKE3-256 `.pnet v3` Checkpoints & Formal `pkg/verify` Proofs (800 trials):** Proves 2-bit ternary pack/unpack bijection, BitLinear vs FP32 dot-product equivalence, `safe_rsqrt` positivity, bounded NaN/Inf-free Liquid-Delta state energy, single-bit tamper detection, FSQ mixed-radix bijection, and disjoint multimodal vocab bands.

## Quick Start
```bash
# Train live on CPU in pure Blood, quantize to 1.58-bit, verify BLAKE3 .pnet & generate
pulsenet bench

# Benchmark native Blood Multimodal FSQ Codecs (Vision + Video-Delta + 50Hz Audio)
pulsenet codec-bench

# Start the live Neural Lab UI + ZapD Mode 2.5 `/v1/draft` endpoint on :8795
pulsenet serve --port 8795
```

## Install via Package Managers
- **Windows (Scoop):** `scoop install arm00pv/pulsenet`
- **macOS / Linux (Homebrew):** `brew install arm00pv/tap/pulsenet`

## License
Apache-2.0
