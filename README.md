# PulseNet (`v0.2.0`) — Multi-Head 1.58-bit Ternary Liquid-Delta Non-Transformer AI Architecture

**100% Native [Blood](https://blood-lang.org/) (`v0.0.24`)** • **Zero Transformers / Zero KV Cache** • **AMD RX 9060 XT / CUDA GPU -> Raspberry Pi 4 ARM64 Pipeline** • **Zero `std.Unsafe`** • **Formally Verified (`pkg/verify`, 450 trials)**

PulseNet (**Tri-LDS v2**) is Pillar #5 of the native Blood AI stack alongside **[ZapD](https://github.com/arm00pv/zapd)**, **[VaultIR](https://github.com/arm00pv/vaultir)**, **[CageMCP](https://github.com/arm00pv/cagemcp)**, and **[BloodTok](https://github.com/arm00pv/bloodtok)**.

## What's New in `v0.2.0` (`Tri-LDS v2`)
- **Multi-Head Gated Liquid-Delta Recurrence (`n_heads`):** Splits fast-weight state into `H` multi-scale heads (`H×` less O(1) state RAM, `H×` faster per step, long-term + local syntax specialization).
- **BitNet b1.58 Quantization-Aware Training (`STE`) + Full `AdamW` + Per-Row `int8` LM Head:** Eliminates post-training quantization collapse — deployed 1.58-bit ternary inference now matches FP32 STE perplexity!
- **GPU -> Edge Pipeline (`python/train_gpu_export_pnet.py` + `notebooks/PulseNet_GPU_Train.ipynb`):** Train on an **AMD RX 9060 XT** (ROCm / DirectML) or **Google Colab GPU**, export a BLAKE3-verified `.pnet` v2 checkpoint, and run multiplication-free 1.58-bit inference natively on Windows, Linux, macOS, or **ARM64 Raspberry Pi 4** (`pulsenet-v0.2.0-linux-arm64.tar.gz`)!

## What Makes `Tri-LDS` Architecturally Different
Every `PulseBlock` unifies three post-transformer ideas into a single multiplication-free (in ternary inference) recurrence:
1. **Input-Dependent Liquid Decay (`α_t = sigmoid(W_α x_t)`):** Dynamically retains salient context across long streams while flushing noise — zero quadratic attention!
2. **Online Fast-Weight Delta-Rule Memory (`S_t = α_t·S_{t-1} + β_t·(v_t - S_{t-1}k_t) ⊗ k_t^T`):** Actively *erases* stale key-value associations before writing updates in **fixed `O(1)` memory** (`kv_cache_bytes = 0` forever!).
3. **1.58-bit Ternary BitLinear Projections (`{-1, 0, +1}`, 4 weights/byte):** Trains in FP32 via native Blood BPTT, then packs projections **16× smaller** into 2-bit ternary codes and executes inference via **addition/subtraction-only BitLinear matvec** (zero inner-loop multiplications!).
4. **BLAKE3-256 `.pnet` Checkpoints & Formal `pkg/verify` Proofs (450 trials):** Proves 2-bit ternary pack/unpack bijection, BitLinear vs FP32 dot-product equivalence, bounded NaN/Inf-free Liquid-Delta state energy, and single-bit checkpoint tamper detection.

## Quick Start
```bash
# Train live on CPU in pure Blood, quantize to 1.58-bit, verify BLAKE3 .pnet & generate!
pulsenet bench

# Start the live Neural Lab UI + ZapD Mode 2.5 `/v1/draft` endpoint on :8795
pulsenet serve --port 8795
```

## Install via Package Managers
- **Windows (Scoop):** `scoop install arm00pv/pulsenet`
- **macOS / Linux (Homebrew):** `brew install arm00pv/tap/pulsenet`

## License
Apache-2.0
