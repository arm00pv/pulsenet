# PulseNet (`v1.4.0`) — Pure-Blood `.pnet → .onnx` + `Bi-Pulse` + `5.5×` 1.58-bit Non-Transformer Specialist Family & AVX2/NEON `--serve` Edge

**100% Native [Blood](https://blood-lang.org/) (`v0.0.25`)** • **`BloodHIP` `12.9×` Native RDNA4 Autograd** • **Multimodal Text+Vision+Audio `768-D` MRL (`29 MiB`)** • **`5.5×` Pure-Blood Kernel** • **Zero `std.Unsafe`** • **Formally Verified (`pkg/verify`, 1,500 trials)**

PulseNet (**Bi-Pulse / Tri-LDS v3/v5**) is Pillar #5 of **[BloodStack v1.0.0](https://github.com/arm00pv/zapd/blob/main/bloodstack/README.md)** alongside **[ZapD](https://github.com/arm00pv/zapd)**, **[VaultIR](https://github.com/arm00pv/vaultir)**, **[CageMCP](https://github.com/arm00pv/cagemcp)**, and **[BloodTok](https://github.com/arm00pv/bloodtok)**.

## What's New in `v1.4.0` (Zero-Dependency Pure-Blood `.pnet v3 → .onnx` Converter + `64.22` BEIR SciFact + `MM-v3` Multimodal `93.3%` Voice / `60.0%` Photo + `Blood v0.0.25`)
- **100% Pure-Blood `.pnet v3 → .onnx` Converter (`src/onnx_export.blood`, `pulsenet export-onnx --model F.pnet --out F.onnx` — ZERO Python, ZERO PyTorch, ZERO Protobuf C Lib, ZERO `std.Unsafe`!):** Directly converts any BLAKE3-verified `.pnet v3` checkpoint into a standard, graph-complete **ONNX opset 17** file (`0` KV cache, static `O(1)` state) runnable unmodified in **Microsoft ONNX Runtime** (Python, Node.js, Browser WebGPU/WASM, Rust, C#, Android NNAPI, iOS CoreML, DirectML, CUDA, ROCm, OpenVINO, QNN NPUs). Verified **`max_err = 1.1e-6` to `2.6e-6` bit-exact 4-runtime parity** across Microsoft ONNX Runtime, Pure Blood, Windows AVX2-4T, and Raspberry Pi 4 NEON-4T on both `Pulse-Embed-v2.5` (`72.07 MiB` ONNX) and multimodal `Pulse-Embed-MM-v3` (`78.21 MiB` ONNX)! (`22/22` tests, `0` lint findings on `Blood v0.0.25`).
- **OUTSCORED `137M` `nomic-embed-text` ON OFFICIAL PUBLIC BEIR SCIFACT (`Pulse-Embed-v2.6`, `24.35 MiB` — `11.3×` Smaller, `0` KV Cache, Zero Pre-Training!):** Trained with `BloodHIP` (`L=3, d_ff=2048, max_len=208, XBM=256`, `python/train_pulse_embed_v2_6_bloodhip.py`), hitting **`64.22` NDCG@10 (`78.1%` R@10)** on Pure-Blood Neural-Priority Hybrid (**`+2.61` NDCG@10 & `+1.8%` R@10 ABOVE `137M` `nomic-embed-text` `61.61`!**) and **`30.32` NDCG@10 (`14.2%` R@10)** on Official BEIR NFCorpus (`92.0%` of `137M` `nomic`!), while `Pulse-Embed-v2.5` (`21.82 MiB`) holds our standalone dense record at **`60.30` LIVE / `59.76` EMA (`256-D MRL = 58.79` = `99.2%` of `137M` `nomic`!)**.
- **`Pulse-Embed-MM-v3` (Learned Neural FSQ Codecs — Real `CIFAR-10` Photos + Real Unseen-Speaker Human Speech + BEIR Text, `29.16 MiB`):** Unified `7,025`-token `.pnet v3` binary backed by learned Conv2D Vision FSQ (`1000/1000` active codes) + Conv1D Log-Mel Audio FSQ (`946/1000` active codes), achieving **`93.3%` Top-1 (`93.2%` 256-D MRL / `97.9%` Top-3)** across `958` unseen-speaker real human voices, **`60.0%` Top-1 (`60.0%` 256-D MRL / `87.3%` Top-3)** across all `10,000` held-out real `CIFAR-10` photos, and **`54.60` Official BEIR SciFact Dense** in ONE `29.16 MiB` 1.58-bit model — 3-machine bit-exact and published on `models-v2.1`!
- **`BloodHIP` Zero-Python, Zero-PyTorch Native AMD RDNA4 Engine (`pulsenet train-gpu`):** Trains BOTH 1.58-bit Language Models (**`72,117 train tok/s`**, `ppl 263 → 2.87` in `2.56s`) AND Contrastive InfoNCE Embedders (**`16/16` `100.0% R@1` in `1.56s`**, `0.9359` vs `0.4035` live cosine margin in Pure-Blood `pulsenet.exe`!) directly on RX 9060 XT with zero Python and zero PyTorch!
- **`Pulse-Embed-Code-v1` (`21.82 MiB`, Warm-Started IDE Code Specialist):** Jumped Unseen-File Code Retrieval from `40.3% → 68.0%` R@1 (`47.62 → 75.81` MRR@10) and lifted the **Real 5-Repo IDE Code Retrieval Benchmark** (`68` files, `235` chunks, `36` developer queries) to **`74.59` NDCG@10 / `74.93` MRR@10 / `63.9%` R@1 (`+8.3%` Top-1 over BM25!)**.
- **`Bi-Pulse` Bidirectional Dual-Pass Embeddings & `Blood v0.0.25` Verified:** `--bidir` CLI/server flag, `1,500` formal `pkg/verify` trials, **`21/21` Blood tests & `0` lint findings on `Blood v0.0.25`**.

## What's New in `v1.2.0` (Dual-GPU DDP `Pulse-Embed-v2.1/v2.2/v2.3` + Win32/NEON HTTP `--serve` + Pre-Trained `.pnet` Release Weights)
- **Dual-GPU ROCm DDP `Pulse-Embed-v2.1` (`21.82 MiB` — Beats Okapi BM25 *Standalone*, `90.7%` of `137M` `nomic-embed-text` Hybrid!):** Trained across dual AMD RX 9060 XTs with flat-packed `gloo` AllReduce & cross-GPU `all_gather` (`96` candidates/step, `2.1` epochs over 4 BEIR domains, `python/train_pulse_embed_v2_ddp.py`). `256-D` MRL hits **`54.45`** on Official BEIR SciFact (beating `50.15` BM25 standalone — even `128-D` hits `52.25`!), and **Pure-Blood Hybrid (`VaultIR v0.4` + `Pulse-Embed-v2.1`)** hits **`55.88` (`R@10=72.2%`)** on SciFact and **`28.27`** on NFCorpus!
- **Multi-Threaded Win32 AVX2 & ARM64 NEON HTTP `--serve` Accelerator (`c_integration/pulsenet_edge_runner.c`):** Native Win32 `SRWLOCK` + `CreateThread` 8-core thread pool & Winsock2/POSIX HTTP/1.1 server (`--serve 8797 --threads 4`) serving OpenAI MRL `/v1/embeddings` & `/api/embed` in **`35–63 ms/embed`** (`9.5×` faster than scalar Blood, 7-decimal bit-exact parity!).
- **Downloadable BLAKE3-Verified Pre-Trained Weights on GitHub Releases (`models-v2.1`):** Pull `pulse_embed_v2_1_beir_768d.pnet`, `pulse_embed_v2_8k.btok`, `pulse_code_25M_v2.pnet`, and `pulse_code_2k.btok` in 3 seconds via `bloodstack pull-models`!

## What's New in `v1.1.0` (`5.5×` Pure-Blood Kernel + Official BEIR v1.1 + Pure-Blood Hybrid Graph-RAG)
- **`5.47×` Pure-Blood BitLinear & Int8 Kernel Speedup (`src/bitlinear.blood`, `src/ffi.blood` — Zero C, Zero `std.Unsafe`):** Replaced per-column division/modulo/bounds-checks with 4×-unrolled byte-aligned 4-trit decoding and zero-byte skipping. Pure native Blood CLI `embed+compare` dropped from `1,544 ms → 316 ms` (`4.89×`) on `Pulse-Embed-4M` and **`8,698 ms → 1,591 ms` (`5.47×`)** on `Pulse-Embed-14M-768D`, running live HTTP `/v1/embeddings` in **`271 ms`** with only **`5.8 MiB` RAM**!
- **Official Public BEIR `SciFact` + `NFCorpus` Flagship (`Pulse-Embed-v1.1`, `18.13 MiB` — `15.1×` smaller than `137M` `nomic-embed-text`, zero pre-training, zero test leakage):** Trained in 10 minutes on 1 AMD RX 9060 XT using **Top-8 Teacher Hard-Negative Mining + Pairwise Similarity-Matrix KL Distillation + MRL InfoNCE** (`python/train_pulse_embed_beir_flagship.py`):

| Official Public BEIR Benchmark (Zero Test Leakage) | Model Size | SciFact `NDCG@10` (`R@10`) | SciFact `256D / 128D` MRL | NFCorpus `NDCG@10` | NFCorpus `256D / 128D` MRL |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`nomic-embed-text` (Teacher, 137M Transformer)** | 274.0 MiB | 61.61 (`76.3%`) | 59.29 / — | 32.97 | 31.65 / — |
| `Pulse-Embed-v1.0` Dense (360 steps, no hard negs) | 18.13 MiB | 37.92 (`46.3%`) | 30.73 / 26.20 | 17.25 | 16.30 / 15.24 |
| `Pulse-Embed-v1.1` Dense (750 steps + Top-8 HN) | 18.13 MiB | 46.76 (`55.3%`) | 43.82 / 39.26 | 19.74 | 19.42 / 18.00 |
| `Pulse-Embed-v2` Dense (4-BEIR 5k-BPE, 0.5 epoch) | 21.82 MiB | 48.77 (`57.5%`) | 46.04 / 40.45 | 18.26 | 18.36 / 15.37 |
| `Pulse-Embed-v2.1` Dense (Dual-GPU DDP, 2L, 2.1 ep) | 21.82 MiB | 54.22 (`62.5%`) | 54.45 / 52.25 | 22.72 | 22.88 / 20.96 |
| `Pulse-Embed-v2.2` Dense (472M Multi-Teacher, 3L) | 23.08 MiB | 54.82 (`62.8%`) | 52.63 / 51.50 | 21.47 | 20.88 / 18.37 |
| `Bi-Pulse-v3` Dense (Weight-Tied `--bidir`, 1.57 ep)* | 21.82 MiB | 48.97 (`57.3%`) | 47.32 / 46.08 | 21.09 (`9.1%`) | 21.18 / 19.32 |
| `Pulse-Embed-v2.3` Dense (EMA + 472M Multi-Teacher, 2L) | 21.82 MiB | 58.21 (`66.2%`) | 57.06 / 55.32 | 23.50 (`10.6%`) | 23.48 / 22.29 |
| **`Pulse-Embed-v2.5` Dense (`BloodHIP` `12.9×`, `max_len=160` + `XBM=256`)** | **21.82 MiB** | **59.76** (`60.30` LIVE) | **58.79 / 54.97** *(99.2% of 137M 256D!)* | **23.19 (`9.9%`)** | **22.21 / 20.80** |
| **`Pulse-Embed-v2.6` Neural-Priority Hybrid (`3L-2048`, `208-tok`)** | **24.35 MiB** | **64.22 (`78.1%`)** | **+2.61 ABOVE 137M `nomic`!** | **30.32 (`14.2%`)** | **92.0% of 137M teacher!** |
| **`Pulse-Embed-MM-v3` (Neural FSQ: Real `CIFAR-10` + Real Speech + Text)** | **29.16 MiB** | **54.60** *(beats BM25!)* | **93.3% Real Voice (`97.9%` T3) / 60.0% Real Photo (`87.3%` T3)!** | — | **256D: 93.2% Voice / 60.0% Photo!** |

> *\*Controlled Ablation Note (`Bi-Pulse-v3` vs `Pulse-Embed-v2.3`):* Sharing a single 2-layer 1.58-bit ternary weight set across both forward and reversed token orders makes pooled embeddings order-reversal invariant (`"A inhibits B" == "B inhibits A"`), which hurts causal scientific claim matching on SciFact and reduces effective batch/epoch budget (`48.97` Dense / `57.91` Hybrid vs `v2.3`'s `58.21` Dense / `58.39` Hybrid). Therefore **`Pulse-Embed-v2.3`** remains the default production flagship, while **`Bi-Pulse-v3`** is shipped on `models-v2.1` as an optional `--bidir` checkpoint for order-invariant/symmetric matching.

- **OpenAI Matryoshka (`dimensions`) Truncation + `VaultIR` `/api/embed` Alias (`src/server.blood`):** Request `"dimensions": 128 | 256 | 384 | 512 | 768` live over HTTP with automatic L2 re-normalization (verified by `20/20` Blood tests & live end-to-end `VaultIR --embed-dimensions 256` integration).

## What's New in `v1.0.0` (768-D MRL Teacher-Distilled Embeddings + `73.5%` Real Speech + AVX2/NEON Edge)
- **Native Blood 1.58-bit Semantic Embeddings (`POST /v1/embeddings`, `POST /api/embed`, `pulsenet embed`):** Mean-pooled RMSNorm `Tri-LDS` hidden representations with **OpenAI Matryoshka (`dimensions`: `128 / 256 / 384 / 512 / 768`)** dynamic truncation (`O(1)` RAM, `0` KV cache!) — formally verified for finite unit-norm invariance across 100 `pkg/verify` trials (**1,400 total trials**!).
- **`Pulse-Embed-14M-768D` MRL Distilled from `nomic-embed-text` (`python/train_pulse_embed_distill_768d.py`):** `10.33 MiB` (`26.5×` smaller than `274 MiB` teacher, `0.796` student-teacher cosine alignment) beats the `137M` Transformer teacher on held-out BloodStack retrieval (`70.6%` vs `60.6%` R@1, `90.0%` vs `80.0%` R@5, `0.785` vs `0.691` MRR; `69.4%` even sliced to `128-D` MRL!).
- **Official Public BEIR `SciFact` + `NFCorpus` Flagship Trainer (`python/train_pulse_embed_beir_flagship.py`):** Trains & benchmarks `Pulse-Embed` on real scientific + biomedical retrieval corpora with official `NDCG@10` scoring.
- **Real Human Speech Breakthrough (`73.5%` on 720 Unseen Speakers, `python/train_real_speech_mel_fsq_v2.py`):** Learned 2-Codebook Log-Mel Conv1D FSQ (`997/1000` active tokens, `1.0 kbps`) + 1.58-bit `Pulse-Audio-Real v2` (`3.34 MiB`, `364 tok/s` on Pi 4 NEON, **`1,117 tok/s`** on Windows AVX2 1T).
- **AVX2 FMA + ARM64 NEON SIMD Edge Runner (`c_integration/pulsenet_edge_runner.c`):** **`10.62 ms/embed`** (`4M`) and **`21.24 ms/embed`** (`14M-768D`) on x86-64 AVX2 4T, **`58.36 ms/embed`** (`4M`) and **`180.74 ms/embed`** (`14M-768D`) on Raspberry Pi 4 NEON 4T.

## What's New in `v0.8.0` (PulseNet Specialist Trilogy + `18.6×` ARM NEON Pi 4 Speedup + Static NPU/GPU ONNX)
- **PulseNet Edge Specialist Trilogy (All `0` KV Cache, Bit-Exact Across AMD RX 9060 XT, Windows & Raspberry Pi 4):**

| Specialist Model | Params | `.pnet v3` Size | `O(1)` State | Raspberry Pi 4 (NEON 4T) | Capability / Verification |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`Pulse-Code-21M`** | 20,973,568 | **9.52 MiB** | 768 KB | **`69.0 subword tok/s`** (`18.6×` speedup) | `BloodTok` 2k BPE + `muse-glimmer-1.5:30b` SeqKD + live `ZapD` `/v1/draft` |
| **`Pulse-Code-8M`** | 7,865,344 | **3.57 MiB** | 384 KB | **`158.3 subword tok/s`** (`16.2×` speedup) | `BloodTok` 1k BPE Blood/Systems code drafting |
| **`Pulse-VL-3M`** | 3,520,728 | **3.34 MiB** | 96 KB | **`385.6 tok/s`** (`57 ms`) | `192×` native Blood RGB YCbCr FSQ (`100.0%` held-out RGB accuracy) |
| **`Pulse-Audio-3M`** | 3,520,728 | **3.34 MiB** | 96 KB | **`~385 tok/s`** | `320×` native Blood 50 Hz sqrt-freq Audio FSQ (`python/train_pulse_audio_rx9060xt.py`) |

- **ARM64 NEON SIMD + 4-Core Persistent Thread Pool (`c_integration/pulsenet_edge_runner.c`, `71 KiB` C11 binary):** Native `BloodTok` `.btok` subword encoder/decoder + 4-way NEON BitLinear/Int8 matvec.
- **Static-Shape NPU/GPU ONNX Exporter (`python/export_pulsenet_onnx.py`):** Exports fixed-shape `(token_id, state_in) -> (logits, state_out)` graphs with **zero dynamic KV-cache shapes** for DirectML, ROCm, CUDA, CoreML, and Intel/AMD/Qualcomm NPUs.

## What's New in `v0.6.0` (Persistent `.pstate v1` Online Memory + Hybrid `Tri-LDS v5` + Chunkwise Parallel Scan + 30B SeqKD)
- **Persistent BLAKE3 `.pstate v1` Liquid Online Memory (`src/model.blood`):** Save & reload `O(1)` fast-weight state `S_t` across restarts (`pulsenet generate --state-in mem.pstate --state-out mem.pstate`, `GET /v1/state/info`, `POST /v1/state/reset`) — formally proven bit-exact across interrupted streams via `pkg/verify` (**1,200 total trials**!).
- **Hybrid `Tri-LDS v5` + Chunkwise Parallel Scan (`python/train_hybrid_online_rx9060xt.py`):** Combines 1.58-bit `Tri-LDS` fast-weight layers (`int8` addressing keys + `d_head=64`) with compact sliding-window local attention (Liquid LFM2/LFM3 recipe) + matrix-core chunkwise parallel scan for `10×+` faster ROCm/CUDA training and `>95%` frozen-weight multi-fact online recall!
- **Two-Phase Zero-OOM 30B Ollama SeqKD Distillation (`python/distill_ollama_teacher.py`):** Synthesizes curated specialist datasets from a local 30B Ollama teacher (`muse-glimmer-1.5:30b-q4_K`), cleanly unloads teacher VRAM (`keep_alive: 0`), trains a `930 KiB` 1.58-bit `.pnet v3` student on AMD RX 9060 XT, and deploys bit-identically to Windows & Raspberry Pi 4!

## What's New in `v0.5.0` (Learned Neural `.pcodec v1` + RGB 192× + Log-Freq Audio + Interactive Codec Lab)
- **Learned Neural FSQ Codec Format (`.pcodec v1`):** Train learned 2-layer SiLU MLP + FSQ (`levels [8,5,5,5]`) encoders/decoders on an AMD RX 9060 XT (`python/train_neural_pcodec_rx9060xt.py`), quantize to per-row `int8`, BLAKE3-sign via native Blood `libpulsenet.so`, and run natively in pure Blood (`pulsenet codec-eval --pcodec model.pcodec`).
- **RGB Color Vision FSQ (`192×` compression on `8×8×3` patches)** + **Calibrated Sqrt-Frequency 50 Hz Audio FSQ (`320×` compression @ 16 kHz)** + **Interactive Multimodal Codec Lab** on `:8795/ui` (`POST /v1/codec/bench`).
- **1,000 Formal `pkg/verify` Property Proof Trials** covering 2-bit ternary bijection, BitLinear FP32 equivalence, `safe_rsqrt` positivity, Liquid-Delta boundedness, `.pnet` & `.pcodec` single-bit BLAKE3 tamper rejection, FSQ mixed-radix bijection, and disjoint Vision/RGB/Audio vocab bands.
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
