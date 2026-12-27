"""
Resumable Multi-Teacher SeqKD Campaign + `Pulse-Code-25M` Scaled 1.58-bit Trainer (AMD RX 9060 XT)
==================================================================================================
Designed for `throne` (Dual AMD RX 9060 XT, 30.5 GB VRAM, 180 GB NVMe):
  - **Resumable JSONL Teacher Synthesis:** Tracks completed prompt IDs on disk so you can stop and
    resume overnight campaigns cleanly across `muse-glimmer-1.5:30b-q4_K` and/or `qwen3.8:27b`
    (with `num_ctx=2048, think=false` for 100%-VRAM speed ~6-8s/prompt and `keep_alive=0` cleanup!).
  - **Scaled `Pulse-Code-25M` Student (`22.6M` params, `vocab=2048` BloodTok BPE, `0` KV cache!):**
    `d_model=512, n_layers=6, n_heads=8, d_ff=1024` -> exports a BLAKE3-256 verified **`~7.5 MiB`**
    1.58-bit `.pnet v3` checkpoint + `pulse_code_2k.btok` runnable bit-identically on Windows,
    Linux `throne`, and Raspberry Pi 4 ARM64 Cortex-A72 (`pulsenet-edge --btok`)!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

from train_gpu_export_pnet import PulseNetTriLDSv3, detect_device, export_pnet_v3
from train_pulse_code_bpe_rx9060xt import BloodTokBpe

SCALED_CURRICULUM = [
    # 1. Native Blood / Systems / Memory Safety
    "Write a concise systems guide explaining why zero-GC value semantics and explicit mutability eliminate tail-latency spikes in local AI inference servers.",
    "Write a clean C11 function implementing addition/subtraction-only 1.58-bit ternary matrix-vector multiplication packed 4 trits per byte.",
    "Write a concise JSON-RPC 2.0 MCP tool call and response example for reading a file under a sandboxed root directory with secret redaction.",
    "Explain how BLAKE3-256 trailer verification detects single-bit corruption in binary neural network checkpoints (.pnet) and tokenizer vocabularies (.btok).",
    "Write a clean Python implementation of Finite Scalar Quantization (FSQ) with levels [8, 5, 5, 5] and Straight-Through Estimator gradients.",
    "Explain why per-row symmetric int8 quantization for the LM head combined with 1.58-bit ternary recurrent layers eliminates post-training perplexity collapse.",
    "Write a concise explanation of Rendezvous Hashing (HRW) for deterministic prefix-cache routing across multiple local LLM replicas.",
    "Write a clean C11 BPE subword encoder that replays ordered (left, right) merge pairs in-place with zero dynamic allocations inside the inner loop.",
    # 2. Agent Tool Calling, Security & Structured JSON
    "Output a valid JSON tool schema for `vaultir_search` accepting `query` (string), `top_k` (integer 1-20), and optional `scope` (string).",
    "Output a valid JSON tool schema for `cagemcp_guard` that scans untrusted RAG text for API keys, bearer tokens, and indirect prompt injections.",
    "Write 5 concise defensive rules for preventing indirect prompt injection when injecting retrieved repository chunks into an LLM system prompt.",
    "Write a compact OpenAI-compatible `/v1/chat/completions` JSON request demonstrating a pinned system prefix, memory slice, and user turn.",
    "Explain how deterministic SortById ordering of retrieved RAG chunks preserves KV-cache prefix hits across consecutive agent turns.",
    "Write a short Python ctypes wrapper loading a native shared library (`libpulsenet.so` / `pulsenet.dll`) with explicit argtypes and restype.",
    "Explain the difference between a 50 Hz audio FSQ tokenizer (320x compression at 16 kHz) and raw PCM waveform modeling for edge speech agents.",
    "Write a concise debugging checklist for diagnosing ROCm/HIP strided batched GEMM faults on RDNA 4 GPUs (contiguous tensors, explicit matmul).",
    # 3. Non-Transformer Architecture & Online Learning
    "Explain mathematically how the Gated Delta-Rule update S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T performs one step of online associative memory descent.",
    "Explain why chunkwise parallel scan (chunk size C=32) accelerates gated linear/delta recurrence by 40x-50x on modern GPU matrix cores compared to sequential loops.",
    "Explain how a hybrid architecture combining 1.58-bit Liquid-Delta layers with periodic sliding-window RoPE attention achieves both O(1) memory and sharp recall.",
    "Write a concise design for persistent `.pstate` fast-weight state snapshots that let an edge agent remember session context across restarts with zero retraining.",
    "Explain Sequence-Level Knowledge Distillation (SeqKD) and how a 30B local teacher model transfers coding style and JSON reliability into an 8M-30M edge student.",
    "Write a clean pseudocode loop for Mode 2.5 speculative decoding fusing a deterministic Suffix Automaton (SAM) drafter with a 1.58-bit neural drafter.",
    "Write a concise comparison table of FP32 Transformer vs 1.58-bit Tri-LDS memory usage at 32k context length on an 8 GB Raspberry Pi 4.",
    "Write a minimal HTTP/1.1 keep-alive response builder in C or pseudocode that injects custom X-ZapD diagnostic headers before CRLF-CRLF.",
]


def query_ollama(url: str, model: str, prompt: str, num_predict: int, keep_alive: str | int) -> str:
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "keep_alive": keep_alive,
            "options": {"temperature": 0.4, "num_predict": num_predict, "num_ctx": 2048},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    ans = str(data.get("response", "")).strip()
    return ans if ans else str(data.get("thinking", "")).strip()


def run_resumable_synthesis(url: str, teacher: str, jsonl_path: Path, max_new: int, num_predict: int) -> str:
    existing: dict[str, dict] = {}
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("prompt") and rec.get("response"):
                    existing[rec["prompt"]] = rec
            except Exception:
                pass

    todo = [p for p in SCALED_CURRICULUM if p not in existing][:max_new]
    print(f"[SeqKD Resumable] Already cached={len(existing)} | Generating {len(todo)} new examples from `{teacher}`...", flush=True)
    if todo:
        with jsonl_path.open("a", encoding="utf-8") as fp:
            for i, p in enumerate(todo):
                ka: str | int = 0 if i == len(todo) - 1 else "5m"
                t0 = time.time()
                ans = query_ollama(url, teacher, p, num_predict=num_predict, keep_alive=ka)
                rec = {"prompt": p, "response": ans, "teacher": teacher}
                fp.write(json.dumps(rec) + "\n")
                fp.flush()
                existing[p] = rec
                print(f"  [{i+1:2d}/{len(todo)}] {len(ans):4d} chars in {time.time()-t0:.1f}s (keep_alive={ka})", flush=True)

    parts = [f"### Prompt:\n{r['prompt']}\n### Pulse-Code Answer:\n{r['response']}\n\n" for r in existing.values()]
    txt = "".join(parts)
    jsonl_path.with_suffix(".txt").write_text(txt, encoding="utf-8")
    print(f"[SeqKD Corpus Ready] {len(existing)} examples ({len(txt):,} bytes) saved to {jsonl_path.with_suffix('.txt')}", flush=True)
    return txt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--teacher", default="muse-glimmer-1.5:30b-q4_K")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--num-predict", type=int, default=260)
    ap.add_argument("--skip-teacher", action="store_true")
    ap.add_argument("--code-corpus", default="bloodstack_corpus.txt")
    ap.add_argument("--dataset", default="distill_pulse_code_scaled.jsonl")
    ap.add_argument("--vocab-size", type=int, default=2048)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--d-ff", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--btok-out", default="pulse_code_2k.btok")
    ap.add_argument("--pnet-out", default="pulse_code_25M.pnet")
    args = ap.parse_args()

    lib_path = os.environ.get("PULSENET_LIB_PATH", "libpulsenet.so")
    ds_path = Path(args.dataset)
    if args.skip_teacher and ds_path.with_suffix(".txt").exists():
        distill_txt = ds_path.with_suffix(".txt").read_text(encoding="utf-8", errors="ignore")
    else:
        distill_txt = run_resumable_synthesis(args.ollama_url, args.teacher, ds_path, args.max_new, args.num_predict)

    # Also merge our earlier 8-prompt 30B dataset if present!
    prev_txt_p = Path("distill_muse_glimmer_30b.txt")
    if prev_txt_p.exists():
        distill_txt = prev_txt_p.read_text(encoding="utf-8", errors="ignore") + "\n" + distill_txt

    code_txt = Path(args.code_corpus).read_text(encoding="utf-8", errors="ignore")
    full_txt = (distill_txt * 8) + "\n" + code_txt
    print(f"[Scaled Corpus] code={len(code_txt):,} B | 30B_distill={len(distill_txt):,} B (x8) | blended={len(full_txt):,} B", flush=True)

    bpe = BloodTokBpe.train(full_txt, vocab_size=args.vocab_size, name="pulse-code-2k")
    btok_bytes = bpe.save_btok(Path(args.btok_out), lib_path)
    print(f"[BloodTok .btok] Saved `{args.btok_out}` ({btok_bytes/1024:.1f} KiB, vocab={len(bpe.token_bytes)})", flush=True)

    t0 = time.time()
    all_ids = bpe.encode(full_txt)
    comp = len(full_txt.encode("utf-8")) / max(1, len(all_ids))
    print(f"[Tokenized] {len(all_ids):,} BPE subword tokens ({comp:.2f}x compression!) in {time.time()-t0:.1f}s", flush=True)

    device = detect_device()
    split = int(len(all_ids) * 0.92)
    train_data = torch.tensor(all_ids[:split], dtype=torch.long, device=device)
    val_data = torch.tensor(all_ids[split:], dtype=torch.long, device=device)

    V = len(bpe.token_bytes)
    model = PulseNetTriLDSv3(vocab_size=V, d_model=args.d_model, n_layers=args.layers, n_heads=args.heads, d_ff=args.d_ff).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=2e-4)
    n_params = sum(p.numel() for p in model.parameters())
    state_kb = (args.layers * args.heads * (args.d_model // args.heads) ** 2 * 4) / 1024.0
    print(f"[Pulse-Code-25M] params={n_params:,} | vocab={V} | d={args.d_model} L={args.layers} H={args.heads} d_ff={args.d_ff} | O(1) state={state_kb:.1f} KB", flush=True)

    seq_len = 64
    batch_size = 24
    use_bf16 = device.type == "cuda"
    t0 = time.time()
    for step in range(1, args.steps + 1):
        ix = torch.randint(0, len(train_data) - seq_len - 1, (batch_size,), device=device)
        x = torch.stack([train_data[i : i + seq_len] for i in ix])
        y = torch.stack([train_data[i + 1 : i + seq_len + 1] for i in ix])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, 55, 110, 165, args.steps):
            model.eval()
            with torch.no_grad():
                vix = torch.randint(0, len(val_data) - seq_len - 1, (16,), device=device)
                vx = torch.stack([val_data[i : i + seq_len] for i in vix])
                vy = torch.stack([val_data[i + 1 : i + seq_len + 1] for i in vix])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    vloss = F.cross_entropy(model(vx).reshape(-1, V), vy.reshape(-1)).item()
            model.train()
            print(f"  step {step:3d}/{args.steps} | train_loss={loss.item():.3f} | val_bpe_ppl={math.exp(min(vloss,20)):.2f} | {time.time()-t0:.1f}s", flush=True)

    pnet_bytes = export_pnet_v3(model, Path(args.pnet_out))
    print(f"\n[EXPORTED] `{args.pnet_out}` ({pnet_bytes/1024:.1f} KiB = {pnet_bytes/1024/1024:.2f} MiB, 1.58-bit BLAKE3 .pnet v3!)", flush=True)

    model.eval()
    with torch.no_grad():
        for prompt in ["pub fn ", "### Pulse-Code Answer:\n"]:
            seq = bpe.encode(prompt)
            for _ in range(40):
                inp = torch.tensor([seq[-64:]], dtype=torch.long, device=device)
                nxt = int(model(inp)[0, -1].argmax().item())
                seq.append(nxt)
            print(f"\n--- Subword Preview (`{prompt.strip()}`) ---\n{bpe.decode(seq)}", flush=True)


if __name__ == "__main__":
    main()
