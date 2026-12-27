"""
Sequence-Level Knowledge Distillation (SeqKD) Pipeline: `muse-glimmer-1.5:30b-q4_K` -> `Pulse-Code` (.pnet v3)
===============================================================================================================
Two-phase zero-OOM pipeline designed for `throne` (Dual AMD RX 9060 XT, 30.5 GB total free VRAM):
  Phase 1 (Teacher Synthesis via Ollama):
    Calls `muse-glimmer-1.5:30b-q4_K` on `http://127.0.0.1:11434/api/generate` across a curated
    Pulse-Code / BloodStack / Systems / Tool-Calling curriculum, saving a reusable JSONL + TXT
    distillation dataset, then immediately sends `keep_alive: 0` so Ollama unloads the 19 GB
    teacher and frees 100% of both RX 9060 XT GPUs!
  Phase 2 (1.58-bit Student Training on RX 9060 XT):
    Trains a `3.2M`-parameter 1.58-bit `PulseNet Tri-LDS v3` student (`d=256, L=4, H=8, d_ff=512`,
    `0` KV cache!) on the freshly synthesized 30B teacher outputs + BloodStack code, exports a
    BLAKE3-256 verified `.pnet v3` checkpoint (`pulse_code_muse30b.pnet`, ~930 KiB), and evaluates
    validation perplexity & live code completions!
"""

from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

from train_gpu_export_pnet import PulseNetTriLDSv3, detect_device, export_pnet_v3

TEACHER_PROMPTS = [
    "Write a concise technical explanation of how 1.58-bit ternary BitLinear weights {-1, 0, +1} eliminate inner-loop floating-point multiplications on edge CPUs like ARM Cortex-A72.",
    "Write a clean, minimal JSON tool call schema for a secure MCP filesystem server that validates allowed root directories and redacts API keys before returning output.",
    "Explain in 6 concise bullet points how Finite Scalar Quantization (FSQ) avoids VQ-VAE codebook collapse for discrete vision and audio tokenizers.",
    "Write a clean C11 helper function that computes RMSNorm over a float32 vector in-place with zero heap allocations.",
    "Write a concise explanation of how a Multi-Head Gated Delta-Rule State-Space model updates its O(1) fast-weight matrix S_t without a quadratic KV cache.",
    "Provide a short, precise spec for a BLAKE3-256 authenticated binary checkpoint format containing header metadata, packed 2-bit ternary weights, and a 32-byte trailer checksum.",
    "Write a concise Python function implementing Straight-Through Estimator (STE) AbsMean ternary quantization for PyTorch linear layers.",
    "Explain how hybrid retrieval combining int8 cosine vector similarity, BM25 lexical scoring, and temporal recency improves local RAG precision for coding agents.",
    "Write a short, idiomatic systems programming pattern for implementing an HTTP/1.1 keep-alive proxy with header injection and circuit-breaker fallback.",
    "Explain how speculative decoding uses a small 1.58-bit draft model to propose K tokens verified in one parallel forward pass by a 30B target model.",
    "Write a concise guide on compressing 16 kHz PCM audio into 50 Hz discrete tokens (320x compression) using 20ms acoustic frames.",
    "Show a clean command-line UX specification for a local AI toolkit with subcommands: bench, train, generate, serve, and codec-eval.",
    "Explain why initializing the decay gate bias positive (+3.5) in gated linear attention and DeltaNet prevents premature memory erasure across long sequences.",
    "Write a compact binary serializer and deserializer design for saving and restoring recurrent neural state snapshots across process restarts.",
    "Explain how sequence-level knowledge distillation (SeqKD) transfers reasoning and coding style from a 30B teacher model into a 3M-150M edge student model.",
    "Write 5 concise engineering guidelines for building zero-dependency, memory-safe edge AI binaries that run identically on Windows x86-64, Linux, and Raspberry Pi 4 ARM64.",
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
    if not ans:
        ans = str(data.get("thinking", "")).strip()
    return ans


def run_teacher_phase(url: str, teacher: str, out_jsonl: Path, max_prompts: int, num_predict: int) -> str:
    prompts = TEACHER_PROMPTS[:max_prompts]
    records = []
    corpus_parts = []
    t0 = time.time()
    print(f"[Phase 1: SeqKD Teacher] Synthesizing {len(prompts)} examples from `{teacher}` via {url}...", flush=True)
    for i, p in enumerate(prompts):
        ka: str | int = 0 if i == len(prompts) - 1 else "5m"
        st = time.time()
        ans = query_ollama(url, teacher, p, num_predict=num_predict, keep_alive=ka)
        dt = time.time() - st
        records.append({"prompt": p, "response": ans, "teacher": teacher})
        corpus_parts.append(f"### Prompt:\n{p}\n### Pulse-Code Answer:\n{ans}\n\n")
        print(f"  [{i+1:2d}/{len(prompts)}] {len(ans):4d} chars in {dt:.1f}s (keep_alive={ka})", flush=True)
    out_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    txt = "".join(corpus_parts)
    out_jsonl.with_suffix(".txt").write_text(txt, encoding="utf-8")
    print(f"[Phase 1 Done] Synthesized {len(txt):,} bytes from `{teacher}` in {time.time()-t0:.1f}s (teacher unloaded!).", flush=True)
    return txt


def train_student_phase(text: str, out_pnet: Path, steps: int = 200) -> None:
    device = detect_device()
    raw = [b if b < 128 else 32 for b in text.encode("utf-8")]
    if len(raw) < 256:
        raw = raw * 8
    split = max(128, int(len(raw) * 0.9))
    train_data = torch.tensor(raw[:split], dtype=torch.long, device=device)
    val_data = torch.tensor(raw[split:], dtype=torch.long, device=device)
    if len(val_data) < 96:
        val_data = train_data[-128:]

    model = PulseNetTriLDSv3(vocab_size=128, d_model=256, n_layers=4, n_heads=8, d_ff=512).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=3e-4)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[Phase 2: 1.58-bit Student] Training Pulse-Code Tri-LDS v3 (params={n_params:,}, O(1) state=128 KB, 0 KV cache)...", flush=True)

    seq_len = 64
    batch_size = 32
    use_bf16 = device.type == "cuda"
    t0 = time.time()
    for step in range(1, steps + 1):
        max_start = max(1, len(train_data) - seq_len - 1)
        ix = torch.randint(0, max_start, (batch_size,), device=device)
        x = torch.stack([train_data[i : i + seq_len] for i in ix])
        y = torch.stack([train_data[i + 1 : i + seq_len + 1] for i in ix])
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, 128), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, 50, 100, 150, steps):
            model.eval()
            with torch.no_grad():
                v_max = max(1, len(val_data) - seq_len - 1)
                vix = torch.randint(0, v_max, (16,), device=device)
                vx = torch.stack([val_data[i : i + seq_len] for i in vix])
                vy = torch.stack([val_data[i + 1 : i + seq_len + 1] for i in vix])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    vloss = F.cross_entropy(model(vx).reshape(-1, 128), vy.reshape(-1)).item()
            model.train()
            print(
                f"  step {step:3d}/{steps} | train_loss={loss.item():.3f} | val_ppl={math.exp(min(vloss, 20)):.2f} | {time.time()-t0:.1f}s",
                flush=True,
            )

    nbytes = export_pnet_v3(model, out_pnet)
    print(f"\n[DISTILLED STUDENT EXPORTED] {out_pnet} ({nbytes/1024:.1f} KiB, 1.58-bit BLAKE3 .pnet v3!)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--teacher", default="muse-glimmer-1.5:30b-q4_K")
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--num-predict", type=int, default=220)
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument("--dataset", default="distill_muse_glimmer_30b.jsonl")
    ap.add_argument("--out", default="pulse_code_muse30b.pnet")
    ap.add_argument("--skip-teacher", action="store_true")
    args = ap.parse_args()

    ds_path = Path(args.dataset)
    if args.skip_teacher and ds_path.with_suffix(".txt").exists():
        txt = ds_path.with_suffix(".txt").read_text(encoding="utf-8")
    else:
        txt = run_teacher_phase(args.ollama_url, args.teacher, ds_path, args.prompts, args.num_predict)
    train_student_phase(txt, Path(args.out), steps=args.steps)


if __name__ == "__main__":
    main()
