"""
BloodStack Real-Codebase IDE Retrieval Benchmark (5 Native Blood Repositories).

Evaluates real-world developer code-search queries across ALL 5 native Blood repositories
(`ZapD`, `VaultIR`, `CageMCP`, `BloodTok`, `PulseNet` — real `.blood`, `.c`, `.py` source files!)
comparing:
  1. Okapi BM25 Only (lexical code-aware tokenization)
  2. `Pulse-Embed-v2.3` (`21.82 MiB` 1.58-bit Tri-LDS, 256-D MRL via live `:8797` AVX2 server)
  3. Pure-Blood Calibrated Hybrid (`VaultIR v0.5.0` BM25 + `Pulse-Embed-v2.3` 256-D MRL)

Metrics: Official `NDCG@10`, `MRR@10`, `Recall@1`, `Recall@5`, and query latency!
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


AI_ROOT = Path(r"c:\Users\andre\OneDrive\Documents\AI")
REPOS = ["ZapD", "VaultIR", "CageMCP", "BloodTok", "PulseNet"]

# 36 Real Developer IDE Queries -> Exact ground-truth file basenames across all 5 repos!
CODE_QUERIES: List[Tuple[str, List[str]]] = [
    ("lossless greedy speculative verification rollback token loop", ["verify.blood", "controller.blood", "main.blood"]),
    ("suffix automaton fast draft proposal token matching", ["sam.blood", "engine.blood"]),
    ("prefix cache integrity hash ctxir memory slice ordering", ["ctxir.blood", "chunk.blood"]),
    ("auto-healing proxy upstream replica failover circuit breaker", ["proxy.blood"]),
    ("score calibrated hybrid fusion bm25 cosine margin integer", ["engine.blood"]),
    ("zero-regex automatic subject predicate object graph triple extraction", ["engine.blood"]),
    ("typed temporal knowledge graph multi-hop bfs query", ["engine.blood"]),
    ("4x unrolled int8 cosine similarity quantization vector", ["vector.blood"]),
    ("code-aware camelCase snake_case okapi bm25 inverted index", ["bm25.blood"]),
    ("matryoshka embed dimensions http client ollama fallback", ["embed_client.blood"]),
    ("blake3 authenticated binary vault persistence vir format", ["engine.blood", "chunk.blood"]),
    ("json-rpc stdio mcp server vault remember search forget", ["mcp.blood"]),
    ("capability firewall tool policy allow deny rule check", ["policy.blood", "gateway.blood"]),
    ("zero-regex api key secret redactor prompt injection scanner", ["redact.blood"]),
    ("tamper-evident blake3 hash chained audit log b3log", ["audit.blood"]),
    ("byte-level bpe merge training vocabulary encoding decoding", ["bpe.blood", "vocab.blood"]),
    ("tiktoken cl100k o200k base64 rank file loader", ["tiktoken.blood"]),
    ("pretokenizer unicode whitespace contraction splitting", ["pretok.blood"]),
    ("4x unrolled byte-aligned 4-trit bitlinear zero byte skipping", ["bitlinear.blood", "ffi.blood"]),
    ("1.58-bit ternary pack unpack weight quantization scale", ["bitlinear.blood"]),
    ("bidirectional dual pass forward backward reversal invariant embedding", ["model.blood"]),
    ("liquid delta state space recurrence O(1) memory zero kv cache", ["model.blood"]),
    ("persistent pstate blake3 checkpoint serialization reload", ["model.blood"]),
    ("openai v1 embeddings matryoshka dimensions truncation l2 norm", ["server.blood"]),
    ("finite scalar quantization fsq rgb image patch haar codec", ["codec.blood"]),
    ("8-band goertzel spectral audio 50hz fsq waveform codec", ["codec.blood"]),
    ("learned neural fsq pcodec per-row int8 serialization", ["codec.blood"]),
    ("win32 srwlock condition variable persistent thread pool avx2", ["pulsenet_edge_runner.c"]),
    ("arm64 neon simd ternary bitlinear matvec raspberry pi", ["pulsenet_edge_runner.c"]),
    ("winsock2 posix http server v1 embeddings edge accelerator", ["pulsenet_edge_runner.c"]),
    ("dual-gpu gloo allreduce multi-teacher pairwise kl distillation", ["train_pulse_embed_v2_2_multiteacher.py", "train_pulse_embed_v2_3_ema.py"]),
    ("shadow weight ema exponential moving average ste qat", ["train_pulse_embed_v2_3_ema.py", "train_bi_pulse_v3_ddp.py"]),
    ("bidirectional sequence reversal padded tensor gpu fusion", ["train_bi_pulse_v3_ddp.py"]),
    ("bloodstack 60 second unified control plane mcp installer", ["bloodstack.ps1", "bloodstack.sh"]),
    ("hardware scorecard ram latency benchmark showcase", ["bench_showcase.py"]),
    ("c-abi zero unsafe shared library export blake3 bitlinear dot", ["ffi.blood"]),
]


def code_tokens(text: str) -> List[str]:
    # Split camelCase & snake_case just like VaultIR's code-aware BM25!
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return re.findall(r"[a-z0-9]+", s.lower())


def build_bm25(docs: List[str], queries: List[str]) -> np.ndarray:
    doc_toks = [code_tokens(d) for d in docs]
    N = len(docs)
    df: Counter[str] = Counter()
    for toks in doc_toks:
        for w in set(toks):
            df[w] += 1
    avgdl = sum(len(t) for t in doc_toks) / max(1, N)
    tf_list = [Counter(t) for t in doc_toks]
    scores = np.zeros((len(queries), N), dtype=np.float32)
    k1, b = 1.5, 0.75
    for qi, q in enumerate(queries):
        q_toks = code_tokens(q)
        for di, tf in enumerate(tf_list):
            dl = len(doc_toks[di])
            sc = 0.0
            for w in q_toks:
                f = tf.get(w, 0)
                if f == 0:
                    continue
                idf = math.log(1.0 + (N - df[w] + 0.5) / (df[w] + 0.5))
                sc += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / avgdl))
            scores[qi, di] = sc
    return scores


def embed_via_http(url: str, text: str, dims: int = 256) -> np.ndarray:
    payload = json.dumps({"model": "pulse-embed", "input": text[:700], "dimensions": dims}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json", "Connection": "close"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    v = np.asarray(data["data"][0]["embedding"], dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / max(n, 1e-8)


def eval_scores(scores: np.ndarray, doc_files: List[str], queries: List[Tuple[str, List[str]]]) -> Tuple[float, float, float, float]:
    ndcgs, mrrs, r1s, r5s = [], [], [], []
    for qi, (_q, targets) in enumerate(queries):
        tset = set(targets)
        order = np.argsort(-scores[qi])
        # Deduplicate ranked files by best chunk score (standard file-level IDE retrieval!)
        seen: List[str] = []
        seen_set = set()
        for idx in order:
            fn = doc_files[int(idx)]
            if fn not in seen_set:
                seen_set.add(fn)
                seen.append(fn)
                if len(seen) >= 10:
                    break
        # MRR@10, R@1, R@5, NDCG@10
        rr = 0.0
        dcg = 0.0
        for rank, fn in enumerate(seen, start=1):
            if fn in tset:
                if rr == 0.0:
                    rr = 1.0 / rank
                dcg += 1.0 / math.log2(rank + 1.0)
        idcg = sum(1.0 / math.log2(r + 1.0) for r in range(1, min(len(tset), 10) + 1))
        ndcgs.append(100.0 * dcg / max(idcg, 1e-8))
        mrrs.append(100.0 * rr)
        r1s.append(100.0 if (seen and seen[0] in tset) else 0.0)
        r5s.append(100.0 if any(fn in tset for fn in seen[:5]) else 0.0)
    return float(np.mean(ndcgs)), float(np.mean(mrrs)), float(np.mean(r1s)), float(np.mean(r5s))


def calibrated_hybrid(bm25: np.ndarray, dense: np.ndarray, w_dense: float = 0.45) -> np.ndarray:
    b_norm = bm25 / np.maximum(bm25.max(axis=1, keepdims=True), 1e-6)
    d_mean = dense.mean(axis=1, keepdims=True)
    d_std = np.maximum(dense.std(axis=1, keepdims=True), 1e-6)
    d_norm = (np.clip((dense - d_mean) / (3.0 * d_std), -1.0, 2.5) + 1.0) / 3.5
    return (1.0 - w_dense) * b_norm + w_dense * d_norm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8797)
    ap.add_argument("--label", default="Pulse-Embed-v2.3")
    ap.add_argument("--dims", type=int, default=256)
    args = ap.parse_args()
    embed_url = f"http://127.0.0.1:{args.port}/v1/embeddings"
    doc_texts: List[str] = []
    doc_files: List[str] = []
    for repo in REPOS:
        rdir = AI_ROOT / repo
        for pat in ["src/*.blood", "c_integration/*.c", "bloodstack/*", "python/train_*.py"]:
            for p in sorted(rdir.glob(pat)):
                if not p.is_file() or p.stat().st_size > 250_000:
                    continue
                txt = p.read_text(encoding="utf-8", errors="ignore")
                # Take header + core signature summary (up to 3 clean windows per file)
                step = 1800
                for start in range(0, min(len(txt), 5400), step):
                    chunk = f"search_document: {repo}/{p.name} {txt[start : start + 700]}"
                    doc_texts.append(chunk)
                    doc_files.append(p.name)

    print(f"[BloodStack IDE Code Benchmark] {len(set(doc_files))} unique real files | {len(doc_texts)} chunks | {len(CODE_QUERIES)} developer queries", flush=True)

    q_texts = [q for q, _ in CODE_QUERIES]
    t0 = time.perf_counter()
    bm25_mat = build_bm25(doc_texts, q_texts)
    bm25_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    d_embs = np.stack([embed_via_http(embed_url, d, dims=args.dims) for d in doc_texts], axis=0)
    idx_s = time.perf_counter() - t1

    t2 = time.perf_counter()
    q_embs = np.stack([embed_via_http(embed_url, f"search_query: {q}", dims=args.dims) for q in q_texts], axis=0)
    q_ms = ((time.perf_counter() - t2) * 1000.0) / len(q_texts)

    dense_mat = q_embs @ d_embs.T
    hyb_mat = calibrated_hybrid(bm25_mat, dense_mat, w_dense=0.40)

    b_ndcg, b_mrr, b_r1, b_r5 = eval_scores(bm25_mat, doc_files, CODE_QUERIES)
    d_ndcg, d_mrr, d_r1, d_r5 = eval_scores(dense_mat, doc_files, CODE_QUERIES)
    h_ndcg, h_mrr, h_r1, h_r5 = eval_scores(hyb_mat, doc_files, CODE_QUERIES)

    print(f"\n[Latency] Indexed {len(doc_texts)} chunks in {idx_s:.1f}s | Avg neural {args.dims}-D MRL query: {q_ms:.1f} ms | BM25 total: {bm25_ms:.1f} ms\n")
    print("| Retrieval Engine (5 Real BloodStack Repos, 36 IDE Queries) | NDCG@10 | MRR@10 | Recall@1 | Recall@5 |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    print(f"| VaultIR Code-Aware Okapi BM25 Only | {b_ndcg:.2f} | {b_mrr:.2f} | {b_r1:.1f}% | {b_r5:.1f}% |")
    print(f"| {args.label} Dense (21.8 MiB, {args.dims}-D MRL) | {d_ndcg:.2f} | {d_mrr:.2f} | {d_r1:.1f}% | {d_r5:.1f}% |")
    print(f"| **Pure-Blood Calibrated Hybrid (`VaultIR v0.5` + `{args.label}`)** | **{h_ndcg:.2f}** | **{h_mrr:.2f}** | **{h_r1:.1f}%** | **{h_r5:.1f}%** |")


if __name__ == "__main__":
    main()
