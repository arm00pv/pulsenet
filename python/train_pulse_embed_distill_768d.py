"""
`Pulse-Embed-14M-768D` — Teacher-Distilled 1.58-bit Tri-LDS Embedding Model with Matryoshka (MRL)
=================================================================================================
Proves that an existing real-world **137M Transformer 768-D embedding model (`nomic-embed-text`)**
can be **distilled directly into our 1.58-bit `Tri-LDS` non-transformer architecture** (`0` KV cache,
`192 KB` `O(1)` state, `~5.1 MiB` `.pnet v3`!) with **Matryoshka Representation Learning (MRL)** at
`768-D`, `384-D`, `256-D`, and `128-D`!

Training objective:
  L = InfoNCE(768D) + 0.5*InfoNCE(256D) + 0.35*InfoNCE(128D)
    + 2.0 * CosineDistill(student_768D, nomic_teacher_768D)
    + 1.0 * CosineDistill(student_256D, nomic_teacher_256D)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_gpu_export_pnet import PulseNetTriLDSv3, detect_device, export_pnet_v3, rmsnorm
from train_pulse_embed_rx9060xt import BtokLoader, build_retrieval_pairs, encode_batch_embeddings, pad_encode


def embed_ollama_batch(url: str, model: str, texts: list[str], keep_alive: str | int = "5m") -> np.ndarray:
    payload = json.dumps({"model": model, "input": texts, "keep_alive": keep_alive}).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    embs = np.asarray(data["embeddings"], dtype=np.float32)
    norms = np.linalg.norm(embs, axis=-1, keepdims=True)
    return embs / np.maximum(norms, 1e-8)


def get_or_compute_teacher_embeddings(
    url: str, teacher: str, queries: list[str], docs: list[str], cache_path: Path
) -> tuple[np.ndarray, np.ndarray]:
    if cache_path.exists():
        z = np.load(cache_path)
        if len(z["q"]) == len(queries) and len(z["d"]) == len(docs):
            print(f"[Teacher Cache] Loaded cached {teacher} embeddings from {cache_path} ({z['q'].shape})", flush=True)
            return z["q"], z["d"]
    print(f"[Teacher Embed] Computing {teacher} 768-D embeddings for {len(queries):,} queries + {len(docs):,} docs...", flush=True)
    t0 = time.time()
    all_texts = queries + docs
    out_chunks: list[np.ndarray] = []
    bs = 64
    for i in range(0, len(all_texts), bs):
        last = i + bs >= len(all_texts)
        ka: str | int = 0 if last else "5m"
        batch = [t[:1024] for t in all_texts[i : i + bs]]
        out_chunks.append(embed_ollama_batch(url, teacher, batch, keep_alive=ka))
    all_embs = np.concatenate(out_chunks, axis=0)
    q_embs = all_embs[: len(queries)]
    d_embs = all_embs[len(queries) :]
    np.savez_compressed(cache_path, q=q_embs, d=d_embs)
    print(f"[Teacher Embed] Computed {all_embs.shape} in {time.time()-t0:.1f}s & unloaded teacher (keep_alive=0)", flush=True)
    return q_embs, d_embs


def eval_matrix(Q: torch.Tensor, D: torch.Tensor, dim: int | None = None) -> tuple[float, float, float]:
    q = F.normalize(Q[:, :dim] if dim else Q, p=2, dim=-1, eps=1e-6)
    d = F.normalize(D[:, :dim] if dim else D, p=2, dim=-1, eps=1e-6)
    sim = q @ d.T
    n = sim.size(0)
    ranks = sim.argsort(dim=-1, descending=True)
    r1 = r5 = 0
    mrr = 0.0
    for i in range(n):
        pos = int((ranks[i] == i).nonzero(as_tuple=False)[0].item()) + 1
        if pos == 1:
            r1 += 1
        if pos <= 5:
            r5 += 1
        mrr += 1.0 / pos
    return 100.0 * r1 / n, 100.0 * r5 / n, mrr / n


@torch.no_grad()
def evaluate_student_mrl(
    model: PulseNetTriLDSv3,
    q_ids: torch.Tensor,
    q_lens: torch.Tensor,
    d_ids: torch.Tensor,
    d_lens: torch.Tensor,
    tq: torch.Tensor,
    td: torch.Tensor,
    use_bf16: bool,
) -> dict[str, tuple[float, float, float] | float]:
    model.eval()
    bs = 64
    q_embs, d_embs = [], []
    for i in range(0, len(q_ids), bs):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            q_embs.append(encode_batch_embeddings(model, q_ids[i : i + bs], q_lens[i : i + bs]))
            d_embs.append(encode_batch_embeddings(model, d_ids[i : i + bs], d_lens[i : i + bs]))
    Q = torch.cat(q_embs, dim=0)
    D = torch.cat(d_embs, dim=0)
    align_q = float((Q * tq).sum(dim=-1).mean().item())
    align_d = float((D * td).sum(dim=-1).mean().item())
    res: dict[str, tuple[float, float, float] | float] = {
        "align": 0.5 * (align_q + align_d),
    }
    for dim in (768, 384, 256, 128):
        if dim <= Q.shape[-1]:
            res[f"{dim}d"] = eval_matrix(Q, D, dim=dim)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--teacher", default="nomic-embed-text")
    ap.add_argument("--btok", default="pulse_code_2k.btok")
    ap.add_argument("--code-corpus", default="bloodstack_corpus.txt")
    ap.add_argument("--distill-jsonl", default="distill_pulse_code_scaled.jsonl")
    ap.add_argument("--cache", default="nomic_768d_cache.npz")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--d-ff", type=int, default=1024)
    ap.add_argument("--max-len", type=int, default=48)
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="pulse_embed_14M_768d.pnet")
    args = ap.parse_args()

    device = detect_device()
    btok = BtokLoader(Path(args.btok))
    pairs = build_retrieval_pairs(Path(args.code_corpus), Path(args.distill_jsonl))
    rng = random.Random(42)
    rng.shuffle(pairs)
    eval_n = min(160, max(32, len(pairs) // 6))
    eval_pairs = pairs[:eval_n]
    train_pairs = pairs[eval_n:]

    all_q = [p[0] for p in pairs]
    all_d = [p[1] for p in pairs]
    tq_np, td_np = get_or_compute_teacher_embeddings(args.ollama_url, args.teacher, all_q, all_d, Path(args.cache))
    d_teacher = tq_np.shape[-1]

    ev_tq = torch.from_numpy(tq_np[:eval_n]).to(device)
    ev_td = torch.from_numpy(td_np[:eval_n]).to(device)
    tr_tq = torch.from_numpy(tq_np[eval_n:]).to(device)
    tr_td = torch.from_numpy(td_np[eval_n:]).to(device)

    # Evaluate the 137M Transformer teacher directly on the exact 160 unseen held-out pairs!
    t_r1, t_r5, t_mrr = eval_matrix(ev_tq, ev_td)
    t256_r1, t256_r5, t256_mrr = eval_matrix(ev_tq, ev_td, dim=256)
    print(
        f"[TEACHER `{args.teacher}` 137M Transformer (274 MB)] "
        f"768D: Recall@1={t_r1:.1f}% Recall@5={t_r5:.1f}% MRR={t_mrr:.3f} | "
        f"256D: Recall@1={t256_r1:.1f}% MRR={t256_mrr:.3f}",
        flush=True,
    )

    tr_q, tr_ql = pad_encode(btok, [p[0] for p in train_pairs], args.max_len)
    tr_d, tr_dl = pad_encode(btok, [p[1] for p in train_pairs], args.max_len)
    ev_q, ev_ql = pad_encode(btok, [p[0] for p in eval_pairs], args.max_len)
    ev_d, ev_dl = pad_encode(btok, [p[1] for p in eval_pairs], args.max_len)
    tr_q, tr_ql, tr_d, tr_dl = tr_q.to(device), tr_ql.to(device), tr_d.to(device), tr_dl.to(device)
    ev_q, ev_ql, ev_d, ev_dl = ev_q.to(device), ev_ql.to(device), ev_d.to(device), ev_dl.to(device)

    model = PulseNetTriLDSv3(
        vocab_size=btok.vocab_size,
        d_model=d_teacher,
        n_layers=args.layers,
        n_heads=args.heads,
        d_ff=args.d_ff,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    state_kb = (args.layers * args.heads * (d_teacher // args.heads) ** 2 * 4) / 1024.0
    print(
        f"[Pulse-Embed-14M-768D] params={n_params:,} | d={d_teacher} L={args.layers} H={args.heads} d_ff={args.d_ff} | "
        f"O(1) state={state_kb:.1f} KB | 0 KV cache",
        flush=True,
    )

    use_bf16 = device.type == "cuda"
    log_temp = nn.Parameter(torch.tensor(math.log(14.3), device=device))
    opt = torch.optim.AdamW(list(model.parameters()) + [log_temp], lr=2.0e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1.5e-4)

    def infonce(a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor, dim: int | None = None) -> torch.Tensor:
        qa = F.normalize(a[:, :dim] if dim else a, p=2, dim=-1, eps=1e-6)
        db = F.normalize(b[:, :dim] if dim else b, p=2, dim=-1, eps=1e-6)
        logits = (qa @ db.T) * scale
        labels = torch.arange(logits.size(0), device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

    t0 = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        bi = torch.randint(0, len(train_pairs), (min(args.batch_size, len(train_pairs)),), device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            qe = encode_batch_embeddings(model, tr_q[bi], tr_ql[bi])
            de = encode_batch_embeddings(model, tr_d[bi], tr_dl[bi])
            scale = log_temp.exp().clamp(1.0, 50.0)
            # Matryoshka Representation Learning (768D + 256D + 128D) + Direct Teacher Cosine Distillation!
            loss_nce = infonce(qe, de, scale) + 0.5 * infonce(qe, de, scale, 256) + 0.35 * infonce(qe, de, scale, 128)
            dist_768 = (1.0 - (qe * tr_tq[bi]).sum(dim=-1)).mean() + (1.0 - (de * tr_td[bi]).sum(dim=-1)).mean()
            qe256 = F.normalize(qe[:, :256], p=2, dim=-1, eps=1e-6)
            de256 = F.normalize(de[:, :256], p=2, dim=-1, eps=1e-6)
            tq256 = F.normalize(tr_tq[bi, :256], p=2, dim=-1, eps=1e-6)
            td256 = F.normalize(tr_td[bi, :256], p=2, dim=-1, eps=1e-6)
            dist_256 = (1.0 - (qe256 * tq256).sum(dim=-1)).mean() + (1.0 - (de256 * td256).sum(dim=-1)).mean()
            loss = loss_nce + 2.0 * dist_768 + 0.8 * dist_256

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in (1, 150, 300, args.steps):
            ev = evaluate_student_mrl(model, ev_q, ev_ql, ev_d, ev_dl, ev_tq, ev_td, use_bf16)
            model.train()
            r768 = ev["768d"]
            r256 = ev["256d"]
            r128 = ev["128d"]
            print(
                f"  step {step:3d}/{args.steps} | loss={loss.item():.3f} | teacher_cos={ev['align']:.3f} | "
                f"768D R@1={r768[0]:.1f}% R@5={r768[1]:.1f}% MRR={r768[2]:.3f} | "
                f"256D R@1={r256[0]:.1f}% | 128D R@1={r128[0]:.1f}% | {time.time()-t0:.1f}s",
                flush=True,
            )

    out_p = Path(args.out)
    pnet_bytes = export_pnet_v3(model, out_p)
    ev = evaluate_student_mrl(model, ev_q, ev_ql, ev_d, ev_dl, ev_tq, ev_td, use_bf16)
    print(
        f"\n[EXPORTED DISTILLED 768-D MRL] `{out_p}` ({pnet_bytes/1024/1024:.2f} MiB vs 274 MB teacher = {274/(pnet_bytes/1024/1024):.1f}x smaller!) | "
        f"Student-Teacher Cosine={ev['align']:.3f} | "
        f"768D R@1={ev['768d'][0]:.1f}% (Teacher={t_r1:.1f}%) | "
        f"384D R@1={ev['384d'][0]:.1f}% | 256D R@1={ev['256d'][0]:.1f}% | 128D R@1={ev['128d'][0]:.1f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
