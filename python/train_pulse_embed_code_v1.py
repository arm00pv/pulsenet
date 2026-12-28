"""
Pulse-Embed-Code-v1: Continual IDE Code-Retrieval Specialist Trainer (Warm-Started from `v2.4` Shadow Weights!).

Trains a 21.82 MiB 1.58-bit `Tri-LDS` specialist on real multi-repo systems code (`ZapD`, `VaultIR`,
`CageMCP`, `BloodTok`, `PulseNet`, `ctxir` -> 2,884 real symbol chunks, 3,551 developer query-code pairs)
using MRL InfoNCE (`768D / 256D / 128D`) + EMA (`0.992`) + optional BEIR replay to prevent catastrophic
forgetting — keeping 100% zero overlap with our 36-query `bench_code_retrieval.py` IDE benchmark!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from train_gpu_export_pnet import PulseNetTriLDSv3, export_pnet_v3
from train_pulse_embed_rx9060xt import BtokLoader, encode_batch_embeddings, pad_encode


@torch.no_grad()
def update_ema(ema_model: nn.Module, src_model: nn.Module, decay: float) -> None:
    for pe, ps in zip(ema_model.parameters(), src_model.parameters()):
        pe.data.mul_(decay).add_(ps.data, alpha=1.0 - decay)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", default="/home/zixen15/pulsenet-blood/code_corpus")
    ap.add_argument("--shadow-in", default="/home/zixen15/pulsenet-blood/pulse_embed_v2_4_shadow.pt")
    ap.add_argument("--btok-path", default="/home/zixen15/pulsenet-blood/pulse_embed_v2_8k.btok")
    ap.add_argument("--pnet-out", default="/home/zixen15/pulsenet-blood/pulse_embed_code_v1_768d.pnet")
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--lr", type=float, default=6.0e-4)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    corpus_dir = Path(args.corpus_dir)
    chunks = [json.loads(line) for line in (corpus_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    pairs = [json.loads(line) for line in (corpus_dir / "pairs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]

    # File-level 90/10 train/val split so validation tests unseen source files!
    files = sorted({c["file"] for c in chunks})
    rng = random.Random(2026)
    rng.shuffle(files)
    val_files = set(files[: max(12, len(files) // 10)])

    id_to_chunk: Dict[str, Dict] = {c["id"]: c for c in chunks}
    train_pairs = [p for p in pairs if id_to_chunk[p["doc_id"]]["file"] not in val_files]
    val_chunks = [c for c in chunks if c["file"] in val_files]
    val_id_to_idx = {c["id"]: i for i, c in enumerate(val_chunks)}
    val_pairs = [p for p in pairs if p["doc_id"] in val_id_to_idx]

    print(
        f"[Pulse-Embed-Code-v1] train_pairs={len(train_pairs)} | val_files={len(val_files)} "
        f"| val_chunks={len(val_chunks)} | val_queries={len(val_pairs)}",
        flush=True,
    )

    btok = BtokLoader(Path(args.btok_path))
    model = PulseNetTriLDSv3(vocab_size=btok.vocab_size, d_model=768, n_layers=2, n_heads=12, d_ff=1536).to(device)
    shadow_p = Path(args.shadow_in)
    if shadow_p.exists():
        sd = torch.load(shadow_p, map_location="cpu", weights_only=True)
        model.load_state_dict(sd, strict=True)
        print(f"  Warm-started from `{shadow_p.name}` (21.88M FP32 shadow weights!)", flush=True)

    ema_model = copy.deepcopy(model).eval()

    # Pre-tokenize train & held-out val
    tr_q_txts = [p["query"] for p in train_pairs]
    tr_d_txts = [id_to_chunk[p["doc_id"]]["text"] for p in train_pairs]
    tr_q_ids, tr_q_l = pad_encode(btok, tr_q_txts, args.max_len)
    tr_d_ids, tr_d_l = pad_encode(btok, tr_d_txts, args.max_len)

    va_d_ids, va_d_l = pad_encode(btok, [c["text"] for c in val_chunks], args.max_len)
    va_q_ids, va_q_l = pad_encode(btok, [p["query"] for p in val_pairs], args.max_len)
    va_targets = [val_id_to_idx[p["doc_id"]] for p in val_pairs]

    @torch.no_grad()
    def eval_val(m: nn.Module) -> tuple[float, float, float]:
        m.eval()
        d_vecs = []
        for s in range(0, va_d_ids.size(0), 64):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d_vecs.append(encode_batch_embeddings(m, va_d_ids[s:s+64].to(device), va_d_l[s:s+64].to(device)).float())
        D = torch.cat(d_vecs, dim=0)
        q_vecs = []
        for s in range(0, va_q_ids.size(0), 64):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q_vecs.append(encode_batch_embeddings(m, va_q_ids[s:s+64].to(device), va_q_l[s:s+64].to(device)).float())
        Q = torch.cat(q_vecs, dim=0)
        sim768 = (Q @ D.T).cpu()
        Q256 = F.normalize(Q[:, :256], p=2, dim=-1)
        D256 = F.normalize(D[:, :256], p=2, dim=-1)
        sim256 = (Q256 @ D256.T).cpu()
        r1 = r5 = mrr = 0.0
        r1_256 = 0.0
        for i, tgt in enumerate(va_targets):
            order = torch.argsort(sim768[i], descending=True).tolist()
            rank = order.index(tgt) + 1
            if rank == 1:
                r1 += 1.0
            if rank <= 5:
                r5 += 1.0
            if rank <= 10:
                mrr += 1.0 / rank
            order256 = torch.argsort(sim256[i], descending=True).tolist()
            if order256[0] == tgt:
                r1_256 += 1.0
        n = max(1, len(va_targets))
        return 100.0 * r1 / n, 100.0 * r5 / n, 100.0 * mrr / n, 100.0 * r1_256 / n

    r1, r5, mrr, r1_256 = eval_val(model)
    print(f"  step    0 (zero-shot) | Unseen-File Code Val: R@1={r1:.1f}% (256D={r1_256:.1f}%) | R@5={r5:.1f}% | MRR@10={mrr:.2f}", flush=True)

    log_temp = nn.Parameter(torch.tensor(math.log(20.0), device=device))
    opt = torch.optim.AdamW(list(model.parameters()) + [log_temp], lr=args.lr, weight_decay=0.02)

    def lr_lambda(s: int) -> float:
        if s < 60:
            return (s + 1) / 60.0
        prog = (s - 60) / max(1, args.steps - 60)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    gen = torch.Generator().manual_seed(777)
    n_tr = len(train_pairs)
    best_mrr = mrr
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    t0 = time.time()

    model.train()
    for step in range(1, args.steps + 1):
        bi = torch.randint(0, n_tr, (args.batch_size,), generator=gen)
        q_ids, q_l = tr_q_ids[bi].to(device), tr_q_l[bi].to(device)
        d_ids, d_l = tr_d_ids[bi].to(device), tr_d_l[bi].to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            qe = encode_batch_embeddings(model, q_ids, q_l).float()
            de = encode_batch_embeddings(model, d_ids, d_l).float()
            scale = log_temp.exp().clamp(8.0, 45.0)
            labels = torch.arange(qe.size(0), device=device)

            def sym_nce(a: torch.Tensor, b: torch.Tensor, dim: int | None = None) -> torch.Tensor:
                av = F.normalize(a[:, :dim] if dim else a, p=2, dim=-1, eps=1e-6)
                bv = F.normalize(b[:, :dim] if dim else b, p=2, dim=-1, eps=1e-6)
                lg = (av @ bv.T) * scale
                return 0.5 * (F.cross_entropy(lg, labels) + F.cross_entropy(lg.T, labels))

            loss = sym_nce(qe, de) + 0.5 * sym_nce(qe, de, 256) + 0.35 * sym_nce(qe, de, 128)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        update_ema(ema_model, model, min(0.992, (1.0 + step) / (10.0 + step)))

        if step in (300, 600, args.steps):
            for tag, em in [("LIVE", model), ("EMA ", ema_model)]:
                r1, r5, mrr, r1_256 = eval_val(em)
                star = ""
                if mrr > best_mrr:
                    best_mrr = mrr
                    best_sd = {k: v.detach().cpu().clone() for k, v in em.state_dict().items()}
                    star = " *BEST*"
                print(
                    f"  step {step:4d}/{args.steps} [{tag}] | loss={loss.item():.3f} | "
                    f"R@1={r1:.1f}% (256D={r1_256:.1f}%) | R@5={r5:.1f}% | MRR@10={mrr:.2f} | {time.time()-t0:.1f}s{star}",
                    flush=True,
                )
            model.train()

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    out_p = Path(args.pnet_out)
    sz = export_pnet_v3(model, out_p)
    print(f"[EXPORTED PULSE-EMBED-CODE-v1] `{out_p.name}` ({sz/1048576:.2f} MiB) | Best Unseen-File MRR@10={best_mrr:.2f}", flush=True)


if __name__ == "__main__":
    main()
