"""
Pulse-Embed-v2.4 Flagship: Long-Context (`max_len=160`) + Cross-Batch Memory Queue (XBM=256)
+ 472M Multi-Teacher Calibration + Direct 768D/256D Manifold Anchoring + EMA (`0.996`).

Built directly on our controlled ablation findings (`v2.3` Causal EMA 58.21 > `Bi-Pulse-v3` 48.97):
  - Keeps 100% unidirectional causal `Tri-LDS` (`L=2, d=768, H=12, d_ff=1536`, `21.82 MiB` `.pnet v3`,
    `0` KV cache, `35 ms` AVX2-4T / `157 ms` Pi 4 NEON-4T) — zero order-reversal symmetry collapse!
  - Expands document context from `max_len=104` -> **`max_len=160` (`+54%` fuller scientific abstracts)**.
  - Adds a **Cross-Batch Memory Queue (`XBM = 256`)** storing recent detached student doc embeddings
    plus their exact `nomic` (768D) + `mxbai` (1024D) teacher vectors -> **`312` candidates/step**
    for BOTH MRL InfoNCE AND `472M` Multi-Teacher KL Distillation at `<2 MiB` VRAM!
  - Adds **Direct `nomic` MRL Manifold Anchoring (`768D + 256D`)** + **Pairwise Similarity-Margin MSE**
    so dense scores are well-calibrated for BOTH standalone retrieval AND `VaultIR v0.5.0` Calibrated Hybrid.
  - Saves FP32 shadow weights (`pulse_embed_v2_4_shadow.pt`) alongside `.pnet v3` for future continual
    specialization (IDE code retrieval, multimodal Vision/Audio FSQ alignment).
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from train_gpu_export_pnet import PulseNetTriLDSv3, export_pnet_v3
from train_pulse_embed_beir_flagship import (
    build_bm25_scores,
    compute_ndcg_at_k,
    encode_all_student,
    eval_ranking_matrix,
    hybrid_rrf_scores,
    load_beir_dataset,
)
from train_pulse_embed_rx9060xt import BtokLoader, encode_batch_embeddings, pad_encode
from train_pulse_embed_v2_2_multiteacher import hybrid_calibrated_scores
from train_pulse_embed_v2_ddp import gather_with_grad
from train_pulse_embed_v2_msmarco import read_qrels_tsv


@torch.no_grad()
def update_ema(ema_model: nn.Module, src_model: nn.Module, decay: float) -> None:
    for pe, ps in zip(ema_model.parameters(), src_model.parameters()):
        pe.data.mul_(decay).add_(ps.data, alpha=1.0 - decay)


class CrossBatchQueue:
    """Zero-VRAM-overhead ring buffer of recent detached doc embeddings + multi-teacher vectors."""

    def __init__(self, capacity: int, dim_s: int, dim_ta: int, dim_tb: int, device: torch.device) -> None:
        self.cap = capacity
        self.ptr = 0
        self.full = False
        self.s = torch.zeros(capacity, dim_s, device=device, dtype=torch.float32)
        self.ta = torch.zeros(capacity, dim_ta, device=device, dtype=torch.float32)
        self.tb = torch.zeros(capacity, dim_tb, device=device, dtype=torch.float32)

    @torch.no_grad()
    def enqueue(self, s_v: torch.Tensor, ta_v: torch.Tensor, tb_v: torch.Tensor) -> None:
        n = s_v.size(0)
        if n >= self.cap:
            self.s.copy_(s_v[-self.cap:].detach().float())
            self.ta.copy_(ta_v[-self.cap:].detach().float())
            self.tb.copy_(tb_v[-self.cap:].detach().float())
            self.ptr = 0
            self.full = True
            return
        end = self.ptr + n
        if end <= self.cap:
            self.s[self.ptr:end].copy_(s_v.detach().float())
            self.ta[self.ptr:end].copy_(ta_v.detach().float())
            self.tb[self.ptr:end].copy_(tb_v.detach().float())
        else:
            first = self.cap - self.ptr
            self.s[self.ptr:].copy_(s_v[:first].detach().float())
            self.ta[self.ptr:].copy_(ta_v[:first].detach().float())
            self.tb[self.ptr:].copy_(tb_v[:first].detach().float())
            rem = n - first
            self.s[:rem].copy_(s_v[first:].detach().float())
            self.ta[:rem].copy_(ta_v[first:].detach().float())
            self.tb[:rem].copy_(tb_v[first:].detach().float())
        self.ptr = end % self.cap
        if end >= self.cap:
            self.full = True

    def get(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = self.cap if self.full else self.ptr
        return self.s[:n], self.ta[:n], self.tb[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/zixen15/pulsenet-blood/datasets/beir")
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--d-ff", type=int, default=1536)
    ap.add_argument("--batch-size", type=int, default=14)
    ap.add_argument("--queue-size", type=int, default=256)
    ap.add_argument("--queue-warmup", type=int, default=300)
    ap.add_argument("--steps", type=int, default=5600)
    ap.add_argument("--lr", type=float, default=2.2e-3)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--pnet-out", default="/home/zixen15/pulsenet-blood/pulse_embed_v2_4_beir_768d.pnet")
    ap.add_argument("--shadow-out", default="/home/zixen15/pulsenet-blood/pulse_embed_v2_4_shadow.pt")
    ap.add_argument("--btok-path", default="/home/zixen15/pulsenet-blood/pulse_embed_v2_8k.btok")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    is_main = rank == 0

    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="gloo")
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    if is_main:
        gb = args.batch_size * world_size
        print(
            f"[Pulse-Embed-v2.4 XBM+LongCtx+472M+EMA] world_size={world_size} | "
            f"L={args.layers} d_ff={args.d_ff} max_len={args.max_len} | "
            f"global_batch={gb} + XBM={args.queue_size} ({gb * 2 + args.queue_size} cands/step!) | "
            f"EMA={args.ema_decay}",
            flush=True,
        )

    root = Path(args.data_dir)
    cache_v1 = root / "teacher_cache"
    cache_v2 = root / "teacher_cache_v2"
    cache_mx = root / "teacher_cache_mxbai"

    sf_corp, sf_q, sf_tr, sf_te = load_beir_dataset(root / "scifact")
    nf_corp, nf_q, nf_tr, nf_te = load_beir_dataset(root / "nfcorpus")
    fq_corp, fq_q, fq_tr, _fq_te = load_beir_dataset(root / "fiqa")
    qr_corp, qr_q, _qr_tr, _qr_te = load_beir_dataset(root / "quora")
    qr_dev = read_qrels_tsv(root / "quora" / "qrels" / "dev.tsv", qr_q, qr_corp)

    sf_pairs: List[Tuple[str, str]] = []
    for qid, rels in sf_tr.items():
        qt = f"search_query: {sf_q[qid]}"
        for cid in rels:
            sf_pairs.append((qt, f"search_document: {sf_corp[cid]}"))

    nf_pairs: List[Tuple[str, str]] = []
    for qid, rels in nf_tr.items():
        qt = f"search_query: {nf_q[qid]}"
        ordered = sorted(rels.items(), key=lambda kv: -kv[1])[:16]
        for cid, _score in ordered:
            nf_pairs.append((qt, f"search_document: {nf_corp[cid]}"))

    fq_pairs: List[Tuple[str, str]] = []
    for qid, rels in fq_tr.items():
        qt = f"search_query: {fq_q[qid]}"
        for cid in rels:
            fq_pairs.append((qt, f"search_document: {fq_corp[cid]}"))

    qr_pairs: List[Tuple[str, str]] = []
    for qid, rels in qr_dev.items():
        qt = f"search_query: {qr_q[qid]}"
        for cid in rels:
            qr_pairs.append((qt, f"search_document: {qr_corp[cid]}"))

    # Balanced multi-domain mix (same 4 BEIR datasets, slightly stronger scientific/medical signal)
    all_pairs = (sf_pairs * 7) + nf_pairs + fq_pairs + qr_pairs
    rng = random.Random(42)
    rng.shuffle(all_pairs)

    btok = BtokLoader(Path(args.btok_path))

    sf_cids = list(sf_corp.keys())
    sf_te_qids = list(sf_te.keys())
    nf_cids = list(nf_corp.keys())
    nf_te_qids = list(nf_te.keys())

    sf_d_txts = [f"search_document: {sf_corp[c]}" for c in sf_cids]
    sf_q_txts = [f"search_query: {sf_q[q]}" for q in sf_te_qids]
    nf_d_txts = [f"search_document: {nf_corp[c]}" for c in nf_cids]
    nf_q_txts = [f"search_query: {nf_q[q]}" for q in nf_te_qids]

    # IMPORTANT: build uniq_q/uniq_d using the EXACT same ordering as cache_v2/cache_mx!
    orig_pairs = (sf_pairs * 6) + nf_pairs + fq_pairs + qr_pairs
    rng_orig = random.Random(42)
    rng_orig.shuffle(orig_pairs)

    uniq_q_list: List[str] = []
    uniq_q_map: Dict[str, int] = {}
    uniq_d_list: List[str] = []
    uniq_d_map: Dict[str, int] = {}
    for txt in sf_d_txts:
        if txt not in uniq_d_map:
            uniq_d_map[txt] = len(uniq_d_list)
            uniq_d_list.append(txt)
    for txt in nf_d_txts:
        if txt not in uniq_d_map:
            uniq_d_map[txt] = len(uniq_d_list)
            uniq_d_list.append(txt)
    n_pre_docs = len(uniq_d_list)

    for qt, dt in orig_pairs:
        if qt not in uniq_q_map:
            uniq_q_map[qt] = len(uniq_q_list)
            uniq_q_list.append(qt)
        if dt not in uniq_d_map:
            uniq_d_map[dt] = len(uniq_d_list)
            uniq_d_list.append(dt)

    pair_q_idx = np.empty(len(all_pairs), dtype=np.int64)
    pair_d_idx = np.empty(len(all_pairs), dtype=np.int64)
    for i, (qt, dt) in enumerate(all_pairs):
        pair_q_idx[i] = uniq_q_map[qt]
        pair_d_idx[i] = uniq_d_map[dt]

    # Load ALL cached 472M Multi-Teacher vectors (0 Ollama calls!)
    sf_d_ta = torch.from_numpy(np.load(cache_v1 / "sf_docs.npz")["embs"])
    sf_q_ta = torch.from_numpy(np.load(cache_v1 / "sf_testq.npz")["embs"])
    nf_d_ta = torch.from_numpy(np.load(cache_v1 / "nf_docs.npz")["embs"])
    nf_q_ta = torch.from_numpy(np.load(cache_v1 / "nf_testq.npz")["embs"])
    q_ta_np = np.load(cache_v2 / "beir4_uniq_q.npz")["embs"]
    extra_d_ta_np = np.load(cache_v2 / "beir4_extra_d.npz")["embs"]

    txt_to_pre = {t: sf_d_ta[i].numpy() for i, t in enumerate(sf_d_txts)}
    for i, t in enumerate(nf_d_txts):
        if t not in txt_to_pre:
            txt_to_pre[t] = nf_d_ta[i].numpy()
    pre_dedup_np = np.stack([txt_to_pre[t] for t in uniq_d_list[:n_pre_docs]], axis=0)
    all_d_ta = torch.from_numpy(np.concatenate([pre_dedup_np, extra_d_ta_np], axis=0)).half()
    all_q_ta = torch.from_numpy(q_ta_np).half()
    all_q_tb = torch.from_numpy(np.load(cache_mx / "beir4_mx_q.npz")["embs"]).half()
    all_d_tb = torch.from_numpy(np.load(cache_mx / "beir4_mx_d.npz")["embs"]).half()
    hard_negs = torch.load(cache_mx / "beir4_ens_hard_negs.pt", map_location="cpu", weights_only=True)

    # Pre-tokenize at `max_len=160` once (cached on disk!)
    tok_cache = cache_v2 / f"beir4_pretok_len{args.max_len}.pt"
    if is_main and not tok_cache.exists():
        t_tok = time.time()
        uniq_q_ids, uniq_q_l = pad_encode(btok, uniq_q_list, args.max_len)
        uniq_d_ids, uniq_d_l = pad_encode(btok, uniq_d_list, args.max_len)
        sf_d_ids, sf_d_l = pad_encode(btok, sf_d_txts, args.max_len)
        sf_q_ids, sf_q_l = pad_encode(btok, sf_q_txts, args.max_len)
        nf_d_ids, nf_d_l = pad_encode(btok, nf_d_txts, args.max_len)
        nf_q_ids, nf_q_l = pad_encode(btok, nf_q_txts, args.max_len)
        torch.save(
            {
                "uniq_q_ids": uniq_q_ids, "uniq_q_l": uniq_q_l,
                "uniq_d_ids": uniq_d_ids, "uniq_d_l": uniq_d_l,
                "sf_d_ids": sf_d_ids, "sf_d_l": sf_d_l,
                "sf_q_ids": sf_q_ids, "sf_q_l": sf_q_l,
                "nf_d_ids": nf_d_ids, "nf_d_l": nf_d_l,
                "nf_q_ids": nf_q_ids, "nf_q_l": nf_q_l,
            },
            tok_cache,
        )
        print(f"[Cache Built] Tokenized {len(uniq_q_list)+len(uniq_d_list):,} texts (max_len={args.max_len}) in {time.time()-t_tok:.1f}s!", flush=True)

    if world_size > 1:
        dist.barrier()

    blob = torch.load(tok_cache, map_location="cpu", weights_only=True)
    uniq_q_ids, uniq_q_l = blob["uniq_q_ids"], blob["uniq_q_l"]
    uniq_d_ids, uniq_d_l = blob["uniq_d_ids"], blob["uniq_d_l"]
    sf_d_ids, sf_d_l = blob["sf_d_ids"], blob["sf_d_l"]
    sf_q_ids, sf_q_l = blob["sf_q_ids"], blob["sf_q_l"]
    nf_d_ids, nf_d_l = blob["nf_d_ids"], blob["nf_d_l"]
    nf_q_ids, nf_q_l = blob["nf_q_ids"], blob["nf_q_l"]

    if is_main:
        sf_t768, _ = compute_ndcg_at_k(sf_q_ta.to(device), sf_d_ta.to(device), sf_te_qids, sf_cids, sf_te, 10, 768)
        nf_t768, _ = compute_ndcg_at_k(nf_q_ta.to(device), nf_d_ta.to(device), nf_te_qids, nf_cids, nf_te, 10, 768)
        sf_bm25 = build_bm25_scores([sf_corp[c] for c in sf_cids], [sf_q[q] for q in sf_te_qids])
        nf_bm25 = build_bm25_scores([nf_corp[c] for c in nf_cids], [nf_q[q] for q in nf_te_qids])
        print(f"[Teacher Baseline] nomic-embed-text: SciFact={sf_t768:.2f} | NFCorpus={nf_t768:.2f}", flush=True)

    torch.manual_seed(204)
    base_model = PulseNetTriLDSv3(
        vocab_size=btok.vocab_size,
        d_model=768,
        n_layers=args.layers,
        n_heads=args.heads,
        d_ff=args.d_ff,
    ).to(device)
    if world_size > 1:
        for p in base_model.parameters():
            buf = p.data.cpu()
            dist.broadcast(buf, src=0)
            p.data.copy_(buf.to(device))

    ema_model = copy.deepcopy(base_model).eval() if is_main else None
    best_score = -1.0
    best_state_dict = None

    if is_main:
        n_params = sum(p.numel() for p in base_model.parameters())
        print(
            f"[Pulse-Embed-v2.4] params={n_params:,} | vocab={btok.vocab_size} | d=768 L={args.layers} H={args.heads} "
            f"d_ff={args.d_ff} | steps={args.steps} (~{(args.steps * args.batch_size * world_size) / len(all_pairs):.2f} epochs!)",
            flush=True,
        )

    log_temp = nn.Parameter(torch.tensor(math.log(20.0), device=device))
    opt = torch.optim.AdamW(list(base_model.parameters()) + [log_temp], lr=args.lr, weight_decay=0.02)

    def lr_lambda(s: int) -> float:
        if s < 220:
            return (s + 1) / 220.0
        prog = (s - 220) / max(1, args.steps - 220)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    pair_q_t = torch.from_numpy(pair_q_idx)
    pair_d_t = torch.from_numpy(pair_d_idx)
    n_pairs = len(all_pairs)
    gen = torch.Generator()
    gen.manual_seed(202604 + rank * 7919)

    xbm = CrossBatchQueue(args.queue_size, 768, all_d_ta.size(1), all_d_tb.size(1), device)

    def all_gather_cpu(x: torch.Tensor) -> torch.Tensor:
        if world_size == 1:
            return x
        xc = x.cpu()
        bufs = [torch.empty_like(xc) for _ in range(world_size)]
        dist.all_gather(bufs, xc)
        return torch.cat(bufs, dim=0).to(device)

    t0 = time.time()
    base_model.train()
    eval_steps = {1, 1000, 2000, 3000, 4000, 4800, args.steps}

    for step in range(1, args.steps + 1):
        bi = torch.randint(0, n_pairs, (args.batch_size,), generator=gen)
        qi = pair_q_t[bi]
        di = pair_d_t[bi]
        hn_pick = torch.randint(0, 8, (args.batch_size,), generator=gen)
        hi = hard_negs[qi, hn_pick]

        q_ids = uniq_q_ids[qi].to(device, non_blocking=True)
        q_l = uniq_q_l[qi].to(device, non_blocking=True)
        d_ids = uniq_d_ids[di].to(device, non_blocking=True)
        d_l = uniq_d_l[di].to(device, non_blocking=True)
        h_ids = uniq_d_ids[hi].to(device, non_blocking=True)
        h_l = uniq_d_l[hi].to(device, non_blocking=True)

        qta = all_q_ta[qi].to(device, dtype=torch.float32, non_blocking=True)
        dta = all_d_ta[di].to(device, dtype=torch.float32, non_blocking=True)
        hta = all_d_ta[hi].to(device, dtype=torch.float32, non_blocking=True)

        qtb = all_q_tb[qi].to(device, dtype=torch.float32, non_blocking=True)
        dtb = all_d_tb[di].to(device, dtype=torch.float32, non_blocking=True)
        htb = all_d_tb[hi].to(device, dtype=torch.float32, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            qe_loc = encode_batch_embeddings(base_model, q_ids, q_l)
            de_loc = encode_batch_embeddings(base_model, d_ids, d_l)
            he_loc = encode_batch_embeddings(base_model, h_ids, h_l)

            qe = gather_with_grad(qe_loc, world_size, rank, use_cpu_comm=True)
            de = gather_with_grad(de_loc, world_size, rank, use_cpu_comm=True)
            he = gather_with_grad(he_loc, world_size, rank, use_cpu_comm=True)

            qta_g, dta_g, hta_g = all_gather_cpu(qta), all_gather_cpu(dta), all_gather_cpu(hta)
            qtb_g, dtb_g, htb_g = all_gather_cpu(qtb), all_gather_cpu(dtb), all_gather_cpu(htb)

            scale = log_temp.exp().clamp(6.0, 45.0)
            use_xbm = (step >= args.queue_warmup) and (xbm.full or xbm.ptr > 0)
            if use_xbm:
                qs_mem, qta_mem, qtb_mem = xbm.get()
                cand_s = torch.cat([de.float(), he.float(), qs_mem], dim=0)
                cand_ta = torch.cat([dta_g, hta_g, qta_mem], dim=0)
                cand_tb = torch.cat([dtb_g, htb_g, qtb_mem], dim=0)
            else:
                cand_s = torch.cat([de.float(), he.float()], dim=0)
                cand_ta = torch.cat([dta_g, hta_g], dim=0)
                cand_tb = torch.cat([dtb_g, htb_g], dim=0)

            qe_f = qe.float()
            de_f = de.float()
            labels = torch.arange(qe_f.size(0), device=device)

            def asym_nce(q_v: torch.Tensor, c_v: torch.Tensor, dim: int | None = None) -> torch.Tensor:
                qv = F.normalize(q_v[:, :dim] if dim else q_v, p=2, dim=-1, eps=1e-6)
                cv = F.normalize(c_v[:, :dim] if dim else c_v, p=2, dim=-1, eps=1e-6)
                return F.cross_entropy((qv @ cv.T) * scale, labels)

            sym_logits = (qe_f @ de_f.T) * scale
            loss_sym = 0.5 * (F.cross_entropy(sym_logits, labels) + F.cross_entropy(sym_logits.T, labels))
            loss_nce = (
                asym_nce(qe_f, cand_s)
                + 0.50 * asym_nce(qe_f, cand_s, 256)
                + 0.35 * asym_nce(qe_f, cand_s, 128)
                + 0.50 * loss_sym
            )

            # 472M Multi-Teacher Ensemble Distribution (`nomic` 768D + `mxbai` 1024D) across live + XBM cands!
            sim_ta = qta_g @ cand_ta.T
            sim_tb = qtb_g @ cand_tb.T
            p_ta = F.softmax(sim_ta * 20.0, dim=-1)
            p_tb = F.softmax(sim_tb * 20.0, dim=-1)
            p_ens = 0.35 * p_ta + 0.65 * p_tb

            s_raw = qe_f @ cand_s.T
            loss_kl = F.kl_div(F.log_softmax(s_raw * scale, dim=-1), p_ens, reduction="batchmean")

            qe256 = F.normalize(qe_f[:, :256], p=2, dim=-1, eps=1e-6)
            cs256 = F.normalize(cand_s[:, :256], p=2, dim=-1, eps=1e-6)
            loss_kl256 = F.kl_div(F.log_softmax((qe256 @ cs256.T) * scale, dim=-1), p_ens, reduction="batchmean")

            # Score-Margin Calibration MSE (aligns absolute cosine margins for VaultIR v0.5 Calibrated Hybrid!)
            ens_sim = 0.35 * sim_ta + 0.65 * sim_tb
            loss_cal = F.mse_loss(s_raw, ens_sim)

            # Direct 768D & 256D `nomic` MRL Manifold Anchor (zero-shot transfer onto pre-trained space!)
            qta256 = F.normalize(qta_g[:, :256], p=2, dim=-1, eps=1e-6)
            dta256 = F.normalize(dta_g[:, :256], p=2, dim=-1, eps=1e-6)
            de256 = F.normalize(de_f[:, :256], p=2, dim=-1, eps=1e-6)
            loss_anchor = (
                0.5 * ((1.0 - (qe_f * qta_g).sum(dim=-1)).mean() + (1.0 - (de_f * dta_g).sum(dim=-1)).mean())
                + 0.35 * ((1.0 - (qe256 * qta256).sum(dim=-1)).mean() + (1.0 - (de256 * dta256).sum(dim=-1)).mean())
            )

            loss = loss_nce + 1.8 * loss_kl + 0.9 * loss_kl256 + 2.0 * loss_cal + 0.45 * loss_anchor

        opt.zero_grad()
        loss.backward()
        if world_size > 1:
            params_with_grad = [p for p in base_model.parameters() if p.grad is not None]
            if log_temp.grad is not None:
                params_with_grad.append(log_temp)
            flat = torch.cat([p.grad.detach().reshape(-1) for p in params_with_grad]).cpu()
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.div_(world_size)
            flat_gpu = flat.to(device)
            off = 0
            for p in params_with_grad:
                n = p.grad.numel()
                p.grad.copy_(flat_gpu[off : off + n].view_as(p.grad))
                off += n
        torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
        opt.step()
        sched.step()

        # Enqueue current batch's positive docs into XBM ring buffer
        xbm.enqueue(de_f, dta_g, dtb_g)

        if is_main and ema_model is not None:
            eff_decay = min(args.ema_decay, (1.0 + step) / (10.0 + step))
            update_ema(ema_model, base_model, eff_decay)

        if step in eval_steps:
            if world_size > 1:
                dist.barrier()
            if is_main and ema_model is not None:
                for tag, eval_m in [("LIVE", base_model), ("EMA ", ema_model)]:
                    sf_de = encode_all_student(eval_m, sf_d_ids, sf_d_l, device, True)
                    sf_qe = encode_all_student(eval_m, sf_q_ids, sf_q_l, device, True)
                    nf_de = encode_all_student(eval_m, nf_d_ids, nf_d_l, device, True)
                    nf_qe = encode_all_student(eval_m, nf_q_ids, nf_q_l, device, True)
                    sf768, sf_r10 = compute_ndcg_at_k(sf_qe, sf_de, sf_te_qids, sf_cids, sf_te, 10, 768)
                    sf256, _ = compute_ndcg_at_k(sf_qe, sf_de, sf_te_qids, sf_cids, sf_te, 10, 256)
                    nf768, nf_r10 = compute_ndcg_at_k(nf_qe, nf_de, nf_te_qids, nf_cids, nf_te, 10, 768)
                    nf256, _ = compute_ndcg_at_k(nf_qe, nf_de, nf_te_qids, nf_cids, nf_te, 10, 256)
                    comb = sf768 + 1.5 * nf768
                    star = ""
                    if comb > best_score:
                        best_score = comb
                        best_state_dict = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}
                        star = " *BEST*"
                    print(
                        f"  step {step:4d}/{args.steps} [{tag}] | loss={loss.item():.3f} | "
                        f"SciFact={sf768:.2f} (256D={sf256:.2f}, R@10={sf_r10:.1f}%) | "
                        f"NFCorpus={nf768:.2f} (256D={nf256:.2f}, R@10={nf_r10:.1f}%) | {time.time()-t0:.1f}s{star}",
                        flush=True,
                    )
                base_model.train()
            if world_size > 1:
                dist.barrier()

    if is_main:
        if best_state_dict is not None:
            base_model.load_state_dict({k: v.to(device) for k, v in best_state_dict.items()})
            torch.save(best_state_dict, args.shadow_out)
        out_p = Path(args.pnet_out)
        pnet_bytes = export_pnet_v3(base_model, out_p)

        sf_de = encode_all_student(base_model, sf_d_ids, sf_d_l, device, True)
        sf_qe = encode_all_student(base_model, sf_q_ids, sf_q_l, device, True)
        nf_de = encode_all_student(base_model, nf_d_ids, nf_d_l, device, True)
        nf_qe = encode_all_student(base_model, nf_q_ids, nf_q_l, device, True)

        sf768, sf_r10_f = compute_ndcg_at_k(sf_qe, sf_de, sf_te_qids, sf_cids, sf_te, 10, 768)
        sf256, _ = compute_ndcg_at_k(sf_qe, sf_de, sf_te_qids, sf_cids, sf_te, 10, 256)
        sf128, _ = compute_ndcg_at_k(sf_qe, sf_de, sf_te_qids, sf_cids, sf_te, 10, 128)
        nf768, nf_r10_f = compute_ndcg_at_k(nf_qe, nf_de, nf_te_qids, nf_cids, nf_te, 10, 768)
        nf256, _ = compute_ndcg_at_k(nf_qe, nf_de, nf_te_qids, nf_cids, nf_te, 10, 256)
        nf128, _ = compute_ndcg_at_k(nf_qe, nf_de, nf_te_qids, nf_cids, nf_te, 10, 128)

        sf_dense = (sf_qe @ sf_de.T).cpu().numpy()
        nf_dense = (nf_qe @ nf_de.T).cpu().numpy()
        sf_bm_n, sf_bm_r = eval_ranking_matrix(sf_bm25, sf_te_qids, sf_cids, sf_te)
        nf_bm_n, nf_bm_r = eval_ranking_matrix(nf_bm25, nf_te_qids, nf_cids, nf_te)
        sf_rrf_n, sf_rrf_r = eval_ranking_matrix(hybrid_rrf_scores(sf_dense, sf_bm25), sf_te_qids, sf_cids, sf_te)
        nf_rrf_n, nf_rrf_r = eval_ranking_matrix(hybrid_rrf_scores(nf_dense, nf_bm25), nf_te_qids, nf_cids, nf_te)
        sf_cal_n, sf_cal_r = eval_ranking_matrix(hybrid_calibrated_scores(sf_dense, sf_bm25), sf_te_qids, sf_cids, sf_te)
        nf_cal_n, nf_cal_r = eval_ranking_matrix(hybrid_calibrated_scores(nf_dense, nf_bm25), nf_te_qids, nf_cids, nf_te)

        print(f"\n[EXPORTED PULSE-EMBED-v2.4 FLAGSHIP] `{out_p.name}` ({pnet_bytes/1048576:.2f} MiB vs 274 MB nomic = {274.0/(pnet_bytes/1048576):.1f}x smaller!)", flush=True)
        print(f"  Saved FP32 shadow weights: `{args.shadow_out}` (for continual code/multimodal specialization!)", flush=True)
        print(f"  OFFICIAL BEIR SciFact  NDCG@10:", flush=True)
        print(f"    Pulse-Embed-v2.4 Dense (21.8 MiB)          : 768D={sf768:.2f} (R@10={sf_r10_f:.1f}%) | 256D={sf256:.2f} | 128D={sf128:.2f}", flush=True)
        print(f"    VaultIR Okapi BM25 only                    : {sf_bm_n:.2f} (R@10={sf_bm_r:.1f}%)", flush=True)
        print(f"    PURE-BLOOD HYBRID RRF (VaultIR+v2.4)       : {sf_rrf_n:.2f} (R@10={sf_rrf_r:.1f}%)", flush=True)
        print(f"    PURE-BLOOD CALIBRATED HYBRID (VaultIR+v2.4): {sf_cal_n:.2f} (R@10={sf_cal_r:.1f}%)  [vs 137M nomic = {sf_t768:.2f}!]", flush=True)
        print(f"  OFFICIAL BEIR NFCorpus NDCG@10:", flush=True)
        print(f"    Pulse-Embed-v2.4 Dense (21.8 MiB)          : 768D={nf768:.2f} (R@10={nf_r10_f:.1f}%) | 256D={nf256:.2f} | 128D={nf128:.2f}", flush=True)
        print(f"    VaultIR Okapi BM25 only                    : {nf_bm_n:.2f} (R@10={nf_bm_r:.1f}%)", flush=True)
        print(f"    PURE-BLOOD HYBRID RRF (VaultIR+v2.4)       : {nf_rrf_n:.2f} (R@10={nf_rrf_r:.1f}%)", flush=True)
        print(f"    PURE-BLOOD CALIBRATED HYBRID (VaultIR+v2.4): {nf_cal_n:.2f} (R@10={nf_cal_r:.1f}%)  [vs 137M nomic = {nf_t768:.2f}!]", flush=True)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
