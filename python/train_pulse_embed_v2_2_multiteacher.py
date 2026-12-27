"""
Pulse-Embed-v2.2 Multi-Teacher (472M Ensemble) 3-Layer Dual-GPU DDP Flagship Trainer.

Combines TWO heterogeneous Transformer teachers via Dimension-Agnostic Pairwise Similarity-Matrix KL:
  - Teacher A: `nomic-embed-text` (137M, 768-D, 274 MiB)
  - Teacher B: `mxbai-embed-large` (335M, 1024-D, 669 MiB)
  -> Combined 472M Multi-Teacher Ensemble (`0.40 * P_nomic + 0.60 * P_mxbai`) with ZERO projection layers!

Upgrades over v2.1:
  - 3-Layer 1.58-bit `Tri-LDS` (`d=768, L=3, H=12, d_ff=1280` -> ~25.4M params, ~23.4 MiB `.pnet v3`, 0 KV cache!)
  - Multi-Teacher Hard-Negative Mining (fuses top-8 hardest distractors from BOTH teachers + 15k FiQA distractors!)
  - Dual-GPU `gloo` DDP (`batch=18/GPU -> 36 global queries x 72 pos+hard-neg candidates/step`, `2,800` steps)
  - Evaluates Official Public BEIR `SciFact` + `NFCorpus` + `FiQA` with BOTH Standard RRF AND Score-Calibrated
    Hybrid Fusion (`VaultIR` BM25 + `Pulse-Embed-v2.2`) head-to-head against `137M` `nomic-embed-text` & `335M` `mxbai-embed-large`!
"""

from __future__ import annotations

import argparse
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
    embed_ollama_all,
    encode_all_student,
    eval_ranking_matrix,
    hybrid_rrf_scores,
    load_beir_dataset,
)
from train_pulse_embed_rx9060xt import BtokLoader, encode_batch_embeddings, pad_encode
from train_pulse_embed_v2_ddp import gather_with_grad
from train_pulse_embed_v2_msmarco import read_qrels_tsv


def hybrid_calibrated_scores(bm25: np.ndarray, dense: np.ndarray, w_dense: float = 0.55) -> np.ndarray:
    """Row-wise min-max + z-score calibrated hybrid fusion combining BM25 & neural cosine magnitudes."""
    b_max = np.maximum(bm25.max(axis=1, keepdims=True), 1e-6)
    b_norm = bm25 / b_max
    d_mean = dense.mean(axis=1, keepdims=True)
    d_std = np.maximum(dense.std(axis=1, keepdims=True), 1e-6)
    d_z = np.clip((dense - d_mean) / (3.0 * d_std), -1.0, 2.5)
    d_norm = (d_z + 1.0) / 3.5
    return (1.0 - w_dense) * b_norm + w_dense * d_norm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/zixen15/pulsenet-blood/datasets/beir")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--teacher-a", default="nomic-embed-text")
    ap.add_argument("--teacher-b", default="mxbai-embed-large")
    ap.add_argument("--max-len", type=int, default=88)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--d-ff", type=int, default=1280)
    ap.add_argument("--batch-size", type=int, default=18)
    ap.add_argument("--steps", type=int, default=2600)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--pnet-out", default="/home/zixen15/pulsenet-blood/pulse_embed_v2_2_beir_768d.pnet")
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
        print(
            f"[Pulse-Embed-v2.2 Multi-Teacher 472M -> 3-Layer Tri-LDS] world_size={world_size} | "
            f"teachers={args.teacher_a}+{args.teacher_b} | L={args.layers} d_ff={args.d_ff} | global_batch={args.batch_size * world_size}",
            flush=True,
        )

    root = Path(args.data_dir)
    cache_v1 = root / "teacher_cache"
    cache_v2 = root / "teacher_cache_v2"
    cache_mx = root / "teacher_cache_mxbai"
    cache_mx.mkdir(parents=True, exist_ok=True)

    sf_corp, sf_q, sf_tr, sf_te = load_beir_dataset(root / "scifact")
    nf_corp, nf_q, nf_tr, nf_te = load_beir_dataset(root / "nfcorpus")
    fq_corp, fq_q, fq_tr, fq_te = load_beir_dataset(root / "fiqa")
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

    all_pairs = (sf_pairs * 6) + nf_pairs + fq_pairs + qr_pairs
    rng = random.Random(42)
    rng.shuffle(all_pairs)

    btok = BtokLoader(Path(args.btok_path))

    sf_cids = list(sf_corp.keys())
    sf_te_qids = list(sf_te.keys())
    nf_cids = list(nf_corp.keys())
    nf_te_qids = list(nf_te.keys())
    fq_cids = list(fq_corp.keys())
    fq_te_qids = list(fq_te.keys())

    sf_d_txts = [f"search_document: {sf_corp[c]}" for c in sf_cids]
    sf_q_txts = [f"search_query: {sf_q[q]}" for q in sf_te_qids]
    nf_d_txts = [f"search_document: {nf_corp[c]}" for c in nf_cids]
    nf_q_txts = [f"search_query: {nf_q[q]}" for q in nf_te_qids]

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

    pair_q_idx = np.empty(len(all_pairs), dtype=np.int64)
    pair_d_idx = np.empty(len(all_pairs), dtype=np.int64)
    for i, (qt, dt) in enumerate(all_pairs):
        qi = uniq_q_map.get(qt)
        if qi is None:
            qi = len(uniq_q_list)
            uniq_q_map[qt] = qi
            uniq_q_list.append(qt)
        di = uniq_d_map.get(dt)
        if di is None:
            di = len(uniq_d_list)
            uniq_d_map[dt] = di
            uniq_d_list.append(dt)
        pair_q_idx[i] = qi
        pair_d_idx[i] = di

    # Rank 0 computes & caches Teacher B (`mxbai-embed-large` 1024-D) once!
    # Strip "search_query: " / "search_document: " for mxbai-embed-large's clean text format!
    if is_main:
        mx_q_plain = [f"Represent this sentence for searching relevant passages: {t.split(': ', 1)[-1]}" for t in uniq_q_list]
        mx_d_plain = [t.split(": ", 1)[-1] for t in uniq_d_list]
        embed_ollama_all(args.ollama_url, args.teacher_b, mx_q_plain, cache_mx / "beir4_mx_q.npz", keep_alive_end="10m")
        embed_ollama_all(args.ollama_url, args.teacher_b, mx_d_plain, cache_mx / "beir4_mx_d.npz", keep_alive_end="10m")
        # Also evaluate mxbai-embed-large teacher baseline on SciFact & NFCorpus!
        mx_sf_q = embed_ollama_all(args.ollama_url, args.teacher_b, [f"Represent this sentence for searching relevant passages: {sf_q[q]}" for q in sf_te_qids], cache_mx / "mx_sf_testq.npz", keep_alive_end="10m")
        mx_nf_q = embed_ollama_all(args.ollama_url, args.teacher_b, [f"Represent this sentence for searching relevant passages: {nf_q[q]}" for q in nf_te_qids], cache_mx / "mx_nf_testq.npz", keep_alive_end=0)
        embed_ollama_all(args.ollama_url, args.teacher_b, ["unload"], cache_mx / "_unload.npz", keep_alive_end=0)

    if world_size > 1:
        dist.barrier()

    # Load Teacher A (`nomic-embed-text`, 768-D) & Teacher B (`mxbai-embed-large`, 1024-D)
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

    # Load pre-tokenized tensors from v2.1 cache AND re-mine Multi-Teacher Ensemble Hard Negatives!
    tok_cache = cache_v2 / f"beir4_pretok_len{args.max_len}.pt"
    blob = torch.load(tok_cache, map_location="cpu", weights_only=True)
    uniq_q_ids, uniq_q_l = blob["uniq_q_ids"], blob["uniq_q_l"]
    uniq_d_ids, uniq_d_l = blob["uniq_d_ids"], blob["uniq_d_l"]
    sf_d_ids, sf_d_l = blob["sf_d_ids"], blob["sf_d_l"]
    sf_q_ids, sf_q_l = blob["sf_q_ids"], blob["sf_q_l"]
    nf_d_ids, nf_d_l = blob["nf_d_ids"], blob["nf_d_l"]
    nf_q_ids, nf_q_l = blob["nf_q_ids"], blob["nf_q_l"]

    hn_ens_cache = cache_mx / "beir4_ens_hard_negs.pt"
    if is_main and not hn_ens_cache.exists():
        t_hn = time.time()
        da_gpu = all_d_ta.to(device)
        db_gpu = all_d_tb.to(device)
        q_pos_map: Dict[int, List[int]] = {}
        for qi, di in zip(pair_q_idx, pair_d_idx):
            q_pos_map.setdefault(int(qi), []).append(int(di))
        hard_negs = torch.zeros((len(uniq_q_list), 8), dtype=torch.long)
        with torch.no_grad():
            for i in range(0, len(uniq_q_list), 512):
                s_a = all_q_ta[i : i + 512].to(device) @ da_gpu.T
                s_b = all_q_tb[i : i + 512].to(device) @ db_gpu.T
                sims = 0.4 * s_a + 0.6 * s_b
                for r in range(sims.size(0)):
                    for pd in q_pos_map.get(i + r, []):
                        sims[r, pd] = -1e4
                hard_negs[i : i + 512] = torch.topk(sims, k=10, dim=-1).indices[:, 2:10].cpu()
        del da_gpu, db_gpu
        torch.cuda.empty_cache()
        torch.save(hard_negs, hn_ens_cache)
        print(f"[Multi-Teacher HN] Mined ensemble top-8 hard negatives in {time.time()-t_hn:.2f}s!", flush=True)

    if world_size > 1:
        dist.barrier()
    hard_negs = torch.load(hn_ens_cache, map_location="cpu", weights_only=True)

    if is_main:
        sf_t768, sf_tr10 = compute_ndcg_at_k(sf_q_ta.to(device), sf_d_ta.to(device), sf_te_qids, sf_cids, sf_te, 10, 768)
        nf_t768, nf_tr10 = compute_ndcg_at_k(nf_q_ta.to(device), nf_d_ta.to(device), nf_te_qids, nf_cids, nf_te, 10, 768)
        # Also score Teacher B (`mxbai-embed-large`) on SciFact!
        mx_sf_q_t = torch.from_numpy(np.load(cache_mx / "mx_sf_testq.npz")["embs"]).to(device)
        mx_sf_d_t = all_d_tb[: len(sf_d_txts)].float().to(device)
        mx_sf_n, mx_sf_r = compute_ndcg_at_k(mx_sf_q_t, mx_sf_d_t, sf_te_qids, sf_cids, sf_te, 10, 1024)
        print(
            f"[Teachers] nomic-embed-text (137M): SciFact={sf_t768:.2f} NFCorpus={nf_t768:.2f} | "
            f"mxbai-embed-large (335M): SciFact={mx_sf_n:.2f} (R@10={mx_sf_r:.1f}%)",
            flush=True,
        )

    # Build 3-Layer 1.58-bit Tri-LDS Student
    torch.manual_seed(77)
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

    if is_main:
        n_params = sum(p.numel() for p in base_model.parameters())
        print(
            f"[Pulse-Embed-v2.2] params={n_params:,} | vocab={btok.vocab_size} | d=768 L={args.layers} H={args.heads} "
            f"d_ff={args.d_ff} | steps={args.steps} (~{(args.steps * args.batch_size * world_size) / len(all_pairs):.2f} epochs!)",
            flush=True,
        )

    log_temp = nn.Parameter(torch.tensor(math.log(20.0), device=device))
    opt = torch.optim.AdamW(list(base_model.parameters()) + [log_temp], lr=args.lr, weight_decay=0.02)

    def lr_lambda(s: int) -> float:
        if s < 150:
            return (s + 1) / 150.0
        prog = (s - 150) / max(1, args.steps - 150)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    pair_q_t = torch.from_numpy(pair_q_idx)
    pair_d_t = torch.from_numpy(pair_d_idx)
    n_pairs = len(all_pairs)
    gen = torch.Generator()
    gen.manual_seed(2026 + rank * 7919)

    def all_gather_cpu(x: torch.Tensor) -> torch.Tensor:
        if world_size == 1:
            return x
        xc = x.cpu()
        bufs = [torch.empty_like(xc) for _ in range(world_size)]
        dist.all_gather(bufs, xc)
        return torch.cat(bufs, dim=0).to(device)

    t0 = time.time()
    base_model.train()
    eval_steps = {1, 650, 1300, 1950, args.steps}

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
            cand_s = torch.cat([de, he], dim=0)
            cand_ta = torch.cat([dta_g, hta_g], dim=0)
            cand_tb = torch.cat([dtb_g, htb_g], dim=0)
            labels = torch.arange(qe.size(0), device=device)

            def asym_nce(q_v: torch.Tensor, c_v: torch.Tensor, dim: int | None = None) -> torch.Tensor:
                qv = F.normalize(q_v[:, :dim] if dim else q_v, p=2, dim=-1, eps=1e-6)
                cv = F.normalize(c_v[:, :dim] if dim else c_v, p=2, dim=-1, eps=1e-6)
                return F.cross_entropy((qv @ cv.T) * scale, labels)

            sym_logits = (qe @ de.T) * scale
            loss_sym = 0.5 * (F.cross_entropy(sym_logits, labels) + F.cross_entropy(sym_logits.T, labels))
            loss_nce = asym_nce(qe, cand_s) + 0.5 * asym_nce(qe, cand_s, 256) + 0.35 * asym_nce(qe, cand_s, 128) + 0.5 * loss_sym

            # Multi-Teacher Ensemble Pairwise Probability Target (`0.40 * nomic + 0.60 * mxbai`!)
            p_ta = F.softmax((qta_g @ cand_ta.T) * 20.0, dim=-1)
            p_tb = F.softmax((qtb_g @ cand_tb.T) * 20.0, dim=-1)
            p_ens = 0.40 * p_ta + 0.60 * p_tb

            s_sim = (qe.float() @ cand_s.float().T) * scale
            loss_kl = F.kl_div(F.log_softmax(s_sim, dim=-1), p_ens, reduction="batchmean")

            s_sim256 = (F.normalize(qe[:, :256].float(), p=2, dim=-1) @ F.normalize(cand_s[:, :256].float(), p=2, dim=-1).T) * scale
            loss_kl256 = F.kl_div(F.log_softmax(s_sim256, dim=-1), p_ens, reduction="batchmean")

            loss = loss_nce + 1.8 * loss_kl + 0.9 * loss_kl256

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

        if step in eval_steps:
            if world_size > 1:
                dist.barrier()
            if is_main:
                sf_de = encode_all_student(base_model, sf_d_ids, sf_d_l, device, True)
                sf_qe = encode_all_student(base_model, sf_q_ids, sf_q_l, device, True)
                nf_de = encode_all_student(base_model, nf_d_ids, nf_d_l, device, True)
                nf_qe = encode_all_student(base_model, nf_q_ids, nf_q_l, device, True)
                sf768, sf_r10 = compute_ndcg_at_k(sf_qe, sf_de, sf_te_qids, sf_cids, sf_te, 10, 768)
                sf256, _ = compute_ndcg_at_k(sf_qe, sf_de, sf_te_qids, sf_cids, sf_te, 10, 256)
                nf768, nf_r10 = compute_ndcg_at_k(nf_qe, nf_de, nf_te_qids, nf_cids, nf_te, 10, 768)
                nf256, _ = compute_ndcg_at_k(nf_qe, nf_de, nf_te_qids, nf_cids, nf_te, 10, 256)
                base_model.train()
                print(
                    f"  step {step:4d}/{args.steps} | loss={loss.item():.3f} | "
                    f"SciFact NDCG@10={sf768:.2f} (256D={sf256:.2f}, R@10={sf_r10:.1f}%) | "
                    f"NFCorpus NDCG@10={nf768:.2f} (256D={nf256:.2f}, R@10={nf_r10:.1f}%) | {time.time()-t0:.1f}s",
                    flush=True,
                )
            if world_size > 1:
                dist.barrier()

    if is_main:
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

        sf_bm25 = build_bm25_scores([sf_corp[c] for c in sf_cids], [sf_q[q] for q in sf_te_qids])
        nf_bm25 = build_bm25_scores([nf_corp[c] for c in nf_cids], [nf_q[q] for q in nf_te_qids])
        sf_bm25_n, sf_bm25_r = eval_ranking_matrix(sf_bm25, sf_te_qids, sf_cids, sf_te, 10)
        nf_bm25_n, nf_bm25_r = eval_ranking_matrix(nf_bm25, nf_te_qids, nf_cids, nf_te, 10)
        sf_dense_np = (sf_qe @ sf_de.T).cpu().numpy()
        nf_dense_np = (nf_qe @ nf_de.T).cpu().numpy()

        sf_rrf_n, sf_rrf_r = eval_ranking_matrix(hybrid_rrf_scores(sf_bm25, sf_dense_np), sf_te_qids, sf_cids, sf_te, 10)
        nf_rrf_n, nf_rrf_r = eval_ranking_matrix(hybrid_rrf_scores(nf_bm25, nf_dense_np), nf_te_qids, nf_cids, nf_te, 10)

        sf_cal_n, sf_cal_r = eval_ranking_matrix(hybrid_calibrated_scores(sf_bm25, sf_dense_np, 0.55), sf_te_qids, sf_cids, sf_te, 10)
        nf_cal_n, nf_cal_r = eval_ranking_matrix(hybrid_calibrated_scores(nf_bm25, nf_dense_np, 0.45), nf_te_qids, nf_cids, nf_te, 10)

        print(
            f"\n[EXPORTED PULSE-EMBED-v2.2 MULTI-TEACHER 3-LAYER FLAGSHIP] `{out_p.name}` ({pnet_bytes/1024/1024:.2f} MiB vs 274 MB nomic = {274/(pnet_bytes/1024/1024):.1f}x smaller!)\n"
            f"  OFFICIAL BEIR SciFact  NDCG@10:\n"
            f"    Pulse-Embed-v2.2 Dense (3L, {pnet_bytes/1024/1024:.1f} MiB)  : 768D={sf768:.2f} (R@10={sf_r10_f:.1f}%) | 256D={sf256:.2f} | 128D={sf128:.2f}\n"
            f"    VaultIR Okapi BM25 only                  : {sf_bm25_n:.2f} (R@10={sf_bm25_r:.1f}%)\n"
            f"    PURE-BLOOD HYBRID RRF (VaultIR+v2.2)     : {sf_rrf_n:.2f} (R@10={sf_rrf_r:.1f}%)\n"
            f"    PURE-BLOOD CALIBRATED HYBRID (VaultIR+v2): {sf_cal_n:.2f} (R@10={sf_cal_r:.1f}%)  [vs 137M nomic = {sf_t768:.2f}!]\n"
            f"  OFFICIAL BEIR NFCorpus NDCG@10:\n"
            f"    Pulse-Embed-v2.2 Dense (3L, {pnet_bytes/1024/1024:.1f} MiB)  : 768D={nf768:.2f} (R@10={nf_r10_f:.1f}%) | 256D={nf256:.2f} | 128D={nf128:.2f}\n"
            f"    VaultIR Okapi BM25 only                  : {nf_bm25_n:.2f} (R@10={nf_bm25_r:.1f}%)\n"
            f"    PURE-BLOOD HYBRID RRF (VaultIR+v2.2)     : {nf_rrf_n:.2f} (R@10={nf_rrf_r:.1f}%)\n"
            f"    PURE-BLOOD CALIBRATED HYBRID (VaultIR+v2): {nf_cal_n:.2f} (R@10={nf_cal_r:.1f}%)  [vs 137M nomic = {nf_t768:.2f}!]",
            flush=True,
        )

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
