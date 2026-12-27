"""
Pulse-Embed-v2.1 Dual-GPU ROCm DDP Flagship Trainer & Official 3-Benchmark BEIR Evaluator.

Runs across BOTH AMD Radeon RX 9060 XT GPUs (`torchrun --nproc_per_node=2`) with:
  - Cross-GPU Contrastive `all_gather` (`batch=24/GPU -> 48 global queries x 96 pos+hard-neg candidates`!)
  - 2.5+ Full Epochs (`3,000` dual-GPU steps = `144,000` samples over `56,980` 4-domain BEIR pairs)
  - Cached 5,025-vocab `BloodTok` `.btok`, cached teacher embeddings, & cached pre-tokenized `.pt` tensors
  - Evaluates Official Public BEIR `SciFact` + `NFCorpus` + `FiQA` (ZERO test leakage!)
    comparing Dense (`768/256/128-D` MRL) vs `VaultIR` BM25 vs Pure-Blood Hybrid RRF vs `137M` `nomic-embed-text`!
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
from torch.nn.parallel import DistributedDataParallel as DDP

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
from train_pulse_embed_v2_msmarco import read_qrels_tsv


def gather_with_grad(t: torch.Tensor, world_size: int, rank: int, use_cpu_comm: bool = False) -> torch.Tensor:
    """All-gather embeddings across GPUs while preserving exact autograd on local rank's slice!"""
    if world_size == 1:
        return t
    if use_cpu_comm:
        t_cpu = t.detach().cpu()
        gathered_cpu = [torch.empty_like(t_cpu) for _ in range(world_size)]
        dist.all_gather(gathered_cpu, t_cpu)
        gathered = [g.to(t.device) for g in gathered_cpu]
    else:
        gathered = [torch.empty_like(t) for _ in range(world_size)]
        dist.all_gather(gathered, t.detach())
    gathered[rank] = t
    return torch.cat(gathered, dim=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/zixen15/pulsenet-blood/datasets/beir")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--teacher", default="nomic-embed-text")
    ap.add_argument("--max-len", type=int, default=88)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--d-ff", type=int, default=1536)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=2.2e-3)
    ap.add_argument("--backend", default="gloo", choices=["gloo", "nccl"])
    ap.add_argument("--pnet-out", default="/home/zixen15/pulsenet-blood/pulse_embed_v2_1_beir_768d.pnet")
    ap.add_argument("--btok-path", default="/home/zixen15/pulsenet-blood/pulse_embed_v2_8k.btok")
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    is_main = rank == 0

    use_cpu_comm = args.backend == "gloo"
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=args.backend)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    if is_main:
        print(
            f"[Pulse-Embed-v2.1 Dual-GPU DDP] world_size={world_size} | "
            f"GPU0={torch.cuda.get_device_name(0)} | global_batch={args.batch_size * world_size} "
            f"(x2 hard-neg pool = {args.batch_size * world_size * 2} cands/step!)",
            flush=True,
        )

    root = Path(args.data_dir)
    cache_v1 = root / "teacher_cache"
    cache_v2 = root / "teacher_cache_v2"
    cache_v2.mkdir(parents=True, exist_ok=True)

    # 1. Load ALL 4 Open BEIR Datasets (ZERO test leakage!)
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
    fq_te_qids = list(fq_te.keys())

    sf_d_txts = [f"search_document: {sf_corp[c]}" for c in sf_cids]
    sf_q_txts = [f"search_query: {sf_q[q]}" for q in sf_te_qids]
    nf_d_txts = [f"search_document: {nf_corp[c]}" for c in nf_cids]
    nf_q_txts = [f"search_query: {nf_q[q]}" for q in nf_te_qids]

    # Deduplicate unique training queries & docs in deterministic order matching cached teacher `.npz`!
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

    # Load cached teacher vectors (0 Ollama calls!)
    sf_d_t = torch.from_numpy(np.load(cache_v1 / "sf_docs.npz")["embs"])
    sf_q_t = torch.from_numpy(np.load(cache_v1 / "sf_testq.npz")["embs"])
    nf_d_t = torch.from_numpy(np.load(cache_v1 / "nf_docs.npz")["embs"])
    nf_q_t = torch.from_numpy(np.load(cache_v1 / "nf_testq.npz")["embs"])
    q_t_np = np.load(cache_v2 / "beir4_uniq_q.npz")["embs"]
    extra_d_t_np = np.load(cache_v2 / "beir4_extra_d.npz")["embs"]

    txt_to_pre = {t: sf_d_t[i].numpy() for i, t in enumerate(sf_d_txts)}
    for i, t in enumerate(nf_d_txts):
        if t not in txt_to_pre:
            txt_to_pre[t] = nf_d_t[i].numpy()
    pre_dedup_np = np.stack([txt_to_pre[t] for t in uniq_d_list[:n_pre_docs]], axis=0)
    all_d_t = torch.from_numpy(np.concatenate([pre_dedup_np, extra_d_t_np], axis=0)).half()
    all_q_t = torch.from_numpy(q_t_np).half()

    # 2. Rank 0 builds & caches pre-tokenized tensors + top-8 teacher hard negatives ONCE!
    tok_cache = cache_v2 / f"beir4_pretok_len{args.max_len}.pt"
    if is_main and not tok_cache.exists():
        t_tok = time.time()
        uniq_q_ids, uniq_q_l = pad_encode(btok, uniq_q_list, args.max_len)
        uniq_d_ids, uniq_d_l = pad_encode(btok, uniq_d_list, args.max_len)
        sf_d_ids, sf_d_l = pad_encode(btok, sf_d_txts, args.max_len)
        sf_q_ids, sf_q_l = pad_encode(btok, sf_q_txts, args.max_len)
        nf_d_ids, nf_d_l = pad_encode(btok, nf_d_txts, args.max_len)
        nf_q_ids, nf_q_l = pad_encode(btok, nf_q_txts, args.max_len)

        d_gpu = all_d_t.to(device)
        q_pos_map: Dict[int, List[int]] = {}
        for qi, di in zip(pair_q_idx, pair_d_idx):
            q_pos_map.setdefault(int(qi), []).append(int(di))
        hard_negs = torch.zeros((len(uniq_q_list), 8), dtype=torch.long)
        with torch.no_grad():
            for i in range(0, len(uniq_q_list), 512):
                qb = all_q_t[i : i + 512].to(device)
                sims = qb @ d_gpu.T
                for r in range(qb.size(0)):
                    for pd in q_pos_map.get(i + r, []):
                        sims[r, pd] = -1e4
                hard_negs[i : i + 512] = torch.topk(sims, k=10, dim=-1).indices[:, 2:10].cpu()
        del d_gpu
        torch.cuda.empty_cache()

        torch.save(
            {
                "uniq_q_ids": uniq_q_ids, "uniq_q_l": uniq_q_l,
                "uniq_d_ids": uniq_d_ids, "uniq_d_l": uniq_d_l,
                "sf_d_ids": sf_d_ids, "sf_d_l": sf_d_l,
                "sf_q_ids": sf_q_ids, "sf_q_l": sf_q_l,
                "nf_d_ids": nf_d_ids, "nf_d_l": nf_d_l,
                "nf_q_ids": nf_q_ids, "nf_q_l": nf_q_l,
                "hard_negs": hard_negs,
            },
            tok_cache,
        )
        print(f"[Cache Built] Tokenized & mined hard negatives into `{tok_cache.name}` in {time.time()-t_tok:.1f}s!", flush=True)

    if world_size > 1:
        dist.barrier()

    blob = torch.load(tok_cache, map_location="cpu", weights_only=True)
    uniq_q_ids, uniq_q_l = blob["uniq_q_ids"], blob["uniq_q_l"]
    uniq_d_ids, uniq_d_l = blob["uniq_d_ids"], blob["uniq_d_l"]
    sf_d_ids, sf_d_l = blob["sf_d_ids"], blob["sf_d_l"]
    sf_q_ids, sf_q_l = blob["sf_q_ids"], blob["sf_q_l"]
    nf_d_ids, nf_d_l = blob["nf_d_ids"], blob["nf_d_l"]
    nf_q_ids, nf_q_l = blob["nf_q_ids"], blob["nf_q_l"]
    hard_negs = blob["hard_negs"]

    if is_main:
        sf_t768, sf_tr10 = compute_ndcg_at_k(sf_q_t.to(device), sf_d_t.to(device), sf_te_qids, sf_cids, sf_te, 10, 768)
        nf_t768, nf_tr10 = compute_ndcg_at_k(nf_q_t.to(device), nf_d_t.to(device), nf_te_qids, nf_cids, nf_te, 10, 768)
        print(
            f"[Teacher `nomic-embed-text`] SciFact NDCG@10={sf_t768:.2f} (R@10={sf_tr10:.1f}%) | "
            f"NFCorpus NDCG@10={nf_t768:.2f} (R@10={nf_tr10:.1f}%)",
            flush=True,
        )

    # 3. Build Dual-GPU Distributed 1.58-bit Tri-LDS Model (identical init + exact gradient AllReduce!)
    torch.manual_seed(42)
    base_model = PulseNetTriLDSv3(
        vocab_size=btok.vocab_size,
        d_model=768,
        n_layers=args.layers,
        n_heads=args.heads,
        d_ff=args.d_ff,
    ).to(device)
    if world_size > 1:
        for p in base_model.parameters():
            if use_cpu_comm:
                buf = p.data.cpu()
                dist.broadcast(buf, src=0)
                p.data.copy_(buf.to(device))
            else:
                dist.broadcast(p.data, src=0)
    model = base_model

    if is_main:
        n_params = sum(p.numel() for p in base_model.parameters())
        print(
            f"[Pulse-Embed-v2.1] params={n_params:,} | vocab={btok.vocab_size} | d=768 L={args.layers} H={args.heads} "
            f"d_ff={args.d_ff} | steps={args.steps} (~{(args.steps * args.batch_size * world_size) / len(all_pairs):.2f} epochs!)",
            flush=True,
        )

    log_temp = nn.Parameter(torch.tensor(math.log(20.0), device=device))
    opt = torch.optim.AdamW(list(model.parameters()) + [log_temp], lr=args.lr, weight_decay=0.02)
    # Linear warmup 150 steps -> cosine decay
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
    gen.manual_seed(1337 + rank * 9973)

    t0 = time.time()
    model.train()
    eval_steps = {1, 500, 1000, 1500, 2000, 2500, args.steps}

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

        qt_v = all_q_t[qi].to(device, dtype=torch.float32, non_blocking=True)
        dt_v = all_d_t[di].to(device, dtype=torch.float32, non_blocking=True)
        ht_v = all_d_t[hi].to(device, dtype=torch.float32, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            qe_loc = encode_batch_embeddings(base_model, q_ids, q_l)
            de_loc = encode_batch_embeddings(base_model, d_ids, d_l)
            he_loc = encode_batch_embeddings(base_model, h_ids, h_l)

            # Cross-GPU All-Gather -> 48 global queries x 96 global (pos + hard-neg) candidates!
            qe = gather_with_grad(qe_loc, world_size, rank, use_cpu_comm)
            de = gather_with_grad(de_loc, world_size, rank, use_cpu_comm)
            he = gather_with_grad(he_loc, world_size, rank, use_cpu_comm)

            if world_size > 1:
                if use_cpu_comm:
                    qt_c, dt_c, ht_c = qt_v.cpu(), dt_v.cpu(), ht_v.cpu()
                    qt_all = [torch.empty_like(qt_c) for _ in range(world_size)]
                    dt_all = [torch.empty_like(dt_c) for _ in range(world_size)]
                    ht_all = [torch.empty_like(ht_c) for _ in range(world_size)]
                    dist.all_gather(qt_all, qt_c)
                    dist.all_gather(dt_all, dt_c)
                    dist.all_gather(ht_all, ht_c)
                    qt_g = torch.cat(qt_all, dim=0).to(device)
                    dt_g = torch.cat(dt_all, dim=0).to(device)
                    ht_g = torch.cat(ht_all, dim=0).to(device)
                else:
                    qt_all = [torch.empty_like(qt_v) for _ in range(world_size)]
                    dt_all = [torch.empty_like(dt_v) for _ in range(world_size)]
                    ht_all = [torch.empty_like(ht_v) for _ in range(world_size)]
                    dist.all_gather(qt_all, qt_v)
                    dist.all_gather(dt_all, dt_v)
                    dist.all_gather(ht_all, ht_v)
                    qt_g = torch.cat(qt_all, dim=0)
                    dt_g = torch.cat(dt_all, dim=0)
                    ht_g = torch.cat(ht_all, dim=0)
            else:
                qt_g, dt_g, ht_g = qt_v, dt_v, ht_v

            scale = log_temp.exp().clamp(6.0, 45.0)
            cand_s = torch.cat([de, he], dim=0)  # (2*G, 768)
            cand_t = torch.cat([dt_g, ht_g], dim=0)
            labels = torch.arange(qe.size(0), device=device)

            def asym_nce(q_v: torch.Tensor, c_v: torch.Tensor, dim: int | None = None) -> torch.Tensor:
                qv = F.normalize(q_v[:, :dim] if dim else q_v, p=2, dim=-1, eps=1e-6)
                cv = F.normalize(c_v[:, :dim] if dim else c_v, p=2, dim=-1, eps=1e-6)
                return F.cross_entropy((qv @ cv.T) * scale, labels)

            sym_logits = (qe @ de.T) * scale
            loss_sym = 0.5 * (F.cross_entropy(sym_logits, labels) + F.cross_entropy(sym_logits.T, labels))
            loss_nce = asym_nce(qe, cand_s) + 0.5 * asym_nce(qe, cand_s, 256) + 0.35 * asym_nce(qe, cand_s, 128) + 0.5 * loss_sym

            t_sim = (qt_g @ cand_t.T) * 20.0
            s_sim = (qe.float() @ cand_s.float().T) * scale
            loss_kl = F.kl_div(F.log_softmax(s_sim, dim=-1), F.softmax(t_sim, dim=-1), reduction="batchmean")

            t_sim256 = (F.normalize(qt_g[:, :256], p=2, dim=-1) @ F.normalize(cand_t[:, :256], p=2, dim=-1).T) * 20.0
            s_sim256 = (F.normalize(qe[:, :256].float(), p=2, dim=-1) @ F.normalize(cand_s[:, :256].float(), p=2, dim=-1).T) * scale
            loss_kl256 = F.kl_div(F.log_softmax(s_sim256, dim=-1), F.softmax(t_sim256, dim=-1), reduction="batchmean")

            loss = loss_nce + 1.5 * loss_kl + 0.75 * loss_kl256

        opt.zero_grad()
        loss.backward()
        # Exact Dual-GPU Gradient AllReduce (packed flat vector for gloo = 1 fast call!)
        if world_size > 1:
            params_with_grad = [p for p in base_model.parameters() if p.grad is not None]
            if log_temp.grad is not None:
                params_with_grad.append(log_temp)
            if use_cpu_comm:
                flat = torch.cat([p.grad.detach().reshape(-1) for p in params_with_grad]).cpu()
                dist.all_reduce(flat, op=dist.ReduceOp.SUM)
                flat.div_(world_size)
                flat_gpu = flat.to(device)
                off = 0
                for p in params_with_grad:
                    n = p.grad.numel()
                    p.grad.copy_(flat_gpu[off : off + n].view_as(p.grad))
                    off += n
            else:
                for p in params_with_grad:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                    p.grad.div_(world_size)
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

    # 4. Rank 0 exports BLAKE3 `.pnet v3` + Official BEIR SciFact + NFCorpus + FiQA evaluation!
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
        sf_hyb_n, sf_hyb_r = eval_ranking_matrix(hybrid_rrf_scores(sf_bm25, sf_dense_np), sf_te_qids, sf_cids, sf_te, 10)
        nf_hyb_n, nf_hyb_r = eval_ranking_matrix(hybrid_rrf_scores(nf_bm25, nf_dense_np), nf_te_qids, nf_cids, nf_te, 10)

        # Also evaluate Official BEIR FiQA test split (648 test queries over all 57,638 financial docs!)
        fq_cids = list(fq_corp.keys())
        fq_d_txts = [f"search_document: {fq_corp[c]}" for c in fq_cids]
        fq_q_txts = [f"search_query: {fq_q[q]}" for q in fq_te_qids]
        fq_d_ids, fq_d_l = pad_encode(btok, fq_d_txts, args.max_len)
        fq_q_ids, fq_q_l = pad_encode(btok, fq_q_txts, args.max_len)
        fq_de = encode_all_student(base_model, fq_d_ids, fq_d_l, device, True)
        fq_qe = encode_all_student(base_model, fq_q_ids, fq_q_l, device, True)
        fq768, fq_r10 = compute_ndcg_at_k(fq_qe, fq_de, fq_te_qids, fq_cids, fq_te, 10, 768)
        fq256, _ = compute_ndcg_at_k(fq_qe, fq_de, fq_te_qids, fq_cids, fq_te, 10, 256)

        print(
            f"\n[EXPORTED PULSE-EMBED-v2.1 DUAL-GPU DDP FLAGSHIP] `{out_p.name}` ({pnet_bytes/1024/1024:.2f} MiB vs 274 MB teacher = {274/(pnet_bytes/1024/1024):.1f}x smaller!)\n"
            f"  OFFICIAL BEIR SciFact  NDCG@10:\n"
            f"    Pulse-Embed-v2.1 Dense ({pnet_bytes/1024/1024:.1f} MiB) : 768D={sf768:.2f} (R@10={sf_r10_f:.1f}%) | 256D={sf256:.2f} | 128D={sf128:.2f}\n"
            f"    VaultIR Okapi BM25 only               : {sf_bm25_n:.2f} (R@10={sf_bm25_r:.1f}%)\n"
            f"    PURE-BLOOD HYBRID (VaultIR+Pulse-v2.1): {sf_hyb_n:.2f} (R@10={sf_hyb_r:.1f}%)  [vs 137M nomic-embed-text = {sf_t768:.2f}!]\n"
            f"  OFFICIAL BEIR NFCorpus NDCG@10:\n"
            f"    Pulse-Embed-v2.1 Dense ({pnet_bytes/1024/1024:.1f} MiB) : 768D={nf768:.2f} (R@10={nf_r10_f:.1f}%) | 256D={nf256:.2f} | 128D={nf128:.2f}\n"
            f"    VaultIR Okapi BM25 only               : {nf_bm25_n:.2f} (R@10={nf_bm25_r:.1f}%)\n"
            f"    PURE-BLOOD HYBRID (VaultIR+Pulse-v2.1): {nf_hyb_n:.2f} (R@10={nf_hyb_r:.1f}%)  [vs 137M nomic-embed-text = {nf_t768:.2f}!]\n"
            f"  OFFICIAL BEIR FiQA (57,638 financial docs, 648 unseen test Q):\n"
            f"    Pulse-Embed-v2.1 Dense ({pnet_bytes/1024/1024:.1f} MiB) : 768D={fq768:.2f} (R@10={fq_r10:.1f}%) | 256D={fq256:.2f}",
            flush=True,
        )

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
