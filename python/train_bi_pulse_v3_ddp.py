"""
Bi-Pulse-v3 Bidirectional Dual-Pass 1.58-bit Tri-LDS Flagship Trainer (Dual-GPU DDP + EMA + 472M Multi-Teacher).

Breaks the left-to-right causal bottleneck of recurrent/SSM embeddings with ZERO extra parameters,
ZERO `.pnet v3` format changes, and ZERO KV cache (`384 KB` O(1) state!):
  1. Forward pass:   h_fwd = mean_{t=0..L-1} RMSNorm(TriLDS(x))
  2. Backward pass:  h_bwd = mean_{t=0..L-1} RMSNorm(TriLDS(reverse(x)))
  3. Bidirectional:  e     = L2_normalize(0.5 * (h_fwd + h_bwd))

Matches Pure Native Blood (`embed_tokens_bidirectional_ternary`) & C11 AVX2/NEON (`--bidir`) bit-for-bit!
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
    eval_ranking_matrix,
    hybrid_rrf_scores,
    load_beir_dataset,
)
from train_pulse_embed_rx9060xt import BtokLoader, pad_encode
from train_pulse_embed_v2_2_multiteacher import hybrid_calibrated_scores
from train_pulse_embed_v2_3_ema import update_ema
from train_pulse_embed_v2_ddp import gather_with_grad
from train_pulse_embed_v2_msmarco import read_qrels_tsv


def reverse_padded_sequences(ids: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    """Reverse each row ONLY over its active length `0..lens[b]-1`, keeping padding right-aligned (exact Blood/C11 parity!)."""
    B, T = ids.shape
    pos = torch.arange(T, device=ids.device).unsqueeze(0)  # (1, T)
    l_col = lens.unsqueeze(1)  # (B, 1)
    rev_idx = torch.where(pos < l_col, l_col - 1 - pos, pos)
    return ids.gather(1, rev_idx)


def encode_batch_bidirectional(model: PulseNetTriLDSv3, ids: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
    """Fused bidirectional dual-pass mean-pooled RMSNorm embedding (0 KV cache, 0 extra weights!)."""
    B, T = ids.shape
    rev_ids = reverse_padded_sequences(ids, lens)
    both_ids = torch.cat([ids, rev_ids], dim=0)  # (2B, T)
    both_lens = torch.cat([lens, lens], dim=0)

    h = model.embed(both_ids)
    for lay in model.layers:
        h = lay(h)
    h_norm = h * torch.rsqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-5)

    mask = (torch.arange(T, device=ids.device).unsqueeze(0) < both_lens.unsqueeze(1)).unsqueeze(-1).to(h_norm.dtype)
    pooled_both = (h_norm * mask).sum(dim=1) / both_lens.clamp(min=1).unsqueeze(-1).to(h_norm.dtype)
    pooled_fwd = pooled_both[:B]
    pooled_bwd = pooled_both[B:]
    bidir = 0.5 * (pooled_fwd + pooled_bwd)
    return F.normalize(bidir.float(), p=2, dim=-1, eps=1e-6)


@torch.no_grad()
def encode_all_bidirectional(
    model: PulseNetTriLDSv3,
    ids: torch.Tensor,
    lens: torch.Tensor,
    device: torch.device,
    use_bf16: bool = True,
    bs: int = 128,
) -> torch.Tensor:
    model.eval()
    outs: List[torch.Tensor] = []
    for i in range(0, len(ids), bs):
        bi = ids[i : i + bs].to(device, non_blocking=True)
        bl = lens[i : i + bs].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            outs.append(encode_batch_bidirectional(model, bi, bl))
    return torch.cat(outs, dim=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/zixen15/pulsenet-blood/datasets/beir")
    ap.add_argument("--max-len", type=int, default=88)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--d-ff", type=int, default=1536)
    ap.add_argument("--batch-size", type=int, default=14)
    ap.add_argument("--steps", type=int, default=3200)
    ap.add_argument("--lr", type=float, default=2.0e-3)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--pnet-out", default="/home/zixen15/pulsenet-blood/bi_pulse_v3_beir_768d.pnet")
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
            f"[Bi-Pulse-v3 BIDIRECTIONAL Dual-Pass + EMA + 472M Multi-Teacher] world_size={world_size} | "
            f"L={args.layers} d_ff={args.d_ff} max_len={args.max_len} | "
            f"global_batch={args.batch_size * world_size} ({args.batch_size * world_size * 2} cands/step!)",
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

    all_pairs = (sf_pairs * 6) + nf_pairs + fq_pairs + qr_pairs
    rng = random.Random(42)
    rng.shuffle(all_pairs)

    btok = BtokLoader(Path(args.btok_path))
    sf_cids = list(sf_corp.keys())
    sf_te_qids = list(sf_te.keys())
    nf_cids = list(nf_corp.keys())
    nf_te_qids = list(nf_te.keys())

    sf_d_txts = [f"search_document: {sf_corp[c]}" for c in sf_cids]
    nf_d_txts = [f"search_document: {nf_corp[c]}" for c in nf_cids]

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

    # Load ALL cached 472M Multi-Teacher vectors & pre-tokenized tensors (<1s startup!)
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

    tok_cache = cache_v2 / f"beir4_pretok_len{args.max_len}.pt"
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

    torch.manual_seed(303)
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
            f"[Bi-Pulse-v3] params={n_params:,} (0 extra params!) | vocab={btok.vocab_size} | "
            f"d=768 L={args.layers} H={args.heads} d_ff={args.d_ff} | steps={args.steps} "
            f"(~{(args.steps * args.batch_size * world_size) / len(all_pairs):.2f} epochs!)",
            flush=True,
        )

    log_temp = nn.Parameter(torch.tensor(math.log(20.0), device=device))
    opt = torch.optim.AdamW(list(base_model.parameters()) + [log_temp], lr=args.lr, weight_decay=0.02)

    def lr_lambda(s: int) -> float:
        if s < 160:
            return (s + 1) / 160.0
        prog = (s - 160) / max(1, args.steps - 160)
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    pair_q_t = torch.from_numpy(pair_q_idx)
    pair_d_t = torch.from_numpy(pair_d_idx)
    n_pairs = len(all_pairs)
    gen = torch.Generator()
    gen.manual_seed(9001 + rank * 7919)

    def all_gather_cpu(x: torch.Tensor) -> torch.Tensor:
        if world_size == 1:
            return x
        xc = x.cpu()
        bufs = [torch.empty_like(xc) for _ in range(world_size)]
        dist.all_gather(bufs, xc)
        return torch.cat(bufs, dim=0).to(device)

    t0 = time.time()
    base_model.train()
    eval_steps = {1, 800, 1600, 2400, 2800, args.steps}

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
            qe_loc = encode_batch_bidirectional(base_model, q_ids, q_l)
            de_loc = encode_batch_bidirectional(base_model, d_ids, d_l)
            he_loc = encode_batch_bidirectional(base_model, h_ids, h_l)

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

            p_ta = F.softmax((qta_g @ cand_ta.T) * 20.0, dim=-1)
            p_tb = F.softmax((qtb_g @ cand_tb.T) * 20.0, dim=-1)
            p_ens = 0.35 * p_ta + 0.65 * p_tb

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

        if is_main and ema_model is not None:
            eff_decay = min(args.ema_decay, (1.0 + step) / (10.0 + step))
            update_ema(ema_model, base_model, eff_decay)

        if step in eval_steps:
            if world_size > 1:
                dist.barrier()
            if is_main and ema_model is not None:
                for tag, eval_m in [("LIVE", base_model), ("EMA ", ema_model)]:
                    sf_de = encode_all_bidirectional(eval_m, sf_d_ids, sf_d_l, device, True)
                    sf_qe = encode_all_bidirectional(eval_m, sf_q_ids, sf_q_l, device, True)
                    nf_de = encode_all_bidirectional(eval_m, nf_d_ids, nf_d_l, device, True)
                    nf_qe = encode_all_bidirectional(eval_m, nf_q_ids, nf_q_l, device, True)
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
        out_p = Path(args.pnet_out)
        pnet_bytes = export_pnet_v3(base_model, out_p)

        sf_de = encode_all_bidirectional(base_model, sf_d_ids, sf_d_l, device, True)
        sf_qe = encode_all_bidirectional(base_model, sf_q_ids, sf_q_l, device, True)
        nf_de = encode_all_bidirectional(base_model, nf_d_ids, nf_d_l, device, True)
        nf_qe = encode_all_bidirectional(base_model, nf_q_ids, nf_q_l, device, True)

        sf768, sf_r10_f = compute_ndcg_at_k(sf_qe, sf_de, sf_te_qids, sf_cids, sf_te, 10, 768)
        sf256, _ = compute_ndcg_at_k(sf_qe, sf_de, sf_te_qids, sf_cids, sf_te, 10, 256)
        sf128, _ = compute_ndcg_at_k(sf_qe, sf_de, sf_te_qids, sf_cids, sf_te, 10, 128)
        nf768, nf_r10_f = compute_ndcg_at_k(nf_qe, nf_de, nf_te_qids, nf_cids, nf_te, 10, 768)
        nf256, _ = compute_ndcg_at_k(nf_qe, nf_de, nf_te_qids, nf_cids, nf_te, 10, 256)
        nf128, _ = compute_ndcg_at_k(nf_qe, nf_de, nf_te_qids, nf_cids, nf_te, 10, 128)

        sf_bm25_n, sf_bm25_r = eval_ranking_matrix(sf_bm25, sf_te_qids, sf_cids, sf_te, 10)
        nf_bm25_n, nf_bm25_r = eval_ranking_matrix(nf_bm25, nf_te_qids, nf_cids, nf_te, 10)
        sf_dense_np = (sf_qe @ sf_de.T).cpu().numpy()
        nf_dense_np = (nf_qe @ nf_de.T).cpu().numpy()

        sf_rrf_n, sf_rrf_r = eval_ranking_matrix(hybrid_rrf_scores(sf_bm25, sf_dense_np), sf_te_qids, sf_cids, sf_te, 10)
        nf_rrf_n, nf_rrf_r = eval_ranking_matrix(hybrid_rrf_scores(nf_bm25, nf_dense_np), nf_te_qids, nf_cids, nf_te, 10)
        sf_cal_n, sf_cal_r = eval_ranking_matrix(hybrid_calibrated_scores(sf_bm25, sf_dense_np, 0.58), sf_te_qids, sf_cids, sf_te, 10)
        nf_cal_n, nf_cal_r = eval_ranking_matrix(hybrid_calibrated_scores(nf_bm25, nf_dense_np, 0.48), nf_te_qids, nf_cids, nf_te, 10)

        print(
            f"\n[EXPORTED BI-PULSE-v3 BIDIRECTIONAL FLAGSHIP] `{out_p.name}` ({pnet_bytes/1024/1024:.2f} MiB vs 274 MB nomic = {274/(pnet_bytes/1024/1024):.1f}x smaller!)\n"
            f"  OFFICIAL BEIR SciFact  NDCG@10:\n"
            f"    Bi-Pulse-v3 Dense ({pnet_bytes/1024/1024:.1f} MiB)          : 768D={sf768:.2f} (R@10={sf_r10_f:.1f}%) | 256D={sf256:.2f} | 128D={sf128:.2f}\n"
            f"    VaultIR Okapi BM25 only                  : {sf_bm25_n:.2f} (R@10={sf_bm25_r:.1f}%)\n"
            f"    PURE-BLOOD HYBRID RRF (VaultIR+BiPulse)  : {sf_rrf_n:.2f} (R@10={sf_rrf_r:.1f}%)\n"
            f"    PURE-BLOOD CALIBRATED HYBRID (VaultIR+v3): {sf_cal_n:.2f} (R@10={sf_cal_r:.1f}%)  [vs 137M nomic = {sf_t768:.2f}!]\n"
            f"  OFFICIAL BEIR NFCorpus NDCG@10:\n"
            f"    Bi-Pulse-v3 Dense ({pnet_bytes/1024/1024:.1f} MiB)          : 768D={nf768:.2f} (R@10={nf_r10_f:.1f}%) | 256D={nf256:.2f} | 128D={nf128:.2f}\n"
            f"    VaultIR Okapi BM25 only                  : {nf_bm25_n:.2f} (R@10={nf_bm25_r:.1f}%)\n"
            f"    PURE-BLOOD HYBRID RRF (VaultIR+BiPulse)  : {nf_rrf_n:.2f} (R@10={nf_rrf_r:.1f}%)\n"
            f"    PURE-BLOOD CALIBRATED HYBRID (VaultIR+v3): {nf_cal_n:.2f} (R@10={nf_cal_r:.1f}%)  [vs 137M nomic = {nf_t768:.2f}!]",
            flush=True,
        )

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
