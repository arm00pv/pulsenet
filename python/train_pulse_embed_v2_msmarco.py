"""
Pulse-Embed-v2 Multi-Domain Open-BEIR Flagship Trainer & Official NDCG@10 Evaluator.

Scales `Pulse-Embed` from 10k pairs -> ~70,000+ real multi-domain asymmetric `(search_query:, search_document:)` pairs:
  - BEIR NFCorpus (graded biomedical PubMed pairs — up to 24 docs/query, prioritizing grade-2 exact matches!)
  - BEIR SciFact  (all scientific claim-verification train pairs, upsampled 4x)
  - BEIR FiQA     (all 14,166 real financial Q&A train pairs — zero FiQA test leakage!)
  - BEIR Quora    (all 7,626 real duplicate-question dev pairs — zero Quora test leakage!)

Upgrades over v1.1:
  - 8,192-vocab BloodTok `.btok v1` subword tokenizer (2x larger vocab -> sharper biomedical/scientific/financial terms)
  - `max_len=96` context window + `d=768, L=2, H=12, d_ff=1536` (~25.8M params, ~22 MiB `.pnet v3`, 0 KV cache)
  - Anti-Collapse Pairwise Similarity-Matrix KL + Top-8 Teacher Hard Negatives + Multi-Scale MRL (`768/256/128-D`)
  - Official Public BEIR `NDCG@10` evaluation (SciFact + NFCorpus: Dense vs VaultIR BM25 vs Pure-Blood Hybrid RRF vs 137M `nomic-embed-text`)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_gpu_export_pnet import PulseNetTriLDSv3, export_pnet_v3
from train_pulse_code_bpe_rx9060xt import BloodTokBpe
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


def read_qrels_tsv(qrels_path: Path, queries: Dict[str, str], corpus: Dict[str, str]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = {}
    if not qrels_path.exists():
        return out
    with qrels_path.open(encoding="utf-8") as fp:
        next(fp, None)
        for line in fp:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            qid, cid, score = parts[0], parts[1], int(float(parts[2]))
            if score > 0 and qid in queries and cid in corpus:
                out.setdefault(qid, {})[cid] = score
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="/home/zixen15/pulsenet-blood/datasets/beir")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--teacher", default="nomic-embed-text")
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--d-ff", type=int, default=1536)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--lr", type=float, default=1.8e-3)
    ap.add_argument("--pnet-out", default="/home/zixen15/pulsenet-blood/pulse_embed_v2_beir_768d.pnet")
    ap.add_argument("--btok-out", default="/home/zixen15/pulsenet-blood/pulse_embed_v2_8k.btok")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Pulse-Embed-v2 GPU] Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}", flush=True)

    root = Path(args.data_dir)
    cache_v1 = root / "teacher_cache"
    cache_v2 = root / "teacher_cache_v2"
    cache_v2.mkdir(parents=True, exist_ok=True)
    lib_path = os.environ.get("PULSENET_LIB_PATH", "/home/zixen15/pulsenet-blood/libpulsenet.so")

    # 1. Load ALL 4 Open BEIR Datasets (STRICT ZERO test-query leakage!)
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

    # Prioritize grade-2 exact biomedical matches in NFCorpus + up to 16 docs/query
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

    print(
        f"[BEIR Open Datasets] SciFact={len(sf_pairs):,} | NFCorpus={len(nf_pairs):,} | "
        f"FiQA={len(fq_pairs):,} | Quora={len(qr_pairs):,} (ZERO test leakage!)",
        flush=True,
    )

    # Upsample SciFact 6x so scientific claim verification is richly represented alongside NFCorpus/FiQA/Quora!
    all_pairs = (sf_pairs * 6) + nf_pairs + fq_pairs + qr_pairs
    rng = random.Random(42)
    rng.shuffle(all_pairs)
    print(f"[Pulse-Embed-v2 Train Pool] {len(all_pairs):,} multi-domain asymmetric pairs", flush=True)

    # 2. Train or load 8,192-vocab BloodTok `.btok v1`
    btok_p = Path(args.btok_out)
    if not btok_p.exists():
        print(f"[BloodTok] Training {args.vocab_size}-vocab multi-domain BPE tokenizer...", flush=True)
        tok_corpus = (
            list(sf_corp.values())[:2500]
            + list(nf_corp.values())[:2500]
            + [d for _, d in fq_pairs[:3000]]
            + [d for _, d in qr_pairs[:3000]]
        )
        sample_txt = "\n".join(tok_corpus)[:1_600_000]
        bpe = BloodTokBpe.train(sample_txt, vocab_size=args.vocab_size, name="pulse-embed-v2-8k")
        bpe.save_btok(btok_p, lib_path)
        print(f"[BloodTok] Saved {args.vocab_size}-vocab `{btok_p.name}` ({btok_p.stat().st_size:,} B)", flush=True)
    btok = BtokLoader(btok_p)
    print(f"[BloodTok] Active vocab={btok.vocab_size}", flush=True)

    # 3. Reuse SciFact & NFCorpus cached teacher vectors + compute unique FiQA/Quora/NF train vectors once!
    sf_cids = list(sf_corp.keys())
    sf_te_qids = list(sf_te.keys())
    nf_cids = list(nf_corp.keys())
    nf_te_qids = list(nf_te.keys())

    sf_d_txts = [f"search_document: {sf_corp[c]}" for c in sf_cids]
    sf_q_txts = [f"search_query: {sf_q[q]}" for q in sf_te_qids]
    nf_d_txts = [f"search_document: {nf_corp[c]}" for c in nf_cids]
    nf_q_txts = [f"search_query: {nf_q[q]}" for q in nf_te_qids]

    sf_d_t = torch.from_numpy(embed_ollama_all(args.ollama_url, args.teacher, sf_d_txts, cache_v1 / "sf_docs.npz", keep_alive_end="10m")).to(device)
    sf_q_t = torch.from_numpy(embed_ollama_all(args.ollama_url, args.teacher, sf_q_txts, cache_v1 / "sf_testq.npz", keep_alive_end="10m")).to(device)
    nf_d_t = torch.from_numpy(embed_ollama_all(args.ollama_url, args.teacher, nf_d_txts, cache_v1 / "nf_docs.npz", keep_alive_end="10m")).to(device)
    nf_q_t = torch.from_numpy(embed_ollama_all(args.ollama_url, args.teacher, nf_q_txts, cache_v1 / "nf_testq.npz", keep_alive_end="10m")).to(device)

    # Deduplicate all unique training queries & docs so Ollama never embeds duplicates!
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

    extra_docs = uniq_d_list[n_pre_docs:]
    print(f"[Teacher Embed] Unique train queries={len(uniq_q_list):,} | New docs={len(extra_docs):,} (reusing {n_pre_docs:,} SciFact/NF docs!)", flush=True)

    q_t_np = embed_ollama_all(args.ollama_url, args.teacher, uniq_q_list, cache_v2 / "beir4_uniq_q.npz", keep_alive_end="10m")
    extra_d_t_np = embed_ollama_all(args.ollama_url, args.teacher, extra_docs, cache_v2 / "beir4_extra_d.npz", keep_alive_end=0)
    embed_ollama_all(args.ollama_url, args.teacher, ["unload"], cache_v2 / "_unload.npz", keep_alive_end=0)

    txt_to_pre = {t: sf_d_t[i].cpu().numpy() for i, t in enumerate(sf_d_txts)}
    for i, t in enumerate(nf_d_txts):
        if t not in txt_to_pre:
            txt_to_pre[t] = nf_d_t[i].cpu().numpy()
    pre_dedup_np = np.stack([txt_to_pre[t] for t in uniq_d_list[:n_pre_docs]], axis=0)
    all_d_t = torch.from_numpy(np.concatenate([pre_dedup_np, extra_d_t_np], axis=0)).half()
    all_q_t = torch.from_numpy(q_t_np).half()

    sf_t768, sf_tr10 = compute_ndcg_at_k(sf_q_t, sf_d_t, sf_te_qids, sf_cids, sf_te, 10, 768)
    nf_t768, nf_tr10 = compute_ndcg_at_k(nf_q_t, nf_d_t, nf_te_qids, nf_cids, nf_te, 10, 768)
    print(
        f"\n[OFFICIAL BEIR TEACHER `nomic-embed-text` (137M, 274 MiB)]\n"
        f"  SciFact  : NDCG@10 = {sf_t768:.2f} (R@10 = {sf_tr10:.1f}%)\n"
        f"  NFCorpus : NDCG@10 = {nf_t768:.2f} (R@10 = {nf_tr10:.1f}%)\n",
        flush=True,
    )

    # 4. Pre-tokenize all unique texts with 8k BloodTok `.btok`
    t_tok = time.time()
    uniq_q_ids, uniq_q_l = pad_encode(btok, uniq_q_list, args.max_len)
    uniq_d_ids, uniq_d_l = pad_encode(btok, uniq_d_list, args.max_len)
    sf_d_ids, sf_d_l = pad_encode(btok, sf_d_txts, args.max_len)
    sf_q_ids, sf_q_l = pad_encode(btok, sf_q_txts, args.max_len)
    nf_d_ids, nf_d_l = pad_encode(btok, nf_d_txts, args.max_len)
    nf_q_ids, nf_q_l = pad_encode(btok, nf_q_txts, args.max_len)
    print(f"[BloodTok Encode] Tokenized {len(uniq_q_list)+len(uniq_d_list):,} unique texts (max_len={args.max_len}) in {time.time()-t_tok:.1f}s!", flush=True)

    # 5. Pre-mine Top-8 Teacher Hard Negatives for every unique query across all unique docs on GPU!
    t_hn = time.time()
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
            top10 = torch.topk(sims, k=10, dim=-1).indices[:, 2:10].cpu()
            hard_negs[i : i + 512] = top10
    del d_gpu
    torch.cuda.empty_cache()
    print(f"[Hard-Negative Mining] Mined top-8 teacher hard negatives for {len(uniq_q_list):,} queries across {len(uniq_d_list):,} docs in {time.time()-t_hn:.2f}s!", flush=True)

    # 6. Build & Train Pulse-Embed-v2 (1.58-bit Tri-LDS v3, 0 KV cache!)
    model = PulseNetTriLDSv3(
        vocab_size=btok.vocab_size,
        d_model=768,
        n_layers=args.layers,
        n_heads=args.heads,
        d_ff=args.d_ff,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    state_kb = (args.layers * args.heads * (768 // args.heads) ** 2 * 4) / 1024.0
    print(
        f"[Pulse-Embed-v2-768D] params={n_params:,} | vocab={btok.vocab_size} | d=768 L={args.layers} H={args.heads} "
        f"d_ff={args.d_ff} | O(1) state={state_kb:.1f} KB | 0 KV cache",
        flush=True,
    )

    use_bf16 = device.type == "cuda"
    log_temp = nn.Parameter(torch.tensor(math.log(18.0), device=device))
    opt = torch.optim.AdamW(list(model.parameters()) + [log_temp], lr=args.lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1.0e-4)

    def infonce(a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor, dim: int | None = None) -> torch.Tensor:
        qa = F.normalize(a[:, :dim] if dim else a, p=2, dim=-1, eps=1e-6)
        db = F.normalize(b[:, :dim] if dim else b, p=2, dim=-1, eps=1e-6)
        logits = (qa @ db.T) * scale
        labels = torch.arange(logits.size(0), device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

    pair_q_t = torch.from_numpy(pair_q_idx)
    pair_d_t = torch.from_numpy(pair_d_idx)
    n_pairs = len(all_pairs)

    t0 = time.time()
    model.train()
    eval_steps = {1, args.steps // 4, args.steps // 2, (3 * args.steps) // 4, args.steps}
    for step in range(1, args.steps + 1):
        bi = torch.randint(0, n_pairs, (args.batch_size,))
        qi = pair_q_t[bi]
        di = pair_d_t[bi]
        hn_pick = torch.randint(0, 8, (args.batch_size,))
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

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            qe = encode_batch_embeddings(model, q_ids, q_l)
            de = encode_batch_embeddings(model, d_ids, d_l)
            he = encode_batch_embeddings(model, h_ids, h_l)
            scale = log_temp.exp().clamp(6.0, 45.0)

            cand_s = torch.cat([de, he], dim=0)
            cand_t = torch.cat([dt_v, ht_v], dim=0)
            labels = torch.arange(qe.size(0), device=device)

            def asym_nce(q_v: torch.Tensor, c_v: torch.Tensor, dim: int | None = None) -> torch.Tensor:
                qv = F.normalize(q_v[:, :dim] if dim else q_v, p=2, dim=-1, eps=1e-6)
                cv = F.normalize(c_v[:, :dim] if dim else c_v, p=2, dim=-1, eps=1e-6)
                return F.cross_entropy((qv @ cv.T) * scale, labels)

            loss_nce = (
                asym_nce(qe, cand_s)
                + 0.5 * asym_nce(qe, cand_s, 256)
                + 0.35 * asym_nce(qe, cand_s, 128)
                + 0.5 * infonce(qe, de, scale)
            )
            t_sim = (qt_v @ cand_t.T) * 20.0
            s_sim = (qe.float() @ cand_s.float().T) * scale
            loss_kl = F.kl_div(F.log_softmax(s_sim, dim=-1), F.softmax(t_sim, dim=-1), reduction="batchmean")

            t_sim256 = (F.normalize(qt_v[:, :256], p=2, dim=-1) @ F.normalize(cand_t[:, :256], p=2, dim=-1).T) * 20.0
            s_sim256 = (F.normalize(qe[:, :256].float(), p=2, dim=-1) @ F.normalize(cand_s[:, :256].float(), p=2, dim=-1).T) * scale
            loss_kl256 = F.kl_div(F.log_softmax(s_sim256, dim=-1), F.softmax(t_sim256, dim=-1), reduction="batchmean")

            loss = loss_nce + 1.5 * loss_kl + 0.75 * loss_kl256

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in eval_steps:
            sf_de = encode_all_student(model, sf_d_ids, sf_d_l, device, use_bf16)
            sf_qe = encode_all_student(model, sf_q_ids, sf_q_l, device, use_bf16)
            nf_de = encode_all_student(model, nf_d_ids, nf_d_l, device, use_bf16)
            nf_qe = encode_all_student(model, nf_q_ids, nf_q_l, device, use_bf16)
            sf768, sf_r10 = compute_ndcg_at_k(sf_qe, sf_de, sf_te_qids, sf_cids, sf_te, 10, 768)
            sf256, _ = compute_ndcg_at_k(sf_qe, sf_de, sf_te_qids, sf_cids, sf_te, 10, 256)
            nf768, nf_r10 = compute_ndcg_at_k(nf_qe, nf_de, nf_te_qids, nf_cids, nf_te, 10, 768)
            nf256, _ = compute_ndcg_at_k(nf_qe, nf_de, nf_te_qids, nf_cids, nf_te, 10, 256)
            model.train()
            print(
                f"  step {step:4d}/{args.steps} | loss={loss.item():.3f} | "
                f"SciFact NDCG@10={sf768:.2f} (256D={sf256:.2f}, R@10={sf_r10:.1f}%) | "
                f"NFCorpus NDCG@10={nf768:.2f} (256D={nf256:.2f}, R@10={nf_r10:.1f}%) | {time.time()-t0:.1f}s",
                flush=True,
            )

    # 7. Export BLAKE3 `.pnet v3` + Official BEIR Dense vs BM25 vs Pure-Blood Hybrid RRF Report!
    out_p = Path(args.pnet_out)
    pnet_bytes = export_pnet_v3(model, out_p)

    sf_de = encode_all_student(model, sf_d_ids, sf_d_l, device, use_bf16)
    sf_qe = encode_all_student(model, sf_q_ids, sf_q_l, device, use_bf16)
    nf_de = encode_all_student(model, nf_d_ids, nf_d_l, device, use_bf16)
    nf_qe = encode_all_student(model, nf_q_ids, nf_q_l, device, use_bf16)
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

    print(
        f"\n[EXPORTED PULSE-EMBED-v2 MULTI-DOMAIN FLAGSHIP] `{out_p.name}` ({pnet_bytes/1024/1024:.2f} MiB vs 274 MB teacher = {274/(pnet_bytes/1024/1024):.1f}x smaller!)\n"
        f"  OFFICIAL BEIR SciFact  NDCG@10:\n"
        f"    Pulse-Embed-v2 Dense ({pnet_bytes/1024/1024:.1f} MiB)     : 768D={sf768:.2f} (R@10={sf_r10_f:.1f}%) | 256D={sf256:.2f} | 128D={sf128:.2f}\n"
        f"    VaultIR Okapi BM25 only               : {sf_bm25_n:.2f} (R@10={sf_bm25_r:.1f}%)\n"
        f"    PURE-BLOOD HYBRID (VaultIR+Pulse-v2)  : {sf_hyb_n:.2f} (R@10={sf_hyb_r:.1f}%)  [vs 137M nomic-embed-text = {sf_t768:.2f}!]\n"
        f"  OFFICIAL BEIR NFCorpus NDCG@10:\n"
        f"    Pulse-Embed-v2 Dense ({pnet_bytes/1024/1024:.1f} MiB)     : 768D={nf768:.2f} (R@10={nf_r10_f:.1f}%) | 256D={nf256:.2f} | 128D={nf128:.2f}\n"
        f"    VaultIR Okapi BM25 only               : {nf_bm25_n:.2f} (R@10={nf_bm25_r:.1f}%)\n"
        f"    PURE-BLOOD HYBRID (VaultIR+Pulse-v2)  : {nf_hyb_n:.2f} (R@10={nf_hyb_r:.1f}%)  [vs 137M nomic-embed-text = {nf_t768:.2f}!]",
        flush=True,
    )


if __name__ == "__main__":
    main()
