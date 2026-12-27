"""
`Pulse-Embed-v1` Real-World Public BEIR Benchmark (`SciFact` + `NFCorpus`) — Official NDCG@10 Evaluation
=========================================================================================================
Trains a multi-domain 1.58-bit `Tri-LDS` 768-D Matryoshka (MRL) embedding model on **100% REAL public
BEIR retrieval corpora** (`SciFact` 5,183 scientific abstracts + `NFCorpus` 3,633 PubMed medical docs)
with **Asymmetric Task Prompts (`search_query: ` / `search_document: `)** distilled from
`nomic-embed-text` (137M Transformer, 274 MiB) — and evaluates **official BEIR NDCG@10** head-to-head
on completely unseen held-out test queries at `768-D`, `256-D`, and `128-D` MRL!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_gpu_export_pnet import PulseNetTriLDSv3, detect_device, export_pnet_v3
from train_pulse_code_bpe_rx9060xt import BloodTokBpe
from train_pulse_embed_rx9060xt import BtokLoader, encode_batch_embeddings, pad_encode


def load_beir_dataset(root: Path) -> tuple[dict[str, str], dict[str, str], dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    corpus: dict[str, str] = {}
    with (root / "corpus.jsonl").open(encoding="utf-8") as fp:
        for line in fp:
            rec = json.loads(line)
            cid = str(rec["_id"])
            title = str(rec.get("title", "")).strip()
            txt = str(rec.get("text", "")).strip()
            corpus[cid] = (f"{title}. {txt}" if title else txt)[:420]

    queries: dict[str, str] = {}
    with (root / "queries.jsonl").open(encoding="utf-8") as fp:
        for line in fp:
            rec = json.loads(line)
            queries[str(rec["_id"])] = str(rec["text"]).strip()[:240]

    def read_qrels(p: Path) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        if not p.exists():
            return out
        with p.open(encoding="utf-8") as fp:
            next(fp, None)  # skip header
            for line in fp:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                qid, cid, score = parts[0], parts[1], int(float(parts[2]))
                if score > 0 and qid in queries and cid in corpus:
                    out.setdefault(qid, {})[cid] = score
        return out

    return corpus, queries, read_qrels(root / "qrels" / "train.tsv"), read_qrels(root / "qrels" / "test.tsv")


def embed_ollama_all(url: str, model: str, texts: list[str], cache_path: Path, keep_alive_end: str | int = "5m") -> np.ndarray:
    if cache_path.exists():
        arr = np.load(cache_path)["embs"]
        if len(arr) == len(texts):
            print(f"[Teacher Cache] Loaded {cache_path.name} {arr.shape}", flush=True)
            return arr
    t0 = time.time()
    chunks: list[np.ndarray] = []
    bs = 64
    for i in range(0, len(texts), bs):
        last = i + bs >= len(texts)
        ka: str | int = keep_alive_end if last else "5m"
        payload = json.dumps({"model": model, "input": [t[:900] for t in texts[i : i + bs]], "keep_alive": ka}).encode("utf-8")
        req = urllib.request.Request(f"{url.rstrip('/')}/api/embed", data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        embs = np.asarray(data["embeddings"], dtype=np.float32)
        embs = embs / np.maximum(np.linalg.norm(embs, axis=-1, keepdims=True), 1e-8)
        chunks.append(embs)
    out = np.concatenate(chunks, axis=0)
    np.savez_compressed(cache_path, embs=out)
    print(f"[Teacher Embed] Computed {cache_path.name} {out.shape} in {time.time()-t0:.1f}s", flush=True)
    return out


def compute_ndcg_at_k(
    q_embs: torch.Tensor,
    d_embs: torch.Tensor,
    qids: list[str],
    cids: list[str],
    qrels: dict[str, dict[str, int]],
    k: int = 10,
    dim: int | None = None,
) -> tuple[float, float]:
    """Official BEIR NDCG@10 & Recall@10 over the FULL corpus."""
    Q = F.normalize(q_embs[:, :dim] if dim else q_embs, p=2, dim=-1, eps=1e-6)
    D = F.normalize(d_embs[:, :dim] if dim else d_embs, p=2, dim=-1, eps=1e-6)
    cid_to_idx = {c: i for i, c in enumerate(cids)}
    scores = Q @ D.T  # (Nq, Nc)
    topk_idx = torch.topk(scores, k=min(k, D.size(0)), dim=-1).indices.cpu().tolist()

    ndcgs, recalls = [], []
    for qi, qid in enumerate(qids):
        rel_map = qrels.get(qid, {})
        if not rel_map:
            continue
        dcg = 0.0
        hits = 0
        for rank, doc_i in enumerate(topk_idx[qi], start=1):
            rel = rel_map.get(cids[doc_i], 0)
            if rel > 0:
                dcg += (2.0**rel - 1.0) / math.log2(rank + 1.0)
                hits += 1
        ideal_rels = sorted(rel_map.values(), reverse=True)[:k]
        idcg = sum((2.0**r - 1.0) / math.log2(rank + 1.0) for rank, r in enumerate(ideal_rels, start=1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        recalls.append(hits / max(1, len(rel_map)))
    return 100.0 * (sum(ndcgs) / max(1, len(ndcgs))), 100.0 * (sum(recalls) / max(1, len(recalls)))


def build_bm25_scores(corpus_texts: list[str], query_texts: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Exact Okapi BM25 scoring matching native Blood `VaultIR/src/bm25.blood` (k1=1.5, b=0.75)."""
    tok_re = re.compile(r"[a-z0-9]+")
    N = len(corpus_texts)
    doc_tfs: list[Counter[str]] = []
    doc_lens = np.zeros(N, dtype=np.float32)
    df: Counter[str] = Counter()
    inv_idx: dict[str, list[tuple[int, int]]] = {}
    for i, txt in enumerate(corpus_texts):
        toks = tok_re.findall(txt.lower())
        doc_lens[i] = len(toks)
        tf = Counter(toks)
        doc_tfs.append(tf)
        for term, cnt in tf.items():
            df[term] += 1
            inv_idx.setdefault(term, []).append((i, cnt))
    avgdl = float(doc_lens.mean()) if N > 0 else 1.0
    scores = np.zeros((len(query_texts), N), dtype=np.float32)
    for qi, qtxt in enumerate(query_texts):
        for term in set(tok_re.findall(qtxt.lower())):
            postings = inv_idx.get(term)
            if not postings:
                continue
            idf = math.log((N - len(postings) + 0.5) / (len(postings) + 0.5) + 1.0)
            for di, cnt in postings:
                denom = cnt + k1 * (1.0 - b + b * (float(doc_lens[di]) / avgdl))
                scores[qi, di] += idf * (cnt * (k1 + 1.0)) / max(denom, 1e-6)
    return scores


def eval_ranking_matrix(
    scores: np.ndarray,
    qids: list[str],
    cids: list[str],
    qrels: dict[str, dict[str, int]],
    k: int = 10,
) -> tuple[float, float]:
    ndcgs, recalls = [], []
    for qi, qid in enumerate(qids):
        rel_map = qrels.get(qid, {})
        if not rel_map:
            continue
        top_idx = np.argpartition(-scores[qi], min(k, scores.shape[1] - 1))[:k]
        top_idx = top_idx[np.argsort(-scores[qi, top_idx])]
        dcg = 0.0
        hits = 0
        for rank, doc_i in enumerate(top_idx, start=1):
            rel = rel_map.get(cids[int(doc_i)], 0)
            if rel > 0:
                dcg += (2.0**rel - 1.0) / math.log2(rank + 1.0)
                hits += 1
        ideal_rels = sorted(rel_map.values(), reverse=True)[:k]
        idcg = sum((2.0**r - 1.0) / math.log2(rank + 1.0) for rank, r in enumerate(ideal_rels, start=1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
        recalls.append(hits / max(1, len(rel_map)))
    return 100.0 * (sum(ndcgs) / max(1, len(ndcgs))), 100.0 * (sum(recalls) / max(1, len(recalls)))


def hybrid_rrf_scores(bm25: np.ndarray, dense_sim: np.ndarray, top_pool: int = 100, rrf_k: int = 60, w_bm25: float = 1.0, w_dense: float = 1.0) -> np.ndarray:
    """Exact Reciprocal Rank Fusion matching native Blood `VaultIR/src/engine.blood`."""
    Nq, Nd = bm25.shape
    fused = np.zeros((Nq, Nd), dtype=np.float32)
    tp = min(top_pool, Nd)
    for qi in range(Nq):
        b_top = np.argpartition(-bm25[qi], tp - 1)[:tp]
        b_top = b_top[np.argsort(-bm25[qi, b_top])]
        for r, di in enumerate(b_top, start=1):
            if bm25[qi, di] > 0:
                fused[qi, di] += w_bm25 / (rrf_k + r)
        d_top = np.argpartition(-dense_sim[qi], tp - 1)[:tp]
        d_top = d_top[np.argsort(-dense_sim[qi, d_top])]
        for r, di in enumerate(d_top, start=1):
            fused[qi, di] += w_dense / (rrf_k + r)
    return fused


@torch.no_grad()
def encode_all_student(model: PulseNetTriLDSv3, ids: torch.Tensor, lens: torch.Tensor, device: torch.device, use_bf16: bool) -> torch.Tensor:
    model.eval()
    outs = []
    bs = 128
    for i in range(0, len(ids), bs):
        xb = ids[i : i + bs].to(device)
        lb = lens[i : i + bs].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            outs.append(encode_batch_embeddings(model, xb, lb).float())
    return torch.cat(outs, dim=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--beir-dir", default="datasets/beir")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--teacher", default="nomic-embed-text")
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--d-ff", type=int, default=1280)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--btok-out", default="pulse_embed_beir_4k.btok")
    ap.add_argument("--pnet-out", default="pulse_embed_v1_beir_768d.pnet")
    args = ap.parse_args()

    device = detect_device()
    beir_root = Path(args.beir_dir)
    lib_path = "/home/zixen15/pulsenet-blood/libpulsenet.so"

    # Load BOTH official public BEIR benchmarks: SciFact (science) + NFCorpus (biomedical)
    sf_corp, sf_q, sf_tr, sf_te = load_beir_dataset(beir_root / "scifact")
    nf_corp, nf_q, nf_tr, nf_te = load_beir_dataset(beir_root / "nfcorpus")
    print(
        f"[BEIR Loaded] SciFact: {len(sf_corp):,} docs, {len(sf_tr):,} train Q, {len(sf_te):,} test Q | "
        f"NFCorpus: {len(nf_corp):,} docs, {len(nf_tr):,} train Q, {len(nf_te):,} test Q",
        flush=True,
    )

    # Train 4,096-vocab BloodTok `.btok` subword tokenizer on real BEIR scientific + medical text!
    btok_p = Path(args.btok_out)
    if not btok_p.exists():
        sample_txt = "\n".join(list(sf_corp.values())[:2500] + list(nf_corp.values())[:2500])[:1_200_000]
        bpe = BloodTokBpe.train(sample_txt, vocab_size=args.vocab_size, name="pulse-embed-beir-4k")
        bpe.save_btok(btok_p, lib_path)
    btok = BtokLoader(btok_p)

    # Prepare asymmetric-prompted texts for teacher & student
    sf_cids = list(sf_corp.keys())
    sf_te_qids = list(sf_te.keys())
    nf_cids = list(nf_corp.keys())
    nf_te_qids = list(nf_te.keys())

    sf_d_txts = [f"search_document: {sf_corp[c]}" for c in sf_cids]
    sf_q_txts = [f"search_query: {sf_q[q]}" for q in sf_te_qids]
    nf_d_txts = [f"search_document: {nf_corp[c]}" for c in nf_cids]
    nf_q_txts = [f"search_query: {nf_q[q]}" for q in nf_te_qids]

    # Build positive training pairs from BOTH BEIR official train splits (ZERO test leakage!)
    train_pairs: list[tuple[str, str]] = []
    for qid, rels in sf_tr.items():
        qt = f"search_query: {sf_q[qid]}"
        for cid in rels:
            train_pairs.append((qt, f"search_document: {sf_corp[cid]}"))
    for qid, rels in nf_tr.items():
        qt = f"search_query: {nf_q[qid]}"
        for cid in list(rels.keys())[:4]:
            train_pairs.append((qt, f"search_document: {nf_corp[cid]}"))
    rng = random.Random(42)
    rng.shuffle(train_pairs)
    print(f"[BEIR Train Pairs] {len(train_pairs):,} real asymmetric (query, doc) pairs (strict zero test-query leakage!)", flush=True)

    # Compute/cache `nomic-embed-text` 768-D teacher vectors
    cache_dir = beir_root / "teacher_cache"
    cache_dir.mkdir(exist_ok=True)
    sf_d_t = torch.from_numpy(embed_ollama_all(args.ollama_url, args.teacher, sf_d_txts, cache_dir / "sf_docs.npz")).to(device)
    sf_q_t = torch.from_numpy(embed_ollama_all(args.ollama_url, args.teacher, sf_q_txts, cache_dir / "sf_testq.npz")).to(device)
    nf_d_t = torch.from_numpy(embed_ollama_all(args.ollama_url, args.teacher, nf_d_txts, cache_dir / "nf_docs.npz")).to(device)
    nf_q_t = torch.from_numpy(embed_ollama_all(args.ollama_url, args.teacher, nf_q_txts, cache_dir / "nf_testq.npz")).to(device)

    # Also embed unique training queries (docs are already in sf_d_t / nf_d_t!)
    tr_q_txts = [p[0] for p in train_pairs]
    tr_d_txts = [p[1] for p in train_pairs]
    tr_q_t = torch.from_numpy(embed_ollama_all(args.ollama_url, args.teacher, tr_q_txts, cache_dir / "tr_q.npz")).to(device)
    # Map training docs directly from cached corpus teacher vectors (0 extra Ollama calls!)
    doc_to_vec = {txt: sf_d_t[i] for i, txt in enumerate(sf_d_txts)}
    for i, txt in enumerate(nf_d_txts):
        doc_to_vec[txt] = nf_d_t[i]
    tr_d_t = torch.stack([doc_to_vec[t] for t in tr_d_txts], dim=0)
    # Unload teacher cleanly
    embed_ollama_all(args.ollama_url, args.teacher, ["unload"], cache_dir / "_unload.npz", keep_alive_end=0)

    # Official BEIR Teacher Baseline (137M Transformer, 274 MiB)!
    sf_t768, sf_tr10 = compute_ndcg_at_k(sf_q_t, sf_d_t, sf_te_qids, sf_cids, sf_te, k=10, dim=768)
    sf_t256, _ = compute_ndcg_at_k(sf_q_t, sf_d_t, sf_te_qids, sf_cids, sf_te, k=10, dim=256)
    nf_t768, nf_tr10 = compute_ndcg_at_k(nf_q_t, nf_d_t, nf_te_qids, nf_cids, nf_te, k=10, dim=768)
    nf_t256, _ = compute_ndcg_at_k(nf_q_t, nf_d_t, nf_te_qids, nf_cids, nf_te, k=10, dim=256)
    print(
        f"\n[OFFICIAL BEIR TEACHER `nomic-embed-text` (137M, 274 MiB)]\n"
        f"  SciFact  (5,183 docs, 300 test Q): NDCG@10 = {sf_t768:.2f} (768D) | {sf_t256:.2f} (256D) | R@10 = {sf_tr10:.1f}%\n"
        f"  NFCorpus (3,633 docs, 323 test Q): NDCG@10 = {nf_t768:.2f} (768D) | {nf_t256:.2f} (256D) | R@10 = {nf_tr10:.1f}%\n",
        flush=True,
    )

    # Pre-tokenize all texts with 4k BloodTok `.btok`
    tr_q_ids, tr_q_l = pad_encode(btok, tr_q_txts, args.max_len)
    tr_d_ids, tr_d_l = pad_encode(btok, tr_d_txts, args.max_len)
    sf_d_ids, sf_d_l = pad_encode(btok, sf_d_txts, args.max_len)
    sf_q_ids, sf_q_l = pad_encode(btok, sf_q_txts, args.max_len)
    nf_d_ids, nf_d_l = pad_encode(btok, nf_d_txts, args.max_len)
    nf_q_ids, nf_q_l = pad_encode(btok, nf_q_txts, args.max_len)
    all_doc_ids = torch.cat([sf_d_ids, nf_d_ids], dim=0)
    all_doc_l = torch.cat([sf_d_l, nf_d_l], dim=0)
    all_doc_t = torch.cat([sf_d_t, nf_d_t], dim=0)

    tr_q_ids, tr_q_l = tr_q_ids.to(device), tr_q_l.to(device)
    tr_d_ids, tr_d_l = tr_d_ids.to(device), tr_d_l.to(device)

    # Pre-mine top-8 teacher hard-negative corpus indices for every training query (0.5s on GPU!)
    t_hn = time.time()
    all_doc_txts = sf_d_txts + nf_d_txts
    doc_txt_to_global = {txt: i for i, txt in enumerate(all_doc_txts)}
    tr_pos_global = torch.tensor([doc_txt_to_global[t] for t in tr_d_txts], dtype=torch.long, device=device)
    hard_negs = torch.zeros((len(train_pairs), 8), dtype=torch.long)
    with torch.no_grad():
        for i in range(0, len(train_pairs), 512):
            sims = tr_q_t[i : i + 512] @ all_doc_t.T  # (B, 8816)
            # Mask out exact positive doc
            rows = torch.arange(sims.size(0), device=device)
            sims[rows, tr_pos_global[i : i + 512]] = -1e9
            # Take ranks 2..10 (strong hard negatives while avoiding unlabeled false negatives at rank 1!)
            top10 = torch.topk(sims, k=10, dim=-1).indices[:, 2:10].cpu()
            hard_negs[i : i + 512] = top10
    print(f"[Hard-Negative Mining] Mined top-8 teacher hard negatives for {len(train_pairs):,} train queries in {time.time()-t_hn:.2f}s!", flush=True)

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
        f"[Pulse-Embed-v1-768D] params={n_params:,} | vocab={btok.vocab_size} | d=768 L={args.layers} H={args.heads} "
        f"d_ff={args.d_ff} | O(1) state={state_kb:.1f} KB | 0 KV cache",
        flush=True,
    )

    use_bf16 = device.type == "cuda"
    log_temp = nn.Parameter(torch.tensor(math.log(16.0), device=device))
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
        # Anti-Collapse Pairwise Similarity-Matrix KL + Teacher-Mined Hard Negatives + MRL InfoNCE!
        bi = torch.randint(0, len(train_pairs), (args.batch_size,), device=device)
        # Sample 1 hard-negative doc per query from pre-mined top-8 teacher confounders
        hn_pick = torch.randint(0, 8, (args.batch_size,))
        hn_idx = hard_negs[bi.cpu(), hn_pick]
        hn_ids = all_doc_ids[hn_idx].to(device)
        hn_l = all_doc_l[hn_idx].to(device)
        hn_t = all_doc_t[hn_idx]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            qe = encode_batch_embeddings(model, tr_q_ids[bi], tr_q_l[bi])
            de = encode_batch_embeddings(model, tr_d_ids[bi], tr_d_l[bi])
            he = encode_batch_embeddings(model, hn_ids, hn_l)
            scale = log_temp.exp().clamp(5.0, 40.0)

            # Combine positives + hard negatives -> (B, 2B) asymmetric contrastive pool!
            cand_s = torch.cat([de, he], dim=0)  # (2B, D)
            cand_t = torch.cat([tr_d_t[bi], hn_t], dim=0)
            labels = torch.arange(qe.size(0), device=device)

            def asym_nce(q_v: torch.Tensor, c_v: torch.Tensor, dim: int | None = None) -> torch.Tensor:
                qv = F.normalize(q_v[:, :dim] if dim else q_v, p=2, dim=-1, eps=1e-6)
                cv = F.normalize(c_v[:, :dim] if dim else c_v, p=2, dim=-1, eps=1e-6)
                return F.cross_entropy((qv @ cv.T) * scale, labels)

            loss_nce = asym_nce(qe, cand_s) + 0.5 * asym_nce(qe, cand_s, 256) + 0.35 * asym_nce(qe, cand_s, 128) + 0.5 * infonce(qe, de, scale)

            # Pairwise Teacher Similarity-Matrix KL Distillation over full (B x 2B) pos + hard-neg pool!
            t_sim = (tr_q_t[bi].float() @ cand_t.float().T) * 20.0
            s_sim = (qe.float() @ cand_s.float().T) * scale
            loss_kl = F.kl_div(F.log_softmax(s_sim, dim=-1), F.softmax(t_sim, dim=-1), reduction="batchmean")

            # Also keep 256D MRL pairwise teacher ranking aligned!
            t_sim256 = (F.normalize(tr_q_t[bi, :256].float(), p=2, dim=-1) @ F.normalize(cand_t[:, :256].float(), p=2, dim=-1).T) * 20.0
            s_sim256 = (F.normalize(qe[:, :256].float(), p=2, dim=-1) @ F.normalize(cand_s[:, :256].float(), p=2, dim=-1).T) * scale
            loss_kl256 = F.kl_div(F.log_softmax(s_sim256, dim=-1), F.softmax(t_sim256, dim=-1), reduction="batchmean")

            loss = loss_nce + 1.5 * loss_kl + 0.75 * loss_kl256

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in (1, args.steps // 3, (2 * args.steps) // 3, args.steps):
            sf_de = encode_all_student(model, sf_d_ids, sf_d_l, device, use_bf16)
            sf_qe = encode_all_student(model, sf_q_ids, sf_q_l, device, use_bf16)
            nf_de = encode_all_student(model, nf_d_ids, nf_d_l, device, use_bf16)
            nf_qe = encode_all_student(model, nf_q_ids, nf_q_l, device, use_bf16)
            sf768, sf_r10 = compute_ndcg_at_k(sf_qe, sf_de, sf_te_qids, sf_cids, sf_te, 10, 768)
            sf256, _ = compute_ndcg_at_k(sf_qe, sf_de, sf_te_qids, sf_cids, sf_te, 10, 256)
            nf768, nf_r10 = compute_ndcg_at_k(nf_qe, nf_de, nf_te_qids, nf_cids, nf_te, 10, 768)
            nf256, _ = compute_ndcg_at_k(nf_qe, nf_de, nf_te_qids, nf_cids, nf_te, 10, 256)
            cos_sf = float((sf_qe * sf_q_t).sum(dim=-1).mean().item())
            model.train()
            print(
                f"  step {step:3d}/{args.steps} | loss={loss.item():.3f} | cos_align={cos_sf:.3f} | "
                f"SciFact NDCG@10={sf768:.2f} (256D={sf256:.2f}, R@10={sf_r10:.1f}%) | "
                f"NFCorpus NDCG@10={nf768:.2f} (256D={nf256:.2f}) | {time.time()-t0:.1f}s",
                flush=True,
            )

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

    # Evaluate Pure-Blood Stack: `VaultIR Okapi BM25` + `Pulse-Embed-v1.1` Hybrid RRF on OFFICIAL BEIR!
    sf_bm25 = build_bm25_scores([sf_corp[c] for c in sf_cids], [sf_q[q] for q in sf_te_qids])
    nf_bm25 = build_bm25_scores([nf_corp[c] for c in nf_cids], [nf_q[q] for q in nf_te_qids])
    sf_bm25_n, sf_bm25_r = eval_ranking_matrix(sf_bm25, sf_te_qids, sf_cids, sf_te, 10)
    nf_bm25_n, nf_bm25_r = eval_ranking_matrix(nf_bm25, nf_te_qids, nf_cids, nf_te, 10)
    sf_dense_np = (sf_qe @ sf_de.T).cpu().numpy()
    nf_dense_np = (nf_qe @ nf_de.T).cpu().numpy()
    sf_hyb_n, sf_hyb_r = eval_ranking_matrix(hybrid_rrf_scores(sf_bm25, sf_dense_np), sf_te_qids, sf_cids, sf_te, 10)
    nf_hyb_n, nf_hyb_r = eval_ranking_matrix(hybrid_rrf_scores(nf_bm25, nf_dense_np), nf_te_qids, nf_cids, nf_te, 10)
    print(
        f"\n[EXPORTED BEIR v1.1 FLAGSHIP] `{out_p.name}` ({pnet_bytes/1024/1024:.2f} MiB vs 274 MB teacher = {274/(pnet_bytes/1024/1024):.1f}x smaller!)\n"
        f"  OFFICIAL BEIR SciFact  NDCG@10:\n"
        f"    Pulse-Embed-v1.1 Dense (18 MiB)        : 768D={sf768:.2f} (R@10={sf_r10_f:.1f}%) | 256D={sf256:.2f} | 128D={sf128:.2f}\n"
        f"    VaultIR Okapi BM25 only                : {sf_bm25_n:.2f} (R@10={sf_bm25_r:.1f}%)\n"
        f"    PURE-BLOOD HYBRID (VaultIR+Pulse-Embed): {sf_hyb_n:.2f} (R@10={sf_hyb_r:.1f}%)  [vs 137M nomic-embed-text = {sf_t768:.2f}!]\n"
        f"  OFFICIAL BEIR NFCorpus NDCG@10:\n"
        f"    Pulse-Embed-v1.1 Dense (18 MiB)        : 768D={nf768:.2f} (R@10={nf_r10_f:.1f}%) | 256D={nf256:.2f} | 128D={nf128:.2f}\n"
        f"    VaultIR Okapi BM25 only                : {nf_bm25_n:.2f} (R@10={nf_bm25_r:.1f}%)\n"
        f"    PURE-BLOOD HYBRID (VaultIR+Pulse-Embed): {nf_hyb_n:.2f} (R@10={nf_hyb_r:.1f}%)  [vs 137M nomic-embed-text = {nf_t768:.2f}!]",
        flush=True,
    )


if __name__ == "__main__":
    main()
