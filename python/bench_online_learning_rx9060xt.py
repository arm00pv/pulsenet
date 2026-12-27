"""
Empirical Test-Time Online Learning Benchmark for PulseNet Tri-LDS (AMD RX 9060 XT)
===================================================================================
Measures TRUE ZERO-BACKPROP INFERENCE-TIME ONLINE LEARNING via Tri-LDS's fast-weight
Liquid-Delta state matrix `S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1}k_t) k_t^T`.

Protocol:
  1. Train a 1.58-bit `PulseNet Tri-LDS v3` (`d=128, L=2, H=4`) on random in-context
     associative key -> value streams, INCLUDING mid-stream fact updates/overwrites
     (e.g., `K1=V1 ... K1=V2 ... ?K1 -> V2`).
  2. Freeze ALL model weights (`model.eval()`, ZERO gradient updates, ZERO weight changes!).
  3. Feed brand-new, unseen key-value bindings at inference time and measure:
     - **Single-fact & multi-fact online recall accuracy** (`K = 1, 2, 4, 8, 12` facts in O(1) RAM!)
     - **Delta-Rule Live Overwrite accuracy** (when a fact changes mid-stream, does `S_t`
       actively erase the stale value and recall the NEW value with zero backprop?)
"""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F

from train_gpu_export_pnet import PulseNetTriLDSv3, detect_device

# Vocabulary:
#   [0 .. 31 ] : 32 distinct Entity Keys
#   [32 .. 63] : 32 distinct Values
#   64         : '=' binding operator
#   65         : '?' query operator
#   66         : ';' separator
VOCAB = 68
TOK_EQ = 64
TOK_Q = 65
TOK_SEP = 66


def sample_episode(num_facts: int, overwrite: bool, rng: torch.Generator) -> tuple[list[int], int]:
    keys = torch.randperm(32, generator=rng)[:num_facts].tolist()
    vals = (32 + torch.randint(0, 32, (num_facts,), generator=rng)).tolist()
    seq: list[int] = []
    for k, v in zip(keys, vals):
        seq.extend([k, TOK_EQ, v, TOK_SEP])
    target_idx = int(torch.randint(0, num_facts, (1,), generator=rng).item())
    target_k = keys[target_idx]
    target_v = vals[target_idx]
    if overwrite:
        # Actively overwrite the target key with a brand-new value later in the stream!
        new_v = 32 + ((target_v - 32 + int(torch.randint(1, 31, (1,), generator=rng).item())) % 32)
        seq.extend([target_k, TOK_EQ, new_v, TOK_SEP])
        target_v = new_v
    seq.extend([TOK_Q, target_k, TOK_EQ])
    return seq, target_v


def make_batch(batch_size: int, num_facts: int, overwrite: bool, rng: torch.Generator, device: torch.device):
    xs, ys = [], []
    for _ in range(batch_size):
        s, tv = sample_episode(num_facts, overwrite, rng)
        xs.append(s)
        ys.append(tv)
    return torch.tensor(xs, dtype=torch.long, device=device), torch.tensor(ys, dtype=torch.long, device=device)


def main() -> None:
    device = detect_device()
    rng = torch.Generator().manual_seed(1337)
    model = PulseNetTriLDSv3(vocab_size=VOCAB, d_model=128, n_layers=2, n_heads=4, d_ff=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[PulseNet Online-Learning Proof] Tri-LDS v3 params={n_params:,} | O(1) state=32 KB | 0 KV cache", flush=True)

    t0 = time.time()
    use_bf16 = device.type == "cuda"
    for step in range(1, 501):
        nf = int(torch.randint(1, 9, (1,), generator=rng).item())
        ow = (step % 2) == 0
        x, y = make_batch(64, nf, ow, rng, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(x)[:, -1, :]
            loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 100 == 0:
            acc = (logits.argmax(dim=-1) == y).float().mean().item() * 100.0
            print(f"  meta-step {step:3d}/500 | loss={loss.item():.4f} | batch_acc={acc:.1f}% | {time.time()-t0:.1f}s", flush=True)

    # FREEZE ALL WEIGHTS — test pure zero-backprop inference-time online learning!
    model.eval()
    eval_rng = torch.Generator().manual_seed(9999)
    print("\n=== FROZEN-WEIGHT TEST-TIME ONLINE LEARNING (0 gradient steps, 32 KB O(1) state!) ===", flush=True)
    with torch.no_grad():
        for nf in [1, 2, 4, 8, 12]:
            x, y = make_batch(256, nf, False, eval_rng, device)
            acc = (model(x)[:, -1, :].argmax(dim=-1) == y).float().mean().item() * 100.0
            x_ow, y_ow = make_batch(256, nf, True, eval_rng, device)
            acc_ow = (model(x_ow)[:, -1, :].argmax(dim=-1) == y_ow).float().mean().item() * 100.0
            print(f"  K={nf:2d} unseen facts | Online Recall = {acc:5.1f}% | Delta-Rule Live Overwrite = {acc_ow:5.1f}%", flush=True)


if __name__ == "__main__":
    main()
