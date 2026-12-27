"""
PulseNet v0.3.0 (`Tri-LDS v3`) GPU Trainer & `.pnet` v3 Binary Exporter
=======================================================================
Auto-detects AMD RX 9060 XT (ROCm 10 / DirectML), NVIDIA CUDA, Apple MPS, or CPU.
Trains the complete **Multi-Head 1.58-bit Ternary Liquid-Delta + 1.58-bit SwiGLU FFN (`Tri-LDS v3`)**
architecture with BitNet b1.58 Straight-Through Estimator (STE) + AdamW + cosine LR schedule,
and exports a BLAKE3-256 authenticated `.pnet v3` checkpoint runnable natively on Windows, Linux,
macOS, and ARM64 Raspberry Pi 4!
"""

from __future__ import annotations

import argparse
import math
import struct
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def detect_device() -> torch.device:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"[PulseNet GPU] Using CUDA/ROCm device: {name}", flush=True)
        return torch.device("cuda")
    try:
        import torch_directml  # type: ignore

        print("[PulseNet GPU] Using AMD/Windows DirectML device", flush=True)
        return torch_directml.device()
    except ImportError:
        pass
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("[PulseNet GPU] Using Apple MPS device", flush=True)
        return torch.device("mps")
    print("[PulseNet GPU] Using CPU", flush=True)
    return torch.device("cpu")


def rmsnorm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class BitLinearSTE(nn.Module):
    """BitNet b1.58 AbsMean ternary projection with Straight-Through Estimator."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.uniform_(self.weight, -0.5 / math.sqrt(in_features), 0.5 / math.sqrt(in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight
        gamma = w.abs().mean().clamp(min=1e-6)
        w_q = (w / gamma).round().clamp(-1.0, 1.0) * gamma
        w_ste = w + (w_q - w).detach()
        return F.linear(x, w_ste)


class TriLDSv3Block(nn.Module):
    """Multi-Head 1.58-bit Liquid-Delta State-Space Mixer + 1.58-bit SwiGLU Feed-Forward Block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_ff = d_ff

        self.w_k = BitLinearSTE(d_model, d_model)
        self.w_v = BitLinearSTE(d_model, d_model)
        self.w_q = BitLinearSTE(d_model, d_model)
        self.w_alpha = BitLinearSTE(d_model, d_model)
        self.w_beta = BitLinearSTE(d_model, d_model)
        self.w_out = BitLinearSTE(d_model, d_model)

        if d_ff > 0:
            self.w_gate = BitLinearSTE(d_model, d_ff)
            self.w_up = BitLinearSTE(d_model, d_ff)
            self.w_down = BitLinearSTE(d_ff, d_model)

        biases = [1.8 - 0.45 * h for h in range(n_heads)]
        self.register_buffer("head_alpha_bias", torch.tensor(biases, dtype=torch.float32).view(1, n_heads, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, HD = self.n_heads, self.head_dim
        xn = rmsnorm(x)
        k = rmsnorm(self.w_k(xn)).view(B, T, H, HD)
        v = self.w_v(xn).view(B, T, H, HD)
        q = rmsnorm(self.w_q(xn)).view(B, T, H, HD)
        alpha = 0.2 + 0.78 * torch.sigmoid(self.w_alpha(xn).view(B, T, H, HD) + self.head_alpha_bias.unsqueeze(1))
        beta = 0.04 + 0.46 * torch.sigmoid(self.w_beta(xn).view(B, T, H, HD))

        S = torch.zeros(B, H, HD, HD, device=x.device, dtype=x.dtype)
        inv_norm = 1.0 / (HD + 1.0)
        outs = []
        for t in range(T):
            kt = k[:, t]
            vt = v[:, t]
            qt = q[:, t]
            at = alpha[:, t].unsqueeze(-1)
            bt = beta[:, t].unsqueeze(-1)
            pred = torch.einsum("bhrc,bhc->bhr", S, kt)
            err = vt - pred
            S = (at * S + bt * torch.einsum("bhr,bhc->bhrc", err, kt) * inv_norm).clamp(-8.0, 8.0)
            yt = F.silu(torch.einsum("bhrc,bhc->bhr", S, qt)).reshape(B, D)
            outs.append(yt)
        h = x + self.w_out(torch.stack(outs, dim=1))
        if self.d_ff > 0:
            fn_in = rmsnorm(h)
            h = h + self.w_down(F.silu(self.w_gate(fn_in)) * self.w_up(fn_in))
        return h


class PulseNetTriLDSv3(nn.Module):
    def __init__(
        self, vocab_size: int = 128, d_model: int = 256, n_layers: int = 4, n_heads: int = 8, d_ff: int = 512
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([TriLDSv3Block(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.embed(ids)
        for lay in self.layers:
            h = lay(h)
        return self.lm_head(rmsnorm(h))


def _pack_ternary(weight: torch.Tensor) -> tuple[float, bytes]:
    w = weight.detach().cpu().float().contiguous()
    gamma = float(w.abs().mean().item())
    inv_g = 1.0 / (gamma + 1e-6)
    scaled = w.view(-1) * inv_g
    trits = torch.where(scaled >= 0.5, 1, torch.where(scaled <= -0.5, 2, 0)).to(torch.uint8).tolist()
    n = len(trits)
    out = bytearray((n + 3) // 4)
    for b in range(len(out)):
        base = b * 4
        c0 = trits[base] if base < n else 0
        c1 = trits[base + 1] if base + 1 < n else 0
        c2 = trits[base + 2] if base + 2 < n else 0
        c3 = trits[base + 3] if base + 3 < n else 0
        out[b] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)
    return gamma, bytes(out)


def _quantize_int8_per_row(weight: torch.Tensor) -> tuple[list[float], bytes]:
    w = weight.detach().cpu().float().contiguous()
    rows, cols = w.shape
    max_abs = w.abs().amax(dim=1).clamp(min=1e-6)
    scales = (max_abs / 127.0).tolist()
    scaled = (w * (127.0 / max_abs.unsqueeze(1))).clamp(-127.0, 127.0)
    q = torch.where(scaled >= 0, (scaled + 0.5).floor(), (scaled - 0.5).ceil()).to(torch.int8)
    return scales, q.numpy().tobytes()


def _blake3_sign(payload: bytes) -> bytes:
    try:
        import pulsenet

        return pulsenet.blake3_256(payload)
    except Exception:
        import blake3  # type: ignore

        return blake3.blake3(payload).digest()


def export_pnet_v3(model: PulseNetTriLDSv3, out_path: Path, seed: int = 42) -> int:
    buf = bytearray()
    buf += b"PNET"
    buf += struct.pack(
        "<IIIIIII", 3, model.vocab_size, model.d_model, model.n_layers, model.n_heads, model.d_ff, seed
    )
    emb = model.embed.weight.detach().cpu().float().contiguous().numpy().tobytes()
    buf += emb
    for lay in model.layers:
        projs = [lay.w_k, lay.w_v, lay.w_q, lay.w_alpha, lay.w_beta, lay.w_out]
        if model.d_ff > 0:
            projs.extend([lay.w_gate, lay.w_up, lay.w_down])
        for proj in projs:
            rows, cols = proj.weight.shape
            scale, packed = _pack_ternary(proj.weight)
            buf += struct.pack("<IIfI", rows, cols, scale, len(packed))
            buf += packed
    rows, cols = model.lm_head.weight.shape
    scales, qbytes = _quantize_int8_per_row(model.lm_head.weight)
    buf += struct.pack("<II", rows, cols)
    buf += struct.pack(f"<{len(scales)}f", *scales)
    buf += qbytes
    buf += model.lm_head.bias.detach().cpu().float().contiguous().numpy().tobytes()
    buf += _blake3_sign(bytes(buf))
    out_path.write_bytes(buf)
    return len(buf)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train PulseNet Tri-LDS v3 on AMD/NVIDIA GPU and export .pnet v3")
    ap.add_argument("--corpus", type=str, default="", help="Path to UTF-8 training corpus file")
    ap.add_argument("--out", type=str, default="pulsenet_v3.pnet", help="Output BLAKE3 .pnet v3 path")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--d-ff", type=int, default=512)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    args = ap.parse_args()

    device = detect_device()
    if args.corpus and Path(args.corpus).exists():
        text = Path(args.corpus).read_text(encoding="utf-8", errors="ignore")
    else:
        text = (
            "PulseNet Tri-LDS v3 combines Multi-Head 1.58-bit Liquid-Delta State-Space memory with "
            "1.58-bit SwiGLU FFN and zero KV cache, trained on AMD RX 9060 XT and deployed natively on Raspberry Pi 4! "
        ) * 128

    raw_ids = [b % 128 for b in text.encode("utf-8")]
    split = int(len(raw_ids) * 0.9)
    train_data = torch.tensor(raw_ids[:split], dtype=torch.long)
    val_data = torch.tensor(raw_ids[split:], dtype=torch.long)
    if len(val_data) < args.seq_len + 2:
        val_data = train_data

    model = PulseNetTriLDSv3(
        vocab_size=128, d_model=args.d_model, n_layers=args.layers, n_heads=args.heads, d_ff=args.d_ff
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    n_params = sum(p.numel() for p in model.parameters())
    fp32_mb = (n_params * 4) / (1024 * 1024)
    o1_state_kb = (args.layers * args.heads * (args.d_model // args.heads) ** 2 * 4) / 1024
    print(
        f"[PulseNet v3] params={n_params:,} ({fp32_mb:.2f} MB FP32) | d={args.d_model}, d_ff={args.d_ff}, "
        f"L={args.layers}, H={args.heads} | O(1) state={o1_state_kb:.1f} KiB (0 KV cache!)",
        flush=True,
    )

    t0 = time.time()
    seq_len = min(args.seq_len, len(train_data) - 2)
    for step in range(1, args.steps + 1):
        # Cosine LR decay
        lr_now = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / args.steps)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        starts = torch.randint(0, len(train_data) - seq_len - 1, (args.batch_size,))
        x = torch.stack([train_data[s : s + seq_len] for s in starts]).to(device)
        y = torch.stack([train_data[s + 1 : s + 1 + seq_len] for s in starts]).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, model.vocab_size), y.view(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 50 == 0 or step == args.steps:
            with torch.no_grad():
                vstarts = torch.randint(0, max(1, len(val_data) - seq_len - 1), (min(8, args.batch_size),))
                vx = torch.stack([val_data[s : s + seq_len] for s in vstarts]).to(device)
                vy = torch.stack([val_data[s + 1 : s + 1 + seq_len] for s in vstarts]).to(device)
                vloss = F.cross_entropy(model(vx).view(-1, model.vocab_size), vy.view(-1)).item()
            print(
                f"  step {step:4d}/{args.steps} | train_loss={loss.item():.4f} (ppl={math.exp(min(loss.item(),20)):.2f}) "
                f"| val_loss={vloss:.4f} (ppl={math.exp(min(vloss,20)):.2f}) | elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    nbytes = export_pnet_v3(model, Path(args.out))
    print(
        f"[PulseNet v3] Exported BLAKE3-verified 1.58-bit .pnet v3 -> {args.out} "
        f"({nbytes:,} bytes = {nbytes/1024:.1f} KiB, {n_params*4/nbytes:.2f}x smaller than FP32!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
