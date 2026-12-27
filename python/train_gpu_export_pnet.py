"""
PulseNet v0.2.0 (`Tri-LDS v2`) GPU Trainer & `.pnet` v2 Binary Exporter
=======================================================================
Auto-detects:
  - AMD RX 9060 XT / RDNA4 GPU (ROCm on Linux `torch.cuda`, or Windows `torch-directml`)
  - NVIDIA CUDA GPU (Google Colab T4/L4/A100, local RTX)
  - Apple Silicon MPS
  - CPU fallback

Trains the EXACT Multi-Head 1.58-bit Ternary Liquid-Delta State-Space (`Tri-LDS v2`)
architecture with BitNet b1.58 Straight-Through Estimator (STE) + AdamW, and exports a
BLAKE3-256 authenticated `.pnet` v2 checkpoint runnable natively on Windows, Linux,
macOS, and ARM64 Raspberry Pi 4 via `pulsenet generate --model trained.pnet`!
"""

from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def detect_device() -> torch.device:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"[PulseNet GPU] Using CUDA/ROCm device: {name}")
        return torch.device("cuda")
    try:
        import torch_directml  # type: ignore

        print("[PulseNet GPU] Using AMD/Windows DirectML device")
        return torch_directml.device()
    except ImportError:
        pass
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("[PulseNet GPU] Using Apple MPS device")
        return torch.device("mps")
    print("[PulseNet GPU] Using CPU (install ROCm/CUDA/DirectML PyTorch for GPU acceleration)")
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


class MultiHeadLiquidDeltaLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.w_k = BitLinearSTE(d_model, d_model)
        self.w_v = BitLinearSTE(d_model, d_model)
        self.w_q = BitLinearSTE(d_model, d_model)
        self.w_alpha = BitLinearSTE(d_model, d_model)
        self.w_beta = BitLinearSTE(d_model, d_model)
        self.w_out = BitLinearSTE(d_model, d_model)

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
        read_seq = torch.stack(outs, dim=1)
        return x + self.w_out(read_seq)


class PulseNetTriLDSv2(nn.Module):
    def __init__(self, vocab_size: int = 128, d_model: int = 64, n_layers: int = 2, n_heads: int = 4) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([MultiHeadLiquidDeltaLayer(d_model, n_heads) for _ in range(n_layers)])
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
    trits = [1 if v >= 0.5 else (-1 if v <= -0.5 else 0) for v in scaled.tolist()]
    codes = [1 if t > 0 else (2 if t < 0 else 0) for t in trits]
    out = bytearray((len(codes) + 3) // 4)
    for b in range(len(out)):
        base = b * 4
        c0 = codes[base] if base < len(codes) else 0
        c1 = codes[base + 1] if base + 1 < len(codes) else 0
        c2 = codes[base + 2] if base + 2 < len(codes) else 0
        c3 = codes[base + 3] if base + 3 < len(codes) else 0
        out[b] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6)
    return gamma, bytes(out)


def _quantize_int8_per_row(weight: torch.Tensor) -> tuple[list[float], bytes]:
    w = weight.detach().cpu().float().contiguous()
    rows, cols = w.shape
    scales: list[float] = []
    qbytes = bytearray(rows * cols)
    idx = 0
    for r in range(rows):
        row = w[r]
        max_abs = max(float(row.abs().max().item()), 1e-6)
        scale = max_abs / 127.0
        inv = 127.0 / max_abs
        scales.append(scale)
        for v in (row * inv).tolist():
            clamped = max(-127.0, min(127.0, v))
            q = int(clamped + 0.5) if clamped >= 0 else int(clamped - 0.5)
            qbytes[idx] = q & 0xFF
            idx += 1
    return scales, bytes(qbytes)


def _blake3_sign(payload: bytes) -> bytes:
    try:
        import pulsenet

        return pulsenet.blake3_256(payload)
    except Exception:
        import blake3  # type: ignore

        return blake3.blake3(payload).digest()


def export_pnet_v2(model: PulseNetTriLDSv2, out_path: Path, seed: int = 42) -> int:
    buf = bytearray()
    buf += b"PNET"
    buf += struct.pack("<IIIIII", 2, model.vocab_size, model.d_model, model.n_layers, model.n_heads, seed)
    emb = model.embed.weight.detach().cpu().float().contiguous().view(-1).tolist()
    buf += struct.pack(f"<{len(emb)}f", *emb)
    for lay in model.layers:
        for proj in (lay.w_k, lay.w_v, lay.w_q, lay.w_alpha, lay.w_beta, lay.w_out):
            rows, cols = proj.weight.shape
            scale, packed = _pack_ternary(proj.weight)
            buf += struct.pack("<IIfI", rows, cols, scale, len(packed))
            buf += packed
    rows, cols = model.lm_head.weight.shape
    scales, qbytes = _quantize_int8_per_row(model.lm_head.weight)
    buf += struct.pack("<II", rows, cols)
    buf += struct.pack(f"<{len(scales)}f", *scales)
    buf += qbytes
    bias = model.lm_head.bias.detach().cpu().float().contiguous().view(-1).tolist()
    buf += struct.pack(f"<{len(bias)}f", *bias)
    buf += _blake3_sign(bytes(buf))
    out_path.write_bytes(buf)
    return len(buf)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train PulseNet Tri-LDS v2 on AMD/NVIDIA GPU and export .pnet v2")
    ap.add_argument("--corpus", type=str, default="", help="Path to UTF-8 training corpus file")
    ap.add_argument("--out", type=str, default="gpu_trained.pnet", help="Output BLAKE3 .pnet v2 path")
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    args = ap.parse_args()

    device = detect_device()
    if args.corpus and Path(args.corpus).exists():
        text = Path(args.corpus).read_text(encoding="utf-8", errors="ignore")
    else:
        text = (
            "PulseNet Tri-LDS v2 is a 1.58-bit ternary Multi-Head Liquid-Delta State-Space model "
            "with zero KV cache, trained on AMD RX 9060 XT or Colab GPU and deployed natively in Blood on Raspberry Pi 4! "
        ) * 64

    raw_ids = [b % 128 for b in text.encode("utf-8")]
    data = torch.tensor(raw_ids, dtype=torch.long)

    model = PulseNetTriLDSv2(vocab_size=128, d_model=args.d_model, n_layers=args.layers, n_heads=args.heads).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[PulseNet] Model params={n_params:,} | d={args.d_model}, L={args.layers}, H={args.heads}")

    seq_len = min(args.seq_len, len(data) - 2)
    for step in range(1, args.steps + 1):
        starts = torch.randint(0, len(data) - seq_len - 1, (args.batch_size,))
        x = torch.stack([data[s : s + seq_len] for s in starts]).to(device)
        y = torch.stack([data[s + 1 : s + 1 + seq_len] for s in starts]).to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, model.vocab_size), y.view(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 40 == 0 or step == args.steps:
            print(f"  step {step:4d}/{args.steps} | loss={loss.item():.4f} | ppl={math.exp(min(loss.item(), 20)):.2f}")

    nbytes = export_pnet_v2(model, Path(args.out))
    print(f"[PulseNet] Exported BLAKE3-verified 1.58-bit .pnet v2 -> {args.out} ({nbytes:,} bytes)")
    print(f"[PulseNet] Run natively anywhere (Windows/Linux/Pi 4): pulsenet generate --model {args.out} --prompt \"PulseNet \"")


if __name__ == "__main__":
    main()
