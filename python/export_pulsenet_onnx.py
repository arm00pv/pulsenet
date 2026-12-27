"""
PulseNet Static-Shape ONNX Exporter (CPU / DirectML GPU / Intel, AMD XDNA & Qualcomm NPU / Apple CoreML)
=========================================================================================================
Exports ANY trained `.pnet v3` checkpoint into a **100% static-shape single-step ONNX graph**:
    Inputs : `token_id: int64[1]`, `state_in: float32[n_layers, n_heads, head_dim, head_dim]`
    Outputs: `logits: float32[1, vocab_size]`, `state_out: float32[n_layers, n_heads, head_dim, head_dim]`

Why NPUs LOVE PulseNet over Transformers:
  - Transformers have dynamic growing KV-cache shapes `[B, H, T_cur, D]` that break static NPU compilation.
  - PulseNet's recurrent state `state_in` / `state_out` has a **100% STATIC FIXED SHAPE forever**, and all
    1.58-bit ternary weights `{-1, 0, +1}` are an exact low-entropy subset of hardware INT8/FP16 NPU tiles!
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import torch
import torch.nn as nn


def _rd_u32(buf: bytes, pos: int) -> tuple[int, int]:
    return struct.unpack_from("<I", buf, pos)[0], pos + 4


def _rd_f32(buf: bytes, pos: int) -> tuple[float, int]:
    return struct.unpack_from("<f", buf, pos)[0], pos + 4


def _rd_tmat_deq(buf: bytes, pos: int) -> tuple[torch.Tensor, int]:
    rows, pos = _rd_u32(buf, pos)
    cols, pos = _rd_u32(buf, pos)
    scale, pos = _rd_f32(buf, pos)
    plen, pos = _rd_u32(buf, pos)
    packed = buf[pos : pos + plen]
    pos += plen
    w = torch.zeros(rows * cols, dtype=torch.float32)
    for idx in range(rows * cols):
        code = (packed[idx >> 2] >> ((idx & 3) << 1)) & 3
        if code == 1:
            w[idx] = scale
        elif code == 2:
            w[idx] = -scale
    return w.view(rows, cols), pos


def _rd_i8mat_deq(buf: bytes, pos: int) -> tuple[torch.Tensor, int]:
    rows, pos = _rd_u32(buf, pos)
    cols, pos = _rd_u32(buf, pos)
    scales = []
    for _ in range(rows):
        sc, pos = _rd_f32(buf, pos)
        scales.append(sc)
    raw = buf[pos : pos + rows * cols]
    pos += rows * cols
    w = torch.tensor([b - 256 if b >= 128 else b for b in raw], dtype=torch.float32).view(rows, cols)
    sc_t = torch.tensor(scales, dtype=torch.float32).view(rows, 1)
    return w * sc_t, pos


class StaticStepPulseNet(nn.Module):
    """Single-step static-shape Tri-LDS v3 ONNX graph (`O(1)` state in -> `O(1)` state out, 0 dynamic KV cache!)."""

    def __init__(self, pnet_path: Path) -> None:
        super().__init__()
        buf = pnet_path.read_bytes()
        assert buf[:4] == b"PNET", "Not a valid .pnet checkpoint"
        pos = 4
        ver, pos = _rd_u32(buf, pos)
        assert ver in (2, 3), f"Unsupported .pnet version {ver}"
        self.vocab_size, pos = _rd_u32(buf, pos)
        self.d_model, pos = _rd_u32(buf, pos)
        self.n_layers, pos = _rd_u32(buf, pos)
        self.n_heads, pos = _rd_u32(buf, pos)
        self.head_dim = self.d_model // self.n_heads
        self.d_ff = 0
        if ver == 3:
            self.d_ff, pos = _rd_u32(buf, pos)
        _, pos = _rd_u32(buf, pos)  # seed

        emb_n = self.vocab_size * self.d_model
        emb = torch.tensor(struct.unpack_from(f"<{emb_n}f", buf, pos), dtype=torch.float32).view(self.vocab_size, self.d_model)
        pos += emb_n * 4
        self.register_buffer("embed", emb)

        self.layers = nn.ModuleList()
        for _ in range(self.n_layers):
            blk = nn.Module()
            for name in ("w_k", "w_v", "w_q", "w_alpha", "w_beta", "w_out"):
                t, pos = _rd_tmat_deq(buf, pos)
                blk.register_buffer(name, t)
            if self.d_ff > 0:
                for name in ("w_gate", "w_up", "w_down"):
                    t, pos = _rd_tmat_deq(buf, pos)
                    blk.register_buffer(name, t)
            self.layers.append(blk)

        lm_w, pos = _rd_i8mat_deq(buf, pos)
        lm_b = torch.tensor(struct.unpack_from(f"<{self.vocab_size}f", buf, pos), dtype=torch.float32)
        self.register_buffer("lm_w", lm_w)
        self.register_buffer("lm_b", lm_b)
        biases = [1.8 - 0.45 * h for h in range(self.n_heads)]
        self.register_buffer("head_bias", torch.tensor(biases, dtype=torch.float32).view(self.n_heads, 1))

    @staticmethod
    def _rmsnorm(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + 1e-5)

    def forward(self, token_id: torch.Tensor, state_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.embed[token_id.squeeze(0)]  # [D]
        H, HD = self.n_heads, self.head_dim
        inv_norm = 1.0 / float(HD + 1)
        next_states = []
        for l_idx, blk in enumerate(self.layers):
            xn = self._rmsnorm(h)
            k = self._rmsnorm(torch.matmul(blk.w_k, xn)).view(H, HD)
            v = torch.matmul(blk.w_v, xn).view(H, HD)
            q = self._rmsnorm(torch.matmul(blk.w_q, xn)).view(H, HD)
            alpha = 0.2 + 0.78 * torch.sigmoid(torch.matmul(blk.w_alpha, xn).view(H, HD) + self.head_bias)
            beta = 0.04 + 0.46 * torch.sigmoid(torch.matmul(blk.w_beta, xn).view(H, HD))

            S = state_in[l_idx]  # [H, HD, HD]
            pred = torch.bmm(S, k.unsqueeze(-1)).squeeze(-1)  # [H, HD]
            err = v - pred
            S_new = (alpha.unsqueeze(-1) * S + (beta * err * inv_norm).unsqueeze(-1) * k.unsqueeze(1)).clamp(-8.0, 8.0)
            next_states.append(S_new)
            read_y = torch.bmm(S_new, q.unsqueeze(-1)).squeeze(-1)
            read_y = (read_y * torch.sigmoid(read_y)).reshape(self.d_model)
            h = h + torch.matmul(blk.w_out, read_y)
            if self.d_ff > 0:
                hn = self._rmsnorm(h)
                g = torch.matmul(blk.w_gate, hn)
                u = torch.matmul(blk.w_up, hn)
                ff = (g * torch.sigmoid(g)) * u
                h = h + torch.matmul(blk.w_down, ff)

        logits = (torch.matmul(self.lm_w, self._rmsnorm(h)) + self.lm_b).unsqueeze(0)
        return logits, torch.stack(next_states, dim=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pnet", required=True, help="Path to BLAKE3-verified .pnet v2/v3 checkpoint")
    ap.add_argument("--out", required=True, help="Output static-shape .onnx path (CPU / GPU / NPU ready)")
    args = ap.parse_args()

    mod = StaticStepPulseNet(Path(args.pnet)).eval()
    tok = torch.tensor([0], dtype=torch.long)
    st = torch.zeros(mod.n_layers, mod.n_heads, mod.head_dim, mod.head_dim, dtype=torch.float32)
    out_p = Path(args.out)
    torch.onnx.export(
        mod,
        (tok, st),
        str(out_p),
        input_names=["token_id", "state_in"],
        output_names=["logits", "state_out"],
        opset_version=17,
        dynamo=False,
    )
    print(
        f"[ONNX NPU/GPU EXPORT OK] {out_p} ({out_p.stat().st_size/1024/1024:.2f} MiB) | "
        f"Static state shape=[{mod.n_layers}, {mod.n_heads}, {mod.head_dim}, {mod.head_dim}] (0 dynamic KV cache!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
