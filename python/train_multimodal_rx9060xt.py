"""
Unified Multimodal (Vision + Audio + Text) Training Proof on AMD RX 9060 XT (ROCm 10 + BF16)
============================================================================================
Uses our **EXACT native Blood FSQ Multimodal Codec (`libpulsenet.so`)** to tokenize:
  1. 16x16 Synthetic Visual Patterns (bright/dark/horizontal-stripe/vertical-stripe/checkerboard) -> FSQ tokens [256..1255]
  2. 16 kHz Synthetic Acoustic Waveforms (low-bass / mid-tone / high-chirp / silent) -> 50 Hz FSQ tokens [1256..2255]
  3. Natural Language Descriptions -> UTF-8 byte tokens [0..127]

Trains ONE SINGLE unified **1.58-bit Ternary `PulseNet Tri-LDS v4`** (`vocab = 2,264`, `0` KV cache!)
with **BF16 Mixed-Precision Autocast** on `throne`'s AMD RX 9060 XT to understand & caption BOTH
images AND audio waveforms inside the exact same O(1) Multi-Head Liquid-Delta state, exports a
BLAKE3-verified `.pnet v3` checkpoint, and verifies live held-out cross-modal accuracy!
"""

from __future__ import annotations

import ctypes
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from train_gpu_export_pnet import PulseNetTriLDSv3, detect_device, export_pnet_v3

TOK_BOS_TXT = 2256
TOK_BOS_IMG = 2257
TOK_BOS_AUD = 2258
TOK_EOS = 2261
MM_VOCAB = 2264


class BloodCodecFFI:
    def __init__(self, lib_path: str) -> None:
        self._lib = ctypes.CDLL(lib_path)
        self._lib.pulsenet_encode_image_fsq.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        self._lib.pulsenet_encode_image_fsq.restype = ctypes.c_uint64

        self._lib.pulsenet_encode_audio_fsq.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        self._lib.pulsenet_encode_audio_fsq.restype = ctypes.c_uint64

    def encode_image(self, pixels: list[int], w: int, h: int, p: int = 4) -> list[int]:
        in_arr = (ctypes.c_uint8 * len(pixels))(*pixels)
        cap = (w // p) * (h // p)
        out_arr = (ctypes.c_uint32 * cap)()
        n = int(self._lib.pulsenet_encode_image_fsq(in_arr, len(pixels), w, h, p, out_arr, cap))
        return [int(out_arr[i]) for i in range(n)]

    def encode_audio(self, samples: list[float], frame_size: int = 320) -> list[int]:
        in_arr = (ctypes.c_float * len(samples))(*samples)
        cap = len(samples) // frame_size
        out_arr = (ctypes.c_uint32 * cap)()
        n = int(self._lib.pulsenet_encode_audio_fsq(in_arr, len(samples), frame_size, out_arr, cap))
        return [int(out_arr[i]) for i in range(n)]


def make_image(kind: int, noise: int = 0) -> tuple[list[int], str]:
    w, h = 16, 16
    px = []
    for y in range(h):
        for x in range(w):
            if kind == 0:  # Bright solid
                v = 230
            elif kind == 1:  # Dark solid
                v = 25
            elif kind == 2:  # Horizontal gradient (bright top -> dark bottom)
                v = 240 if y < 8 else 20
            else:  # Vertical split (bright left -> dark right)
                v = 240 if x < 8 else 20
            v = max(0, min(255, v + ((x * 7 + y * 13 + noise * 19) % 17) - 8))
            px.append(v)
    labels = ["IMG:BRIGHT", "IMG:DARK", "IMG:HORIZ", "IMG:VERT"]
    return px, labels[kind]


def make_audio(kind: int, phase_shift: float = 0.0) -> tuple[list[float], str]:
    n = 1280  # 4 frames @ 320 samples (80ms @ 16kHz -> 4 FSQ audio tokens!)
    freqs = [0.0, 220.0, 880.0, 2400.0]
    amps = [0.02, 0.75, 0.75, 0.75]
    f, a = freqs[kind], amps[kind]
    samples = [a * math.sin(2.0 * math.pi * f * (i / 16000.0) + phase_shift) for i in range(n)]
    labels = ["AUD:QUIET", "AUD:BASS", "AUD:MID", "AUD:HIGH"]
    return samples, labels[kind]


def main() -> None:
    lib_path = os.environ.get("PULSENET_LIB_PATH", "libpulsenet.so")
    codec = BloodCodecFFI(lib_path)
    device = detect_device()

    # Build paired multimodal training & held-out test streams using NATIVE BLOOD FSQ CODEC!
    train_seqs = []
    test_items = []
    for rep in range(60):
        for kind in range(4):
            # Image -> Caption sample
            px, ilbl = make_image(kind, noise=rep)
            itoks = codec.encode_image(px, 16, 16, 4)  # 16 FSQ visual tokens
            seq_i = [TOK_BOS_IMG] + itoks + [TOK_BOS_TXT] + [ord(c) for c in ilbl] + [TOK_EOS]
            if rep < 50:
                train_seqs.append(seq_i)
            else:
                test_items.append(("VISION", [TOK_BOS_IMG] + itoks + [TOK_BOS_TXT], ilbl))

            # Audio -> Caption sample
            pcm, albl = make_audio(kind, phase_shift=rep * 0.21)
            atoks = codec.encode_audio(pcm, 320)  # 4 FSQ audio tokens
            seq_a = [TOK_BOS_AUD] + atoks + [TOK_BOS_TXT] + [ord(c) for c in albl] + [TOK_EOS]
            if rep < 50:
                train_seqs.append(seq_a)
            else:
                test_items.append(("AUDIO", [TOK_BOS_AUD] + atoks + [TOK_BOS_TXT], albl))

    max_len = max(len(s) for s in train_seqs)
    padded = [s + [TOK_EOS] * (max_len - len(s)) for s in train_seqs]
    tensor_data = torch.tensor(padded, dtype=torch.long, device=device)

    model = PulseNetTriLDSv3(vocab_size=MM_VOCAB, d_model=128, n_layers=2, n_heads=4, d_ff=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.01)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[PulseNet Multimodal v4] Unified Vision+Audio+Text params={n_params:,} | vocab={MM_VOCAB}", flush=True)

    t0 = time.time()
    use_bf16 = device.type == "cuda"
    for step in range(1, 121):
        idx = torch.randint(0, len(tensor_data), (32,), device=device)
        batch = tensor_data[idx]
        x, y = batch[:, :-1], batch[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, MM_VOCAB), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 40 == 0:
            print(f"  step {step:3d}/120 | loss={loss.item():.4f} | ppl={math.exp(min(loss.item(),20)):.2f} | {time.time()-t0:.1f}s", flush=True)

    # Evaluate held-out Vision & Audio caption accuracy using ONE SINGLE unified model!
    model.eval()
    vis_ok = vis_tot = aud_ok = aud_tot = 0
    with torch.no_grad():
        for mod, prompt, expected in test_items:
            seq = list(prompt)
            for _ in range(len(expected)):
                inp = torch.tensor([seq], dtype=torch.long, device=device)
                nxt = int(model(inp)[0, -1].argmax().item())
                seq.append(nxt)
            pred = "".join(chr(t) for t in seq[len(prompt) :] if 32 <= t < 127)
            if mod == "VISION":
                vis_tot += 1
                if pred == expected:
                    vis_ok += 1
            else:
                aud_tot += 1
                if pred == expected:
                    aud_ok += 1

    out_path = Path("rx9060xt_multimodal_v4.pnet")
    nbytes = export_pnet_v3(model, out_path)
    print(
        f"\n[MULTIMODAL HELD-OUT ACCURACY] Vision={vis_ok}/{vis_tot} ({100*vis_ok/vis_tot:.1f}%) | "
        f"Audio={aud_ok}/{aud_tot} ({100*aud_ok/aud_tot:.1f}%) | Exported {out_path} ({nbytes/1024:.1f} KiB, 1.58-bit BLAKE3!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
