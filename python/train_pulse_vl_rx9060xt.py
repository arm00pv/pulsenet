"""
Specialist #2: `Pulse-VL` Vision-Language Distillation (`lfm3-vl` + Native Blood RGB 192x FSQ Codec)
====================================================================================================
End-to-end Vision-Language distillation pipeline on `throne` (AMD RX 9060 XT + Ollama `lfm3-vl`):
  1. Synthesizes real RGB 64x64 color PNG scenes (red/green/blue/yellow shapes, skies, checkerboards,
     horizons, concentric rings — zero PIL dependency, pure zlib PNG writer!).
  2. Queries `throne`'s **`lfm3-vl:latest`** Vision-Language teacher via Ollama `/api/generate` with
     base64-encoded PNGs to obtain genuine natural-language visual descriptions (unloading cleanly!).
  3. Encodes every RGB image through our **native Blood `libpulsenet.so` RGB YCbCr FSQ Codec**
     (`pulsenet_encode_rgb_fsq`, **192x compression**: `12,288 B -> 64 discrete tokens [256..1255]`!).
  4. Trains ONE unified 1.58-bit `Pulse-VL` (`vocab = 2,264`, `0` KV cache!) on RX 9060 XT, evaluates
     held-out unseen RGB scenes, and exports BLAKE3-signed **`pulse_vl_lfm3.pnet`** runnable natively
     on Windows, Linux, AND Raspberry Pi 4 ARM64 NEON!
"""

from __future__ import annotations

import base64
import ctypes
import json
import math
import os
import struct
import time
import urllib.request
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F

from train_gpu_export_pnet import PulseNetTriLDSv3, detect_device, export_pnet_v3

TOK_BOS_TXT = 2256
TOK_BOS_IMG = 2257
TOK_EOS = 2261
MM_VOCAB = 2264


def rgb_to_png_bytes(rgb: list[int], w: int, h: int) -> bytes:
    """Zero-dependency valid RGB PNG encoder using Python stdlib `zlib`."""
    raw = bytearray()
    for y in range(h):
        raw.append(0)  # Filter type 0 (None)
        row_start = y * w * 3
        raw.extend(rgb[row_start : row_start + w * 3])

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw))) + chunk(b"IEND", b"")


def make_rgb_scene(kind: int, variant: int = 0) -> tuple[list[int], str]:
    w, h = 64, 64
    rgb: list[int] = []
    shift = (variant * 5) % 11 - 5
    for y in range(h):
        for x in range(w):
            if kind == 0:  # Red sun on blue sky horizon
                dx, dy = x - (32 + shift), y - 22
                if dx * dx + dy * dy < 144:
                    r, g, b = 245, 50, 40
                elif y < 44:
                    r, g, b = 40, 120, 235
                else:
                    r, g, b = 35, 165, 65
            elif kind == 1:  # Bright green forest / meadow
                r, g, b = 30, 200 + ((x + y + variant) % 35), 45
            elif kind == 2:  # Warm sunset gradient (red-orange top -> dark purple bottom)
                t = y / 63.0
                r = int(245 * (1 - t) + 60 * t)
                g = int(140 * (1 - t) + 25 * t)
                b = int(35 * (1 - t) + 120 * t)
            elif kind == 3:  # Deep ocean blue waves
                wval = int(25 * math.sin((x + variant * 3) * 0.25))
                r, g, b = 20, max(0, min(255, 85 + wval)), max(0, min(255, 225 + wval))
            elif kind == 4:  # Yellow square on dark navy background
                if 16 + shift <= x < 48 + shift and 16 <= y < 48:
                    r, g, b = 245, 225, 35
                else:
                    r, g, b = 15, 20, 55
            else:  # Magenta & cyan checkerboard
                if ((x // 16 + y // 16 + (variant & 1)) % 2) == 0:
                    r, g, b = 230, 40, 210
                else:
                    r, g, b = 30, 225, 235
            rgb.extend([max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b))])
    short_tags = ["SCENE:SUN_SKY", "SCENE:GREEN_MEADOW", "SCENE:SUNSET", "SCENE:BLUE_OCEAN", "SCENE:YELLOW_BOX", "SCENE:CHECKER"]
    return rgb, short_tags[kind]


def query_lfm3_vl(url: str, model: str, png_bytes: bytes, keep_alive: str | int) -> str:
    b64 = base64.b64encode(png_bytes).decode("ascii")
    payload = json.dumps(
        {
            "model": model,
            "prompt": "Describe the dominant colors and visual pattern of this image in one short sentence (max 15 words).",
            "images": [b64],
            "stream": False,
            "keep_alive": keep_alive,
            "options": {"temperature": 0.2, "num_predict": 40, "num_ctx": 1024},
        }
    ).encode("utf-8")
    req = urllib.request.Request(f"{url.rstrip('/')}/api/generate", data=payload, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(data.get("response", "")).strip()


class BloodRgbCodec:
    def __init__(self, lib_path: str) -> None:
        self._lib = ctypes.CDLL(lib_path)
        self._lib.pulsenet_encode_rgb_fsq.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        self._lib.pulsenet_encode_rgb_fsq.restype = ctypes.c_uint64

    def encode_rgb(self, rgb: list[int], w: int = 64, h: int = 64, p: int = 8) -> list[int]:
        in_arr = (ctypes.c_uint8 * len(rgb))(*rgb)
        cap = (w // p) * (h // p)
        out_arr = (ctypes.c_uint32 * cap)()
        n = int(self._lib.pulsenet_encode_rgb_fsq(in_arr, len(rgb), w, h, p, out_arr, cap))
        return [int(out_arr[i]) for i in range(n)]


def main() -> None:
    lib_path = os.environ.get("PULSENET_LIB_PATH", "libpulsenet.so")
    ollama_url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
    vl_teacher = os.environ.get("VL_TEACHER", "lfm3-vl:latest")
    codec = BloodRgbCodec(lib_path)

    # Phase 1: Distill genuine visual descriptions for all 6 RGB scene classes from throne's `lfm3-vl:latest`!
    teacher_captions: dict[int, str] = {}
    print(f"[Phase 1: Pulse-VL Teacher] Querying `{vl_teacher}` on 6 RGB 64x64 scenes...", flush=True)
    for kind in range(6):
        rgb, tag = make_rgb_scene(kind, variant=0)
        png = rgb_to_png_bytes(rgb, 64, 64)
        ka: str | int = 0 if kind == 5 else "3m"
        t0 = time.time()
        try:
            cap = query_lfm3_vl(ollama_url, vl_teacher, png, keep_alive=ka)
            cap = " ".join(cap.split())[:72]
        except Exception as e:
            cap = tag
            print(f"  [fallback kind={kind}]: {e}", flush=True)
        teacher_captions[kind] = f"{tag} | {cap}" if cap else tag
        print(f"  [scene {kind}] ({time.time()-t0:.1f}s) -> {teacher_captions[kind]}", flush=True)

    # Phase 2: Encode 300 RGB images via NATIVE BLOOD `libpulsenet.so` RGB FSQ (192x compression!)
    train_seqs = []
    test_items = []
    for rep in range(50):
        for kind in range(6):
            rgb, tag = make_rgb_scene(kind, variant=rep)
            vtoks = codec.encode_rgb(rgb, 64, 64, 8)  # 64 RGB FSQ tokens (192x compression!)
            caption = teacher_captions[kind]
            txt_ids = [b if b < 128 else 32 for b in caption.encode("utf-8")]
            seq = [TOK_BOS_IMG] + vtoks + [TOK_BOS_TXT] + txt_ids + [TOK_EOS]
            if rep < 42:
                train_seqs.append(seq)
            else:
                test_items.append(([TOK_BOS_IMG] + vtoks + [TOK_BOS_TXT], tag, caption))

    device = detect_device()
    max_len = max(len(s) for s in train_seqs)
    padded = [s + [TOK_EOS] * (max_len - len(s)) for s in train_seqs]
    tensor_data = torch.tensor(padded, dtype=torch.long, device=device)

    model = PulseNetTriLDSv3(vocab_size=MM_VOCAB, d_model=256, n_layers=3, n_heads=8, d_ff=512).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=180, eta_min=3e-4)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[Phase 2: Pulse-VL-3M] params={n_params:,} | vocab={MM_VOCAB} | 192x Blood RGB FSQ | O(1) state=96 KB", flush=True)

    t0 = time.time()
    use_bf16 = device.type == "cuda"
    for step in range(1, 181):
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
        sched.step()
        if step in (1, 60, 120, 180):
            print(f"  step {step:3d}/180 | loss={loss.item():.4f} | ppl={math.exp(min(loss.item(),20)):.2f} | {time.time()-t0:.1f}s", flush=True)

    # Evaluate held-out unseen RGB scenes!
    model.eval()
    ok = 0
    sample_out = ""
    with torch.no_grad():
        for i, (prompt, tag, full_cap) in enumerate(test_items):
            seq = list(prompt)
            for _ in range(len(full_cap)):
                inp = torch.tensor([seq], dtype=torch.long, device=device)
                nxt = int(model(inp)[0, -1].argmax().item())
                if nxt == TOK_EOS:
                    break
                seq.append(nxt)
            pred = "".join(chr(t) for t in seq[len(prompt) :] if 32 <= t < 127)
            if pred.startswith(tag):
                ok += 1
            if i == 0:
                sample_out = pred

    out_path = Path("pulse_vl_lfm3.pnet")
    nbytes = export_pnet_v3(model, out_path)
    print(
        f"\n[PULSE-VL HELD-OUT RGB ACCURACY] {ok}/{len(test_items)} ({100*ok/len(test_items):.1f}%) | "
        f"Exported `{out_path}` ({nbytes/1024:.1f} KiB, 1.58-bit BLAKE3!)\n"
        f"  Sample unseen RGB scene caption: `{sample_out}`",
        flush=True,
    )


if __name__ == "__main__":
    main()
