"""
REAL Natural Photograph Benchmark: CIFAR-10 Learned `.pcodec v1` + `Pulse-VL-Real` (AMD RX 9060 XT)
===================================================================================================
Moves beyond synthetic patterns to **60,000 REAL natural photographs (CIFAR-10)**:
  Part 1 — **Learned Neural FSQ Codec (`.pcodec v1`) on REAL Natural Photographs:**
    Trains a `7.3 KiB` `int8` SiLU-MLP + FSQ (`levels=[8,5,5,5]`, 10 bits per 4x4 patch = 0.625 bpp)
    codec on real CIFAR-10 natural photo patches and benchmarks held-out natural-photo **PSNR (dB)**
    against hand-crafted 2D-Haar FSQ at the exact same bitrate!
  Part 2 — **`Pulse-VL-Real` (`3.52M` 1.58-bit Tri-LDS v3) on REAL CIFAR-10 Photographs:**
    Encodes real 32x32x3 CIFAR-10 photographs (airplane, automobile, bird, cat, deer, dog, frog,
    horse, ship, truck) using our **native Blood `libpulsenet.so` `pulsenet_encode_rgb_fsq`**
    (`4x4` patches = 64 discrete FSQ tokens, `48x` RGB compression), trains ONE 1.58-bit `Tri-LDS v3`
    model (`0` KV cache, `96 KB` `O(1)` state), and reports honest held-out 10-class real-photo accuracy!
"""

from __future__ import annotations

import ctypes
import math
import os
import pickle
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from train_gpu_export_pnet import PulseNetTriLDSv3, detect_device, export_pnet_v3
from train_neural_pcodec_rx9060xt import LearnedFsqAutoencoder, export_pcodec_v1

CIFAR_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
TOK_BOS_TXT = 2256
TOK_BOS_IMG = 2257
TOK_EOS = 2261
MM_VOCAB = 2264


def load_cifar_batch(path: Path) -> tuple[list[bytes], list[int]]:
    with path.open("rb") as f:
        d = pickle.load(f, encoding="bytes")
    data = d[b"data"]  # [10000, 3072] planar R(1024), G(1024), B(1024)
    labels = d[b"labels"]
    # Convert planar [R, G, B] -> interleaved RGB bytes [32*32*3] matching native Blood `encode_rgb_image_patches`
    imgs: list[bytes] = []
    for row in data:
        r = row[:1024]
        g = row[1024:2048]
        b = row[2048:3072]
        inter = bytearray(3072)
        inter[0::3] = r
        inter[1::3] = g
        inter[2::3] = b
        imgs.append(bytes(inter))
    return imgs, list(labels)


def extract_gray_4x4_patches(rgb_imgs: list[bytes], max_imgs: int = 3000) -> torch.Tensor:
    """Extract real 4x4 grayscale patches (normalized to [-1, 1]) from real CIFAR-10 photographs."""
    patches = []
    for raw in rgb_imgs[:max_imgs]:
        t = torch.tensor(list(raw), dtype=torch.float32).view(32, 32, 3)
        gray = (0.299 * t[..., 0] + 0.587 * t[..., 1] + 0.114 * t[..., 2]) / 127.5 - 1.0
        # Split 32x32 -> 8x8 grid of 4x4 patches = 64 real patches per photo!
        p = gray.unfold(0, 4, 4).unfold(1, 4, 4).contiguous().view(-1, 16)
        patches.append(p)
    return torch.cat(patches, dim=0)


def haar_fsq_psnr(patches: torch.Tensor) -> float:
    """Compute exact held-out PSNR of our hand-crafted 2D-Haar FSQ baseline on the exact same real patches."""
    p = patches.view(-1, 4, 4)
    sx = torch.tensor([1.0, 1.0, -1.0, -1.0], device=p.device).view(1, 1, 4)
    sy = torch.tensor([1.0, 1.0, -1.0, -1.0], device=p.device).view(1, 4, 1)
    z0 = p.mean(dim=(1, 2)) * 1.6
    z1 = (p * sx).mean(dim=(1, 2)) * 2.0
    z2 = (p * sy).mean(dim=(1, 2)) * 2.0
    z3 = (p * sx * sy).mean(dim=(1, 2)) * 2.0
    levels = [8, 5, 5, 5]
    lats = []
    for z, lv in zip([z0, z1, z2, z3], levels):
        half = (lv - 1) * 0.5
        q = torch.round((torch.tanh(z) + 1.0) * half).clamp(0.0, float(lv - 1))
        lats.append((q / half) - 1.0)
    recon = (
        lats[0].view(-1, 1, 1)
        + 0.5 * lats[1].view(-1, 1, 1) * sx
        + 0.5 * lats[2].view(-1, 1, 1) * sy
        + 0.5 * lats[3].view(-1, 1, 1) * sx * sy
    ).clamp(-1.0, 1.0)
    mse = F.mse_loss(recon.view(-1, 16), patches).item()
    return 10.0 * math.log10(4.0 / max(mse, 1e-9))


class BloodRgbFFI:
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

    def encode_32x32_p4(self, rgb_bytes: bytes) -> list[int]:
        in_arr = (ctypes.c_uint8 * len(rgb_bytes)).from_buffer_copy(rgb_bytes)
        out_arr = (ctypes.c_uint32 * 64)()
        n = int(self._lib.pulsenet_encode_rgb_fsq(in_arr, len(rgb_bytes), 32, 32, 4, out_arr, 64))
        return [int(out_arr[i]) for i in range(n)]


def main() -> None:
    ds_dir = Path("datasets/cifar-10-batches-py")
    lib_path = os.environ.get("PULSENET_LIB_PATH", "libpulsenet.so")
    device = detect_device()

    print("[CIFAR-10 Real Photos] Loading REAL natural photographs...", flush=True)
    tr_imgs, tr_lbls = load_cifar_batch(ds_dir / "data_batch_1")
    tr_imgs2, tr_lbls2 = load_cifar_batch(ds_dir / "data_batch_2")
    tr_imgs.extend(tr_imgs2)
    tr_lbls.extend(tr_lbls2)
    te_imgs, te_lbls = load_cifar_batch(ds_dir / "test_batch")

    # =========================================================================
    # PART 1: Learned Neural FSQ `.pcodec v1` on REAL Natural Photographs!
    # =========================================================================
    tr_patches = extract_gray_4x4_patches(tr_imgs, max_imgs=1500).to(device)  # 96,000 real natural patches!
    te_patches = extract_gray_4x4_patches(te_imgs, max_imgs=300).to(device)   # 19,200 held-out real patches!
    haar_db = haar_fsq_psnr(te_patches)

    codec_nn = LearnedFsqAutoencoder(in_dim=16, hidden_dim=128).to(device)
    opt_c = torch.optim.AdamW(codec_nn.parameters(), lr=3e-3, weight_decay=1e-4)
    t0 = time.time()
    for step in range(1, 2001):
        idx = torch.randint(0, len(tr_patches), (1024,), device=device)
        xb = tr_patches[idx]
        loss = F.mse_loss(codec_nn(xb), xb)
        opt_c.zero_grad()
        loss.backward()
        opt_c.step()
    with torch.no_grad():
        val_mse = F.mse_loss(codec_nn(te_patches), te_patches).item()
        neural_db = 10.0 * math.log10(4.0 / max(val_mse, 1e-9))
    nb = export_pcodec_v1(codec_nn, Path("cifar10_real_photos_fsq.pcodec"), lib_path, modality=1)
    print(
        f"\n[PART 1: REAL NATURAL PHOTOS .pcodec v1 ({nb/1024:.1f} KiB, 10 bits/patch = 0.625 bpp)]\n"
        f"  Hand-Crafted 2D-Haar FSQ : {haar_db:.2f} dB PSNR (19,200 held-out real CIFAR-10 photo patches)\n"
        f"  Learned Neural .pcodec   : {neural_db:.2f} dB PSNR (+{neural_db - haar_db:.2f} dB GAIN in {time.time()-t0:.1f}s!)",
        flush=True,
    )

    # =========================================================================
    # PART 2: `Pulse-VL-Real` (1.58-bit Tri-LDS v3) on REAL CIFAR-10 Photos!
    # =========================================================================
    ffi = BloodRgbFFI(lib_path)
    t0 = time.time()
    n_train, n_test = 6000, 600
    tr_seqs = []
    for i in range(n_train):
        toks = ffi.encode_32x32_p4(tr_imgs[i])
        lbl = tr_lbls[i]
        # Store [BOS_IMG, 64 RGB FSQ tokens, BOS_TXT, class_id_token(0..9)]
        tr_seqs.append([TOK_BOS_IMG] + toks + [TOK_BOS_TXT, lbl])
    te_seqs = []
    for i in range(n_test):
        toks = ffi.encode_32x32_p4(te_imgs[i])
        te_seqs.append(([TOK_BOS_IMG] + toks + [TOK_BOS_TXT], te_lbls[i]))
    print(f"\n[PART 2: Native Blood Encoded {n_train+n_test:,} REAL RGB Photos in {time.time()-t0:.1f}s ({(n_train+n_test)/(time.time()-t0):.0f} photos/sec on CPU!)]", flush=True)

    tr_tensor = torch.tensor(tr_seqs, dtype=torch.long, device=device)
    model = PulseNetTriLDSv3(vocab_size=MM_VOCAB, d_model=256, n_layers=3, n_heads=8, d_ff=512).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=220, eta_min=2e-4)

    t0 = time.time()
    for step in range(1, 221):
        idx = torch.randint(0, len(tr_tensor), (64,), device=device)
        batch = tr_tensor[idx]
        x, y = batch[:, :-1], batch[:, -1]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)[:, -1, :10]  # 10 real CIFAR-10 object classes!
            loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, 110, 220):
            acc = (logits.argmax(dim=-1) == y).float().mean().item() * 100.0
            print(f"  real-cifar step {step:3d}/220 | loss={loss.item():.3f} | train_acc={acc:.1f}% | {time.time()-t0:.1f}s", flush=True)

    model.eval()
    correct = 0
    with torch.no_grad():
        te_x = torch.tensor([s[0] for s in te_seqs], dtype=torch.long, device=device)
        te_y = torch.tensor([s[1] for s in te_seqs], dtype=torch.long, device=device)
        for bi in range(0, len(te_x), 64):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                preds = model(te_x[bi : bi + 64])[:, -1, :10].argmax(dim=-1)
            correct += int((preds == te_y[bi : bi + 64]).sum().item())
    out_pnet = Path("pulse_vl_real_cifar10.pnet")
    pbytes = export_pnet_v3(model, out_pnet)
    print(
        f"\n[REAL CIFAR-10 HELD-OUT 10-CLASS ACCURACY] {correct}/{n_test} ({100*correct/n_test:.1f}% vs 10.0% random!) | "
        f"Exported `{out_pnet}` ({pbytes/1024:.1f} KiB, 1.58-bit BLAKE3!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
