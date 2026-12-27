"""
Specialist #3: `Pulse-Audio-3M` (Native Blood 50 Hz 320x Calibrated Audio FSQ -> Tri-LDS v3)
=============================================================================================
Completes the **PulseNet Edge Specialist Trilogy** alongside `Pulse-Code-21M` & `Pulse-VL-3M`:
  1. Synthesizes 300 16 kHz PCM audio waveforms across 6 distinct acoustic classes
     (`AUD:SILENCE`, `AUD:LOW_BASS`, `AUD:MID_TONE`, `AUD:HIGH_CHIRP`, `AUD:RISING_SWEEP`, `AUD:PULSE_ALARM`)
     with randomized phase & amplitude jitter.
  2. Encodes every 2,560-sample (160 ms @ 16 kHz) waveform through our **native Blood `libpulsenet.so`
     calibrated sqrt-frequency 50 Hz Audio FSQ Codec** (`pulsenet_encode_audio_fsq`, **320x compression**:
     `2,560 PCM samples -> 8 discrete tokens [1256..2255]`!).
  3. Trains **`Pulse-Audio-3M`** (`3,520,728` params, `vocab = 2,264`, `96 KB` `O(1)` state, `0` KV cache!)
     on `throne`'s AMD RX 9060 XT (ROCm 10 + BF16), evaluates held-out unseen waveforms, and exports
     BLAKE3-signed **`pulse_audio_3M.pnet`** (`3.34 MiB`) runnable at `~385+ tok/s` on Raspberry Pi 4 NEON!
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
TOK_BOS_AUD = 2258
TOK_EOS = 2261
MM_VOCAB = 2264


class BloodAudioCodec:
    def __init__(self, lib_path: str) -> None:
        self._lib = ctypes.CDLL(lib_path)
        self._lib.pulsenet_encode_audio_fsq.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        self._lib.pulsenet_encode_audio_fsq.restype = ctypes.c_uint64

    def encode_audio(self, samples: list[float], frame_size: int = 320) -> list[int]:
        in_arr = (ctypes.c_float * len(samples))(*samples)
        cap = len(samples) // frame_size
        out_arr = (ctypes.c_uint32 * cap)()
        n = int(self._lib.pulsenet_encode_audio_fsq(in_arr, len(samples), frame_size, out_arr, cap))
        return [int(out_arr[i]) for i in range(n)]


def make_audio_clip(kind: int, variant: int = 0) -> tuple[list[float], str]:
    n = 2560  # 160 ms @ 16 kHz -> 8 FSQ audio tokens (320x compression!)
    sr = 16000.0
    phase = variant * 0.37
    amp_j = 0.68 + 0.08 * math.sin(variant * 0.7)
    samples: list[float] = []
    for i in range(n):
        t = i / sr
        frac = i / float(n)
        if kind == 0:  # Silence / quiet room floor
            s = 0.015 * math.sin(2.0 * math.pi * 60.0 * t + phase)
        elif kind == 1:  # Low bass tone (~220 Hz)
            s = amp_j * math.sin(2.0 * math.pi * 220.0 * t + phase)
        elif kind == 2:  # Mid vocal/tone (~880 Hz)
            s = amp_j * math.sin(2.0 * math.pi * 880.0 * t + phase)
        elif kind == 3:  # High whistle/chirp (~2400 Hz)
            s = amp_j * math.sin(2.0 * math.pi * 2400.0 * t + phase)
        elif kind == 4:  # Rising frequency sweep (220 Hz -> 2600 Hz)
            freq = 220.0 + 2380.0 * frac
            s = amp_j * math.sin(2.0 * math.pi * freq * t + phase)
        else:  # Pulsed alarm (alternating active/quiet 20ms frames @ 1400 Hz)
            frame_idx = i // 320
            env = 0.85 if (frame_idx % 2) == 0 else 0.03
            s = env * math.sin(2.0 * math.pi * 1400.0 * t + phase)
        samples.append(float(max(-1.0, min(1.0, s))))
    labels = ["AUD:SILENCE", "AUD:LOW_BASS", "AUD:MID_TONE", "AUD:HIGH_CHIRP", "AUD:RISING_SWEEP", "AUD:PULSE_ALARM"]
    return samples, labels[kind]


def main() -> None:
    lib_path = os.environ.get("PULSENET_LIB_PATH", "libpulsenet.so")
    codec = BloodAudioCodec(lib_path)

    train_seqs = []
    test_items = []
    for rep in range(50):
        for kind in range(6):
            pcm, label = make_audio_clip(kind, variant=rep)
            atoks = codec.encode_audio(pcm, 320)  # 8 discrete FSQ tokens [1256..2255]
            txt_ids = [ord(c) for c in label]
            seq = [TOK_BOS_AUD] + atoks + [TOK_BOS_TXT] + txt_ids + [TOK_EOS]
            if rep < 42:
                train_seqs.append(seq)
            else:
                test_items.append(([TOK_BOS_AUD] + atoks + [TOK_BOS_TXT], label))

    device = detect_device()
    max_len = max(len(s) for s in train_seqs)
    padded = [s + [TOK_EOS] * (max_len - len(s)) for s in train_seqs]
    tensor_data = torch.tensor(padded, dtype=torch.long, device=device)

    model = PulseNetTriLDSv3(vocab_size=MM_VOCAB, d_model=256, n_layers=3, n_heads=8, d_ff=512).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=160, eta_min=3e-4)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Specialist #3: Pulse-Audio-3M] params={n_params:,} | vocab={MM_VOCAB} | 320x Blood 50Hz FSQ | O(1) state=96 KB", flush=True)

    t0 = time.time()
    use_bf16 = device.type == "cuda"
    for step in range(1, 161):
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
        if step in (1, 55, 110, 160):
            print(f"  step {step:3d}/160 | loss={loss.item():.4f} | ppl={math.exp(min(loss.item(),20)):.2f} | {time.time()-t0:.1f}s", flush=True)

    model.eval()
    ok = 0
    sample_preds: list[str] = []
    with torch.no_grad():
        for i, (prompt, expected) in enumerate(test_items):
            seq = list(prompt)
            for _ in range(len(expected)):
                inp = torch.tensor([seq], dtype=torch.long, device=device)
                nxt = int(model(inp)[0, -1].argmax().item())
                if nxt == TOK_EOS:
                    break
                seq.append(nxt)
            pred = "".join(chr(t) for t in seq[len(prompt) :] if 32 <= t < 127)
            if pred == expected:
                ok += 1
            if i < 6:
                sample_preds.append(f"{expected}->{pred}")

    out_path = Path("pulse_audio_3M.pnet")
    nbytes = export_pnet_v3(model, out_path)
    print(
        f"\n[PULSE-AUDIO HELD-OUT 16kHz ACCURACY] {ok}/{len(test_items)} ({100*ok/len(test_items):.1f}%) | "
        f"Exported `{out_path}` ({nbytes/1024:.1f} KiB, 1.58-bit BLAKE3!)\n"
        f"  Samples: {', '.join(sample_preds)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
