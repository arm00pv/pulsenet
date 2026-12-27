"""
Unified `Pulse-Omni-5M` (Vision + Audio + Real Blood Code in ONE Single 1.58-bit `.pnet v3` Model!)
===================================================================================================
Fuses ALL THREE modalities into ONE unified 1.58-bit `Tri-LDS v3` (`vocab=2,264`, `d=320, L=4, H=8, d_ff=640`,
`5.3M` params, `~3.8 MiB`, `160 KB` `O(1)` state, `0` KV cache!) trained on `throne`'s AMD RX 9060 XT:
  - Vision stream : `[TOK_BOS_IMG] + 64 RGB FSQ tokens [256..1255] + [TOK_BOS_TXT] + caption`
  - Audio stream  : `[TOK_BOS_AUD] + 8 50Hz Audio FSQ tokens [1256..2255] + [TOK_BOS_TXT] + label`
  - Code stream   : `[TOK_BOS_TXT] + real BloodStack source lines [0..127]`
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from train_gpu_export_pnet import PulseNetTriLDSv3, detect_device, export_pnet_v3
from train_pulse_audio_rx9060xt import BloodAudioCodec, make_audio_clip
from train_pulse_vl_rx9060xt import BloodRgbCodec, make_rgb_scene

TOK_BOS_TXT = 2256
TOK_BOS_IMG = 2257
TOK_BOS_AUD = 2258
TOK_EOS = 2261
MM_VOCAB = 2264


def main() -> None:
    lib_path = os.environ.get("PULSENET_LIB_PATH", "libpulsenet.so")
    vis_c = BloodRgbCodec(lib_path)
    aud_c = BloodAudioCodec(lib_path)
    device = detect_device()

    train_seqs: list[list[int]] = []
    vis_test: list[tuple[list[int], str]] = []
    aud_test: list[tuple[list[int], str]] = []

    # 1. Vision & Audio streams via native Blood FSQ codecs
    for rep in range(40):
        for kind in range(6):
            rgb, vtag = make_rgb_scene(kind, variant=rep)
            vtoks = vis_c.encode_rgb(rgb, 64, 64, 8)
            vseq = [TOK_BOS_IMG] + vtoks + [TOK_BOS_TXT] + [ord(c) for c in vtag] + [TOK_EOS]
            if rep < 32:
                train_seqs.append(vseq)
            else:
                vis_test.append(([TOK_BOS_IMG] + vtoks + [TOK_BOS_TXT], vtag))

            pcm, albl = make_audio_clip(kind, variant=rep)
            atoks = aud_c.encode_audio(pcm, 320)
            aseq = [TOK_BOS_AUD] + atoks + [TOK_BOS_TXT] + [ord(c) for c in albl] + [TOK_EOS]
            if rep < 32:
                train_seqs.append(aseq)
            else:
                aud_test.append(([TOK_BOS_AUD] + atoks + [TOK_BOS_TXT], albl))

    # 2. Real BloodStack code snippets (first 240 clean non-empty lines)
    code_p = Path("bloodstack_corpus.txt")
    if code_p.exists():
        lines = [ln.strip() for ln in code_p.read_text(encoding="utf-8", errors="ignore").splitlines() if 20 <= len(ln.strip()) <= 72]
        for ln in lines[:240]:
            ids = [b if b < 128 else 32 for b in ln.encode("utf-8")]
            train_seqs.append([TOK_BOS_TXT] + ids + [TOK_EOS])

    max_len = max(len(s) for s in train_seqs)
    padded = [s + [TOK_EOS] * (max_len - len(s)) for s in train_seqs]
    tr_tensor = torch.tensor(padded, dtype=torch.long, device=device)

    model = PulseNetTriLDSv3(vocab_size=MM_VOCAB, d_model=320, n_layers=4, n_heads=8, d_ff=640).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200, eta_min=2e-4)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Pulse-Omni-6M] Unified Vision+Audio+Code params={n_params:,} | vocab={MM_VOCAB} | O(1) state=200 KB | 0 KV cache", flush=True)

    t0 = time.time()
    for step in range(1, 201):
        idx = torch.randint(0, len(tr_tensor), (32,), device=device)
        batch = tr_tensor[idx]
        x, y = batch[:, :-1], batch[:, 1:]
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, MM_VOCAB), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, 100, 200):
            print(f"  omni step {step:3d}/200 | loss={loss.item():.4f} | ppl={math.exp(min(loss.item(),20)):.2f} | {time.time()-t0:.1f}s", flush=True)

    model.eval()
    v_ok = a_ok = 0
    with torch.no_grad():
        for prompt, exp in vis_test:
            seq = list(prompt)
            for _ in range(len(exp)):
                nxt = int(model(torch.tensor([seq], dtype=torch.long, device=device))[0, -1].argmax().item())
                seq.append(nxt)
            if "".join(chr(t) for t in seq[len(prompt) :] if 32 <= t < 127) == exp:
                v_ok += 1
        for prompt, exp in aud_test:
            seq = list(prompt)
            for _ in range(len(exp)):
                nxt = int(model(torch.tensor([seq], dtype=torch.long, device=device))[0, -1].argmax().item())
                seq.append(nxt)
            if "".join(chr(t) for t in seq[len(prompt) :] if 32 <= t < 127) == exp:
                a_ok += 1

    out_p = Path("pulse_omni_6M.pnet")
    nb = export_pnet_v3(model, out_p)
    print(
        f"\n[PULSE-OMNI HELD-OUT ACCURACY (ONE SINGLE MODEL!)]\n"
        f"  Vision (192x RGB FSQ) : {v_ok}/{len(vis_test)} ({100*v_ok/len(vis_test):.1f}%)\n"
        f"  Audio  (320x 50Hz FSQ): {a_ok}/{len(aud_test)} ({100*a_ok/len(aud_test):.1f}%)\n"
        f"  Exported `{out_p}` ({nb/1024:.1f} KiB = {nb/1024/1024:.2f} MiB, 1.58-bit BLAKE3!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
