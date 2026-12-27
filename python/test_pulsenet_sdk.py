"""End-to-end verification for PulseNet v0.4.0 Python SDK (`pulsenet.dll` 1.58-bit BitLinear + BLAKE3 + Multimodal FSQ FFI)."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pulsenet


def main() -> None:
    assert pulsenet.version_abi() == 400
    assert pulsenet.state_bytes(2, 32, 4) == 2048
    trits = [1, -1, 0, 1, -1, 1, 0, -1]
    packed = pulsenet.pack_trits(trits)
    assert len(packed) == 2
    assert pulsenet.unpack_trits(packed, len(trits)) == trits
    dot = pulsenet.bitlinear_dot(packed, [4.0, 1.0, 9.0, 2.0, 3.0, 5.0, 7.0, 1.0], 0.5)
    assert abs(dot - 3.0) < 1e-4, f"expected 3.0, got {dot}"
    digest = pulsenet.blake3_256(b"pulsenet-v4")
    assert len(digest) == 32

    # Native Blood FSQ Vision Codec (16x16 image -> 4x4 patches = 16 FSQ tokens in [256..1255])
    pixels = [230 if (i // 16) < 8 else 20 for i in range(256)]
    img_toks = pulsenet.encode_image_fsq(pixels, 16, 16, 4)
    assert len(img_toks) == 16
    assert all(256 <= t < 1256 for t in img_toks)

    # Native Blood FSQ 50Hz Audio Codec (1,600 samples @ 16kHz -> 5 tokens in [1256..2255], 320x compression!)
    pcm = [0.7 * math.sin(2.0 * math.pi * 440.0 * (i / 16000.0)) for i in range(1600)]
    aud_toks = pulsenet.encode_audio_fsq(pcm, 320)
    assert len(aud_toks) == 5
    assert all(1256 <= t < 2256 for t in aud_toks)

    print("OK: PulseNet v0.4.0 1.58-bit BitLinear + BLAKE3 + Multimodal FSQ native Blood ctypes FFI SDK verified!")


if __name__ == "__main__":
    main()
