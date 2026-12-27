"""End-to-end verification for PulseNet v0.2.0 Python SDK (`pulsenet.dll` 1.58-bit BitLinear + BLAKE3 FFI)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pulsenet


def main() -> None:
    assert pulsenet.version_abi() == 200
    assert pulsenet.state_bytes(2, 32, 4) == 2048
    trits = [1, -1, 0, 1, -1, 1, 0, -1]
    packed = pulsenet.pack_trits(trits)
    assert len(packed) == 2
    assert pulsenet.unpack_trits(packed, len(trits)) == trits
    dot = pulsenet.bitlinear_dot(packed, [4.0, 1.0, 9.0, 2.0, 3.0, 5.0, 7.0, 1.0], 0.5)
    assert abs(dot - 3.0) < 1e-4, f"expected 3.0, got {dot}"
    digest = pulsenet.blake3_256(b"pulsenet-v2")
    assert len(digest) == 32
    print("OK: PulseNet v0.2.0 1.58-bit BitLinear + BLAKE3 native Blood ctypes FFI SDK verified!")


if __name__ == "__main__":
    main()
